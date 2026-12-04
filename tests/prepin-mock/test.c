/* Host tests of kernel-open/nvidia/rmapi_prepin.h (pin_mode=1, lazy_gpu_access=1)
 * against the stand-ins of prepin_mock.h:
 *   1. lazy_gpu_access: which requests collect the mask, and NV_RS_GPU_ACCESS_NOT_COLLECTED;
 *   2. the slot: when the early pin is made, who may take it, and its release;
 *   3. every exit of the RM ioctl after the early pin, on a model that runs the header's calls
 *      in the order rmapi_node.c runs them, against the page ledger: no pin left, no record
 *      left, nothing unpinned twice; pin_mode=0 never pins early;
 *   4. that order in rmapi_node.c itself (its text): where the pin is made, that every exit
 *      after it goes through out: and its release, that the slot is published only around
 *      nv_rs_rmapi_execute, that the take comes after the ceiling checks, and the lazy walk.
 * No kernel, no device. Usage: test [path of rmapi_node.c, default
 * kernel-open/nvidia/rmapi_node.c from the repo root]. */
#include "prepin_mock.h"
#include "../../kernel-open/nvidia/rmapi_prepin.h"

#define ERESTARTSYS 512
#define NO_MEMORY 0x51u
#define MAX_PAGES 1000u

static int cases;

static void put32(u8 *b, size_t at, u32 v)
{
    memcpy(b + at, &v, sizeof(v));
}

/* 1. lazy_gpu_access */
static void test_gpu_access(void)
{
    u8 top[0x30];
    u32 cls;

    _Static_assert(NV_RS_GPU_ACCESS_NOT_COLLECTED == 0U, "not collected is the empty mask");
    _Static_assert(NV_RS_GPU_ACCESS_NOT_COLLECTED != 0xffffffffU,
                   "not collected must not be the all-GPU mask kernel callers pass");
    memset(top, 0, sizeof(top));
    put32(top, 12, NV_RS_PREPIN_CLASS_DEVICE);
    /* NVOS21 (0x20) and NVOS64 (0x30) of class 0x80. */
    assert(nv_rs_rmapi_gpu_access_wanted(0x2b, top, 0x20));
    assert(nv_rs_rmapi_gpu_access_wanted(0x2b, top, 0x30));
    assert(nv_rs_rmapi_gpu_access_wanted(0x2b, top, 16));
    assert(!nv_rs_rmapi_gpu_access_wanted(0x2b, top, 15));
    /* Not for any other escape, even with 0x80 at offset 12. */
    assert(!nv_rs_rmapi_gpu_access_wanted(0x27, top, 0x30));
    assert(!nv_rs_rmapi_gpu_access_wanted(0x2a, top, 0x20));
    assert(!nv_rs_rmapi_gpu_access_wanted(0x29, top, 0x10 + 8));
    assert(!nv_rs_rmapi_gpu_access_wanted(0x34, top, 0x1c));
    /* Not for any other class. */
    for (cls = 0; cls < 0x10000; cls++) {
        put32(top, 12, cls);
        assert(nv_rs_rmapi_gpu_access_wanted(0x2b, top, 0x30) == (cls == 0x80));
        cases++;
    }
    put32(top, 12, 0x80000080U);
    assert(!nv_rs_rmapi_gpu_access_wanted(0x2b, top, 0x30));
    cases += 10;
}

/* 2. the slot */
static const int task_a = 1, task_b = 2;
#define TASK_A ((const void *)&task_a)
#define TASK_B ((const void *)&task_b)

static void test_slot(void)
{
    struct nv_rs_prepin slot;
    struct nv_rs_rmapi_alloc *record;
    u64 a = MOCK_BASE + 16 * 4096;

    /* Skipped: no pages, over the ceiling, no room beside what the driver holds. */
    mock_reset();
    memset(&slot, 0, sizeof(slot));
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 0, true, MAX_PAGES));
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, MAX_PAGES + 1, true, MAX_PAGES));
    mock_budget_allocated = MAX_PAGES - 99;
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 100, true, MAX_PAGES));
    mock_budget_allocated = MAX_PAGES + 5;
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 100, true, MAX_PAGES));
    assert(!slot.record && slot.reserved == 0 && mock_pin_calls == 0 && mock_allocs == 0);
    /* At the edge: exactly the room left. */
    mock_budget_allocated = MAX_PAGES - 100;
    assert(nv_rs_prepin_begin(&slot, TASK_A, a, 100, true, MAX_PAGES));
    assert(slot.record && slot.reserved == 100 && mock_budget_reserved == 100);
    assert(mock_pin_calls == 1 && slot.array_ns == 11 && slot.pin_ns == 22);
    /* A full slot is not pinned again. */
    mock_budget_allocated = 0;
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 100, true, MAX_PAGES));
    assert(mock_pin_calls == 1 && mock_budget_reserved == 100);
    /* Take: only the task that pinned, only exactly the range and write flag. */
    assert(!nv_rs_prepin_take(NULL, TASK_A, a, 100, true));
    assert(!nv_rs_prepin_take(&slot, TASK_B, a, 100, true));
    assert(!nv_rs_prepin_take(&slot, TASK_A, a + 4096, 100, true));
    assert(!nv_rs_prepin_take(&slot, TASK_A, a, 99, true));
    assert(!nv_rs_prepin_take(&slot, TASK_A, a, 101, true));
    assert(!nv_rs_prepin_take(&slot, TASK_A, a, 100, false));
    record = nv_rs_prepin_take(&slot, TASK_A, a, 100, true);
    assert(record && !slot.record && slot.reserved == 0);
    mock_budget_commit(100);
    assert(mock_budget_reserved == 0 && mock_budget_allocated == 100);
    /* Taken once: neither a second take nor the release sees it or double-unreserves. */
    assert(!nv_rs_prepin_take(&slot, TASK_A, a, 100, true));
    assert(!nv_rs_prepin_end(&slot));
    assert(mock_unpin_calls == 0 && mock_unreserve_calls == 0);
    nv_rs_prepin_unpin(record, record->count); /* the record path's release */
    mock_budget_free_alloc(100);
    mock_assert_clean("slot take");
    mock_reset();
    /* Release of a record nobody took: unpinned and unreserved once. */
    assert(nv_rs_prepin_begin(&slot, TASK_A, a, 7, false, MAX_PAGES));
    assert(mock_budget_reserved == 7);
    assert(nv_rs_prepin_end(&slot));
    assert(!nv_rs_prepin_end(&slot));
    assert(mock_unpin_calls == 1 && mock_unreserve_calls == 1);
    mock_assert_clean("slot end");
    /* A failed or short pin leaves the slot empty and releases its reservation once. */
    mock_reset();
    mock_pin_fault = 1;
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 64, true, MAX_PAGES));
    assert(mock_reserve_ok == 1 && mock_unreserve_calls == 1 && mock_budget_reserved == 0);
    mock_pin_fault = 2;
    assert(!nv_rs_prepin_begin(&slot, TASK_A, a, 64, true, MAX_PAGES));
    assert(mock_reserve_ok == 2 && mock_unreserve_calls == 2 && mock_budget_reserved == 0);
    assert(!slot.record && slot.reserved == 0);
    assert(!nv_rs_prepin_end(&slot));
    mock_assert_clean("slot fault");
    cases += 36;
}

/* 3. the exits of the RM ioctl */
enum exit_point {
    EXIT_LOCK1_RESTART,     /* -ERESTARTSYS at the first lock (before prepare) */
    EXIT_PREPARE_ERROR,     /* nv_rs_rmapi_prepare < 0 */
    EXIT_PREPARE_FINISH,    /* nv_rs_rmapi_prepare refused: step 1 */
    EXIT_PARAMS_NOMEM,      /* the parameter buffer */
    EXIT_PARAMS_FAULT,      /* the parameter copy */
    EXIT_NESTED_NOMEM,
    EXIT_NESTED_FAULT,
    EXIT_LOCK2_RESTART,     /* -ERESTARTSYS at the second lock */
    EXIT_RM_REFUSES,        /* the RM call refused before it asked for pages */
    EXIT_CEILING,           /* nv_rs_rmapi_os_lock_user_pages: NO_MEMORY under the lock */
    EXIT_OTHER_RANGE,       /* the call asked another range: pinned under the lock */
    EXIT_RM_FAILS_AFTER,    /* the RM call failed after the pages: os_unlock_user_pages */
    EXIT_OK,                /* the object lives, and is freed later */
    EXIT_COPY_OUT_FAULT,    /* the object lives; a copy back to user memory faults */
    EXIT_COUNT
};

static const char *const exit_names[EXIT_COUNT] = {
    "lock1 -ERESTARTSYS", "prepare error", "prepare refusal", "params ENOMEM",
    "params copy fault", "nested ENOMEM", "nested copy fault", "lock2 -ERESTARTSYS",
    "RM refuses before the pin", "page ceiling under the lock", "another range",
    "RM fails after the pin", "ok", "copy-out fault",
};

static struct nv_rs_prepin *model_current;
static struct nv_rs_rmapi_alloc *model_live; /* the object's record, until its free */
static int model_pin_mode;
static unsigned int model_early_pins, model_lock_pins;

/* nv_rs_rmapi_os_lock_user_pages: the ceiling checks, then the take, else the pin under the
 * lock (a new record of its own). */
static int model_lock_user_pages(u64 address, u64 count, bool writable, bool ceiling_ok,
                                 struct nv_rs_rmapi_alloc **out)
{
    struct nv_rs_rmapi_alloc *alloc = NULL;

    if (!ceiling_ok)
        return (int)NO_MEMORY;
    if (model_pin_mode == 1)
        alloc = nv_rs_prepin_take(model_current, TASK_A, address, count, writable);
    if (!alloc) {
        if (!nv_rs_prepin_reserve(count, MAX_PAGES))
            return (int)NO_MEMORY;
        alloc = mock_record(address, count, writable);
        mock_pin_range(alloc->first, count, +1);
        model_lock_pins++;
    }
    mock_budget_commit(count);
    alloc->user_pinned = true;
    *out = alloc;
    return 0;
}

/* nv_rs_rmapi_execute for a 0x71 NV_ESC_RM_ALLOC_MEMORY of `count` pages at `address`. */
static void model_execute(enum exit_point exit, u64 address, u64 count, bool writable)
{
    struct nv_rs_rmapi_alloc *record = NULL;

    if (exit == EXIT_RM_REFUSES)
        return;
    if (exit == EXIT_OTHER_RANGE)
        address += 4096;
    if (model_lock_user_pages(address, count, writable, exit != EXIT_CEILING, &record))
        return;
    if (exit == EXIT_RM_FAILS_AFTER) {
        /* alloc_os_descriptor: os.unlock_user_pages, the record's last put. */
        u64 rec_count = record->count;
        nv_rs_prepin_unpin(record, rec_count);
        mock_budget_free_alloc(rec_count);
        return;
    }
    model_live = record;
}

/* nv_rs_rmapi_ioctl, its pin_mode=1 calls in rmapi_node.c's order (part 4 checks that order
 * in the source). */
static int model_ioctl(enum exit_point exit, u64 address, u64 count, bool writable)
{
    struct nv_rs_prepin prepin;
    bool prepin_on = false;
    int result = 0;

    memset(&prepin, 0, sizeof(prepin));
    if (exit == EXIT_LOCK1_RESTART)
        return -ERESTARTSYS;
    if (exit == EXIT_PREPARE_ERROR) {
        result = -22;
        goto out;
    }
    if (exit == EXIT_PREPARE_FINISH)
        goto copy_top;
    prepin_on = model_pin_mode == 1;
    if (prepin_on && nv_rs_prepin_begin(&prepin, TASK_A, address, count, writable, MAX_PAGES))
        model_early_pins++;
    if (exit == EXIT_PARAMS_NOMEM || exit == EXIT_NESTED_NOMEM) {
        result = -12;
        goto out;
    }
    if (exit == EXIT_PARAMS_FAULT || exit == EXIT_NESTED_FAULT)
        goto copy_top;
    if (exit == EXIT_LOCK2_RESTART) {
        result = -ERESTARTSYS;
        goto out;
    }
    if (prepin_on && prepin.record)
        model_current = &prepin;
    model_execute(exit, address, count, writable);
    if (prepin_on)
        model_current = NULL;
    if (exit == EXIT_COPY_OUT_FAULT)
        result = 0; /* the copy faults are recorded in the block; the exit is the same */
copy_top:
out:
    if (prepin_on)
        nv_rs_prepin_end(&prepin);
    return result;
}

static void test_exits(void)
{
    int mode, e, fault;

    for (mode = 0; mode <= 2; mode++) {
        for (e = 0; e < EXIT_COUNT; e++) {
            for (fault = 0; fault <= 2; fault++) {
                bool pinned_early;

                mock_reset();
                mock_pin_fault = fault;
                model_pin_mode = mode;
                model_live = NULL;
                model_current = NULL;
                model_early_pins = model_lock_pins = 0;
                (void)model_ioctl((enum exit_point)e, MOCK_BASE + 64 * 4096, 300, e % 2 == 0);
                assert(model_current == NULL);
                pinned_early = model_early_pins == 1;
                /* Only pin_mode=1 pins early, only past prepare, only when the pin works. */
                assert(pinned_early == (mode == 1 && fault == 0 && e >= EXIT_PARAMS_NOMEM));
                if (mode != 1)
                    assert(mock_pin_calls == 0);
                /* The RM call pins under the lock only when it got no early pin of its range. */
                if (e >= EXIT_OTHER_RANGE)
                    assert(model_lock_pins == (pinned_early && e != EXIT_OTHER_RANGE ? 0u : 1u));
                else
                    assert(model_lock_pins == 0);
                /* An early pin nobody took is released by the ioctl itself; a taken one never. */
                if (pinned_early && e < EXIT_RM_FAILS_AFTER)
                    assert(mock_unpin_calls == 1);
                if (pinned_early && e == EXIT_RM_FAILS_AFTER)
                    assert(mock_unpin_calls == 1); /* by the record path */
                if (pinned_early && (e == EXIT_OK || e == EXIT_COPY_OUT_FAULT))
                    assert(mock_unpin_calls == 0 && model_live);
                /* The object's free releases what lives. */
                if (model_live) {
                    u64 live_count = model_live->count;
                    nv_rs_prepin_unpin(model_live, live_count);
                    mock_budget_free_alloc(live_count);
                    model_live = NULL;
                }
                mock_assert_clean(exit_names[e]);
                cases++;
            }
        }
    }
}

/* 3b. atomic pin budget: concurrent cap enforcement, pooled-page accounting, commit transfer,
 *     and single-release on error. */
static void test_budget(void)
{
    struct nv_rs_prepin slot_a, slot_b, slot_c;
    struct nv_rs_prepin_budget b = { 0, 0, 0 };
    struct nv_rs_rmapi_alloc *rec_a;
    u64 a0 = MOCK_BASE + 16 * 4096;
    u64 a1 = MOCK_BASE + 700 * 4096;

    /* Pure budget helper: pooled + allocated + reserved cap and overflow safety. */
    b.allocated = 200;
    b.pooled = 300;
    assert(!nv_rs_prepin_budget_try_reserve(&b, 501, MAX_PAGES));
    assert(b.reserved == 0);
    assert(nv_rs_prepin_budget_try_reserve(&b, 500, MAX_PAGES));
    assert(b.reserved == 500);
    assert(!nv_rs_prepin_budget_try_reserve(&b, 1, MAX_PAGES));
    /* Atomic commit transfers reserved -> allocated without changing total used. */
    nv_rs_prepin_budget_commit(&b, 500);
    assert(b.reserved == 0 && b.allocated == 700 && b.pooled == 300);
    assert(!nv_rs_prepin_budget_try_reserve(&b, 1, MAX_PAGES));
    /* Overflow safety on extreme counts. */
    assert(!nv_rs_prepin_budget_try_reserve(&b, ~0ULL, MAX_PAGES));
    assert(!nv_rs_prepin_ceiling_ok(MAX_PAGES, 1, 0, 1, MAX_PAGES));
    assert(!nv_rs_prepin_ceiling_ok(0, MAX_PAGES, 1, 1, MAX_PAGES));

    /* Concurrent pin_mode=1 callers before nv_rs_rmapi_lock: pooled + concurrent reservations
     * prevent overshooting MAX_PAGES. */
    mock_reset();
    memset(&slot_a, 0, sizeof(slot_a));
    memset(&slot_b, 0, sizeof(slot_b));
    memset(&slot_c, 0, sizeof(slot_c));
    mock_budget_allocated = 100;
    mock_budget_pooled = 200; /* 700 pages of headroom left */
    assert(nv_rs_prepin_begin(&slot_a, TASK_A, a0, 450, true, MAX_PAGES));
    assert(mock_budget_reserved == 450);
    /* Concurrent caller B asking 300 must be denied (100 + 200 + 450 + 300 > 1000). */
    assert(!nv_rs_prepin_begin(&slot_b, TASK_B, a1, 300, true, MAX_PAGES));
    assert(!slot_b.record && slot_b.reserved == 0 && mock_budget_reserved == 450);
    /* Caller B asking 250 fits exactly (100 + 200 + 450 + 250 == 1000). */
    assert(nv_rs_prepin_begin(&slot_b, TASK_B, a1, 250, true, MAX_PAGES));
    assert(mock_budget_reserved == 700);
    /* Caller C asking even 1 page is blocked. */
    assert(!nv_rs_prepin_begin(&slot_c, TASK_A, a0, 1, true, MAX_PAGES));
    /* Caller A takes and commits -> allocated=550, pooled=200, reserved=250 (still 1000 total). */
    rec_a = nv_rs_prepin_take(&slot_a, TASK_A, a0, 450, true);
    assert(rec_a && !slot_a.record && slot_a.reserved == 0);
    mock_budget_commit(450);
    assert(mock_budget_allocated == 550 && mock_budget_reserved == 250);
    /* Caller A's out: label must NOT release B's reservation or double-release A's. */
    assert(!nv_rs_prepin_end(&slot_a));
    assert(mock_budget_reserved == 250);
    /* Caller B exits unused -> releases B's 250 pages exactly once. */
    assert(nv_rs_prepin_end(&slot_b));
    assert(!nv_rs_prepin_end(&slot_b));
    assert(mock_budget_reserved == 0);
    /* Now 250 pages are free again, and a faulted pin releases its reservation once. */
    mock_pin_fault = 2;
    assert(!nv_rs_prepin_begin(&slot_c, TASK_B, a1, 250, true, MAX_PAGES));
    assert(mock_budget_reserved == 0 && !slot_c.record && slot_c.reserved == 0);
    mock_pin_fault = 0;
    /* Clean up A's committed record. */
    nv_rs_prepin_unpin(rec_a, 450);
    mock_budget_free_alloc(450);
    mock_budget_allocated = 0;
    mock_budget_pooled = 0;
    mock_assert_clean("concurrent budget");

    /* Concurrent ordinary sysmem alloc + early pin_mode=1 prepin sharing one budget,
     * including atomic pool-to-reserved transfers and mid-alloc pool trim races. */
    {
        struct nv_rs_prepin_budget sb = { 0, 0, 0 };
        u64 ord_res = 0;

        /* Case A (no pool): ordinary alloc reserves 600; concurrent early prepin asking 401
         * is denied while asking 400 fits exactly (600 + 400 == 1000). */
        assert(nv_rs_prepin_budget_try_reserve_alloc(&sb, 600, 0, MAX_PAGES, &ord_res));
        assert(ord_res == 600 && sb.reserved == 600);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 401, MAX_PAGES));
        assert(nv_rs_prepin_budget_try_reserve(&sb, 400, MAX_PAGES));
        assert(sb.reserved == 1000);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 1, MAX_PAGES));
        /* Ordinary alloc unwind releases only its 600; prepin's 400 stays reserved. */
        nv_rs_prepin_budget_release(&sb, ord_res);
        assert(sb.reserved == 400 && sb.allocated == 0);
        nv_rs_prepin_budget_commit(&sb, 400);
        assert(sb.reserved == 0 && sb.allocated == 400);

        /* Case B (pool reuse + atomic pool transfer): allocated=200, pooled=500 (all reusable),
         * ordinary alloc asks 600 -> net_new=100 reserved (total 800 <= 1000). Concurrent prepin
         * asking 300 is denied; prepin asking 200 succeeds (total 1000). */
        sb.allocated = 200;
        sb.pooled = 500;
        sb.reserved = 0;
        assert(nv_rs_prepin_budget_try_reserve_alloc(&sb, 600, 500, MAX_PAGES, &ord_res));
        assert(ord_res == 100 && sb.reserved == 100);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 300, MAX_PAGES));
        assert(nv_rs_prepin_budget_try_reserve(&sb, 200, MAX_PAGES));
        assert(sb.reserved == 300);
        /* Ordinary alloc pops all 500 pooled pages: pooled 500->0 and reserved 300->800 atomically
         * so total allocated+pooled+reserved stays 1000 with zero transient dip! */
        nv_rs_prepin_budget_transfer_pool(&sb, 0, 500);
        ord_res += 500;
        assert(ord_res == 600 && sb.pooled == 0 && sb.reserved == 800);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 1, MAX_PAGES));
        /* Commit ordinary alloc (600) and prepin (200) -> allocated=1000, reserved=0, pooled=0. */
        nv_rs_prepin_budget_commit(&sb, ord_res);
        assert(sb.allocated == 800 && sb.reserved == 200);
        nv_rs_prepin_budget_commit(&sb, 200);
        assert(sb.allocated == 1000 && sb.reserved == 0 && sb.pooled == 0);

        /* Case C (covered 100% by pool, net_new == 0): allocated=500, pooled=500, ordinary alloc
         * asks 300 -> net_new=0; transfer 300 out of pool leaves pooled=200, reserved=300; a
         * concurrent prepin asking 1 page is still denied (500 + 200 + 300 == 1000). */
        sb.allocated = 500;
        sb.pooled = 500;
        sb.reserved = 0;
        assert(nv_rs_prepin_budget_try_reserve_alloc(&sb, 300, 500, MAX_PAGES, &ord_res));
        assert(ord_res == 0 && sb.reserved == 0);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 1, MAX_PAGES));
        nv_rs_prepin_budget_transfer_pool(&sb, 200, 300);
        ord_res += 300;
        assert(sb.pooled == 200 && sb.reserved == 300);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 1, MAX_PAGES));
        nv_rs_prepin_budget_commit(&sb, ord_res);
        assert(sb.allocated == 800 && sb.pooled == 200 && sb.reserved == 0);

        /* Case D (concurrent client-close trim shrinks pool before pop, and prepin claims the
         * trimmed headroom): ordinary alloc's deficit reserve must fail cleanly and unwind. */
        sb.allocated = 200;
        sb.pooled = 500;
        sb.reserved = 0;
        assert(nv_rs_prepin_budget_try_reserve_alloc(&sb, 600, 500, MAX_PAGES, &ord_res));
        assert(ord_res == 100 && sb.reserved == 100);
        /* Trim frees 300 from pool; prepin grabs 400 (200 + 200 + 100 + 400 = 900). */
        sb.pooled = 200;
        assert(nv_rs_prepin_budget_try_reserve(&sb, 400, MAX_PAGES));
        /* Ordinary alloc pops remaining 200 (pooled=0, reserved=700, ord_res=300), needs 300 more. */
        nv_rs_prepin_budget_transfer_pool(&sb, 0, 200);
        ord_res += 200;
        assert(ord_res == 300 && sb.reserved == 700);
        assert(!nv_rs_prepin_budget_try_reserve(&sb, 600 - ord_res, MAX_PAGES));
        /* Unwind releases ord_res=300; prepin's 400 remains intact. */
        nv_rs_prepin_budget_release(&sb, ord_res);
        assert(sb.reserved == 400 && sb.allocated == 200 && sb.pooled == 0);
        nv_rs_prepin_budget_release(&sb, 400);
        assert(sb.reserved == 0);
    }
    cases += 60;
}

/* 4. the order in rmapi_node.c */
static char *source;

static void fail(const char *what)
{
    fprintf(stderr, "rmapi_node.c: %s\n", what);
    abort();
}

static size_t count_of(const char *from, const char *to, const char *needle)
{
    size_t n = 0, len = strlen(needle);
    const char *p = from;

    while ((p = strstr(p, needle)) && (!to || p + len <= to)) {
        n++;
        p += len;
    }
    return n;
}

/* The body of the function whose definition starts with `head`, up to its closing brace at
 * the start of a line. */
static void body_of(const char *head, const char **start, const char **end)
{
    const char *s = strstr(source, head);

    if (!s || strstr(s + 1, head))
        fail(head);
    *start = s;
    *end = strstr(s, "\n}\n");
    if (!*end)
        fail("no end of function");
}

static const char *at(const char *from, const char *to, const char *needle, const char *what)
{
    const char *p = strstr(from, needle);

    if (!p || (to && p >= to))
        fail(what);
    return p;
}

static void test_source(const char *path)
{
    FILE *f = fopen(path, "rb");
    long size;
    const char *s, *e, *begin, *lock1, *lock2, *prepare, *exec, *publish, *unpublish, *unlock,
        *out, *ret, *p, *take, *ceiling;

    if (!f)
        fail("cannot open (run from the repo root or pass its path)");
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    source = malloc((size_t)size + 1);
    assert(source && fread(source, 1, (size_t)size, f) == (size_t)size);
    source[size] = 0;
    fclose(f);

    body_of("static long nv_rs_rmapi_ioctl(struct file *file, unsigned int command, "
            "unsigned long argument)\n{",
            &s, &e);
    /* The early pin: once, after prepare let the request through, before the parameter copy
     * and the second lock. */
    if (count_of(s, e, "nv_rs_prepin_ioctl_begin(") != 1)
        fail("one early pin in the ioctl");
    begin = at(s, e,
               "    prepin_on = nv_rs_pin_mode_on();\n"
               "    if (prepin_on)\n"
               "        nv_rs_prepin_ioctl_begin(&prepin, request.command, control_node, top, "
               "request.size);\n",
               "the early pin and its guard");
    lock1 = at(s, e, "nv_rs_rmapi_ioctl_lock()", "first lock");
    lock2 = at(lock1 + 1, e, "nv_rs_rmapi_ioctl_lock()", "second lock");
    prepare = at(s, e, "step = nv_rs_rmapi_prepare(", "prepare");
    at(prepare, begin,
       "    if (step < 0) {\n        result = step;\n        goto out;\n    }\n"
       "    if (step == 1)\n        goto copy_top;\n",
       "prepare's exits come before the early pin");
    if (!(lock1 < prepare && prepare < begin && begin < lock2))
        fail("order: first lock, prepare, early pin, second lock");
    if (strstr(begin, "    if (length) {") != begin + strlen(
            "    prepin_on = nv_rs_pin_mode_on();\n"
            "    if (prepin_on)\n"
            "        nv_rs_prepin_ioctl_begin(&prepin, request.command, control_node, top, "
            "request.size);\n"))
        fail("the parameter copy follows the early pin");
    /* After it, one return (the last line), every goto to copy_top or out, and out: releases. */
    if (count_of(begin, e, "return") != 1)
        fail("a return after the early pin other than the last");
    ret = at(begin, e, "    return result;\n", "the last return");
    if (ret + strlen("    return result;\n") != e + 1)
        fail("return result; is not the last line");
    for (p = begin; (p = strstr(p, "goto ")) && p < e; p++)
        if (strncmp(p, "goto copy_top;", 14) && strncmp(p, "goto out;", 9))
            fail("a goto after the early pin to another label");
    out = at(begin, e, "\nout:\n    if (prepin_on)\n        nv_rs_prepin_ioctl_end(&prepin);\n",
             "out: releases first");
    at(begin, out, "\ncopy_top:\n", "copy_top: falls through to out:");
    if (count_of(at(begin, e, "\ncopy_top:\n", "copy_top"), out, ";") != 1)
        fail("copy_top: to out: holds one statement (the block copy) and no exit");
    /* The slot is published only around nv_rs_rmapi_execute, under the lock. */
    exec = at(lock2, e, "result = nv_rs_rmapi_execute(", "execute");
    publish = at(lock2, e, "    if (prepin_on && prepin.record)\n        nv_rs_prepin_current = &prepin;\n",
                 "publication");
    unpublish = at(exec, e, "    if (prepin_on)\n        nv_rs_prepin_current = NULL;\n",
                   "withdrawal");
    unlock = at(exec, e, "mutex_unlock(&nv_rs_rmapi_lock);", "unlock after execute");
    if (!(publish < exec && strstr(publish, "result = nv_rs_rmapi_execute(") == exec &&
          unpublish < unlock))
        fail("publication right before execute, withdrawal before the unlock");
    if (count_of(source, NULL, "nv_rs_prepin_current = ") != 2)
        fail("nv_rs_prepin_current written elsewhere");
    /* lazy_gpu_access: the one descriptor walk, behind its guard. */
    if (count_of(source, NULL, "iterate_fd(") != 1)
        fail("one iterate_fd");
    at(s, lock1,
       "    if (!nv_rs_lazy_gpu_access_on() ||\n"
       "        nv_rs_rmapi_gpu_access_wanted(request.command, top, request.size))\n"
       "        iterate_fd(current->files, 0, nv_rs_rmapi_match_gpu, &access);\n",
       "the walk and its guard, before the first lock");

    /* The take: after the page-ceiling checks, which run under the lock unchanged. */
    body_of("u32 nv_rs_rmapi_os_lock_user_pages(u64 address, u64 count, bool writable, "
            "u64 *token)\n{",
            &s, &e);
    if (count_of(s, e, "nv_rs_prepin_take(") != 1)
        fail("one take");
    take = at(s, e, "nv_rs_prepin_take(slot, current, address, count, writable);", "the take");
    ceiling = at(s, e,
                 "            if (!nv_rs_prepin_ceiling_ok(nv_rs_rmapi_alloc_total, pool, "
                 "other_reserved, count,\n                                         max_pages))\n"
                 "                return NV_RS_STATUS_NO_MEMORY;\n        }\n",
                 "the ceiling checks");
    if (!(ceiling < take))
        fail("the take precedes the ceiling checks");
    at(s, take, "        if (nv_rs_pin_mode_on()) {\n", "the take's guard");
    at(take, e, "        if (!alloc) {\n", "the pin under the lock when nothing was taken");
    at(take, e, "nv_rs_prepin_reserve(count, max_pages)", "fallback atomic budget reserve");
    at(take, e, "nv_rs_pin_budget_commit(count);", "atomic reservation commit transfer");

    /* Ordinary sysmem allocation shares the same nv_rs_pin_budget_lock reservation + pool transfer. */
    body_of("static u32 nv_rs_rmapi_os_alloc_pages_impl(u64 count, u64 page, bool contiguous,\n"
            "                                           u32 cache, s32 node, u64 *token)\n{",
            &s, &e);
    p = at(s, e, "nv_rs_pin_budget_try_reserve_alloc(count, reusable, max_pages, &alloc_reserved)",
           "ordinary alloc atomic budget reserve");
    at(p, e, "kvzalloc(struct_size(alloc, pages, count), GFP_KERNEL)", "kvzalloc after reserve");
    at(p, e, "nv_rs_prepin_unreserve(alloc_reserved);", "ordinary alloc unwind release");
    at(p, e, "nv_rs_pin_budget_commit(alloc_reserved);", "ordinary alloc atomic commit");
    free(source);
    cases += 25;
}

int main(int argc, char **argv)
{
    test_gpu_access();
    test_slot();
    test_exits();
    test_budget();
    test_source(argc > 1 ? argv[1] : "kernel-open/nvidia/rmapi_node.c");
    printf("prepin-mock: PASS %d cases\n", cases);
    return 0;
}
