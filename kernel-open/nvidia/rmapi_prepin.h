/* SPDX-License-Identifier: GPL-2.0 */
#ifndef NV_RS_RMAPI_PREPIN_H
#define NV_RS_RMAPI_PREPIN_H
/*
 * Opt-in host-path controls for rmapi_node.c's RM ioctl (both off by default, keeping
 * the default code path unchanged).
 *
 * pin_mode=1: the user pages of an NV_ESC_RM_ALLOC_MEMORY (0x27) of class 0x71
 * (NV01_MEMORY_SYSTEM_OS_DESCRIPTOR: cudaHostRegister, and cudaHostAlloc) are pinned before
 * the ioctl takes nv_rs_rmapi_lock for the RM call, as stock pins them before it takes the RM
 * API lock (escape.c RmCreateOsDescriptor, os-mlock.c os_lock_user_pages): one pin_user_pages
 * call under one mmap_read_lock, into the record's own page array, allocated with kvmalloc
 * and not zeroed (only the record's header is cleared). pin_mode=0 (default) pins under
 * nv_rs_rmapi_lock in chunks of 1024 pages with pin_user_pages_fast into a kvzalloc'ed record,
 * as before. Other values act as 0.
 *
 *   - The range comes from nv_rs_prepin_plan below: the words node.rs alloc_os_descriptor
 *     reads, behind the escape rule and the checks it applies before its pin. The ioctl asks
 *     it after nv_rs_rmapi_prepare, so a block the escape rules or prepare refuse is never
 *     pinned, and before the user copy of the parameters and the second lock.
 *   - The pinned record waits in a slot on the ioctl's stack (struct nv_rs_prepin). While
 *     nv_rs_rmapi_execute runs, under nv_rs_rmapi_lock, nv_rs_prepin_current points at it;
 *     nv_rs_rmapi_os_lock_user_pages runs its page-ceiling checks first, unchanged and under
 *     the lock, and only then takes the record (nv_rs_prepin_take), and only when the call
 *     comes from the task that pinned and asks for exactly the pinned range and write flag.
 *     Anything else pins under the lock as pin_mode=0 does.
 *   - Every exit of the ioctl after the pin goes through its out: label, which releases a
 *     record nobody took (nv_rs_prepin_end: unpin_user_pages, kvfree): the parameter
 *     allocation or copy failing, the nested buffer, -ERESTARTSYS at the second lock, an RM
 *     call that refused before it asked for the pages (bad handle, duplicate, ceiling). A
 *     record the RM call took is an ordinary record from then on and goes the way of every
 *     record: nv_rs_rmapi_os_unlock_user_pages on the RM call's own failure or the object's
 *     free (tests/prepin-mock checks the structure of the ioctl and every path below).
 *   - A pin that fails or comes back short is undone at once and the slot stays empty: the RM
 *     call then pins under the lock and answers as pin_mode=0 (INVALID_ADDRESS and the
 *     lookup_user_io of an I/O mapping included).
 *   - The pin is skipped when the request alone would pass the page ceiling
 *     (nv_rs_rmapi_total_max_pages) or the pages the driver already holds leave no room for
 *     it: then the RM call refuses under the lock without pinning, as pin_mode=0 does.
 *   - Lock order: the early pin takes mmap_lock with no lock of this driver held. The pin
 *     under the lock (pin_mode=0, and every fallback) keeps nv_rs_rmapi_lock -> mmap_lock.
 *
 * lazy_gpu_access=1: iterate_fd over the calling process's descriptors (nv_is_gpu_accessible
 * of the open layer, nv_rs_rmapi_match_gpu) runs only for an NV_ESC_RM_ALLOC (0x2b) of class
 * 0x80 (NV01_DEVICE_0), the one consumer of the mask (gpu.rs device: osIsGpuAccessible).
 * Every other RM ioctl hands Rust NV_RS_GPU_ACCESS_NOT_COLLECTED, the empty mask: if
 * anything else ever read it, it would deny every GPU, never grant one. Default 0: every RM
 * ioctl walks the table, as before.
 *
 * Included by rmapi_node.c and by tests/prepin-mock (host), which supply the kernel types,
 * memcpy, struct nv_rs_rmapi_alloc and the two hooks declared below.
 */

#define NV_RS_PREPIN_ESC_RM_ALLOC_MEMORY 0x27U
#define NV_RS_PREPIN_ESC_RM_ALLOC 0x2bU
#define NV_RS_PREPIN_CLASS_DEVICE 0x80U
#define NV_RS_PREPIN_CLASS_OS_DESCRIPTOR 0x71U
/* NVOS02_PARAMETERS_WITH_FD, the one size escape.rs RULES accepts for NV_ESC_RM_ALLOC_MEMORY. */
#define NV_RS_PREPIN_NVOS02_SIZE 0x38U

/* The mask lazy_gpu_access=1 hands Rust when it did not walk the descriptors: no GPU. */
#define NV_RS_GPU_ACCESS_NOT_COLLECTED 0U

/* lazy_gpu_access=1: whether the RM ioctl `command` with the `size`-byte block `top` needs
 * the mask of device nodes the calling process holds open. NV_ESC_RM_ALLOC of class 0x80 only
 * (hClass at offset 12 of both NVOS21, 0x20 bytes, and NVOS64, 0x30 bytes). */
static inline bool nv_rs_rmapi_gpu_access_wanted(u32 command, const u8 *top, size_t size)
{
    u32 hclass;

    if (command != NV_RS_PREPIN_ESC_RM_ALLOC || size < 16)
        return false;
    memcpy(&hclass, top + 12, sizeof(hclass));
    return hclass == NV_RS_PREPIN_CLASS_DEVICE;
}

/* pin_mode=1: the user range an NV_ESC_RM_ALLOC_MEMORY of class 0x71 will ask
 * nv_rs_rmapi_os_lock_user_pages for, from the escape block alone. It is what node.rs
 * alloc_os_descriptor reads (hClass at 12, flags at 16, the address at 24, the limit at 32)
 * behind the escape rule execute_full applies first (escape.rs RULES: exactly 0x38 bytes, a
 * device node) and the checks memory.rs os_descriptor makes before the pin (location 0, flags
 * 31:30 = 1, coherency 0, 1 or 5, a 4 KiB aligned address, a limit below 2^64 - 1); the page
 * count is 1 + limit / 4 KiB and the pin is for writing unless flags bit 21 (READ_ONLY) is set.
 * True, with the three outputs written, only for such a request. tests/prepin-plan holds this
 * against those Rust functions; memory_tests.rs holds them against the call the node makes.
 * A mismatch could only cost speed: the RM call takes the early pin only when it asks for
 * exactly that range, and anything else is unpinned at the ioctl's exit. */
static inline bool nv_rs_prepin_plan(u32 command, bool control_node, const u8 *top, size_t size,
                                     u64 *address, u64 *count, bool *writable)
{
    u32 hclass, flags, coherency;
    u64 base, limit;

    if (command != NV_RS_PREPIN_ESC_RM_ALLOC_MEMORY || size != NV_RS_PREPIN_NVOS02_SIZE ||
        control_node)
        return false;
    memcpy(&hclass, top + 12, sizeof(hclass));
    memcpy(&flags, top + 16, sizeof(flags));
    memcpy(&base, top + 24, sizeof(base));
    memcpy(&limit, top + 32, sizeof(limit));
    coherency = (flags >> 12) & 0xfU;
    if (hclass != NV_RS_PREPIN_CLASS_OS_DESCRIPTOR || ((flags >> 8) & 0xfU) != 0 ||
        (flags >> 30) != 1)
        return false;
    if (coherency != 0 && coherency != 1 && coherency != 5)
        return false;
    if ((base & 0xfffULL) != 0 || limit == ~0ULL)
        return false;
    *address = base;
    *count = 1 + limit / 4096;
    *writable = (flags & 0x200000U) == 0;
    return true;
}

struct nv_rs_rmapi_alloc;

/*
 * Shared page-budget state for pin_mode=1 early pins and lock-held pins/allocations.
 * In rmapi_node.c all reads and mutations run under nv_rs_pin_budget_lock (a leaf spinlock);
 * in tests/prepin-mock the host test drives the same helpers directly.
 *
 * Invariant: allocated + pooled + reserved <= max_pages for every accepted reservation.
 */
struct nv_rs_prepin_budget {
    u64 allocated; /* live RM allocations + committed user pins (nv_rs_rmapi_alloc_total) */
    u64 pooled;    /* pages currently retained in WB + WC sysmem pools */
    u64 reserved;  /* in-flight early/fallback pin reservations not yet committed or released */
};

/* Overflow-safe ceiling check for `allocated + pooled + other_reserved + add <= max_pages`
 * (allowing add == 0 when an allocation is covered entirely by reusable pooled pages). */
static inline bool nv_rs_prepin_budget_used_fits(u64 allocated, u64 pooled, u64 other_reserved,
                                                 u64 add, u64 max_pages)
{
    u64 used;

    if (add > max_pages)
        return false;
    if (allocated > max_pages || pooled > max_pages - allocated)
        return false;
    used = allocated + pooled;
    if (other_reserved > max_pages - used)
        return false;
    used += other_reserved;
    return add <= max_pages - used;
}

/* Overflow-safe ceiling check for `allocated + pooled + other_reserved + count <= max_pages`. */
static inline bool nv_rs_prepin_ceiling_ok(u64 allocated, u64 pooled, u64 other_reserved,
                                           u64 count, u64 max_pages)
{
    return count && nv_rs_prepin_budget_used_fits(allocated, pooled, other_reserved, count,
                                                  max_pages);
}

/* Reserves `count` pages atomically against `allocated + pooled + reserved <= max_pages`. */
static inline bool nv_rs_prepin_budget_try_reserve(struct nv_rs_prepin_budget *b, u64 count,
                                                   u64 max_pages)
{
    if (!nv_rs_prepin_ceiling_ok(b->allocated, b->pooled, b->reserved, count, max_pages))
        return false;
    b->reserved += count;
    return true;
}

/* Atomically reserves the net new pages (`count > reusable ? count - reusable : 0`) for an
 * ordinary sysmem allocation against `allocated + pooled + reserved <= max_pages`. `reusable`
 * is capped at `b->pooled`. On success writes `*out_reserved = net_new` and advances
 * `b->reserved += net_new`. */
static inline bool nv_rs_prepin_budget_try_reserve_alloc(struct nv_rs_prepin_budget *b, u64 count,
                                                         u64 reusable, u64 max_pages,
                                                         u64 *out_reserved)
{
    u64 eff_reusable;
    u64 net_new;

    if (!count || count > max_pages)
        return false;
    eff_reusable = reusable < b->pooled ? reusable : b->pooled;
    net_new = count > eff_reusable ? count - eff_reusable : 0;
    if (!nv_rs_prepin_budget_used_fits(b->allocated, b->pooled, b->reserved, net_new, max_pages))
        return false;
    b->reserved += net_new;
    *out_reserved = net_new;
    return true;
}

/* Atomically updates pooled pages to `new_pooled` and transfers `popped` pages into `reserved`
 * when an allocation claims pooled pages so total `allocated + pooled + reserved` never dips. */
static inline void nv_rs_prepin_budget_transfer_pool(struct nv_rs_prepin_budget *b,
                                                     u64 new_pooled, u64 popped)
{
    b->pooled = new_pooled;
    b->reserved += popped;
}

/* Releases an uncommitted reservation of `count` pages (saturating at 0). */
static inline void nv_rs_prepin_budget_release(struct nv_rs_prepin_budget *b, u64 count)
{
    if (b->reserved >= count)
        b->reserved -= count;
    else
        b->reserved = 0;
}

/* Atomically transfers `count` pages from `reserved` into `allocated` on commit. */
static inline void nv_rs_prepin_budget_commit(struct nv_rs_prepin_budget *b, u64 count)
{
    nv_rs_prepin_budget_release(b, count);
    b->allocated += count;
}

/* One RM ioctl's early pin (pin_mode=1), on the ioctl's stack. `record` is NULL when nothing
 * is pinned or once nv_rs_prepin_take or nv_rs_prepin_end took it. `reserved` tracks the
 * budget pages owned by this slot until transferred by nv_rs_prepin_take or released by
 * nv_rs_prepin_end. `array_ns` and `pin_ns` are the times of the page array's allocation and
 * of the pin (gsp_debug only, else 0). */
struct nv_rs_prepin {
    struct nv_rs_rmapi_alloc *record;
    const void *task;
    u64 address;
    u64 count;
    u64 reserved;
    u64 array_ns;
    u64 pin_ns;
    bool writable;
};

/* Atomically reserves `count` pages against allocated + pooled + reserved <= max_pages. */
static bool nv_rs_prepin_reserve(u64 count, u64 max_pages);
/* Releases an uncommitted reservation of `count` pages once. */
static void nv_rs_prepin_unreserve(u64 count);
/* Pins `count` pages from `address` into a new record (header cleared, page array filled by
 * the pin) and returns it, or returns NULL with nothing pinned and nothing allocated.
 * `*array_ns` and `*pin_ns` get the two times with gsp_debug. rmapi_node.c: kvmalloc, then
 * pin_user_pages under one mmap_read_lock; a short pin is unpinned and freed. */
static struct nv_rs_rmapi_alloc *nv_rs_prepin_pin(u64 address, u64 count, bool writable,
                                                  u64 *array_ns, u64 *pin_ns);
/* Releases a record nobody took: unpin_user_pages of its `count` pages (never handed to a
 * device, so none is dirtied), then kvfree. */
static void nv_rs_prepin_unpin(struct nv_rs_rmapi_alloc *record, u64 count);

/* True when `slot` holds an early pin created by `task` for exactly `(address, count, writable)`. */
static inline bool nv_rs_prepin_matches(const struct nv_rs_prepin *slot, const void *task,
                                        u64 address, u64 count, bool writable)
{
    return slot && slot->record && slot->task == task && slot->address == address &&
           slot->count == count && slot->writable == writable;
}

/* Atomically reserves `count` pages against the driver page ceiling `max_pages` (including live
 * allocations, pooled pages, and concurrent in-flight reservations) BEFORE pinning the range in
 * an empty slot. Releases the reservation once if the pin fails or returns short. `task` is the
 * caller (current). True when the slot now holds pinned pages and their reservation. */
static inline bool nv_rs_prepin_begin(struct nv_rs_prepin *slot, const void *task, u64 address,
                                      u64 count, bool writable, u64 max_pages)
{
    struct nv_rs_rmapi_alloc *record;

    if (slot->record || slot->reserved || !count || count > max_pages)
        return false;
    if (!nv_rs_prepin_reserve(count, max_pages))
        return false;
    slot->array_ns = 0;
    slot->pin_ns = 0;
    record = nv_rs_prepin_pin(address, count, writable, &slot->array_ns, &slot->pin_ns);
    if (!record) {
        nv_rs_prepin_unreserve(count);
        return false;
    }
    slot->record = record;
    slot->task = task;
    slot->address = address;
    slot->count = count;
    slot->reserved = count;
    slot->writable = writable;
    return true;
}

/* nv_rs_rmapi_os_lock_user_pages, under nv_rs_rmapi_lock and after its ceiling checks: the
 * pinned record when `slot` holds one that `task` pinned for exactly this range and write
 * flag (consuming both the record and its budget reservation so nv_rs_prepin_end will not
 * release either), else NULL (the caller pins as pin_mode=0). */
static inline struct nv_rs_rmapi_alloc *nv_rs_prepin_take(struct nv_rs_prepin *slot,
                                                          const void *task, u64 address,
                                                          u64 count, bool writable)
{
    struct nv_rs_rmapi_alloc *record;

    if (!nv_rs_prepin_matches(slot, task, address, count, writable))
        return NULL;
    record = slot->record;
    slot->record = NULL;
    slot->reserved = 0;
    return record;
}

/* The ioctl's out: label. Releases a record nobody took and its budget reservation once;
 * true when a pinned record was released. */
static inline bool nv_rs_prepin_end(struct nv_rs_prepin *slot)
{
    struct nv_rs_rmapi_alloc *record = slot->record;
    u64 reserved = slot->reserved;

    slot->record = NULL;
    slot->reserved = 0;
    if (!record) {
        if (reserved)
            nv_rs_prepin_unreserve(reserved);
        return false;
    }
    nv_rs_prepin_unpin(record, slot->count);
    if (reserved)
        nv_rs_prepin_unreserve(reserved);
    return true;
}

#endif
