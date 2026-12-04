#ifndef NV_RS_PREPIN_MOCK_H
#define NV_RS_PREPIN_MOCK_H
/* Host stand-ins for the names kernel-open/nvidia/rmapi_prepin.h uses: the kernel types,
 * struct nv_rs_rmapi_alloc (the fields the record path reads), and the two hooks rmapi_node.c
 * defines (nv_rs_prepin_pin, nv_rs_prepin_unpin) over a ledger of MOCK_PAGES user pages with a
 * pin count each, failure injection, and a count of every allocation and free. */
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define MOCK_PAGES 4096u
#define MOCK_BASE 0x7f0000200000ull

struct nv_rs_rmapi_alloc {
    u64 token;
    u64 count;
    bool user_pinned;
    bool writable;
    u64 first; /* first page index in the ledger */
};

/* Pin count of each user page; the pins of the pin_mode=1 path and of the fallback under the
 * lock land here alike. */
static int mock_pins[MOCK_PAGES];
static unsigned int mock_allocs, mock_frees, mock_pin_calls, mock_unpin_calls;
static unsigned int mock_reserve_ok, mock_reserve_fail, mock_unreserve_calls, mock_commit_calls;
/* Mocked page budget mirroring nv_rs_pin_budget in rmapi_node.c. */
static u64 mock_budget_allocated, mock_budget_pooled, mock_budget_reserved;
/* Next nv_rs_prepin_pin: 0 pins all, 1 fails the array allocation, 2 pins short (the kernel
 * hook then unpins what it got and returns NULL). */
static int mock_pin_fault;

static void mock_reset(void)
{
    memset(mock_pins, 0, sizeof(mock_pins));
    mock_allocs = mock_frees = mock_pin_calls = mock_unpin_calls = 0;
    mock_reserve_ok = mock_reserve_fail = mock_unreserve_calls = mock_commit_calls = 0;
    mock_budget_allocated = mock_budget_pooled = mock_budget_reserved = 0;
    mock_pin_fault = 0;
}

static u64 mock_index(u64 address)
{
    assert(address >= MOCK_BASE && (address - MOCK_BASE) % 4096u == 0);
    return (address - MOCK_BASE) / 4096u;
}

static void mock_pin_range(u64 first, u64 count, int delta)
{
    u64 i;

    assert(first + count <= MOCK_PAGES);
    for (i = 0; i < count; i++) {
        mock_pins[first + i] += delta;
        assert(mock_pins[first + i] >= 0);
    }
}

/* Every page unpinned and every allocation freed. */
static void mock_assert_clean(const char *what)
{
    u64 i;

    for (i = 0; i < MOCK_PAGES; i++) {
        if (mock_pins[i] != 0) {
            fprintf(stderr, "%s: page %llu pinned %d times\n", what, (unsigned long long)i,
                    mock_pins[i]);
            abort();
        }
    }
    if (mock_allocs != mock_frees) {
        fprintf(stderr, "%s: %u records allocated, %u freed\n", what, mock_allocs, mock_frees);
        abort();
    }
    if (mock_budget_reserved != 0) {
        fprintf(stderr, "%s: %llu reserved pages leaked\n", what,
                (unsigned long long)mock_budget_reserved);
        abort();
    }
    if (mock_unreserve_calls + mock_commit_calls != mock_reserve_ok) {
        fprintf(stderr, "%s: reserve=%u commit=%u unreserve=%u mismatch\n", what, mock_reserve_ok,
                mock_commit_calls, mock_unreserve_calls);
        abort();
    }
}

static struct nv_rs_rmapi_alloc *mock_record(u64 address, u64 count, bool writable)
{
    struct nv_rs_rmapi_alloc *alloc = calloc(1, sizeof(*alloc));

    assert(alloc);
    mock_allocs++;
    alloc->count = count;
    alloc->writable = writable;
    alloc->first = mock_index(address);
    return alloc;
}

static void mock_free_record(struct nv_rs_rmapi_alloc *alloc)
{
    mock_frees++;
    free(alloc);
}

/* The hooks rmapi_prepin.h declares; their kernel forms are in rmapi_node.c. */
static bool nv_rs_prepin_reserve(u64 count, u64 max_pages)
{
    u64 used;

    if (!count || count > max_pages) {
        mock_reserve_fail++;
        return false;
    }
    if (mock_budget_allocated > max_pages || mock_budget_pooled > max_pages - mock_budget_allocated) {
        mock_reserve_fail++;
        return false;
    }
    used = mock_budget_allocated + mock_budget_pooled;
    if (mock_budget_reserved > max_pages - used) {
        mock_reserve_fail++;
        return false;
    }
    used += mock_budget_reserved;
    if (count > max_pages - used) {
        mock_reserve_fail++;
        return false;
    }
    mock_budget_reserved += count;
    mock_reserve_ok++;
    return true;
}

static void nv_rs_prepin_unreserve(u64 count)
{
    assert(mock_budget_reserved >= count);
    mock_budget_reserved -= count;
    mock_unreserve_calls++;
}

static void mock_budget_commit(u64 count)
{
    assert(mock_budget_reserved >= count);
    mock_budget_reserved -= count;
    mock_budget_allocated += count;
    mock_commit_calls++;
}

static void mock_budget_free_alloc(u64 count)
{
    assert(mock_budget_allocated >= count);
    mock_budget_allocated -= count;
}

static struct nv_rs_rmapi_alloc *nv_rs_prepin_pin(u64 address, u64 count, bool writable,
                                                  u64 *array_ns, u64 *pin_ns)
{
    struct nv_rs_rmapi_alloc *alloc;

    if (mock_pin_fault == 1)
        return NULL;
    alloc = mock_record(address, count, writable);
    mock_pin_calls++;
    if (mock_pin_fault == 2) {
        /* pin_user_pages came back short: what it got is unpinned and the record freed. */
        mock_pin_range(alloc->first, count / 2, +1);
        mock_pin_range(alloc->first, count / 2, -1);
        mock_free_record(alloc);
        return NULL;
    }
    mock_pin_range(alloc->first, count, +1);
    *array_ns = 11;
    *pin_ns = 22;
    return alloc;
}

static void nv_rs_prepin_unpin(struct nv_rs_rmapi_alloc *record, u64 count)
{
    assert(record->count == count);
    mock_unpin_calls++;
    mock_pin_range(record->first, count, -1);
    mock_free_record(record);
}

#endif
