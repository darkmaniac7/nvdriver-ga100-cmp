/* C side of the pin_mode=1 early pin's rule (kernel-open/nvidia/rmapi_prepin.h
 * nv_rs_prepin_plan) and of the lazy_gpu_access predicate, for ffi.rs. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#include "../../kernel-open/nvidia/rmapi_prepin.h"

/* The header's hooks; the rule under test calls none of them. */
static bool nv_rs_prepin_reserve(u64 count, u64 max_pages)
{
    (void)count;
    (void)max_pages;
    return false;
}

static void nv_rs_prepin_unreserve(u64 count)
{
    (void)count;
}

static struct nv_rs_rmapi_alloc *nv_rs_prepin_pin(u64 address, u64 count, bool writable,
                                                  u64 *array_ns, u64 *pin_ns)
{
    (void)address;
    (void)count;
    (void)writable;
    (void)array_ns;
    (void)pin_ns;
    return NULL;
}

static void nv_rs_prepin_unpin(struct nv_rs_rmapi_alloc *record, u64 count)
{
    (void)record;
    (void)count;
}

bool nv_rs_fixture_prepin_plan(u32 command, bool control_node, const u8 *top, size_t size,
                               u64 *address, u64 *count, bool *writable);
bool nv_rs_fixture_prepin_plan(u32 command, bool control_node, const u8 *top, size_t size,
                               u64 *address, u64 *count, bool *writable)
{
    /* Keeps the hooks referenced, as rmapi_node.c does through nv_rs_prepin_begin and _end. */
    if (!top) {
        struct nv_rs_prepin slot = { 0 };

        (void)nv_rs_prepin_begin(&slot, NULL, 0, 0, false, 0);
        (void)nv_rs_prepin_end(&slot);
        return false;
    }
    return nv_rs_prepin_plan(command, control_node, top, size, address, count, writable);
}
