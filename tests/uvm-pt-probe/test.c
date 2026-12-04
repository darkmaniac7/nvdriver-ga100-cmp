/* Host tests of kernel-open/nvidia/uvm_pt_probe.h (BAR1 probe mode 4 bus-loss abort).
 * Verifies that observing bus loss (0xffffffff in either 32-bit half or ~0ULL) on any burst
 * drain, canary readback, or re-zero readback aborts immediately with ZERO post-loss MMIO
 * writes or reads (including zero cleanup memset_io writes). */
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

#define NV_RS_UVM_PT_PAGE 4096U
#define NV_RS_PT_PROBE_STORES 4096U
#define MOCK_BAR1_BYTES (8U * NV_RS_UVM_PT_PAGE)

static u8 mock_bar1[MOCK_BAR1_BYTES];
static u64 mock_clock_ns;
static u32 mock_writeq_calls;
static u32 mock_readq_calls;
static u32 mock_mb_calls;
static u32 mock_memset_calls;
static u32 mock_post_loss_writes;
static u32 mock_post_loss_reads;
static u32 mock_post_loss_memsets;
static bool mock_bus_lost_observed;

/* Fault injection: on 1-based readq call `mock_fault_on_read`, return `mock_fault_val`
 * (and mark bus loss observed if it is a bus-loss pattern). */
static u32 mock_fault_on_read;
static u64 mock_fault_val;

static void mock_reset(void)
{
    memset(mock_bar1, 0xaa, sizeof(mock_bar1));
    mock_clock_ns = 1000;
    mock_writeq_calls = 0;
    mock_readq_calls = 0;
    mock_mb_calls = 0;
    mock_memset_calls = 0;
    mock_post_loss_writes = 0;
    mock_post_loss_reads = 0;
    mock_post_loss_memsets = 0;
    mock_bus_lost_observed = false;
    mock_fault_on_read = 0;
    mock_fault_val = 0;
}

static inline void nv_rs_pt_probe_writeq(void *io, size_t off, u64 val)
{
    assert(io == mock_bar1 && off + 8U <= MOCK_BAR1_BYTES);
    if (mock_bus_lost_observed)
        mock_post_loss_writes++;
    mock_writeq_calls++;
    memcpy((u8 *)io + off, &val, sizeof(val));
}

static inline u64 nv_rs_pt_probe_readq(void *io, size_t off)
{
    u64 val = 0;

    assert(io == mock_bar1 && off + 8U <= MOCK_BAR1_BYTES);
    if (mock_bus_lost_observed)
        mock_post_loss_reads++;
    mock_readq_calls++;
    if (mock_fault_on_read && mock_readq_calls == mock_fault_on_read) {
        val = mock_fault_val;
        if (val == ~0ULL || (u32)val == 0xffffffffU || (u32)(val >> 32) == 0xffffffffU)
            mock_bus_lost_observed = true;
        return val;
    }
    memcpy(&val, (const u8 *)io + off, sizeof(val));
    return val;
}

static inline void nv_rs_pt_probe_mb(void)
{
    mock_mb_calls++;
}

static inline void nv_rs_pt_probe_memset_zero(void *io, size_t bytes)
{
    assert(io == mock_bar1 && bytes <= MOCK_BAR1_BYTES);
    if (mock_bus_lost_observed)
        mock_post_loss_memsets++;
    mock_memset_calls++;
    memset(io, 0, bytes);
}

static inline u64 nv_rs_pt_probe_now_ns(void)
{
    mock_clock_ns += 500;
    return mock_clock_ns;
}

#include "../../kernel-open/nvidia/uvm_pt_probe.h"

static unsigned int cases;

static void test_healthy_and_invalid(void)
{
    u64 rounds_ns[8] = { 0 };
    size_t i;

    /* Invalid args perform zero MMIO operations. */
    mock_reset();
    assert(nv_rs_pt_probe_run_rounds(NULL, rounds_ns, 5, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL) == 0);
    assert(nv_rs_pt_probe_run_rounds(mock_bar1, NULL, 5, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL) == 0);
    assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 0, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL) == 0);
    assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 9, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL) == 0);
    assert(mock_writeq_calls == 0 && mock_readq_calls == 0 && mock_memset_calls == 0);

    /* Healthy 5-round mode-4 run returns 1, populates all 5 rounds, and zeroes all 8 pages. */
    mock_reset();
    assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL) == 1);
    for (i = 0; i < 5; i++)
        assert(rounds_ns[i] == 500);
    assert(mock_writeq_calls == 5U * NV_RS_PT_PROBE_STORES + 16U);
    assert(mock_readq_calls == 5U + 16U + 16U);
    assert(mock_memset_calls == 1U);
    for (i = 0; i < MOCK_BAR1_BYTES; i++)
        assert(mock_bar1[i] == 0);
    cases += 10;
}

static void test_bus_loss_aborts_immediately(void)
{
    static const u64 loss_vals[3] = {
        ~0ULL,
        0x00000000ffffffffULL,
        0xffffffff00000000ULL,
    };
    size_t lv;

    /* 1. Bus loss on round 0 drain (read #1): aborts before round 1, canary, and cleanup. */
    for (lv = 0; lv < 3; lv++) {
        u64 rounds_ns[5] = { 99, 99, 99, 99, 99 };

        mock_reset();
        mock_fault_on_read = 1;
        mock_fault_val = loss_vals[lv];
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(mock_bus_lost_observed);
        assert(mock_writeq_calls == NV_RS_PT_PROBE_STORES);
        assert(mock_readq_calls == 1U);
        assert(mock_memset_calls == 0U);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        assert(rounds_ns[0] == 99 && rounds_ns[1] == 99);
        cases += 6;
    }

    /* 2. Bus loss on round 2 drain (read #3): rounds 3..4, canary, and cleanup never execute. */
    {
        u64 rounds_ns[5] = { 99, 99, 99, 99, 99 };

        mock_reset();
        mock_fault_on_read = 3;
        mock_fault_val = ~0ULL;
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(mock_bus_lost_observed);
        assert(rounds_ns[0] == 500 && rounds_ns[1] == 500 && rounds_ns[2] == 99);
        assert(mock_writeq_calls == 3U * NV_RS_PT_PROBE_STORES);
        assert(mock_readq_calls == 3U);
        assert(mock_memset_calls == 0U);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        cases += 6;
    }

    /* 3. Bus loss on canary first qword of page 3 (read #5 + 6 + 1 = #12):
     *    must NOT read page 3's last qword, pages 4..7, or run memset_io cleanup! */
    {
        u64 rounds_ns[5] = { 0 };

        mock_reset();
        mock_fault_on_read = 5U + 2U * 3U + 1U;
        mock_fault_val = ~0ULL;
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(mock_bus_lost_observed);
        assert(mock_readq_calls == mock_fault_on_read);
        assert(mock_memset_calls == 0U);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        cases += 5;
    }

    /* 4. Bus loss on canary last qword of page 5 (read #5 + 10 + 2 = #17):
     *    must NOT read pages 6..7 or run memset_io cleanup! */
    {
        u64 rounds_ns[5] = { 0 };

        mock_reset();
        mock_fault_on_read = 5U + 2U * 5U + 2U;
        mock_fault_val = 0xffffffff00000000ULL;
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(mock_bus_lost_observed);
        assert(mock_readq_calls == mock_fault_on_read);
        assert(mock_memset_calls == 0U);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        cases += 5;
    }

    /* 5. Bus loss during re-zero readback (page 2 first qword = read #5 + 16 + 5 = #26):
     *    must abort immediately with zero further reads! */
    {
        u64 rounds_ns[5] = { 0 };

        mock_reset();
        mock_fault_on_read = 5U + 16U + 2U * 2U + 1U;
        mock_fault_val = 0x00000000ffffffffULL;
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(mock_bus_lost_observed);
        assert(mock_readq_calls == mock_fault_on_read);
        assert(mock_memset_calls == 1U);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        cases += 5;
    }

    /* 6. Non-bus-loss canary bit flip: still cleans up via memset_zero and returns 0. */
    {
        u64 rounds_ns[5] = { 0 };

        mock_reset();
        mock_fault_on_read = 5U + 1U;
        mock_fault_val = 0xca4a000000000001ULL;
        assert(nv_rs_pt_probe_run_rounds(mock_bar1, rounds_ns, 5, 0x6a40000000000000ULL,
                                         0xca4a000000000000ULL) == 0);
        assert(!mock_bus_lost_observed);
        assert(mock_memset_calls == 1U);
        assert(mock_readq_calls == 5U + 16U + 16U);
        cases += 4;
    }
}

static void test_uvm_node_wiring(const char *path)
{
    FILE *f = fopen(path, "rb");
    long sz;
    char *buf;
    const char *fn;

    assert(f != NULL);
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc((size_t)sz + 1);
    assert(buf && fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    buf[sz] = 0;
    fclose(f);

    assert(strstr(buf, "#include \"uvm_pt_probe.h\"") != NULL);
    fn = strstr(buf, "int nv_rs_uvm_pt_probe_rounds(");
    assert(fn != NULL);
    assert(strstr(fn, "nv_rs_pt_probe_run_rounds(") != NULL);
    free(buf);
    cases += 3;
}

int main(int argc, char **argv)
{
    test_healthy_and_invalid();
    test_bus_loss_aborts_immediately();
    test_uvm_node_wiring(argc > 1 ? argv[1] : "kernel-open/nvidia/uvm_node.c");
    printf("uvm-pt-probe: PASS %u cases\n", cases);
    return 0;
}
