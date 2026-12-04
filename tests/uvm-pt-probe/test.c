/* Host tests of kernel-open/nvidia/uvm_pt_probe.h (BAR1 probe mode 4 AND optional
 * bar1_store_probe=1 diagnostic bus-loss abort). Verifies that observing bus loss
 * (0xffffffff in either 32-bit half or ~0ULL) on any burst drain, canary readback,
 * diagnostic readback, or re-zero readback aborts immediately with ZERO post-loss MMIO
 * writes, reads, or memsets (including zero cleanup memset_io writes). */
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
#define NV_RS_PT_PROBE_SPAN (256U * 1024U)
#define MOCK_BAR1_BYTES NV_RS_PT_PROBE_SPAN

static u8 mock_bar1[MOCK_BAR1_BYTES];
static u64 mock_vals512[512];
static u64 mock_sink;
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
    memset(mock_vals512, 0, sizeof(mock_vals512));
    mock_sink = 0;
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

static inline void nv_rs_pt_probe_memset_byte(void *io, u8 byte, size_t bytes)
{
    assert(io == mock_bar1 && bytes <= MOCK_BAR1_BYTES);
    if (mock_bus_lost_observed)
        mock_post_loss_memsets++;
    mock_memset_calls++;
    memset(io, byte, bytes);
}

static inline void nv_rs_pt_probe_memset_zero(void *io, size_t bytes)
{
    nv_rs_pt_probe_memset_byte(io, 0, bytes);
}

static inline void nv_rs_pt_probe_write_batch512(void *io, const u64 *vals)
{
    u32 i;

    for (i = 0; i < 512U; i++)
        nv_rs_pt_probe_writeq(io, (size_t)i * 8U, vals[i]);
}

static inline void nv_rs_pt_probe_wb_store(u64 *sink, u64 val)
{
    *sink = val;
}

static inline u64 nv_rs_pt_probe_wb_load(const u64 *src)
{
    return *src;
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
    for (i = 0; i < 8U * NV_RS_UVM_PT_PAGE; i++)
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

    /* 3. Bus loss on canary first qword of page 3: zero further reads, zero memset cleanup. */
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

    /* 4. Bus loss on canary last qword of page 5: zero further reads, zero memset cleanup. */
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

    /* 5. Bus loss during re-zero readback: zero further reads. */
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

static void test_diag_uc_and_wc_bus_loss(void)
{
    u64 stores_ns = 0, reads_ns = 0;
    struct nv_rs_pt_diag_wc_res res;
    u32 read_idx;

    /* Healthy UC diagnostic probe completes burst + 16 reads. */
    mock_reset();
    assert(nv_rs_pt_probe_diag_uc(mock_bar1, &stores_ns, &reads_ns));
    assert(stores_ns == 500 && reads_ns == 500);
    assert(mock_writeq_calls == NV_RS_PT_PROBE_STORES && mock_readq_calls == 17U);

    /* UC diagnostic bus loss at EVERY read (1 = burst drain, 2..17 = UC read loop):
     * aborts immediately with ZERO post-loss MMIO writes or reads. */
    for (read_idx = 1; read_idx <= 17U; read_idx++) {
        mock_reset();
        mock_fault_on_read = read_idx;
        mock_fault_val = (read_idx & 1U) ? ~0ULL : 0xffffffff00000000ULL;
        assert(!nv_rs_pt_probe_diag_uc(mock_bar1, &stores_ns, &reads_ns));
        assert(mock_bus_lost_observed);
        assert(mock_readq_calls == read_idx);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        cases += 2;
    }

    /* Healthy WC diagnostic probe completes all 13 read checkpoints and zeroes 256 KiB. */
    mock_reset();
    memset(&res, 0, sizeof(res));
    assert(nv_rs_pt_probe_diag_wc(mock_bar1, NV_RS_PT_PROBE_SPAN, mock_vals512, &mock_sink, &res));
    assert(mock_readq_calls == 13U && mock_memset_calls == 2U && res.check == 0);

    /* WC diagnostic bus loss at EVERY SINGLE ONE of its 13 read checkpoints:
     * 1..6 = 6 WC bursts, 7 = 4K 0x5a memset drain, 8 = stride burst drain,
     * 9 = batch512 drain, 10 = wbstore drain, 11 = wbload drain,
     * 12 = re-zero first qword, 13 = re-zero last qword.
     * Must abort immediately with ZERO post-loss writes, reads, or memsets! */
    for (read_idx = 1; read_idx <= 13U; read_idx++) {
        mock_reset();
        memset(&res, 0, sizeof(res));
        mock_fault_on_read = read_idx;
        mock_fault_val = (read_idx % 3U == 0U) ? 0x00000000ffffffffULL : ~0ULL;
        assert(!nv_rs_pt_probe_diag_wc(mock_bar1, NV_RS_PT_PROBE_SPAN, mock_vals512, &mock_sink,
                                       &res));
        assert(mock_bus_lost_observed);
        assert(mock_readq_calls == read_idx);
        assert(mock_post_loss_writes == 0U && mock_post_loss_reads == 0U &&
               mock_post_loss_memsets == 0U);
        if (read_idx < 12U)
            assert(mock_memset_calls <= (read_idx >= 7U ? 1U : 0U));
        cases += 3;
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
    assert(fn != NULL && strstr(fn, "nv_rs_pt_probe_run_rounds(") != NULL);
    fn = strstr(buf, "int nv_rs_uvm_pt_bar1_probe_uc(");
    assert(fn != NULL && strstr(fn, "nv_rs_pt_probe_diag_uc(") != NULL &&
           strstr(fn, "return -EIO;") != NULL);
    fn = strstr(buf, "int nv_rs_uvm_pt_bar1_probe_wc(");
    assert(fn != NULL && strstr(fn, "nv_rs_pt_probe_diag_wc(") != NULL &&
           strstr(fn, "rc = -EIO;") != NULL);
    free(buf);
    cases += 7;
}

int main(int argc, char **argv)
{
    test_healthy_and_invalid();
    test_bus_loss_aborts_immediately();
    test_diag_uc_and_wc_bus_loss();
    test_uvm_node_wiring(argc > 1 ? argv[1] : "kernel-open/nvidia/uvm_node.c");
    printf("uvm-pt-probe: PASS %u cases\n", cases);
    return 0;
}
