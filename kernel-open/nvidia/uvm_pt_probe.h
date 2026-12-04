/* SPDX-License-Identifier: GPL-2.0 */
#ifndef NV_RS_UVM_PT_PROBE_H
#define NV_RS_UVM_PT_PROBE_H

/*
 * Bus-loss-safe BAR1 store-probe helpers for uvm_node.c (uvm_pt_vidmem=3 and =4).
 *
 * Included by kernel-open/nvidia/uvm_node.c and by tests/uvm-pt-probe/test.c (host).
 * The includer supplies u8, u32, u64, size_t, bool, NV_RS_UVM_PT_PAGE, NV_RS_PT_PROBE_STORES,
 * and the MMIO/time hooks:
 *   nv_rs_pt_probe_writeq(void *io, size_t off, u64 val)
 *   nv_rs_pt_probe_readq(void *io, size_t off)
 *   nv_rs_pt_probe_mb(void)
 *   nv_rs_pt_probe_memset_byte(void *io, u8 byte, size_t bytes)
 *   nv_rs_pt_probe_memset_zero(void *io, size_t bytes)
 *   nv_rs_pt_probe_write_batch512(void *io, const u64 *vals)
 *   nv_rs_pt_probe_wb_store(u64 *sink, u64 val)
 *   nv_rs_pt_probe_wb_load(const u64 *src)
 *   nv_rs_pt_probe_now_ns(void)
 *
 * On observing PCIe bus loss (0xffffffff in either 32-bit half or ~0ULL) from any burst drain
 * or canary/zero readback, the probe aborts immediately and returns 0 with zero subsequent MMIO
 * operations (including zero cleanup writes).
 */

static inline bool nv_rs_pt_probe_bus_lost(u64 val)
{
    return val == ~0ULL || (u32)val == 0xffffffffU || (u32)(val >> 32) == 0xffffffffU;
}

static inline bool nv_rs_pt_probe_burst_checked(void *io, u32 stores, u32 stride, u64 val,
                                                u64 *out_ns)
{
    u64 t0 = nv_rs_pt_probe_now_ns();
    u64 drain;
    u32 i;

    for (i = 0; i < stores; i++)
        nv_rs_pt_probe_writeq(io, (size_t)i * stride, val + i);
    nv_rs_pt_probe_mb();
    drain = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(drain))
        return false;
    *out_ns = nv_rs_pt_probe_now_ns() - t0;
    return true;
}

static inline int nv_rs_pt_probe_run_rounds(void *io, u64 *round_ns, u32 rounds, u64 burst_seed,
                                            u64 canary_hi)
{
    int ok = 1;
    u32 i;

    if (!io || !round_ns || !rounds || rounds > 8U)
        return 0;
    for (i = 0; i < rounds; i++) {
        if (!nv_rs_pt_probe_burst_checked(io, NV_RS_PT_PROBE_STORES, 8U, burst_seed,
                                          &round_ns[i]))
            return 0;
    }
    for (i = 0; i < 8U; i++) {
        size_t page_off = (size_t)i * NV_RS_UVM_PT_PAGE;

        nv_rs_pt_probe_writeq(io, page_off, canary_hi | ((u64)i << 8));
        nv_rs_pt_probe_writeq(io, page_off + NV_RS_UVM_PT_PAGE - 8U,
                              canary_hi | 0xffULL | ((u64)i << 8));
    }
    nv_rs_pt_probe_mb();
    for (i = 0; i < 8U; i++) {
        size_t page_off = (size_t)i * NV_RS_UVM_PT_PAGE;
        u64 first = nv_rs_pt_probe_readq(io, page_off);
        u64 last;

        if (nv_rs_pt_probe_bus_lost(first))
            return 0;
        last = nv_rs_pt_probe_readq(io, page_off + NV_RS_UVM_PT_PAGE - 8U);
        if (nv_rs_pt_probe_bus_lost(last))
            return 0;
        if (first != (canary_hi | ((u64)i << 8)) ||
            last != (canary_hi | 0xffULL | ((u64)i << 8)))
            ok = 0;
    }
    nv_rs_pt_probe_memset_zero(io, 8U * NV_RS_UVM_PT_PAGE);
    nv_rs_pt_probe_mb();
    for (i = 0; i < 8U; i++) {
        size_t page_off = (size_t)i * NV_RS_UVM_PT_PAGE;
        u64 first = nv_rs_pt_probe_readq(io, page_off);
        u64 last;

        if (nv_rs_pt_probe_bus_lost(first))
            return 0;
        last = nv_rs_pt_probe_readq(io, page_off + NV_RS_UVM_PT_PAGE - 8U);
        if (nv_rs_pt_probe_bus_lost(last))
            return 0;
        if (first | last)
            ok = 0;
    }
    return ok;
}

/* Bus-loss-checked uncached half of bar1_store_probe=1: 4096 writeq burst + drain, then
 * 16 readq. Returns false immediately upon bus loss with zero further MMIO operations. */
static inline bool nv_rs_pt_probe_diag_uc(void *uc, u64 *out_stores_ns, u64 *out_reads_ns)
{
    u64 t0;
    u32 i;

    if (!nv_rs_pt_probe_burst_checked(uc, NV_RS_PT_PROBE_STORES, 8U, 0x5ac0000000000000ULL,
                                      out_stores_ns))
        return false;
    t0 = nv_rs_pt_probe_now_ns();
    for (i = 0; i < 16U; i++) {
        u64 val = nv_rs_pt_probe_readq(uc, (size_t)i * 8U);

        if (nv_rs_pt_probe_bus_lost(val))
            return false;
    }
    *out_reads_ns = nv_rs_pt_probe_now_ns() - t0;
    return true;
}

struct nv_rs_pt_diag_wc_res {
    u64 wc_burst[6];
    u64 wc_memset;
    u64 wc_stride;
    u64 run_batch;
    u64 run_wbstore;
    u64 run_wbload;
    u64 rezero;
    u64 check;
};

/* Bus-loss-checked write-combined half of bar1_store_probe=1: 6 WC bursts, 4 KiB memset,
 * 64-byte stride burst, 3x 512-store runs, and span re-zero + check. Returns false immediately
 * upon bus loss at any drain or readback with zero subsequent MMIO writes/reads/memsets. */
static inline bool nv_rs_pt_probe_diag_wc(void *io, size_t span_bytes, u64 *vals512, u64 *sink,
                                          struct nv_rs_pt_diag_wc_res *out)
{
    static const u32 bursts[6] = { 8U, 32U, 64U, 128U, 512U, NV_RS_PT_PROBE_STORES };
    u64 t0, drain, first, last;
    u32 k;

    for (k = 0; k < 6U; k++) {
        if (!nv_rs_pt_probe_burst_checked(io, bursts[k], 8U, 0xa5c0000000000000ULL,
                                          &out->wc_burst[k]))
            return false;
    }
    t0 = nv_rs_pt_probe_now_ns();
    nv_rs_pt_probe_memset_byte(io, 0x5a, NV_RS_UVM_PT_PAGE);
    nv_rs_pt_probe_mb();
    drain = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(drain))
        return false;
    out->wc_memset = nv_rs_pt_probe_now_ns() - t0;

    if (!nv_rs_pt_probe_burst_checked(io, NV_RS_PT_PROBE_STORES, 64U, 0x3cc0000000000000ULL,
                                      &out->wc_stride))
        return false;

    for (k = 0; k < 512U; k++)
        vals512[k] = 0x96c0000000000000ULL | k;
    t0 = nv_rs_pt_probe_now_ns();
    nv_rs_pt_probe_write_batch512(io, vals512);
    nv_rs_pt_probe_mb();
    drain = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(drain))
        return false;
    out->run_batch = nv_rs_pt_probe_now_ns() - t0;

    t0 = nv_rs_pt_probe_now_ns();
    for (k = 0; k < 512U; k++) {
        nv_rs_pt_probe_writeq(io, (size_t)k * 8U, 0x97c0000000000000ULL | k);
        nv_rs_pt_probe_wb_store(sink, k);
    }
    nv_rs_pt_probe_mb();
    drain = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(drain))
        return false;
    out->run_wbstore = nv_rs_pt_probe_now_ns() - t0;

    t0 = nv_rs_pt_probe_now_ns();
    for (k = 0; k < 512U; k++)
        nv_rs_pt_probe_writeq(io, (size_t)k * 8U, nv_rs_pt_probe_wb_load(&vals512[k]));
    nv_rs_pt_probe_mb();
    drain = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(drain))
        return false;
    out->run_wbload = nv_rs_pt_probe_now_ns() - t0;

    t0 = nv_rs_pt_probe_now_ns();
    nv_rs_pt_probe_memset_zero(io, span_bytes);
    nv_rs_pt_probe_mb();
    first = nv_rs_pt_probe_readq(io, 0);
    if (nv_rs_pt_probe_bus_lost(first))
        return false;
    last = nv_rs_pt_probe_readq(io, span_bytes - 8U);
    if (nv_rs_pt_probe_bus_lost(last))
        return false;
    out->check = first | last;
    out->rezero = nv_rs_pt_probe_now_ns() - t0;
    return true;
}

#endif
