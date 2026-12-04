/* SPDX-License-Identifier: GPL-2.0 */
/* The uvm_pt_vidmem rules of uvm_node.c, free of kernel headers so that tests/uvm-pt-mode can
 * hold them against their Rust twins (src/nvidia/src/uvm/pt_pool.rs PtVidmemRequest::from_param,
 * resolved_at_load and pool_possible; tools/test_pci_bridge.sh runs that check). */
#ifndef NV_RS_UVM_PT_MODE_H
#define NV_RS_UVM_PT_MODE_H

/* What the Rust side is given (nv_rs_uvm_pt_vidmem_mode): 0 to 2 a mode, 3 auto, 4 auto on
 * GA100 only (median BAR1 store), above 4: 0. */
static inline unsigned int nv_rs_uvm_pt_vidmem_clamp(unsigned int raw)
{
    return raw <= 4U ? raw : 0U;
}

/* uvm_pt_vidmem_resolved at module load: the explicit mode; for auto (3 or 4), 0 under a
 * hypervisor (known before any probe), else 3 or 4 until the first pool decision of the load. */
static inline unsigned int nv_rs_uvm_pt_resolved_at_load(unsigned int raw, int hypervisor)
{
    unsigned int mode = nv_rs_uvm_pt_vidmem_clamp(raw);

    return (mode == 3U || mode == 4U) ? (hypervisor ? 0U : mode) : mode;
}

/* Whether a load with uvm_pt_vidmem = raw can hold a page-table pool chunk, so that every GSP
 * teardown path must retire it (nv_rs_uvm_pt_pool_shutdown returns early where it cannot): a
 * VRAM mode or auto, or the fb_carve_top_down placebo at uvm_pt_vidmem=0 (carve: that parameter
 * is 1). */
static inline int nv_rs_uvm_pt_pool_possible(unsigned int raw, int carve)
{
    return nv_rs_uvm_pt_vidmem_clamp(raw) != 0U || carve;
}

#endif
