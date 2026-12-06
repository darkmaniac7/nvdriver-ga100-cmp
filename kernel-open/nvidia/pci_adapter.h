/* SPDX-License-Identifier: GPL-2.0 */
#ifndef NV_RS_PCI_ADAPTER_H
#define NV_RS_PCI_ADAPTER_H
#ifndef NV_RS_PCI_HOST_FIXTURE
#include <linux/types.h>
#endif
struct pci_dev;
struct device;
struct nv_rs_pci;
/* Called only by this driver's PCI probe, after Linux has assigned ownership.
 * Does not initialize engines or claim CUDA readiness. */
int nv_rs_pci_open(struct pci_dev *pdev, struct nv_rs_pci **out);
bool nv_rs_pci_get(struct nv_rs_pci *pci);
void nv_rs_pci_put(struct nv_rs_pci *pci);
struct device *nv_rs_pci_device(struct nv_rs_pci *pci);
bool nv_rs_pci_is_removed(struct nv_rs_pci *pci);
/* Internal mapping metadata only. Caller retains the PCI lease throughout use;
 * mapped is this driver's kernel mapping, never a userspace-visible address,
 * and is valid only until remove (mark_removed unmaps BAR0 whatever leases remain). */
int nv_rs_pci_bar0_info(struct nv_rs_pci *,u64 *mapped,u64 *physical,u64 *bytes);
/* Caller quiesces engines/IRQs first. Unmaps BAR0/1/2, releases region 0 and
 * clears bus mastering and the enable synchronously, whatever leases remain: a
 * lease keeps struct nv_rs_pci (and the pci_dev) alive, not those resources.
 * Accessors fail with -ENODEV afterwards; the IRQ-context ones are RCU-guarded
 * against the BAR0 unmap. Process context only (sleeps). */
void nv_rs_pci_mark_removed(struct nv_rs_pci *pci);
/* NV_PMC_BOOT_42 (0x00000a00): ARCHITECTURE is bits 29:24, IMPLEMENTATION is 23:20
 * (stock nv_ref.h:153,170). Hopper=0x18, Ada=0x19, Blackwell1=0x1a, Blackwell2=0x1b, Rubin=0x1c. */
static inline bool nv_rs_boot42_sane(u32 boot42)
{
    return boot42 != 0u && boot42 != 0xffffffffu && (boot42 & 0xffff0000u) != 0xbadf0000u;
}
static inline u32 nv_rs_boot42_arch(u32 boot42)
{
    return (boot42 >> 24) & 0x3fu;
}
static inline bool nv_rs_boot42_is_hopper_plus(u32 boot42)
{
    u32 arch;
    if (!nv_rs_boot42_sane(boot42))
        return false;
    arch = nv_rs_boot42_arch(boot42);
    return arch == 0x18u || arch >= 0x1au;
}
/* Unified latch contract (N1/N2/N3/N5 + GA100 reconciliation):
 * - nv_rs_pci_mark_boot_dead latches the per-binding boot_dead errno (first errno sticks;
 *   non-negative becomes -EIO) AND sets the module-global per-BDF needs_flr mark so a
 *   device whose GSP/FSP stop could not be verified cannot be rebooted over live DMA.
 * - On Hopper+, setting a needs_flr mark pins THIS_MODULE via try_module_get so rmmod
 *   cannot silently drop an uncleared Hopper+ mark; module_put runs only when a
 *   driver-performed Hopper+ FLR returns 0 and passes the full post-FLR wait + BAR0 gate.
 * - nv_rs_pci_probe_prepare NEVER FLRs an unmarked BDF (zero FLR on clean loads). If a
 *   Hopper+ BDF is marked needs_flr, probe refuses unless hopper_probe_flr=1, in which case
 *   it verifies pre-FLR config 0x2B8 bit 24 == 0, sane Hopper+ BOOT_42, and FSP_BOOT_DONE == 0xff,
 *   then runs FLR + 2000 ms floor + VID poll (900 ms) + 0x2B8 poll (500 ms) + FSP_BOOT_DONE
 *   poll (5000 ms) + BOOT_42/WPR2_HI check before clearing needs_flr.
 * - At remove (before BAR0 unmap), nv_rs_pci_flr_and_gate_if_marked runs that same pre-FLR
 *   check + driver FLR + post-FLR wait/gate ONLY on marked Hopper+ BDFs with zero requested
 *   IRQ vectors, keeping p->bar0 NULL until the gate passes.
 * - Pre-Hopper (GA100) NEVER runs driver-initiated FLR in probe or remove: a pre-Hopper
 *   needs_flr mark does NOT pin THIS_MODULE, clears only when the module unloads, and
 *   requires an external PCI FLR before every insmod.
 * - pci_error_handlers.reset_done calls nv_rs_pci_log_reset_done (log-only; NEVER clears
 *   needs_flr on any architecture). */
void nv_rs_pci_set_hopper_plus(struct nv_rs_pci *pci, bool hopper_plus);
void nv_rs_pci_irq_inc(struct nv_rs_pci *pci);
void nv_rs_pci_irq_dec(struct nv_rs_pci *pci);
void nv_rs_pci_mark_boot_dead(struct nv_rs_pci *pci, int err);
int nv_rs_pci_boot_dead_err(struct nv_rs_pci *pci);
void nv_rs_pci_mark_needs_flr(struct nv_rs_pci *pci, int err);
int nv_rs_pci_needs_flr_bdf(struct pci_dev *pdev);
void nv_rs_pci_clear_needs_flr_bdf(struct pci_dev *pdev);
int nv_rs_pci_probe_prepare(struct pci_dev *pdev);
int nv_rs_pci_flr_and_gate_if_marked(struct nv_rs_pci *pci);
void nv_rs_pci_log_reset_done(struct nv_rs_pci *pci);
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
/* Problem #14 / Finding #12: Optional detach drain callback invoked before
 * synchronize_rcu()+pci_iounmap of BAR0 so GV100 uvm_bridge can wait for UVM
 * unregister and drain its poller. Returns true if safe to unmap BAR0. */
void nv_rs_pci_set_bar0_unmap_cb(bool (*cb)(void __iomem *bar0));
#endif
int nv_rs_pci_power_get(struct nv_rs_pci *pci);
void nv_rs_pci_power_put(struct nv_rs_pci *pci);
int nv_rs_pci_negotiate_dma(struct nv_rs_pci *pci, unsigned int bits);
int nv_rs_pci_dma_acquire(struct nv_rs_pci *pci, unsigned int bits);
void nv_rs_pci_dma_release(struct nv_rs_pci *pci);
int nv_rs_pci_bus_master(struct nv_rs_pci *pci, bool enable);
/* Process-context metadata lookup only; acquires/releases the target PCI ref.
 * Inputs stay wide until validated, before PCI_DEVFN can truncate them. */
int nv_rs_pci_function_present(struct nv_rs_pci *pci, u32 domain, u32 bus,
                               u32 slot, u32 function, bool *present);
/* Read-only target config access. Missing target is ENOENT, disconnected owner
 * or target ENODEV, PCI read failure EIO. A successful ffffffff is a value. */
int nv_rs_pci_read_config32(struct nv_rs_pci *pci, u32 domain, u32 bus,
                           u32 slot, u32 function, u32 offset, u32 *value);
/* Read-only config dword access on the owned GPU PCI device itself. */
int nv_rs_pci_self_read_config32(struct nv_rs_pci *pci, u32 offset, u32 *value);
int nv_rs_pci_bar2_map(struct nv_rs_pci *pci, u64 bytes);
void nv_rs_pci_bar2_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar2_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar2_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_bar1_bytes(struct nv_rs_pci *pci, u64 *bytes);
int nv_rs_pci_bar1_map(struct nv_rs_pci *pci, u64 offset, u64 bytes);
void nv_rs_pci_bar1_unmap(struct nv_rs_pci *pci);
int nv_rs_pci_bar1_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_bar1_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_read32(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32(struct nv_rs_pci *pci, u64 offset, u32 value);
/* Hardirq callers hold a PCI lease; close/synchronize IRQs before remove. After
 * remove they return -ENODEV (each access is one RCU read-side section, and BAR0
 * is unmapped only after a grace period). No sleeping or register-RMW
 * serialization is provided by these primitives. */
int nv_rs_pci_read32_irq(struct nv_rs_pci *pci, u64 offset, u32 *value);
int nv_rs_pci_write32_irq(struct nv_rs_pci *pci, u64 offset, u32 value);
int nv_rs_pci_rearm_msi_irq(struct nv_rs_pci *pci);
unsigned long nv_rs_pci_timer_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_timer_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
void nv_rs_pci_context_wc_flush(void);
unsigned long nv_rs_pci_context_irq_lock(struct nv_rs_pci *pci);
void nv_rs_pci_context_irq_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_mutex_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_mutex_unlock(struct nv_rs_pci *pci, unsigned long flags);
unsigned long nv_rs_pci_pmu_dmem_lock(struct nv_rs_pci *pci);
void nv_rs_pci_pmu_dmem_unlock(struct nv_rs_pci *pci, unsigned long flags);
int nv_rs_pci_flush32(struct nv_rs_pci *pci, u64 offset, u32 *value);
/* Inputs for GSP-RM GspSystemInfo (580.178.04 rpcGspSetSystemInfo_v17_00). Mirrored by
 * RawPciSysinfo in src/nvidia/kernel/gsp_bringup.rs; keep both layouts identical (128 bytes). */
struct nv_rs_pci_sysinfo {
    u64 bar0_phys, bar0_bytes;
    u64 bar1_phys, bar1_bytes;
    u64 bar2_phys, bar2_bytes;
    u32 domain, bus, slot, function;
    u16 vendor, device, subvendor, subdevice;
    u8  revision, is_primary, bar0_64bit, flr_supported;
    u32 link_cap;
    u32 total_vfs, first_vf_offset;
    u64 vf_bar0, vf_bar1, vf_bar2;
    u64 max_user_va;
    u8  vf_bar1_64bit, vf_bar2_64bit, upstream_valid, behind_bridge;
    u8  upstream_l0s_unsupported, upstream_l1_unsupported, hypervisor_type, is_passthru;
};
int nv_rs_pci_gsp_sysinfo(struct nv_rs_pci *pci, struct nv_rs_pci_sysinfo *out);
struct nv_rs_p2p_topo {
    u16 host_vendor;
    u16 host_device;
    u16 host_subvendor;
    u16 host_subdevice;
    u16 root_vendor;
    u16 root_device;
    u32 switch_key;
    u8  root_valid;
    u8  acs_redirect;
    u8  iommu_mode;
    u8  cpu_vendor;
    u16 cpu_family;
    u8  hypervisor_type;
    u8  hypervisor_present;
};
u8 nv_rs_p2p_classify_iommu_domain(bool has_domain, u32 domain_type, u32 identity_type);
u8 nv_rs_p2p_classify_hv_sig(const char sig[12]);
void nv_rs_p2p_classify_hypervisor(bool cpu_has_hv, const char (*sigs)[12], size_t n_sigs,
                                   u8 *hv_type_out, u8 *hv_present_out);
u8 nv_rs_p2p_classify_acs_bits(u16 acs_ctrl, bool is_root_port, u16 rr_bit, u16 cr_bit,
                               u16 uf_bit);
bool nv_rs_enable_resizable_bar(void);
int nv_rs_pci_p2p_topology(struct pci_dev *pdev, struct nv_rs_p2p_topo *out);
int nv_rs_pci_lease_p2p_topology(struct nv_rs_pci *pci, struct nv_rs_p2p_topo *out);
#endif
