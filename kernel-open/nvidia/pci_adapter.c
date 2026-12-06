// SPDX-License-Identifier: GPL-2.0
/* Linux ownership/access adapter. GPU algorithms and ordering live in Rust. */
#ifdef NV_RS_PCI_HOST_FIXTURE
#include "pci_mock.h"
#else
#include <linux/pci.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/version.h>
#include <generated/utsrelease.h>
#include <linux/bitops.h>
#include <linux/string.h>
#include <linux/io.h>
#include <linux/slab.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <linux/rcupdate.h>
#include <linux/kref.h>
#include <linux/atomic.h>
#include <linux/dma-mapping.h>
#include <linux/pm_runtime.h>
#include <linux/iommu.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#if defined(CONFIG_X86)
#include <asm/cpufeature.h>
#include <asm/processor.h>
#endif
#endif
#include "pci_adapter.h"
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
static bool enable_resizable_bar = true;
module_param(enable_resizable_bar, bool, 0444);
MODULE_PARM_DESC(enable_resizable_bar, "Automatically resize PCIe BAR1 to the largest supported ReBAR aperture (default: 1)");
static bool hopper_probe_flr = false;
module_param(hopper_probe_flr, bool, 0444);
MODULE_PARM_DESC(hopper_probe_flr, "Allow driver FLR + full post-FLR wait/gate during probe ONLY on marked Hopper+ BDFs (default: 0)");
#elif defined(NV_RS_PCI_HOST_FIXTURE)
static bool hopper_probe_flr = false;
#endif
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
bool nv_rs_enable_resizable_bar(void)
{
    return enable_resizable_bar;
}

static int nv_rs_pci_resize_bar1(struct pci_dev *pdev, int bar_size)
{
#if defined(NV_RS_PCI_RESIZE_EXCLUDE_BARS) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 19, 0)
    return pci_resize_resource(pdev, 1, bar_size, 0);
#else
    return pci_resize_resource(pdev, 1, bar_size);
#endif
}
#else
bool nv_rs_enable_resizable_bar(void)
{
    return false;
}
#endif
#define NV_RS_NEEDS_FLR_SLOTS 32

struct nv_rs_needs_flr_entry {
    bool used;
    bool hopper_plus;
    bool holds_mod_ref;
    u32 domain;
    u8 bus;
    u8 devfn;
    int err;
};

static struct nv_rs_needs_flr_entry nv_rs_needs_flr_table[NV_RS_NEEDS_FLR_SLOTS];
static bool nv_rs_needs_flr_overflow;
static bool nv_rs_needs_flr_overflow_mod_ref;
#ifdef NV_RS_PCI_HOST_FIXTURE
static struct mutex nv_rs_needs_flr_lock;
#else
static DEFINE_MUTEX(nv_rs_needs_flr_lock);
#endif

static bool nv_rs_pci_dev_bdf(const struct pci_dev *pdev, u32 *domain, u8 *bus, u8 *devfn)
{
    if (!pdev)
        return false;
#ifdef NV_RS_PCI_HOST_FIXTURE
    *domain = pdev->domain;
    *bus = (u8)pdev->bus;
    *devfn = (u8)PCI_DEVFN(pdev->slot, pdev->function);
    return true;
#else
    if (!pdev->bus)
        return false;
    *domain = (u32)pci_domain_nr(pdev->bus);
    *bus = pdev->bus->number;
    *devfn = pdev->devfn;
    return true;
#endif
}

static void nv_rs_pci_mark_needs_flr_bdf_flags(struct pci_dev *pdev, int err, bool hopper_plus)
{
    u32 domain;
    u8 bus, devfn;
    int latched = (err < 0) ? err : -EIO;
    unsigned int i;
    int free_idx = -1;
    bool take_mod_ref = false;

    if (!nv_rs_pci_dev_bdf(pdev, &domain, &bus, &devfn))
        return;
    mutex_lock(&nv_rs_needs_flr_lock);
    for (i = 0; i < NV_RS_NEEDS_FLR_SLOTS; i++) {
        struct nv_rs_needs_flr_entry *e = &nv_rs_needs_flr_table[i];
        if (e->used && e->domain == domain && e->bus == bus && e->devfn == devfn) {
            if (!e->err)
                e->err = latched;
            if (hopper_plus) {
                e->hopper_plus = true;
                if (!e->holds_mod_ref) {
                    if (try_module_get(THIS_MODULE))
                        e->holds_mod_ref = true;
                }
            }
            mutex_unlock(&nv_rs_needs_flr_lock);
            return;
        }
        if (!e->used && free_idx < 0)
            free_idx = (int)i;
    }
    if (free_idx >= 0) {
        struct nv_rs_needs_flr_entry *e = &nv_rs_needs_flr_table[free_idx];
        e->used = true;
        e->hopper_plus = hopper_plus;
        e->holds_mod_ref = false;
        e->domain = domain;
        e->bus = bus;
        e->devfn = devfn;
        e->err = latched;
        if (hopper_plus && try_module_get(THIS_MODULE))
            e->holds_mod_ref = true;
    } else {
        nv_rs_needs_flr_overflow = true;
        if (hopper_plus && !nv_rs_needs_flr_overflow_mod_ref)
            take_mod_ref = true;
        if (take_mod_ref && try_module_get(THIS_MODULE))
            nv_rs_needs_flr_overflow_mod_ref = true;
    }
    mutex_unlock(&nv_rs_needs_flr_lock);
}

static int nv_rs_pci_lookup_needs_flr_bdf(struct pci_dev *pdev, bool *out_hopper_plus)
{
    u32 domain;
    u8 bus, devfn;
    int err = 0;
    bool hp = false;
    unsigned int i;

    if (out_hopper_plus)
        *out_hopper_plus = false;
    if (!nv_rs_pci_dev_bdf(pdev, &domain, &bus, &devfn))
        return 0;
    mutex_lock(&nv_rs_needs_flr_lock);
    for (i = 0; i < NV_RS_NEEDS_FLR_SLOTS; i++) {
        const struct nv_rs_needs_flr_entry *e = &nv_rs_needs_flr_table[i];
        if (e->used && e->domain == domain && e->bus == bus && e->devfn == devfn) {
            err = e->err ? e->err : -EIO;
            hp = e->hopper_plus;
            break;
        }
    }
    if (!err && nv_rs_needs_flr_overflow)
        err = -EIO;
    mutex_unlock(&nv_rs_needs_flr_lock);
    if (out_hopper_plus)
        *out_hopper_plus = hp;
    return err;
}

int nv_rs_pci_needs_flr_bdf(struct pci_dev *pdev)
{
    return nv_rs_pci_lookup_needs_flr_bdf(pdev, NULL);
}

void nv_rs_pci_clear_needs_flr_bdf(struct pci_dev *pdev)
{
    u32 domain;
    u8 bus, devfn;
    unsigned int i;
    bool put_mod_ref = false;

    if (!nv_rs_pci_dev_bdf(pdev, &domain, &bus, &devfn))
        return;
    mutex_lock(&nv_rs_needs_flr_lock);
    for (i = 0; i < NV_RS_NEEDS_FLR_SLOTS; i++) {
        struct nv_rs_needs_flr_entry *e = &nv_rs_needs_flr_table[i];
        if (e->used && e->domain == domain && e->bus == bus && e->devfn == devfn) {
            put_mod_ref = e->holds_mod_ref;
            e->used = false;
            e->hopper_plus = false;
            e->holds_mod_ref = false;
            e->err = 0;
            break;
        }
    }
    mutex_unlock(&nv_rs_needs_flr_lock);
    if (put_mod_ref)
        module_put(THIS_MODULE);
}

#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
static DEFINE_MUTEX(nv_rs_bar0_unmap_cb_lock);
static bool (*nv_rs_bar0_unmap_cb)(void __iomem *bar0);

void nv_rs_pci_set_bar0_unmap_cb(bool (*cb)(void __iomem *bar0))
{
    mutex_lock(&nv_rs_bar0_unmap_cb_lock);
    nv_rs_bar0_unmap_cb = cb;
    mutex_unlock(&nv_rs_bar0_unmap_cb_lock);
}
EXPORT_SYMBOL(nv_rs_pci_set_bar0_unmap_cb);
#endif

#define NV_RS_REG_PMC_BOOT_42          0x00000a00u
#define NV_RS_REG_WPR2_ADDR_HI         0x001fa828u
#define NV_RS_REG_FSP_DONE_GH100       0x000200bcu
#define NV_RS_REG_FSP_DONE_GB202       0x00ad00bcu
#define NV_RS_FSP_BOOT_DONE_SUCCESS    0x000000ffu
#define NV_RS_PCFG_BAR_FIREWALL_REG    0x000002b8u
#define NV_RS_PCFG_BAR_FIREWALL_ENGAGE (1u << 24)
#define NV_RS_FLR_FLOOR_MS             2000u
#define NV_RS_FLR_VID_BUDGET_MS        900u
#define NV_RS_FLR_FW_BUDGET_MS         500u
#define NV_RS_FLR_FSP_BUDGET_MS        5000u
#define NV_RS_FLR_POLL_STEP_MS         10u

static inline bool nv_rs_pri_or_bus_err(u32 val)
{
    return val == 0xffffffffu || (val & 0xffff0000u) == 0xbadf0000u;
}

static inline bool nv_rs_is_sec_fault_val(u32 val)
{
    return (val & 0xffffff00u) == 0xbadf0200u;
}

static inline u32 nv_rs_fsp_boot_done_reg(u32 boot42)
{
    return (nv_rs_boot42_arch(boot42) == 0x1bu) ? NV_RS_REG_FSP_DONE_GB202
                                                : NV_RS_REG_FSP_DONE_GH100;
}

static inline u64 nv_rs_now_ms(void)
{
#ifdef NV_RS_PCI_HOST_FIXTURE
    return mock_slept_ms;
#else
    return (u64)ktime_to_ms(ktime_get_boottime());
#endif
}

static int nv_rs_bar0_rd32_checked(void __iomem *bar0, resource_size_t len, u32 off, u32 *out)
{
    if (!bar0 || !out || (u64)off + 4ull > (u64)len)
        return -ERANGE;
#ifdef NV_RS_PCI_HOST_FIXTURE
    if (mock_flr_calls > 0 && mock_slept_ms < mock_bar0_read_min_slept_ms)
        mock_bar0_read_min_slept_ms = mock_slept_ms;
    if ((u64)off + 4ull <= sizeof(mmio))
        *out = readl((const u8 __iomem *)bar0 + off);
    else
        *out = nv_rs_mock_high_bar0_read(off);
#else
    *out = readl((const u8 __iomem *)bar0 + off);
#endif
    return 0;
}

struct nv_rs_flr_gate_report {
    u32 elapsed_ms;
    u32 first_cfg2b8;
    u32 first_fsp_done;
    u32 boot42;
    u32 wpr2_hi;
    u32 fsp_done;
    bool firewall_clear;
};

/* N2 pre-FLR check on Hopper+: require PCI config 0x2B8 bit 24 clear (BAR firewall
 * disengaged) before touching BAR0, then require sane Hopper+ BOOT_42 and FSP_BOOT_DONE==0xff.
 * Never FLRs a firewalled, mid-boot, or SEC_FAULT GPU. */
static int nv_rs_hopper_pre_flr_check(struct pci_dev *pdev, void __iomem *bar0,
                                      resource_size_t len, u32 *out_boot42,
                                      u32 *out_cfg2b8, u32 *out_fsp_done,
                                      bool *out_firewall_clear)
{
    u32 cfg2b8 = 0xffffffffu, b42 = 0, fsp_done = 0;
    int rc;

    if (out_boot42) *out_boot42 = 0;
    if (out_cfg2b8) *out_cfg2b8 = 0xffffffffu;
    if (out_fsp_done) *out_fsp_done = 0;
    if (out_firewall_clear) *out_firewall_clear = false;

    rc = pci_read_config_dword(pdev, NV_RS_PCFG_BAR_FIREWALL_REG, &cfg2b8);
    if (out_cfg2b8) *out_cfg2b8 = cfg2b8;
    if (rc || cfg2b8 == 0xffffffffu || (cfg2b8 & NV_RS_PCFG_BAR_FIREWALL_ENGAGE))
        return -EIO;
    if (out_firewall_clear) *out_firewall_clear = true;

    rc = nv_rs_bar0_rd32_checked(bar0, len, NV_RS_REG_PMC_BOOT_42, &b42);
    if (out_boot42) *out_boot42 = b42;
    if (rc || !nv_rs_boot42_sane(b42))
        return -ENODEV;
    if (!nv_rs_boot42_is_hopper_plus(b42))
        return -EOPNOTSUPP;

    rc = nv_rs_bar0_rd32_checked(bar0, len, nv_rs_fsp_boot_done_reg(b42), &fsp_done);
    if (out_fsp_done) *out_fsp_done = fsp_done;
    if (rc || fsp_done != NV_RS_FSP_BOOT_DONE_SUCCESS)
        return -EBUSY;

    return 0;
}

/* Issues PCIe FLR with bus mastering cleared and config state saved/restored.
 * Sets *flr_attempted=true once pcie_reset_flr is invoked so callers always observe
 * the mandatory post-FLR wait floor before returning. */
static int nv_rs_pci_do_flr(struct pci_dev *pdev, bool *flr_attempted)
{
    int rc;

    if (flr_attempted)
        *flr_attempted = false;
    pci_clear_master(pdev);
    rc = pci_save_state(pdev);
    if (rc)
        return rc;
    if (flr_attempted)
        *flr_attempted = true;
    rc = pcie_reset_flr(pdev, false);
    pci_restore_state(pdev);
    return rc;
}

/* N1 + N2 post-FLR wait and read-only BAR0 gate for Hopper+:
 * 1. Mandatory 2,000 ms floor (always enforced if FLR was attempted, even on error).
 * 2. Poll PCI config vendor ID until 0x10de (up to 900 ms).
 * 3. Poll PCI config 0x2B8 until != 0xffffffff and bit 24 == 0 (up to 500 ms).
 * 4. ONLY AFTER steps 1-3 pass, map BAR0 (if caller passed NULL) and poll FSP_BOOT_DONE
 *    through EVERY value != 0xff for the full 5,000 ms budget (never abort early on 0xbadf).
 * 5. ONLY AFTER FSP_BOOT_DONE == 0xff, verify BOOT_42 sane/matching and WPR2_HI[31:4] == 0. */
static int nv_rs_hopper_post_flr_wait_and_gate(struct pci_dev *pdev,
                                               void __iomem *existing_bar0,
                                               resource_size_t len,
                                               u32 expected_boot42,
                                               int flr_rc,
                                               struct nv_rs_flr_gate_report *rep)
{
    u64 start_ms = nv_rs_now_ms();
    void __iomem *bar0 = existing_bar0;
    bool mapped_here = false;
    u16 vid = 0xffffu;
    u32 cfg2b8 = 0xffffffffu, fsp_done = 0, b42 = 0, wpr2_hi = 0;
    u32 fsp_reg = nv_rs_fsp_boot_done_reg(expected_boot42);
    unsigned int waited;
    int rc;

    memset(rep, 0, sizeof(*rep));
    rep->first_cfg2b8 = 0xffffffffu;

    /* Step 1: Mandatory 2,000 ms floor after FLR before any config/BAR0 polling. */
    msleep(NV_RS_FLR_FLOOR_MS);
    if (flr_rc) {
        rc = -EIO;
        goto out;
    }

    /* Step 2: Poll PCI config vendor ID until 0x10de (up to 900 ms). */
    rc = -ETIMEDOUT;
    for (waited = 0; waited <= NV_RS_FLR_VID_BUDGET_MS; waited += NV_RS_FLR_POLL_STEP_MS) {
        if (pci_read_config_word(pdev, PCI_VENDOR_ID, &vid) == 0 && vid == 0x10deu) {
            rc = 0;
            break;
        }
        if (waited < NV_RS_FLR_VID_BUDGET_MS)
            msleep(NV_RS_FLR_POLL_STEP_MS);
    }
    if (rc)
        goto out;

    /* Step 3: Poll PCI config 0x2B8 until != 0xffffffff and bit 24 == 0 (up to 500 ms). */
    rc = -ETIMEDOUT;
    for (waited = 0; waited <= NV_RS_FLR_FW_BUDGET_MS; waited += NV_RS_FLR_POLL_STEP_MS) {
        int crc = pci_read_config_dword(pdev, NV_RS_PCFG_BAR_FIREWALL_REG, &cfg2b8);
        if (waited == 0)
            rep->first_cfg2b8 = crc ? 0xffffffffu : cfg2b8;
        if (!crc && cfg2b8 != 0xffffffffu && !(cfg2b8 & NV_RS_PCFG_BAR_FIREWALL_ENGAGE)) {
            rep->firewall_clear = true;
            rc = 0;
            break;
        }
        if (waited < NV_RS_FLR_FW_BUDGET_MS)
            msleep(NV_RS_FLR_POLL_STEP_MS);
    }
    if (rc)
        goto out;

    /* Step 4: Map BAR0 only after device-on-bus and firewall disengage, then poll
     * FSP_BOOT_DONE through every value != 0xff for the full 5,000 ms budget. */
    if (!bar0) {
        bar0 = pci_iomap(pdev, 0, 0);
        if (!bar0) {
            rc = -ENOMEM;
            goto out;
        }
        mapped_here = true;
    }

    rc = -ETIMEDOUT;
    for (waited = 0; waited <= NV_RS_FLR_FSP_BUDGET_MS; waited += NV_RS_FLR_POLL_STEP_MS) {
        int brc = nv_rs_bar0_rd32_checked(bar0, len, fsp_reg, &fsp_done);
        if (waited == 0)
            rep->first_fsp_done = brc ? 0xffffffffu : fsp_done;
        rep->fsp_done = brc ? 0xffffffffu : fsp_done;
        if (!brc && fsp_done == NV_RS_FSP_BOOT_DONE_SUCCESS) {
            rc = 0;
            break;
        }
        if (waited < NV_RS_FLR_FSP_BUDGET_MS)
            msleep(NV_RS_FLR_POLL_STEP_MS);
    }
    if (rc)
        goto out;

    /* Step 5: Only after FSP_BOOT_DONE == 0xff, read and verify BOOT_42 and WPR2_HI. */
    rc = nv_rs_bar0_rd32_checked(bar0, len, NV_RS_REG_PMC_BOOT_42, &b42);
    rep->boot42 = b42;
    if (rc || !nv_rs_boot42_sane(b42) || (expected_boot42 && b42 != expected_boot42)) {
        rc = -EIO;
        goto out;
    }

    rc = nv_rs_bar0_rd32_checked(bar0, len, NV_RS_REG_WPR2_ADDR_HI, &wpr2_hi);
    rep->wpr2_hi = wpr2_hi;
    if (rc || nv_rs_pri_or_bus_err(wpr2_hi)) {
        rc = -EIO;
        goto out;
    }
    if ((wpr2_hi >> 4) != 0u) {
        rc = -EBUSY;
        goto out;
    }
    rc = 0;

out:
    if (mapped_here && bar0)
        pci_iounmap(pdev, bar0);
    {
        u64 now_ms = nv_rs_now_ms();
        rep->elapsed_ms = (now_ms >= start_ms) ? (u32)(now_ms - start_ms) : 0u;
    }
    return rc;
}

/* Pure P2P topology classifiers compiled in both kernel and host pci-mock (F15, N4). */
u8 nv_rs_p2p_classify_iommu_domain(bool has_domain, u32 domain_type, u32 identity_type)
{
    if (!has_domain)
        return 0;
    return (domain_type == identity_type) ? 1u : 2u;
}

u8 nv_rs_p2p_classify_hv_sig(const char sig[12])
{
    if (!sig)
        return 4u;
    if (memcmp(sig, "XenVMMXenVMM", 12) == 0)
        return 0u;
    if (memcmp(sig, "VMwareVMware", 12) == 0)
        return 1u;
    if (memcmp(sig, "Microsoft Hv", 12) == 0)
        return 2u;
    if (memcmp(sig, "KVMKVMKVM\0\0\0", 12) == 0)
        return 3u;
    return 4u;
}

void nv_rs_p2p_classify_hypervisor(bool cpu_has_hv, const char (*sigs)[12], size_t n_sigs,
                                   u8 *hv_type_out, u8 *hv_present_out)
{
    u8 hv = 4u;
    size_t i;

    if (hv_present_out)
        *hv_present_out = cpu_has_hv ? 1u : 0u;
    if (cpu_has_hv && sigs) {
        for (i = 0; i < n_sigs; i++) {
            u8 found = nv_rs_p2p_classify_hv_sig(sigs[i]);
            if (found < 4u) {
                hv = found;
                break;
            }
        }
    }
    if (hv_type_out)
        *hv_type_out = hv;
}

u8 nv_rs_p2p_classify_acs_bits(u16 acs_ctrl, bool is_root_port, u16 rr_bit, u16 cr_bit,
                               u16 uf_bit)
{
    if ((acs_ctrl & (rr_bit | cr_bit | uf_bit)) == 0)
        return 0u;
    return is_root_port ? 1u : 3u;
}

#ifndef NV_RS_PCI_HOST_FIXTURE
static void nv_rs_log_invalid_boot42(struct pci_dev *pdev, const char *ctx,
                                     u32 boot42, bool firewall_known_clear, u32 cfg2b8)
{
    /* L1: Print SEC_FAULT ONLY when BAR firewall 0x2B8 bit 24 is confirmed clear AND
     * boot42 is 0xbadf02xx; never print SEC_FAULT or raw 0xbadf0200 on firewalled reads. */
    if (firewall_known_clear && nv_rs_is_sec_fault_val(boot42)) {
        dev_err(&pdev->dev,
                "%s: PMC_BOOT_42=0x%08x (SEC_FAULT, cfg2b8=0x%08x); refusing FLR\n",
                ctx, boot42, cfg2b8);
    } else if (!firewall_known_clear && (cfg2b8 & NV_RS_PCFG_BAR_FIREWALL_ENGAGE)) {
        dev_err(&pdev->dev,
                "%s: BAR firewall active (cfg2b8=0x%08x); refusing FLR\n",
                ctx, cfg2b8);
    } else if (nv_rs_is_sec_fault_val(boot42)) {
        dev_err(&pdev->dev,
                "%s: PMC_BOOT_42 unreadable (cfg2b8=0x%08x); refusing FLR\n",
                ctx, cfg2b8);
    } else {
        dev_err(&pdev->dev,
                "%s: PMC_BOOT_42=0x%08x invalid; refusing FLR\n",
                ctx, boot42);
    }
}
#endif

/* N1 + N2 + N5: Run in nv_rs_probe BEFORE ReBAR resize and BEFORE any FSP message.
 * - NEVER FLRs an unmarked BDF (zero probe FLR on clean loads on all architectures).
 * - If BDF is marked needs_flr:
 *   - Pre-Hopper (GA100) or default hopper_probe_flr=0: refuse immediately with ZERO FLR
 *     and zero BAR0 reads.
 *   - Hopper+ with hopper_probe_flr=1: verify pre-FLR 0x2B8 clear + sane Hopper+ BOOT_42 +
 *     FSP_BOOT_DONE==0xff, then execute FLR + N1/N2 post-FLR waits + BAR0 gate, clearing
 *     needs_flr (+ module_put) ONLY if FLR returned 0 and the full gate passed.
 * - If BDF is unmarked: verify PMC_BOOT_42 is sane (refusing dead/SEC_FAULT without FLR)
 *   and return 0 with ZERO FLR. */
int nv_rs_pci_probe_prepare(struct pci_dev *pdev)
{
#ifdef NV_RS_PCI_TEST_EDU
    (void)pdev;
    return 0;
#else
    void __iomem *bar0;
    resource_size_t bar0_len;
    u32 boot42 = 0, cfg2b8 = 0xffffffffu, fsp_done = 0;
    bool marked_hopper_plus = false, firewall_clear = false, flr_attempted = false;
    struct nv_rs_flr_gate_report rep;
    int latched, flr_rc, rc;

    if (!pdev)
        return -EINVAL;
    if (!(pci_resource_flags(pdev, 0) & IORESOURCE_MEM) ||
        !pci_resource_start(pdev, 0) || pci_resource_len(pdev, 0) < 0xa04)
        return -ENXIO;
    bar0_len = pci_resource_len(pdev, 0);

    latched = nv_rs_pci_lookup_needs_flr_bdf(pdev, &marked_hopper_plus);
    if (latched && (!marked_hopper_plus || !hopper_probe_flr)) {
#ifndef NV_RS_PCI_HOST_FIXTURE
        dev_err(&pdev->dev,
                "refusing probe: BDF is marked needs_flr (%d); driver FLR recovery %s\n",
                latched,
                marked_hopper_plus ? "disabled (hopper_probe_flr=0)" : "unsupported on pre-Hopper");
#endif
        return latched;
    }

    if (latched && marked_hopper_plus) {
        /* N2: Check BAR firewall 0x2B8 BEFORE mapping/touching BAR0 on marked Hopper+. */
        rc = pci_read_config_dword(pdev, NV_RS_PCFG_BAR_FIREWALL_REG, &cfg2b8);
        if (rc || cfg2b8 == 0xffffffffu || (cfg2b8 & NV_RS_PCFG_BAR_FIREWALL_ENGAGE)) {
#ifndef NV_RS_PCI_HOST_FIXTURE
            dev_err(&pdev->dev,
                    "refusing Hopper+ probe FLR: BAR firewall active or unreadable (cfg2b8=0x%08x); keeping needs_flr\n",
                    cfg2b8);
#endif
            return -EIO;
        }
    }

    rc = pci_enable_device_mem(pdev);
    if (rc)
        return rc;
    bar0 = pci_iomap(pdev, 0, 0);
    if (!bar0) {
        pci_disable_device(pdev);
        return -ENOMEM;
    }

    if (!latched) {
        /* Clean (unmarked) load: read-only BOOT_42 sanity check ONLY; NEVER FLR. */
        rc = nv_rs_bar0_rd32_checked(bar0, bar0_len, NV_RS_REG_PMC_BOOT_42, &boot42);
        pci_iounmap(pdev, bar0);
        pci_disable_device(pdev);
        if (rc || !nv_rs_boot42_sane(boot42)) {
#ifndef NV_RS_PCI_HOST_FIXTURE
            if (nv_rs_is_sec_fault_val(boot42)) {
                int crc = pci_read_config_dword(pdev, NV_RS_PCFG_BAR_FIREWALL_REG, &cfg2b8);
                firewall_clear = (!crc && cfg2b8 != 0xffffffffu &&
                                  !(cfg2b8 & NV_RS_PCFG_BAR_FIREWALL_ENGAGE));
            }
            nv_rs_log_invalid_boot42(pdev, "refusing probe", boot42, firewall_clear, cfg2b8);
#endif
            return -ENODEV;
        }
        return 0;
    }

    /* Marked Hopper+ recovery path (hopper_probe_flr=1): verify full N2 pre-FLR gate. */
    rc = nv_rs_hopper_pre_flr_check(pdev, bar0, bar0_len, &boot42, &cfg2b8,
                                    &fsp_done, &firewall_clear);
    pci_iounmap(pdev, bar0);
    if (rc) {
        pci_disable_device(pdev);
#ifndef NV_RS_PCI_HOST_FIXTURE
        if (rc == -ENODEV)
            nv_rs_log_invalid_boot42(pdev, "refusing Hopper+ probe FLR",
                                     boot42, firewall_clear, cfg2b8);
        else if (rc == -EBUSY)
            dev_err(&pdev->dev,
                    "refusing Hopper+ probe FLR: pre-FLR FSP_BOOT_DONE=0x%08x != 0xff; keeping needs_flr\n",
                    fsp_done);
        else
            dev_err(&pdev->dev,
                    "refusing Hopper+ probe FLR (%d): cfg2b8=0x%08x boot42=0x%08x; keeping needs_flr\n",
                    rc, cfg2b8, boot42);
#endif
        return (rc == -ENODEV) ? -ENODEV : -EIO;
    }

    flr_rc = nv_rs_pci_do_flr(pdev, &flr_attempted);
    if (!flr_attempted) {
        pci_disable_device(pdev);
#ifndef NV_RS_PCI_HOST_FIXTURE
        dev_err(&pdev->dev,
                "Hopper+ probe FLR aborted before reset (%d); keeping needs_flr\n", flr_rc);
#endif
        return -EIO;
    }

    rc = nv_rs_hopper_post_flr_wait_and_gate(pdev, NULL, bar0_len, boot42, flr_rc, &rep);
    pci_disable_device(pdev);
    if (rc) {
#ifndef NV_RS_PCI_HOST_FIXTURE
        if (flr_rc)
            dev_err(&pdev->dev,
                    "Hopper+ probe FLR failed (%d, elapsed_ms=%u); refusing probe and keeping needs_flr\n",
                    flr_rc, rep.elapsed_ms);
        else if (rep.firewall_clear && nv_rs_is_sec_fault_val(rep.boot42))
            dev_err(&pdev->dev,
                    "Hopper+ post-FLR BAR0 gate failed (%d, SEC_FAULT): elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x; keeping needs_flr\n",
                    rc, rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
                    rep.boot42, rep.wpr2_hi, rep.fsp_done);
        else
            dev_err(&pdev->dev,
                    "Hopper+ post-FLR BAR0 gate failed (%d): elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x; keeping needs_flr\n",
                    rc, rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
                    rep.boot42, rep.wpr2_hi, rep.fsp_done);
#endif
        return -EIO;
    }

    nv_rs_pci_clear_needs_flr_bdf(pdev);
#ifndef NV_RS_PCI_HOST_FIXTURE
    dev_info(&pdev->dev,
             "Hopper+ probe FLR + BAR0 gate passed (elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x)\n",
             rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
             rep.boot42, rep.wpr2_hi, rep.fsp_done);
#endif
    return 0;
#endif
}

struct nv_rs_pci {
    struct pci_dev *pdev;
    void __iomem *bar0;
    void __iomem *pending_unmap_bar0;
    resource_size_t length;
    void __iomem *bar2;
    resource_size_t bar2_length;
    void __iomem *bar1;
    resource_size_t bar1_length;
    struct mutex access;
    raw_spinlock_t timer_irq;
    raw_spinlock_t fifo_irq;
    raw_spinlock_t fifo_context_irq;
    raw_spinlock_t pmu_mutex_irq;
    raw_spinlock_t pmu_dmem_irq;
    struct kref refs;
    atomic_t active_irqs;
    bool removed;
    bool hw_detached;
    bool region0_claimed;
    bool device_enabled;
    bool hopper_plus;
    int boot_dead;
    unsigned int dma_bits;
    unsigned int dma_users;
};
/* Synchronously release PCI MMIO mappings, BAR0 resource claim, bus mastering,
 * and device enable state on remove (and idempotently on final kref release).
 * Decoupling BAR/region teardown from the kref guarantees /proc/iomem never
 * retains a stranded region or dangling res->name module string after rmmod
 * even when an aborted DMA context holds a pci_dev reference. A lease (an IRQ
 * owner's included) keeps struct nv_rs_pci, not the mappings: BAR0 is unmapped
 * only after an RCU grace period, so an IRQ-context access that saw the old
 * mapping (nv_rs_pci_irq_access) has finished with it first. Sleeps; callers
 * that reach the unmaps are in process context. */
static void nv_rs_pci_detach_locked(struct nv_rs_pci *p)
{
    void __iomem *bar0;
    void __iomem *bar1;
    void __iomem *bar2;

    WRITE_ONCE(p->removed, true);
    if (p->hw_detached)
        return;
    p->hw_detached = true;

    pci_clear_master(p->pdev);

    bar2 = p->bar2;
    WRITE_ONCE(p->bar2, NULL);
    p->bar2_length = 0;
    if (bar2)
        pci_iounmap(p->pdev, bar2);

    bar1 = p->bar1;
    WRITE_ONCE(p->bar1, NULL);
    p->bar1_length = 0;
    if (bar1)
        pci_iounmap(p->pdev, bar1);

    bar0 = p->bar0;
    WRITE_ONCE(p->bar0, NULL);
    if (!bar0 && p->pending_unmap_bar0) {
        bar0 = p->pending_unmap_bar0;
        p->pending_unmap_bar0 = NULL;
    }
    WRITE_ONCE(p->length, 0);
    if (bar0) {
        bool can_unmap_bar0 = true;
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
        mutex_lock(&nv_rs_bar0_unmap_cb_lock);
        if (nv_rs_bar0_unmap_cb)
            can_unmap_bar0 = nv_rs_bar0_unmap_cb(bar0);
        mutex_unlock(&nv_rs_bar0_unmap_cb_lock);
#endif
        synchronize_rcu();
        if (can_unmap_bar0) {
            pci_iounmap(p->pdev, bar0);
        } else {
#ifndef NV_RS_PCI_HOST_FIXTURE
            dev_err(&p->pdev->dev,
                    "keeping BAR0 mapped on detach because GV100 UVM registration did not drain\n");
#endif
        }
    }

    if (p->region0_claimed) {
        p->region0_claimed = false;
        pci_release_region(p->pdev, 0);
    }
    if (p->device_enabled) {
        p->device_enabled = false;
        pci_disable_device(p->pdev);
    }
}
static void nv_rs_pci_release(struct kref *ref)
{
    struct nv_rs_pci *p = container_of(ref, struct nv_rs_pci, refs);
    nv_rs_pci_detach_locked(p);
    pci_dev_put(p->pdev);
    kfree(p);
}
bool nv_rs_pci_get(struct nv_rs_pci *p)
{
    return p && kref_get_unless_zero(&p->refs);
}
void nv_rs_pci_put(struct nv_rs_pci *p)
{
    if (p) kref_put(&p->refs, nv_rs_pci_release);
}
struct device *nv_rs_pci_device(struct nv_rs_pci *p)
{
    return p ? &p->pdev->dev : NULL;
}
void *nv_rs_pci_pdev(struct nv_rs_pci *p)
{
    return p ? (void *)p->pdev : NULL;
}
bool nv_rs_pci_is_removed(struct nv_rs_pci *p)
{
    return !p || READ_ONCE(p->removed) || pci_dev_is_disconnected(p->pdev);
}
int nv_rs_pci_bar0_info(struct nv_rs_pci *p,u64 *mapped,u64 *physical,u64 *bytes)
{
    int error = 0;
    if (!p || !mapped || !physical || !bytes) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0) error = -ENODEV;
    else {
        *mapped=(u64)(unsigned long)p->bar0;
        *physical=pci_resource_start(p->pdev,0);
        *bytes=p->length;
    }
    mutex_unlock(&p->access);
    return error;
}
#ifndef NV_RS_PCI_HOST_FIXTURE
/* Temporary access reference for a sleepable adapter operation. The caller
 * pins this PCI owner and drains its operation before removal. A PCI resume
 * may sleep, so it runs outside the BAR-access mutex. */
int nv_rs_pci_power_get(struct nv_rs_pci *p)
{
    struct device *dev;
    int error = 0;

    if (nv_rs_pci_is_removed(p))
        return -ENODEV;
    dev = &p->pdev->dev;
    if (pm_runtime_enabled(dev)) {
        error = pm_runtime_resume_and_get(dev);
        if (error)
            return error;
    } else {
        pm_runtime_get_noresume(dev);
    }

    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p))
        error = -ENODEV;
    else if (READ_ONCE(p->pdev->current_state) != PCI_D0)
        error = -EIO;
    mutex_unlock(&p->access);

    if (error)
        pm_runtime_put_noidle(dev);
    return error;
}

void nv_rs_pci_power_put(struct nv_rs_pci *p)
{
    /* A synchronous operation must not invoke an idle callback while it holds
     * the GPU operation mutex. The lifecycle owner controls idle scheduling. */
    pm_runtime_put_noidle(&p->pdev->dev);
}
#endif

void nv_rs_pci_mark_removed(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    nv_rs_pci_detach_locked(p);
    mutex_unlock(&p->access);
}
void nv_rs_pci_set_hopper_plus(struct nv_rs_pci *p, bool hopper_plus)
{
    if (!p)
        return;
    mutex_lock(&p->access);
    p->hopper_plus = hopper_plus;
    mutex_unlock(&p->access);
}
void nv_rs_pci_irq_inc(struct nv_rs_pci *p)
{
    if (p)
        atomic_inc(&p->active_irqs);
}
void nv_rs_pci_irq_dec(struct nv_rs_pci *p)
{
    if (p)
        atomic_dec(&p->active_irqs);
}
void nv_rs_pci_mark_needs_flr(struct nv_rs_pci *p, int err)
{
    bool hp;
    if (!p)
        return;
    mutex_lock(&p->access);
    hp = p->hopper_plus;
    mutex_unlock(&p->access);
    nv_rs_pci_mark_needs_flr_bdf_flags(p->pdev, err, hp);
}
/* S9: Records both the per-binding boot_dead errno and the module-global per-BDF
 * needs_flr mark. On pre-Hopper devices (such as GA100), this refuses unbind/rebind
 * (both nv_rs_pci_probe_prepare and nv_rs_pci_open) until module unload without pinning
 * THIS_MODULE or executing driver-initiated FLR, preventing a reboot over live DMA. */
void nv_rs_pci_mark_boot_dead(struct nv_rs_pci *p, int err)
{
    int latched;
    bool hp;
    if (!p) return;
    mutex_lock(&p->access);
    if (!p->boot_dead)
        p->boot_dead = (err < 0) ? err : -EIO;
    latched = p->boot_dead;
    hp = p->hopper_plus;
    mutex_unlock(&p->access);
    nv_rs_pci_mark_needs_flr_bdf_flags(p->pdev, latched, hp);
}
int nv_rs_pci_boot_dead_err(struct nv_rs_pci *p)
{
    int err;
    if (!p) return -ENODEV;
    mutex_lock(&p->access);
    err = p->boot_dead;
    mutex_unlock(&p->access);
    if (!err)
        err = nv_rs_pci_needs_flr_bdf(p->pdev);
    return err;
}

/* N1 + N2 + N5 + L3: Invoked during nv_rs_gpu_owner_remove before BAR0 is unmapped.
 * Strictly Hopper+ only (N5: pre-Hopper/GA100 never performs remove-time FLR).
 * Skips FLR while any IRQ vector is still requested (L3). Keeps p->bar0 NULL across
 * BOTH FLR and the full N1/N2 post-FLR wait + BAR0 gate (L3), publishing p->bar0 again
 * and clearing needs_flr (+ module_put) ONLY if FLR returns 0 and the full gate passes. */
int nv_rs_pci_flr_and_gate_if_marked(struct nv_rs_pci *p)
{
#ifdef NV_RS_PCI_TEST_EDU
    (void)p;
    return 0;
#else
    void __iomem *saved;
    u32 boot42 = 0, cfg2b8 = 0xffffffffu, fsp_done = 0;
    bool firewall_clear = false, flr_attempted = false;
    struct nv_rs_flr_gate_report rep;
    int active_irqs, flr_rc, rc;

    if (!p)
        return -ENODEV;
    if (!nv_rs_pci_needs_flr_bdf(p->pdev))
        return 0;
    mutex_lock(&p->access);
    if (p->removed || !p->bar0 || pci_dev_is_disconnected(p->pdev)) {
        mutex_unlock(&p->access);
        return -ENODEV;
    }
    /* N5: Pre-Hopper (GA100) NEVER executes driver-initiated remove-time FLR. */
    if (!p->hopper_plus) {
        mutex_unlock(&p->access);
        return 0;
    }
    /* L3: Skip driver FLR while any IRQ vector is still requested. */
    active_irqs = atomic_read(&p->active_irqs);
    if (active_irqs > 0) {
        mutex_unlock(&p->access);
#ifndef NV_RS_PCI_HOST_FIXTURE
        dev_warn(&p->pdev->dev,
                 "skipping remove-time FLR: %d IRQ vector(s) still requested; keeping needs_flr\n",
                 active_irqs);
#endif
        return -EBUSY;
    }
    /* N2: Pre-FLR check (0x2B8 clear + sane Hopper+ BOOT_42 + FSP_BOOT_DONE == 0xff). */
    rc = nv_rs_hopper_pre_flr_check(p->pdev, p->bar0, p->length, &boot42,
                                    &cfg2b8, &fsp_done, &firewall_clear);
    if (rc) {
        mutex_unlock(&p->access);
        if (rc == -EOPNOTSUPP)
            return 0;
#ifndef NV_RS_PCI_HOST_FIXTURE
        if (rc == -ENODEV)
            nv_rs_log_invalid_boot42(p->pdev, "refusing remove-time FLR",
                                     boot42, firewall_clear, cfg2b8);
        else if (rc == -EBUSY)
            dev_err(&p->pdev->dev,
                    "refusing remove-time FLR: pre-FLR FSP_BOOT_DONE=0x%08x != 0xff; keeping needs_flr\n",
                    fsp_done);
        else
            dev_err(&p->pdev->dev,
                    "refusing remove-time FLR: BAR firewall active or unreadable (cfg2b8=0x%08x); keeping needs_flr\n",
                    cfg2b8);
#endif
        return -EIO;
    }

    /* L3: Hide BAR0 from lockless IRQ readers across FLR AND the entire post-FLR gate. */
    saved = p->bar0;
    WRITE_ONCE(p->bar0, NULL);
    synchronize_rcu();

    flr_rc = nv_rs_pci_do_flr(p->pdev, &flr_attempted);
    if (!flr_attempted) {
        p->pending_unmap_bar0 = saved;
        mutex_unlock(&p->access);
#ifndef NV_RS_PCI_HOST_FIXTURE
        dev_err(&p->pdev->dev,
                "remove-time FLR aborted before reset (%d); keeping needs_flr\n", flr_rc);
#endif
        return -EIO;
    }

    rc = nv_rs_hopper_post_flr_wait_and_gate(p->pdev, saved, p->length, boot42, flr_rc, &rep);
    if (rc) {
        /* Keep p->bar0 NULL; detach_locked will unmap pending_unmap_bar0 safely. */
        p->pending_unmap_bar0 = saved;
        mutex_unlock(&p->access);
#ifndef NV_RS_PCI_HOST_FIXTURE
        if (flr_rc)
            dev_err(&p->pdev->dev,
                    "remove-time FLR failed (%d, elapsed_ms=%u); keeping needs_flr\n",
                    flr_rc, rep.elapsed_ms);
        else if (rep.firewall_clear && nv_rs_is_sec_fault_val(rep.boot42))
            dev_err(&p->pdev->dev,
                    "remove-time post-FLR BAR0 gate failed (%d, SEC_FAULT): elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x; keeping needs_flr\n",
                    rc, rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
                    rep.boot42, rep.wpr2_hi, rep.fsp_done);
        else
            dev_err(&p->pdev->dev,
                    "remove-time post-FLR BAR0 gate failed (%d): elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x; keeping needs_flr\n",
                    rc, rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
                    rep.boot42, rep.wpr2_hi, rep.fsp_done);
#endif
        return rc;
    }

    /* Gate passed: publish p->bar0 again and clear needs_flr (+ module_put). */
    WRITE_ONCE(p->bar0, saved);
    mutex_unlock(&p->access);
    nv_rs_pci_clear_needs_flr_bdf(p->pdev);
#ifndef NV_RS_PCI_HOST_FIXTURE
    dev_info(&p->pdev->dev,
             "remove-time FLR + BAR0 gate passed; cleared needs_flr (elapsed_ms=%u first_cfg2b8=0x%08x first_fsp_done=0x%08x boot42=0x%08x wpr2_hi=0x%08x fsp_done=0x%08x)\n",
             rep.elapsed_ms, rep.first_cfg2b8, rep.first_fsp_done,
             rep.boot42, rep.wpr2_hi, rep.fsp_done);
#endif
    return 0;
#endif
}

/* N3: Invoked from pci_error_handlers.reset_done. Log-only: Linux calls reset_done even
 * after a failed reset attempt, so reset_done NEVER clears needs_flr on any architecture
 * and never performs early BAR0 reads. A needs_flr mark is cleared ONLY after the
 * driver's own Hopper+ FLR returns 0 and passes the full post-FLR wait and BAR0 gate. */
void nv_rs_pci_log_reset_done(struct nv_rs_pci *p)
{
#ifdef NV_RS_PCI_TEST_EDU
    (void)p;
#else
    int latched;
    if (!p || !p->pdev)
        return;
    latched = nv_rs_pci_needs_flr_bdf(p->pdev);
#ifndef NV_RS_PCI_HOST_FIXTURE
    if (latched)
        dev_warn(&p->pdev->dev,
                 "reset_done observed while BDF is marked needs_flr (%d); keeping needs_flr (log-only)\n",
                 latched);
    else
        dev_info(&p->pdev->dev, "reset_done observed (no needs_flr mark)\n");
#else
    (void)latched;
#endif
#endif
}
int nv_rs_pci_open(struct pci_dev *pdev, struct nv_rs_pci **out)
{
    struct nv_rs_pci *p;
    int error;
    if (!out) return -EINVAL;
    *out = NULL;
    /* Refuse to steal hardware from another driver or open unclaimed BARs. */
    if (!pdev || !pdev->driver || strcmp(pdev->driver->name, "nvidia_rs"))
        return -EPERM;
#ifdef NV_RS_PCI_TEST_EDU
    /* Guest-test build only. Production never admits this emulated device. */
    if (pdev->vendor != 0x1234 || pdev->device != 0x11e8) return -ENODEV;
#else
    if (pdev->vendor != 0x10de || (pdev->class >> 16) != PCI_BASE_CLASS_DISPLAY ||
        (((pdev->class >> 8) & 0xff) != 0 && ((pdev->class >> 8) & 0xff) != 2))
        return -ENODEV;
#endif
    if (!(pci_resource_flags(pdev, 0) & IORESOURCE_MEM) ||
        !pci_resource_start(pdev, 0) || pci_resource_len(pdev, 0) < 0xa04)
        return -ENXIO;
    error = nv_rs_pci_needs_flr_bdf(pdev);
    if (error) {
#ifndef NV_RS_PCI_HOST_FIXTURE
        dev_err(&pdev->dev,
                "refusing open: BDF is marked needs_flr (%d); driver FLR gate has not cleared it\n",
                error);
#endif
        return error;
    }
#if !defined(NV_RS_PCI_HOST_FIXTURE) && !defined(NV_RS_PCI_TEST_EDU)
    /* Unlock Resizable BAR1 automatically (enabled by default, no GeForce/product-tier gate).
     * Mirrors Linux PCI ReBAR expansion before pci_enable_device_mem() / BAR1 mapping. */
    if (enable_resizable_bar) {
        const int bar1 = 1;
        const int bar3 = 3;
        unsigned long sizes = pci_rebar_get_possible_sizes(pdev, bar1);
        if (sizes != 0) {
            int requested = fls(sizes) - 1;
            int old_size = pci_rebar_bytes_to_size(pci_resource_len(pdev, bar1));
            struct pci_host_bridge *host = pci_find_host_bridge(pdev->bus);
            if (requested > old_size && host && host->preserve_config) {
                dev_info(&pdev->dev,
                         "BAR1 ReBAR resize skipped (host bridge preserve_config=1; keeping %llu MiB)\n",
                         1ULL << old_size);
            } else if (requested > old_size) {
                u16 cmd = 0;
                int r;
                bool resized_ok = false;
                pci_read_config_word(pdev, PCI_COMMAND, &cmd);
                pci_write_config_word(pdev, PCI_COMMAND, cmd & ~PCI_COMMAND_MEMORY);
                if (pdev->resource[bar1].parent)
                    pci_release_resource(pdev, bar1);
                if (pdev->resource[bar3].parent)
                    pci_release_resource(pdev, bar3);
                for (;;) {
                    r = nv_rs_pci_resize_bar1(pdev, requested);
                    if (r == 0) {
                        pci_assign_unassigned_bus_resources(pdev->bus);
                        if (!(pci_resource_flags(pdev, bar1) & IORESOURCE_UNSET) &&
                            !(pci_resource_flags(pdev, bar3) & IORESOURCE_UNSET)) {
                            resized_ok = true;
                            break;
                        }
                        dev_warn(&pdev->dev,
                                 "BAR1 ReBAR %llu MiB starved BAR1/BAR3 assignment; stepping down\n",
                                 1ULL << requested);
                        if (pdev->resource[bar1].parent)
                            pci_release_resource(pdev, bar1);
                        if (pdev->resource[bar3].parent)
                            pci_release_resource(pdev, bar3);
                        r = -ENOSPC;
                    } else if (r == -ENOSPC) {
                        dev_warn(&pdev->dev,
                                 "BAR1 ReBAR %llu MiB returned -ENOSPC; stepping down\n",
                                 1ULL << requested);
                    }
                    if (r == -ENOSPC && requested > old_size) {
                        clear_bit(requested, &sizes);
                        if (sizes != 0) {
                            int next = fls(sizes) - 1;
                            if (next > old_size) {
                                requested = next;
                                continue;
                            }
                        }
                    }
                    break;
                }
                if (!resized_ok) {
                    if (pdev->resource[bar1].parent)
                        pci_release_resource(pdev, bar1);
                    if (pdev->resource[bar3].parent)
                        pci_release_resource(pdev, bar3);
                    (void)nv_rs_pci_resize_bar1(pdev, old_size);
                    pci_assign_unassigned_bus_resources(pdev->bus);
                    if ((pci_resource_flags(pdev, bar1) & IORESOURCE_UNSET) ||
                        (pci_resource_flags(pdev, bar3) & IORESOURCE_UNSET)) {
                        pci_write_config_word(pdev, PCI_COMMAND, cmd);
                        dev_err(&pdev->dev,
                                "BAR1/BAR3 remain unset after ReBAR rollback to %llu MiB\n",
                                1ULL << old_size);
                        return -ENODEV;
                    }
                } else {
                    dev_info(&pdev->dev, "BAR1 resized: %llu MiB -> %llu MiB\n",
                             1ULL << old_size, (u64)pci_resource_len(pdev, bar1) >> 20);
                }
                pci_write_config_word(pdev, PCI_COMMAND, cmd);
            }
        }
    }
#endif
    p = kzalloc(sizeof(*p), GFP_KERNEL);
    if (!p) return -ENOMEM;
    p->pdev = pci_dev_get(pdev);
    error = pci_enable_device_mem(pdev);
    if (error) goto fail_reference;
    p->device_enabled = true;
    error = pci_request_region(pdev, 0, "nvidia_rs");
    if (error) goto fail_enable;
    p->region0_claimed = true;
    p->length = pci_resource_len(pdev, 0);
    p->bar0 = pci_iomap(pdev, 0, 0);
    if (!p->bar0) { error = -ENOMEM; goto fail_region; }
    /* Matches original probe's conservative initial addressability. A chip/HAL
     * must request a proven wider mask before wider DMA addresses are used. */
    error = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
    if (error) goto fail_mapping;
    p->dma_bits = 32;
    mutex_init(&p->access);
    raw_spin_lock_init(&p->timer_irq);
    raw_spin_lock_init(&p->fifo_irq);
    raw_spin_lock_init(&p->fifo_context_irq);
    raw_spin_lock_init(&p->pmu_mutex_irq);
    raw_spin_lock_init(&p->pmu_dmem_irq);
    kref_init(&p->refs);
    atomic_set(&p->active_irqs, 0);
    *out = p;
    return 0;
fail_mapping:
    pci_iounmap(pdev, p->bar0);
fail_region:
    pci_release_region(pdev, 0);
fail_enable:
    pci_disable_device(pdev);
fail_reference:
    pci_dev_put(p->pdev);
    kfree(p);
    return error;
}
int nv_rs_pci_negotiate_dma(struct nv_rs_pci *p, unsigned int bits)
{
    int error;
    if (!p || bits < 32 || bits > 64) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->dma_users && bits != p->dma_bits) error = -EBUSY;
    else {
        error = dma_set_mask_and_coherent(&p->pdev->dev, DMA_BIT_MASK(bits));
        if (!error) p->dma_bits = bits;
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_dma_acquire(struct nv_rs_pci *p, unsigned int bits)
{
    int error = 0;
    if (!p || bits < 32 || bits > 64) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->dma_users == UINT_MAX) error = -EOVERFLOW;
    else if (p->dma_users && p->dma_bits != bits) error = -EBUSY;
    else {
        if (p->dma_bits != bits)
            error = dma_set_mask_and_coherent(&p->pdev->dev, DMA_BIT_MASK(bits));
        if (!error) { p->dma_bits = bits; p->dma_users++; }
    }
    mutex_unlock(&p->access);
    return error;
}
void nv_rs_pci_dma_release(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (!WARN_ON_ONCE(!p->dma_users)) p->dma_users--;
    mutex_unlock(&p->access);
}
int nv_rs_pci_bus_master(struct nv_rs_pci *p, bool enable)
{
    int error = 0;
    if (!p) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (enable) pci_set_master(p->pdev);
    else pci_clear_master(p->pdev);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_function_present(struct nv_rs_pci *p, u32 domain, u32 bus,
                               u32 slot, u32 function, bool *present)
{
    struct pci_dev *target;
    int error = 0;
    if (!present) return -EINVAL;
    *present = false;
    /* Linux takes a signed int domain, an 8-bit bus and PCI_DEVFN(slot,fn).
     * Validate before casts/macros: malformed addresses must never alias a BDF. */
    if (!p || domain > INT_MAX || bus > 255 || slot > 31 || function > 7)
        return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else {
        target = pci_get_domain_bus_and_slot((int)domain, bus,
                                             PCI_DEVFN(slot, function));
        if (target) {
            *present = !pci_dev_is_disconnected(target);
            pci_dev_put(target);
        }
    }
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_read_config32(struct nv_rs_pci *p, u32 domain, u32 bus,
                           u32 slot, u32 function, u32 offset, u32 *value)
{
    struct pci_dev *target;
    int error = 0;
    u32 result = 0;
    if (!value) return -EINVAL;
    *value = 0;
    if (!p || domain > INT_MAX || bus > 255 || slot > 31 || function > 7 ||
        (offset & 3)) return -EINVAL;
    if (offset > 0xffc) return -ERANGE;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) { error = -ENODEV; goto unlock; }
    target = pci_get_domain_bus_and_slot((int)domain, bus, PCI_DEVFN(slot, function));
    if (!target) { error = -ENOENT; goto unlock; }
    if (pci_dev_is_disconnected(target)) error = -ENODEV;
    else if (pci_read_config_dword(target, offset, &result) != PCIBIOS_SUCCESSFUL)
        error = -EIO;
    else *value = result;
    pci_dev_put(target);
unlock:
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_self_read_config32(struct nv_rs_pci *p, u32 offset, u32 *value)
{
    int error = 0;
    u32 result = 0;
    if (!value) return -EINVAL;
    *value = 0;
    if (!p || (offset & 3)) return -EINVAL;
    if (offset > 0xffc) return -ERANGE;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (pci_read_config_dword(p->pdev, offset, &result) != PCIBIOS_SUCCESSFUL)
        error = -EIO;
    else *value = result;
    mutex_unlock(&p->access);
    return error;
}
static int nv_rs_pci_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p) || !p->bar0) error = -ENODEV;
    else if (p->length < 4 || offset > p->length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar0 + offset);
    else *value = readl(p->bar0 + offset);
    mutex_unlock(&p->access);
    return error;
}
/* Direct bring-up only: map the first `bytes` of the BAR2 aperture (PCI
 * resource 3 on these GPUs). Uncached, not write-combined, so no flush is
 * needed after a store. The mapping is dropped by unmap or with the lease. */
int nv_rs_pci_bar2_map(struct nv_rs_pci *p, u64 bytes)
{
    int error = 0;
    if (!p || !bytes || (bytes & 0xfff)) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->bar2) error = -EBUSY;
    else if (!(pci_resource_flags(p->pdev, 3) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, 3) || pci_resource_len(p->pdev, 3) < bytes)
        error = -ENXIO;
    else {
        p->bar2 = pci_iomap(p->pdev, 3, bytes);
        if (!p->bar2) error = -ENOMEM;
        else p->bar2_length = bytes;
    }
    mutex_unlock(&p->access);
    return error;
#endif
}
void nv_rs_pci_bar2_unmap(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (p->bar2) pci_iounmap(p->pdev, p->bar2);
    p->bar2 = NULL;
    p->bar2_length = 0;
    mutex_unlock(&p->access);
}
static int nv_rs_pci_bar2_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (!p->bar2) error = -ENXIO;
    else if (p->bar2_length < 4 || offset > p->bar2_length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar2 + offset);
    else *value = readl(p->bar2 + offset);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar2_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_bar2_access(p, offset, value, false);
}
int nv_rs_pci_bar2_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_bar2_access(p, offset, &value, true);
}
/* Direct bring-up only: the BAR1 aperture (PCI resource 1 on these GPUs).
 * `bytes` reports its PCI size. `map` maps `bytes` of it from `offset`,
 * uncached like the BAR2 window; accesses are relative to that window. The
 * mapping is dropped by unmap or with the lease. */
int nv_rs_pci_bar1_bytes(struct nv_rs_pci *p, u64 *bytes)
{
    if (!p || !bytes) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    if (!(pci_resource_flags(p->pdev, 1) & IORESOURCE_MEM) || !pci_resource_start(p->pdev, 1))
        return -ENXIO;
    *bytes = pci_resource_len(p->pdev, 1);
    return 0;
#endif
}
int nv_rs_pci_bar1_map(struct nv_rs_pci *p, u64 offset, u64 bytes)
{
    int error = 0;
    if (!p || !bytes || ((offset | bytes) & 0xfff)) return -EINVAL;
#ifdef NV_RS_PCI_TEST_EDU
    return -ENODEV;
#else
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (p->bar1) error = -EBUSY;
    else if (!(pci_resource_flags(p->pdev, 1) & IORESOURCE_MEM) ||
             !pci_resource_start(p->pdev, 1) || pci_resource_len(p->pdev, 1) < bytes ||
             offset > pci_resource_len(p->pdev, 1) - bytes)
        error = -ENXIO;
    else {
        p->bar1 = pci_iomap_range(p->pdev, 1, offset, bytes);
        if (!p->bar1) error = -ENOMEM;
        else p->bar1_length = bytes;
    }
    mutex_unlock(&p->access);
    return error;
#endif
}
void nv_rs_pci_bar1_unmap(struct nv_rs_pci *p)
{
    if (!p) return;
    mutex_lock(&p->access);
    if (p->bar1) pci_iounmap(p->pdev, p->bar1);
    p->bar1 = NULL;
    p->bar1_length = 0;
    mutex_unlock(&p->access);
}
static int nv_rs_pci_bar1_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    int error = 0;
    if (!p || !value || (offset & 3)) return -EINVAL;
    mutex_lock(&p->access);
    if (nv_rs_pci_is_removed(p)) error = -ENODEV;
    else if (!p->bar1) error = -ENXIO;
    else if (p->bar1_length < 4 || offset > p->bar1_length - 4) error = -ERANGE;
    else if (write) writel(*value, p->bar1 + offset);
    else *value = readl(p->bar1 + offset);
    mutex_unlock(&p->access);
    return error;
}
int nv_rs_pci_bar1_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_bar1_access(p, offset, value, false);
}
int nv_rs_pci_bar1_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_bar1_access(p, offset, &value, true);
}
int nv_rs_pci_read32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_access(p, offset, value, false);
}
int nv_rs_pci_write32(struct nv_rs_pci *p, u64 offset, u32 value)
{
    return nv_rs_pci_access(p, offset, &value, true);
}
/* Explicit readback for a caller-selected safe register, never unconditional
 * offset-zero reads after writes: register side effects are chip-specific. */
int nv_rs_pci_flush32(struct nv_rs_pci *p, u64 offset, u32 *value)
{
    return nv_rs_pci_read32(p, offset, value);
}

/* Lockless BAR0 access for the hardirq top half and the threaded bottom half
 * (never takes p->access). The IRQ owner's lease keeps struct nv_rs_pci alive,
 * not the mapping: remove detaches BAR0 synchronously whatever leases remain.
 * The removed/mapping check and the access run in one RCU read-side section,
 * and detach unmaps BAR0 only after synchronize_rcu(), so an access either
 * completes on the live mapping or fails with -ENODEV, also for a handler that
 * is already running when remove starts. Lifecycle contract is unchanged: mask,
 * synchronize and close IRQs before mark_removed/drop. Control register RMWs
 * still require chip-specific locking by the HAL. */
static int nv_rs_pci_irq_access(struct nv_rs_pci *p, u64 offset, u32 *value, bool write)
{
    void __iomem *bar0;
    resource_size_t length;
    int error = 0;

    if (!p || !value || (offset & 3)) return -EINVAL;
    rcu_read_lock();
    bar0 = READ_ONCE(p->bar0);
    length = READ_ONCE(p->length);
    if (nv_rs_pci_is_removed(p) || !bar0) error = -ENODEV;
    else if (length < 4 || offset > length - 4) error = -ERANGE;
    else if (write) writel(*value, bar0 + offset);
    else *value = readl(bar0 + offset);
    rcu_read_unlock();
    return error;
}
int nv_rs_pci_read32_irq(struct nv_rs_pci *p, u64 offset, u32 *value)
{ return nv_rs_pci_irq_access(p, offset, value, false); }
int nv_rs_pci_write32_irq(struct nv_rs_pci *p, u64 offset, u32 value)
{ return nv_rs_pci_irq_access(p, offset, &value, true); }
/* GA100/TU10x MSI EOI / re-arm (NV_PCFG + NV_XVE_CYA_2 = 0x00088704, kbifRearmMSI_GM107). */
int nv_rs_pci_rearm_msi_irq(struct nv_rs_pci *p)
{ return nv_rs_pci_write32_irq(p, 0x00088704ULL, 0U); }

unsigned long nv_rs_pci_timer_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->timer_irq, flags);
    return flags;
}

void nv_rs_pci_timer_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->timer_irq, flags);
}

unsigned long nv_rs_pci_fifo_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->fifo_irq, flags);
    return flags;
}

void nv_rs_pci_fifo_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->fifo_irq, flags);
}

void nv_rs_pci_context_wc_flush(void)
{
#if defined(CONFIG_X86_64) || defined(NV_RS_PCI_HOST_FIXTURE)
    __asm__ __volatile__("sfence" ::: "memory");
#elif defined(CONFIG_ARM64)
    __asm__ __volatile__("dsb st" ::: "memory");
#else
    mb();
#endif
}

unsigned long nv_rs_pci_context_irq_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->fifo_context_irq, flags);
    return flags;
}

void nv_rs_pci_context_irq_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->fifo_context_irq, flags);
}

unsigned long nv_rs_pci_pmu_mutex_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->pmu_mutex_irq, flags);
    return flags;
}

void nv_rs_pci_pmu_mutex_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->pmu_mutex_irq, flags);
}


unsigned long nv_rs_pci_pmu_dmem_lock(struct nv_rs_pci *p)
{
    unsigned long flags;

    raw_spin_lock_irqsave(&p->pmu_dmem_irq, flags);
    return flags;
}

void nv_rs_pci_pmu_dmem_unlock(struct nv_rs_pci *p, unsigned long flags)
{
    raw_spin_unlock_irqrestore(&p->pmu_dmem_irq, flags);
}

#ifndef NV_RS_PCI_HOST_FIXTURE
static u32 nv_rs_pci_cfg32_or0(struct pci_dev *pdev, int where)
{
    u32 v = 0;
    if (pci_read_config_dword(pdev, where, &v) != PCIBIOS_SUCCESSFUL || v == 0xffffffffu)
        return 0;
    return v;
}

/* Mirrors what 580.178.04 CPU-RM caches before rpcGspSetSystemInfo_v17_00 on a GA100/TU10x:
 * kbifCacheFlrSupport_TU102 (NV_XVE_DEVICE_CAPABILITY bit 28), kbifCache64bBar0Support_GA100
 * (NV_XVE_DBG_CYA_0 0x898 bit 19), kbifCacheVFInfo_TU102 (SR-IOV words 0xBD8..0xC00),
 * RmAssignPrimaryVga (IORESOURCE_ROM_SHADOW), os_get_max_user_va (TASK_SIZE) and the
 * chipset_pcie.c upstream-port / behind-bridge / upstream ASPM detection. */
int nv_rs_pci_gsp_sysinfo(struct nv_rs_pci *p, struct nv_rs_pci_sysinfo *out)
{
    u32 lnkcap = 0, devcap = 0, cya0 = 0, lo, hi, boot1 = 0, boot42 = 0;
    bool is_hopper_plus = false;
    struct pci_dev *pdev, *up, *root;
    if (!p || !out) return -EINVAL;
    if (nv_rs_pci_is_removed(p)) return -ENODEV;
    pdev = p->pdev;
    memset(out, 0, sizeof(*out));
    out->bar0_phys = (u64)pci_resource_start(pdev, 0);
    out->bar0_bytes = (u64)pci_resource_len(pdev, 0);
    out->bar1_phys = (u64)pci_resource_start(pdev, 1);
    out->bar1_bytes = (u64)pci_resource_len(pdev, 1);
    out->bar2_phys = (u64)pci_resource_start(pdev, 3);
    out->bar2_bytes = (u64)pci_resource_len(pdev, 3);
    out->domain = (u32)pci_domain_nr(pdev->bus);
    out->bus = (u32)pdev->bus->number;
    out->slot = (u32)PCI_SLOT(pdev->devfn);
    out->function = (u32)PCI_FUNC(pdev->devfn);
    out->vendor = pdev->vendor;
    out->device = pdev->device;
    out->subvendor = pdev->subsystem_vendor;
    out->subdevice = pdev->subsystem_device;
    out->revision = pdev->revision;
    /* Primary VGA as nv_set_primary_vga_status() decides it (UEFI-console ownership not modelled). */
    out->is_primary = ((pci_resource_flags(pdev, PCI_ROM_RESOURCE) & IORESOURCE_ROM_SHADOW) ==
                       IORESOURCE_ROM_SHADOW) ? 1 : 0;
    /* Detect Hopper (0x18) / Blackwell (0x1a, 0x1b) / Rubin (0x1c) via NV_PMC_BOOT_42
     * (BAR0 + 0xA00) so Hopper+ uses standard PCI/ext-cap config reads and never reads
     * dead legacy NV_XVE offsets (0x898 / 0xBD8..0xC00). Ada (0x19) stays on NV_XVE. */
    mutex_lock(&p->access);
    if (!nv_rs_pci_is_removed(p) && p->bar0 && p->length >= 0xa04) {
        boot1 = readl(p->bar0 + 0x4);
        boot42 = readl(p->bar0 + 0xa00);
    }
    mutex_unlock(&p->access);
    if (boot42 != 0u && boot42 != 0xffffffffu) {
        u32 arch = (boot42 >> 24) & 0x3fu;
        is_hopper_plus = (arch == 0x18u || arch >= 0x1au);
    }
    if (is_hopper_plus) {
        /* kbifCache64bBar0Support_GH100: standard PCI_BASE_ADDRESS_0 (0x10). */
        u32 bar0_cfg = 0;
        if (pci_read_config_dword(pdev, PCI_BASE_ADDRESS_0, &bar0_cfg) == PCIBIOS_SUCCESSFUL &&
            bar0_cfg != 0xffffffffu)
            out->bar0_64bit = ((bar0_cfg & PCI_BASE_ADDRESS_MEM_TYPE_MASK) ==
                               PCI_BASE_ADDRESS_MEM_TYPE_64) ? 1 : 0;
        else
            out->bar0_64bit = (pci_resource_flags(pdev, 0) & IORESOURCE_MEM_64) ? 1 : 0;
    } else if (pci_read_config_dword(pdev, 0x898, &cya0) == PCIBIOS_SUCCESSFUL &&
               cya0 != 0xffffffffu) {
        out->bar0_64bit = (cya0 >> 19) & 1;
    } else {
        out->bar0_64bit = (pci_resource_flags(pdev, 0) & IORESOURCE_MEM_64) ? 1 : 0;
    }
    pcie_capability_read_dword(pdev, PCI_EXP_LNKCAP, &lnkcap);
    out->link_cap = lnkcap;
    /* DEVCAP is 32 bits wide; FLR is bit 28 (a 16-bit read always loses it). */
    pcie_capability_read_dword(pdev, PCI_EXP_DEVCAP, &devcap);
    out->flr_supported = (devcap & PCI_EXP_DEVCAP_FLR) ? 1 : 0;
    if (is_hopper_plus) {
        /* kbifCacheVFInfo_GH100: walk standard PCIe SR-IOV extended capability if present. */
        int sriov = pci_find_ext_capability(pdev, PCI_EXT_CAP_ID_SRIOV);
        if (sriov) {
            u16 tvf = 0, fvo = 0;
            int bar_off = sriov + PCI_SRIOV_BAR;
            u64 vf_bars[3] = { 0, 0, 0 };
            u8 vf_64[3] = { 0, 0, 0 };
            int bi;
            if (pci_read_config_word(pdev, sriov + PCI_SRIOV_TOTAL_VF, &tvf) ==
                    PCIBIOS_SUCCESSFUL && tvf != 0xffffu)
                out->total_vfs = tvf;
            if (pci_read_config_word(pdev, sriov + PCI_SRIOV_VF_OFFSET, &fvo) ==
                    PCIBIOS_SUCCESSFUL && fvo != 0xffffu)
                out->first_vf_offset = fvo;
            for (bi = 0; bi < 3; bi++) {
                lo = nv_rs_pci_cfg32_or0(pdev, bar_off);
                if ((lo & PCI_BASE_ADDRESS_MEM_TYPE_MASK) == PCI_BASE_ADDRESS_MEM_TYPE_64) {
                    hi = nv_rs_pci_cfg32_or0(pdev, bar_off + 4);
                    vf_bars[bi] = ((u64)hi << 32) | (u64)(lo & 0xFFFFFFF0u);
                    vf_64[bi] = 1;
                    bar_off += 8;
                } else {
                    vf_bars[bi] = (u64)(lo & 0xFFFFFFF0u);
                    vf_64[bi] = 0;
                    bar_off += 4;
                }
            }
            out->vf_bar0 = vf_bars[0];
            out->vf_bar1 = vf_bars[1];
            out->vf_bar2 = vf_bars[2];
            out->vf_bar1_64bit = vf_64[1];
            out->vf_bar2_64bit = vf_64[2];
        }
    } else {
        /* kbifCacheVFInfo_TU102: fixed NV_XVE_SRIOV_CAP_HDR* offsets, read unconditionally. */
        out->total_vfs = nv_rs_pci_cfg32_or0(pdev, 0xBD8) >> 16;
        out->first_vf_offset = nv_rs_pci_cfg32_or0(pdev, 0xBE0) & 0xffff;
        out->vf_bar0 = nv_rs_pci_cfg32_or0(pdev, 0xBF0) & 0xFFFFFFF0u;
        lo = nv_rs_pci_cfg32_or0(pdev, 0xBF4);
        hi = nv_rs_pci_cfg32_or0(pdev, 0xBF8);
        out->vf_bar1 = ((u64)hi << 32) + (lo & 0xFFFFFFF0u);
        out->vf_bar1_64bit = ((lo & 0x6) == 0x4) ? 1 : 0;
        lo = nv_rs_pci_cfg32_or0(pdev, 0xBFC);
        hi = nv_rs_pci_cfg32_or0(pdev, 0xC00);
        out->vf_bar2 = ((u64)hi << 32) + (lo & 0xFFFFFFF0u);
        out->vf_bar2_64bit = ((lo & 0x6) == 0x4) ? 1 : 0;
    }
    out->max_user_va = (u64)TASK_SIZE;
    /* gpuClData.upstreamPort / rootPort: behind a bridge when they differ; upstream ASPM support is
     * only evaluated in that case (chipset_pcie.c). */
    up = pci_upstream_bridge(pdev);
    root = pcie_find_root_port(pdev);
    out->upstream_valid = up ? 1 : 0;
    if (up && root && up != root) {
        u32 uplnk = 0;
        out->behind_bridge = 1;
        if (pcie_capability_read_dword(up, PCI_EXP_LNKCAP, &uplnk) == 0) {
            out->upstream_l0s_unsupported = (uplnk & PCI_EXP_LNKCAP_ASPM_L0S) ? 0 : 1;
            out->upstream_l1_unsupported = (uplnk & PCI_EXP_LNKCAP_ASPM_L1) ? 0 : 1;
        } else {
            out->upstream_l0s_unsupported = 1;
            out->upstream_l1_unsupported = 1;
        }
    }
    /* M3: Match stock hypervisorDetection + gpuSetupVirtualGuestOwnedHW (rpc.c:10607-10609).
     * Default OS_HYPERVISOR_UNKNOWN (4), bIsPassthru = 0 on bare metal or hidden-CPUID VMs. */
    out->hypervisor_type = 4;
    out->is_passthru = 0;
#if !defined(NV_RS_PCI_HOST_FIXTURE) && defined(CONFIG_X86)
    if (boot_cpu_has(X86_FEATURE_HYPERVISOR)) {
        u32 leaf, eax, ebx, ecx, edx;
        u8 hv = 4;
        for (leaf = 0x40000000u; leaf < 0x40001000u; leaf += 0x100u) {
            char sig[12];
            cpuid_count(leaf, 0, &eax, &ebx, &ecx, &edx);
            memcpy(sig + 0, &ebx, 4);
            memcpy(sig + 4, &ecx, 4);
            memcpy(sig + 8, &edx, 4);
            if (memcmp(sig, "XenVMMXenVMM", 12) == 0)
                hv = 0;
            else if (memcmp(sig, "VMwareVMware", 12) == 0)
                hv = 1;
            else if (memcmp(sig, "Microsoft Hv", 12) == 0)
                hv = 2;
            else if (memcmp(sig, "KVMKVMKVM\0\0\0", 12) == 0)
                hv = 3;
        }
        out->hypervisor_type = hv;
        if (hv != 4 && ((boot1 >> 16) & 0x3u) == 0u)
            out->is_passthru = 1;
    }
#else
    (void)boot1;
#endif
    return 0;
}

static void nv_rs_find_host_bridge_ids(u16 *vendor, u16 *device,
                                       u16 *subvendor, u16 *subdevice)
{
    struct pci_dev *host = pci_get_class(PCI_CLASS_BRIDGE_HOST << 8, NULL);
    if (!host) {
        struct pci_bus *bus0 = pci_find_bus(0, 0);
        if (bus0)
            host = pci_get_slot(bus0, PCI_DEVFN(0, 0));
    }
    if (host) {
        *vendor = host->vendor;
        *device = host->device;
        *subvendor = host->subsystem_vendor;
        *subdevice = host->subsystem_device;
        pci_dev_put(host);
    } else {
        *vendor = 0;
        *device = 0;
        *subvendor = 0;
        *subdevice = 0;
    }
}

static u16 nv_rs_bridge_acs_ctrl(struct pci_dev *br)
{
    int pos;
    u16 ctrl = 0;
    if (!br)
        return 0;
    pos = pci_find_ext_capability(br, PCI_EXT_CAP_ID_ACS);
    if (!pos)
        return 0;
    if (pci_read_config_word(br, pos + PCI_ACS_CTRL, &ctrl) != PCIBIOS_SUCCESSFUL)
        return 0;
    return ctrl;
}

int nv_rs_pci_p2p_topology(struct pci_dev *pdev, struct nv_rs_p2p_topo *out)
{
    struct pci_dev *up, *root, *cur;
    struct iommu_domain *dom;
    if (!pdev || !out)
        return -EINVAL;
    memset(out, 0, sizeof(*out));
    nv_rs_find_host_bridge_ids(&out->host_vendor, &out->host_device,
                               &out->host_subvendor, &out->host_subdevice);
    out->hypervisor_type = 4;
    out->hypervisor_present = 0;
#if !defined(NV_RS_PCI_HOST_FIXTURE) && defined(CONFIG_X86)
    {
        u32 eax = 0, ebx = 0, ecx = 0, edx = 0;
        char vendor_sig[12];
        cpuid(0, &eax, &ebx, &ecx, &edx);
        memcpy(vendor_sig + 0, &ebx, 4);
        memcpy(vendor_sig + 4, &edx, 4);
        memcpy(vendor_sig + 8, &ecx, 4);
        if (memcmp(vendor_sig, "AuthenticAMD", 12) == 0)
            out->cpu_vendor = 1;
        else if (memcmp(vendor_sig, "GenuineIntel", 12) == 0)
            out->cpu_vendor = 2;
        if (eax >= 1u) {
            u32 base_fam, ext_fam;
            cpuid(1, &eax, &ebx, &ecx, &edx);
            base_fam = (eax >> 8) & 0xfu;
            ext_fam = (eax >> 20) & 0xffu;
            out->cpu_family = (u16)(base_fam == 0xfu ? (base_fam + ext_fam) : base_fam);
        }
    }
    if (boot_cpu_has(X86_FEATURE_HYPERVISOR)) {
        char sigs[16][12];
        u32 idx = 0;
        u32 leaf;
        for (leaf = 0x40000000u; leaf < 0x40001000u && idx < 16u; leaf += 0x100u, idx++) {
            u32 eax = 0, ebx = 0, ecx = 0, edx = 0;
            cpuid_count(leaf, 0, &eax, &ebx, &ecx, &edx);
            memcpy(sigs[idx] + 0, &ebx, 4);
            memcpy(sigs[idx] + 4, &ecx, 4);
            memcpy(sigs[idx] + 8, &edx, 4);
        }
        nv_rs_p2p_classify_hypervisor(true, sigs, idx, &out->hypervisor_type,
                                      &out->hypervisor_present);
    }
#endif

    root = pcie_find_root_port(pdev);
    if (root) {
        out->root_vendor = root->vendor;
        out->root_device = root->device;
        out->root_valid = 1;
    }

    up = pci_upstream_bridge(pdev);
    for (cur = up; cur; cur = pci_upstream_bridge(cur)) {
        u16 ctrl = nv_rs_bridge_acs_ctrl(cur);
        out->acs_redirect |= nv_rs_p2p_classify_acs_bits(
            ctrl, cur == root, PCI_ACS_RR, PCI_ACS_CR, PCI_ACS_UF);
        if (pci_pcie_type(cur) == PCI_EXP_TYPE_UPSTREAM && out->switch_key == 0) {
            out->switch_key = (((u32)pci_domain_nr(cur->bus) & 0xffffu) << 16) |
                              ((u32)cur->bus->number << 8) | (u32)cur->devfn;
            if (out->switch_key == 0)
                out->switch_key = 1;
        }
        if (cur == root)
            break;
    }

    dom = iommu_get_domain_for_dev(&pdev->dev);
    out->iommu_mode = nv_rs_p2p_classify_iommu_domain(
        dom != NULL, dom ? (u32)dom->type : 0u, (u32)IOMMU_DOMAIN_IDENTITY);

    return 0;
}

int nv_rs_pci_lease_p2p_topology(struct nv_rs_pci *p, struct nv_rs_p2p_topo *out)
{
    if (!p || !out)
        return -EINVAL;
    if (nv_rs_pci_is_removed(p))
        return -ENODEV;
    return nv_rs_pci_p2p_topology(p->pdev, out);
}
#endif
