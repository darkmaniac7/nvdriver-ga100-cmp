// SPDX-License-Identifier: GPL-2.0
/* OS allocation/workqueue adapters for Rust's final-reference cleanup protocol. */
#include <linux/module.h>
#include <linux/slab.h>
#include <linux/workqueue.h>
#include <linux/atomic.h>
#include <linux/completion.h>
#include <linux/kthread.h>
#include <linux/wait.h>
#include <linux/mutex.h>
#include <linux/interrupt.h>
#include <linux/preempt.h>
#include <linux/spinlock.h>
#include <linux/pci.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/firmware.h>
#include "pci_adapter.h"
#include "gpu_owner.h"

static DEFINE_MUTEX(nv_rs_gsp_rpc_mutex);

void nv_rs_gsp_rpc_lock(void)
{
    mutex_lock(&nv_rs_gsp_rpc_mutex);
}

int nv_rs_gsp_rpc_trylock(void)
{
    return mutex_trylock(&nv_rs_gsp_rpc_mutex);
}

void nv_rs_gsp_rpc_unlock(void)
{
    mutex_unlock(&nv_rs_gsp_rpc_mutex);
}
struct nv_rs_gpu_owner {
    struct nv_rs_pci *pci;
    void *gpu;
    struct delayed_work retry;
    struct mutex operation;
    atomic_t operation_waiters;
    struct nv_rs_gpu_key key;
    struct miscdevice open_device;
    bool open_registered;
    bool registered,owns_pci;
    struct mutex runtime_lock;
    struct completion runtime_ready;
    struct completion runtime_stop;
    struct completion runtime_stopped;
    struct completion runtime_gr_reset_done;
    struct completion runtime_hshub_done;
    wait_queue_head_t runtime_wq;
    bool hopper_plus;
    bool runtime_started;
    bool is_shutdown;
    bool runtime_parked;
    bool boot_dead;
    int boot_dead_err;
    bool runtime_stop_req;
    bool runtime_gr_reset_req;
    int runtime_gr_reset_rc;
    bool runtime_hshub_req;
    u32 runtime_hshub_cfg[4];
    int runtime_hshub_rc;
    int runtime_error;
};
static DEFINE_SPINLOCK(registry_lock);
static DEFINE_MUTEX(rm_api);

static bool hardware_inventory;
module_param(hardware_inventory, bool, 0400);
MODULE_PARM_DESC(hardware_inventory, "Log a read-only register inventory at first open");
bool nv_rs_hardware_inventory(void) { return hardware_inventory; }
static unsigned int bringup;
module_param(bringup, uint, 0400);
MODULE_PARM_DESC(bringup, "Faithful first-open stage bring-up bound (stage::pre_init -> stage::init -> stage::load): 0 software-only gate (no register writes), 1 MC engine enable, 2 adds timer init, 3 pre-stage engine reset first, 4 adds BAR2 setup, 5 adds NVDEC HS Falcon run + reset, 6 adds PFIFO host load + unload, 7 adds Graphics InitLocked/StateLoad/StateUnload with BAR2 bound, 8 adds OBJACR Load/Unload on SEC2/PMU, 9 adds LS PMU/SEC2/FECS/GPCCS + golden GR context + reverse-order unload");
u32 nv_rs_bringup_level(void) { return bringup; }
static bool bringup_bar1;
module_param(bringup_bar1, bool, 0400);
MODULE_PARM_DESC(bringup_bar1, "With bringup >= 4: during first-open stage::load while BAR2 is bound, run BAR1 KernelBus PostLoad setup, proof mapping, and unbind (notes 4231xxxx). Off: levels 1 to 9 make no BAR1 access");
bool nv_rs_bringup_bar1(void) { return bringup_bar1; }
static bool runtime_engines;
module_param(runtime_engines, bool, 0400);
MODULE_PARM_DESC(runtime_engines, "Run faithful first-open stages through Level 9 + BAR1 and keep engines live across RM API / UVM sessions; tears down on remove");
bool nv_rs_runtime_engines(void) { return runtime_engines; }
static bool fsp_probe_only;
module_param(fsp_probe_only, bool, 0444);
MODULE_PARM_DESC(fsp_probe_only,
                 "Staged GB202 first-load probe: run read-only BAR firewall, FSP boot-done, idle WPR2/RISC-V precheck, and FSP caps query without sending COT v2 or booting GSP-RM");
bool nv_rs_fsp_probe_only(void) { return fsp_probe_only; }
static bool live_pci_irq = true;
module_param(live_pci_irq, bool, 0444);
MODULE_PARM_DESC(live_pci_irq, "PCI IRQ arming (default on; pass live_pci_irq=0 to disable): GA100 0xB81000 MSI for GSP-RM GPUs, storm-guarded PGRAPH PMC IRQ for GV100");
bool nv_rs_live_pci_irq(void) { return live_pci_irq; }
static unsigned int v100_hbm_ndiv = 82;
module_param(v100_hbm_ndiv, uint, 0644);
MODULE_PARM_DESC(v100_hbm_ndiv, "Live GV100/V100 HBM2 PLL NDIV target (runtime-writable via sysfs; default 82=1107MHz V100S +26%, 80=1080MHz +23%, 78=1053MHz +20%, 0=stock 877.5MHz)");
u32 nv_rs_v100_hbm_ndiv(void) { return READ_ONCE(v100_hbm_ndiv); }
void nv_rs_hbm_clock_log(u32 from_khz, u32 to_khz, u32 from_ndiv, u32 to_ndiv, u32 lock_us)
{
    pr_info("nvidia_rs: GV100 HBM2 clock unlocked: %u.%u MHz -> %u.%u MHz (NDIV %u -> %u, locked in %u us)\n",
            from_khz / 1000, (from_khz % 1000) / 100,
            to_khz / 1000, (to_khz % 1000) / 100,
            from_ndiv, to_ndiv, lock_us);
}
static bool ga100_hbm_ddll = true;
module_param(ga100_hbm_ddll, bool, 0444);
MODULE_PARM_DESC(ga100_hbm_ddll,
    "GA100 HBM2e DDLL data-eye recalibration after HBM PLL NDIV changes (default: 1; 0 disables DDLL and caps ga100_hbm_ndiv to 54; zero BAR0 writes when ga100_hbm_ndiv=0)");
bool nv_rs_ga100_hbm_ddll(void) { return READ_ONCE(ga100_hbm_ddll); }

static unsigned int ga100_hbm_ndiv = 0;

static int nv_rs_ga100_hbm_ndiv_param_set(const char *val, const struct kernel_param *kp)
{
    unsigned int target = 0;
    unsigned int max_ndiv = READ_ONCE(ga100_hbm_ddll) ? 57u : 54u;
    int rc = kstrtouint(val, 0, &target);
    if (rc)
        return rc;
    if (target != 0 && (target < 36u || target > max_ndiv))
        return -EINVAL;
    rc = nv_rs_ga100_hbm_apply_all(target);
    if (rc && rc != -ENODEV)
        return rc;
    WRITE_ONCE(*(unsigned int *)kp->arg, target);
    return 0;
}

static const struct kernel_param_ops nv_rs_ga100_hbm_ndiv_ops = {
    .set = nv_rs_ga100_hbm_ndiv_param_set,
    .get = param_get_uint,
};

module_param_cb(ga100_hbm_ndiv, &nv_rs_ga100_hbm_ndiv_ops, &ga100_hbm_ndiv, 0644);
MODULE_PARM_DESC(ga100_hbm_ndiv,
    "GA100 HBM2 MCLK PLL NDIV target (MHz = 27*NDIV; 0=keep/restore stock, [36..=54]=972..1458MHz always, [55..=57]=1485..1539MHz requires ga100_hbm_ddll=1 and HBM2e ECC on, else -EINVAL)");

u32 nv_rs_ga100_hbm_ndiv(void) { return READ_ONCE(ga100_hbm_ndiv); }

static bool hbm_auto_backoff = false;
module_param(hbm_auto_backoff, bool, 0644);
MODULE_PARM_DESC(hbm_auto_backoff,
    "Opt-in automatic GA100/CMP 170HX HBM2e MCLK backoff on memory-integrity Xids (default: 0)");
bool nv_rs_hbm_auto_backoff(void) { return READ_ONCE(hbm_auto_backoff); }

void nv_rs_ga100_hbm_clock_log(u32 gpu_id, u32 from_mhz, u32 to_mhz,
                               u32 from_ndiv, u32 to_ndiv, u32 active_ch)
{
    pr_info("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: %u MHz -> %u MHz (NDIV %u -> %u, %u FBPA ch)\n",
            gpu_id, from_mhz, to_mhz, from_ndiv, to_ndiv, active_ch);
}

void nv_rs_ga100_hbm_ddll_log(u32 gpu_id, u32 ddll_state, u32 st0, u32 st1)
{
    if (ddll_state == 1u) {
        pr_info("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: ddll_recal=ok st0=0x%08x st1=0x%08x\n",
                gpu_id, st0, st1);
    } else if (ddll_state == 2u) {
        pr_warn("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: ddll_recal=skipped st0=0x%08x st1=0x%08x\n",
                gpu_id, st0, st1);
    }
}

void nv_rs_ga100_hbm_backoff_log(u32 gpu_id, u32 trigger_xid, u32 from_ndiv, u32 to_ndiv,
                                 u32 actual_ndiv, int err, u32 rollback_code, bool locked_out)
{
    const char *rb = rollback_code == 1 ? "rollback=ok"
                   : rollback_code == 2 ? "rollback=FAILED"
                   : "rollback=none";
    if (err == 0) {
        pr_warn("nvidia_rs: GA100 HBM AUTO-BACKOFF gpu=0x%08x xid=%u: NDIV %u -> %u (%u -> %u MHz)\n",
                gpu_id, trigger_xid, from_ndiv, to_ndiv,
                from_ndiv * 27u, to_ndiv * 27u);
    } else {
        pr_warn("nvidia_rs: GA100 HBM AUTO-BACKOFF FAILED gpu=0x%08x xid=%u: target_ndiv=%u actual_ndiv=%u err=%d %s locked_out=%u\n",
                gpu_id, trigger_xid, to_ndiv, actual_ndiv, err, rb,
                locked_out ? 1u : 0u);
    }
}

void nv_rs_ga100_hbm_warn_log(u32 gpu_id, u32 kind, u32 ndiv_a, u32 ndiv_b, int err)
{
    if (kind == 1u) {
        pr_warn("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: booted above SKU stock NDIV=%u (%u MHz); restore/backoff target NDIV=%u (%u MHz)\n",
                gpu_id, ndiv_a, ndiv_a * 27u, ndiv_b, ndiv_b * 27u);
    } else if (kind == 2u) {
        pr_warn("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: teardown restore from NDIV=%u to NDIV=%u failed (err=%d)\n",
                gpu_id, ndiv_a, ndiv_b, err);
    } else if (kind == 3u) {
        pr_warn("nvidia_rs: GA100 HBM2 MCLK gpu=0x%08x: ga100_hbm_ndiv=%u exceeds ECC-off safe ceiling %u (%u MHz); refusing (HBM2e ECC is off or disabled)\n",
                gpu_id, ndiv_a, ndiv_b, ndiv_b * 27u);
    }
}

/* Sized to NV_RS_RMAPI_MAX_GPUS (32); slots are claimed ONLY for GA100 sessions that own an
 * HBM runtime controller and released on session teardown / PCI remove. */
#define NV_RS_MAX_HBM_SLOTS 32
#define NV_RS_HBM_BACKOFF_SETTLE_MS 250

struct nv_rs_hbm_slot {
    u32 gpu_id;
    struct mutex lock;
    struct delayed_work work;
};

static DEFINE_SPINLOCK(nv_rs_hbm_table_lock);
static struct nv_rs_hbm_slot nv_rs_hbm_slots[NV_RS_MAX_HBM_SLOTS];
static struct workqueue_struct *nv_rs_hbm_wq;
static bool nv_rs_hbm_slots_ready;

static void nv_rs_ga100_hbm_backoff_work_fn(struct work_struct *work)
{
    struct nv_rs_hbm_slot *slot =
        container_of(to_delayed_work(work), struct nv_rs_hbm_slot, work);
    u32 gpu_id = READ_ONCE(slot->gpu_id);
    if (gpu_id != 0)
        nv_rs_ga100_hbm_backoff_worker(gpu_id);
}

static int nv_rs_hbm_find_slot_locked(u32 gpu_id, bool create)
{
    int i, free_slot = -1;
    if (!gpu_id || !nv_rs_hbm_slots_ready)
        return -1;
    for (i = 0; i < NV_RS_MAX_HBM_SLOTS; i++) {
        if (nv_rs_hbm_slots[i].gpu_id == gpu_id)
            return i;
        if (create && free_slot < 0 && nv_rs_hbm_slots[i].gpu_id == 0)
            free_slot = i;
    }
    if (create && free_slot >= 0) {
        WRITE_ONCE(nv_rs_hbm_slots[free_slot].gpu_id, gpu_id);
        return free_slot;
    }
    return -1;
}

int nv_rs_hbm_slot_register(u32 gpu_id)
{
    unsigned long flags;
    int idx;
    if (!gpu_id)
        return -1;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    idx = nv_rs_hbm_find_slot_locked(gpu_id, true);
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    if (idx < 0)
        pr_warn("nvidia_rs: GA100 HBM slot table full (%u slots) for gpu=0x%08x\n",
                NV_RS_MAX_HBM_SLOTS, gpu_id);
    return idx;
}

int nv_rs_hbm_slot_lock(u32 gpu_id)
{
    unsigned long flags;
    int idx;
    if (!gpu_id)
        return -1;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    idx = nv_rs_hbm_find_slot_locked(gpu_id, false);
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    if (idx < 0)
        return -1;
    mutex_lock(&nv_rs_hbm_slots[idx].lock);
    if (READ_ONCE(nv_rs_hbm_slots[idx].gpu_id) != gpu_id) {
        mutex_unlock(&nv_rs_hbm_slots[idx].lock);
        return -1;
    }
    return idx;
}

void nv_rs_hbm_slot_unlock(int slot)
{
    if (slot >= 0 && slot < NV_RS_MAX_HBM_SLOTS)
        mutex_unlock(&nv_rs_hbm_slots[slot].lock);
}

/* Waits for any in-flight HBM apply/backoff on gpu_id to finish (bounded by 500 ms poll). */
void nv_rs_hbm_slot_drain(u32 gpu_id)
{
    int slot = nv_rs_hbm_slot_lock(gpu_id);
    if (slot >= 0)
        nv_rs_hbm_slot_unlock(slot);
}

void nv_rs_hbm_slot_release(u32 gpu_id)
{
    unsigned long flags;
    int idx;
    if (!gpu_id)
        return;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    idx = nv_rs_hbm_find_slot_locked(gpu_id, false);
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    if (idx < 0)
        return;
    cancel_delayed_work_sync(&nv_rs_hbm_slots[idx].work);
    mutex_lock(&nv_rs_hbm_slots[idx].lock);
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    if (nv_rs_hbm_slots[idx].gpu_id == gpu_id)
        WRITE_ONCE(nv_rs_hbm_slots[idx].gpu_id, 0);
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    mutex_unlock(&nv_rs_hbm_slots[idx].lock);
}

void nv_rs_hbm_slot_release_all(void)
{
    unsigned long flags;
    int i;
    if (!READ_ONCE(nv_rs_hbm_slots_ready))
        return;
    for (i = 0; i < NV_RS_MAX_HBM_SLOTS; i++) {
        if (READ_ONCE(nv_rs_hbm_slots[i].gpu_id) == 0)
            continue;
        cancel_delayed_work_sync(&nv_rs_hbm_slots[i].work);
        mutex_lock(&nv_rs_hbm_slots[i].lock);
        spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
        WRITE_ONCE(nv_rs_hbm_slots[i].gpu_id, 0);
        spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
        mutex_unlock(&nv_rs_hbm_slots[i].lock);
    }
}

/* Schedules opt-in GA100 auto-backoff using queue_delayed_work (NEVER mod_delayed_work)
 * so continuous memory Xids cannot postpone the 250 ms backoff step indefinitely.
 * Synchronized under nv_rs_hbm_table_lock against nv_rs_hbm_wq_destroy(). */
void nv_rs_ga100_hbm_schedule_backoff(u32 gpu_id)
{
    unsigned long flags;
    int idx;
    if (!READ_ONCE(hbm_auto_backoff) || !gpu_id)
        return;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    if (nv_rs_hbm_wq) {
        idx = nv_rs_hbm_find_slot_locked(gpu_id, false);
        if (idx >= 0) {
            queue_delayed_work(nv_rs_hbm_wq, &nv_rs_hbm_slots[idx].work,
                               msecs_to_jiffies(NV_RS_HBM_BACKOFF_SETTLE_MS));
        }
    }
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
}

void nv_rs_ga100_hbm_cancel_backoff(u32 gpu_id)
{
    unsigned long flags;
    int idx;
    if (!gpu_id)
        return;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    idx = nv_rs_hbm_find_slot_locked(gpu_id, false);
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    if (idx >= 0)
        cancel_delayed_work_sync(&nv_rs_hbm_slots[idx].work);
}

void nv_rs_ga100_hbm_cancel_all_backoffs(void)
{
    int i;
    if (!READ_ONCE(nv_rs_hbm_slots_ready))
        return;
    for (i = 0; i < NV_RS_MAX_HBM_SLOTS; i++)
        cancel_delayed_work_sync(&nv_rs_hbm_slots[i].work);
}

void nv_rs_hbm_wq_destroy(void)
{
    unsigned long flags;
    struct workqueue_struct *wq;
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    wq = nv_rs_hbm_wq;
    nv_rs_hbm_wq = NULL;
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    if (wq) {
        nv_rs_ga100_hbm_cancel_all_backoffs();
        destroy_workqueue(wq);
    }
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    nv_rs_hbm_slots_ready = false;
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
}

static bool ga100_late_pma = false;
module_param(ga100_late_pma, bool, 0444);
MODULE_PARM_DESC(ga100_late_pma,
    "Opt-in late-PMA registration of extended usable GA100 VRAM above boot floor (default: 0)");
bool nv_rs_ga100_late_pma(void) { return ga100_late_pma; }
static unsigned int v100_p0_gpc_ndiv = 190;
module_param(v100_p0_gpc_ndiv, uint, 0644);
MODULE_PARM_DESC(v100_p0_gpc_ndiv, "Live GV100/V100 dynamic P0 NAFLL GPC NDIV target (runtime-writable via sysfs; default 190=1425MHz w/ PMU VOLT V/F scaling, auto-caps to 172=1290MHz if VOLT HS scaling unavailable; 204=1530MHz; 0=boot 555MHz)");
u32 nv_rs_v100_p0_gpc_ndiv(void) { return READ_ONCE(v100_p0_gpc_ndiv); }
static unsigned int v100_p0_volt_uv = 0;
module_param(v100_p0_volt_uv, uint, 0444);
MODULE_PARM_DESC(v100_p0_volt_uv, "Live GV100/V100 PMU VOLT LOGIC rail target voltage in uV (0=auto V/F curve, clamped to [800000, 1050000] uV)");
u32 nv_rs_v100_p0_volt_uv(void) {
    if (v100_p0_volt_uv == 0)
        return 0;
    if (v100_p0_volt_uv < 800000u)
        return 800000u;
    if (v100_p0_volt_uv > 1050000u)
        return 1050000u;
    return v100_p0_volt_uv;
}
void nv_rs_p0_boost_log(u32 gpc_from_khz, u32 gpc_to_khz, u32 xbar_to_khz)
{
    pr_info("nvidia_rs: GV100 P0 boost active: GPC %u.%u -> %u.%u MHz, XBAR %u.%u MHz\n",
            gpc_from_khz / 1000, (gpc_from_khz % 1000) / 100,
            gpc_to_khz / 1000, (gpc_to_khz % 1000) / 100,
            xbar_to_khz / 1000, (xbar_to_khz % 1000) / 100);
}
void nv_rs_volt_scale_log(u32 gpu_id, u32 load_st, u32 get_st, u32 set_st,
                          u32 boot_uv, u32 target_uv, u32 pwm_before, u32 pwm_after)
{
    pr_info("nvidia_rs: GV100 PMU VOLT gpu=0x%08x load=0x%x get=0x%x set=0x%x uv=%u->%u vid0_pwm1=0x%08x->0x%08x\n",
            gpu_id, load_st, get_st, set_st, boot_uv, target_uv, pwm_before, pwm_after);
}
void nv_rs_pmgr_power_log(u32 gpu_id, u32 load_st, u32 poll_st, u32 ch0_mw, u32 ch7_mw)
{
    pr_info("nvidia_rs: GV100 PMU PMGR gpu=0x%08x load=0x%x poll=0x%x ch0=%u mW ch7=%u mW\n",
            gpu_id, load_st, poll_st, ch0_mw, ch7_mw);
}
static bool nvlink = true;
module_param(nvlink, bool, 0444);
MODULE_PARM_DESC(nvlink, "Automatically bring up GV100 NVLink 2.0 (MINION + AN0 discovery + ACTIVE + HSHUB) on all NVLink GPUs (default: 1)");
bool nv_rs_nvlink_enabled(void) { return nvlink; }
static bool unlock_ada_tensor;
module_param(unlock_ada_tensor, bool, 0444);
MODULE_PARM_DESC(unlock_ada_tensor, "Opt-in Ada Lovelace (RTX 40-series) pre-GSP SM speed-select FP32-accumulate Tensor Core unlock (SS0=0x88888888, SS1=0x8; default: 0)");
bool nv_rs_unlock_ada_tensor(void) { return unlock_ada_tensor; }
void nv_rs_ada_tensor_unlock_log(u32 gpu_id, u8 status, u32 plm, u32 ss0, u32 ss1)
{
    pr_info("nvidia_rs: Ada Tensor unlock gpu=0x%08x status=%u plm=0x%08x ss0=0x%08x ss1=0x%08x\n",
            gpu_id, status, plm, ss0, ss1);
}
static bool dyn_bar1_p2p = true;
module_param(dyn_bar1_p2p, bool, 0444);
MODULE_PARM_DESC(dyn_bar1_p2p, "Enable Dynamic BAR1 P2P (RMDynBar1P2PEnable=1 + RMDisableFeatureDisablement=1) in GSP-RM registry (default: 1)");
bool nv_rs_dyn_bar1_p2p(void) { return dyn_bar1_p2p; }
/* 0=Auto, 1=ForceOff, 2=AllowAmdEpyc, 3=UnsafeForceAll */
static unsigned int ga100_p2p_policy = 0;

static int nv_rs_ga100_p2p_policy_set(const char *val, const struct kernel_param *kp)
{
    unsigned int mode = 0;
    if (sysfs_streq(val, "auto"))
        mode = 0;
    else if (sysfs_streq(val, "off") || sysfs_streq(val, "force_off"))
        mode = 1;
    else if (sysfs_streq(val, "amd_epyc") || sysfs_streq(val, "allow_amd_epyc"))
        mode = 2;
    else if (sysfs_streq(val, "unsafe_force_all"))
        mode = 3;
    else {
        int rc = kstrtouint(val, 0, &mode);
        if (rc || mode > 3u)
            return -EINVAL;
    }
    WRITE_ONCE(*(unsigned int *)kp->arg, mode);
    return 0;
}

static const struct kernel_param_ops nv_rs_ga100_p2p_policy_ops = {
    .set = nv_rs_ga100_p2p_policy_set,
    .get = param_get_uint,
};

module_param_cb(ga100_p2p_policy, &nv_rs_ga100_p2p_policy_ops, &ga100_p2p_policy, 0444);
MODULE_PARM_DESC(ga100_p2p_policy,
    "GA100 PCIe P2P policy: 0/auto (default), 1/force_off, 2/allow_amd_epyc, 3/unsafe_force_all");
u32 nv_rs_ga100_p2p_policy(void) { return READ_ONCE(ga100_p2p_policy); }

static bool ga100_force_unsafe_p2p = false;
module_param(ga100_force_unsafe_p2p, bool, 0444);
MODULE_PARM_DESC(ga100_force_unsafe_p2p,
    "UNSAFE: override consumer Intel Raptor Lake / Alder Lake PCIe P2P corruption block (default: 0)");
bool nv_rs_ga100_force_unsafe_p2p(void) { return ga100_force_unsafe_p2p; }

static bool ga100_bar1_p2p = false;
module_param(ga100_bar1_p2p, bool, 0444);
MODULE_PARM_DESC(ga100_bar1_p2p,
    "Opt-in native GA100 static 1:1 BAR1 PCIe P2P on bare-metal AMD Family 17h/19h/1Ah host bridge (SYS_NONCOH, default: 0)");
bool nv_rs_ga100_bar1_p2p(void) { return ga100_bar1_p2p; }

static bool gb202_bar1_p2p = false;
module_param(gb202_bar1_p2p, bool, 0444);
MODULE_PARM_DESC(gb202_bar1_p2p,
    "Opt-in native Blackwell (GB202) static 1:1 BAR1 PCIe P2P on verified VMware/AMD or AMD EPYC hosts (default: 0)");
bool nv_rs_gb202_bar1_p2p(void) { return gb202_bar1_p2p; }

static bool gsp_vmm_ipc = false;
module_param(gsp_vmm_ipc, bool, 0444);
MODULE_PARM_DESC(gsp_vmm_ipc,
    "Opt-in GSP POSIX FD VMM IPC bridge (0x3d05..0x3d0c, default: 0)");
bool nv_rs_gsp_vmm_ipc(void) { return gsp_vmm_ipc; }

void nv_rs_ga100_p2p_log(u32 event_code, u16 vendor, u16 device)
{
    switch (event_code) {
    case 1: /* WarnConsumerIntelBlocked */
        pr_warn("nvidia_rs: PCIe P2P DISABLED on Intel Raptor/Alder Lake bridge/root-port %04x:%04x "
                "(known silent peer-DMA corruption; host-staged copies active; set ga100_force_unsafe_p2p=1 to override)\n",
                vendor, device);
        break;
    case 2: /* WarnAcsOrIommuBlocked */
        pr_warn("nvidia_rs: PCIe P2P disabled: ACS redirect or strict translating IOMMU active on %04x:%04x\n",
                vendor, device);
        break;
    case 3: /* WarnUnverifiedBridgeBlocked */
        pr_warn("nvidia_rs: PCIe P2P disabled on unverified host bridge %04x:%04x (set ga100_p2p_policy=3 or ga100_force_unsafe_p2p=1 to override)\n",
                vendor, device);
        break;
    case 4: /* WarnUnsafeOverrideActive */
        pr_warn("nvidia_rs: UNSAFE PCIe P2P override active on %04x:%04x (data corruption risk on consumer Intel)\n",
                vendor, device);
        break;
    case 5: /* InfoP2pEnabled */
        pr_info("nvidia_rs: direct PCIe BAR1 P2P enabled on verified topology (%04x:%04x)\n",
                vendor, device);
        break;
    case 6: /* P2P_LOG_REGISTRY_WITHHELD */
        pr_warn("nvidia_rs: PCIe BAR1 P2P keys withheld from GSP-RM: this chip has no reviewed BAR1 P2P path "
                "(host bridge %04x:%04x; RMDynBar1P2PEnable not sent)\n",
                vendor, device);
        break;
    case 7: /* InfoAmdEpycStaticBar1P2pEnabled */
        pr_info("nvidia_rs: GA100 static BAR1 P2P enabled on bare-metal AMD Family 17h/19h/1Ah host bridge (%04x:%04x)\n",
                vendor, device);
        break;
    case 8: /* InfoVmwareAmdBar1P2pEnabled */
        pr_info("nvidia_rs: GB202 static BAR1 P2P enabled on verified VMware/AMD passthrough (%04x:%04x)\n",
                vendor, device);
        break;
    default:
        break;
    }
}
/* Print the GSP-RM boot inputs and BAR0 state at Booter Load as "M1BDIFF" lines (diagnostic). */
static bool gsp_boot_dump;
module_param(gsp_boot_dump, bool, 0444);
MODULE_PARM_DESC(gsp_boot_dump, "Print GSP-RM boot inputs and registers at Booter Load (diagnostic)");
bool nv_rs_gsp_boot_dump(void) { return gsp_boot_dump; }
static bool disable_ecc;
module_param(disable_ecc, bool, 0444);
MODULE_PARM_DESC(disable_ecc, "Zero-reboot dynamic ECC disable toggle for RMAPI/UVM/GSP-RM without flashing InfoROM (default: 0)");
bool nv_rs_disable_ecc(void) { return disable_ecc; }
static bool unpriv_profiling = true;
module_param(unpriv_profiling, bool, 0444);
MODULE_PARM_DESC(unpriv_profiling, "Allow non-root userspace CUPTI/ncu/nsys hardware performance counters (RMRestrictProfilingToAdminUsers=0; default: 1)");
bool nv_rs_unpriv_profiling(void) { return unpriv_profiling; }
void nv_rs_nvlink_boot_log(u32 gpu_id, bool booted, u32 status, u32 dlcmd_mask, u32 safe_mask,
                           u32 cmd0_pll, u32 cmd0_phy)
{
    pr_info("nvidia_rs: GV100 NVLink MINION gpu=0x%08x booted=%u status=0x%08x dlcmd_mask=0x%02x safe_mask=0x%02x pll0=0x%08x phy0=0x%08x\n",
            gpu_id, booted ? 1u : 0u, status, dlcmd_mask, safe_mask, cmd0_pll, cmd0_phy);
}
void nv_rs_nvlink_link_log(u32 gpu_a, u32 link_a, u32 gpu_b, u32 link_b, u32 state_a, u32 state_b)
{
    pr_info("nvidia_rs: GV100 NVLink ACTIVE gpu=0x%08x:L%u <-> gpu=0x%08x:L%u (state=%u/%u)\n",
            gpu_a, link_a, gpu_b, link_b, state_a, state_b);
}
void nv_rs_nvlink_hshub_log(u32 gpu_id, u32 peer_id, u32 link_mask, u32 cfg0, u32 cfg1, u32 cfg2)
{
    pr_info("nvidia_rs: GV100 NVLink HSHUB gpu=0x%08x peer=%u mask=0x%02x cfg0=0x%08x cfg1=0x%08x cfg2=0x%08x\n",
            gpu_id, peer_id, link_mask, cfg0, cfg1, cfg2);
}
#define NV_RS_MAX_RUNTIME_OWNERS 32
static DEFINE_MUTEX(runtime_owner_lock);
static struct nv_rs_gpu_owner *nv_rs_runtime_owners[NV_RS_MAX_RUNTIME_OWNERS];

u32 nv_rs_pci_gpu_id(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev;
    if (!device)
        return U32_MAX;
    pdev = to_pci_dev(device);
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

u16 nv_rs_pci_device_id(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    if (!device)
        return 0;
    return to_pci_dev(device)->device;
}

static int runtime_kthread_fn(void *data)
{
    struct nv_rs_gpu_owner *owner = data;
    int err = nv_rs_gpu_first_open(&owner->key);
    int i;
    if (!owner->runtime_parked) {
        owner->runtime_error = err ? err : -EIO;
        complete(&owner->runtime_ready);
    }
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] == owner) {
            nv_rs_runtime_owners[i] = NULL;
            break;
        }
    }
    mutex_unlock(&runtime_owner_lock);
    complete(&owner->runtime_stopped);
    return 0;
}

static struct nv_rs_gpu_owner *find_runtime_owner(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = NULL;
    int i;
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] && nv_rs_runtime_owners[i]->pci == pci) {
            owner = nv_rs_runtime_owners[i];
            break;
        }
    }
    mutex_unlock(&runtime_owner_lock);
    return owner;
}

int nv_rs_runtime_park_wait(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return 0;
    if (!owner->runtime_parked) {
        owner->runtime_parked = true;
        owner->runtime_error = 0;
        /* Release the global RM API lock while parked so additional GPUs can initialize
         * and run concurrently; re-acquire before teardown so ApiGuard stays balanced. */
        nv_rs_rm_api_unlock();
        complete(&owner->runtime_ready);
    }
    wait_event_timeout(owner->runtime_wq,
                       READ_ONCE(owner->runtime_stop_req) ||
                           READ_ONCE(owner->is_shutdown) ||
                           READ_ONCE(owner->runtime_gr_reset_req) ||
                           READ_ONCE(owner->runtime_hshub_req),
                       msecs_to_jiffies(1000));
    if (READ_ONCE(owner->runtime_stop_req) || READ_ONCE(owner->is_shutdown)) {
        nv_rs_rm_api_lock();
        return 0;
    }
    if (READ_ONCE(owner->runtime_gr_reset_req)) {
        WRITE_ONCE(owner->runtime_gr_reset_req, false);
        return 1;
    }
    if (READ_ONCE(owner->runtime_hshub_req)) {
        WRITE_ONCE(owner->runtime_hshub_req, false);
        return 3;
    }
    return 2;
}

void nv_rs_runtime_park(struct nv_rs_pci *pci)
{
    int ev;
    while ((ev = nv_rs_runtime_park_wait(pci)) != 0) {
        if (ev == 1)
            nv_rs_runtime_gr_reset_complete(pci, -ENOSYS);
        else if (ev == 3)
            nv_rs_runtime_hshub_complete(pci, -ENOSYS);
    }
}

/* Parks a runtime_kthread_fn owner that does not hold nv_rs_rm_api_lock (used by GSP-RM).
 * Returns true if a runtime owner was parked and awakened for stop, false otherwise. */
bool nv_rs_runtime_park_unlocked(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return false;
    if (!owner->runtime_parked) {
        owner->runtime_parked = true;
        owner->runtime_error = 0;
        complete(&owner->runtime_ready);
    }
    while (!READ_ONCE(owner->runtime_stop_req)) {
        if (wait_event_interruptible(owner->runtime_wq,
                                     READ_ONCE(owner->runtime_stop_req)) == -ERESTARTSYS) {
            if (kthread_should_stop())
                break;
            schedule_timeout_interruptible(msecs_to_jiffies(50));
        }
    }
    return true;
}

void nv_rs_runtime_hshub_get_args(struct nv_rs_pci *pci, u32 *out_cfg4)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner || !out_cfg4)
        return;
    out_cfg4[0] = owner->runtime_hshub_cfg[0];
    out_cfg4[1] = owner->runtime_hshub_cfg[1];
    out_cfg4[2] = owner->runtime_hshub_cfg[2];
    out_cfg4[3] = owner->runtime_hshub_cfg[3];
}

void nv_rs_runtime_hshub_complete(struct nv_rs_pci *pci, int rc)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return;
    owner->runtime_hshub_rc = rc;
    complete(&owner->runtime_hshub_done);
}

int nv_rs_runtime_request_hshub_update(struct nv_rs_pci *pci, u32 cfg0, u32 cfg1, u32 cfg2, u32 cfg6)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    unsigned long left;
    if (!owner || !owner->runtime_parked || READ_ONCE(owner->runtime_stop_req))
        return -ENODEV;
    reinit_completion(&owner->runtime_hshub_done);
    owner->runtime_hshub_cfg[0] = cfg0;
    owner->runtime_hshub_cfg[1] = cfg1;
    owner->runtime_hshub_cfg[2] = cfg2;
    owner->runtime_hshub_cfg[3] = cfg6;
    owner->runtime_hshub_rc = -EIO;
    WRITE_ONCE(owner->runtime_hshub_req, true);
    wake_up(&owner->runtime_wq);
    left = wait_for_completion_timeout(&owner->runtime_hshub_done, msecs_to_jiffies(5000));
    if (left == 0)
        return -ETIMEDOUT;
    return owner->runtime_hshub_rc;
}

void nv_rs_runtime_gr_reset_complete(struct nv_rs_pci *pci, int rc)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return;
    owner->runtime_gr_reset_rc = rc;
    complete(&owner->runtime_gr_reset_done);
}

int nv_rs_runtime_request_gr_reset(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    unsigned long left;
    if (!owner || !owner->runtime_parked || READ_ONCE(owner->runtime_stop_req))
        return -ENODEV;
    reinit_completion(&owner->runtime_gr_reset_done);
    owner->runtime_gr_reset_rc = -EIO;
    WRITE_ONCE(owner->runtime_gr_reset_req, true);
    wake_up(&owner->runtime_wq);
    left = wait_for_completion_timeout(&owner->runtime_gr_reset_done, msecs_to_jiffies(5000));
    if (left == 0)
        return -ETIMEDOUT;
    return owner->runtime_gr_reset_rc;
}

int nv_rs_gpu_owner_runtime_start(struct nv_rs_gpu_owner *owner)
{
    struct task_struct *task;
    int err, dead_err, slot = -1, i;
    if (!owner || !runtime_engines)
        return 0;
    mutex_lock(&owner->runtime_lock);
    if (READ_ONCE(owner->is_shutdown)) {
        mutex_unlock(&owner->runtime_lock);
        return -ENODEV;
    }
    /* Finding #5: Return an already-started runtime's status before consulting the
     * needs_flr table, so an unrelated mid-session client leak cannot fail new opens
     * against a healthy running GSP session. */
    if (owner->runtime_started) {
        err = owner->runtime_error;
        mutex_unlock(&owner->runtime_lock);
        return err;
    }
    dead_err = owner->boot_dead ? (owner->boot_dead_err ? owner->boot_dead_err : -EIO)
                                : nv_rs_pci_boot_dead_err(owner->pci);
    if (dead_err) {
        owner->boot_dead = true;
        owner->boot_dead_err = dead_err;
        mutex_unlock(&owner->runtime_lock);
        return dead_err;
    }
    init_completion(&owner->runtime_ready);
    init_completion(&owner->runtime_stop);
    init_completion(&owner->runtime_stopped);
    init_completion(&owner->runtime_gr_reset_done);
    init_completion(&owner->runtime_hshub_done);
    init_waitqueue_head(&owner->runtime_wq);
    owner->runtime_parked = false;
    owner->runtime_stop_req = false;
    owner->runtime_gr_reset_req = false;
    owner->runtime_gr_reset_rc = 0;
    owner->runtime_error = 0;
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] == owner) {
            slot = i;
            break;
        }
        if (slot < 0 && !nv_rs_runtime_owners[i])
            slot = i;
    }
    if (slot < 0) {
        mutex_unlock(&runtime_owner_lock);
        mutex_unlock(&owner->runtime_lock);
        return -ENOSPC;
    }
    nv_rs_runtime_owners[slot] = owner;
    mutex_unlock(&runtime_owner_lock);
    task = kthread_run(runtime_kthread_fn, owner, "nvidia_rs_rt%d", slot);
    if (IS_ERR(task)) {
        mutex_lock(&runtime_owner_lock);
        if (nv_rs_runtime_owners[slot] == owner)
            nv_rs_runtime_owners[slot] = NULL;
        mutex_unlock(&runtime_owner_lock);
        err = PTR_ERR(task);
        mutex_unlock(&owner->runtime_lock);
        return err;
    }
    wait_for_completion(&owner->runtime_ready);
    err = owner->runtime_error;
    if (err) {
        int rust_dead;
        wait_for_completion(&owner->runtime_stopped);
        rust_dead = nv_rs_pci_boot_dead_err(owner->pci);
        /* B1 + Problem #8: Latch C-side boot_dead on Hopper+/FSP COT (where a failed
         * boot leaves FSP/GSP in an unknown state until FLR) or when Rust already
         * latched boot_dead/needs_flr (e.g. GA100 H1 DMA leak). Missing firmware
         * (-ENOENT before boot DMA or FSP launch) and pre-Hopper transient errors
         * remain retryable without FLR, unbind, or rmmod. */
        if ((owner->hopper_plus && err != -ENOENT) || rust_dead) {
            owner->boot_dead = true;
            owner->boot_dead_err = rust_dead ? rust_dead :
                ((err == -ENODEV || err == -EBUSY) ? err : -EIO);
            if (!rust_dead)
                nv_rs_pci_mark_boot_dead(owner->pci, owner->boot_dead_err);
        }
    } else {
        owner->runtime_started = true;
    }
    mutex_unlock(&owner->runtime_lock);
    return err;
}

void nv_rs_gpu_owner_runtime_stop(struct nv_rs_gpu_owner *owner)
{
    if (!owner)
        return;
    mutex_lock(&owner->runtime_lock);
    if (owner->runtime_started) {
        WRITE_ONCE(owner->runtime_stop_req, true);
        wake_up(&owner->runtime_wq);
        complete(&owner->runtime_stop);
        wait_for_completion(&owner->runtime_stopped);
        owner->runtime_started = false;
        owner->runtime_parked = false;
    }
    mutex_unlock(&owner->runtime_lock);
}
void nv_rs_gpu_owner_mark_shutdown(struct nv_rs_gpu_owner *owner)
{
    if (!owner)
        return;
    mutex_lock(&owner->runtime_lock);
    WRITE_ONCE(owner->is_shutdown, true);
    if (owner->runtime_started)
        wake_up(&owner->runtime_wq);
    mutex_unlock(&owner->runtime_lock);
}
void nv_rs_bringup_note(struct nv_rs_pci *pci, u32 code, u32 value)
{
    dev_info(nv_rs_pci_device(pci), "bringup note %08x %08x\n", code, value);
}
void nv_rs_bringup_note_ratelimited(struct nv_rs_pci *pci, u32 code, u32 value)
{
    dev_info_ratelimited(nv_rs_pci_device(pci), "bringup note %08x %08x\n", code, value);
}
/* Text reported by the device firmware (bounded; may lack a terminator). */
void nv_rs_bringup_text(struct nv_rs_pci *pci, const u8 *text, u32 len)
{
    if (!text) return;
    if (len > 255) len = 255;
    dev_info(nv_rs_pci_device(pci), "bringup text %.*s\n", (int)len, (const char *)text);
}
/* Up to four little-endian qwords of a device buffer, for offline decoding. */
void nv_rs_bringup_qwords(struct nv_rs_pci *pci, u32 tag, u32 index, const u8 *data, u32 len)
{
    u64 q[4] = {0, 0, 0, 0};
    if (!data) return;
    if (len > sizeof(q)) len = sizeof(q);
    memcpy(q, data, len);
    dev_info(nv_rs_pci_device(pci), "bringup log %u %05x %016llx %016llx %016llx %016llx\n",
             tag, index, q[0], q[1], q[2], q[3]);
}
/* Boot-input dump in the stock-reference "M1BDIFF" format (four LE dwords per line). */
void nv_rs_bringup_dump(struct nv_rs_pci *pci, const char *tag, const u8 *data, u32 len)
{
    u32 i, w[4];
    if (!tag || !data) return;
    for (i = 0; i + 16 <= len; i += 16) {
        memcpy(w, data + i, sizeof(w));
        dev_info(nv_rs_pci_device(pci), "M1BDIFF %s %04x: %08x %08x %08x %08x\n",
                 tag, i, w[0], w[1], w[2], w[3]);
    }
}
void nv_rs_hardware_inventory_log(struct nv_rs_pci *pci, u32 offset, u32 value)
{
    dev_info(nv_rs_pci_device(pci), "inventory %06x %08x\n", offset, value);
}
void nv_rs_hardware_inventory_firmware(struct nv_rs_pci *pci, int error, u32 records, u32 bytes)
{
    if (error)
        dev_info(nv_rs_pci_device(pci), "inventory firmware container unavailable: %d\n", error);
    else
        dev_info(nv_rs_pci_device(pci), "inventory firmware container: %u records, %u bytes\n",
                 records, bytes);
}
/* Process context. The loader owns the buffer until the matching release. */
int nv_rs_firmware_request(struct nv_rs_pci *pci, const char *name, const u8 **data,
                           size_t *size, void **handle)
{
    const struct firmware *firmware;
    int error;
    if (!pci || !name || !data || !size || !handle)
        return -EINVAL;
    might_sleep();
    error = request_firmware(&firmware, name, nv_rs_pci_device(pci));
    if (error)
        return error;
    *data = firmware->data;
    *size = firmware->size;
    *handle = (void *)firmware;
    return 0;
}
void nv_rs_firmware_release(void *handle)
{
    release_firmware(handle);
}
void nv_rs_rm_api_lock(void) { mutex_lock(&rm_api); }
void nv_rs_rm_api_unlock(void) { mutex_unlock(&rm_api); }
unsigned long nv_rs_gpu_registry_lock(void)
{ unsigned long flags;spin_lock_irqsave(&registry_lock,flags);return flags; }
void nv_rs_gpu_registry_unlock(unsigned long flags)
{ spin_unlock_irqrestore(&registry_lock,flags); }
static struct workqueue_struct *cleanup_queue;
static atomic_t pending_owners = ATOMIC_INIT(0);
static atomic_t cleanup_retries = ATOMIC_INIT(0);
static DECLARE_WAIT_QUEUE_HEAD(owner_wait);
bool nv_rs_gpu_module_get(void) { return try_module_get(THIS_MODULE); }
void nv_rs_gpu_module_put(void) { module_put(THIS_MODULE); }
unsigned int nv_rs_gpu_owner_pending(void) { return atomic_read(&pending_owners); }
unsigned int nv_rs_gpu_owner_retries(void) { return atomic_read(&cleanup_retries); }
unsigned int nv_rs_gpu_owner_waiters(struct nv_rs_gpu_owner *owner) { return atomic_read(&owner->operation_waiters); }
static void wait_operation(struct nv_rs_gpu_owner *owner)
{
    atomic_inc(&owner->operation_waiters);
    mutex_lock(&owner->operation);
    atomic_dec(&owner->operation_waiters);
}
static int lock_operation(void *opaque)
{
    struct nv_rs_gpu_owner *owner=opaque;
    if (in_interrupt() || irqs_disabled() || in_atomic()) return -EWOULDBLOCK;
    wait_operation(owner);
    return 0;
}
static void unlock_operation(void *opaque)
{
    struct nv_rs_gpu_owner *owner=opaque;
    mutex_unlock(&owner->operation);
}
static void destroy_owner(void *opaque)
{
    struct nv_rs_gpu_owner *owner = opaque;
    kfree(owner->gpu);
    kfree(owner->open_device.name);
    /* Probe failures do not consume the caller's PCI lease. The DMA context
     * has its own retained PCI reference through any delayed cleanup. */
    if (owner->owns_pci) nv_rs_pci_put(owner->pci);
    if (atomic_dec_and_test(&pending_owners)) wake_up_all(&owner_wait);
    kfree(owner);
}
static void schedule_retry(void *opaque)
{
    struct nv_rs_gpu_owner *owner = opaque;
    atomic_inc(&cleanup_retries);
    pr_warn_ratelimited("nvidia_rs: retaining removed GPU for cleanup retry\n");
    queue_delayed_work(cleanup_queue, &owner->retry, msecs_to_jiffies(100));
}
static void retry_worker(struct work_struct *work)
{
    struct nv_rs_gpu_owner *owner = container_of(to_delayed_work(work), struct nv_rs_gpu_owner, retry);
    /* This call may destroy owner and work; no access after handoff. */
    nv_rs_gpu_retry_cleanup(owner->gpu);
}
int nv_rs_gpu_owner_queue_init(void)
{
    unsigned long flags;
    int i;
    if (!READ_ONCE(ga100_hbm_ddll) && READ_ONCE(ga100_hbm_ndiv) > 54u) {
        pr_err("nvidia_rs: ga100_hbm_ndiv=%u exceeds max 54 when ga100_hbm_ddll=0\n",
               READ_ONCE(ga100_hbm_ndiv));
        return -EINVAL;
    }
    cleanup_queue = alloc_ordered_workqueue("nvidia_rs_cleanup", WQ_MEM_RECLAIM);
    if (!cleanup_queue)
        return -ENOMEM;
    for (i = 0; i < NV_RS_MAX_HBM_SLOTS; i++) {
        nv_rs_hbm_slots[i].gpu_id = 0;
        mutex_init(&nv_rs_hbm_slots[i].lock);
        INIT_DELAYED_WORK(&nv_rs_hbm_slots[i].work, nv_rs_ga100_hbm_backoff_work_fn);
    }
    nv_rs_hbm_wq = alloc_workqueue("nvidia_rs_hbm", WQ_UNBOUND | WQ_MEM_RECLAIM, 0);
    if (!nv_rs_hbm_wq) {
        destroy_workqueue(cleanup_queue);
        cleanup_queue = NULL;
        return -ENOMEM;
    }
    spin_lock_irqsave(&nv_rs_hbm_table_lock, flags);
    nv_rs_hbm_slots_ready = true;
    spin_unlock_irqrestore(&nv_rs_hbm_table_lock, flags);
    return 0;
}
void nv_rs_gpu_owner_queue_destroy(void)
{
    /* External GPU leases pin this module, but the driver's base reference
     * must not: idle bound devices still need to reach PCI remove at unload.
     * PCI unregister has stopped new owners before this call. Retained base
     * cleanup can still have a delayed timer during MODULE_STATE_GOING, so
     * wait for owners before destroying the queue; destroy_workqueue alone
     * cannot drain delayed work whose timer has not yet queued the work.
     * The final destroy also joins a worker finishing after the zero wakeup. */
    if (cleanup_queue) {
        wait_event(owner_wait, atomic_read(&pending_owners) == 0);
        destroy_workqueue(cleanup_queue);
        cleanup_queue = NULL;
    }
}
int nv_rs_gpu_owner_create(struct nv_rs_pci *pci, const struct nv_rs_probe_info *info,
        struct nv_rs_gpu_owner **result)
{
    struct nv_rs_gpu_owner *owner;
    struct device *device;
    struct pci_dev *pdev;
    int error;
    if (!result || !pci || !info || !cleanup_queue) return -EINVAL;
    *result = NULL;
    if (nv_rs_gpu_state_align() > ARCH_KMALLOC_MINALIGN || nv_rs_gpu_state_size() > 65536) return -EINVAL;
    owner = kzalloc(sizeof(*owner), GFP_KERNEL);
    if (!owner) return -ENOMEM;
    owner->pci = pci;
    owner->hopper_plus = nv_rs_boot42_is_hopper_plus(info->boot42);
    nv_rs_pci_set_hopper_plus(pci, owner->hopper_plus);
    mutex_init(&owner->operation);
    mutex_init(&owner->runtime_lock);
    atomic_set(&owner->operation_waiters,0);
    INIT_DELAYED_WORK(&owner->retry, retry_worker);
    owner->gpu = kzalloc(nv_rs_gpu_state_size(), GFP_KERNEL);
    if (!owner->gpu) { kfree(owner); return -ENOMEM; }
    error = nv_rs_gpu_prepare_owned(pci, info, owner->gpu, owner, destroy_owner, schedule_retry, lock_operation, unlock_operation);
    if (error) { kfree(owner->gpu); kfree(owner); return error; }
    atomic_inc(&pending_owners);
    device=nv_rs_pci_device(pci);
    if (!device) error=-ENODEV;
    else {
        pdev=to_pci_dev(device);
        error=nv_rs_gpu_set_probe_identity(owner->gpu,(u32)pci_domain_nr(pdev->bus),
                pdev->bus->number,PCI_SLOT(pdev->devfn),PCI_FUNC(pdev->devfn),pdev->is_virtfn?1:0);
    }
    if (!error) error=nv_rs_gpu_registry_publish(owner->gpu,pci,&owner->key);
    if (error) {
        /* No registry publication on failure. Retain partial cleanup as usual,
         * while leaving the incoming PCI reference owned by the caller. */
        nv_rs_gpu_release_driver(owner->gpu);
        return error;
    }
    owner->registered=true;owner->owns_pci=true;
    *result = owner;
    return 0;
}
void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *owner) { return owner->gpu; }
struct nv_rs_pci *nv_rs_gpu_owner_pci(struct nv_rs_gpu_owner *owner) { return owner ? owner->pci : NULL; }

static int open_gpu(struct inode *inode, struct file *file)
{
    struct miscdevice *device = file->private_data;
    struct nv_rs_gpu_owner *owner = container_of(device, struct nv_rs_gpu_owner, open_device);
    int err, dead_err;

    /* B1 + Finding #5: In runtime mode, return an already-started runtime's status
     * before consulting needs_flr; otherwise refuse to retry a latched-failed boot. */
    mutex_lock(&owner->runtime_lock);
    if (runtime_engines && owner->runtime_started) {
        err = owner->runtime_error;
        mutex_unlock(&owner->runtime_lock);
        return err;
    }
    dead_err = owner->boot_dead ? (owner->boot_dead_err ? owner->boot_dead_err : -EIO)
                                : nv_rs_pci_boot_dead_err(owner->pci);
    if (dead_err) {
        owner->boot_dead = true;
        owner->boot_dead_err = dead_err;
        mutex_unlock(&owner->runtime_lock);
        return dead_err;
    }
    if (runtime_engines) {
        mutex_unlock(&owner->runtime_lock);
        return nv_rs_gpu_owner_runtime_start(owner);
    }
    mutex_unlock(&owner->runtime_lock);

    if (READ_ONCE(owner->is_shutdown))
        return -ENODEV;
    /* misc_open holds its registration lock through this callback.
     * Remove joins the callback before retiring and freeing the owner. */
    err = nv_rs_gpu_first_open(&owner->key);
    if (err) {
        dead_err = nv_rs_pci_boot_dead_err(owner->pci);
        if (dead_err) {
            mutex_lock(&owner->runtime_lock);
            owner->boot_dead = true;
            owner->boot_dead_err = dead_err;
            mutex_unlock(&owner->runtime_lock);
        }
    }
    return err;
}

static const struct file_operations gpu_open_operations = {
    .owner = THIS_MODULE,
    .open = open_gpu,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};

int nv_rs_gpu_owner_register_open(struct nv_rs_gpu_owner *owner)
{
    struct device *device = nv_rs_pci_device(owner->pci);
    int error;

    if (!device)
        return -ENODEV;
    if (!owner->registered || owner->open_device.name)
        return -EINVAL;
    owner->open_device.name = kasprintf(GFP_KERNEL, "nvidia-rs-%s", dev_name(device));
    if (!owner->open_device.name)
        return -ENOMEM;
    owner->open_device.parent = device;
    owner->open_device.minor = MISC_DYNAMIC_MINOR;
    owner->open_device.mode = 0600;
    owner->open_device.fops = &gpu_open_operations;
    error = misc_register(&owner->open_device);
    if (!error)
        owner->open_registered = true;
    return error;
}

void nv_rs_gpu_owner_remove(struct nv_rs_gpu_owner *owner)
{
    nv_rs_gpu_mark_removed(owner->gpu);
    if (owner->open_registered) {
        misc_deregister(&owner->open_device);
        owner->open_registered = false;
    }
    /* Ensure any runtime worker has stopped and quiesced GSP/IRQs before PCI
     * remove detaches BAR0, even if rmapi_node never registered this owner. */
    nv_rs_gpu_owner_runtime_stop(owner);
    if (owner->registered) {
        int error=nv_rs_gpu_registry_retire(owner->gpu,&owner->key);
        if (error) {
            /* A live slot may still reference this storage. Preserve its
             * driver base rather than releasing an inconsistent registration. */
            pr_err("nvidia_rs: retaining GPU after registry retirement error %d\n",error);
            return;
        }
        owner->registered=false;
    }
    /* Registry entries have been unpublished. Abort new Rust operations and
     * drain an existing sequence before PCI removal; no registry lock needed
     * by a running sequence may be held here. Hardware quiescence is a separate
     * prerequisite, not a consequence of this process-context mutex. */
    wait_operation(owner);
    /* N1 + N2 + N5: Strictly Hopper+ only. If this Hopper+ BDF is marked needs_flr,
     * perform pre-FLR checks + driver FLR + full post-FLR wait/gate before BAR0 unmap,
     * clearing needs_flr (+ module_put) only on rc==0 + gate pass. GA100 never FLRs. */
    if (owner->hopper_plus && owner->pci)
        nv_rs_pci_flr_and_gate_if_marked(owner->pci);
    nv_rs_pci_mark_removed(owner->pci);
    unlock_operation(owner);
    nv_rs_gpu_release_driver(owner->gpu);
}
