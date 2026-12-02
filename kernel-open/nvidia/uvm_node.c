// SPDX-License-Identifier: GPL-2.0
/* Character-device adapter for /dev/nvidia-rs-uvm. User memory is copied here;
 * all UVM ioctl and VA-space rules live in Rust (src/nvidia/src/uvm). */
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#if defined(CONFIG_X86)
#include <asm/cpufeature.h>
#endif
#include "gpu_owner.h"
#include "rmapi_node.h"
#include "uvm_log_rule.h"
#include "uvm_node.h"
#include "uvm_pt_mode.h"

#define NV_RS_UVM_MM_INITIALIZE 0x4b

extern size_t nv_rs_uvm_file_size(void);
extern size_t nv_rs_uvm_file_align(void);
extern int nv_rs_uvm_file_init(void *file);
extern int nv_rs_uvm_route_size(u32 command, size_t *size);
extern int nv_rs_uvm_route_status_offset(u32 command, size_t *offset);
extern int nv_rs_uvm_file_ioctl(void *file, u32 command, u8 *block, size_t length,
                                bool mm_same, void *mm_other);
extern int nv_rs_uvm_file_mmap(void *file, void *vma, u64 start, u64 end,
                               u64 offset, bool shared_rw, bool same_mm);
extern void nv_rs_uvm_file_vma_closed(void *file, u64 start, u64 end);
extern void nv_rs_uvm_file_release(void *file);
extern void nv_rs_uvm_node_cleanup(void);
extern u32 nv_rs_uvm_service_replayable_faults(u32 *pages_mapped_out, u32 *replays_out,
                                               u32 *cancelled_gpu_id_out,
                                               u64 *cancelled_inst_ptr_out,
                                               u64 *cancelled_va_out);

extern void nv_rs_uvm_pt_pool_shutdown_locked(u32 gpu_id);
extern void nv_rs_uvm_ce_pt_abandon_locked(u32 gpu_id);
extern bool nv_rs_gsp_fault_pending_locked(void);
extern u32 nv_rs_gsp_fault_service_locked(void);
extern u32 nv_rs_uvm_pt_pool_stats_read(u32 *out_gpu, u64 *out_vals, u32 cap);

/* Serializes all UVM state: files, page trees, managed ranges, semaphore pools and the
 * per-GPU page-table VRAM pools (uvm_node.rs VID_PT_POOLS). Order: nv_rs_rmapi_lock (when
 * taken) -> nv_rs_uvm_lock -> GSP RPC mutex; mmap_lock -> nv_rs_uvm_lock (rmapi_node.c). */
static DEFINE_MUTEX(nv_rs_uvm_lock);
static atomic_t nv_rs_uvm_fault_poll_active = ATOMIC_INIT(0);
static void nv_rs_uvm_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_uvm_fault_work, nv_rs_uvm_fault_work_fn);
/* Replayable fault buffers of GA100 GSP-RM GPUs (gsp_replayable_faults=1, gsp_fault.rs). */
static atomic_t nv_rs_gsp_fault_poll_active = ATOMIC_INIT(0);
/* Set by PCI .shutdown (nv_rs_gsp_fault_poll_shutdown) and never cleared: the poll does not
 * run again, whatever a later nv_rs_gsp_fault_poll_start asks. */
static atomic_t nv_rs_gsp_fault_poll_dead = ATOMIC_INIT(0);
static void nv_rs_gsp_fault_work_fn(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_rs_gsp_fault_work, nv_rs_gsp_fault_work_fn);
static const struct file_operations nv_rs_uvm_fops;

/* Coherent zeroed 4 KiB sysmem page helpers for the 5-level GV100 GPU page-table tree
 * and UVM semaphore pools, plus 16 KiB contiguous ring for GV100 replayable faults. */
int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out);
void nv_rs_uvm_free_pt_page(void *cpu_ptr);
int nv_rs_uvm_alloc_fault_ring(u64 *phys_out, void **cpu_out, u32 *entries_out);
void nv_rs_uvm_free_fault_ring(void *cpu_ptr);
u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr);
void nv_rs_uvm_fault_poll_start(void);
void nv_rs_uvm_fault_poll_stop(void);
void nv_rs_uvm_write64(void *cpu_ptr, u32 offset, u64 val);
void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val);
int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr);
int nv_rs_uvm_alloc_managed_2m(u64 *phys_out, void **cpu_pages_out);
u32 nv_rs_uvm_alloc_managed_pages(void **cpu_pages_out, u32 count);
void nv_rs_uvm_free_managed_pages(void *const *cpu_pages, u32 count);
int nv_rs_uvm_insert_pages(void *vma_ptr, u64 addr, void *const *cpu_pages, u32 count);
void *nv_rs_uvm_kvzalloc(size_t size);
void nv_rs_uvm_kvfree(void *ptr);
u32 nv_rs_uvm_pt_vidmem_mode(void);
u32 nv_rs_uvm_pt_4k_sysmem(void);
void *nv_rs_uvm_pt_ioremap(u64 phys, u64 size);
void nv_rs_uvm_pt_iounmap(void *io);
void nv_rs_uvm_pt_io_zero(void *io_page);
void nv_rs_uvm_pt_io_write64(void *io_page, u32 offset, u64 val);
void nv_rs_uvm_pt_io_write64_batch(void *io_page, u32 offset, const u64 *vals, u32 count);
void nv_rs_uvm_pt_io_zero_qwords(void *io_page, u32 offset, u32 count);
u64 nv_rs_uvm_pt_io_read64(void *io_page, u32 offset);
void nv_rs_uvm_pt_io_flush(void *io);
void nv_rs_uvm_pt_pool_shutdown(u32 gpu_id);
void nv_rs_uvm_pt_pool_shutdown_unlocked(u32 gpu_id);
void nv_rs_uvm_lock_under_rmapi(void);
void nv_rs_uvm_unlock_under_rmapi(void);
u32 nv_rs_uvm_bar1_store_probe(void);
int nv_rs_uvm_pt_bar1_probe_uc(u64 phys);
int nv_rs_uvm_pt_bar1_probe_wc(void *io_ptr, u32 gpu_id);
void nv_rs_gsp_diag(u32 tag, u64 a, u64 b, u64 c, u64 d);
bool nv_rs_fb_carve_top_down(void);
bool nv_rs_uvm_hypervisor_present(void);
int nv_rs_uvm_pt_probe_light(void *io_ptr, u64 *best_ns);
void nv_rs_uvm_pt_auto_log(u32 gpu_id, u32 mode, u32 reasons, u64 best_ns, u32 stores);
int nv_rs_uvm_pt_probe_rounds(void *io_ptr, u64 *round_ns, u32 rounds);
void nv_rs_uvm_pt_pool_hwm_note(u32 pages);
void nv_rs_uvm_pt_pool_full_once(u32 gpu_id, u64 fb_base, u32 in_use);
u32 nv_rs_gsp_route_hwm_read(u32 *out, u32 n);
void nv_rs_uvm_pt_auto_median_log(u32 gpu_id, u32 mode, u32 reasons, u64 median_ns, u64 best_ns,
                                  u32 stores, u32 rounds);
void nv_rs_uvm_pt_vidmem_resolved_set(u32 mode);
bool nv_rs_uvm_pt_ce_write(void);
void nv_rs_uvm_ce_pt_log(u32 gpu_id, u32 event, u64 a, u64 b, u64 c, u64 d);
void nv_rs_uvm_ce_pt_abandon(u32 gpu_id);

/* Opt-in: UVM GPU page-table pages from a per-GPU VRAM pool (see uvm_node.rs VidPtPool).
 * 0 = sysmem page tables (default, baseline),
 * 1 = VRAM pool with VOL=1 on vidmem PDEs (stock UVM single_pde_volta),
 * 2 = VRAM pool with VOL=0 (GPU L2-cached) on vidmem PDEs (stock RM gmmu_walk.c),
 * 3 = auto: decided per GPU session at pool creation (pt_pool.rs resolve_auto): 0 under a
 *     hypervisor, when the BAR1 store probe reads more than 20 ns per store or its canary
 *     fails, else 1. Under a hypervisor it carves and probes nothing unless bar1_store_probe=1
 *     (pt_pool.rs auto_probes).
 * 4 = auto on GA100 only (pt_pool.rs resolve_auto_median): 1 on a bare-metal
 *     GA100 whose median BAR1 store round is 20 ns per store or less and whose canary reads
 *     back, else 0; any other chip (e.g. GB202 in a VM hiding the hypervisor bit) is 0.
 *     Only bare-metal GA100 is carved and probed unless bar1_store_probe=1
 *     (pt_pool.rs auto_median_probes). Values above 4 are 0.
 * Read-only at runtime, so no pool can exist while it is 0 (except the fb_carve_top_down
 * placebo, which no page table uses; uvm_pt_mode.h nv_rs_uvm_pt_pool_possible). */
static unsigned int uvm_pt_vidmem;
module_param(uvm_pt_vidmem, uint, 0444);
MODULE_PARM_DESC(uvm_pt_vidmem,
                 "UVM GPU page-table mode on GSP-RM GPUs with physical-mode BAR1: "
                 "0=sysmem (default), 1=VRAM VOL=1, 2=VRAM VOL=0 (L2-cached), 3=auto, "
                 "4=auto on bare-metal GA100 only (median BAR1 store)");

u32 nv_rs_uvm_pt_vidmem_mode(void)
{
    return nv_rs_uvm_pt_vidmem_clamp(uvm_pt_vidmem);
}

/* Read-only status for RS_PARAMS: the page-table mode in force. uvm_pt_vidmem itself for 0, 1
 * and 2 (above 4: 0). For 3 or 4 (auto): 0 from load on under a hypervisor, else 3 or 4 until
 * the first pool decision of the load, then the mode that decision took (the latest GPU's; every
 * decision also logs a line, a chunk that could not be carved or mapped included; with 4 the
 * line names uvm_pt_vidmem_resolved=N). It can stay 3 or 4 only while no GPU session got as far
 * as a pool slot (no physical-mode BAR1, or every slot busy).
 * nv_rs_uvm_node_init sets the load value (uvm_pt_mode.h, which tests/uvm-pt-mode holds
 * against pt_pool.rs resolved_at_load). */
static unsigned int uvm_pt_vidmem_resolved;
module_param(uvm_pt_vidmem_resolved, uint, 0444);
MODULE_PARM_DESC(uvm_pt_vidmem_resolved,
                 "Read-only status: page-table mode in force (uvm_pt_vidmem, or what auto chose; "
                 "3 or 4 = auto not decided yet)");

void nv_rs_uvm_pt_vidmem_resolved_set(u32 mode)
{
    WRITE_ONCE(uvm_pt_vidmem_resolved, mode);
}

/* Read-only status parameters refuse a value at load time as well (the
 * load then fails, naming the parameter), so they always read what the driver measured. */
static int nv_rs_status_param_set(const char *val, const struct kernel_param *kp)
{
    (void)val;
    (void)kp;
    return -EPERM;
}

/* Read-only status: the most UVM page-table pool pages in use at once in any GPU's pool since
 * load (of 16384 per pool, pt_pool.rs PT_POOL_PAGES). 0 while no pool hands out a page: always
 * at uvm_pt_vidmem=0 (the default), also with the fb_carve_top_down placebo. Raised under
 * nv_rs_uvm_lock by uvm_node.rs pt_pool_note_in_use. */
static unsigned int uvm_pt_pool_hwm;
static const struct kernel_param_ops nv_rs_uvm_pt_pool_hwm_ops = {
    .set = nv_rs_status_param_set,
    .get = param_get_uint,
};
module_param_cb(uvm_pt_pool_hwm, &nv_rs_uvm_pt_pool_hwm_ops, &uvm_pt_pool_hwm, 0444);
__MODULE_PARM_TYPE(uvm_pt_pool_hwm, "uint");
MODULE_PARM_DESC(uvm_pt_pool_hwm,
                 "Read-only status: most UVM page-table pool pages in use at once since load "
                 "(of 16384 per GPU; 0 at uvm_pt_vidmem=0)");

void nv_rs_uvm_pt_pool_hwm_note(u32 pages)
{
    if (pages > READ_ONCE(uvm_pt_pool_hwm))
        WRITE_ONCE(uvm_pt_pool_hwm, pages);
}

/* A page-table pool is full and a page table falls back to sysmem: the load's first such
 * fallback prints this line whatever gsp_debug says (diag 0x00a4 carries each pool's first
 * under gsp_debug) so pool-full fallback is always visible in kernel logs. */
void nv_rs_uvm_pt_pool_full_once(u32 gpu_id, u64 fb_base, u32 in_use)
{
    pr_info_once("nvidia_rs: uvm_pt_vidmem page-table pool full on gpu=0x%08x (FB 0x%llx, %u of "
                 "16384 pages in use): further page tables fall back to sysmem\n",
                 gpu_id, (unsigned long long)fb_base, in_use);
}

/* Per-GPU page-table pool telemetry: "0xGPU=in_use/hwm/cap/fallbacks ..." (or "none").
 * Takes nv_rs_uvm_lock after kernel_param_lock (nothing takes kernel_param_lock under it). */
static int nv_rs_uvm_pt_pool_stats_get(char *buf, const struct kernel_param *kp)
{
    u32 gpus[16];
    u64 vals[16 * 4];
    u32 n;
    u32 i;
    int len = 0;

    (void)kp;
    mutex_lock(&nv_rs_uvm_lock);
    n = nv_rs_uvm_pt_pool_stats_read(gpus, vals, ARRAY_SIZE(gpus));
    mutex_unlock(&nv_rs_uvm_lock);
    if (n == 0)
        return scnprintf(buf, PAGE_SIZE, "none\n");
    for (i = 0; i < n; i++)
        len += scnprintf(buf + len, PAGE_SIZE - len, "%s0x%08x=%llu/%llu/%llu/%llu",
                         i ? " " : "", gpus[i],
                         (unsigned long long)vals[i * 4U + 0U],
                         (unsigned long long)vals[i * 4U + 1U],
                         (unsigned long long)vals[i * 4U + 2U],
                         (unsigned long long)vals[i * 4U + 3U]);
    len += scnprintf(buf + len, PAGE_SIZE - len, "\n");
    return len;
}

static const struct kernel_param_ops nv_rs_uvm_pt_pool_stats_ops = {
    .set = nv_rs_status_param_set,
    .get = nv_rs_uvm_pt_pool_stats_get,
};
module_param_cb(uvm_pt_pool_stats, &nv_rs_uvm_pt_pool_stats_ops, NULL, 0444);
MODULE_PARM_DESC(uvm_pt_pool_stats,
                 "Read-only status: per-GPU UVM page-table pool in_use/hwm/cap/fallbacks");

/* Read-only status: fill of the fixed GSP route and tracking tables,
 * formatted as "name=now/peak/cap" per table: now = entries a scan
 * walks today (the table's high-water mark), peak = most in use at once since load, cap = its
 * capacity. Order and names: rmapi_node.rs GSP_ROUTE_HWM_TABLES. A read takes nv_rs_rmapi_lock
 * (after kernel_param_lock, which nothing takes under nv_rs_rmapi_lock) and waits for an RM call
 * in flight. It lives here because rmapi_node.c is shared with the EDU guest build. */
static int nv_rs_gsp_route_hwm_get(char *buf, const struct kernel_param *kp)
{
    static const char *const names[] = {
        "clients", "objects", "memories", "channels", "tsgs", "vaspaces", "bar1_maps",
        "fb_allocs", "fast_channels", "fast_tsgs", "fast_descendants",
    };
    u32 v[ARRAY_SIZE(names) * 3];
    u32 got;
    u32 i;
    int len = 0;

    (void)kp;
    nv_rs_rmapi_node_lock();
    got = nv_rs_gsp_route_hwm_read(v, ARRAY_SIZE(v));
    nv_rs_rmapi_node_unlock();
    for (i = 0; i + 3U <= got && i / 3U < ARRAY_SIZE(names); i += 3U)
        len += scnprintf(buf + len, PAGE_SIZE - len, "%s%s=%u/%u/%u", i ? " " : "",
                         names[i / 3U], v[i], v[i + 1U], v[i + 2U]);
    len += scnprintf(buf + len, PAGE_SIZE - len, "\n");
    return len;
}

static const struct kernel_param_ops nv_rs_gsp_route_hwm_ops = {
    .set = nv_rs_status_param_set,
    .get = nv_rs_gsp_route_hwm_get,
};
module_param_cb(gsp_route_hwm, &nv_rs_gsp_route_hwm_ops, NULL, 0444);
__MODULE_PARM_TYPE(gsp_route_hwm, "string");
MODULE_PARM_DESC(gsp_route_hwm,
                 "Read-only status: fill of the GSP route and tracking tables as "
                 "name=now/peak/capacity (now: entries scanned, peak: most in use since load)");

/* The CPU reports a hypervisor (CPUID leaf 1 ECX bit 31, set in hypervisor guests such as ESXi). Unknown
 * outside x86: treated as a guest, so auto keeps sysmem page tables there. */
bool nv_rs_uvm_hypervisor_present(void)
{
#if defined(CONFIG_X86)
    return boot_cpu_has(X86_FEATURE_HYPERVISOR);
#else
    return true;
#endif
}

/* Opt-in hybrid page tables (optimization wave plan 3.1), only with a VRAM pool
 * (uvm_pt_vidmem non-zero): 1 = 4 KiB leaf tables and split tables (made when a 2 MiB or
 * 512 MiB leaf is split, PDE0 directories included) in sysmem, the other directories and the
 * 64 KiB tables in the pool. 0 (default) and any other value: every page of a pool tree from the
 * pool, as before. */
static unsigned int uvm_pt_4k_sysmem;
module_param(uvm_pt_4k_sysmem, uint, 0444);
MODULE_PARM_DESC(uvm_pt_4k_sysmem,
                 "With uvm_pt_vidmem non-zero: 1=4 KiB leaf and split page tables in sysmem, "
                 "other directories and 64 KiB tables in VRAM (default 0)");

u32 nv_rs_uvm_pt_4k_sysmem(void)
{
    return uvm_pt_4k_sysmem;
}

/* Opt-in (optimization wave plan 2.3): when uvm_pt_vidmem places 4 KiB leaf page tables in
 * VRAM, DMA-copy bulk (>=64 PTE) leaf writes and unmaps through a dedicated physical-mode
 * kernel Copy Engine channel from a pre-allocated 256 KiB coherent sysmem staging buffer.
 * Default false (N): bit-identical to BAR1-only page-table writes. */
static bool uvm_pt_ce_write;
module_param(uvm_pt_ce_write, bool, 0444);
MODULE_PARM_DESC(uvm_pt_ce_write,
                 "Opt-in: DMA-copy bulk (>=64 PTE) 4 KiB VRAM page-table updates via CE "
                 "when uvm_pt_vidmem is enabled (default N)");

bool nv_rs_uvm_pt_ce_write(void)
{
    return uvm_pt_ce_write;
}

/* Telemetry and lifecycle log for the CE page-table writer (ce_pt.rs).
 * event: 1=ready (a=ce, b=pce_mask, c=chid, d=runlist),
 *        2=setup_failed (a=step, b=status, c=detail, d=ce),
 *        3=runtime_fallback (a=reason, b=ce_pt_ops, c=ce_pt_bytes, d=ce_pt_fallbacks),
 *        4=teardown_summary (a=ce_pt_ops, b=ce_pt_bytes, c=ce_pt_ns, d=ce_pt_fallbacks). */
void nv_rs_uvm_ce_pt_log(u32 gpu_id, u32 event, u64 a, u64 b, u64 c, u64 d)
{
    switch (event) {
    case 1:
        pr_info("nvidia_rs: uvm_pt_ce_write gpu=0x%08x ready ce=COPY%llu pce_mask=0x%llx "
                "chid=%llu runlist=%llu\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 2:
        pr_warn("nvidia_rs: uvm_pt_ce_write gpu=0x%08x setup failed step=%llu status=0x%llx "
                "detail=0x%llx ce=%llu; falling back to BAR1\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 3:
        pr_warn("nvidia_rs: uvm_pt_ce_write gpu=0x%08x runtime fallback reason=%llu "
                "ce_pt_ops=%llu ce_pt_bytes=%llu ce_pt_fallbacks=%llu\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 4:
        pr_info("nvidia_rs: uvm_pt_ce_write gpu=0x%08x teardown "
                "ce_pt_ops=%llu ce_pt_bytes=%llu ce_pt_ns=%llu ce_pt_fallbacks=%llu\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 5:
        pr_warn("nvidia_rs: uvm_pt_ce_write gpu=0x%08x CE/PCE overlap with scrubber "
                "ce=COPY%llu pce_mask=0x%llx scrub_pce=0x%llx scrub_ce=0x%llx\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 6:
        pr_warn("nvidia_rs: uvm_pt_ce_write gpu=0x%08x stop unconfirmed reason=%llu "
                "detail=0x%llx ops=%llu fallbacks=%llu; quarantining batch pages\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
        break;
    case 7: {
        const char *src = "unknown";
        if (d == 0)
            src = "live";
        else if (d == 1)
            src = "cached";
        else if (d == 2)
            src = "mismatch";
        else if (d == 3)
            src = "live_zero";
        else if (d == 4)
            src = "unavailable";
        if (d == 2) {
            pr_warn("nvidia_rs: uvm_pt_ce_write gpu=0x%08x pce ce=COPY%llu status=0x%llx "
                    "live=0x%llx plan=0x%llx src=%s\n",
                    gpu_id, (unsigned long long)a, (unsigned long long)b,
                    (unsigned long long)(c >> 32), (unsigned long long)(c & 0xffffffffULL), src);
        } else {
            pr_info("nvidia_rs: uvm_pt_ce_write gpu=0x%08x pce ce=COPY%llu status=0x%llx "
                    "live=0x%llx plan=0x%llx src=%s\n",
                    gpu_id, (unsigned long long)a, (unsigned long long)b,
                    (unsigned long long)(c >> 32), (unsigned long long)(c & 0xffffffffULL), src);
        }
        break;
    }
    default:
        break;
    }
}

#define NV_RS_UVM_PT_PAGE 4096U

/* CPU mapping of one pool chunk: BAR1 runs in physical mode, so BAR1 offset X is FB byte X.
 * Write-combined, like the user BAR1 mappings of the same VRAM (rmapi_node.c). */
void *nv_rs_uvm_pt_ioremap(u64 phys, u64 size)
{
    if (!phys || !size || size > SZ_256M || (phys & (NV_RS_UVM_PT_PAGE - 1)))
        return NULL;
    return (void __force *)ioremap_wc((resource_size_t)phys, (unsigned long)size);
}

void nv_rs_uvm_pt_iounmap(void *io)
{
    if (io)
        iounmap((void __iomem *)io);
}

/* A run of count page-table qwords from byte offset of a pool page: 8-byte aligned and inside
 * the page, or NULL and the run is ignored whole. */
static u64 __iomem *nv_rs_uvm_pt_io_run(void *io_page, u32 offset, u32 count)
{
    if (!io_page || (offset & 7U) || offset > NV_RS_UVM_PT_PAGE ||
        count > (NV_RS_UVM_PT_PAGE - offset) / 8U)
        return NULL;
    return (u64 __iomem *)((u8 __iomem *)io_page + offset);
}

/* Zero qwords from offset, back to back. Not memset_io: where BAR1 stores do not combine (the
 * ESXi hypervisor guest, bar1_store_probe) a 4 KiB memset_io took 117 us, as long as 4096 writeq
 * (one store per byte), where these 512 writeq take about 15 us. */
void nv_rs_uvm_pt_io_zero_qwords(void *io_page, u32 offset, u32 count)
{
    u64 __iomem *dst = nv_rs_uvm_pt_io_run(io_page, offset, count);
    u32 i;

    if (!dst)
        return;
    for (i = 0; i < count; i++)
        writeq(0, dst + i);
}

/* Zeroes a newly allocated pool page. The wmb() drains the write-combining buffers so the
 * zeros reach the GPU before any later store, in particular the PDE that publishes the page
 * (WC stores to different lines may otherwise be reordered). */
void nv_rs_uvm_pt_io_zero(void *io_page)
{
    if (!io_page)
        return;
    nv_rs_uvm_pt_io_zero_qwords(io_page, 0, NV_RS_UVM_PT_PAGE / 8U);
    wmb();
}

void nv_rs_uvm_pt_io_write64(void *io_page, u32 offset, u64 val)
{
    if (io_page && offset <= NV_RS_UVM_PT_PAGE - sizeof(u64))
        writeq(val, (u8 __iomem *)io_page + offset);
}

/* Stores vals[0..count) (write-back memory) from offset, in order, in one call. Through
 * nv_rs_uvm_pt_io_write64 each entry paid a call, the return thunk, a counter update and stack
 * traffic between two BAR1 stores, and cost 150-175 ns in an ESXi guest against 28 ns for back-to-back
 * writeq (bar1_store_probe). Here 8 values are loaded into registers and stored back to back,
 * with no store to write-back memory in between. GPU visibility stays with the caller's
 * nv_rs_uvm_pt_io_flush before the TLB invalidate, as for single stores. */
void nv_rs_uvm_pt_io_write64_batch(void *io_page, u32 offset, const u64 *vals, u32 count)
{
    u64 __iomem *dst = nv_rs_uvm_pt_io_run(io_page, offset, count);
    u32 i = 0;

    if (!dst || !vals)
        return;
    for (; i + 8U <= count; i += 8U) {
        u64 v0 = vals[i], v1 = vals[i + 1], v2 = vals[i + 2], v3 = vals[i + 3];
        u64 v4 = vals[i + 4], v5 = vals[i + 5], v6 = vals[i + 6], v7 = vals[i + 7];

        writeq(v0, dst + i);
        writeq(v1, dst + i + 1);
        writeq(v2, dst + i + 2);
        writeq(v3, dst + i + 3);
        writeq(v4, dst + i + 4);
        writeq(v5, dst + i + 5);
        writeq(v6, dst + i + 6);
        writeq(v7, dst + i + 7);
    }
    for (; i < count; i++)
        writeq(vals[i], dst + i);
}

u64 nv_rs_uvm_pt_io_read64(void *io_page, u32 offset)
{
    if (!io_page || offset > NV_RS_UVM_PT_PAGE - sizeof(u64))
        return 0;
    return readq((u8 __iomem *)io_page + offset);
}

/* Makes every earlier page-table store through the pool mapping visible to the GPU before a
 * TLB invalidate or a page-directory registration. CPU stores through a WC BAR1 mapping are
 * posted and route into GPU L2 on Volta/Turing/Ampere (stock kbusFlushSingle_GV100
 * BUS_FLUSH_VIDEO_MEMORY, gpu_vaspace.c:1747): mb() drains the write-combining buffers and
 * orders the read below after the drain. The non-posted BAR1 read cannot pass prior posted
 * BAR1 writes, so its completion guarantees they have reached GPU L2 for both VOL=1 (mode 1)
 * and VOL=0 L2-cached (mode 2) vidmem PDEs without an L2-dirty HBM writeback. */
void nv_rs_uvm_pt_io_flush(void *io)
{
    if (!io)
        return;
    mb();
    (void)readq((u8 __iomem *)io);
}

/* Opt-in diagnostic (optimization wave plan 2.2): at page-table pool creation, times BAR1 stores
 * into the first 256 KiB of the fresh chunk, before the pool hands out any page. Uncached first,
 * through a 64 KiB ioremap_uc made and dropped before the pool's own ioremap_wc exists (x86 PAT
 * gives a second mapping of a range the first one's type, without a log line), then
 * write-combined through the pool mapping. Every timed run ends in mb() and a readq, so it
 * covers delivery to the GPU. The probed bytes are zeroed again through the pool mapping (every
 * pool page is zeroed at hand-out as well). 16- and 32-byte stores (kernel_fpu_begin) are left
 * to probe builds. Results: diag 0x00a7 lines 0-3 and 5, and two log lines. */
static unsigned int bar1_store_probe;
module_param(bar1_store_probe, uint, 0444);
MODULE_PARM_DESC(bar1_store_probe,
                 "1=time uncached and write-combined BAR1 stores at UVM page-table pool creation "
                 "(gsp_diag 0x00a7 and one log line; default 0)");

u32 nv_rs_uvm_bar1_store_probe(void)
{
    return bar1_store_probe;
}

#define NV_RS_PT_PROBE_UC_BYTES SZ_64K
#define NV_RS_PT_PROBE_SPAN (256U * 1024U)
#define NV_RS_PT_PROBE_STORES 4096U

/* Results of the probe in progress (pool creation holds nv_rs_uvm_lock). */
enum {
    NV_RS_PT_PROBE_STATUS = 0, /* bit 0 UC map failed, 1 UC ran, 2 no WC map, 3 WC ran */
    NV_RS_PT_PROBE_UC_STORES,  /* ns: 4096 writeq, mb, readq; uncached */
    NV_RS_PT_PROBE_UC_READS,   /* ns: 16 readq; uncached */
    NV_RS_PT_PROBE_WC_BURST,   /* ns: 8, 32, 64, 128, 512, 4096 writeq, mb, readq each */
    NV_RS_PT_PROBE_WC_MEMSET = NV_RS_PT_PROBE_WC_BURST + 6, /* ns: 4 KiB memset_io, mb, readq */
    NV_RS_PT_PROBE_WC_STRIDE,  /* ns: 4096 writeq one per 64-byte line, mb, readq */
    NV_RS_PT_PROBE_REZERO,     /* ns: 256 KiB memset_io, mb, readq */
    NV_RS_PT_PROBE_CHECK,      /* first | last qword read after the re-zero: 0 expected */
    NV_RS_PT_PROBE_RUN_BATCH,  /* ns: nv_rs_uvm_pt_io_write64_batch of 512 qwords, mb, readq */
    NV_RS_PT_PROBE_RUN_WBSTORE, /* ns: 512 x (writeq, store to WB memory), mb, readq */
    NV_RS_PT_PROBE_RUN_WBLOAD, /* ns: 512 x writeq of a value loaded from WB memory, mb, readq */
    NV_RS_PT_PROBE_COUNT
};
static u64 nv_rs_pt_probe[NV_RS_PT_PROBE_COUNT];
/* Source values and a write-back sink for the three 512-store runs. */
static u64 nv_rs_pt_probe_vals[512];
static u64 nv_rs_pt_probe_sink;

static inline void nv_rs_pt_probe_writeq(void *io, size_t off, u64 val)
{
    writeq(val, (u8 __iomem *)io + off);
}

static inline u64 nv_rs_pt_probe_readq(void *io, size_t off)
{
    return readq((u8 __iomem *)io + off);
}

static inline void nv_rs_pt_probe_mb(void)
{
    mb();
}

static inline void nv_rs_pt_probe_memset_byte(void *io, u8 byte, size_t bytes)
{
    memset_io((void __iomem *)io, byte, bytes);
}

static inline void nv_rs_pt_probe_memset_zero(void *io, size_t bytes)
{
    memset_io((void __iomem *)io, 0, bytes);
}

static inline void nv_rs_pt_probe_write_batch512(void *io, const u64 *vals)
{
    nv_rs_uvm_pt_io_write64_batch(io, 0, vals, 512U);
}

static inline void nv_rs_pt_probe_wb_store(u64 *sink, u64 val)
{
    WRITE_ONCE(*sink, val);
}

static inline u64 nv_rs_pt_probe_wb_load(const u64 *src)
{
    return READ_ONCE(*src);
}

static inline u64 nv_rs_pt_probe_now_ns(void)
{
    return ktime_get_ns();
}

#include "uvm_pt_probe.h"

/* The uncached half, on BAR1 address phys of the fresh chunk (no mapping of it exists yet).
 * Returns 0 normally (including when ioremap_uc failed without bus loss), or -EIO on PCIe
 * bus loss so callers abort all further BAR1 mappings and MMIO. */
int nv_rs_uvm_pt_bar1_probe_uc(u64 phys)
{
    void __iomem *uc;
    bool ok;

    memset(nv_rs_pt_probe, 0, sizeof(nv_rs_pt_probe));
    uc = phys ? ioremap_uc((resource_size_t)phys, NV_RS_PT_PROBE_UC_BYTES) : NULL;
    if (!uc) {
        nv_rs_pt_probe[NV_RS_PT_PROBE_STATUS] = 1;
        return 0;
    }
    ok = nv_rs_pt_probe_diag_uc((void __force *)uc, &nv_rs_pt_probe[NV_RS_PT_PROBE_UC_STORES],
                                &nv_rs_pt_probe[NV_RS_PT_PROBE_UC_READS]);
    iounmap(uc);
    if (!ok) {
        nv_rs_pt_probe[NV_RS_PT_PROBE_STATUS] = 2 | 16;
        pr_warn("nvidia_rs: BAR1 store probe UC aborted on bus loss (status=0x%llx)\n",
                (unsigned long long)nv_rs_pt_probe[NV_RS_PT_PROBE_STATUS]);
        return -EIO;
    }
    nv_rs_pt_probe[NV_RS_PT_PROBE_STATUS] = 2;
    return 0;
}

/* The write-combined half, through the pool's mapping io_ptr (NULL: the mapping failed, only
 * the uncached half is reported), then the re-zero and the report. Returns 0 normally, or -EIO
 * if any burst drain or readback observed bus loss (stopping all further BAR1 MMIO). */
int nv_rs_uvm_pt_bar1_probe_wc(void *io_ptr, u32 gpu_id)
{
    u64 *r = nv_rs_pt_probe;
    u64 g = (u64)gpu_id << 32;
    int rc = 0;

    if (io_ptr) {
        struct nv_rs_pt_diag_wc_res res = { { 0 } };
        bool ok = nv_rs_pt_probe_diag_wc(io_ptr, NV_RS_PT_PROBE_SPAN, nv_rs_pt_probe_vals,
                                         &nv_rs_pt_probe_sink, &res);
        u32 k;

        for (k = 0; k < 6U; k++)
            r[NV_RS_PT_PROBE_WC_BURST + k] = res.wc_burst[k];
        r[NV_RS_PT_PROBE_WC_MEMSET] = res.wc_memset;
        r[NV_RS_PT_PROBE_WC_STRIDE] = res.wc_stride;
        r[NV_RS_PT_PROBE_RUN_BATCH] = res.run_batch;
        r[NV_RS_PT_PROBE_RUN_WBSTORE] = res.run_wbstore;
        r[NV_RS_PT_PROBE_RUN_WBLOAD] = res.run_wbload;
        r[NV_RS_PT_PROBE_REZERO] = res.rezero;
        r[NV_RS_PT_PROBE_CHECK] = res.check;
        if (ok) {
            r[NV_RS_PT_PROBE_STATUS] |= 8;
        } else {
            r[NV_RS_PT_PROBE_STATUS] |= 16;
            rc = -EIO;
        }
    } else {
        r[NV_RS_PT_PROBE_STATUS] |= 4;
    }
    /* 0x00a7 a = gpu_id << 32 | line, b,c,d in ns: 0 UC stores, UC reads, status; 1, 2 WC bursts
     * of 8, 32, 64 | 128, 512, 4096; 3 memset 4K, stride, re-zero; 5 batch, wbstore, wbload. */
    nv_rs_gsp_diag(0x00a7, g | 0, r[NV_RS_PT_PROBE_UC_STORES], r[NV_RS_PT_PROBE_UC_READS],
                   r[NV_RS_PT_PROBE_STATUS]);
    nv_rs_gsp_diag(0x00a7, g | 1, r[NV_RS_PT_PROBE_WC_BURST], r[NV_RS_PT_PROBE_WC_BURST + 1],
                   r[NV_RS_PT_PROBE_WC_BURST + 2]);
    nv_rs_gsp_diag(0x00a7, g | 2, r[NV_RS_PT_PROBE_WC_BURST + 3],
                   r[NV_RS_PT_PROBE_WC_BURST + 4], r[NV_RS_PT_PROBE_WC_BURST + 5]);
    nv_rs_gsp_diag(0x00a7, g | 3, r[NV_RS_PT_PROBE_WC_MEMSET], r[NV_RS_PT_PROBE_WC_STRIDE],
                   r[NV_RS_PT_PROBE_REZERO]);
    nv_rs_gsp_diag(0x00a7, g | 5, r[NV_RS_PT_PROBE_RUN_BATCH], r[NV_RS_PT_PROBE_RUN_WBSTORE],
                   r[NV_RS_PT_PROBE_RUN_WBLOAD]);
    pr_info("nvidia_rs: BAR1 store probe gpu=0x%08x status=0x%llx%s: UC 4096 writeq %llu ns, "
            "16 readq %llu ns; WC writeq x8/x32/x64/x128/x512/x4096 %llu/%llu/%llu/%llu/%llu/%llu ns, "
            "memset_io 4K %llu ns, 4096 writeq 64 B apart %llu ns, re-zero 256K %llu ns "
            "(check 0x%llx)\n",
            gpu_id, (unsigned long long)r[NV_RS_PT_PROBE_STATUS],
            rc < 0 ? " (BUS LOSS)" : "",
            (unsigned long long)r[NV_RS_PT_PROBE_UC_STORES],
            (unsigned long long)r[NV_RS_PT_PROBE_UC_READS],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST + 1],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST + 2],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST + 3],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST + 4],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_BURST + 5],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_MEMSET],
            (unsigned long long)r[NV_RS_PT_PROBE_WC_STRIDE],
            (unsigned long long)r[NV_RS_PT_PROBE_REZERO],
            (unsigned long long)r[NV_RS_PT_PROBE_CHECK]);
    pr_info("nvidia_rs: BAR1 store probe gpu=0x%08x runs of 512 writeq: batch %llu ns, "
            "each then a WB store %llu ns, each of a WB load %llu ns\n",
            gpu_id, (unsigned long long)r[NV_RS_PT_PROBE_RUN_BATCH],
            (unsigned long long)r[NV_RS_PT_PROBE_RUN_WBSTORE],
            (unsigned long long)r[NV_RS_PT_PROBE_RUN_WBLOAD]);
    return rc;
}

/* The auto mode's probe (uvm_pt_vidmem=3; pt_pool.rs AUTO_PROBE_*), through the fresh chunk's
 * write-combined mapping before the pool hands out a page: 3 rounds of 4096 writeq over its first
 * 8 pages, each closed by mb() and a readq; *best_ns gets the fastest round. Then a canary, a
 * distinct value in the first and last qword of each page, read back after the drain, and the
 * 8 pages zeroed again and read back. Returns 1 when everything read back as written, 0 if not
 * (or without a mapping). */
int nv_rs_uvm_pt_probe_light(void *io_ptr, u64 *best_ns)
{
    u64 rounds_ns[3] = { U64_MAX, U64_MAX, U64_MAX };
    u64 best = U64_MAX;
    int ok;
    u32 i;

    if (!io_ptr || !best_ns)
        return 0;
    ok = nv_rs_pt_probe_run_rounds(io_ptr, rounds_ns, 3U, 0x6ac0000000000000ULL,
                                   0xca0a000000000000ULL);
    for (i = 0; i < 3U; i++) {
        if (rounds_ns[i] < best)
            best = rounds_ns[i];
    }
    if (best != U64_MAX)
        *best_ns = best;
    return ok;
}

/* One line per auto decision (reasons: pt_pool.rs auto_reason bits). stores == 0: nothing was
 * measured, because no chunk could be carved or mapped for the session (no probe), or because
 * under a hypervisor without bar1_store_probe=1 none was carved (skipped, bit 4). */
void nv_rs_uvm_pt_auto_log(u32 gpu_id, u32 mode, u32 reasons, u64 best_ns, u32 stores)
{
    u64 x100 = stores ? best_ns * 100ULL / stores : 0;

    if (!stores) {
        pr_info("nvidia_rs: uvm_pt_vidmem=3 (auto) gpu=0x%08x resolved to %u%s%s; BAR1 store not "
                "measured (%s)\n",
                gpu_id, mode, (reasons & 1U) ? ", hypervisor" : "",
                (reasons & 2U) ? ", no probe" : "",
                (reasons & 16U) ? "not probed under a hypervisor; bar1_store_probe=1 measures it"
                                : "no page-table pool chunk");
        return;
    }
    pr_info("nvidia_rs: uvm_pt_vidmem=3 (auto) gpu=0x%08x resolved to %u%s%s%s%s; BAR1 "
            "write-combined store %llu.%02llu ns (fastest of 3 rounds of %u)\n",
            gpu_id, mode, (reasons & 1U) ? ", hypervisor" : "", (reasons & 2U) ? ", no probe" : "",
            (reasons & 4U) ? ", canary FAILED" : "", (reasons & 8U) ? ", slow store" : "",
            (unsigned long long)(x100 / 100ULL), (unsigned long long)(x100 % 100ULL), stores);
}

/* The uvm_pt_vidmem=4 probe (pt_pool.rs AUTO_MEDIAN_ROUNDS, resolve_auto_median), through the
 * fresh chunk's write-combined mapping before the pool hands out a page: rounds (1 to 8) rounds
 * of 4096 writeq over its first 8 pages, each closed by mb() and a readq, every round's ns kept
 * in round_ns[] for the median. Then the canary of nv_rs_uvm_pt_probe_light: a distinct value in
 * the first and last qword of each page, read back after the drain, and the 8 pages zeroed
 * again and read back. Returns 1 when everything read back as written, 0 if not (or without a
 * mapping, or with a round count out of range, when round_ns is left as it was). */
int nv_rs_uvm_pt_probe_rounds(void *io_ptr, u64 *round_ns, u32 rounds)
{
    return nv_rs_pt_probe_run_rounds(io_ptr, round_ns, rounds, 0x6a40000000000000ULL,
                                     0xca4a000000000000ULL);
}

/* One line per uvm_pt_vidmem=4 decision (reasons: pt_pool.rs auto_reason bits; 32 = not GA100),
 * naming the status it sets (uvm_pt_vidmem_resolved=N) and the median and fastest of its rounds
 * per store. stores == 0: nothing was measured, because no chunk could be carved or mapped for
 * the session (no probe), or because none was carved (skipped, bit 4: a chip but GA100, or a
 * hypervisor, without bar1_store_probe=1). */
void nv_rs_uvm_pt_auto_median_log(u32 gpu_id, u32 mode, u32 reasons, u64 median_ns, u64 best_ns,
                                  u32 stores, u32 rounds)
{
    u64 med = stores ? median_ns * 100ULL / stores : 0;
    u64 best = stores ? best_ns * 100ULL / stores : 0;

    if (!stores) {
        pr_info("nvidia_rs: uvm_pt_vidmem=4 (auto GA100) gpu=0x%08x "
                "uvm_pt_vidmem_resolved=%u%s%s%s; BAR1 store not measured (%s)\n",
                gpu_id, mode, (reasons & 32U) ? ", not GA100" : "",
                (reasons & 1U) ? ", hypervisor" : "", (reasons & 2U) ? ", no probe" : "",
                (reasons & 16U) ? "not probed off bare-metal GA100; bar1_store_probe=1 measures it"
                                : "no page-table pool chunk");
        return;
    }
    pr_info("nvidia_rs: uvm_pt_vidmem=4 (auto GA100) gpu=0x%08x "
            "uvm_pt_vidmem_resolved=%u%s%s%s%s%s; BAR1 write-combined store median "
            "%llu.%02llu ns best %llu.%02llu ns (%u rounds of %u)\n",
            gpu_id, mode, (reasons & 32U) ? ", not GA100" : "",
            (reasons & 1U) ? ", hypervisor" : "", (reasons & 2U) ? ", no probe" : "",
            (reasons & 4U) ? ", canary FAILED" : "", (reasons & 8U) ? ", slow store" : "",
            (unsigned long long)(med / 100ULL), (unsigned long long)(med % 100ULL),
            (unsigned long long)(best / 100ULL), (unsigned long long)(best % 100ULL), rounds,
            stores);
}

/* Shuts down the page-table pool of gpu_id (0: every pool) before GSP-RM teardown restores
 * BAR1 to virtual mode or the CPU-RM FB allocator is purged: trees still holding pool pages
 * become unusable, the mapping goes and the chunk returns to GSP_FB_ALLOC.
 *
 * Caller holds nv_rs_rmapi_lock (GSP_FB_ALLOC is guarded by it) and none of nv_rs_uvm_lock,
 * rm_api, the GSP RPC mutex or mmap_lock: this takes nv_rs_uvm_lock, which orders after
 * nv_rs_rmapi_lock and before the others. */
void nv_rs_uvm_pt_pool_shutdown(u32 gpu_id)
{
    /* A pool exists only with uvm_pt_vidmem non-zero, or as the fb_carve_top_down placebo
     * (uvm_pt_mode.h; tests/uvm-pt-mode holds the rule against pt_pool.rs pool_possible). */
    if (!nv_rs_uvm_pt_pool_possible(uvm_pt_vidmem, nv_rs_fb_carve_top_down()))
        return;
    nv_rs_rmapi_node_assert_held();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_pt_pool_shutdown_locked(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
}

/* As nv_rs_uvm_pt_pool_shutdown for a caller that holds none of the driver locks (GSP-RM boot
 * over a live session, node exit): takes nv_rs_rmapi_lock, then nv_rs_uvm_lock. */
void nv_rs_uvm_pt_pool_shutdown_unlocked(u32 gpu_id)
{
    if (!nv_rs_uvm_pt_pool_possible(uvm_pt_vidmem, nv_rs_fb_carve_top_down()))
        return;
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_pt_pool_shutdown_locked(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
}

/* Lock order: nv_rs_rmapi_lock -> nv_rs_uvm_lock (used by cross-GPU 0x57/0x58 BAR1 P2P). */
void nv_rs_uvm_lock_under_rmapi(void)
{
    nv_rs_rmapi_node_assert_held();
    mutex_lock(&nv_rs_uvm_lock);
}

void nv_rs_uvm_unlock_under_rmapi(void)
{
    mutex_unlock(&nv_rs_uvm_lock);
}

/* Abandons any kept CE PT page tree of gpu_id after GSP-RM teardown could not verify GPU stop
 * (rmapi_node::gsp_end_session). Caller holds nv_rs_rmapi_lock; takes nv_rs_uvm_lock in canonical
 * order (nv_rs_rmapi_lock -> nv_rs_uvm_lock). No-op when uvm_pt_ce_write=N. */
void nv_rs_uvm_ce_pt_abandon(u32 gpu_id)
{
    if (!uvm_pt_ce_write || !gpu_id)
        return;
    nv_rs_rmapi_node_assert_held();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_ce_pt_abandon_locked(gpu_id);
    mutex_unlock(&nv_rs_uvm_lock);
}

static void nv_rs_uvm_fault_work_fn(struct work_struct *work)
{
    u32 mapped = 0;
    u32 replays = 0;
    u32 raw = 0;
    u32 cancelled_gpu_id = 0;
    u64 cancelled_inst_ptr = 0;
    u64 cancelled_va = 0;
    (void)work;
    if (!atomic_read(&nv_rs_uvm_fault_poll_active))
        return;
    /* Trylocks only (nv_rs_rmapi_lock, then nv_rs_uvm_lock): nv_rs_uvm_fault_poll_stop()
     * cancels this work synchronously from runtime deactivation, which holds
     * nv_rs_rmapi_lock (and rm_api on GV100). Faults left in the ring wait a tick. */
    if (nv_rs_rmapi_node_trylock()) {
        if (mutex_trylock(&nv_rs_uvm_lock)) {
            raw = nv_rs_uvm_service_replayable_faults(&mapped, &replays,
                                                      &cancelled_gpu_id,
                                                      &cancelled_inst_ptr,
                                                      &cancelled_va);
            mutex_unlock(&nv_rs_uvm_lock);
        }
        if (cancelled_inst_ptr != 0) {
            nv_rs_rmapi_handle_rc_fault_locked(cancelled_gpu_id, cancelled_inst_ptr,
                                               cancelled_va, 31);
        }
        nv_rs_rmapi_node_unlock();
        if (raw > 0) {
            pr_info("nvidia_rs: UVM replayable fault batch serviced: raw=%u mapped=%u replays=%u\n",
                    raw, mapped, replays);
        }
    }
    if (atomic_read(&nv_rs_uvm_fault_poll_active))
        schedule_delayed_work(&nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_start(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 1);
    schedule_delayed_work(&nv_rs_uvm_fault_work, 1);
}

void nv_rs_uvm_fault_poll_stop(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 0);
    cancel_delayed_work_sync(&nv_rs_uvm_fault_work);
}

/* Non-sleeping stop used by PCI .shutdown so fault polling stops touching the GPU. */
void nv_rs_uvm_fault_poll_shutdown(void)
{
    atomic_set(&nv_rs_uvm_fault_poll_active, 0);
}

/* GA100 GSP-RM replayable fault poll, one tick apart. Trylocks only, nv_rs_rmapi_lock then
 * nv_rs_uvm_lock: the teardown (gsp_fault.rs) stops this work synchronously while it holds
 * nv_rs_rmapi_lock. The pending check reads the ring under nv_rs_rmapi_lock alone (the ring is
 * freed only under it); the service pass, which maps managed pages, also needs the UVM lock. */
static void nv_rs_gsp_fault_work_fn(struct work_struct *work)
{
    (void)work;
    if (!atomic_read(&nv_rs_gsp_fault_poll_active) || atomic_read(&nv_rs_gsp_fault_poll_dead))
        return;
    if (nv_rs_rmapi_node_trylock()) {
        if (nv_rs_gsp_fault_pending_locked() && mutex_trylock(&nv_rs_uvm_lock)) {
            (void)nv_rs_gsp_fault_service_locked();
            mutex_unlock(&nv_rs_uvm_lock);
        }
        nv_rs_rmapi_node_unlock();
    }
    if (atomic_read(&nv_rs_gsp_fault_poll_active) && !atomic_read(&nv_rs_gsp_fault_poll_dead))
        schedule_delayed_work(&nv_rs_gsp_fault_work, 1);
}

void nv_rs_gsp_fault_poll_start(void);
void nv_rs_gsp_fault_poll_start(void)
{
    if (atomic_read(&nv_rs_gsp_fault_poll_dead))
        return;
    atomic_set(&nv_rs_gsp_fault_poll_active, 1);
    schedule_delayed_work(&nv_rs_gsp_fault_work, 1);
}

/* Stops the poll and waits for a running instance. Callers may hold nv_rs_rmapi_lock (never
 * nv_rs_uvm_lock or the GSP RPC mutex): the work only trylocks it. */
void nv_rs_gsp_fault_poll_stop(void);
void nv_rs_gsp_fault_poll_stop(void)
{
    atomic_set(&nv_rs_gsp_fault_poll_active, 0);
    cancel_delayed_work_sync(&nv_rs_gsp_fault_work);
}

/* PCI .shutdown (pci_driver.c nv_rs_shutdown, after nv_rs_gsp_mark_shutdown): stops the GSP
 * fault poll for good and waits for a running pass. Such a pass finds the GPU's registers and
 * RPCs refused (gsp_bringup.rs with_ga100_regs and forward_escape), and a racing
 * nv_rs_gsp_fault_poll_start can queue the work but not run a pass. One poll serves every
 * GPU, and .shutdown reaches all of them. Caller holds no driver lock. */
void nv_rs_gsp_fault_poll_shutdown(void)
{
    atomic_set(&nv_rs_gsp_fault_poll_dead, 1);
    nv_rs_gsp_fault_poll_stop();
}

/* dmesg lines of the GSP replayable fault servicer (event numbers: gsp_replayable.rs LogEvent). */
void nv_rs_gsp_fault_log(u32 event, u32 gpu_id, u64 a, u64 b, u64 c, u64 d);
void nv_rs_gsp_fault_log(u32 event, u32 gpu_id, u64 a, u64 b, u64 c, u64 d)
{
    static const char *const access[] = {"READ", "WRITE", "ATOMIC_STRONG", "PREFETCH",
                                         "ATOMIC_WEAK"};
    char bdf[16];
    u32 acc = (u32)(c & 0xff);

    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", (gpu_id >> 16) & 0xffffu,
             (gpu_id >> 8) & 0xffu, gpu_id & 0xffu);
    switch (event) {
    case 1:
        pr_info("nvidia_rs: GSP replayable fault buffer registered (PCI:%s): size=0x%llx "
                "entries=%llu dma=0x%llx session=%llu\n",
                bdf, a, b, c, d);
        break;
    case 2:
        /* d: 0 = no ring or ring freed after a confirmed unregister; else ring left to the
         * session's DMA set, unregister status in the low half. */
        if (d >> 32)
            pr_warn("nvidia_rs: GSP replayable fault buffer not registered (PCI:%s): step=%llu "
                    "value=0x%llx; ring dma=0x%llx left to the session (unregister status "
                    "0x%llx) (VA spaces keep ENABLE_PAGE_FAULTING stripped)\n",
                    bdf, a, b, c, d & 0xffffffffULL);
        else
            pr_warn("nvidia_rs: GSP replayable fault buffer not registered (PCI:%s): step=%llu "
                    "value=0x%llx (VA spaces keep ENABLE_PAGE_FAULTING stripped)\n",
                    bdf, a, b);
        break;
    case 3:
        pr_info("nvidia_rs: GSP replayable fault buffer unregistered (PCI:%s): dma=0x%llx "
                "faults=%llu cancels=%llu batches=%llu\n",
                bdf, a, b, c, d);
        break;
    case 4:
        pr_warn("nvidia_rs: GSP replayable fault buffer unregister failed (PCI:%s): "
                "status=0x%llx; buffer dma=0x%llx left to the session (freed only once GSP-RM "
                "is verified stopped); SIZE(1).ENABLE %s\n",
                bdf, a, b,
                d == 1 ? "cleared by the CPU" : d == 2 ? "still set" : "not accessible");
        break;
    case 5:
        pr_warn("nvidia_rs: GSP replayable fault buffer of session %llu outlived it (PCI:%s): "
                "buffer dma=0x%llx not freed here\n",
                a, bdf, b);
        break;
    case 6: {
        /* gsp_fault.rs record_fields / cancel_flags; form bits are CancelForm::log_bit. */
        static const char *const forms[] = {"none", "all_pdb", "vf_pdb0", "all_pdb+vf_pdb0",
                                            "pdb", "pdb+all_pdb", "pdb+vf_pdb0",
                                            "pdb+all_pdb+vf_pdb0"};

        pr_err_ratelimited("NVRM: GSP replayable fault cancelled (PCI:%s): inst=0x%llx "
                           "va=0x%llx GPC%llu client=0x%llx %s engine=0x%llx fault_type=%llu "
                           "access=%s chid=%lld cancels=%llu/%llu form=%s%s%s%s\n",
                           bdf, a, b, (c >> 32) & 0xffu, (c >> 24) & 0xffu,
                           ((c >> 16) & 1) ? "HUB" : "GPC", (c >> 40) & 0x1ffu, (c >> 8) & 0xffu,
                           acc < ARRAY_SIZE(access) ? access[acc] : "UNKNOWN",
                           (d >> 32) == 0xffffffffULL ? -1LL : (long long)(d >> 32),
                           (d >> 16) & 0xffULL, (d >> 24) & 0xffULL, forms[(d >> 8) & 7],
                           (d & 2) ? " uncancellable" : "", (d & 4) ? " commit_failed" : "",
                           (d & 8) ? " deferred" : "");
        break;
    }
    case 8:
        pr_err_ratelimited("NVRM: GSP replayable fault reported, no RC within 100 ms of the "
                           "cancel (PCI:%s): inst=0x%llx chid=%lld status=0x%llx w7=0x%llx\n",
                           bdf, a, b == U64_MAX ? -1LL : (long long)b, c, d);
        break;
    case 9:
        pr_err_ratelimited("NVRM: GSP replayable fault report failed (PCI:%s): inst=0x%llx "
                           "chid=%lld status=0x%llx\n",
                           bdf, a, b == U64_MAX ? -1LL : (long long)b, c);
        break;
    case 10:
        pr_warn_ratelimited("nvidia_rs: GSP replayable fault entry not written in time "
                            "(PCI:%s): get=%llu put=%llu polls=%llu\n",
                            bdf, a, b, c);
        break;
    case 11:
        pr_info_ratelimited("nvidia_rs: GSP replayable faults of no live channel flushed "
                            "(PCI:%s): %llu\n",
                            bdf, a);
        break;
    case 12:
        pr_err_ratelimited("NVRM: GSP replayable fault cancel/flush failed (PCI:%s): "
                           "status=0x%llx\n",
                           bdf, a);
        break;
    case 13:
        pr_info("nvidia_rs: GSP replayable fault buffer HW state (PCI:%s): GET=%llu PUT=%llu "
                "SIZE=0x%llx (ENABLE=%llu) LO=0x%llx HI=0x%llx%s%s%s\n",
                bdf, a & 0xffffffffULL, a >> 32, b, (b >> 31) & 1, c & 0xffffffffULL, c >> 32,
                (d & 1) ? "; GET moved to PUT" : "",
                (d & 2) ? "; prefetch faults re-enabled" : "",
                (d & 4) ? "; PAGE_FAULT_CTRL not accessible" : "");
        break;
    case 14:
        pr_warn_ratelimited("nvidia_rs: GSP replayable fault entry never written, skipped "
                            "(PCI:%s): get=%llu put=%llu skipped=%llu\n",
                            bdf, a, b, c);
        break;
    case 15:
        pr_warn_ratelimited("nvidia_rs: GSP replayable fault servicing backs off (PCI:%s): "
                            "failures=%llu next_try_ms=%llu status=0x%llx\n",
                            bdf, a, b / 1000000ULL, c);
        break;
    case 16:
        pr_info_ratelimited("nvidia_rs: GSP replayable prefetch faults %s (PCI:%s): "
                            "invalid_prefetch=%llu\n",
                            a ? "re-enabled" : "disabled", bdf, b);
        break;
    case 17:
        pr_info_ratelimited("nvidia_rs: GSP replayable fault buffer flushed for a freed channel "
                            "(PCI:%s): inst=0x%llx entries=%llu\n",
                            bdf, a, b);
        break;
    default:
        break;
    }
}

int nv_rs_uvm_alloc_fault_ring(u64 *phys_out, void **cpu_out, u32 *entries_out)
{
    struct page *p;
    if (!phys_out || !cpu_out || !entries_out)
        return -EINVAL;
    /* Order 2 = 4 pages = 16 KiB = 512 x 32-byte NVC369_BUF_ENTRY slots. */
    p = alloc_pages(GFP_KERNEL | __GFP_ZERO, 2);
    if (!p)
        return -ENOMEM;
    *phys_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    *entries_out = (4 * PAGE_SIZE) / 32;
    return 0;
}

void nv_rs_uvm_free_fault_ring(void *cpu_ptr)
{
    if (cpu_ptr)
        __free_pages(virt_to_page(cpu_ptr), 2);
}

u64 nv_rs_uvm_cpu_to_phys(void *cpu_ptr)
{
    if (!cpu_ptr)
        return 0;
    return (u64)PFN_PHYS(page_to_pfn(virt_to_page(cpu_ptr)));
}

void nv_rs_uvm_write32(void *cpu_ptr, u32 offset, u32 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u32)) {
        smp_wmb();
        WRITE_ONCE(*(u32 *)((u8 *)cpu_ptr + offset), val);
    }
}

void *nv_rs_uvm_kvzalloc(size_t size)
{
    return kvzalloc(size, GFP_KERNEL);
}

void nv_rs_uvm_kvfree(void *ptr)
{
    kvfree(ptr);
}

int nv_rs_uvm_alloc_pt_page(u64 *phys_out, void **cpu_out)
{
    struct page *p;
    if (!phys_out || !cpu_out)
        return -EINVAL;
    p = alloc_page(GFP_KERNEL | __GFP_ZERO);
    if (!p)
        return -ENOMEM;
    *phys_out = (u64)PFN_PHYS(page_to_pfn(p));
    *cpu_out = page_address(p);
    return 0;
}

void nv_rs_uvm_free_pt_page(void *cpu_ptr)
{
    if (cpu_ptr)
        free_page((unsigned long)cpu_ptr);
}

void nv_rs_uvm_write64(void *cpu_ptr, u32 offset, u64 val)
{
    if (cpu_ptr && offset <= PAGE_SIZE - sizeof(u64))
        WRITE_ONCE(*(u64 *)((u8 *)cpu_ptr + offset), val);
}

int nv_rs_uvm_insert_page(void *vma_ptr, u64 addr, void *cpu_ptr)
{
    struct vm_area_struct *vma = vma_ptr;
    struct page *page;
    if (!vma || !cpu_ptr)
        return -EINVAL;
    page = virt_to_page(cpu_ptr);
    return vm_insert_page(vma, (unsigned long)addr, page);
}

/* Allocates one physically contiguous 2 MiB-aligned block (order 9, 512 pages) and splits
 * it into 512 independent zeroed order-0 pages. Splitting avoids PageCompound rejections in
 * vm_insert_pages() on Linux 6.8 and matches order-0 release_pages() teardown while giving
 * GPU page tables 2 MiB physical contiguity and alignment. */
int nv_rs_uvm_alloc_managed_2m(u64 *phys_out, void **cpu_pages_out)
{
    struct page *p;
    unsigned int i;

    if (!phys_out || !cpu_pages_out)
        return -EINVAL;
    if (PAGE_SIZE != 4096)
        return -EOPNOTSUPP;
    p = alloc_pages(GFP_KERNEL | __GFP_ZERO | __GFP_NOWARN | __GFP_NORETRY, 9);
    if (!p)
        return -ENOMEM;
    split_page(p, 9);
    *phys_out = (u64)PFN_PHYS(page_to_pfn(p));
    for (i = 0; i < 512U; i++)
        cpu_pages_out[i] = page_address(nth_page(p, i));
    return 0;
}

/* Bulk-allocates up to `count` zeroed order-0 pages for unaligned heads/tails or order-9
 * fragmentation fallback. Returns the number of pages populated in cpu_pages_out. */
u32 nv_rs_uvm_alloc_managed_pages(void **cpu_pages_out, u32 count)
{
    struct page *batch[64];
    u32 done = 0;

    if (!cpu_pages_out || !count || PAGE_SIZE != 4096)
        return 0;
    while (done < count) {
        u32 want = min_t(u32, count - done, (u32)ARRAY_SIZE(batch));
        u32 have = 0;
        u32 k;
        memset(batch, 0, want * sizeof(batch[0]));
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 14, 0)
        have = (u32)alloc_pages_bulk(GFP_KERNEL | __GFP_ZERO, want, batch);
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 13, 0)
        have = (u32)alloc_pages_bulk_array(GFP_KERNEL | __GFP_ZERO, want, batch);
#endif
        while (have < want) {
            batch[have] = alloc_page(GFP_KERNEL | __GFP_ZERO);
            if (!batch[have]) {
                for (k = 0; k < have; k++)
                    cpu_pages_out[done + k] = page_address(batch[k]);
                return done + have;
            }
            have++;
        }
        for (k = 0; k < want; k++)
            cpu_pages_out[done + k] = page_address(batch[k]);
        done += want;
    }
    return done;
}

void nv_rs_uvm_free_managed_pages(void *const *cpu_pages, u32 count)
{
    struct page *batch[64];
    u32 done = 0;

    if (!cpu_pages || !count)
        return;
    while (done < count) {
        u32 n = 0;
        while (done < count && n < (u32)ARRAY_SIZE(batch)) {
            void *cpu = cpu_pages[done++];
            if (cpu)
                batch[n++] = virt_to_page(cpu);
        }
        if (n)
            release_pages(batch, (int)n);
    }
}

/* Inserts `count` order-0 pages (kernel direct-map pointers) into `vma` starting at `addr`
 * using batched vm_insert_pages() on Linux >= 5.2. */
int nv_rs_uvm_insert_pages(void *vma_ptr, u64 addr, void *const *cpu_pages, u32 count)
{
    struct vm_area_struct *vma = vma_ptr;
    struct page *batch[64];
    u32 done = 0;

    if (!vma || !cpu_pages)
        return -EINVAL;
    if (PAGE_SIZE != 4096)
        return -EOPNOTSUPP;
    if (!count)
        return 0;
    while (done < count) {
        u32 chunk = min_t(u32, count - done, (u32)ARRAY_SIZE(batch));
        u32 i;
        for (i = 0; i < chunk; i++) {
            if (!cpu_pages[done + i])
                return -EINVAL;
            batch[i] = virt_to_page(cpu_pages[done + i]);
        }
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 2, 0)
        {
            unsigned long nr = (unsigned long)chunk;
            int rc = vm_insert_pages(vma, (unsigned long)(addr + ((u64)done << PAGE_SHIFT)),
                                     batch, &nr);
            if (rc)
                return rc;
            if (nr != 0)
                return -EAGAIN;
        }
#else
        for (i = 0; i < chunk; i++) {
            int rc = vm_insert_page(vma,
                                    (unsigned long)(addr + ((u64)(done + i) << PAGE_SHIFT)),
                                    batch[i]);
            if (rc)
                return rc;
        }
#endif
        done += chunk;
    }
    return 0;
}

struct nv_rs_uvm_handle {
    void *state;
};

static int nv_rs_uvm_open(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle;
    int err;
    (void)inode;
    if (nv_rs_uvm_file_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_uvm_file_size() > 4 * 1024 * 1024)
        return -EINVAL;
    handle = kzalloc(sizeof(*handle), GFP_KERNEL);
    if (!handle)
        return -ENOMEM;
    handle->state = kvzalloc(nv_rs_uvm_file_size(), GFP_KERNEL);
    if (!handle->state) {
        kfree(handle);
        return -ENOMEM;
    }
    err = nv_rs_uvm_file_init(handle->state);
    if (err) {
        kvfree(handle->state);
        kfree(handle);
        return err;
    }
    file->private_data = handle;
    return 0;
}

static int nv_rs_uvm_release(struct inode *inode, struct file *file)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    (void)inode;
    if (!handle)
        return 0;
    /* Teardown unsets page directories and stops channels in the RM state. */
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_release(handle->state);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    kvfree(handle->state);
    kfree(handle);
    return 0;
}

static long nv_rs_uvm_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    struct file *target_file = NULL;
    void *mm_other = NULL;
    bool mm_same = false;
    size_t size = 0;
    u8 buf_inline[128];
    u8 *buf = NULL;
    int route, rc;

    route = nv_rs_uvm_route_size(cmd, &size);
    if (route < 0)
        return route;
    if (route == 1)
        return 0;
    buf = size <= sizeof(buf_inline)
              ? buf_inline
              : kvmalloc(size, GFP_KERNEL);
    if (!buf)
        return -ENOMEM;
    if (size && copy_from_user(buf, (void __user *)arg, size)) {
        if (buf != buf_inline)
            kvfree(buf);
        return -EFAULT;
    }
    if (cmd == NV_RS_UVM_MM_INITIALIZE && size >= 4) {
        s32 target_fd;
        memcpy(&target_fd, buf, sizeof(target_fd));
        target_file = fget(target_fd);
        if (target_file && target_file->f_op == &nv_rs_uvm_fops) {
            struct nv_rs_uvm_handle *other = target_file->private_data;
            if (other == handle)
                mm_same = true;
            else if (other)
                mm_other = other->state;
        }
    }
    /* UVM handlers read and change RM objects, GSP routes and RPC buffers: the RM lock
     * first, then the UVM lock (order in rmapi_node.c). */
    if (nv_rs_rmapi_node_lock_interruptible()) {
        if (target_file)
            fput(target_file);
        if (buf != buf_inline)
            kvfree(buf);
        return -ERESTARTSYS;
    }
    if (mutex_lock_interruptible(&nv_rs_uvm_lock)) {
        nv_rs_rmapi_node_unlock();
        if (target_file)
            fput(target_file);
        if (buf != buf_inline)
            kvfree(buf);
        return -ERESTARTSYS;
    }
    rc = nv_rs_uvm_file_ioctl(handle->state, cmd, buf, size, mm_same, mm_other);
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    /* Logged with neither lock held, so a console write never lengthens a hold of the global
     * nv_rs_rmapi_lock or of nv_rs_uvm_lock. buf is this call's own copy (copy_to_user below
     * only reads it), and the status offset comes from the route table. */
    if (nv_rs_runtime_engines()) {
        size_t status_off = 0;
        u32 rm_st = 0;
        if (nv_rs_uvm_route_status_offset(cmd, &status_off) == 0 && status_off + 4 <= size)
            memcpy(&rm_st, buf + status_off, sizeof(rm_st));
        /* Every failure and RM error, not an NV_WARN_* status of an ioctl that succeeded
         * (uvm_log_rule.h). */
        if (nv_rs_uvm_status_logged(rc, rm_st)) {
            u64 a0 = 0, a1 = 0;
            if (size >= 8)
                memcpy(&a0, buf, sizeof(a0));
            if (size >= 16)
                memcpy(&a1, buf + 8, sizeof(a1));
            pr_info("nvidia_rs: rt UVM cmd=0x%x rc=%d rmStatus=0x%x a0=0x%llx a1=0x%llx\n",
                    cmd, rc, rm_st, (unsigned long long)a0, (unsigned long long)a1);
        }
    }
    if (target_file)
        fput(target_file);
    if (rc == 0 && size && copy_to_user((void __user *)arg, buf, size))
        rc = -EFAULT;
    if (buf != buf_inline)
        kvfree(buf);
    return rc;
}

#ifdef CONFIG_COMPAT
static long nv_rs_uvm_compat_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    return nv_rs_uvm_ioctl(file, cmd, (unsigned long)compat_ptr(arg));
}
#endif

/* mmap and close run under mmap_lock and take nv_rs_uvm_lock only, never nv_rs_rmapi_lock
 * (RM ioctls pin user pages, taking mmap_lock, under it). Their handlers touch only UVM
 * state (managed ranges, semaphore pools, page trees) and the TLB invalidate (GSP RPC, or
 * the GV100 MMIO sequence of LIVE_ENGINES). */
static void nv_rs_uvm_vma_close(struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle;
    if (!vma || !vma->vm_file)
        return;
    handle = vma->vm_file->private_data;
    if (!handle)
        return;
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_file_vma_closed(handle->state, (u64)vma->vm_start, (u64)vma->vm_end);
    mutex_unlock(&nv_rs_uvm_lock);
}

/* A managed range or semaphore pool is torn down as a whole when its VMA closes: a split
 * (partial munmap, mprotect, madvise, mbind) or a move would leave live CPU mappings over
 * pages and GPU PTEs that close frees. Stock UVM splits its VA range instead
 * (uvm_vm_open_managed); here both are refused, and mremap is undefined in the UVM
 * programming model anyway. */
static int nv_rs_uvm_vma_may_split(struct vm_area_struct *vma, unsigned long addr)
{
    (void)vma;
    (void)addr;
    return -EINVAL;
}

static int nv_rs_uvm_vma_mremap(struct vm_area_struct *vma)
{
    (void)vma;
    return -EINVAL;
}

static const struct vm_operations_struct nv_rs_uvm_vm_ops = {
    .close = nv_rs_uvm_vma_close,
    .may_split = nv_rs_uvm_vma_may_split,
    .mremap = nv_rs_uvm_vma_mremap,
};

static int nv_rs_uvm_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_uvm_handle *handle = file->private_data;
    bool shared_rw;
    int rc;

    if (!handle)
        return -EBADFD;
    shared_rw = (vma->vm_flags & (VM_SHARED | VM_READ | VM_WRITE)) ==
                (VM_SHARED | VM_READ | VM_WRITE);
#if defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY);
#else
    vma->vm_flags |= VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY;
#endif
    vma->vm_ops = &nv_rs_uvm_vm_ops;

    if (mutex_lock_interruptible(&nv_rs_uvm_lock))
        return -ERESTARTSYS;
    rc = nv_rs_uvm_file_mmap(handle->state, vma, (u64)vma->vm_start,
                             (u64)vma->vm_end,
                             (u64)vma->vm_pgoff << PAGE_SHIFT,
                             shared_rw, true);
    mutex_unlock(&nv_rs_uvm_lock);
    if (nv_rs_runtime_engines() && rc != 0)
        pr_info("nvidia_rs: rt UVM mmap [0x%lx, 0x%lx) off=0x%lx rc=%d\n",
                vma->vm_start, vma->vm_end, vma->vm_pgoff << PAGE_SHIFT, rc);
    return rc;
}

static const struct file_operations nv_rs_uvm_fops = {
    .owner = THIS_MODULE,
    .open = nv_rs_uvm_open,
    .release = nv_rs_uvm_release,
    .mmap = nv_rs_uvm_mmap,
    .unlocked_ioctl = nv_rs_uvm_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_uvm_compat_ioctl,
#endif
    /* Match stock 580.178.04 uvm_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};

static struct miscdevice nv_rs_uvm_device = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "nvidia-rs-uvm",
    .fops = &nv_rs_uvm_fops,
    .mode = 0600,
};

int nv_rs_uvm_node_init(void)
{
    /* Auto under a hypervisor is 0 before any probe (uvm_pt_mode.h, pt_pool.rs). */
    uvm_pt_vidmem_resolved =
        nv_rs_uvm_pt_resolved_at_load(uvm_pt_vidmem, nv_rs_uvm_hypervisor_present());
    return misc_register(&nv_rs_uvm_device);
}

void nv_rs_uvm_node_exit(void)
{
    nv_rs_uvm_fault_poll_stop();
    /* Idle unless gsp_replayable_faults=1; the GSP teardowns already stopped it. */
    nv_rs_gsp_fault_poll_stop();
    misc_deregister(&nv_rs_uvm_device);
    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_node_cleanup();
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
}
