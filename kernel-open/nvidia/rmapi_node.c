// SPDX-License-Identifier: GPL-2.0
/* Character-device adapter of the Rust RM API nodes: one control node and one device node
 * per GPU. User memory is copied here; every rule of the protocol lives in Rust
 * (src/nvidia/src/rmapi). */
#include <linux/capability.h>
#include <linux/cpu.h>
#include <linux/cpufreq.h>
#include <linux/cpumask.h>
#include <linux/cred.h>
#include <linux/user_namespace.h>
#include <linux/delay.h>
#include <linux/fdtable.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/hashtable.h>
#include <linux/highmem.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/namei.h>
#include <linux/pci.h>
#include <linux/poll.h>
#include <linux/preempt.h>
#include <linux/proc_fs.h>
#include <linux/sched/isolation.h>
#include <linux/sched/signal.h>
#include <linux/seq_file.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/smp.h>
#include <linux/spinlock.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#ifdef CONFIG_X86
#include <asm/set_memory.h>
#endif
#ifdef CONFIG_COMPAT
#include <linux/compat.h>
#endif
#include "dmabuf_p2p.h"
#include "gpu_owner.h"
#include "ioctl_policy.h"
#include "pci_adapter.h"
#include "rmapi_bar1_rule.h"
#include "rmapi_fb_bg_cpu.h"
#include "rmapi_node.h"
#include "rmapi_prepin.h"
#include "rmapi_sysmem_chunk.h"

struct nv_rs_rmapi_gpu {
    u32 domain;
    u8 bus, slot, function, reserved;
    u16 vendor, device;
    u32 irq;
    u64 bar0, bar0_size, bar1, bar1_size, bar2, bar2_size;
    u16 subsystem_vendor, subsystem;
    u8 revision;
    u32 boot0;
    u32 boot42;
};
struct nv_rs_rmapi_write { u64 address; const u8 *data; size_t length; };
extern size_t nv_rs_rmapi_state_size(void);
extern size_t nv_rs_rmapi_state_align(void);
extern int nv_rs_rmapi_init(void *node);
extern int nv_rs_rmapi_gpu_add(void *node, const struct nv_rs_rmapi_gpu *gpu);
extern int nv_rs_rmapi_gpu_remove(void *node, u32 domain, u8 bus, u8 slot);
extern int nv_rs_rmapi_gpu_minor(void *node, u32 domain, u8 bus, u8 slot);
extern int nv_rs_rmapi_prepare(void *node, u64 owner, bool admin, bool nice, bool control_node,
                               u32 gpu_access, u32 escape, u8 *top, size_t top_length,
                               u64 *address, size_t *length, int *result);
extern int nv_rs_rmapi_nested_plan(const u8 *top, size_t top_length, const u8 *params,
                                   size_t params_length, u64 *input, u64 *output, size_t *length);
extern int nv_rs_rmapi_execute(void *node, u64 owner, bool admin, bool nice, bool control_node,
                               u32 gpu_access, u32 escape, u8 *top, size_t top_length,
                               u8 *params, size_t params_length, u8 *nested, size_t nested_length,
                               struct nv_rs_rmapi_write *writes, u32 *write_count);
extern int nv_rs_rmapi_gpu_open(void *node, u32 minor);
extern int nv_rs_rmapi_gpu_set_status(void *node, u32 minor, u32 nv_status);
extern u32 nv_rs_rmapi_attach_register_count(void);
extern u32 nv_rs_rmapi_attach_register(u32 index);
extern bool nv_rs_rmapi_gpu_needs_registers(void *node, u32 minor);
extern int nv_rs_rmapi_gpu_attach_registers(void *node, u32 minor, const u32 *values, u32 count);
extern int nv_rs_rmapi_set_host_bridge(void *node, u16 vendor, u16 device);
extern int nv_rs_rmapi_set_force_p2p(void *node, u32 force_p2p_mask);
extern int nv_rs_rmapi_set_p2p_policy(void *node, u32 policy_mode,
                                      bool force_unsafe, bool dyn_bar1_p2p,
                                      bool ga100_bar1_p2p,
                                      bool gb202_bar1_p2p);
extern int nv_rs_rmapi_set_gsp_vmm_ipc(void *node, bool enabled);
extern int nv_rs_rmapi_set_gpu_p2p_topo(void *node, u32 minor,
                                        const struct nv_rs_p2p_topo *topo);
extern void nv_rs_rmapi_set_gsp_abi(u32 gsp_abi_ver);
extern int nv_rs_rmapi_gpu_release(void *node, u32 minor);
extern u32 nv_rs_rmapi_register_fd(bool caller_registered, bool target_control,
                                   bool target_registered, bool same_file);
extern int nv_rs_rmapi_copy_fault(u32 escape, u8 *top, size_t top_length, bool output);
/* VRAM a large 0x40 hand-out will take, zeroed ahead of the allocation without
 * nv_rs_rmapi_lock (rmapi_node.rs nv_rs_fb_prescrub_*). */
#define NV_RS_FB_PRESCRUB_WORDS 10
extern bool nv_rs_fb_prescrub_plan(void *node, u64 owner, u32 escape, const u8 *top,
                                   size_t top_length, const u8 *params, size_t params_length,
                                   u64 *plan);
extern bool nv_rs_fb_prescrub_run(u64 *plan);
extern void nv_rs_fb_prescrub_finish(u64 *plan, bool zeroed);
extern int nv_rs_rmapi_close(void *node, u64 owner);
extern u32 nv_rs_rmapi_rc_recover_fault(u32 gpu_id, u64 inst_ptr, u32 xid_code,
                                        u32 *ch_out, u32 *tsg_out, u32 *diag_out);
extern u32 nv_rs_rmapi_gsp_rc_flush(u32 max);
extern bool nv_rs_modeset_register_gpu(u32 gpu_id, u32 domain, u8 bus, u8 slot, u8 function,
                                       void *os_device_ptr);
extern bool nv_rs_modeset_unregister_gpu(u32 gpu_id);

/* One lock for the whole node: it stands in for the original's RM API lock. User copies
 * are made outside it. */
static DEFINE_MUTEX(nv_rs_rmapi_lock);

/* The same lock for the paths outside this file that reach the Rust RM state (the node
 * behind nv_rs_rmapi_state with its slot vectors, GSP_ROUTES, LIVE_ENGINES and the shared
 * GSP RPC parameter buffers of rmapi_node.rs). Lock order, outermost first:
 *
 *   nv_rs_rmapi_lock -> nv_rs_uvm_lock (uvm_node.c) -> nv_rs_gsp_rpc_mutex (GspRpcGuard)
 *   nv_rs_rmapi_lock -> rm_api (gpu_owner.c) -> nv_rs_gsp_rpc_mutex -> spinlocks
 *   nv_rs_rmapi_lock -> mmap_lock (class 0x71 pins user pages under this lock; with
 *   pin_mode=1 the RM ioctl pins them first with no lock of this driver held, and only a
 *   fallback pins under this lock, rmapi_prepin.h)
 *   mmap_lock -> nv_rs_uvm_lock (UVM mmap and vm_ops->close)
 *   nv_rs_rmapi_lock -> nv_rs_fb_scrub_window_lock -> nv_rs_gsp_rpc_mutex (a VRAM scrub
 *   window; a prescrub takes the window lock without nv_rs_rmapi_lock)
 *   nv_rs_rmapi_lock -> nv_rs_gsp_rpc_mutex (a background VRAM scrub pass: the work item of
 *   nv_rs_fb_bg_work takes this lock per pass and sleeps only without it; it is cancelled
 *   only at node exit and at its GPU's PCI .shutdown, both with no lock held)
 *   nv_rs_rmapi_lock -> rm_api -> nv_rs_hbm_slots[i].lock (gpu_owner.c) ->
 *   nv_rs_gsp_rpc_mutex (a session end's teardown_gsp_rm; rm_api only when the runtime
 *   kthread's deactivate_runtime ends the session)
 *   kernel_param_lock (a read of the gsp_route_hwm status, uvm_node.c) -> nv_rs_rmapi_lock
 *   kernel_param_lock (ga100_hbm_ndiv) or a sysfs store (hbm_ndiv) ->
 *   nv_rs_hbm_slots[i].lock -> nv_rs_gsp_rpc_mutex (the HBM apply paths; the HBM backoff
 *   work also takes the slot lock first). Neither the apply paths nor the backoff work take
 *   nv_rs_rmapi_lock, rm_api or nv_rs_uvm_lock, so teardown_gsp_rm may cancel the backoff
 *   work synchronously under them; the slot lock is never taken under the RPC mutex.
 *
 * Takers besides this file: the /dev/nvidia-rs-uvm ioctl and release (before
 * nv_rs_uvm_lock); the nvUvmInterface entries of uvm_interface_ffi.rs that reach
 * rmapi_node.rs (RmLockGuard: this lock, then rm_api); deactivate_runtime in the runtime
 * kthread (a caller holding rm_api drops it and retakes it after this lock). Never taken
 * with nv_rs_uvm_lock, rm_api, the RPC mutex or mmap_lock held: UVM mmap and close take
 * nv_rs_uvm_lock only, and the UVM fault work trylocks both, so nv_rs_uvm_fault_poll_stop
 * may cancel it synchronously under any of them. Stock nvidia-uvm may call nvUvmInterface
 * entries with mmap_lock held (its order puts MMAP_LOCK before RM_API); that inverts against
 * the 0x71 pin above, which stock avoids by pinning before it takes the RM API lock
 * (escape.c RmCreateOsDescriptor). */
void nv_rs_rmapi_node_lock(void)
{
    mutex_lock(&nv_rs_rmapi_lock);
}

static int nv_rs_rmapi_ioctl_lock(void);

/* The UVM ioctl path's acquisition (uvm_node.c, the only caller): mutex_lock_interruptible,
 * and with vram_scrub_stats a wait counts with the RM ioctl path's (nv_rs_rmapi_ioctl_lock). */
int nv_rs_rmapi_node_lock_interruptible(void)
{
    return nv_rs_rmapi_ioctl_lock();
}

bool nv_rs_rmapi_node_trylock(void)
{
    return mutex_trylock(&nv_rs_rmapi_lock) != 0;
}

void nv_rs_rmapi_node_unlock(void)
{
    mutex_unlock(&nv_rs_rmapi_lock);
}

void nv_rs_rmapi_node_assert_held(void)
{
    lockdep_assert_held(&nv_rs_rmapi_lock);
}

static void *nv_rs_rmapi_state;
#define NV_RS_RMAPI_MAX_GPUS 32
#define NV_RS_ESC_RM_GET_EVENT_DATA 0x52
#define NV_RS_ESC_REGISTER_FD 0xc9
#define NV_RS_ESC_ALLOC_OS_EVENT 0xce
#define NV_RS_ESC_FREE_OS_EVENT 0xcf
#define NV_RS_ESC_QUERY_DEVICE_INTR 0xd5
#define NV_RS_ESC_SET_NUMA_STATUS 0xd8
#define NV_RS_ESC_EXPORT_TO_DMABUF_FD 0xd9
#define NV_RS_DMABUF_EXPORT_IOCTL_SIZE 2608U
/* The opened file is the owner of the clients allocated through it. `gpu` is the device
 * node's minor number in the Rust GPU table, or -1 for the control node. `control` is the
 * control file NV_ESC_REGISTER_FD associated with this file; the reference is held until
 * release, as the original holds the control file's reference. */
/* Per-file event ring. Stock keeps an unbounded list (nv.c:4001-4021); events are posted
 * from interrupt context here, so the ring is fixed and an overflow is counted and logged
 * rather than silent. */
#define NV_RS_MAX_QUEUED_EVENTS 256U
struct nv_rs_queued_event {
    u32 h_object;
    u32 notify_index;
    u32 info32;
    u16 info16;
};
struct nv_rs_rmapi_file {
    u64 owner;
    int gpu;
    /* Generation of the device node the file was opened on: a file that outlives its GPU
     * must not count for a later GPU that reuses the minor number. */
    unsigned int generation;
    struct file *control;
    wait_queue_head_t wait;
    struct list_head file_node;
    spinlock_t event_lock;
    bool dataless_event_pending;
    u16 event_head;
    u16 event_tail;
    /* Events dropped because the ring was full (under event_lock). */
    u32 events_dropped;
    struct nv_rs_queued_event events[NV_RS_MAX_QUEUED_EVENTS];
    /* The mapping context NV_ESC_RM_MAP_MEMORY attached to this (control) file. Written
     * once under nv_rs_rmapi_lock and published through `valid`; it then stays for the
     * life of the file, as the original's nv_alloc_mapping_context_t does, and holds one
     * use of `alloc`. */
    struct nv_rs_rmapi_mapping {
        struct nv_rs_rmapi_alloc *alloc;
        u64 page_index;
        u64 io_phys, io_bytes;
        u32 protection, caching;
        bool is_io;
        /* A BAR1 (VRAM) context: mapped through nv_rs_rmapi_io_fault and revocable. */
        bool is_bar1;
        /* arch_io_reserve_memtype_wc succeeded for [io_phys, io_phys + io_bytes). */
        bool wc_reserved;
        /* The VRAM was freed (nv_rs_rmapi_revoke_bar1): no new mmap or fault maps it.
         * Written under nv_rs_rmapi_mmap_lock. */
        bool revoked;
        bool zap_pending;
        /* Counted in nv_rs_bar1_active_mappings; guarded by nv_rs_rmapi_mmap_lock. */
        bool bar1_counted;
        int valid;
    } mapping;
    /* Device-node files: the file's own address_space (file->f_mapping), so that its
     * user mappings can be zapped with unmap_mapping_range without touching other files'
     * mappings of the same device node (stock nv_init_mapping_revocation, nv.c:1684). */
    bool has_space;
    struct address_space space;
};
struct nv_rs_rmapi_gpu_node {
    struct miscdevice misc;
    char name[32];
    char bdf[32];
    bool live;
    bool registered;
    bool removing;
    unsigned int generation;
    u64 bar0, bar0_size, bar1, bar1_size;
    /* Register access of the GPU (nv_rs_rmapi_node_gpu_reader); NULL without one. */
    int (*read32)(void *cookie, u64 offset, u32 *value);
    void (*release)(void *cookie);
    void *cookie;
    struct nv_rs_gpu_owner *owner;
    struct pci_dev *pdev;
    atomic_t runtime_start_users;
    s32 numa_status;
    int minor_index;
#ifdef CONFIG_PROC_FS
    struct proc_dir_entry *proc_dir;
#endif
};
static DECLARE_WAIT_QUEUE_HEAD(nv_rs_rmapi_owner_wq);
#define NV_RS_RMAPI_ATTACH_REGISTERS 32
/* Indexed by the minor number the Rust table gave the GPU; guarded by nv_rs_rmapi_lock. */
static struct nv_rs_rmapi_gpu_node nv_rs_rmapi_gpu_nodes[NV_RS_RMAPI_MAX_GPUS];
/* Open-file registry for lockless/IRQ-safe OS event delivery (innermost leaf locks:
 * nv_rs_rmapi_files_lock -> ctx->event_lock; never nested under or above nv_rs_rmapi_lock
 * from the threaded IRQ bottom-half). */
static DEFINE_SPINLOCK(nv_rs_rmapi_files_lock);
static LIST_HEAD(nv_rs_rmapi_files);
static atomic_t nv_rs_rmapi_open_files = ATOMIC_INIT(0);
static DEFINE_SPINLOCK(nv_rs_rmapi_event_mirror_lock);
/* Orders BAR1 page insertion (nv_rs_rmapi_io_fault) against revocation
 * (nv_rs_rmapi_revoke_bar1), as stock nvl->mmap_lock does. Taken under mm->mmap_lock
 * (faults) and under nv_rs_rmapi_lock (revocation); never takes either itself. */
static DEFINE_MUTEX(nv_rs_rmapi_mmap_lock);
/* Active unrevoked BAR1 mapping contexts across all open device-node fds.
 * Incremented under nv_rs_rmapi_mmap_lock in nv_rs_rmapi_os_map_video before
 * publishing mapping.valid = 1; decremented under nv_rs_rmapi_mmap_lock after
 * unmap_mapping_range on revoke, or on file release if unrevoked. */
static atomic_t nv_rs_bar1_active_mappings = ATOMIC_INIT(0);
static const struct file_operations nv_rs_rmapi_operations;
static const struct file_operations nv_rs_rmapi_gpu_operations;

/* UVM's rmCtrlFd: the owner token an RM ioctl through this descriptor of the calling
 * process acts as (a file that registered a control file acts for it, as in
 * nv_rs_rmapi_ioctl), or 0 when the descriptor is not an open RM API file of this driver.
 * The UVM node compares it with the owner of the client it is asked to use. Caller holds
 * nv_rs_rmapi_lock, under which control links are written and owners are released. */
u64 nv_rs_rmapi_os_fd_caller_owner(s32 descriptor)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    u64 owner = 0;

    lockdep_assert_held(&nv_rs_rmapi_lock);
    if (descriptor < 0)
        return 0;
    target = fget(descriptor);
    if (!target)
        return 0;
    context = target->private_data;
    /* private_data still holds the miscdevice while a device-node open is in progress. */
    if ((target->f_op == &nv_rs_rmapi_operations || target->f_op == &nv_rs_rmapi_gpu_operations) &&
        context && context->owner == (u64)(unsigned long)context)
        owner = context->control
                    ? ((struct nv_rs_rmapi_file *)context->control->private_data)->owner
                    : context->owner;
    fput(target);
    return owner;
}

unsigned long nv_rs_rmapi_event_mirror_lock_irqsave(void)
{
    unsigned long flags;
    spin_lock_irqsave(&nv_rs_rmapi_event_mirror_lock, flags);
    return flags;
}

void nv_rs_rmapi_event_mirror_unlock_irqrestore(unsigned long flags)
{
    spin_unlock_irqrestore(&nv_rs_rmapi_event_mirror_lock, flags);
}

static struct nv_rs_rmapi_file *nv_rs_rmapi_context(int gpu)
{
    unsigned long flags;
    struct nv_rs_rmapi_file *context = kzalloc(sizeof(*context), GFP_KERNEL);
    if (!context)
        return NULL;
    context->owner = (u64)(unsigned long)context;
    context->gpu = gpu;
    init_waitqueue_head(&context->wait);
    spin_lock_init(&context->event_lock);
    INIT_LIST_HEAD(&context->file_node);
    spin_lock_irqsave(&nv_rs_rmapi_files_lock, flags);
    list_add_tail(&context->file_node, &nv_rs_rmapi_files);
    atomic_inc(&nv_rs_rmapi_open_files);
    spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, flags);
    return context;
}

static void nv_rs_rmapi_context_free(struct nv_rs_rmapi_file *context)
{
    unsigned long flags;
    if (!context)
        return;
    spin_lock_irqsave(&nv_rs_rmapi_files_lock, flags);
    if (!list_empty(&context->file_node)) {
        list_del_init(&context->file_node);
        atomic_dec(&nv_rs_rmapi_open_files);
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, flags);
    kfree(context);
}

/* All events dropped on full per-file rings since load. */
static atomic_t nv_rs_rmapi_events_dropped = ATOMIC_INIT(0);

/* Hard-IRQ safe: spinlocks with interrupts saved, no allocation, no sleeping. */
void nv_rs_rmapi_post_os_event(u64 owner_file, u32 h_object, u32 notify_index,
                               u32 info32, u16 info16, bool data_valid)
{
    struct nv_rs_rmapi_file *ctx;
    unsigned long fflags, eflags;
    u32 dropped = 0;

    if (!owner_file)
        return;
    spin_lock_irqsave(&nv_rs_rmapi_files_lock, fflags);
    list_for_each_entry(ctx, &nv_rs_rmapi_files, file_node) {
        if (ctx->owner == owner_file) {
            spin_lock_irqsave(&ctx->event_lock, eflags);
            if (data_valid) {
                u16 next = (u16)((ctx->event_tail + 1U) % NV_RS_MAX_QUEUED_EVENTS);
                if (next != ctx->event_head) {
                    ctx->events[ctx->event_tail].h_object = h_object;
                    ctx->events[ctx->event_tail].notify_index = notify_index;
                    ctx->events[ctx->event_tail].info32 = info32;
                    ctx->events[ctx->event_tail].info16 = info16;
                    ctx->event_tail = next;
                } else {
                    dropped = ++ctx->events_dropped;
                }
            } else {
                ctx->dataless_event_pending = true;
            }
            spin_unlock_irqrestore(&ctx->event_lock, eflags);
            wake_up_interruptible(&ctx->wait);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, fflags);
    if (dropped) {
        int total = atomic_inc_return(&nv_rs_rmapi_events_dropped);
        pr_warn_ratelimited("nvidia_rs: OS event ring full (%u entries): dropped hObject 0x%x notify 0x%x; file total %u, all files %d\n",
                            NV_RS_MAX_QUEUED_EVENTS, h_object, notify_index, dropped, total);
    }
}

bool nv_rs_rmapi_pop_os_event(u64 owner_file, u32 *h_object, u32 *notify_index,
                              u32 *info32, u16 *info16, bool *more_events)
{
    struct nv_rs_rmapi_file *ctx;
    unsigned long fflags, eflags;
    bool got = false;

    if (!owner_file || !h_object || !notify_index || !info32 || !info16 || !more_events)
        return false;
    *more_events = false;
    spin_lock_irqsave(&nv_rs_rmapi_files_lock, fflags);
    list_for_each_entry(ctx, &nv_rs_rmapi_files, file_node) {
        if (ctx->owner == owner_file) {
            spin_lock_irqsave(&ctx->event_lock, eflags);
            if (ctx->event_head != ctx->event_tail) {
                struct nv_rs_queued_event *ev = &ctx->events[ctx->event_head];
                *h_object = ev->h_object;
                *notify_index = ev->notify_index;
                *info32 = ev->info32;
                *info16 = ev->info16;
                ctx->event_head = (u16)((ctx->event_head + 1U) % NV_RS_MAX_QUEUED_EVENTS);
                *more_events = (ctx->event_head != ctx->event_tail);
                got = true;
            }
            spin_unlock_irqrestore(&ctx->event_lock, eflags);
            break;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, fflags);
    return got;
}

/* System memory of the RM API (class 0x3e): the operating-system side the Rust provider
 * src/nvidia/kernel/rmapi_memory.rs calls. Every function below runs under
 * nv_rs_rmapi_lock, from an ioctl or a release of one of this driver's RM API nodes; none
 * touches a device. The pages are ordinary kernel pages with the kernel's cached
 * attribute: the original also changes the page attributes for the uncached and
 * write-combined cache types and maps the pages for the GPU's DMA, neither is done here.
 *
 * An allocation lives while it has users: the RM object (until nv_rs_rmapi_os_free_pages)
 * and every file that carries a mapping context of it (until the file is released; the
 * original defers its nv_free_pages the same way). User mappings do not count: the page
 * references vm_insert_page took keep their pages after the record is gone. */
#define NV_RS_RMAPI_MEMORY_MAX_PAGES ((256ull << 20) >> PAGE_SHIFT)
static u64 nv_rs_rmapi_memory_max_pages(void)
{
    u64 live_gpus = 0;
    u64 base_pages;
    int i;
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {
        if (nv_rs_rmapi_gpu_nodes[i].live)
            live_gpus++;
    }
    if (live_gpus == 0)
        live_gpus = 1;
    base_pages = live_gpus * NV_RS_RMAPI_MEMORY_MAX_PAGES;
    if (nv_rs_runtime_engines()) {
        u64 ram_half = (u64)totalram_pages() / 2;
        if (ram_half > base_pages)
            return ram_half;
    }
    return base_pages;
}
/* Ceiling for every page this file holds, allocated or pinned user memory together: 7/8 of
 * RAM, so the two budgets cannot add up past what the host has. */
static u64 nv_rs_rmapi_total_max_pages(void)
{
    u64 ram = (u64)totalram_pages();
    return ram - ram / 8;
}
#define NV_RS_STATUS_INSUFFICIENT_PERMISSIONS 0x1b
#define NV_RS_STATUS_INVALID_ADDRESS 0x1e
#define NV_RS_STATUS_INVALID_ARGUMENT 0x1f
#define NV_RS_STATUS_NO_MEMORY 0x51
#define NV_RS_STATUS_NOT_SUPPORTED 0x56
#define NV_RS_STATUS_OBJECT_NOT_FOUND 0x57
#define NV_RS_STATUS_STATE_IN_USE 0x63
struct nv_rs_rmapi_alloc {
    struct hlist_node hnode; /* on nv_rs_rmapi_alloc_ht while users > 0 */
    u64 token, count;
    u64 last_user_map_idx;
    u32 cache;
    u32 effective_cache; /* 0=WB, 1=UC, 2=WC; matches kernel direct-map PAT attribute */
    unsigned int users;
    bool rm_freed;
    bool user_pinned;
    bool writable;
    /* Holds order-9 blocks (sysmem_large_pte=2): its last put returns every page to the
     * buddy allocator, never to the order-0 pool. */
    bool chunked;
    void *kernel;
    struct page *pages[];
};
static DEFINE_SPINLOCK(nv_rs_rmapi_alloc_ht_lock);
static DEFINE_HASHTABLE(nv_rs_rmapi_alloc_ht, 8);
static struct nv_rs_rmapi_alloc *nv_rs_rmapi_alloc_mru;
static u64 nv_rs_rmapi_alloc_token;
/* Pages of all records that still exist, including those only a file context holds. */
static u64 nv_rs_rmapi_alloc_total;
/* Pages of nv_rs_rmapi_alloc_total that are pinned user memory (class 0x71). */
static u64 nv_rs_rmapi_user_pinned_total;
/* Leaf spinlock guarding nv_rs_pin_budget (never sleep or acquire any other lock inside). */
static DEFINE_SPINLOCK(nv_rs_pin_budget_lock);
static struct nv_rs_prepin_budget nv_rs_pin_budget;

static bool nv_rs_prepin_reserve(u64 count, u64 max_pages)
{
    unsigned long flags;
    bool ok;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    ok = nv_rs_prepin_budget_try_reserve(&nv_rs_pin_budget, count, max_pages);
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
    return ok;
}

static void nv_rs_prepin_unreserve(u64 count)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    nv_rs_prepin_budget_release(&nv_rs_pin_budget, count);
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
}

static void nv_rs_pin_budget_commit(u64 count)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    nv_rs_prepin_budget_commit(&nv_rs_pin_budget, count);
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
}

static bool nv_rs_pin_budget_try_reserve_alloc(u64 count, u64 reusable, u64 max_pages,
                                               u64 *out_reserved)
{
    unsigned long flags;
    bool ok;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    ok = nv_rs_prepin_budget_try_reserve_alloc(&nv_rs_pin_budget, count, reusable, max_pages,
                                               out_reserved);
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
    return ok;
}

static void nv_rs_pin_budget_pop_pool(u64 new_pooled, u64 popped)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    nv_rs_prepin_budget_transfer_pool(&nv_rs_pin_budget, new_pooled, popped);
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
}

static void nv_rs_pin_budget_sub_alloc(u64 count)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    if (nv_rs_pin_budget.allocated >= count)
        nv_rs_pin_budget.allocated -= count;
    else
        nv_rs_pin_budget.allocated = 0;
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
}

static void nv_rs_pin_budget_sync_pool(u64 pooled)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    nv_rs_pin_budget.pooled = pooled;
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
}

static u64 nv_rs_pin_budget_reserved(void)
{
    unsigned long flags;
    u64 reserved;

    spin_lock_irqsave(&nv_rs_pin_budget_lock, flags);
    reserved = nv_rs_pin_budget.reserved;
    spin_unlock_irqrestore(&nv_rs_pin_budget_lock, flags);
    return reserved;
}
static unsigned long nv_rs_rmapi_gpu_cache_flushes;
static atomic64_t nv_rs_rmapi_kvalloc_live = ATOMIC64_INIT(0);

/*
 * System memory page pool with client-close trimming (ported from
 * NVreg_SystemMemoryPoolRetainMB).
 *
 * Pooled pages are subtracted from MemAvailable until reclaimed, so on
 * unified-memory systems (where every GPU allocation is system memory) a
 * large pool left behind after a CUDA process exits looks like a leak.
 *   0 (default): return all pooled pages to the OS immediately / on client close.
 *  -1: disable trimming on client close (pool grows for reuse until unload).
 *  >0: retain up to this many MiB across client closes.
 */
static int system_memory_pool_retain_mb;
module_param(system_memory_pool_retain_mb, int, 0644);
MODULE_PARM_DESC(system_memory_pool_retain_mb,
                 "MiB of freed system memory pages to retain in pool on client close (0=trim all, -1=disable trim)");
module_param_named(NVreg_SystemMemoryPoolRetainMB, system_memory_pool_retain_mb, int, 0644);

/*
 * Part A stage 1 (optimization wave item 1.1). 0 (default): sysmem pages come from the
 * order-0 pool and bulk path, and UVM external maps write 4 KiB PTEs. 2: write-back requests
 * of 2 MiB or more take order-9 blocks (rmapi_sysmem_chunk.h), and map_external
 * (uvm_node.rs) maps every 2 MiB window whose pages are contiguous and 2 MiB aligned with
 * one SYSTEM_COHERENT 2 MiB leaf. 1 (64 KiB leaves, stage 2) is not implemented and acts as 0.
 * Stock uses 64 KiB sysmem pages, and only on GB10B/GB20B/GB20C, so mode 2 remains opt-in.
 */
static unsigned int sysmem_large_pte;
module_param(sysmem_large_pte, uint, 0444);
MODULE_PARM_DESC(sysmem_large_pte,
                 "Sysmem large pages (default 0 = 4 KiB pages and PTEs; 2 = order-9 write-back chunks and 2 MiB sysmem leaves in UVM external maps; 1 = 64 KiB, not implemented, acts as 0)");
u32 nv_rs_sysmem_large_pte(void);
u32 nv_rs_sysmem_large_pte(void)
{
    if (sysmem_large_pte == 2)
        return 2;
    if (unlikely(sysmem_large_pte != 0))
        pr_warn_once("nvidia_rs: sysmem_large_pte=%u is not implemented; using 0\n",
                     sysmem_large_pte);
    return 0;
}

/* Part A counters of this module load, and (gsp_debug only) the cache types asked of
 * nv_alloc_pages (plan item 1.7) and where host allocations spend their time (item 3.2). */
enum nv_rs_sysmem_counter {
    NV_RS_SPC_CHUNK_RECORDS, /* records made with at least one order-9 block */
    NV_RS_SPC_CHUNKS,        /* order-9 blocks of those records */
    NV_RS_SPC_CHUNK_FAILS,   /* requests that found no block (the rest went to order 0) */
    NV_RS_SPC_CHUNK_BUDGET,  /* eligible requests the page ceiling kept on order 0 */
    NV_RS_SPC_CHUNK_FREED,   /* pages of block records returned to the buddy allocator */
    /* Pages (blocks and order-0 tail) of the block records made: with no record left,
     * it equals NV_RS_SPC_CHUNK_FREED (the leak check of the changed free path). */
    NV_RS_SPC_CHUNK_RECORD_PAGES,
    NV_RS_SPC_ALLOC_CALLS,   /* gsp_debug from here on: successful nv_alloc_pages calls */
    NV_RS_SPC_WB_PAGES,      /* pages asked write-back (cache 0) */
    NV_RS_SPC_UC_PAGES,      /* pages asked uncached (1) */
    NV_RS_SPC_WC_PAGES,      /* pages asked write-combined (2) */
    NV_RS_SPC_WC_POOL_PAGES, /* write-combined pages reused from the WC pool */
    NV_RS_SPC_POOL_NS,       /* order-0 pool pops under the pool mutex, without the clears */
    NV_RS_SPC_POOL_PAGES,
    NV_RS_SPC_CLEAR_NS,      /* clear_highpage of the popped pages */
    NV_RS_SPC_BULK_NS,       /* alloc_pages_bulk_array / alloc_page with __GFP_ZERO */
    NV_RS_SPC_BULK_PAGES,
    NV_RS_SPC_CHUNK_NS,      /* order-9 blocks: allocation, zeroing and split */
    NV_RS_SPC_INSERT_NS,     /* vm_insert_pages of nv_rs_rmapi_mmap */
    NV_RS_SPC_INSERT_PAGES,
    NV_RS_SPC_INSERT_CALLS,
    NV_RS_SPC_COUNT
};
static atomic64_t nv_rs_spc[NV_RS_SPC_COUNT];

bool nv_rs_gsp_debug_enabled(void);

/* gsp_debug only: one nv_alloc_pages call, for diag 0x003b and the counters above. */
struct nv_rs_sysmem_alloc_note {
    u64 pool_ns;   /* both pool pops, with their clears; the clears are taken out at the end */
    u64 clear_ns;
    u64 bulk_ns;
    u64 chunk_ns;
    u64 pool_pages;
    u64 bulk_pages;
    u64 blocks;      /* order-9 blocks taken; also the chunks counter's step, without gsp_debug too */
    u32 chunk_flags; /* bit 0: a block was not available; bit 1: kept on order 0 by the ceiling */
};

static inline u64 nv_rs_sat32(u64 v)
{
    return v > 0xffffffffULL ? 0xffffffffULL : v;
}

/*
 * Opt-in host-path controls (rmapi_prepin.h): pin_mode and lazy_gpu_access, both
 * load-time only. Every path they add is guarded by nv_rs_pin_mode_on,
 * nv_rs_lazy_gpu_access_on, and nv_rs_pin_timed (gsp_debug), keeping defaults unchanged.
 */
static unsigned int pin_mode;
module_param(pin_mode, uint, 0444);
MODULE_PARM_DESC(pin_mode,
                 "Pinning of class 0x71 user pages (default 0 = under the RM lock, pin_user_pages_fast in 1024-page chunks into a zeroed array; 1 = before the RM lock, one pin_user_pages call under one mmap_read_lock into an unzeroed array; other values act as 0)");

static bool lazy_gpu_access;
module_param(lazy_gpu_access, bool, 0444);
MODULE_PARM_DESC(lazy_gpu_access,
                 "Collect the GPU device nodes the caller holds open (a walk of its file descriptors) only for NV01_DEVICE_0 allocations, the one request that reads them (default: off = on every RM ioctl)");

static noinline void nv_rs_pin_mode_unknown(unsigned int mode)
{
    pr_warn_once("nvidia_rs: pin_mode=%u is not implemented; using 0\n", mode);
}

static inline bool nv_rs_pin_mode_on(void)
{
    unsigned int mode = READ_ONCE(pin_mode);

    if (likely(mode == 0))
        return false;
    if (mode == 1)
        return true;
    nv_rs_pin_mode_unknown(mode);
    return false;
}

static inline bool nv_rs_lazy_gpu_access_on(void)
{
    return unlikely(READ_ONCE(lazy_gpu_access));
}

/* gsp_debug: the timing of class 0x71 records (diag 0x003e and the sysmem_pin line). */
static inline bool nv_rs_pin_timed(void)
{
    return unlikely(nv_rs_gsp_debug_enabled());
}

/* gsp_debug only: class 0x71 records and where their pinning went, printed at module unload
 * on the sysmem_pin line (nv_rs_sysmem_pin_report). */
enum nv_rs_pin_counter {
    NV_RS_PINC_RECORDS,       /* records made */
    NV_RS_PINC_PAGES,         /* their pages */
    NV_RS_PINC_ARRAY_NS,      /* their page arrays: kvzalloc (pin_mode=0) or kvmalloc (1) */
    NV_RS_PINC_PIN_NS,        /* their pins: the chunk loop under the lock, or the early pin */
    NV_RS_PINC_PIN_CALLS,     /* pin_user_pages_fast or pin_user_pages calls of those pins */
    NV_RS_PINC_PREPIN_TAKEN,  /* records the RM call took from an early pin */
    NV_RS_PINC_PREPIN_UNUSED, /* early pins nobody took, released at the ioctl's exit */
    NV_RS_PINC_PREPIN_FAILED, /* early pins that came back empty or short (undone at once) */
    NV_RS_PINC_COUNT
};
static atomic64_t nv_rs_pinc[NV_RS_PINC_COUNT];

/* pin_mode=1: the slot of the RM ioctl whose nv_rs_rmapi_execute runs now. Set and cleared
 * under nv_rs_rmapi_lock around that one call (nv_rs_rmapi_ioctl), so only
 * nv_rs_rmapi_os_lock_user_pages of that call reads it; nv_rs_prepin_take also checks the
 * task. */
static struct nv_rs_prepin *nv_rs_prepin_current;

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 5, 0)
#define nv_rs_pin_user_pages(start, nr_pages, gup_flags, pages) \
    pin_user_pages(start, nr_pages, gup_flags, pages)
#else
#define nv_rs_pin_user_pages(start, nr_pages, gup_flags, pages) \
    pin_user_pages(start, nr_pages, gup_flags, pages, NULL)
#endif

/* rmapi_prepin.h hook: os-mlock.c os_lock_user_pages of stock, into a record. The page array
 * is not zeroed: a full pin writes every entry, and a short one is undone here. The flags are
 * nv_rs_rmapi_os_lock_user_pages's (FOLL_LONGTERM: a GPU DMA pin leaves CMA and movable
 * zones). __GFP_NOWARN: a failure only sends the request to the pin under the lock, which
 * asks again and warns as before. */
static struct nv_rs_rmapi_alloc *nv_rs_prepin_pin(u64 address, u64 count, bool writable,
                                                  u64 *array_ns, u64 *pin_ns)
{
    struct mm_struct *mm = current->mm;
    struct nv_rs_rmapi_alloc *alloc;
    unsigned int gup_flags = writable ? FOLL_WRITE : 0;
    bool timed = nv_rs_pin_timed();
    u64 t0 = 0, t1 = 0;
    long got;
#ifdef FOLL_LONGTERM
    gup_flags |= FOLL_LONGTERM;
#endif

    if (!mm || count > (u64)LONG_MAX)
        return NULL;
    if (timed)
        t0 = ktime_get_ns();
    alloc = kvmalloc(struct_size(alloc, pages, count), GFP_KERNEL | __GFP_NOWARN);
    if (!alloc)
        goto failed;
    memset(alloc, 0, offsetof(struct nv_rs_rmapi_alloc, pages));
    if (timed)
        t1 = ktime_get_ns();
    mmap_read_lock(mm);
    got = nv_rs_pin_user_pages((unsigned long)address, (unsigned long)count, gup_flags,
                               alloc->pages);
    mmap_read_unlock(mm);
    if (timed) {
        *array_ns = t1 - t0;
        *pin_ns = ktime_get_ns() - t1;
    }
    if (got == (long)count)
        return alloc;
    if (got > 0)
        unpin_user_pages(alloc->pages, (unsigned long)got);
    kvfree(alloc);
failed:
    if (timed)
        atomic64_inc(&nv_rs_pinc[NV_RS_PINC_PREPIN_FAILED]);
    return NULL;
}

/* rmapi_prepin.h hook: an early pin nobody took. Its pages never reached a device, so they
 * are unpinned clean. */
static void nv_rs_prepin_unpin(struct nv_rs_rmapi_alloc *record, u64 count)
{
    unpin_user_pages(record->pages, (unsigned long)count);
    kvfree(record);
}

/* pin_mode=1, once nv_rs_rmapi_prepare let the request through: the early pin of an
 * NV_ESC_RM_ALLOC_MEMORY of class 0x71, before the parameter copy and the lock. */
static noinline void nv_rs_prepin_ioctl_begin(struct nv_rs_prepin *slot, u32 command,
                                              bool control_node, const u8 *top, size_t size)
{
    u64 address = 0, count = 0;
    bool writable = false;

    if (!nv_rs_prepin_plan(command, control_node, top, size, &address, &count, &writable))
        return;
    nv_rs_prepin_begin(slot, current, address, count, writable, nv_rs_rmapi_total_max_pages());
}

/* pin_mode=1, at the ioctl's out: label: an early pin nobody took is released. */
static noinline void nv_rs_prepin_ioctl_end(struct nv_rs_prepin *slot)
{
    if (nv_rs_prepin_end(slot) && nv_rs_pin_timed())
        atomic64_inc(&nv_rs_pinc[NV_RS_PINC_PREPIN_UNUSED]);
}

/*
 * Configurable PCIe P2P override bitmask. Default 0: direct PCIe P2P is off and only an
 * explicit setting opts in (0x11 = PCIe BAR1 P2P Read+Write; 0x211 also PCIe P2P Atomics).
 * Must equal FORCE_P2P_DEFAULT in src/nvidia/src/rmapi/client.rs (a host test checks).
 */
static unsigned int force_p2p = 0;
module_param(force_p2p, uint, 0444);
MODULE_PARM_DESC(force_p2p,
                 "PCIe P2P override bitmask (default 0 = off; opt in: 0x11 = Read+Write; 0x211 = Read+Write+Atomics)");
module_param_named(NVreg_ForceP2P, force_p2p, uint, 0444);
u32 nv_rs_force_p2p(void) { return force_p2p; }

/*
 * GSP-RM wire protocol & userspace ABI version for Turing-Blackwell-Rubin GPUs:
 *   620 (default) = 620.70.06 MCTP+NVDM+GMCAPI framing & firmware paths
 *   615           = 615.71.09 MCTP+NVDM+GMCAPI framing & 615.71.09 RMAPI/UVM userspace ABI
 *   580           = 580.178.04 legacy 0x30 XOR-checksum framing & 580.178.04 userspace ABI
 */
static unsigned int gsp_abi = 620;
module_param(gsp_abi, uint, 0444);
MODULE_PARM_DESC(gsp_abi,
                 "GSP-RM wire protocol & userspace ABI for Turing-Blackwell-Rubin "
                 "(620=620.70.06 default, 615=615.71.09, 580=580.178.04)");

u32 nv_rs_gsp_abi(void)
{
    return gsp_abi;
}

static const char *nv_rs_gsp_abi_version_str(void)
{
    if (gsp_abi == 615)
        return "615.71.09";
    if (gsp_abi == 580)
        return "580.178.04";
    return "620.70.06";
}

/* Bounded active-process sysmem pool cap (256 MiB) used while at least one RM client fd
 * is open even when system_memory_pool_retain_mb == 0; trimmed back to retain_mb on last
 * client close so zero pages remain after a CUDA process exits. */
#define NV_RS_SYSMEM_ACTIVE_POOL_MAX_PAGES ((256ULL << 20) >> PAGE_SHIFT)

static DEFINE_MUTEX(nv_rs_sysmem_pool_lock);
static LIST_HEAD(nv_rs_sysmem_pool);
static unsigned long nv_rs_sysmem_pool_pages;
static LIST_HEAD(nv_rs_sysmem_wc_pool);
static unsigned long nv_rs_sysmem_wc_pool_pages;

static inline u64 nv_rs_sysmem_pool_total_pages(void)
{
    return (u64)READ_ONCE(nv_rs_sysmem_pool_pages) +
           (u64)READ_ONCE(nv_rs_sysmem_wc_pool_pages);
}

static u64 nv_rs_sysmem_active_pool_cap_pages(void)
{
    u64 quarter = nv_rs_rmapi_total_max_pages() / 4;
    return min_t(u64, NV_RS_SYSMEM_ACTIVE_POOL_MAX_PAGES, quarter);
}

#ifdef CONFIG_PROC_FS
static struct proc_dir_entry *nv_rs_proc_nvidia;
static struct proc_dir_entry *nv_rs_proc_gpus;
static struct proc_dir_entry *nv_rs_proc_caps;
static struct proc_dir_entry *nv_rs_proc_caps_mig;

static int nv_rs_proc_params_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_puts(m, "ModifyDeviceFiles: 0\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n");
    return 0;
}

static int nv_rs_proc_version_show(struct seq_file *m, void *v)
{
    const char *ver = nv_rs_gsp_abi_version_str();
    const char *rm_ver = (gsp_abi == 615) ? "615.71.09" : "580.178.04";
    (void)v;
    seq_printf(m, "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  %s  nvdriver (GSP-RM %s)\n",
               rm_ver, ver);
    seq_puts(m, "GCC version:  nvdriver-rust\n");
    return 0;
}

static int nv_rs_proc_cap_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_puts(m, "DeviceFileMinor: 0\nDeviceFileModify: 0\n");
    return 0;
}

static int nv_rs_proc_gpu_info_show(struct seq_file *m, void *v)
{
    struct nv_rs_rmapi_gpu_node *node = m->private;
    u16 did = node && node->pdev ? node->pdev->device : 0;
    u32 irq = node && node->pdev ? node->pdev->irq : 0;

    (void)v;
    if (did == 0x2082 || did == 0x20c2)
        seq_puts(m, "Model: \t\t NVIDIA CMP 170HX\n");
    else if (did == 0x20b0 || did == 0x20b2 || did == 0x20b5)
        seq_puts(m, "Model: \t\t NVIDIA A100\n");
    else
        seq_printf(m, "Model: \t\t NVIDIA GPU (0x%04x)\n", did);
    seq_printf(m, "IRQ:   \t\t %u\n", irq);
    seq_printf(m, "Bus Location: \t %s\n", node ? node->bdf : "unknown");
    seq_printf(m, "Device Minor: \t %d\n", node ? node->minor_index : -1);
    seq_puts(m, "Bus Type: \t PCIe\n");
    seq_puts(m, "DMA Size: \t 47 bits\n");
    seq_puts(m, "DMA Mask: \t 0x7fffffffffff\n");
    seq_printf(m, "Live PCI IRQ: \t %s\n", nv_rs_live_pci_irq() ? "Enabled" : "Disabled");
    seq_printf(m, "GSP-RM ABI: \t %s\n", nv_rs_gsp_abi_version_str());
    return 0;
}

static int nv_rs_proc_gpu_power_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_puts(m, "Runtime D3 status:          Not supported\n");
    seq_puts(m, "Video Memory:               Active\n\n");
    seq_puts(m, "GPU Hardware Support:\n");
    seq_puts(m, " Video Memory Self Refresh: Supported\n");
    seq_puts(m, " Video Memory Off:          Supported\n");
    return 0;
}

static int nv_rs_proc_gpu_registry_show(struct seq_file *m, void *v)
{
    (void)v;
    seq_printf(m, "RuntimeEngines=%u\nLivePciIrq=%u\nDynBar1P2P=%u\nUnlockAdaTensor=%u\nDisableEcc=%u\nUnprivProfiling=%u\n",
               nv_rs_runtime_engines() ? 1u : 0u,
               nv_rs_live_pci_irq() ? 1u : 0u,
               nv_rs_dyn_bar1_p2p() ? 1u : 0u,
               nv_rs_unlock_ada_tensor() ? 1u : 0u,
               nv_rs_disable_ecc() ? 1u : 0u,
               nv_rs_unpriv_profiling() ? 1u : 0u);
    return 0;
}

static void nv_rs_proc_init(void)
{
    struct path existing;
    if (!nv_rs_runtime_engines())
        return;
    if (kern_path("/proc/driver/nvidia", LOOKUP_FOLLOW, &existing) == 0) {
        path_put(&existing);
        pr_info("nvidia_rs: /proc/driver/nvidia already exists; skipping procfs tree\n");
        return;
    }
    nv_rs_proc_nvidia = proc_mkdir("driver/nvidia", NULL);
    if (!nv_rs_proc_nvidia)
        return;
    proc_create_single("params", 0444, nv_rs_proc_nvidia, nv_rs_proc_params_show);
    proc_create_single("version", 0444, nv_rs_proc_nvidia, nv_rs_proc_version_show);
    nv_rs_proc_gpus = proc_mkdir("gpus", nv_rs_proc_nvidia);
    nv_rs_proc_caps = proc_mkdir("capabilities", nv_rs_proc_nvidia);
    if (nv_rs_proc_caps) {
        proc_create_single("fabric-imex-mgmt", 0444, nv_rs_proc_caps, nv_rs_proc_cap_show);
        nv_rs_proc_caps_mig = proc_mkdir("mig", nv_rs_proc_caps);
        if (nv_rs_proc_caps_mig) {
            proc_create_single("config", 0444, nv_rs_proc_caps_mig, nv_rs_proc_cap_show);
            proc_create_single("monitor", 0444, nv_rs_proc_caps_mig, nv_rs_proc_cap_show);
        }
    }
}

static void nv_rs_proc_exit(void)
{
    if (nv_rs_proc_nvidia) {
        proc_remove(nv_rs_proc_nvidia);
        nv_rs_proc_nvidia = NULL;
        nv_rs_proc_gpus = NULL;
        nv_rs_proc_caps = NULL;
        nv_rs_proc_caps_mig = NULL;
    }
}
#else
static inline void nv_rs_proc_init(void) {}
static inline void nv_rs_proc_exit(void) {}
#endif

static pgprot_t nv_rs_rmapi_cache_pgprot(pgprot_t prot, u32 cache)
{
    if (cache == 2)
        return pgprot_writecombine(prot);
    if (cache == 1)
        return pgprot_noncached(prot);
    return prot;
}

#ifdef CONFIG_X86
/* Returns the first `count` pages to write-back. A chunk whose set_pages_array_wb fails
 * may keep a WC/UC attribute: its pages are leaked (dropped from the array, never pooled or
 * returned to the page allocator, where a cached mapping would alias the attribute) and
 * logged. The usable pages are compacted to the front; returns how many there are. */
static u64 nv_rs_rmapi_restore_pages_wb(struct page **pages, u64 count)
{
    u64 done = 0, kept = 0, i;

    while (done < count) {
        int chunk = (count - done) > 65536ULL ? 65536 : (int)(count - done);
        int rc = set_pages_array_wb(&pages[done], chunk);
        if (rc) {
            pr_warn_ratelimited("nvidia_rs: set_pages_array_wb failed (%d) for %d pages: leaking them\n",
                                rc, chunk);
        } else {
            for (i = 0; i < (u64)chunk; i++)
                pages[kept + i] = pages[done + i];
            kept += (u64)chunk;
        }
        done += (u64)chunk;
    }
    return kept;
}

/* Applies the UC (1) or WC (2) attribute. On failure every chunk that may have been
 * touched, the failing one included, is returned to write-back; `*usable` is then the
 * number of write-back pages compacted to the front of `pages` (less than `count` when a
 * restore failed and pages were leaked). */
static int nv_rs_rmapi_set_pages_cache(struct page **pages, u64 count, u32 cache, u64 *usable)
{
    u64 done = 0, i;

    *usable = count;
    if (cache == 0 || !count)
        return 0;
    while (done < count) {
        int chunk = (count - done) > 65536ULL ? 65536 : (int)(count - done);
        int rc = (cache == 2)
                     ? set_pages_array_wc(&pages[done], chunk)
                     : set_pages_array_uc(&pages[done], chunk);
        if (rc) {
            u64 touched = done + (u64)chunk;
            u64 kept = nv_rs_rmapi_restore_pages_wb(pages, touched);
            /* The untouched tail is still write-back. */
            for (i = touched; i < count; i++)
                pages[kept + (i - touched)] = pages[i];
            *usable = kept + (count - touched);
            return rc;
        }
        done += (u64)chunk;
    }
    return 0;
}
#else
static inline u64 nv_rs_rmapi_restore_pages_wb(struct page **pages, u64 count)
{
    (void)pages;
    return count;
}

static inline int nv_rs_rmapi_set_pages_cache(struct page **pages, u64 count, u32 cache,
                                              u64 *usable)
{
    (void)pages;
    (void)cache;
    *usable = count;
    return -EOPNOTSUPP;
}
#endif

/* `clear_ns`, when not NULL (gsp_debug), gathers the time of the clear_highpage pass. */
static u64 nv_rs_sysmem_pool_pop_batch(struct page **pages, u64 count, u64 *clear_ns)
{
    u64 have = 0, i, t0 = 0;

    if (!count || READ_ONCE(nv_rs_sysmem_pool_pages) == 0)
        return 0;
    mutex_lock(&nv_rs_sysmem_pool_lock);
    while (have < count && !list_empty(&nv_rs_sysmem_pool)) {
        struct page *page = list_first_entry(&nv_rs_sysmem_pool, struct page, lru);
        list_del_init(&page->lru);
        nv_rs_sysmem_pool_pages--;
        pages[have++] = page;
    }
    nv_rs_pin_budget_pop_pool((u64)nv_rs_sysmem_pool_pages + (u64)nv_rs_sysmem_wc_pool_pages, have);
    mutex_unlock(&nv_rs_sysmem_pool_lock);
    if (clear_ns)
        t0 = ktime_get_ns();
    for (i = 0; i < have; i++)
        clear_highpage(pages[i]);
    if (clear_ns)
        *clear_ns += ktime_get_ns() - t0;
    return have;
}

static u64 nv_rs_sysmem_wc_pool_pop_batch(struct page **pages, u64 count, u64 *clear_ns)
{
    u64 have = 0, i, t0 = 0;

    if (!count || READ_ONCE(nv_rs_sysmem_wc_pool_pages) == 0)
        return 0;
    mutex_lock(&nv_rs_sysmem_pool_lock);
    while (have < count && !list_empty(&nv_rs_sysmem_wc_pool)) {
        struct page *page = list_first_entry(&nv_rs_sysmem_wc_pool, struct page, lru);
        list_del_init(&page->lru);
        nv_rs_sysmem_wc_pool_pages--;
        pages[have++] = page;
    }
    nv_rs_pin_budget_pop_pool((u64)nv_rs_sysmem_pool_pages + (u64)nv_rs_sysmem_wc_pool_pages, have);
    mutex_unlock(&nv_rs_sysmem_pool_lock);
    if (clear_ns)
        t0 = ktime_get_ns();
    for (i = 0; i < have; i++)
        clear_highpage(pages[i]);
    if (have)
        wmb();
    if (clear_ns)
        *clear_ns += ktime_get_ns() - t0;
    return have;
}

static void nv_rs_rmapi_release_page_array(struct page **pages, u64 count)
{
    u64 done = 0;

    while (done < count) {
        int chunk = (count - done) > 65536ULL ? 65536 : (int)(count - done);
        release_pages(&pages[done], chunk);
        done += (u64)chunk;
    }
}

/*
 * Restores a list of WC-PAT pages back to write-back before returning them to the
 * kernel page allocator. Uses a heap batch up to 4096 pages to minimize TLB shootdowns,
 * with a stack fallback so OOM can never return a WC page to the buddy allocator.
 */
static void nv_rs_rmapi_release_wc_list(struct list_head *reclaim_wc, unsigned long wc_count)
{
    struct page *stack_batch[64];
    struct page **batch = stack_batch;
    unsigned long batch_cap = ARRAY_SIZE(stack_batch);
    struct page *page, *tmp;
    unsigned long n = 0;

    if (list_empty(reclaim_wc))
        return;
    if (wc_count > batch_cap) {
        unsigned long want = min_t(unsigned long, wc_count, 4096UL);
        struct page **heap_batch = kvmalloc_array(want, sizeof(*heap_batch), GFP_KERNEL);
        if (heap_batch) {
            batch = heap_batch;
            batch_cap = want;
        }
    }
    list_for_each_entry_safe(page, tmp, reclaim_wc, lru) {
        list_del_init(&page->lru);
        batch[n++] = page;
        if (n == batch_cap) {
            u64 usable = nv_rs_rmapi_restore_pages_wb(batch, n);
            if (usable)
                nv_rs_rmapi_release_page_array(batch, usable);
            n = 0;
        }
    }
    if (n) {
        u64 usable = nv_rs_rmapi_restore_pages_wb(batch, n);
        if (usable)
            nv_rs_rmapi_release_page_array(batch, usable);
    }
    if (batch != stack_batch)
        kvfree(batch);
}

/*
 * Pools clean write-back pages whose refcount is 1 (no lingering user vm_insert_page or
 * external pin) up to `cap` total pages across WB + WC pools combined; any pages that
 * cannot be pooled (refcount > 1 or above cap) are released back to the kernel page
 * allocator in batched release_pages() chunks.
 */
static void nv_rs_sysmem_pool_push_capped(struct page **pages, u64 usable, u64 cap)
{
    LIST_HEAD(batch);
    u64 cur_pool = nv_rs_sysmem_pool_total_pages();
    u64 room = (cap > cur_pool) ? (cap - cur_pool) : 0;
    u64 i, pooled = 0, rel = 0;

    if (!usable)
        return;
    if (!room) {
        nv_rs_rmapi_release_page_array(pages, usable);
        return;
    }
    for (i = 0; i < usable; i++) {
        struct page *pg = pages[i];
        if (pooled < room && page_ref_count(pg) == 1) {
            list_add(&pg->lru, &batch);
            pooled++;
        } else {
            pages[rel++] = pg;
        }
    }
    if (pooled) {
        mutex_lock(&nv_rs_sysmem_pool_lock);
        list_splice(&batch, &nv_rs_sysmem_pool);
        nv_rs_sysmem_pool_pages += (unsigned long)pooled;
        nv_rs_pin_budget_sync_pool((u64)nv_rs_sysmem_pool_pages + (u64)nv_rs_sysmem_wc_pool_pages);
        mutex_unlock(&nv_rs_sysmem_pool_lock);
    }
    if (rel)
        nv_rs_rmapi_release_page_array(pages, rel);
}

/*
 * Pools clean WC-PAT pages whose refcount is 1 directly in nv_rs_sysmem_wc_pool up to
 * `cap` combined WB + WC pages, avoiding set_pages_array_wb/wc TLB shootdown churn.
 * Any pages not pooled (refcount > 1 or above cap) are restored to WB first before
 * release_pages().
 */
static void nv_rs_sysmem_wc_pool_push_capped(struct page **pages, u64 count, u64 cap)
{
    LIST_HEAD(batch);
    u64 cur_pool = nv_rs_sysmem_pool_total_pages();
    u64 room = (cap > cur_pool) ? (cap - cur_pool) : 0;
    u64 i, pooled = 0, rel = 0;

    if (!count)
        return;
    if (!room) {
        u64 usable = nv_rs_rmapi_restore_pages_wb(pages, count);
        if (usable)
            nv_rs_rmapi_release_page_array(pages, usable);
        return;
    }
    for (i = 0; i < count; i++) {
        struct page *pg = pages[i];
        if (pooled < room && page_ref_count(pg) == 1) {
            list_add(&pg->lru, &batch);
            pooled++;
        } else {
            pages[rel++] = pg;
        }
    }
    if (pooled) {
        mutex_lock(&nv_rs_sysmem_pool_lock);
        list_splice(&batch, &nv_rs_sysmem_wc_pool);
        nv_rs_sysmem_wc_pool_pages += (unsigned long)pooled;
        nv_rs_pin_budget_sync_pool((u64)nv_rs_sysmem_pool_pages + (u64)nv_rs_sysmem_wc_pool_pages);
        mutex_unlock(&nv_rs_sysmem_pool_lock);
    }
    if (rel) {
        u64 usable = nv_rs_rmapi_restore_pages_wb(pages, rel);
        if (usable)
            nv_rs_rmapi_release_page_array(pages, usable);
    }
}

/*
 * Trim pooled system memory pages (WB + WC combined) down to at most retain_pages
 * order-0 pages. Any drained WC pages are always restored to WB before being freed.
 * Runs outside nv_rs_rmapi_lock (or under budget reclaim) in a sleepable context.
 */
static void nv_rs_rmapi_trim_page_pools_ordered(unsigned long retain_pages, bool wc_first)
{
    LIST_HEAD(reclaim_wb);
    LIST_HEAD(reclaim_wc);
    struct page *page, *tmp;
    unsigned long wc_count = 0;

    if (nv_rs_sysmem_pool_total_pages() <= retain_pages)
        return;

    mutex_lock(&nv_rs_sysmem_pool_lock);
    while (nv_rs_sysmem_pool_pages + nv_rs_sysmem_wc_pool_pages > retain_pages) {
        if (wc_first && !list_empty(&nv_rs_sysmem_wc_pool)) {
            page = list_last_entry(&nv_rs_sysmem_wc_pool, struct page, lru);
            list_move(&page->lru, &reclaim_wc);
            nv_rs_sysmem_wc_pool_pages--;
            wc_count++;
        } else if (!wc_first && !list_empty(&nv_rs_sysmem_pool)) {
            page = list_last_entry(&nv_rs_sysmem_pool, struct page, lru);
            list_move(&page->lru, &reclaim_wb);
            nv_rs_sysmem_pool_pages--;
        } else if (!list_empty(&nv_rs_sysmem_wc_pool)) {
            page = list_last_entry(&nv_rs_sysmem_wc_pool, struct page, lru);
            list_move(&page->lru, &reclaim_wc);
            nv_rs_sysmem_wc_pool_pages--;
            wc_count++;
        } else if (!list_empty(&nv_rs_sysmem_pool)) {
            page = list_last_entry(&nv_rs_sysmem_pool, struct page, lru);
            list_move(&page->lru, &reclaim_wb);
            nv_rs_sysmem_pool_pages--;
        } else {
            break;
        }
    }
    nv_rs_pin_budget_sync_pool((u64)nv_rs_sysmem_pool_pages + (u64)nv_rs_sysmem_wc_pool_pages);
    mutex_unlock(&nv_rs_sysmem_pool_lock);

    list_for_each_entry_safe(page, tmp, &reclaim_wb, lru) {
        list_del_init(&page->lru);
        __free_page(page);
    }
    if (wc_count)
        nv_rs_rmapi_release_wc_list(&reclaim_wc, wc_count);
}

static void nv_rs_rmapi_trim_page_pools(unsigned long retain_pages)
{
    nv_rs_rmapi_trim_page_pools_ordered(retain_pages, false);
}

/*
 * Called on both control-fd and per-GPU device-fd close after nv_rs_rmapi_lock
 * is dropped, returning pooled system pages to the OS per
 * system_memory_pool_retain_mb.
 */
static void nv_rs_rmapi_trim_page_pools_on_client_close(void)
{
    int retain_mb = READ_ONCE(system_memory_pool_retain_mb);
    u64 retain_pages;

    if (retain_mb < 0)
        return;

    retain_pages = ((u64)(unsigned int)retain_mb << 20) >> PAGE_SHIFT;
    if (atomic_read(&nv_rs_rmapi_open_files) > 0) {
        u64 active_cap = nv_rs_sysmem_active_pool_cap_pages();
        if (active_cap > retain_pages)
            retain_pages = active_cap;
    }
    nv_rs_rmapi_trim_page_pools((unsigned long)retain_pages);
}

void *nv_rs_rmapi_kvzalloc(size_t size);
void nv_rs_rmapi_kvfree(void *ptr);

void *nv_rs_rmapi_kvzalloc(size_t size)
{
    void *ptr = kvzalloc(size, GFP_KERNEL);
    if (ptr)
        atomic64_inc(&nv_rs_rmapi_kvalloc_live);
    return ptr;
}

void nv_rs_rmapi_kvfree(void *ptr)
{
    if (!ptr)
        return;
    atomic64_dec(&nv_rs_rmapi_kvalloc_live);
    kvfree(ptr);
}

u32 nv_rs_rmapi_os_alloc_pages(u64 count, u64 page, bool contiguous, u32 cache, u64 *token);
u32 nv_rs_rmapi_os_alloc_pages_node(u64 count, u64 page, bool contiguous, u32 cache,
                                    s32 node, u64 *token);
void nv_rs_rmapi_os_free_pages(u64 token);
u32 nv_rs_rmapi_os_lock_user_pages(u64 address, u64 count, bool writable, u64 *token);
void nv_rs_rmapi_os_unlock_user_pages(u64 token);
u32 nv_rs_rmapi_os_kernel_map(u64 token, u64 size);
void nv_rs_rmapi_os_kernel_unmap(u64 token);
u32 nv_rs_rmapi_os_user_map(u64 token, u64 page_index, u32 page_offset, u64 *address);
u32 nv_rs_rmapi_os_match_offset(u64 token, u64 address, u64 *page_index);
u32 nv_rs_rmapi_os_add_context(s32 descriptor, u32 protection, u64 token, u64 page_index,
                               u32 caching);
u32 nv_rs_rmapi_os_map_register(u32 gpu_id, u64 offset, u64 length, bool write_only,
                                s32 descriptor, u64 *address);
u32 nv_rs_rmapi_os_map_video(u32 gpu_id, u64 offset, u64 length, u32 protection,
                             s32 descriptor, u64 *address);
u32 nv_rs_rmapi_os_kernel_write(u64 token, u64 offset, const u8 *bytes, size_t length);
u32 nv_rs_rmapi_os_kernel_read(u64 token, u64 offset, u8 *out, size_t length);
u32 nv_rs_rmapi_os_page_phys(u64 token, u64 page_index, u64 *phys);
int nv_rs_rmapi_os_pages_phys(u64 token, u64 start_page, u64 *out_phys, u64 count);
bool nv_rs_rmapi_os_pages_chunk_eligible(u64 token);
bool nv_rs_rmapi_os_token_is_user_pinned(u64 token);
bool nv_rs_rmapi_os_token_is_read_only_user_pinned(u64 token);
u64 nv_rs_rmapi_caller_principal(void);
bool nv_rs_rmapi_os_retain_pages(u64 token);
void nv_rs_rmapi_os_release_pages(u64 token);
u64 nv_rs_rmapi_os_alloc_pages_count(u64 token);
void nv_rs_rmapi_os_flush_gpu_cache(void);
u32 nv_rs_current_tgid(void);
void nv_rs_gsp_diag(u32 tag, u64 a, u64 b, u64 c, u64 d);
void nv_rs_gsp_os_error_log(struct nv_rs_pci *pci, u32 xid, u32 chid, u32 runlist,
                            const u8 *msg, u32 msg_len);
void nv_rs_gsp_rc_error_log(struct nv_rs_pci *pci, u32 xid, u32 chid, u32 engine_type,
                            u32 scope, u32 level, u64 fault_addr, u32 fault_type);
void nv_rs_gsp_l2_evict_warn(struct nv_rs_pci *pci, u32 gpu_id, u32 status_code,
                             u32 reg, u32 last_val, u64 elapsed_ns);
void nv_rs_gsp_l2_evict_latch_warn(struct nv_rs_pci *pci, u32 gpu_id, u32 status_code,
                                   u32 reg, u32 last_val, u32 timeouts, u32 faults);
void nv_rs_gsp_l2_quarantine_log(struct nv_rs_pci *pci, u32 gpu_id, u64 pages,
                                 u64 total_pages, u32 total_events, bool on_teardown);

static struct nv_rs_rmapi_alloc *nv_rs_rmapi_alloc_find_locked(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_mru;

    if (alloc && alloc->token == token)
        return alloc;
    hash_for_each_possible(nv_rs_rmapi_alloc_ht, alloc, hnode, token) {
        if (alloc->token == token) {
            nv_rs_rmapi_alloc_mru = alloc;
            return alloc;
        }
    }
    return NULL;
}

static struct nv_rs_rmapi_alloc *nv_rs_rmapi_alloc_find(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;

    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return alloc;
}

static void nv_rs_rmapi_alloc_insert(struct nv_rs_rmapi_alloc *alloc)
{
    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    hash_add(nv_rs_rmapi_alloc_ht, &alloc->hnode, alloc->token);
    nv_rs_rmapi_alloc_mru = alloc;
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
}

static void nv_rs_rmapi_alloc_unlink(struct nv_rs_rmapi_alloc *alloc)
{
    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    if (nv_rs_rmapi_alloc_mru == alloc)
        nv_rs_rmapi_alloc_mru = NULL;
    if (!hlist_unhashed(&alloc->hnode))
        hlist_del_init(&alloc->hnode);
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
}

static void nv_rs_rmapi_alloc_unmap(struct nv_rs_rmapi_alloc *alloc)
{
    if (alloc->kernel && alloc->count > 1)
        vunmap(alloc->kernel);
    alloc->kernel = NULL;
}

/* Drops one use; the last one unlinks the record and releases its pages. */
static void nv_rs_rmapi_alloc_put(struct nv_rs_rmapi_alloc *alloc)
{
    if (--alloc->users)
        return;
    nv_rs_rmapi_alloc_unlink(alloc);
    nv_rs_rmapi_alloc_unmap(alloc);
    if (alloc->user_pinned) {
        unpin_user_pages_dirty_lock(alloc->pages, alloc->count, alloc->writable);
    } else if (alloc->chunked) {
        /* Write-back only (cache 0), so no attribute to restore. */
        nv_rs_sysmem_chunk_release(alloc->pages, alloc->count);
        atomic64_add((s64)alloc->count, &nv_rs_spc[NV_RS_SPC_CHUNK_FREED]);
    } else {
        int retain_mb = READ_ONCE(system_memory_pool_retain_mb);
        u64 cap = 0;
        if (retain_mb < 0) {
            cap = U64_MAX;
        } else {
            cap = ((u64)(unsigned int)retain_mb << 20) >> PAGE_SHIFT;
            if (atomic_read(&nv_rs_rmapi_open_files) > 0) {
                u64 active_cap = nv_rs_sysmem_active_pool_cap_pages();
                if (active_cap > cap)
                    cap = active_cap;
            }
        }
        if (alloc->effective_cache == 2 && cap > 0) {
            nv_rs_sysmem_wc_pool_push_capped(alloc->pages, alloc->count, cap);
        } else {
            u64 usable = alloc->count;
            if (alloc->effective_cache != 0)
                usable = nv_rs_rmapi_restore_pages_wb(alloc->pages, alloc->count);
            if (cap > 0) {
                nv_rs_sysmem_pool_push_capped(alloc->pages, usable, cap);
            } else {
                nv_rs_rmapi_release_page_array(alloc->pages, usable);
            }
        }
    }
    nv_rs_rmapi_alloc_total -= alloc->count;
    nv_rs_pin_budget_sub_alloc(alloc->count);
    if (alloc->user_pinned)
        nv_rs_rmapi_user_pinned_total -= alloc->count;
    kvfree(alloc);
}

/* gsp_debug only: how one class 0x71 record was pinned. */
struct nv_rs_pin_note {
    u64 array_ns; /* the page array's allocation */
    u64 pin_ns;   /* the pin: the chunk loop under the lock, or the early pin with its mmap_lock */
    u64 calls;    /* pin_user_pages_fast calls, or 1 (the early pin_user_pages) */
    bool early;   /* pin_mode=1 pinned it before nv_rs_rmapi_lock */
};

/* gsp_debug only (beside the 0x003a/0x003b sysmem diags): one class 0x71 record.
 * The sysmem_pin counters take every record; records of 512 pages or more also get diag
 * 0x003e: a = token; b = pages | early pin << 48 | writable << 49; c = pin ns << 32 | page
 * array ns (each saturates at 2^32 - 1); d = pin calls. pin ns is the time the request spent
 * pinning: under nv_rs_rmapi_lock with pin_mode=0, before it with pin_mode=1. */
static noinline void nv_rs_pin_report(const struct nv_rs_rmapi_alloc *alloc,
                                      const struct nv_rs_pin_note *note)
{
    atomic64_inc(&nv_rs_pinc[NV_RS_PINC_RECORDS]);
    atomic64_add((s64)alloc->count, &nv_rs_pinc[NV_RS_PINC_PAGES]);
    atomic64_add((s64)note->array_ns, &nv_rs_pinc[NV_RS_PINC_ARRAY_NS]);
    atomic64_add((s64)note->pin_ns, &nv_rs_pinc[NV_RS_PINC_PIN_NS]);
    atomic64_add((s64)note->calls, &nv_rs_pinc[NV_RS_PINC_PIN_CALLS]);
    if (note->early)
        atomic64_inc(&nv_rs_pinc[NV_RS_PINC_PREPIN_TAKEN]);
    if (alloc->count < NV_RS_SYSMEM_CHUNK_PAGES)
        return;
    nv_rs_gsp_diag(0x003e, alloc->token,
                   alloc->count | ((u64)note->early << 48) | ((u64)alloc->writable << 49),
                   (nv_rs_sat32(note->pin_ns) << 32) | nv_rs_sat32(note->array_ns),
                   note->calls);
}

/* Pins `count` user-space 4 KiB pages starting at `address` for class 0x71
 * (NV01_MEMORY_SYSTEM_OS_DESCRIPTOR) so UVM/GPU page tables can reference their physical
 * addresses directly. */
u32 nv_rs_rmapi_os_lock_user_pages(u64 address, u64 count, bool writable, u64 *token)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 pinned = 0;
    u64 pool;
    unsigned int gup_flags = writable ? FOLL_WRITE : 0;
    bool timed = nv_rs_pin_timed();
    struct nv_rs_pin_note note = { 0 };
    u64 t0 = 0, t1 = 0;
#ifdef FOLL_LONGTERM
    /* Match stock 580.178.04 os-mlock.c: long-term GPU DMA pins must migrate out of CMA/movable zones. */
    gup_flags |= FOLL_LONGTERM;
#endif

    if (!count || !token || (address & (PAGE_SIZE - 1)))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    /* The pages are the caller's own memory, not allocations of this driver, so they do
     * not count against the RAM/2 budget of nv_rs_rmapi_memory_max_pages(). That budget
     * made cudaHostRegister of a 72 GiB host arena on a 125 GiB host fail with NO_MEMORY,
     * where the stock driver registers it. They stay under the combined ceiling. */
    /* Pages retained in the sysmem pool are still held by the driver and a pin cannot
     * reuse them, so they count in the held total. If an active pool pushes us past the
     * combined ceiling and trimming is allowed (retain_mb >= 0), reclaim the pool first. */
    {
        struct nv_rs_prepin *slot = nv_rs_pin_mode_on() ? nv_rs_prepin_current : NULL;
        u64 self_reserved =
            nv_rs_prepin_matches(slot, current, address, count, writable) ? slot->reserved : 0;
        u64 max_pages = nv_rs_rmapi_total_max_pages();
        u64 total_reserved = nv_rs_pin_budget_reserved();
        u64 other_reserved = total_reserved >= self_reserved ? total_reserved - self_reserved : 0;

        pool = nv_rs_sysmem_pool_total_pages();
        if (count > max_pages)
            return NV_RS_STATUS_NO_MEMORY;
        if (!nv_rs_prepin_ceiling_ok(nv_rs_rmapi_alloc_total, pool, other_reserved, count,
                                     max_pages)) {
            if (pool > 0 && READ_ONCE(system_memory_pool_retain_mb) >= 0 &&
                nv_rs_prepin_ceiling_ok(nv_rs_rmapi_alloc_total, 0, other_reserved, count,
                                        max_pages)) {
                nv_rs_rmapi_trim_page_pools(0);
                pool = nv_rs_sysmem_pool_total_pages();
                total_reserved = nv_rs_pin_budget_reserved();
                other_reserved =
                    total_reserved >= self_reserved ? total_reserved - self_reserved : 0;
            }
            if (!nv_rs_prepin_ceiling_ok(nv_rs_rmapi_alloc_total, pool, other_reserved, count,
                                         max_pages))
                return NV_RS_STATUS_NO_MEMORY;
        }
        /* pin_mode=1: the ceiling checks above ran under the lock; only now does the RM call
         * take the ioctl's early pin and its budget reservation (rmapi_prepin.h). */
        alloc = NULL;
        if (nv_rs_pin_mode_on()) {
            alloc = nv_rs_prepin_take(slot, current, address, count, writable);
            if (alloc && timed) {
                note.array_ns = slot->array_ns;
                note.pin_ns = slot->pin_ns;
                note.calls = 1;
                note.early = true;
            }
        }
        if (!alloc) {
            /* Reserve budget atomically before fallback pinning so concurrent pin_mode=1
             * callers cannot overshoot max_pages while pin_user_pages_fast runs. */
            if (!nv_rs_prepin_reserve(count, max_pages)) {
                if (READ_ONCE(system_memory_pool_retain_mb) >= 0 &&
                    nv_rs_sysmem_pool_total_pages() > 0) {
                    nv_rs_rmapi_trim_page_pools(0);
                    if (!nv_rs_prepin_reserve(count, max_pages))
                        return NV_RS_STATUS_NO_MEMORY;
                } else {
                    return NV_RS_STATUS_NO_MEMORY;
                }
            }
            if (timed)
                t0 = ktime_get_ns();
            alloc = kvzalloc(struct_size(alloc, pages, count), GFP_KERNEL);
            if (!alloc) {
                nv_rs_prepin_unreserve(count);
                return NV_RS_STATUS_NO_MEMORY;
            }
            if (timed)
                t1 = ktime_get_ns();

            while (pinned < count) {
                u64 remain = count - pinned;
                int chunk = remain > 16384 ? 16384 : (int)remain;
                int got = pin_user_pages_fast((unsigned long)(address + (pinned << PAGE_SHIFT)),
                                              chunk, gup_flags, &alloc->pages[pinned]);
                if (got <= 0) {
                    if (pinned > 0)
                        unpin_user_pages(alloc->pages, pinned);
                    kvfree(alloc);
                    nv_rs_prepin_unreserve(count);
                    return NV_RS_STATUS_INVALID_ADDRESS;
                }
                pinned += (u64)got;
                if (timed)
                    note.calls++;
            }
            if (timed) {
                note.array_ns = t1 - t0;
                note.pin_ns = ktime_get_ns() - t1;
            }
        }
    }

    INIT_HLIST_NODE(&alloc->hnode);
    alloc->token = ++nv_rs_rmapi_alloc_token;
    alloc->count = count;
    alloc->cache = 0;
    alloc->effective_cache = 0;
    alloc->users = 1;
    alloc->rm_freed = false;
    alloc->user_pinned = true;
    alloc->writable = writable;
    nv_rs_rmapi_alloc_total += count;
    nv_rs_pin_budget_commit(count);
    nv_rs_rmapi_user_pinned_total += count;
    nv_rs_rmapi_alloc_insert(alloc);
    *token = alloc->token;
    if (timed)
        nv_rs_pin_report(alloc, &note);
    return 0;
}

void nv_rs_rmapi_os_unlock_user_pages(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->rm_freed)
        return;
    alloc->rm_freed = true;
    nv_rs_rmapi_alloc_put(alloc);
}

/* gsp_debug only: the counters of one successful nv_alloc_pages call (plan items 1.7 and 3.2)
 * and, for requests of 512 pages or more, diag 0x003b: a = order-9 blocks << 32 | token;
 * b = pages | requested cache << 48 | effective cache << 52 | contiguous << 56 | chunk flags
 * << 57 (bit 57: a block was not available, bit 58: kept on order 0 by the page ceiling);
 * c = pool pop ns << 32 | clear ns; d = bulk ns << 32 | order-9 ns. Each ns field saturates
 * at 2^32 - 1. Smaller requests get no line, so small host allocations do not pay a printk
 * per call; the counters take every call. */
static noinline void nv_rs_sysmem_alloc_report(const struct nv_rs_rmapi_alloc *alloc,
                                               bool contiguous, u64 have_wc,
                                               const struct nv_rs_sysmem_alloc_note *note)
{
    u64 pool_ns = note->pool_ns > note->clear_ns ? note->pool_ns - note->clear_ns : 0;
    int cache_counter = alloc->cache == 2 ? NV_RS_SPC_WC_PAGES :
                        alloc->cache == 1 ? NV_RS_SPC_UC_PAGES : NV_RS_SPC_WB_PAGES;

    atomic64_inc(&nv_rs_spc[NV_RS_SPC_ALLOC_CALLS]);
    atomic64_add((s64)alloc->count, &nv_rs_spc[cache_counter]);
    atomic64_add((s64)have_wc, &nv_rs_spc[NV_RS_SPC_WC_POOL_PAGES]);
    atomic64_add((s64)pool_ns, &nv_rs_spc[NV_RS_SPC_POOL_NS]);
    atomic64_add((s64)note->pool_pages, &nv_rs_spc[NV_RS_SPC_POOL_PAGES]);
    atomic64_add((s64)note->clear_ns, &nv_rs_spc[NV_RS_SPC_CLEAR_NS]);
    atomic64_add((s64)note->bulk_ns, &nv_rs_spc[NV_RS_SPC_BULK_NS]);
    atomic64_add((s64)note->bulk_pages, &nv_rs_spc[NV_RS_SPC_BULK_PAGES]);
    atomic64_add((s64)note->chunk_ns, &nv_rs_spc[NV_RS_SPC_CHUNK_NS]);
    if (alloc->count < NV_RS_SYSMEM_CHUNK_PAGES)
        return;
    nv_rs_gsp_diag(0x003b, (note->blocks << 32) | (alloc->token & 0xffffffffULL),
                   alloc->count | ((u64)alloc->cache << 48) |
                       ((u64)alloc->effective_cache << 52) | ((u64)contiguous << 56) |
                       ((u64)note->chunk_flags << 57),
                   (nv_rs_sat32(pool_ns) << 32) | nv_rs_sat32(note->clear_ns),
                   (nv_rs_sat32(note->bulk_ns) << 32) | nv_rs_sat32(note->chunk_ns));
}

/* nv_alloc_pages: `count` zeroed 4 KiB pages. Granules other than 4 KiB and contiguous
 * runs of more than one page are not provided. Applies x86 PAT cache attributes for
 * UC (1) and WC (2) allocations so user and kernel mappings remain PAT-consistent, while
 * keeping coherent WB (0) allocations on the zero-overhead default path. With
 * sysmem_large_pte=2, WB requests of 512 pages or more are backed by order-9 blocks where
 * the buddy allocator has them (rmapi_sysmem_chunk.h); the pages are still 4 KiB pages. */
static u64 nv_rs_sysmem_chunk_fill_node(struct page **pages, u64 count, int nid, bool *failed)
{
    u64 have = 0;
    *failed = false;
    while (count - have >= NV_RS_SYSMEM_CHUNK_PAGES) {
        struct page *block = alloc_pages_node(nid, NV_RS_SYSMEM_CHUNK_GFP,
                                              NV_RS_SYSMEM_CHUNK_ORDER);
        u64 i;
        if (!block) {
            *failed = true;
            break;
        }
        split_page(block, NV_RS_SYSMEM_CHUNK_ORDER);
        for (i = 0; i < NV_RS_SYSMEM_CHUNK_PAGES; i++)
            pages[have + i] = nth_page(block, i);
        have += NV_RS_SYSMEM_CHUNK_PAGES;
        cond_resched();
    }
    return have;
}

static u32 nv_rs_rmapi_os_alloc_pages_impl(u64 count, u64 page, bool contiguous,
                                           u32 cache, s32 node, u64 *token)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 have_wc = 0, have = 0;
    u64 wb_pool, wc_pool, total_pool, reusable;
    u64 max_pages, alloc_reserved = 0;
    struct nv_rs_sysmem_alloc_note note = { 0 };
    u64 t0 = 0, bulk_from;
    bool timed;
    if (!count || cache > 2)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    if (contiguous && count != 1)
        return NV_RS_STATUS_NOT_SUPPORTED;
    if (page != PAGE_SIZE) {
        /* When gsp_vmm_ipc=1, accept non-contiguous 64 KiB / 2 MiB VMM sysmem granules. */
        if (!nv_rs_gsp_vmm_ipc() || (page != (64ULL << 10) && page != (2ULL << 20)))
            return NV_RS_STATUS_NOT_SUPPORTED;
    }
    {
        /* Saturating: the driver-owned total can exceed the RAM/2 budget (pinned pages leave
         * it, the budget is recomputed), and the old unsigned difference then wrapped and let
         * any request through. */
        u64 max = nv_rs_rmapi_memory_max_pages();
        u64 driver = nv_rs_rmapi_alloc_total > nv_rs_rmapi_user_pinned_total
                         ? nv_rs_rmapi_alloc_total - nv_rs_rmapi_user_pinned_total
                         : 0;
        if (driver >= max || count > max - driver)
            return NV_RS_STATUS_NO_MEMORY;
    }
    /* Driver pages held after this call: WC allocations can reuse both WC and WB pools,
     * while WB/UC allocations reuse only the WB pool and trim WC pages under pressure.
     * Atomically reserve the net new pages under nv_rs_pin_budget_lock before allocation
     * so concurrent pin_mode=1 callers and ordinary allocations share one strict ceiling. */
    max_pages = nv_rs_rmapi_total_max_pages();
    if (count > max_pages)
        return NV_RS_STATUS_NO_MEMORY;
    {
        bool want_numa = (node >= 0 && node < MAX_NUMNODES && node_online(node));
        wb_pool = READ_ONCE(nv_rs_sysmem_pool_pages);
        wc_pool = READ_ONCE(nv_rs_sysmem_wc_pool_pages);
        total_pool = wb_pool + wc_pool;
        /* F6: want_numa skips the NUMA-unaware pools, so treat the whole pool as non-reusable. */
        reusable = want_numa ? 0 : ((cache == 2) ? total_pool : wb_pool);
        if (!nv_rs_pin_budget_try_reserve_alloc(count, reusable, max_pages, &alloc_reserved)) {
            if (total_pool > 0 && READ_ONCE(system_memory_pool_retain_mb) >= 0) {
                u64 keep = want_numa ? 0 : ((cache == 2) ? count : min_t(u64, wb_pool, count));
                nv_rs_rmapi_trim_page_pools_ordered((unsigned long)keep, want_numa || cache != 2);
                wb_pool = READ_ONCE(nv_rs_sysmem_pool_pages);
                wc_pool = READ_ONCE(nv_rs_sysmem_wc_pool_pages);
                total_pool = wb_pool + wc_pool;
                reusable = want_numa ? 0 : ((cache == 2) ? total_pool : wb_pool);
                if (!nv_rs_pin_budget_try_reserve_alloc(count, reusable, max_pages,
                                                        &alloc_reserved))
                    return NV_RS_STATUS_NO_MEMORY;
            } else {
                return NV_RS_STATUS_NO_MEMORY;
            }
        }
        alloc = kvzalloc(struct_size(alloc, pages, count), GFP_KERNEL);
        if (!alloc) {
            if (alloc_reserved)
                nv_rs_prepin_unreserve(alloc_reserved);
            return NV_RS_STATUS_NO_MEMORY;
        }
        timed = nv_rs_gsp_debug_enabled();
        /* sysmem_large_pte=2: whole 512-page slots from order-9 blocks first; the tail, and
         * everything after a block that was not available, takes the order-0 path below. */
        u32 chunk_mode = (nv_rs_sysmem_large_pte() == 2 ||
                          (nv_rs_gsp_vmm_ipc() && (want_numa || page == (2ULL << 20))))
                         ? 2U : 0U;
        if (nv_rs_sysmem_chunk_eligible(chunk_mode, cache, contiguous, count)) {
            bool chunk_budget_ok = true;
            /* Chunking allocates fresh order-9 blocks without popping the order-0 pool, so
             * atomically top up the reservation to all `count` pages before carving chunks. */
            if (alloc_reserved < count) {
                u64 extra = count - alloc_reserved;
                if (nv_rs_prepin_reserve(extra, max_pages))
                    alloc_reserved = count;
                else
                    chunk_budget_ok = false;
            }
            if (chunk_budget_ok) {
                u64 total_reserved = nv_rs_pin_budget_reserved();
                u64 other_reserved =
                    total_reserved >= alloc_reserved ? total_reserved - alloc_reserved : 0;
                chunk_budget_ok = nv_rs_sysmem_chunk_budget_ok(
                    nv_rs_rmapi_alloc_total + other_reserved, nv_rs_sysmem_pool_total_pages(),
                    count, max_pages);
            }
            if (chunk_budget_ok) {
                bool chunk_failed;

                if (timed)
                    t0 = ktime_get_ns();
                if (want_numa)
                    have = nv_rs_sysmem_chunk_fill_node(alloc->pages, count, node, &chunk_failed);
                else
                    have = nv_rs_sysmem_chunk_fill(alloc->pages, count, &chunk_failed);
                if (timed)
                    note.chunk_ns = ktime_get_ns() - t0;
                note.blocks = have / NV_RS_SYSMEM_CHUNK_PAGES;
                /* The record's counters move once the record is made (below). */
                if (have)
                    alloc->chunked = true;
                if (chunk_failed) {
                    note.chunk_flags |= 1;
                    atomic64_inc(&nv_rs_spc[NV_RS_SPC_CHUNK_FAILS]);
                }
            } else {
                note.chunk_flags |= 2;
                atomic64_inc(&nv_rs_spc[NV_RS_SPC_CHUNK_BUDGET]);
            }
        }
        if (timed) {
            note.pool_pages = have;
            t0 = ktime_get_ns();
        }
        /* Skip the NUMA-unaware global order-0 pool when a specific NUMA node was requested.
         * Popped pool pages transfer atomically from pooled -> reserved inside the pool lock. */
        if (!want_numa) {
            u64 popped = 0;
            if (cache == 2) {
                have_wc = nv_rs_sysmem_wc_pool_pop_batch(alloc->pages, count,
                                                         timed ? &note.clear_ns : NULL);
                have = have_wc;
                popped += have_wc;
            }
            if (have < count) {
                u64 wb_popped = nv_rs_sysmem_pool_pop_batch(&alloc->pages[have], count - have,
                                                            timed ? &note.clear_ns : NULL);
                have += wb_popped;
                popped += wb_popped;
            }
            alloc_reserved += popped;
            if (alloc_reserved > count) {
                nv_rs_prepin_unreserve(alloc_reserved - count);
                alloc_reserved = count;
            }
        }
        /* If a concurrent client-close trim shrank the pool before our pop, atomically reserve
         * the remaining pages before allocating fresh OS pages so ceiling is never exceeded. */
        if (alloc_reserved < count) {
            u64 deficit = count - alloc_reserved;
            if (!nv_rs_prepin_reserve(deficit, max_pages)) {
                if (have_wc) {
                    u64 kept_wc = nv_rs_rmapi_restore_pages_wb(alloc->pages, have_wc);
                    if (kept_wc)
                        nv_rs_rmapi_release_page_array(alloc->pages, kept_wc);
                }
                if (have > have_wc) {
                    if (alloc->chunked && !have_wc)
                        nv_rs_sysmem_chunk_release(alloc->pages, have);
                    else
                        nv_rs_rmapi_release_page_array(&alloc->pages[have_wc], have - have_wc);
                }
                kvfree(alloc);
                if (alloc_reserved)
                    nv_rs_prepin_unreserve(alloc_reserved);
                return NV_RS_STATUS_NO_MEMORY;
            }
            alloc_reserved = count;
        }
    }
    if (timed) {
        u64 t1 = ktime_get_ns();

        note.pool_ns = t1 - t0;
        note.pool_pages = have - note.pool_pages;
        t0 = t1;
    }
    bulk_from = have;
    while (have < count) {
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 13, 0)
        unsigned long want = (unsigned long)min_t(u64, count - have, 65536ULL);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 14, 0)
        unsigned long got = (node >= 0 && node < MAX_NUMNODES && node_online(node))
            ? alloc_pages_bulk_node(GFP_KERNEL | __GFP_ZERO, node, want,
                                    &alloc->pages[have])
            : alloc_pages_bulk(GFP_KERNEL | __GFP_ZERO, want,
                               &alloc->pages[have]);
#else
        unsigned long got = (node >= 0 && node < MAX_NUMNODES && node_online(node))
            ? alloc_pages_bulk_array_node(GFP_KERNEL | __GFP_ZERO, node, want,
                                          &alloc->pages[have])
            : alloc_pages_bulk_array(GFP_KERNEL | __GFP_ZERO, want,
                                     &alloc->pages[have]);
#endif
        if (got > 0) {
            have += got;
            continue;
        }
#endif
        alloc->pages[have] = (node >= 0 && node < MAX_NUMNODES && node_online(node))
            ? alloc_pages_node(node, GFP_KERNEL | __GFP_ZERO, 0)
            : alloc_page(GFP_KERNEL | __GFP_ZERO);
        if (!alloc->pages[have]) {
            if (have_wc) {
                u64 kept_wc = nv_rs_rmapi_restore_pages_wb(alloc->pages, have_wc);
                if (kept_wc)
                    nv_rs_rmapi_release_page_array(alloc->pages, kept_wc);
            }
            if (have > have_wc) {
                if (alloc->chunked && !have_wc)
                    nv_rs_sysmem_chunk_release(alloc->pages, have);
                else
                    nv_rs_rmapi_release_page_array(&alloc->pages[have_wc], have - have_wc);
            }
            kvfree(alloc);
            if (alloc_reserved)
                nv_rs_prepin_unreserve(alloc_reserved);
            return NV_RS_STATUS_NO_MEMORY;
        }
        have++;
    }
    if (timed) {
        note.bulk_ns = have > bulk_from ? ktime_get_ns() - t0 : 0;
        note.bulk_pages = have - bulk_from;
    }
    alloc->token = ++nv_rs_rmapi_alloc_token;
    alloc->count = count;
    alloc->cache = cache;
    alloc->effective_cache = 0;
    if (cache == 2) {
        if (have_wc == count) {
            alloc->effective_cache = 2;
        } else {
            u64 tail = count - have_wc;
            u64 tail_usable = tail;
            if (nv_rs_rmapi_set_pages_cache(&alloc->pages[have_wc], tail, 2, &tail_usable) == 0) {
                alloc->effective_cache = 2;
            } else {
                u64 kept_wc = have_wc ? nv_rs_rmapi_restore_pages_wb(alloc->pages, have_wc) : 0;
                if (kept_wc != have_wc || tail_usable != tail) {
                    /* Some pages could not be returned to write-back and were leaked: fail. */
                    if (kept_wc)
                        nv_rs_rmapi_release_page_array(alloc->pages, kept_wc);
                    if (tail_usable)
                        nv_rs_rmapi_release_page_array(&alloc->pages[have_wc], tail_usable);
                    kvfree(alloc);
                    if (alloc_reserved)
                        nv_rs_prepin_unreserve(alloc_reserved);
                    return NV_RS_STATUS_NO_MEMORY;
                }
            }
        }
    } else if (cache == 1) {
        u64 usable = count;
        if (nv_rs_rmapi_set_pages_cache(alloc->pages, count, 1, &usable) == 0) {
            alloc->effective_cache = 1;
        } else if (usable != count) {
            /* Some pages could not be returned to write-back and were leaked: fail. */
            nv_rs_rmapi_release_page_array(alloc->pages, usable);
            kvfree(alloc);
            if (alloc_reserved)
                nv_rs_prepin_unreserve(alloc_reserved);
            return NV_RS_STATUS_NO_MEMORY;
        }
    }
    INIT_HLIST_NODE(&alloc->hnode);
    alloc->users = 1;
    alloc->rm_freed = false;
    nv_rs_rmapi_alloc_total += count;
    nv_rs_pin_budget_commit(alloc_reserved);
    nv_rs_rmapi_alloc_insert(alloc);
    *token = alloc->token;
    /* All three hang on the flag of a record that was made. A request that failed after its
     * blocks moves none of them, so chunk_record_pages >= 512 * chunks holds exactly; a record
     * made without the flag (its pages would go to the order-0 pool) moves none either, so a
     * sysmem_large_pte=2 load that takes blocks shows chunks > 0 only with the flag set. */
    if (alloc->chunked) {
        atomic64_inc(&nv_rs_spc[NV_RS_SPC_CHUNK_RECORDS]);
        atomic64_add((s64)note.blocks, &nv_rs_spc[NV_RS_SPC_CHUNKS]);
        atomic64_add((s64)count, &nv_rs_spc[NV_RS_SPC_CHUNK_RECORD_PAGES]);
    }
    if (timed)
        nv_rs_sysmem_alloc_report(alloc, contiguous, have_wc, &note);
    return 0;
}

u32 nv_rs_rmapi_os_alloc_pages(u64 count, u64 page, bool contiguous, u32 cache, u64 *token)
{
    return nv_rs_rmapi_os_alloc_pages_impl(count, page, contiguous, cache, -1, token);
}

u32 nv_rs_rmapi_os_alloc_pages_node(u64 count, u64 page, bool contiguous, u32 cache,
                                    s32 node, u64 *token)
{
    return nv_rs_rmapi_os_alloc_pages_impl(count, page, contiguous, cache, node, token);
}

/* nv_free_pages: drops the RM object's hold on the pages. Active pins (CPU mapping
 * contexts, UVM external mappings, dup_memory handles, channel USERD pins) keep the
 * record hashed and its pages alive until the last reference drops. */
void nv_rs_rmapi_os_free_pages(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->rm_freed)
        return;
    alloc->rm_freed = true;
    nv_rs_rmapi_alloc_put(alloc);
}

/* Retains one extra reference on `token` under nv_rs_rmapi_lock (UVM external map,
 * dup_memory handle, duped GSP sysmem object, or channel USERD pin). */
bool nv_rs_rmapi_os_retain_pages(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc)
        return false;
    alloc->users++;
    return true;
}

/* Drops one reference previously acquired with nv_rs_rmapi_os_retain_pages(). */
void nv_rs_rmapi_os_release_pages(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc)
        return;
    nv_rs_rmapi_alloc_put(alloc);
}

/* Returns the 4 KiB page count of the OS sysmem allocation for `token`, or 0 if absent. */
u64 nv_rs_rmapi_os_alloc_pages_count(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    return alloc ? alloc->count : 0;
}

/* nv_alloc_kernel_mapping of the whole allocation: the page's own address for one page,
 * vmap for more (with PAT-matching pgprot for WC/UC allocations). */
u32 nv_rs_rmapi_os_kernel_map(u64 token, u64 size)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || size > alloc->count << PAGE_SHIFT)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    if (alloc->kernel)
        return 0;
    alloc->kernel = alloc->count == 1
                        ? page_address(alloc->pages[0])
                        : vmap(alloc->pages, alloc->count, VM_MAP,
                               nv_rs_rmapi_cache_pgprot(PAGE_KERNEL, alloc->effective_cache));
    return alloc->kernel ? 0 : NV_RS_STATUS_NO_MEMORY;
}

void nv_rs_rmapi_os_kernel_unmap(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (alloc)
        nv_rs_rmapi_alloc_unmap(alloc);
}

static bool gsp_debug;
module_param(gsp_debug, bool, 0644);
MODULE_PARM_DESC(gsp_debug, "Enable verbose GSP bringup/channel diagnostic logs (default: off)");
bool nv_rs_gsp_debug_enabled(void);
bool nv_rs_gsp_debug_enabled(void)
{
    return READ_ONCE(gsp_debug);
}

/* Off (default): VA spaces reach GSP-RM without NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING,
 * so a GPU fault in them is non-replayable and GSP-RM RCs the channel (Xid 31) instead of
 * stalling in a replayable fault buffer that this driver does not service on GSP GPUs. */
static bool gsp_vas_replay;
module_param(gsp_vas_replay, bool, 0444);
MODULE_PARM_DESC(gsp_vas_replay,
                 "Forward ENABLE_PAGE_FAULTING of VA spaces to GSP-RM (replayable GPU faults; "
                 "nothing services them on GSP GPUs yet, so a bad access hangs; default: off)");

bool nv_rs_gsp_vas_replay(void);
bool nv_rs_gsp_vas_replay(void)
{
    return gsp_vas_replay;
}

/* Off (default): nothing below runs. On: the replayable MMU fault buffer of a GA100 GSP-RM GPU
 * is registered with GSP-RM when the first VA space asks for page faulting, polled by a work
 * item (uvm_node.c), fatal faults are cancelled on their uTLB, and VA spaces then reach GSP-RM
 * with ENABLE_PAGE_FAULTING, which overrides gsp_vas_replay=0 for that GPU (gsp_fault.rs). */
static bool gsp_replayable_faults;
module_param(gsp_replayable_faults, bool, 0444);
MODULE_PARM_DESC(gsp_replayable_faults,
                 "Own and service the replayable MMU fault buffer of GA100 GSP-RM GPUs "
                 "(fatal faults cancelled per uTLB); VA spaces keep ENABLE_PAGE_FAULTING "
                 "while it is registered (default: off)");

bool nv_rs_gsp_replayable_faults(void);
bool nv_rs_gsp_replayable_faults(void)
{
    return gsp_replayable_faults;
}

/* With gsp_replayable_faults: when no RC_TRIGGERED names the channel within 100 ms of a cancel,
 * send the raw fault packet with NV2080_CTRL_CMD_GPU_REPORT_NON_REPLAYABLE_FAULT so GSP-RM RCs
 * the channel it belongs to. */
static bool gsp_replay_report_fatal;
module_param(gsp_replay_report_fatal, bool, 0444);
MODULE_PARM_DESC(gsp_replay_report_fatal,
                 "With gsp_replayable_faults: report a cancelled fatal replayable fault to "
                 "GSP-RM (0x20800177) when no RC follows within 100 ms (default: off)");

bool nv_rs_gsp_replay_report_fatal(void);
bool nv_rs_gsp_replay_report_fatal(void)
{
    return gsp_replay_report_fatal;
}

/* With gsp_replayable_faults: register form of the per-uTLB REPLAY_CANCEL_TARGETED
 * (gsp_replayable.rs CancelForm). No stock driver writes a register cancel on a bare-metal GSP
 * client: CPU-RM binds kgmmuFaultCancelTargeted only for a vGPU guest.
 *   0: ALL_PDB set, no page directory staged: the word kgmmuFaultCancelIssueInvalidate_GP100
 *      builds, and the ALL_PDB form of nvidia_rs's GV100 cancel (default).
 *   1: ALL_PDB clear with page directory 0 in VID_MEM: what a vGPU guest's CPU-RM writes
 *      (kgmmuFaultCancelTargeted_VF, kgmmuCommitTlbInvalidate_TU102 under IS_VIRTUAL).
 *   2: ALL_PDB clear with the faulting space's page directory (no stock precedent).
 * Other values act as 0. */
static uint gsp_replay_cancel_form;
module_param(gsp_replay_cancel_form, uint, 0444);
MODULE_PARM_DESC(gsp_replay_cancel_form,
                 "With gsp_replayable_faults: register form of the targeted cancel: 0 = ALL_PDB "
                 "(kgmmuFaultCancelIssueInvalidate_GP100's word), 1 = page directory 0 in VID_MEM "
                 "(a vGPU guest's word), 2 = the faulting space's page directory (default: 0)");

u32 nv_rs_gsp_replay_cancel_form(void);
u32 nv_rs_gsp_replay_cancel_form(void)
{
    return gsp_replay_cancel_form;
}

static bool lazy_gsp_mem_reg = true;
module_param(lazy_gsp_mem_reg, bool, 0444);
MODULE_PARM_DESC(lazy_gsp_mem_reg,
                 "Defer GSP-RM memory registration for 0x40/0x3e/0x71 until GSP references it (default: on)");
bool nv_rs_lazy_gsp_mem_reg(void);
bool nv_rs_lazy_gsp_mem_reg(void)
{
    return lazy_gsp_mem_reg;
}

static bool l2_sysmem_evict = true;
module_param(l2_sysmem_evict, bool, 0444);
MODULE_PARM_DESC(l2_sysmem_evict,
                 "Issue hardware sysmembar + L2 flush/invalidate before freeing GPU-cacheable sysmem (default: on)");
bool nv_rs_l2_sysmem_evict_enabled(void);
bool nv_rs_l2_sysmem_evict_enabled(void)
{
    return READ_ONCE(l2_sysmem_evict);
}

static bool mc_service_nonstall_drain;
module_param(mc_service_nonstall_drain, bool, 0444);
MODULE_PARM_DESC(mc_service_nonstall_drain,
                 "Drain CPU-owned non-stall interrupt leaves in process context during 0x20801702 (default: off)");
bool nv_rs_mc_service_nonstall_drain_enabled(void);
bool nv_rs_mc_service_nonstall_drain_enabled(void)
{
    return READ_ONCE(mc_service_nonstall_drain);
}

static bool uvm_destroy_tlb_flush = true;
module_param(uvm_destroy_tlb_flush, bool, 0444);
MODULE_PARM_DESC(uvm_destroy_tlb_flush,
                 "Invalidate GPU MMU TLB when destroying a non-golden UVM VA space with live PTEs (default: on; forced active when l2_sysmem_evict=1)");
bool nv_rs_uvm_destroy_tlb_flush_enabled(void);
bool nv_rs_uvm_destroy_tlb_flush_enabled(void)
{
    return READ_ONCE(uvm_destroy_tlb_flush);
}

/* Default-on: place channel instanceMem/ramfcMem/fallback userdMem/mthdbufMem and TSG
 * faultMthdBuf in a per-GPU VRAM slab mapped WC over physical-mode BAR1 (chan_vram_pool.rs).
 * Read-only at runtime so no slab can exist while disabled. */
static bool chan_mem_vidmem = true;
module_param(chan_mem_vidmem, bool, 0444);
MODULE_PARM_DESC(chan_mem_vidmem,
                 "Place channel and TSG backing buffers in a per-GPU VRAM slab on GSP-RM GPUs "
                 "with physical-mode BAR1, falling back to sysmem (default: on)");

bool nv_rs_chan_mem_vidmem(void);
bool nv_rs_chan_mem_vidmem(void)
{
    return chan_mem_vidmem;
}

void *nv_rs_chan_vram_ioremap(u64 phys, u64 size);
void *nv_rs_chan_vram_ioremap(u64 phys, u64 size)
{
    if (!phys || !size || size > SZ_256M || (phys & 0xfffULL))
        return NULL;
    return (void __force *)ioremap_wc((resource_size_t)phys, (unsigned long)size);
}

void nv_rs_chan_vram_iounmap(void *io);
void nv_rs_chan_vram_iounmap(void *io)
{
    if (io)
        iounmap((void __iomem *)io);
}

/* Zeroes a VRAM channel/TSG slab slot via 64-bit WC BAR1 writes, then drains the WC buffers
 * and issues a single non-posted readback on the same BAR1 path so all zeros have landed in
 * VRAM before the physical address is handed to GSP-RM. */
void nv_rs_chan_vram_io_zero(void *io, u64 offset, u64 size);
void nv_rs_chan_vram_io_zero(void *io, u64 offset, u64 size)
{
    u8 __iomem *base;
    u64 off;
    if (!io || !size || (offset & 7ULL) || (size & 7ULL))
        return;
    base = (u8 __iomem *)io + offset;
    for (off = 0; off < size; off += sizeof(u64))
        writeq(0ULL, base + off);
    mb();
    (void)readq(base);
}

u64 nv_rs_chan_vram_io_read64(void *io, u64 offset);
u64 nv_rs_chan_vram_io_read64(void *io, u64 offset)
{
    if (!io || (offset & 7ULL))
        return 0;
    return readq((u8 __iomem *)io + offset);
}

void nv_rs_chan_vram_io_write64(void *io, u64 offset, u64 val);
void nv_rs_chan_vram_io_write64(void *io, u64 offset, u64 val)
{
    if (!io || (offset & 7ULL))
        return;
    writeq(val, (u8 __iomem *)io + offset);
}

/* Drains WC buffers and completes a non-posted BAR1 readback so prior stores into a channel
 * instance block (e.g. SC_PDB[0] sync in gsp_promote_channel_ctx) are visible to the GPU
 * before TLB invalidation and GPU_PROMOTE_CTX. */
void nv_rs_chan_vram_io_flush(void *io, u64 offset);
void nv_rs_chan_vram_io_flush(void *io, u64 offset)
{
    if (!io || (offset & 7ULL))
        return;
    mb();
    (void)readq((u8 __iomem *)io + offset);
}

static bool gsp_ctrl_cache = true;
module_param(gsp_ctrl_cache, bool, 0444);
MODULE_PARM_DESC(gsp_ctrl_cache,
                 "Cache immutable per-GPU read-only GSP RM control replies (default: on)");

bool nv_rs_gsp_ctrl_cache_enabled(void);
bool nv_rs_gsp_ctrl_cache_enabled(void)
{
    return gsp_ctrl_cache;
}

static bool cpu_rm_fast_ctrl = true;
module_param(cpu_rm_fast_ctrl, bool, 0444);
MODULE_PARM_DESC(cpu_rm_fast_ctrl,
                 "Serve 0xc36f_0108 (workSubmitToken) and 0x906f_0101 (classEngineID) in CPU-RM without GSP RPCs (default: on)");

bool nv_rs_cpu_rm_fast_ctrl_enabled(void);
bool nv_rs_cpu_rm_fast_ctrl_enabled(void)
{
    return cpu_rm_fast_ctrl;
}

/* NV2080_CTRL_CMD_GPU_SET_COMPUTE_POLICY_CONFIG (0x20800194) in CPU-RM, as stock runs it:
 * administrators only, type TIMESLICE with DEFAULT/SHORT/MEDIUM/LONG (0-3), the value kept per
 * GPU and answered by GET (0x20800195), which CUDA reads for its channel-group timeslices
 * (nvidia-smi compute-policy --set-timeslice). Off: SET goes to GSP-RM and GET answers
 * DEFAULT, as before. */
static bool compute_policy_local = false;
module_param(compute_policy_local, bool, 0444);
MODULE_PARM_DESC(compute_policy_local,
                 "Keep the GPU timeslice compute policy (0x20800194 SET, 0x20800195 GET) "
                 "in CPU-RM, per GPU, as stock does, so CUDA reads what nvidia-smi "
                 "compute-policy set (default: off)");

bool nv_rs_compute_policy_local_enabled(void);
bool nv_rs_compute_policy_local_enabled(void)
{
    return compute_policy_local;
}

/* The event wake mirror is rebuilt under nv_rs_rmapi_lock after every RM alloc, free and OS
 * event call (rmapi_node.rs sync_active_event_mirror), and each rebuild looks up the source of
 * every registered event in the object routes with one table scan per event: events times
 * tracked objects, both of which grow with the number of processes. On: each mirror position
 * remembers the slot its source was found in (or that it had no route) and the rebuild checks
 * that slot first, so a rebuild after which nothing moved reads one slot per event. The mirror
 * it writes is the same. Off: one table scan per event, as before. */
static bool event_mirror_hint = false;
module_param(event_mirror_hint, bool, 0444);
MODULE_PARM_DESC(event_mirror_hint,
                 "Rebuild the event wake mirror from remembered object-route slots instead "
                 "of one route table scan per event (default: off)");

bool nv_rs_event_mirror_hint_enabled(void);
bool nv_rs_event_mirror_hint_enabled(void)
{
    return event_mirror_hint;
}

/* Zero used VRAM before it is handed out again, the same process included, and at GSP
 * session end (rmapi_node.rs fb_alloc_handout / fb_session_end_begin); stock scrubs every
 * free with the copy engine. Off only to attribute cost in A/B runs: freed VRAM then reaches
 * the next owner as it was left. */
static bool vram_scrub = true;
module_param(vram_scrub, bool, 0444);
MODULE_PARM_DESC(vram_scrub,
                 "Zero freed VRAM before it is handed out again and at GSP session teardown "
                 "(default: on; off exposes freed data, for A/B cost attribution only)");

bool nv_rs_vram_scrub(void);
bool nv_rs_vram_scrub(void)
{
    return vram_scrub;
}

/* Placement control of the optimization wave (plan section 1 note 6), default 0. 1: the kernel
 * self-zeroing FB chunks (UVM page-table pool, channel slab, CE scrubber self-test chunks) are
 * carved from the top of FB down, and at uvm_pt_vidmem=0 a page-table pool chunk is still
 * reserved, mapped and retired as a pool's would be, with no page table in it (the placebo), so
 * FB placement is the same in uvm_pt_vidmem=0 and non-zero arms. Only on a GPU it suits
 * (rmapi_node.rs fb_carve_refusal: a copy-engine scrubber, so GA100 with vram_scrub_ce, that has
 * not failed in the GPU's session, and an FB region inside BAR1); elsewhere it is ignored with
 * one log line per reason. Other values: 0. */
static unsigned int fb_carve_top_down;
module_param(fb_carve_top_down, uint, 0444);
MODULE_PARM_DESC(fb_carve_top_down,
                 "1=carve kernel FB chunks (UVM page-table pool, channel slab, scrubber self-test) "
                 "top down, with a placebo page-table pool chunk at uvm_pt_vidmem=0; GA100 with "
                 "the copy-engine scrubber up and FB inside BAR1 only (default 0)");

bool nv_rs_fb_carve_top_down(void);
bool nv_rs_fb_carve_top_down(void)
{
    return fb_carve_top_down == 1U;
}

/* fb_carve_top_down=1 on a GPU it does not suit (the first refusal of the load for this why):
 * that GPU's later kernel FB chunks go bottom up and it gets no placebo. why: rmapi_node.rs
 * carve_refusal; 3 (its copy-engine scrubber is down) can come after the scrubber's own chunks
 * went top down, so the unload walk of that session may still reach the top of FB: such a load
 * does not count as a carve arm. */
void nv_rs_fb_carve_top_down_refused(u32 gpu_id, u32 why, u64 region_end, u64 bar1_size);
void nv_rs_fb_carve_top_down_refused(u32 gpu_id, u32 why, u64 region_end, u64 bar1_size)
{
    if (why == 3U) {
        pr_warn("nvidia_rs: fb_carve_top_down=1 ignored on gpu=0x%08x: its copy-engine "
                "scrubber failed or was retired in this GPU session (FB region end 0x%llx, "
                "BAR1 size 0x%llx); later kernel FB chunks go bottom up, no placebo; chunks it "
                "carved top down before can keep the unload walk at the top of FB (not a valid "
                "carve-arm load)\n",
                gpu_id, (unsigned long long)region_end, (unsigned long long)bar1_size);
        return;
    }
    pr_warn("nvidia_rs: fb_carve_top_down=1 ignored on gpu=0x%08x: %s (FB region end 0x%llx, "
            "BAR1 size 0x%llx); its kernel FB chunks stay bottom up, no placebo\n",
            gpu_id,
            why == 1U ? "no copy-engine scrubber the carve covers (GA100's, with "
                        "vram_scrub_ce) keeps the memory below the top CLEAN for the unload "
                        "walk"
                      : "the top of FB lies outside BAR1",
            (unsigned long long)region_end, (unsigned long long)bar1_size);
}

/* The v1 owner rule, opt-in only (rmapi_node.rs fb_scrub_handout; gsp_route.rs
 * GspFbAllocator::set_owner_reuse): VRAM a process freed keeps its owner, and that process
 * gets it back without a scrub. Unsafe: stock zeroes every free whoever allocates next, and
 * libcuda reuses its freed USERD/GPFIFO block expecting zeros. Read once at node init. */
static bool vram_scrub_unsafe_owner_reuse;
module_param(vram_scrub_unsafe_owner_reuse, bool, 0444);
MODULE_PARM_DESC(vram_scrub_unsafe_owner_reuse,
                 "Hand a process VRAM it freed itself back without zeroing it, the v1 rule "
                 "(default: off; unsafe, it exposes stale bytes of the same process: A/B "
                 "comparison only)");

bool nv_rs_vram_scrub_unsafe_owner_reuse(void);
bool nv_rs_vram_scrub_unsafe_owner_reuse(void)
{
    return vram_scrub_unsafe_owner_reuse;
}

/* Background scrub-on-free and the seed sweep at session start (rmapi_node.rs
 * vram_scrub_bg.rs): freed VRAM is zeroed by the copy-engine lanes behind the scenes, so
 * hand-outs normally take memory that is already zero. Needs a ready copy-engine lane;
 * BAR1-only sessions scrub at hand-out. Off: every hand-out of used memory scrubs
 * synchronously (A/B comparison). */
static bool vram_scrub_bg = true;
module_param(vram_scrub_bg, bool, 0444);
MODULE_PARM_DESC(vram_scrub_bg,
                 "Zero freed VRAM and the session's initial VRAM in the background on the "
                 "copy-engine scrubber lanes, so allocations normally get zeroed memory without "
                 "waiting (default: on; needs vram_scrub_ce)");

/* Lanes the background may use while hand-outs still find zeroed memory (the highest-numbered
 * ready lanes; the lowest stays free for hand-outs); after a hand-out misses it, every lane. */
static unsigned int vram_scrub_bg_lanes = 2;
module_param(vram_scrub_bg_lanes, uint, 0444);
MODULE_PARM_DESC(vram_scrub_bg_lanes,
                 "Copy-engine scrubber lanes the background scrubber uses while allocations find "
                 "zeroed memory, 1-8; all lanes after an allocation found none (default: 2)");

/* How long the all-lane window that an allocation's miss opens is held (vram_scrub_bg.rs
 * fb_bg_window; ce_scrub_channel.rs bg_window_ends). 0 keeps the rule above: the window ends
 * once enough zeroed VRAM is back. Otherwise it ends once no unzeroed free VRAM is left, or
 * once no allocation has missed for this many ms and enough zeroed VRAM is back. */
static unsigned int vram_scrub_bg_hold_ms;
module_param(vram_scrub_bg_hold_ms, uint, 0444);
MODULE_PARM_DESC(vram_scrub_bg_hold_ms,
                 "After an allocation found no zeroed VRAM, keep every copy-engine scrubber lane "
                 "on background work until no unzeroed free VRAM is left, or until no allocation "
                 "has missed for this many ms and enough zeroed VRAM is back, at most 10000 "
                 "(default: 0, end as soon as enough zeroed VRAM is back)");

bool nv_rs_vram_scrub_bg(void);
bool nv_rs_vram_scrub_bg(void)
{
    return vram_scrub_bg;
}

u32 nv_rs_vram_scrub_bg_lanes(void);
u32 nv_rs_vram_scrub_bg_lanes(void)
{
    return clamp_t(unsigned int, vram_scrub_bg_lanes, 1U, 8U);
}

u32 nv_rs_vram_scrub_bg_hold_ms(void);
u32 nv_rs_vram_scrub_bg_hold_ms(void)
{
    return vram_scrub_bg_hold_ms;
}

/* The seed sweep of a session (all of its VRAM is unzeroed at start) runs on every ready lane
 * until a background pass has claimed all of the unzeroed free VRAM, frees since the session
 * start included, instead of on the vram_scrub_bg_lanes highest ones (vram_scrub_bg.rs
 * fb_bg_lanes, fb_bg_note_seed_claimed). Shortens the sweep every new session pays
 * (runtime_engines=0 starts one at each first open). */
static bool vram_scrub_bg_seed_all;
module_param(vram_scrub_bg_seed_all, bool, 0444);
MODULE_PARM_DESC(vram_scrub_bg_seed_all,
                 "Zero a session's initial VRAM on every copy-engine scrubber lane until all of "
                 "it has been claimed for zeroing, instead of on vram_scrub_bg_lanes of them "
                 "(default: off)");

bool nv_rs_vram_scrub_bg_seed_all(void);
bool nv_rs_vram_scrub_bg_seed_all(void)
{
    return vram_scrub_bg_seed_all;
}

/* Where the background VRAM scrubber's passes run (rmapi_fb_bg_cpu.h). -2: system_unbound_wq,
 * as in every build before this parameter. -1 (default), hybrid parts only: when the
 * lowest cpufreq cpuinfo.max_freq of the online CPUs is at most 85 % of the highest (the E-cores
 * of a 13900K), the module's per-CPU workqueue nv_rs_fb_bg on CPUs of the lowest max_freq class,
 * scrub slot s on the class's CPU s % count, so the passes stay off the faster cores the
 * processes that launch GPU work run on; otherwise as -2. N >= 0: nv_rs_fb_bg on CPU N while it
 * is online, otherwise as -2. The class is found and logged once, at node init
 * (nv_rs_fb_bg_cpu_init); -2 logs nothing and allocates no workqueue, and with vram_scrub_bg=0
 * the other values only say that no pass runs. -1 is the default for hybrid CPU hosts
 * (rmapi_fb_bg_cpu.h); on a part with one max_freq or no cpufreq (EPYC, an ESXi guest) it finds
 * no class, allocates no workqueue and makes the -2 calls, with one init line. */
static int vram_scrub_bg_cpu = NV_RS_FB_BG_CPU_AUTO;
module_param(vram_scrub_bg_cpu, int, 0444);
MODULE_PARM_DESC(vram_scrub_bg_cpu,
                 "Where background VRAM scrub passes run: -2 system_unbound_wq; -1 auto "
                 "(default), hybrid parts only: on CPUs of the lowest cpufreq max frequency when "
                 "it is at most 85% of the highest (E-cores), else as -2; N, on CPU N while it is "
                 "online, else as -2");

/* Counters that say where VRAM scrub time goes (plan item 4.2), printed on the session's
 * vram_scrub and vram_scrub_bg lines (nv_rs_fb_scrub_report): hand-out, free, session-tag and
 * reap time, the time RM and UVM ioctls waited for nv_rs_rmapi_lock, the all-lane windows, the
 * lanes and the work queued ahead of each synchronous scrub, and each lane's busy time and time
 * idle while dirty VRAM waited. Off: none of it is kept, timed or printed. */
static bool vram_scrub_stats;
module_param(vram_scrub_stats, bool, 0444);
MODULE_PARM_DESC(vram_scrub_stats,
                 "Count where VRAM scrubbing time goes (allocations, frees, RM and UVM ioctl "
                 "lock waits, scrubber lane use) and print it with the session's vram_scrub "
                 "lines (default: off)");

bool nv_rs_vram_scrub_stats(void);
bool nv_rs_vram_scrub_stats(void)
{
    return vram_scrub_stats;
}

/* With vram_scrub_stats: the contended acquisitions of nv_rs_rmapi_lock by ioctls and the
 * nanoseconds they waited, since the previous session report of any GPU (one lock for all
 * GPUs): the RM ioctl path's two acquisitions (nv_rs_rmapi_ioctl_lock) and its re-lock after a
 * prescrub (nv_rs_rmapi_ioctl_relock), and the UVM ioctl path's acquisition
 * (nv_rs_rmapi_node_lock_interruptible). The background scrubber's passes and the other paths
 * that take the lock are not counted. Guarded by nv_rs_rmapi_lock. */
static u64 nv_rs_ioctl_lock_waits;
static u64 nv_rs_ioctl_lock_wait_ns;

/* nv_rs_rmapi_lock for an ioctl: mutex_lock_interruptible, and with vram_scrub_stats a trylock
 * first, so that only an acquisition that has to wait is timed. */
static int nv_rs_rmapi_ioctl_lock(void)
{
    u64 t0;
    int rc;

    if (!vram_scrub_stats)
        return mutex_lock_interruptible(&nv_rs_rmapi_lock);
    if (mutex_trylock(&nv_rs_rmapi_lock))
        return 0;
    t0 = ktime_get_ns();
    rc = mutex_lock_interruptible(&nv_rs_rmapi_lock);
    if (!rc) {
        nv_rs_ioctl_lock_wait_ns += ktime_get_ns() - t0;
        nv_rs_ioctl_lock_waits++;
    }
    return rc;
}

/* nv_rs_rmapi_lock again after a prescrub of the RM ioctl path dropped it: mutex_lock (the
 * prescrub's carve is finished under the lock whatever happens), and with vram_scrub_stats a
 * wait is timed as nv_rs_rmapi_ioctl_lock times it. */
static void nv_rs_rmapi_ioctl_relock(void)
{
    u64 t0;

    if (!vram_scrub_stats) {
        mutex_lock(&nv_rs_rmapi_lock);
        return;
    }
    if (mutex_trylock(&nv_rs_rmapi_lock))
        return;
    t0 = ktime_get_ns();
    mutex_lock(&nv_rs_rmapi_lock);
    nv_rs_ioctl_lock_wait_ns += ktime_get_ns() - t0;
    nv_rs_ioctl_lock_waits++;
}

/* Scheduling point between VRAM scrub windows: a multi-GiB CPU scrub would otherwise trip
 * the soft-lockup and RCU stall detectors. Returns true when an interruptible scrub (an
 * allocation, not a teardown) should stop because its task is being killed. */
bool nv_rs_fb_scrub_yield(bool interruptible);
bool nv_rs_fb_scrub_yield(bool interruptible)
{
    cond_resched();
    return interruptible && fatal_signal_pending(current);
}

/* Serializes VRAM scrub windows (rmapi_node.rs fb_bar1_zero) against the fence a GSP session
 * end or a boot over a live session sets (fb_scrub_fence): a prescrub runs its windows
 * without nv_rs_rmapi_lock, and a fence must never land in the middle of one. Order:
 * nv_rs_rmapi_lock -> this -> nv_rs_gsp_rpc_mutex; never taken under the RPC mutex. */
static DEFINE_MUTEX(nv_rs_fb_scrub_window_mutex);

void nv_rs_fb_scrub_window_lock(void);
void nv_rs_fb_scrub_window_lock(void)
{
    mutex_lock(&nv_rs_fb_scrub_window_mutex);
}

void nv_rs_fb_scrub_window_unlock(void);
void nv_rs_fb_scrub_window_unlock(void)
{
    mutex_unlock(&nv_rs_fb_scrub_window_mutex);
}

/* Zeroes a write-combined BAR1 scrub window with 64-bit stores, drains the WC buffers and
 * reads the last quadword back through the same window, which completes only once every
 * store before it has landed. The value read must be zero: all-ones means the device fell
 * off the bus (or the window does not reach VRAM), and the caller then treats the window as
 * not scrubbed. */
u64 nv_rs_fb_scrub_zero(void *io, u64 size);
u64 nv_rs_fb_scrub_zero(void *io, u64 size)
{
    u8 __iomem *base = (u8 __iomem *)io;
    u64 off;
    if (!io || !size || (size & 7ULL))
        return ~0ULL;
    for (off = 0; off < size; off += sizeof(u64))
        writeq(0ULL, base + off);
    mb();
    return readq(base + size - sizeof(u64));
}

/* Once per GSP session end: what the VRAM scrubber did in the session (counter order of
 * rmapi_node.rs `fbs`), so benchmarks can attribute the cost. The first line keeps the v1
 * fields (handout_* counts the synchronous hand-out scrubs); the background scrubber's
 * counters follow on a vram_scrub_bg line. With vram_scrub_stats each line ends with the
 * counters of plan item 4.2 (fbs HANDOUTS on, count 60); without it both lines are what
 * every build before those counters printed. A GB202 copy-engine scrubber session (fbs
 * DOORBELL_T0_DISAMBIG, word 60, count 61) adds t0_disambig to the vram_scrub_bg line,
 * ahead of those counters. Every caller holds nv_rs_rmapi_lock, which guards the three
 * buffers and the ioctl lock-wait counters. The host test
 * the_scrub_report_prints_every_counter_at_its_index (rmapi_node.rs) checks every index, key,
 * buffer size and line length here against fbs: change both together. */
void nv_rs_fb_scrub_report(u32 gpu_id, const u64 *c, u32 count);
void nv_rs_fb_scrub_report(u32 gpu_id, const u64 *c, u32 count)
{
    static const char *const unload[] = { "done", "partial", "failed", "skipped", "disabled",
                                          "carried" };
    /* Room for every value at 20 digits; either line then stays under 1000 characters. */
    static char vs_stats[192], bg_stats[704], t0_stats[40];

    if (!c || count < 32)
        return;
    lockdep_assert_held(&nv_rs_rmapi_lock);
    vs_stats[0] = '\0';
    bg_stats[0] = '\0';
    t0_stats[0] = '\0';
    /* fbs DOORBELL_T0_DISAMBIG: 0 leaves t0_disambig out (GA100, or a GB202 session without
     * the copy-engine scrubber's lanes and hits); n >= 1 prints n - 1. */
    if (count >= 61 && c[60])
        snprintf(t0_stats, sizeof(t0_stats), " t0_disambig=%llu",
                 (unsigned long long)(c[60] - 1));
    if (vram_scrub_stats && count >= 60) {
        snprintf(vs_stats, sizeof(vs_stats),
                 " handouts=%llu handout_ns=%llu tags_ns=%llu reap_ns=%llu frees=%llu "
                 "free_ns=%llu",
                 (unsigned long long)c[32], (unsigned long long)c[33],
                 (unsigned long long)c[36], (unsigned long long)c[37],
                 (unsigned long long)c[34], (unsigned long long)c[35]);
        snprintf(bg_stats, sizeof(bg_stats),
                 " lock_waits=%llu lock_wait_ns=%llu all_lane_windows=%llu all_lane_ns=%llu "
                 "ce_sync_scrubs=%llu ce_sync_lanes=%llu ce_sync_queue_bytes=%llu "
                 "ce_sync_queue_max=%llu "
                 "lane_busy_ns=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu "
                 "lane_idle_dirty_ns=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu",
                 (unsigned long long)nv_rs_ioctl_lock_waits,
                 (unsigned long long)nv_rs_ioctl_lock_wait_ns,
                 (unsigned long long)c[38], (unsigned long long)c[39],
                 (unsigned long long)c[40], (unsigned long long)c[41],
                 (unsigned long long)c[42], (unsigned long long)c[43],
                 (unsigned long long)c[44], (unsigned long long)c[45],
                 (unsigned long long)c[46], (unsigned long long)c[47],
                 (unsigned long long)c[48], (unsigned long long)c[49],
                 (unsigned long long)c[50], (unsigned long long)c[51],
                 (unsigned long long)c[52], (unsigned long long)c[53],
                 (unsigned long long)c[54], (unsigned long long)c[55],
                 (unsigned long long)c[56], (unsigned long long)c[57],
                 (unsigned long long)c[58], (unsigned long long)c[59]);
        nv_rs_ioctl_lock_waits = 0;
        nv_rs_ioctl_lock_wait_ns = 0;
    }
    pr_info("nvidia_rs: vram_scrub gpu=0x%08x unload=%s unload_bytes=%llu unload_ns=%llu "
            "quiesced_clients=%llu quiesce_failures=%llu pool_bytes=%llu debt_hi=0x%llx "
            "handout_scrubs=%llu handout_bytes=%llu prescrubs=%llu prescrub_bytes=%llu "
            "prescrub_aborts=%llu reuse_hits=%llu reuse_bytes=%llu clean_hits=%llu "
            "ce_calls=%llu ce_bytes=%llu bar1_calls=%llu bar1_bytes=%llu scrub_ns=%llu "
            "failures=%llu ce_failures=%llu unscrubbed_bytes=%llu%s\n",
            gpu_id, c[15] < ARRAY_SIZE(unload) ? unload[c[15]] : "unknown",
            (unsigned long long)c[13], (unsigned long long)c[14], (unsigned long long)c[19],
            (unsigned long long)c[20], (unsigned long long)c[21], (unsigned long long)c[22],
            (unsigned long long)c[0], (unsigned long long)c[1], (unsigned long long)c[16],
            (unsigned long long)c[17], (unsigned long long)c[18], (unsigned long long)c[2],
            (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
            (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8],
            (unsigned long long)c[9], (unsigned long long)c[10], (unsigned long long)c[11],
            (unsigned long long)c[12], vs_stats);
    pr_info("nvidia_rs: vram_scrub_bg gpu=0x%08x lanes=%llu lane_fails=%llu bg_rounds=%llu "
            "bg_bytes=%llu bg_ns=%llu waits=%llu wait_ns=%llu sweep_ns=%llu quar_bytes=%llu%s%s\n",
            gpu_id, (unsigned long long)c[30], (unsigned long long)c[31],
            (unsigned long long)c[23], (unsigned long long)c[24], (unsigned long long)c[25],
            (unsigned long long)c[26], (unsigned long long)c[27], (unsigned long long)c[29],
            (unsigned long long)c[28], t0_stats, bg_stats);
}

/* One-off VRAM scrubber notices (event numbers: rmapi_node.rs `fbn`). */
void nv_rs_fb_scrub_notice(u32 event, u32 gpu_id, u64 a, u64 b, u64 c, u64 d);
void nv_rs_fb_scrub_notice(u32 event, u32 gpu_id, u64 a, u64 b, u64 c, u64 d)
{
    static const char *const bar1[] = { "none", "virtual", "physical" };
    const char *mode = d < ARRAY_SIZE(bar1) ? bar1[d] : "unknown";

    switch (event) {
    case 1:
        if (c >= b)
            pr_info("nvidia_rs: vram_scrub gpu=0x%08x region=[0x%llx,0x%llx) bar1=%s "
                    "cpu_reach=0x%llx\n",
                    gpu_id, (unsigned long long)a, (unsigned long long)b, mode,
                    (unsigned long long)c);
        else
            pr_warn("nvidia_rs: vram_scrub gpu=0x%08x region=[0x%llx,0x%llx) bar1=%s "
                    "cpu_reach=0x%llx: VRAM above cpu_reach is zeroed only by the copy-engine "
                    "scrubber; without it, allocations there that need a scrub fail with "
                    "NO_MEMORY\n",
                    gpu_id, (unsigned long long)a, (unsigned long long)b, mode,
                    (unsigned long long)c);
        break;
    case 2:
        pr_warn("nvidia_rs: vram_scrub gpu=0x%08x: no scrubber reaches VRAM [0x%llx,+0x%llx) "
                "(bar1=%s cpu_reach=0x%llx, no copy-engine scrubber): allocations that need "
                "it fail with NO_MEMORY; vram_scrub=0 lifts that and exposes freed VRAM to "
                "other processes\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b, mode,
                (unsigned long long)c);
        break;
    case 3:
        pr_warn("nvidia_rs: vram_scrub gpu=0x%08x leaves with VRAM [0x%llx,0x%llx) not "
                "scrubbed (next walk at 0x%llx): the next driver may read data of an "
                "nvidia_rs session there\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b, (unsigned long long)c);
        break;
    case 4:
        pr_info("nvidia_rs: vram_scrub_bg gpu=0x%08x seed sweep done: %llu dirty bytes at "
                "session start, none left after %llu ns (%llu lanes at start, %llu bytes "
                "zeroed and free now)\n",
                gpu_id, (unsigned long long)a, (unsigned long long)b, (unsigned long long)c,
                (unsigned long long)d);
        break;
    default:
        break;
    }
}

/*
 * Background VRAM scrubber (rmapi_node.rs vram_scrub_bg.rs): one delayed work item per scrub
 * slot of rmapi_node.rs (FbScrubGpu), on system_unbound_wq, or on the module's per-CPU
 * workqueue nv_rs_fb_bg on the CPU vram_scrub_bg_cpu picks (rmapi_fb_bg_cpu.h), which node exit
 * destroys after the cancels. A pass runs with nv_rs_rmapi_lock
 * held (it reaps the copy-engine lanes, claims freed VRAM and submits rounds without waiting)
 * and returns how long to sleep before the next one; the work item sleeps with no lock held
 * and stops when a pass returns 0. Kicks queue it under nv_rs_rmapi_lock (queueing does not
 * block). Node exit stops every slot under the lock, then cancels the items with no
 * lock held, and a GPU's PCI .shutdown does the same for its slot
 * (nv_rs_rmapi_node_gpu_shutdown); nothing waits for the worker under a lock.
 * NV_RS_FB_BG_SLOTS: rmapi_fb_bg_cpu.h.
 */
extern u32 nv_rs_fb_bg_pass(u32 slot);
extern void nv_rs_fb_bg_shutdown(void);
extern int nv_rs_fb_bg_stop_gpu(u32 gpu_id);
extern u32 nv_rs_ce_scrub_shutdown_gpu(u32 gpu_id);
static struct delayed_work nv_rs_fb_bg_work[NV_RS_FB_BG_SLOTS];
/* Work items initialized and queueing allowed (written under nv_rs_rmapi_lock). */
static bool nv_rs_fb_bg_live;
/* vram_scrub_bg_cpu=-1: the online CPUs of the lowest cpufreq max_freq class, found at node init
 * (nv_rs_fb_bg_cpu_init), and how many of them the slots use (0: none, the -2 path). The per-CPU
 * workqueue nv_rs_fb_bg of -1 with a class and of N (NULL: the -2 path), allocated at node init
 * and destroyed by nv_rs_fb_bg_stop_all. Per slot, the CPU its work item was queued on last on
 * nv_rs_fb_bg, or -1 for system_unbound_wq (nv_rs_fb_bg_queue_slot). Written at node init (the
 * workqueue also at node exit, after the cancels), otherwise under nv_rs_rmapi_lock. */
static struct nv_rs_fb_bg_cpus nv_rs_fb_bg_cpus;
static unsigned int nv_rs_fb_bg_class;
static struct workqueue_struct *nv_rs_fb_bg_wq;
static int nv_rs_fb_bg_last_cpu[NV_RS_FB_BG_SLOTS];

static void nv_rs_fb_bg_work_fn(struct work_struct *work)
{
    struct delayed_work *dw = to_delayed_work(work);
    u32 slot = (u32)(dw - nv_rs_fb_bg_work);
    u32 us;

    for (;;) {
        mutex_lock(&nv_rs_rmapi_lock);
        us = nv_rs_rmapi_state ? nv_rs_fb_bg_pass(slot) : 0;
        mutex_unlock(&nv_rs_rmapi_lock);
        if (!us)
            break;
        usleep_range(us, us + us / 4);
    }
}

/* Queues the work item of scrub slot `slot` after `delay_us`, or now when `delay_us` is 0 (also
 * when it is already queued with a delay), where vram_scrub_bg_cpu puts it (rmapi_fb_bg_cpu.h;
 * -2: system_unbound_wq, with the calls of every build before it). Caller holds
 * nv_rs_rmapi_lock. */
void nv_rs_fb_bg_queue(u32 slot, u32 delay_us);
void nv_rs_fb_bg_queue(u32 slot, u32 delay_us)
{
    lockdep_assert_held(&nv_rs_rmapi_lock);
    if (slot >= NV_RS_FB_BG_SLOTS || !nv_rs_fb_bg_live)
        return;
    nv_rs_fb_bg_queue_slot(vram_scrub_bg_cpu, slot, &nv_rs_fb_bg_work[slot], delay_us,
                           nv_rs_fb_bg_wq, nv_rs_fb_bg_cpus.cpu, nv_rs_fb_bg_class,
                           &nv_rs_fb_bg_last_cpu[slot]);
}

/* A CPU set aside by isolcpus= or nohz_full=, or in an isolated cpuset partition that exists
 * now: -1 leaves it out (asked at node init only). Only these: 6.8's system_unbound_wq also
 * keeps off the CPUs that workqueue.unbound_cpus=, the workqueue cpumask in sysfs or a later
 * cpuset partition take out of wq_unbound_cpumask, which -1 does not see (rmapi_fb_bg_cpu.h;
 * -2 or N there). The HK_TYPE_WQ term is redundant on 6.8, where nohz_full= also takes the CPU
 * out of HK_TYPE_TICK, which cpu_is_isolated reads, but harmless. */
static bool nv_rs_fb_bg_cpu_isolated(int cpu)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 4, 0)
    return !housekeeping_cpu(cpu, HK_TYPE_WQ) || cpu_is_isolated(cpu);
#elif LINUX_VERSION_CODE >= KERNEL_VERSION(5, 18, 0)
    return !housekeeping_cpu(cpu, HK_TYPE_WQ) ||
           !housekeeping_cpu(cpu, HK_TYPE_DOMAIN) ||
           !housekeeping_cpu(cpu, HK_TYPE_TICK);
#else
    return !housekeeping_cpu(cpu, HK_FLAG_WQ) ||
           !housekeeping_cpu(cpu, HK_FLAG_DOMAIN) ||
           !housekeeping_cpu(cpu, HK_FLAG_TICK);
#endif
}

/* cpufreq cpuinfo.max_freq of `cpu` in kHz, or 0 when cpufreq has no policy for it. */
static unsigned int nv_rs_fb_bg_cpu_max_khz(unsigned int cpu)
{
    struct cpufreq_policy *policy = cpufreq_cpu_get(cpu);
    unsigned int khz;

    if (!policy)
        return 0;
    khz = policy->cpuinfo.max_freq;
    cpufreq_cpu_put(policy);
    return khz;
}

/* nv_rs_fb_bg, the workqueue of the placed paths (rmapi_fb_bg_cpu.h): per-CPU and
 * WQ_CPU_INTENSIVE. False, with a line, when it cannot be had; the passes then run on
 * system_unbound_wq. */
static bool nv_rs_fb_bg_wq_alloc(int param)
{
    nv_rs_fb_bg_wq = alloc_workqueue("nv_rs_fb_bg", WQ_CPU_INTENSIVE, 0);
    if (nv_rs_fb_bg_wq)
        return true;
    pr_warn("nvidia_rs: vram_scrub_bg_cpu=%d: no workqueue for background VRAM scrub passes: "
            "they run on system_unbound_wq (as -2)\n", param);
    return false;
}

/* vram_scrub_bg_cpu at node init, before any queueing: for -1 with a wide max_freq gap the lowest
 * max_freq class of the online CPUs (cpufreq cpuinfo.max_freq, read here only, never on the
 * queue path; rmapi_fb_bg_cpu.h), and one line for any value but -2, which logs nothing. */
static void nv_rs_fb_bg_cpu_init(void)
{
    const struct nv_rs_fb_bg_cpus *c = &nv_rs_fb_bg_cpus;
    enum nv_rs_fb_bg_verdict verdict;
    int param = vram_scrub_bg_cpu;
    unsigned int n, slot;
    char slots[96];
    size_t len = 0;

    nv_rs_fb_bg_cpus_reset(&nv_rs_fb_bg_cpus);
    nv_rs_fb_bg_class = 0;
    if (param == NV_RS_FB_BG_CPU_UNBOUND)
        return;
    if (!vram_scrub_bg) {
        pr_info("nvidia_rs: vram_scrub_bg_cpu=%d has no effect: vram_scrub_bg=0, no background "
                "VRAM scrub passes run\n", param);
        return;
    }
    if (param < NV_RS_FB_BG_CPU_AUTO) {
        pr_warn("nvidia_rs: vram_scrub_bg_cpu=%d is not -2, -1 or a CPU: background VRAM scrub "
                "passes run on system_unbound_wq (as -2)\n", param);
        return;
    }
    if (param >= 0) {
        if ((unsigned int)param < nr_cpu_ids && cpu_possible(param)) {
            if (!nv_rs_fb_bg_wq_alloc(param))
                return;
            pr_info("nvidia_rs: vram_scrub_bg_cpu=%d: background VRAM scrub passes run on the "
                    "per-CPU workqueue nv_rs_fb_bg on CPU %d while it is online (%s now), else "
                    "on system_unbound_wq (as -2)\n",
                    param, param, cpu_online(param) ? "online" : "offline");
            if (nv_rs_fb_bg_cpu_isolated(param))
                pr_warn("nvidia_rs: vram_scrub_bg_cpu=%d: CPU %d is isolated (isolcpus=, "
                        "nohz_full= or an isolated cpuset partition); background VRAM scrub "
                        "passes run there as asked\n", param, param);
        } else
            pr_warn("nvidia_rs: vram_scrub_bg_cpu=%d: no such CPU (nr_cpu_ids %u): background "
                    "VRAM scrub passes run on system_unbound_wq (as -2)\n",
                    param, nr_cpu_ids);
        return;
    }
    cpus_read_lock();
    verdict = nv_rs_fb_bg_cpus_scan(&nv_rs_fb_bg_cpus, nv_rs_fb_bg_cpu_isolated,
                                    nv_rs_fb_bg_cpu_max_khz);
    cpus_read_unlock();
    n = nv_rs_fb_bg_cpus_class(c);
    if (!n) {
        if (verdict == NV_RS_FB_BG_NO_CPUFREQ)
            pr_info("nvidia_rs: vram_scrub_bg_cpu=-1: cpufreq gives no cpuinfo.max_freq for %u "
                    "of %u online CPUs (%u isolated ones left out): background VRAM scrub "
                    "passes run on system_unbound_wq (as -2)\n",
                    c->missing, c->seen, c->isolated);
        else if (verdict == NV_RS_FB_BG_UNIFORM)
            pr_info("nvidia_rs: vram_scrub_bg_cpu=-1: all %u online CPUs (%u isolated ones left "
                    "out) have cpuinfo.max_freq %u kHz, not a hybrid part: background VRAM "
                    "scrub passes run on system_unbound_wq (as -2)\n",
                    c->seen, c->isolated, c->lo_khz);
        else if (verdict == NV_RS_FB_BG_NO_GAP)
            pr_info("nvidia_rs: vram_scrub_bg_cpu=-1: %u online CPUs (%u isolated ones left "
                    "out), lowest max_freq not at most %u%% of highest (cpuinfo.max_freq %u of "
                    "%u kHz): background VRAM scrub passes run on system_unbound_wq (as -2)\n",
                    c->seen, c->isolated, NV_RS_FB_BG_GAP_PCT, c->lo_khz, c->hi_khz);
        else
            pr_info("nvidia_rs: vram_scrub_bg_cpu=-1: no class CPU among %u online CPUs (%u "
                    "isolated ones left out): background VRAM scrub passes run on "
                    "system_unbound_wq (as -2)\n", c->seen, c->isolated);
        return;
    }
    if (!nv_rs_fb_bg_wq_alloc(param))
        return;
    slots[0] = '\0';
    for (slot = 0; slot < NV_RS_FB_BG_SLOTS; slot++)
        len += scnprintf(slots + len, sizeof(slots) - len, "%s%d", slot ? "," : "",
                         c->cpu[slot % n]);
    nv_rs_fb_bg_class = n;
    pr_info("nvidia_rs: vram_scrub_bg_cpu=-1: background VRAM scrub passes run on the per-CPU "
            "workqueue nv_rs_fb_bg, scrub slots 0-%u on CPUs %s (the lowest cpuinfo.max_freq "
            "class: %u of %u online CPUs at up to %u%% of %u kHz, highest %u kHz; %u isolated "
            "CPUs left out)\n",
            NV_RS_FB_BG_SLOTS - 1, slots, c->total, c->seen, NV_RS_FB_BG_BAND_PCT, c->lo_khz,
            c->hi_khz, c->isolated);
}

static void nv_rs_fb_bg_init(void)
{
    u32 i;

    for (i = 0; i < NV_RS_FB_BG_SLOTS; i++) {
        INIT_DELAYED_WORK(&nv_rs_fb_bg_work[i], nv_rs_fb_bg_work_fn);
        nv_rs_fb_bg_last_cpu[i] = -1;
    }
    nv_rs_fb_bg_cpu_init();
    mutex_lock(&nv_rs_rmapi_lock);
    nv_rs_fb_bg_live = true;
    mutex_unlock(&nv_rs_rmapi_lock);
}

/* Node exit, and a node init that fails: no slot is kicked or passes again; then every work
 * item is cancelled and waited for, with no lock held (a pass takes nv_rs_rmapi_lock); then
 * nv_rs_fb_bg, if any, goes. */
static void nv_rs_fb_bg_stop_all(void)
{
    u32 i;

    mutex_lock(&nv_rs_rmapi_lock);
    if (!nv_rs_fb_bg_live) {
        mutex_unlock(&nv_rs_rmapi_lock);
        return;
    }
    nv_rs_fb_bg_live = false;
    if (nv_rs_rmapi_state)
        nv_rs_fb_bg_shutdown();
    mutex_unlock(&nv_rs_rmapi_lock);
    for (i = 0; i < NV_RS_FB_BG_SLOTS; i++)
        cancel_delayed_work_sync(&nv_rs_fb_bg_work[i]);
    /* Nothing is pending or running on it, and nothing queues again (not live). */
    if (nv_rs_fb_bg_wq) {
        destroy_workqueue(nv_rs_fb_bg_wq);
        nv_rs_fb_bg_wq = NULL;
    }
}

/*
 * RC notifier contingency. GSP-RM writes the error notifier of a channel it RCs when it holds
 * that notifier, and CPU-RM only wakes the listeners. GSP-RM holds a SYSMEM notifier only when
 * CPU-RM owns the channel's ChID (GA100, AD10x, GH100); on a GPU without CPU-owned ChIDs
 * (GB20x) it holds none of the user channels' notifiers, and a faulted CUDA context would wait
 * for its notifier forever. rc_notifier_cpu_write has CPU-RM write the error entry itself, as
 * stock does under Confidential Computing (_kgspRpcRCTriggered -> krcErrorSetNotifier):
 *   0 off;
 *   1 for every channel a record names;
 *   2 auto (default): only for the channels whose error notifier GSP-RM does not hold. A GPU's
 *     records are queued from the first allocation attempt that would give it such a channel
 *     until its GSP session ends, and an allocation that ends without one gives that back
 *     (queue_gsp_rc_record, RcAutoArm), so a GA100 at defaults wakes its listeners from the
 *     event paths as with 0.
 * RC_TRIGGERED arrives on paths that must not take nv_rs_rmapi_lock (the
 * threaded GSP IRQ drain, and RPC waits whose caller may hold it), so both queue the record
 * here, still under the GSP RPC mutex. Records leave the queue only under nv_rs_rmapi_lock
 * (nv_rs_rc_notifier_pop): the work item applies them, and so does every channel free or GPU
 * purge before it lets a ChID go (nv_rs_rmapi_gsp_rc_flush), so a record never lands on a
 * channel that reuses its ChID. Stock applies RC_TRIGGERED inline as it drains GSP events,
 * before any later free can complete. Records are resolved, notifiers written and listeners
 * woken in process context under nv_rs_rmapi_lock. The work is cancelled only at node exit,
 * where nobody holds that lock, so it may block on it.
 */
#define NV_RS_RC_CPU_WRITE_OFF 0U
#define NV_RS_RC_CPU_WRITE_ALL 1U
#define NV_RS_RC_CPU_WRITE_AUTO 2U
static unsigned int rc_notifier_cpu_write = NV_RS_RC_CPU_WRITE_AUTO;

/* 0, 1 or 2 only: a bool spelling (Y, N) or a larger value fails the load with -EINVAL. */
static int nv_rs_rc_notifier_cpu_write_set(const char *val, const struct kernel_param *kp)
{
    unsigned int mode = 0;
    int rc = kstrtouint(val, 0, &mode);

    if (rc || mode > NV_RS_RC_CPU_WRITE_AUTO)
        return -EINVAL;
    WRITE_ONCE(*(unsigned int *)kp->arg, mode);
    return 0;
}

static const struct kernel_param_ops nv_rs_rc_notifier_cpu_write_ops = {
    .set = nv_rs_rc_notifier_cpu_write_set,
    .get = param_get_uint,
};

module_param_cb(rc_notifier_cpu_write, &nv_rs_rc_notifier_cpu_write_ops, &rc_notifier_cpu_write,
                0444);
__MODULE_PARM_TYPE(rc_notifier_cpu_write, "uint");
MODULE_PARM_DESC(rc_notifier_cpu_write,
                 "CPU-RM writes the error notifier of channels GSP-RM RCs, as stock does under "
                 "Confidential Computing: 0 off, 1 every RC'd channel, 2 auto (default) only "
                 "channels whose error notifier GSP-RM does not hold (GB20x user channels)");

/* rc_notifier_cpu_write for the Rust side (queue_gsp_rc_record, gsp_rc_notify). */
u32 nv_rs_rc_notifier_cpu_write_mode(void);
u32 nv_rs_rc_notifier_cpu_write_mode(void)
{
    return READ_ONCE(rc_notifier_cpu_write);
}

#define NV_RS_RC_QUEUE_LEN 128U
struct nv_rs_rc_record {
    u32 gpu_id;
    u32 chid;
    u32 engine_type;
    u32 except_type;
    u32 scope;
    u32 gfid;
    u32 partition_attribution_id; /* the RPC's NvU16; info16 of the RC_ERROR wake */
};
static DEFINE_SPINLOCK(nv_rs_rc_queue_lock);
static struct nv_rs_rc_record nv_rs_rc_queue[NV_RS_RC_QUEUE_LEN];
static u32 nv_rs_rc_queue_head;
static u32 nv_rs_rc_queue_count;
static bool nv_rs_rc_queue_stopped;
static void nv_rs_rc_notifier_work_fn(struct work_struct *work);
static DECLARE_WORK(nv_rs_rc_notifier_work, nv_rs_rc_notifier_work_fn);

/* IRQ-safe (irqsave spinlock, queue_work). Returns false when rc_notifier_cpu_write is 0 or
 * the record was not queued; the caller then wakes the RC listeners itself. The Rust caller
 * (queue_gsp_rc_record) decides which records come here under 2. */
bool nv_rs_rc_notifier_queue(u32 gpu_id, u32 chid, u32 engine_type, u32 except_type, u32 scope,
                             u32 gfid, u32 partition_attribution_id);
bool nv_rs_rc_notifier_queue(u32 gpu_id, u32 chid, u32 engine_type, u32 except_type, u32 scope,
                             u32 gfid, u32 partition_attribution_id)
{
    unsigned long flags;
    bool queued = false;
    bool stopped;

    if (READ_ONCE(rc_notifier_cpu_write) == NV_RS_RC_CPU_WRITE_OFF)
        return false;
    spin_lock_irqsave(&nv_rs_rc_queue_lock, flags);
    stopped = nv_rs_rc_queue_stopped;
    if (!stopped && nv_rs_rc_queue_count < NV_RS_RC_QUEUE_LEN) {
        struct nv_rs_rc_record *rec =
            &nv_rs_rc_queue[(nv_rs_rc_queue_head + nv_rs_rc_queue_count) % NV_RS_RC_QUEUE_LEN];
        rec->gpu_id = gpu_id;
        rec->chid = chid;
        rec->engine_type = engine_type;
        rec->except_type = except_type;
        rec->scope = scope;
        rec->gfid = gfid;
        rec->partition_attribution_id = partition_attribution_id;
        nv_rs_rc_queue_count++;
        /* Under the lock, so node exit's stop + cancel_work_sync cannot miss it. */
        queue_work(system_unbound_wq, &nv_rs_rc_notifier_work);
        queued = true;
    }
    spin_unlock_irqrestore(&nv_rs_rc_queue_lock, flags);
    /* GSP-RM still writes the notifiers it holds; on a GPU where it holds none (GB20x) the
     * channel's context gets no error notifier. */
    if (!queued)
        pr_warn_ratelimited("nvidia_rs: RC record of GPU 0x%x ChID %u Xid %u not queued (%s): "
                            "CPU-RM writes no error notifier for it\n",
                            gpu_id, chid, except_type,
                            stopped ? "RC notifier stopped" : "queue full");
    return queued;
}

/* Takes the oldest queued record into *out; false when none is queued. Caller holds
 * nv_rs_rmapi_lock, the only lock records leave the queue under (see above), except during
 * node exit, which stops the queue first (nv_rs_rc_notifier_stop) and then runs unlocked. */
bool nv_rs_rc_notifier_pop(struct nv_rs_rc_record *out);
bool nv_rs_rc_notifier_pop(struct nv_rs_rc_record *out)
{
    unsigned long flags;
    bool have = false;

    if (READ_ONCE(rc_notifier_cpu_write) == NV_RS_RC_CPU_WRITE_OFF || !out ||
        READ_ONCE(nv_rs_rc_queue_stopped))
        return false;
    lockdep_assert_held(&nv_rs_rmapi_lock);
    spin_lock_irqsave(&nv_rs_rc_queue_lock, flags);
    if (nv_rs_rc_queue_count) {
        *out = nv_rs_rc_queue[nv_rs_rc_queue_head];
        nv_rs_rc_queue_head = (nv_rs_rc_queue_head + 1) % NV_RS_RC_QUEUE_LEN;
        nv_rs_rc_queue_count--;
        have = true;
    }
    spin_unlock_irqrestore(&nv_rs_rc_queue_lock, flags);
    return have;
}

/* Records the work item applies per nv_rs_rmapi_lock hold. */
#define NV_RS_RC_WORK_BATCH 32U

static void nv_rs_rc_notifier_work_fn(struct work_struct *work)
{
    u32 applied;

    (void)work;
    do {
        applied = 0;
        mutex_lock(&nv_rs_rmapi_lock);
        if (nv_rs_rmapi_state)
            applied = nv_rs_rmapi_gsp_rc_flush(NV_RS_RC_WORK_BATCH);
        mutex_unlock(&nv_rs_rmapi_lock);
    } while (applied == NV_RS_RC_WORK_BATCH);
}

/* Node exit: no GSP session is left to post RC_TRIGGERED; refuse new records, drop queued
 * ones and wait for a running work item. */
static void nv_rs_rc_notifier_stop(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_rs_rc_queue_lock, flags);
    nv_rs_rc_queue_stopped = true;
    nv_rs_rc_queue_count = 0;
    spin_unlock_irqrestore(&nv_rs_rc_queue_lock, flags);
    cancel_work_sync(&nv_rs_rc_notifier_work);
}

/* Rate-limited, always-on warning from the Rust RM API side (codes: rmapi_node.rs
 * `warn_code`). printk is safe in any context, including hard interrupts. */
void nv_rs_rmapi_warn(u32 code, u64 a, u64 b, u64 c);
void nv_rs_rmapi_warn(u32 code, u64 a, u64 b, u64 c)
{
    pr_warn_ratelimited("nvidia_rs: rmapi warn code=%u a=0x%llx b=0x%llx c=0x%llx\n", code,
                        (unsigned long long)a, (unsigned long long)b, (unsigned long long)c);
}

void nv_rs_gsp_diag(u32 tag, u64 a, u64 b, u64 c, u64 d)
{
    if (unlikely(gsp_debug))
        pr_info("nvidia_rs: gsp_diag tag=0x%04x a=0x%llx b=0x%llx c=0x%llx d=0x%llx\n",
                tag, (unsigned long long)a, (unsigned long long)b,
                (unsigned long long)c, (unsigned long long)d);
}

/* Layout of the uvm_node.rs session counters: NV_RS_UPC_<X> is its SPT_<X>, value for value
 * (the host test pa_report_layout_matches_rmapi_node_c reads this enum). */
enum nv_rs_uvm_sysmem_counter {
    NV_RS_UPC_MAPS = 0,
    NV_RS_UPC_MAP_BYTES = 1,
    NV_RS_UPC_BYTES_2M = 2,
    NV_RS_UPC_BYTES_64K = 3,
    NV_RS_UPC_BYTES_4K = 4,
    NV_RS_UPC_GE2M_BYTES = 5,
    NV_RS_UPC_SUBTABLE_FALLBACKS = 6,
    NV_RS_UPC_REFUSED_CUTS = 7,
    NV_RS_UPC_HIST = 8,
    NV_RS_UPC_PTE_NS = 13,
    NV_RS_UPC_PTE_CALLS = 14,
    NV_RS_UPC_TLB_NS = 15,
    NV_RS_UPC_TLB_CALLS = 16,
    NV_RS_UPC_V2_GUARD = 17,
    NV_RS_UPC_WB_GE2M_BYTES = 18,
    NV_RS_UPC_WB_BYTES_2M = 19,
    NV_RS_UPC_COUNT = 20,
};

/*
 * Session line of Part A (sysmem_large_pte) and of the partial-cut guard, at module unload
 * (uvm_node.rs nv_rs_uvm_node_cleanup, which runs before nv_rs_rmapi_node_exit releases any
 * record still allocated). Printed when sysmem_large_pte is not 0 (1 too, which runs as 0),
 * with gsp_debug, or when a chunk counter moved, a partial cut was refused or an mmu_v2 guard
 * fired. A default load (sysmem_large_pte=0, gsp_debug off) therefore prints it only after a
 * refused cut, of any leaf (cuts through VRAM leaves are also refused),
 * or a guard (a bug). Fields: the mode in effect and the parameter as given;
 * sysmem external maps and their bytes; bytes under 2 MiB leaves, 64 KiB leaves (stage 2) and
 * 4 KiB PTEs; bytes of maps of 2 MiB or more, then of those over write-back nv_alloc_pages
 * memory (the kind Part A backs with blocks) and their bytes under 2 MiB leaves, the two terms
 * of the 95 % rule; full windows that found a table in their slot; refused partial cuts;
 * mmu_v2 walker or level guards that fired (must be 0); allocator records with order-9
 * blocks and their pages, blocks, requests that found no block, requests the page ceiling
 * kept on order 0, pages of block records released to the buddy allocator (equal to the
 * record pages when no record is left); full windows per contiguity class (2 MiB leaf / all
 * 64 KiB groups / 16-31 / 1-15 / none).
 */
/* gsp_debug only, after the sysmem_alloc line: the class 0x71 records of the load
 * (nv_rs_pin_counter): records, pages, ns of their page arrays and of their pins, pin calls,
 * and with pin_mode=1 the early pins the RM call took, released unused, and that failed. */
static noinline void nv_rs_sysmem_pin_report(void)
{
    u64 c[NV_RS_PINC_COUNT];
    int i;

    for (i = 0; i < NV_RS_PINC_COUNT; i++)
        c[i] = (u64)atomic64_read(&nv_rs_pinc[i]);
    pr_info("nvidia_rs: sysmem_pin pin_mode=%u lazy_gpu_access=%u records=%llu pages=%llu array_ns=%llu pin_ns=%llu pin_calls=%llu prepin_taken=%llu prepin_unused=%llu prepin_failed=%llu\n",
            READ_ONCE(pin_mode), (unsigned int)READ_ONCE(lazy_gpu_access),
            c[NV_RS_PINC_RECORDS], c[NV_RS_PINC_PAGES], c[NV_RS_PINC_ARRAY_NS],
            c[NV_RS_PINC_PIN_NS], c[NV_RS_PINC_PIN_CALLS], c[NV_RS_PINC_PREPIN_TAKEN],
            c[NV_RS_PINC_PREPIN_UNUSED], c[NV_RS_PINC_PREPIN_FAILED]);
}

void nv_rs_sysmem_pte_report(const u64 *uvm, u32 count);
void nv_rs_sysmem_pte_report(const u64 *uvm, u32 count)
{
    u64 spc[NV_RS_SPC_COUNT];
    u32 mode = nv_rs_sysmem_large_pte();
    u32 param = READ_ONCE(sysmem_large_pte);
    bool moved = false;
    int i;

    if (!uvm || count != NV_RS_UPC_COUNT) {
        pr_warn("nvidia_rs: sysmem_pte report skipped: %u counters, expected %u\n", count,
                (u32)NV_RS_UPC_COUNT);
        return;
    }
    for (i = 0; i < NV_RS_SPC_COUNT; i++) {
        spc[i] = (u64)atomic64_read(&nv_rs_spc[i]);
        moved |= spc[i] != 0;
    }
    if (!mode && !param && !gsp_debug && !moved && !uvm[NV_RS_UPC_REFUSED_CUTS] &&
        !uvm[NV_RS_UPC_V2_GUARD])
        return;
    pr_info("nvidia_rs: sysmem_pte mode=%u param=%u maps=%llu map_bytes=%llu bytes_2m=%llu bytes_64k=%llu bytes_4k=%llu ge2m_bytes=%llu wb_ge2m_bytes=%llu wb_bytes_2m=%llu subtable_fallbacks=%llu refused_cuts=%llu v2_guard=%llu chunk_records=%llu chunk_record_pages=%llu chunks=%llu chunk_fails=%llu chunk_budget=%llu chunk_freed_pages=%llu hist=%llu/%llu/%llu/%llu/%llu\n",
            mode, param, uvm[NV_RS_UPC_MAPS], uvm[NV_RS_UPC_MAP_BYTES], uvm[NV_RS_UPC_BYTES_2M],
            uvm[NV_RS_UPC_BYTES_64K], uvm[NV_RS_UPC_BYTES_4K], uvm[NV_RS_UPC_GE2M_BYTES],
            uvm[NV_RS_UPC_WB_GE2M_BYTES], uvm[NV_RS_UPC_WB_BYTES_2M],
            uvm[NV_RS_UPC_SUBTABLE_FALLBACKS], uvm[NV_RS_UPC_REFUSED_CUTS], uvm[NV_RS_UPC_V2_GUARD],
            spc[NV_RS_SPC_CHUNK_RECORDS], spc[NV_RS_SPC_CHUNK_RECORD_PAGES], spc[NV_RS_SPC_CHUNKS],
            spc[NV_RS_SPC_CHUNK_FAILS], spc[NV_RS_SPC_CHUNK_BUDGET], spc[NV_RS_SPC_CHUNK_FREED],
            uvm[NV_RS_UPC_HIST], uvm[NV_RS_UPC_HIST + 1], uvm[NV_RS_UPC_HIST + 2],
            uvm[NV_RS_UPC_HIST + 3], uvm[NV_RS_UPC_HIST + 4]);
    if (!gsp_debug)
        return;
    /* Plan items 1.7 and 3.2, kept with gsp_debug only: the cache types asked of
     * nv_alloc_pages, and where host allocations spent their time (pool pops without the
     * clears, the clear_highpage pass, the bulk __GFP_ZERO allocation, order-9 blocks,
     * vm_insert_pages, the PTE writes and the TLB flush of sysmem external maps). */
    pr_info("nvidia_rs: sysmem_alloc calls=%llu wb_pages=%llu uc_pages=%llu wc_pages=%llu wc_pool_pages=%llu pool_ns=%llu pool_pages=%llu clear_ns=%llu bulk_ns=%llu bulk_pages=%llu chunk_ns=%llu insert_ns=%llu insert_pages=%llu insert_calls=%llu pte_ns=%llu pte_calls=%llu tlb_ns=%llu tlb_calls=%llu\n",
            spc[NV_RS_SPC_ALLOC_CALLS], spc[NV_RS_SPC_WB_PAGES], spc[NV_RS_SPC_UC_PAGES],
            spc[NV_RS_SPC_WC_PAGES], spc[NV_RS_SPC_WC_POOL_PAGES], spc[NV_RS_SPC_POOL_NS],
            spc[NV_RS_SPC_POOL_PAGES], spc[NV_RS_SPC_CLEAR_NS], spc[NV_RS_SPC_BULK_NS],
            spc[NV_RS_SPC_BULK_PAGES], spc[NV_RS_SPC_CHUNK_NS], spc[NV_RS_SPC_INSERT_NS],
            spc[NV_RS_SPC_INSERT_PAGES], spc[NV_RS_SPC_INSERT_CALLS], uvm[NV_RS_UPC_PTE_NS],
            uvm[NV_RS_UPC_PTE_CALLS], uvm[NV_RS_UPC_TLB_NS], uvm[NV_RS_UPC_TLB_CALLS]);
    if (nv_rs_pin_timed())
        nv_rs_sysmem_pin_report();
}

void nv_rs_gsp_os_error_log(struct nv_rs_pci *pci, u32 xid, u32 chid, u32 runlist,
                            const u8 *msg, u32 msg_len)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;
    u32 n = msg_len > 255 ? 255 : msg_len;
    u32 i;
    char buf[256];
    for (i = 0; i < n && msg && msg[i] != 0; i++)
        buf[i] = (msg[i] >= 32 && msg[i] < 127) ? (char)msg[i] : ' ';
    buf[i] = 0;
    if (dev) {
        dev_err_ratelimited(dev, "NVRM: GSP Xid (PCI:%s): %u, chid=%u runlist=0x%x: %s\n",
                            dev_name(dev), xid, chid, runlist, buf);
    } else {
        pr_err_ratelimited("NVRM: GSP Xid (PCI:unknown): %u, chid=%u runlist=0x%x: %s\n",
                           xid, chid, runlist, buf);
    }
}

void nv_rs_gsp_rc_error_log(struct nv_rs_pci *pci, u32 xid, u32 chid, u32 engine_type,
                            u32 scope, u32 level, u64 fault_addr, u32 fault_type)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;
    if (dev) {
        dev_err(dev,
                "NVRM: GSP Xid (PCI:%s): %u, chid=%u engine=0x%x scope=%u level=%u fault_addr=0x%llx fault_type=0x%x\n",
                dev_name(dev), xid, chid, engine_type, scope, level,
                (unsigned long long)fault_addr, fault_type);
    } else {
        pr_err("NVRM: GSP Xid (PCI:unknown): %u, chid=%u engine=0x%x scope=%u level=%u fault_addr=0x%llx fault_type=0x%x\n",
               xid, chid, engine_type, scope, level,
               (unsigned long long)fault_addr, fault_type);
    }
}

void nv_rs_gsp_l2_evict_warn(struct nv_rs_pci *pci, u32 gpu_id, u32 status_code,
                             u32 reg, u32 last_val, u64 elapsed_ns)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;
    if (dev) {
        dev_warn_ratelimited(dev,
                             "nvidia_rs: L2 sysmem evict failed (PCI:%s gpu=0x%x status=%u reg=0x%x last=0x%x elapsed_ns=%llu)\n",
                             dev_name(dev), gpu_id, status_code, reg, last_val,
                             (unsigned long long)elapsed_ns);
    } else {
        pr_warn_ratelimited("nvidia_rs: L2 sysmem evict failed (PCI:unknown gpu=0x%x status=%u reg=0x%x last=0x%x elapsed_ns=%llu)\n",
                            gpu_id, status_code, reg, last_val,
                            (unsigned long long)elapsed_ns);
    }
}

void nv_rs_gsp_l2_evict_latch_warn(struct nv_rs_pci *pci, u32 gpu_id, u32 status_code,
                                   u32 reg, u32 last_val, u32 timeouts, u32 faults)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;
    if (dev) {
        dev_err(dev,
                "nvidia_rs: L2 sysmem evict degraded LATCHED (PCI:%s gpu=0x%x status=%u reg=0x%x last=0x%x timeouts=%u faults=%u); cacheable sysmem frees will be quarantined until rebind or rmmod\n",
                dev_name(dev), gpu_id, status_code, reg, last_val, timeouts, faults);
    } else {
        pr_err("nvidia_rs: L2 sysmem evict degraded LATCHED (PCI:unknown gpu=0x%x status=%u reg=0x%x last=0x%x timeouts=%u faults=%u); cacheable sysmem frees will be quarantined until rebind or rmmod\n",
               gpu_id, status_code, reg, last_val, timeouts, faults);
    }
}

void nv_rs_gsp_l2_quarantine_log(struct nv_rs_pci *pci, u32 gpu_id, u64 pages,
                                 u64 total_pages, u32 total_events, bool on_teardown)
{
    struct device *dev = pci ? nv_rs_pci_device(pci) : NULL;
    if (on_teardown) {
        if (dev) {
            dev_warn(dev,
                     "nvidia_rs: L2 sysmem quarantine summary on teardown (PCI:%s gpu=0x%x quarantined_pages=%llu events=%u)\n",
                     dev_name(dev), gpu_id, (unsigned long long)total_pages, total_events);
        } else {
            pr_warn("nvidia_rs: L2 sysmem quarantine summary on teardown (PCI:unknown gpu=0x%x quarantined_pages=%llu events=%u)\n",
                    gpu_id, (unsigned long long)total_pages, total_events);
        }
    } else if (total_events == 1) {
        if (dev) {
            dev_warn(dev,
                     "nvidia_rs: quarantined %llu cacheable sysmem page(s) after L2 evict failure (PCI:%s gpu=0x%x total_pages=%llu events=%u)\n",
                     (unsigned long long)pages, dev_name(dev), gpu_id,
                     (unsigned long long)total_pages, total_events);
        } else {
            pr_warn("nvidia_rs: quarantined %llu cacheable sysmem page(s) after L2 evict failure (PCI:unknown gpu=0x%x total_pages=%llu events=%u)\n",
                    (unsigned long long)pages, gpu_id,
                    (unsigned long long)total_pages, total_events);
        }
    } else if (dev) {
        dev_warn_ratelimited(dev,
                             "nvidia_rs: quarantined %llu cacheable sysmem page(s) after L2 evict failure (PCI:%s gpu=0x%x total_pages=%llu events=%u)\n",
                             (unsigned long long)pages, dev_name(dev), gpu_id,
                             (unsigned long long)total_pages, total_events);
    } else {
        pr_warn_ratelimited("nvidia_rs: quarantined %llu cacheable sysmem page(s) after L2 evict failure (PCI:unknown gpu=0x%x total_pages=%llu events=%u)\n",
                            (unsigned long long)pages, gpu_id,
                            (unsigned long long)total_pages, total_events);
    }
}

/* Kernel write into a system-memory allocation (e.g. 0xc36f0108 notifier update). */
u32 nv_rs_rmapi_os_kernel_write(u64 token, u64 offset, const u8 *bytes, size_t length)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    u64 total;
    if (!alloc || !bytes)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    total = alloc->count << PAGE_SHIFT;
    if (offset > total || length > total - offset)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    if (!alloc->kernel) {
        u32 status = nv_rs_rmapi_os_kernel_map(token, total);
        if (status)
            return status;
    }
    memcpy((u8 *)alloc->kernel + offset, bytes, length);
    return 0;
}

/* Debug-only kernel read of a system-memory allocation (gsp_debug read-back of a channel's
 * error notifier before its pin is dropped). Process context; caller holds nv_rs_rmapi_lock
 * and a pin on the allocation. */
u32 nv_rs_rmapi_os_kernel_read(u64 token, u64 offset, u8 *out, size_t length)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    u64 total;
    if (!alloc || !out)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    total = alloc->count << PAGE_SHIFT;
    if (offset > total || length > total - offset)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    if (!alloc->kernel) {
        u32 status = nv_rs_rmapi_os_kernel_map(token, total);
        if (status)
            return status;
    }
    memcpy(out, (u8 *)alloc->kernel + offset, length);
    return 0;
}

/* Returns the current userspace process TGID for NV_CHANNEL_ALLOC_PARAMS.ProcessID. */
u32 nv_rs_current_tgid(void)
{
    return (u32)current->tgid;
}

/* Effective uid of the current process for RM share-policy checks (stock NV_CURRENT_EUID,
 * osGetSecurityToken). */
u32 nv_rs_current_euid(void);
u32 nv_rs_current_euid(void)
{
    return (u32)__kuid_val(current_euid());
}

/* F10: principal key combining user-namespace inum and euid so non-admin quotas cannot be
 * bypassed by opening extra control fds or forking, without merging distinct containers. */
u64 nv_rs_rmapi_caller_principal(void)
{
    u32 ns_inum = 0;
#ifdef CONFIG_USER_NS
    struct user_namespace *uns = current_user_ns();
    if (uns)
        ns_inum = uns->ns.inum;
#endif
    return ((u64)ns_inum << 32) | (u64)(u32)__kuid_val(current_euid());
}

/* Resolves the physical address of one 4 KiB page of a 0x3e/0x71 system-memory allocation.
 * Safe to invoke from UVM (under nv_rs_uvm_lock) as well as RMAPI (under nv_rs_rmapi_lock). */
u32 nv_rs_rmapi_os_page_phys(u64 token, u64 page_index, u64 *phys)
{
    struct nv_rs_rmapi_alloc *alloc;
    u32 status = NV_RS_STATUS_INVALID_ARGUMENT;

    if (!phys)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    if (alloc && page_index < alloc->count) {
        *phys = (u64)page_to_phys(alloc->pages[page_index]);
        status = 0;
    }
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return status;
}

/* Resolves `count` contiguous 4 KiB pages [start_page, start_page + count) of a 0x3e/0x71
 * system-memory allocation under a single hash-table lock acquisition. */
int nv_rs_rmapi_os_pages_phys(u64 token, u64 start_page, u64 *out_phys, u64 count)
{
    struct nv_rs_rmapi_alloc *alloc;
    u64 i;
    int status = NV_RS_STATUS_INVALID_ARGUMENT;

    if (!count)
        return 0;
    if (!out_phys)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    if (alloc && start_page <= alloc->count && count <= alloc->count - start_page) {
        for (i = 0; i < count; i++)
            out_phys[i] = (u64)page_to_phys(alloc->pages[start_page + i]);
        status = 0;
    }
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return status;
}

/* Part A (uvm_node.rs map_external, with sysmem_large_pte=2 or gsp_debug only): true when the
 * allocation behind `token` is one nv_alloc_pages made write-back, the kind that takes order-9
 * blocks at sysmem_large_pte=2 when it is 512 pages or more. Pinned user pages, and uncached
 * or write-combined allocations, are not. It names the maps the 95 % rule counts. */
bool nv_rs_rmapi_os_pages_chunk_eligible(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    bool eligible;

    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    eligible = alloc && !alloc->user_pinned && alloc->cache == 0;
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return eligible;
}

/* F1: reports whether `token` backs a 0x71 user-pinned allocation (refused by 0x4e). */
bool nv_rs_rmapi_os_token_is_user_pinned(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    bool pinned;

    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    pinned = alloc && alloc->user_pinned;
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return pinned;
}

/* F3: reports whether `token` backs a read-only 0x71 user-pinned allocation. */
bool nv_rs_rmapi_os_token_is_read_only_user_pinned(u64 token)
{
    struct nv_rs_rmapi_alloc *alloc;
    bool ro_pinned;

    spin_lock(&nv_rs_rmapi_alloc_ht_lock);
    alloc = nv_rs_rmapi_alloc_find_locked(token);
    ro_pinned = alloc && alloc->user_pinned && !alloc->writable;
    spin_unlock(&nv_rs_rmapi_alloc_ht_lock);
    return ro_pinned;
}

/* nv_alloc_user_mapping: the physical address of the page plus the offset in it. */
u32 nv_rs_rmapi_os_user_map(u64 token, u64 page_index, u32 page_offset, u64 *address)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    if (!alloc || alloc->rm_freed || page_index >= alloc->count || page_offset >= PAGE_SIZE)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    alloc->last_user_map_idx = page_index;
    *address = (u64)page_to_phys(alloc->pages[page_index]) + page_offset;
    return 0;
}

/* os_match_mmap_offset: the page of the allocation at this physical address. */
u32 nv_rs_rmapi_os_match_offset(u64 token, u64 address, u64 *page_index)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    u64 index;
    if (!alloc || alloc->rm_freed)
        return NV_RS_STATUS_OBJECT_NOT_FOUND;
    if (alloc->last_user_map_idx < alloc->count &&
        (u64)page_to_phys(alloc->pages[alloc->last_user_map_idx]) == address) {
        *page_index = alloc->last_user_map_idx;
        return 0;
    }
    for (index = 0; index < alloc->count; index++) {
        if ((u64)page_to_phys(alloc->pages[index]) == address) {
            *page_index = index;
            return 0;
        }
    }
    return NV_RS_STATUS_OBJECT_NOT_FOUND;
}

/* nv_add_mapping_context_to_file for system memory: the descriptor must name a file of
 * this driver's control node (INVALID_ARGUMENT otherwise, as for a closed descriptor), and
 * a file takes one context for its lifetime (STATE_IN_USE). The file is only looked at
 * here; fput of a user task defers the final release, which takes nv_rs_rmapi_lock. */
u32 nv_rs_rmapi_os_add_context(s32 descriptor, u32 protection, u64 token, u64 page_index,
                               u32 caching)
{
    struct nv_rs_rmapi_alloc *alloc = nv_rs_rmapi_alloc_find(token);
    struct nv_rs_rmapi_file *context;
    struct file *target = fget(descriptor);
    u32 status = 0;
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if ((target->f_op != &nv_rs_rmapi_operations && target->f_op != &nv_rs_rmapi_gpu_operations) ||
        !alloc || alloc->rm_freed || page_index >= alloc->count) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (alloc->user_pinned && !alloc->writable && (protection & 2)) {
        status = NV_RS_STATUS_INSUFFICIENT_PERMISSIONS;
    } else if (context->mapping.valid) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else {
        alloc->users++;
        context->mapping.alloc = alloc;
        context->mapping.page_index = page_index;
        context->mapping.protection = protection;
        context->mapping.caching = caching;
        smp_store_release(&context->mapping.valid, 1);
    }
    fput(target);
    return status;
}

/* The Rust gpu_id of a device node (gpuGenerate32BitId: domain, bus, slot; see
 * nv_rs_rmapi_gpu_add), or ~0 without a PCI device. */
static u32 nv_rs_rmapi_node_gpu_id(const struct nv_rs_rmapi_gpu_node *node)
{
    if (!node->pdev || !node->pdev->bus)
        return ~0U;
    return ((u32)pci_domain_nr(node->pdev->bus) & 0xffffU) << 16 |
           (u32)node->pdev->bus->number << 8 | (u32)PCI_SLOT(node->pdev->devfn);
}

/* BAR1 physical base and size of the listed GPU gpu_id, for per-GPU VRAM slabs
 * (chan_vram_pool.rs) and the UVM page-table VRAM pool (uvm_node.rs VidPtPool). The node's
 * values are those of the PCI resource when the GPU was added; they are used only while the
 * live resource still says the same. Returns 0 or -ENODEV. Caller holds nv_rs_rmapi_lock. */
int nv_rs_rmapi_gpu_bar1(u32 gpu_id, u64 *phys_out, u64 *size_out);
int nv_rs_rmapi_gpu_bar1(u32 gpu_id, u64 *phys_out, u64 *size_out)
{
    int gpu;
    lockdep_assert_held(&nv_rs_rmapi_lock);
    if (!phys_out || !size_out)
        return -EINVAL;
    for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++) {
        const struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[gpu];
        if (!node->pdev || nv_rs_rmapi_node_gpu_id(node) != gpu_id)
            continue;
        /* A node being removed keeps BAR1 for its session-end unload scrub while the device
         * is present (rmapi_bar1_rule.h, F18). */
        if (!nv_rs_rmapi_bar1_node_usable(node->live, node->removing,
                                          node->live || (node->removing &&
                                                         pci_device_is_present(node->pdev))))
            continue;
        if (!node->bar1 || !node->bar1_size ||
            (u64)pci_resource_start(node->pdev, 1) != node->bar1 ||
            (u64)pci_resource_len(node->pdev, 1) != node->bar1_size)
            return -ENODEV;
        *phys_out = node->bar1;
        *size_out = node->bar1_size;
        return 0;
    }
    return -ENODEV;
}

/* Attaches a BAR0 IO mapping context (0xc361 VOLTA_USERMODE_A or 0x90e6
 * GF100_SUBDEVICE_MASTER) to a device-node file and returns BAR0 + offset. The file must be
 * a device node of the GPU the object belongs to (nv-usermap.c:72: a mapping through
 * another GPU's file is NV_ERR_INVALID_ARGUMENT); checked here, under the same fget as the
 * mapping, so the descriptor cannot be swapped in between. */
u32 nv_rs_rmapi_os_map_register(u32 gpu_id, u64 offset, u64 length, bool write_only,
                                s32 descriptor, u64 *address)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    struct nv_rs_rmapi_gpu_node *node;
    u32 status = 0;
    if (!address || !length || ((offset | length) & ~PAGE_MASK))
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (target->f_op != &nv_rs_rmapi_gpu_operations || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (context->mapping.valid) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else {
        node = &nv_rs_rmapi_gpu_nodes[context->gpu];
        if (!node->live || node->generation != context->generation || !node->bar0 ||
            nv_rs_rmapi_node_gpu_id(node) != gpu_id ||
            offset > node->bar0_size || length > node->bar0_size - offset) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            context->mapping.alloc = NULL;
            context->mapping.is_io = true;
            context->mapping.io_phys = node->bar0 + offset;
            context->mapping.io_bytes = length;
            context->mapping.protection = write_only ? 2 : 1;
            context->mapping.caching = 6;
            *address = node->bar0 + offset;
            smp_store_release(&context->mapping.valid, 1);
        }
    }
    fput(target);
    return status;
}

/* Attaches a BAR1 video-memory IO mapping context (0x40 video memory / USERD) to a
 * device-node file and returns BAR1 + offset. Sub-page lengths/offsets (e.g. 0x200-byte
 * Volta USERD) are rounded to enclosing pages for remap_pfn_range while returning the exact
 * BAR1 physical offset to the caller. */
u32 nv_rs_rmapi_os_map_video(u32 gpu_id, u64 offset, u64 length, u32 protection,
                             s32 descriptor, u64 *address)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    struct nv_rs_rmapi_gpu_node *node;
    u64 aligned_off, aligned_len;
    u32 status = 0;
    if (!address || !length)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    aligned_off = offset & PAGE_MASK;
    aligned_len = PAGE_ALIGN((offset & ~PAGE_MASK) + length);
    if (!aligned_len)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    target = fget(descriptor);
    if (!target)
        return NV_RS_STATUS_INVALID_ARGUMENT;
    context = target->private_data;
    if (target->f_op != &nv_rs_rmapi_gpu_operations || !context || context->gpu < 0 ||
        context->gpu >= NV_RS_RMAPI_MAX_GPUS) {
        status = NV_RS_STATUS_INVALID_ARGUMENT;
    } else if (context->mapping.valid) {
        status = NV_RS_STATUS_STATE_IN_USE;
    } else {
        node = &nv_rs_rmapi_gpu_nodes[context->gpu];
        /* The VRAM must belong to this file's GPU (nv-usermap.c:72). */
        if (!node->live || node->generation != context->generation || !node->bar1 ||
            nv_rs_rmapi_node_gpu_id(node) != gpu_id ||
            aligned_off > node->bar1_size || aligned_len > node->bar1_size - aligned_off) {
            status = NV_RS_STATUS_INVALID_ARGUMENT;
        } else {
            context->mapping.alloc = NULL;
            context->mapping.is_io = true;
            context->mapping.is_bar1 = true;
            context->mapping.io_phys = node->bar1 + aligned_off;
            context->mapping.io_bytes = aligned_len;
            context->mapping.protection = nv_rs_rmapi_bar1_normalize_prot(protection);
            context->mapping.caching = 2;
            /* Pages are inserted at fault time (vmf_insert_pfn_prot), which takes the
             * memory type from the PAT reservation: reserve write-combining for the
             * context's range, as io_remap_pfn_range did implicitly. Without it the
             * mapping still works, uncached. Released with the file. */
            context->mapping.wc_reserved =
                arch_io_reserve_memtype_wc(context->mapping.io_phys, aligned_len) == 0;
            *address = node->bar1 + offset;
            /* Increment nv_rs_bar1_active_mappings under nv_rs_rmapi_mmap_lock with a
             * full barrier before publishing valid = 1 so any concurrent revoke_bar1
             * observes count > 0. */
            mutex_lock(&nv_rs_rmapi_mmap_lock);
            context->mapping.revoked = false;
            context->mapping.bar1_counted = true;
            atomic_inc(&nv_rs_bar1_active_mappings);
            smp_mb__after_atomic();
            smp_store_release(&context->mapping.valid, 1);
            mutex_unlock(&nv_rs_rmapi_mmap_lock);
        }
    }
    fput(target);
    return status;
}

/* The release of GPU-cacheable system memory. The original writes 1 to the BAR0
 * registers 0x70000, 0x70010 and 0x70004 and polls each; that needs the GPU's register
 * mapping, which these nodes do not have. Counted, nothing else. */
void nv_rs_rmapi_os_flush_gpu_cache(void)
{
    nv_rs_rmapi_gpu_cache_flushes++;
}

/* Resolves a POSIX fd belonging to the calling process to the `owner` token of the
 * `/dev/nvidiactl` file it refers to, or 0 if invalid or not a control node file.
 * Caller holds nv_rs_rmapi_lock, preventing concurrent release of that owner. */
u64 nv_rs_rmapi_os_ctl_fd_owner(s32 descriptor)
{
    struct file *target;
    struct nv_rs_rmapi_file *context;
    u64 owner = 0;
    if (descriptor < 0)
        return 0;
    target = fget(descriptor);
    if (target) {
        context = target->private_data;
        if (target->f_op == &nv_rs_rmapi_operations && context && context->gpu < 0)
            owner = context->owner;
        fput(target);
    }
    return owner;
}

static int nv_rs_rmapi_open(struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_file *context = nv_rs_rmapi_context(-1);
    if (!context)
        return -ENOMEM;
    file->private_data = context;
    return nonseekable_open(inode, file);
}

/* The registers the original's attach and copy-engine load read for the controls this node
 * answers (the Rust side lists them: the fuse and Jtag status words and the eleven PCE-LCE
 * mapping words of the copy engines). Read once per GPU, at the first
 * open of its device node, through the reader the PCI driver registered. Nothing is
 * written. A failed or missing read leaves the dependent control unavailable. Caller
 * holds nv_rs_rmapi_lock, which also keeps the GPU from being removed meanwhile. */
static void nv_rs_rmapi_read_attach_registers(struct nv_rs_rmapi_gpu_node *node, int gpu)
{
    u32 values[NV_RS_RMAPI_ATTACH_REGISTERS];
    u32 count = nv_rs_rmapi_attach_register_count(), index;
    if (!node->read32 || count > NV_RS_RMAPI_ATTACH_REGISTERS ||
        !nv_rs_rmapi_gpu_needs_registers(nv_rs_rmapi_state, gpu))
        return;
    for (index = 0; index < count; index++) {
        if (node->read32(node->cookie, nv_rs_rmapi_attach_register(index), &values[index]))
            return;
    }
    nv_rs_rmapi_gpu_attach_registers(nv_rs_rmapi_state, gpu, values, count);
}

static u32 nv_rs_errno_to_nv_status(int err)
{
    switch (err) {
    case 0:
        return 0;
    case -ETIMEDOUT:
        return 0x65U; /* NV_ERR_TIMEOUT */
    case -ENOMEM:
        return 0x51U; /* NV_ERR_NO_MEMORY */
    case -ENODEV:
        return 0x0fU; /* NV_ERR_GPU_IS_LOST */
    default:
        return 0x59U; /* NV_ERR_OPERATING_SYSTEM */
    }
}

/* Device node. The open succeeds without engine initialization and attaches the GPU: it is
 * then listed as attached and device objects can be made on it, but only the controls that
 * need no engine state answer (see the implementation notes). The original runs the whole
 * adapter initialization here and fails the open without it. */
static int nv_rs_rmapi_gpu_open_file(struct inode *inode, struct file *file)
{
    /* misc_open left the miscdevice in private_data. */
    struct nv_rs_rmapi_gpu_node *node =
        container_of(file->private_data, struct nv_rs_rmapi_gpu_node, misc);
    int gpu = (int)(node - nv_rs_rmapi_gpu_nodes);
    struct nv_rs_rmapi_file *context = nv_rs_rmapi_context(gpu);
    struct nv_rs_gpu_owner *owner = NULL;
    u64 open_gen;
    int result;
    if (!context)
        return -ENOMEM;
    mutex_lock(&nv_rs_rmapi_lock);
    open_gen = node->generation;
    if (node->live && node->owner) {
        owner = node->owner;
        atomic_inc(&node->runtime_start_users);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (owner) {
        result = nv_rs_runtime_engines() ? nv_rs_gpu_owner_runtime_start(owner) : 0;
        if (atomic_dec_and_test(&node->runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
        if (result) {
            mutex_lock(&nv_rs_rmapi_lock);
            if (node->live && node->generation == open_gen)
                nv_rs_rmapi_gpu_set_status(nv_rs_rmapi_state, (u32)gpu,
                                           nv_rs_errno_to_nv_status(result));
            mutex_unlock(&nv_rs_rmapi_lock);
            nv_rs_rmapi_context_free(context);
            return result;
        }
    }
    mutex_lock(&nv_rs_rmapi_lock);
    result = (node->live && node->generation == open_gen)
                 ? nv_rs_rmapi_gpu_open(nv_rs_rmapi_state, gpu)
                 : -ENODEV;
    context->generation = node->generation;
    if (!result)
        nv_rs_rmapi_read_attach_registers(node, gpu);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (result) {
        nv_rs_rmapi_context_free(context);
        return result;
    }
    /* Per-file address_space for mapping revocation (stock nv_init_mapping_revocation). */
    address_space_init_once(&context->space);
    context->space.host = inode;
    context->space.a_ops = inode->i_mapping->a_ops;
    file->f_mapping = &context->space;
    context->has_space = true;
    file->private_data = context;
    return nonseekable_open(inode, file);
}

static int nv_rs_rmapi_release(struct inode *inode, struct file *file)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct file *control;
    (void)inode;
    mutex_lock(&nv_rs_rmapi_lock);
    nv_rs_rmapi_close(nv_rs_rmapi_state, context->owner);
    if (context->gpu >= 0 && nv_rs_rmapi_gpu_nodes[context->gpu].live &&
        nv_rs_rmapi_gpu_nodes[context->gpu].generation == context->generation)
        nv_rs_rmapi_gpu_release(nv_rs_rmapi_state, context->gpu);
    /* No mapping of this file is left (a mapping holds the file): its context goes. */
    if (context->mapping.valid && !context->mapping.is_io && context->mapping.alloc)
        nv_rs_rmapi_alloc_put(context->mapping.alloc);
    if (context->mapping.valid && context->mapping.is_bar1) {
        mutex_lock(&nv_rs_rmapi_mmap_lock);
        if (context->mapping.bar1_counted) {
            context->mapping.bar1_counted = false;
            atomic_dec(&nv_rs_bar1_active_mappings);
        }
        mutex_unlock(&nv_rs_rmapi_mmap_lock);
    }
    if (context->mapping.valid && context->mapping.wc_reserved)
        arch_io_free_memtype_wc(context->mapping.io_phys, context->mapping.io_bytes);
    control = context->control;
    /* Leaves the file list under nv_rs_rmapi_lock: nv_rs_rmapi_revoke_bar1 (which runs
     * under it) may use a listed context's address_space after dropping the list lock. */
    nv_rs_rmapi_context_free(context);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (control)
        fput(control);
    /* Return pooled system pages to the OS after client teardown (both control-fd
     * and per-GPU device-fd closes run through here), outside nv_rs_rmapi_lock. */
    nv_rs_rmapi_trim_page_pools_on_client_close();
    return 0;
}

/* nv_is_gpu_accessible of the original's open layer: the device nodes the calling process
 * holds open. Runs under the files lock (no sleeping), so it only collects the files'
 * (minor, generation) pairs; nv_rs_rmapi_gpu_access checks them under the node lock. */
struct nv_rs_rmapi_access { u32 seen; unsigned int generation[NV_RS_RMAPI_MAX_GPUS]; };
static int nv_rs_rmapi_match_gpu(const void *cookie, struct file *file, unsigned int fd)
{
    struct nv_rs_rmapi_access *access = (struct nv_rs_rmapi_access *)cookie;
    (void)fd;
    if (file->f_op == &nv_rs_rmapi_gpu_operations) {
        struct nv_rs_rmapi_file *context = file->private_data;
        /* private_data still holds the miscdevice while the open is in progress. */
        if (context && context->owner == (u64)(unsigned long)context &&
            !(access->seen & (1u << context->gpu))) {
            access->seen |= 1u << context->gpu;
            access->generation[context->gpu] = context->generation;
        }
    }
    return 0;
}

/* Mask of the minor numbers of live device nodes the calling process holds open. Call with
 * nv_rs_rmapi_lock held. */
static u32 nv_rs_rmapi_gpu_access(const struct nv_rs_rmapi_access *access)
{
    u32 mask = 0;
    int gpu;
    for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++)
        if ((access->seen & (1u << gpu)) && nv_rs_rmapi_gpu_nodes[gpu].live &&
            nv_rs_rmapi_gpu_nodes[gpu].generation == access->generation[gpu])
            mask |= 1u << gpu;
    return mask;
}

/* NV_ESC_RM_GET_EVENT_DATA (0x52): 16-byte NVOS41_PARAMETERS { u64 pEvent; u32 MoreEvents; u32 status; } */
static int nv_rs_rmapi_get_event_data(struct file *file, u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    u64 p_event = 0;
    u32 more_events = 0;
    u32 status = 0x00000059U; /* NV_ERR_OPERATING_SYSTEM */
    u32 h_object = 0, notify_index = 0, info32 = 0;
    u16 info16 = 0;
    bool got = false, more = false;
    unsigned long flags;

    if (size != 16U)
        return -EINVAL;

    memcpy(&p_event, top, sizeof(p_event));

    spin_lock_irqsave(&context->event_lock, flags);
    if (context->event_head != context->event_tail) {
        struct nv_rs_queued_event *ev = &context->events[context->event_head];
        h_object = ev->h_object;
        notify_index = ev->notify_index;
        info32 = ev->info32;
        info16 = ev->info16;
        context->event_head = (u16)((context->event_head + 1U) % NV_RS_MAX_QUEUED_EVENTS);
        more = (context->event_head != context->event_tail);
        got = true;
    }
    spin_unlock_irqrestore(&context->event_lock, flags);

    if (got) {
        u8 ev_buf[16];
        memset(ev_buf, 0, sizeof(ev_buf));
        memcpy(ev_buf + 0, &h_object, 4);
        memcpy(ev_buf + 4, &notify_index, 4);
        memcpy(ev_buf + 8, &info32, 4);
        memcpy(ev_buf + 12, &info16, 2);
        if (!p_event || copy_to_user(u64_to_user_ptr(p_event), ev_buf, sizeof(ev_buf))) {
            status = 0x0000001eU; /* NV_ERR_INVALID_ADDRESS */
        } else {
            more_events = more ? 1U : 0U;
            status = 0U; /* NV_OK */
        }
    }

    memcpy(top + 8, &more_events, sizeof(more_events));
    memcpy(top + 12, &status, sizeof(status));
    return 0;
}

/* NV_ESC_REGISTER_FD: associates a control file with the calling file. */
static int nv_rs_rmapi_register(struct file *file, const u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data, *target_context = NULL;
    struct file *target;
    s32 fd;
    u32 status;
    if (size != sizeof(fd))
        return -EINVAL;
    memcpy(&fd, top, sizeof(fd));
    target = fget(fd);
    if (target && target->f_op == &nv_rs_rmapi_operations)
        target_context = target->private_data;
    mutex_lock(&nv_rs_rmapi_lock);
    status = nv_rs_rmapi_register_fd(context->control != NULL, target_context != NULL,
                                     target_context && target_context->control != NULL,
                                     target == file);
    if (!status) {
        context->control = target;
        target = NULL;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (target)
        fput(target);
    /* rm_ioctl's non-zero result becomes -EINVAL; the block goes back unchanged. */
    return status ? -EINVAL : 0;
}

/* NV_ESC_QUERY_DEVICE_INTR (0xd5): 8-byte { u32 intrStatus; u32 status; } */
static int nv_rs_rmapi_query_device_intr(struct file *file, u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    u32 intr = 0, status = 0;

    if (size != 8)
        return -EINVAL;
    mutex_lock(&nv_rs_rmapi_lock);
    if (context->gpu >= 0 && context->gpu < NV_RS_RMAPI_MAX_GPUS) {
        struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[context->gpu];
        if (node->live && node->read32)
            (void)node->read32(node->cookie, 0x100, &intr);
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    memcpy(top, &intr, sizeof(intr));
    memcpy(top + 4, &status, sizeof(status));
    return 0;
}

/* NV_ESC_SET_NUMA_STATUS (0xd8): 4-byte { s32 status; } */
static int nv_rs_rmapi_set_numa_status(struct file *file, const u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    s32 st = 0;

    if (size != 4)
        return -EINVAL;
    memcpy(&st, top, sizeof(st));
    if (st < 0 || st > 5)
        return -EINVAL;
    mutex_lock(&nv_rs_rmapi_lock);
    if (context->gpu >= 0 && context->gpu < NV_RS_RMAPI_MAX_GPUS &&
        nv_rs_rmapi_gpu_nodes[context->gpu].live)
        nv_rs_rmapi_gpu_nodes[context->gpu].numa_status = st;
    mutex_unlock(&nv_rs_rmapi_lock);
    return 0;
}

/*
 * NV_ESC_EXPORT_TO_DMABUF_FD is off by default and must stay off on any machine where
 * userspace is not fully trusted. The current export ignores hClient and handles[] and
 * treats offsets[0] as a raw BAR1 offset; BAR1 is in physical mode, so that is a raw VRAM
 * address bounded only by the BAR1 size, with no reference on any memory object and no
 * P2P admission check. A correct implementation (nv-dmabuf.c:373-463, nv_dma_buf_create /
 * nv_dma_buf_reuse) must, for every handles[i]: resolve it under the caller's own client
 * (owner check), require a video-memory object on this fd's GPU, bound offsets[i] + sizes[i]
 * against that allocation, take a reference that keeps the VRAM allocated until the dma-buf
 * is released (and revoke importers on free), and apply the P2P admission policy for every
 * importing device before handing out bus addresses.
 * Neither the peer-path admission guard (p2p_pair_admitted) nor any chip check covers this
 * export: with the parameter set it exports raw BAR1 ranges on any chip, GB202 included.
 * Proper dmabuf P2P requires per-handle bounds checking, refcounting, and revocation.
 */
static bool dmabuf_export_raw_bar1;
module_param(dmabuf_export_raw_bar1, bool, 0444);
MODULE_PARM_DESC(dmabuf_export_raw_bar1,
                 "UNSAFE: allow NV_ESC_EXPORT_TO_DMABUF_FD with raw, unchecked BAR1/VRAM offsets (default 0 = NV_ERR_NOT_SUPPORTED)");

/* NV_ESC_EXPORT_TO_DMABUF_FD (0xd9): stock-ABI dma-buf export backed by BAR1 P2PDMA.
 * Layout verified against stock 580.178.04 nv_ioctl_export_to_dma_buf_fd_t (2608 bytes):
 *   off 0:    s32 fd (OUT)
 *   off 24:   u64 totalSize (IN)
 *   off 552:  u64 offsets[128] (IN)
 *   off 1576: u64 sizes[128] (IN)
 *   off 2600: u32 status (OUT) */
static int nv_rs_rmapi_export_dmabuf(struct file *file, u8 *top, size_t size)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct pci_dev *pdev = NULL;
    u64 total_size = 0, offset0 = 0, size0 = 0, export_size;
    s32 fd = -1;
    u32 status = 0x0000001fu; /* NV_ERR_INVALID_ARGUMENT */
    int gpu;

    if (size != NV_RS_DMABUF_EXPORT_IOCTL_SIZE)
        return -EINVAL;
    if (!dmabuf_export_raw_bar1) {
        /* As stock without CONFIG_DMA_SHARED_BUFFER (nv-dmabuf.c:1782): params->status =
         * NV_ERR_NOT_SUPPORTED, ioctl result 0, fd left as the caller passed it. */
        status = 0x00000056u; /* NV_ERR_NOT_SUPPORTED */
        memcpy(top + 2600, &status, sizeof(status));
        return 0;
    }

    memcpy(&total_size, top + 24, sizeof(total_size));
    memcpy(&offset0, top + 552, sizeof(offset0));
    memcpy(&size0, top + 1576, sizeof(size0));
    export_size = size0 ? size0 : total_size;

    mutex_lock(&nv_rs_rmapi_lock);
    gpu = context->gpu;
    if (gpu >= 0 && gpu < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[gpu].live) {
        pdev = nv_rs_rmapi_gpu_nodes[gpu].pdev;
    } else {
        for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++) {
            if (nv_rs_rmapi_gpu_nodes[gpu].live && nv_rs_rmapi_gpu_nodes[gpu].pdev) {
                pdev = nv_rs_rmapi_gpu_nodes[gpu].pdev;
                break;
            }
        }
    }
    if (pdev)
        pci_dev_get(pdev);
    mutex_unlock(&nv_rs_rmapi_lock);

    if (pdev && export_size > 0) {
        int res = nv_rs_dmabuf_export_bar1_fd(pdev, offset0, export_size);
        if (res >= 0) {
            fd = res;
            status = 0;
        }
    }
    if (pdev)
        pci_dev_put(pdev);

    memcpy(top, &fd, sizeof(fd));
    memcpy(top + 2600, &status, sizeof(status));
    return 0;
}

static long nv_rs_rmapi_ioctl(struct file *file, unsigned int command, unsigned long argument)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    struct nv_rs_request request;
    struct nv_rs_xfer xfer;
    struct nv_rs_rmapi_write writes[3];
    void __user *user;
    u8 top_inline[128], params_inline[128];
    u8 *top, *params = NULL, *nested = NULL;
    u64 address = 0, owner = context->owner, nested_in = 0, nested_out = 0;
    size_t length = 0, nested_len = 0;
    u32 write_count = 0, index;
    bool admin = capable(CAP_SYS_ADMIN), nice = false,
         control_node = context->gpu < 0;
    struct nv_rs_rmapi_access access = { 0 };
    struct nv_rs_prepin prepin = { 0 };
    bool prepin_on = false;
    u32 gpu_access;
    int result, step;

    result = nv_rs_plan(command, argument, NULL, &request);
    if (result == 1) {
        if (copy_from_user(&xfer, (void __user *)argument, sizeof(xfer)))
            return -EFAULT;
        result = nv_rs_plan(command, argument, &xfer, &request);
    }
    if (result)
        return result;
    /* CAP_SYS_NICE (RS_ACCESS_NICE) is read only for an NV_ESC_RM_CONTROL (0x2a) from a caller
     * without CAP_SYS_ADMIN (check_control_flags_and_rights): ask for it only then, as stock
     * asks osCheckAccess(RS_ACCESS_NICE) only for a control that requires it, instead of on
     * every RM ioctl. */
    if (request.command == 0x2a && !admin)
        nice = capable(CAP_SYS_NICE);
    user = u64_to_user_ptr(request.pointer);
    top = request.size <= sizeof(top_inline)
              ? top_inline
              : kmalloc(request.size, GFP_KERNEL);
    if (!top)
        return -ENOMEM;
    if (copy_from_user(top, user, request.size)) {
        if (top != top_inline)
            kfree(top);
        return -EFAULT;
    }
    if (request.command == NV_RS_ESC_RM_GET_EVENT_DATA) {
        result = nv_rs_rmapi_get_event_data(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_REGISTER_FD) {
        result = nv_rs_rmapi_register(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_QUERY_DEVICE_INTR) {
        result = nv_rs_rmapi_query_device_intr(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_SET_NUMA_STATUS) {
        result = nv_rs_rmapi_set_numa_status(file, top, request.size);
        goto copy_top;
    }
    if (request.command == NV_RS_ESC_EXPORT_TO_DMABUF_FD) {
        result = nv_rs_rmapi_export_dmabuf(file, top, request.size);
        goto copy_top;
    }
    /* lazy_gpu_access=1: only an NV01_DEVICE_0 allocation reads the mask; every other request
     * gets NV_RS_GPU_ACCESS_NOT_COLLECTED, the empty one (rmapi_prepin.h). */
    if (!nv_rs_lazy_gpu_access_on() ||
        nv_rs_rmapi_gpu_access_wanted(request.command, top, request.size))
        iterate_fd(current->files, 0, nv_rs_rmapi_match_gpu, &access);
    if (nv_rs_rmapi_ioctl_lock()) {
        if (top != top_inline)
            kfree(top);
        return -ERESTARTSYS;
    }
    /* A file that registered a control file acts for it (RmIoctl: clientOSInfo is
     * nvfp->ctl_nvfp when set), so that an event object can be made through a device file
     * under a client of the control file. The association is written once under this lock
     * and the control file is held until release. The OS event escapes are handled in
     * front of that (rm_ioctl) and record the calling file itself. */
    if (context->control && request.command != NV_RS_ESC_ALLOC_OS_EVENT &&
        request.command != NV_RS_ESC_FREE_OS_EVENT)
        owner = ((struct nv_rs_rmapi_file *)context->control->private_data)->owner;
    gpu_access = nv_rs_rmapi_gpu_access(&access);
    step = nv_rs_rmapi_prepare(nv_rs_rmapi_state, owner, admin, nice, control_node,
                               gpu_access, request.command, top, request.size, &address,
                               &length, &result);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (step < 0) {
        result = step;
        goto out;
    }
    if (step == 1)
        goto copy_top;
    /* pin_mode=1: the pages of a class 0x71 NV_ESC_RM_ALLOC_MEMORY are pinned here, with no
     * lock held. From here on every exit goes through out:, which releases a pin the RM call
     * did not take (rmapi_prepin.h). */
    prepin_on = nv_rs_pin_mode_on();
    if (prepin_on)
        nv_rs_prepin_ioctl_begin(&prepin, request.command, control_node, top, request.size);
    if (length) {
        params = length <= sizeof(params_inline)
                     ? params_inline
                     : kvmalloc(length, GFP_KERNEL);
        if (!params) {
            result = -ENOMEM;
            goto out;
        }
        if (copy_from_user(params, u64_to_user_ptr(address), length)) {
            result = nv_rs_rmapi_copy_fault(request.command, top, request.size, false);
            length = 0;
            goto copy_top;
        }
        if (nv_rs_rmapi_nested_plan(top, request.size, params, length, &nested_in, &nested_out,
                                    &nested_len) == 1 && nested_len) {
            /* Zeroed: the nested buffer is copied back to user memory whatever the
             * handler wrote, so no byte of it may be stale kernel heap. */
            nested = kvzalloc(nested_len, GFP_KERNEL);
            if (!nested) {
                result = -ENOMEM;
                goto out;
            }
            if (nested_in && copy_from_user(nested, u64_to_user_ptr(nested_in), nested_len)) {
                result = nv_rs_rmapi_copy_fault(request.command, top, request.size, false);
                length = 0;
                nested_len = 0;
                goto copy_top;
            }
        }
    }
    if (nv_rs_rmapi_ioctl_lock()) {
        result = -ERESTARTSYS;
        goto out;
    }
    /* A large 0x40 hand-out that only the BAR1 CPU path can scrub would hold this lock for
     * seconds: its range is carved and zeroed here with the lock dropped, and the allocation
     * below then takes it as clean memory. The range stays carved for the plan meanwhile,
     * and every window rechecks the GPU's session (rmapi_node.rs nv_rs_fb_prescrub_plan). */
    {
        u64 prescrub[NV_RS_FB_PRESCRUB_WORDS];

        if (nv_rs_fb_prescrub_plan(nv_rs_rmapi_state, owner, request.command, top,
                                   request.size, params, length, prescrub)) {
            bool zeroed;

            mutex_unlock(&nv_rs_rmapi_lock);
            zeroed = nv_rs_fb_prescrub_run(prescrub);
            nv_rs_rmapi_ioctl_relock();
            nv_rs_fb_prescrub_finish(prescrub, zeroed);
        }
    }
    /* The lock was dropped for the user copy (and maybe for a prescrub): a GPU may have left
     * meanwhile. */
    if (!admin && nv_rs_unpriv_profiling()) {
        if (request.command == 0x2a && request.size >= 12) {
            u32 ctrl_cmd = *(u32 *)(top + 8);
            u32 cls = ctrl_cmd >> 16;
            u32 cat = ctrl_cmd >> 8;
            if (cat == 0x208020u || cat == 0x208030u ||
                cls == 0xb0ccu || cls == 0xb1ccu || cls == 0xb2ccu)
                admin = true;
        } else if (request.command == 0x2b && request.size >= 16) {
            u32 hclass = *(u32 *)(top + 12);
            if (hclass == 0xb0ccu || hclass == 0xb1ccu || hclass == 0xb2ccu)
                admin = true;
        }
    }
    gpu_access = nv_rs_rmapi_gpu_access(&access);
    if (prepin_on && prepin.record)
        nv_rs_prepin_current = &prepin;
    result = nv_rs_rmapi_execute(nv_rs_rmapi_state, owner, admin, nice, control_node,
                                 gpu_access, request.command, top, request.size, params, length,
                                 nested, nested_len, writes, &write_count);
    if (prepin_on)
        nv_rs_prepin_current = NULL;
    mutex_unlock(&nv_rs_rmapi_lock);
    if (nv_rs_runtime_engines() && result != 0)
        pr_info_ratelimited("nvidia_rs: rt RM_ESC cmd=0x%x size=0x%x rc=%d\n",
                            request.command, request.size, result);
    if (nv_rs_runtime_engines() && result == 0) {
        if (request.command == 0x2b && request.size >= 0x20) {
            u32 hclass = *(u32 *)(top + 12);
            u32 st = request.size >= 0x30 ? *(u32 *)(top + 40) : *(u32 *)(top + 28);
            if (st != 0)
                pr_info_ratelimited("nvidia_rs: rt RM_ALLOC class=0x%x status=0x%x\n", hclass, st);
        } else if (request.command == 0x2a && request.size >= 0x20) {
            u32 cmd = *(u32 *)(top + 8);
            u32 psize = *(u32 *)(top + 24);
            u32 st = *(u32 *)(top + 28);
            if (st != 0 && cmd != 0x2080182a && (unlikely(gsp_debug) || st != 0x56)) {
                u32 p0 = (params && length >= 4) ? *(u32 *)params : 0;
                pr_info_ratelimited("nvidia_rs: rt RM_CONTROL cmd=0x%x status=0x%x size=%u plen=%zu p0=0x%x\n",
                                    cmd, st, psize, length, p0);
            }
        }
    }
    for (index = 0; index < write_count; index++) {
        if (copy_to_user(u64_to_user_ptr(writes[index].address), writes[index].data,
                         writes[index].length)) {
            nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
            break;
        }
    }
    if (nested_len && copy_to_user(u64_to_user_ptr(nested_out), nested, nested_len))
        nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
    if (length && copy_to_user(u64_to_user_ptr(address), params, length))
        nv_rs_rmapi_copy_fault(request.command, top, request.size, true);
copy_top:
    /* As nvidia_ioctl: the block goes back whatever the result is. */
    if (copy_to_user(user, top, request.size))
        result = -EFAULT;
out:
    if (prepin_on)
        nv_rs_prepin_ioctl_end(&prepin);
    kvfree(nested);
    if (params != params_inline)
        kvfree(params);
    if (top != top_inline)
        kfree(top);
    return result;
}

#ifdef CONFIG_COMPAT
static long nv_rs_rmapi_compat_ioctl(struct file *file, unsigned int command, unsigned long arg)
{
    return nv_rs_rmapi_ioctl(file, command, (unsigned long)compat_ptr(arg));
}
#endif

/* All pages are inserted by mmap; nothing is ever faulted in (nvidia_fault on the
 * control node). */
static vm_fault_t nv_rs_rmapi_fault(struct vm_fault *fault)
{
    (void)fault;
    return VM_FAULT_SIGBUS;
}
static const struct vm_operations_struct nv_rs_rmapi_vm_operations = {
    .fault = nv_rs_rmapi_fault,
};

/* BAR1 (VRAM) pages are inserted on demand, under nv_rs_rmapi_mmap_lock and only while the
 * context is not revoked (stock nvidia_fault, nv-mmap.c:224). A fault can only run on a VMA
 * that is already linked into the file's address_space, so nv_rs_rmapi_revoke_bar1's
 * unmap_mapping_range sees every PTE this inserts: no mapping of freed VRAM survives. */
static vm_fault_t nv_rs_rmapi_io_fault(struct vm_fault *vmf)
{
    struct vm_area_struct *vma = vmf->vma;
    struct nv_rs_rmapi_file *context = vma->vm_file ? vma->vm_file->private_data : NULL;
    vm_fault_t ret = VM_FAULT_SIGBUS;

    if (!context)
        return VM_FAULT_SIGBUS;
    mutex_lock(&nv_rs_rmapi_mmap_lock);
    if (smp_load_acquire(&context->mapping.valid) && context->mapping.is_bar1 &&
        !context->mapping.revoked) {
        u64 max_pages = context->mapping.io_bytes >> PAGE_SHIFT;
        if (!nv_rs_rmapi_bar1_prot_writable(context->mapping.protection) &&
            (vmf->flags & FAULT_FLAG_WRITE)) {
            ret = VM_FAULT_SIGSEGV;
        } else if (vmf->pgoff < max_pages && vma->vm_pgoff < max_pages) {
            u64 vma_pages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
            u64 num_pages = min_t(u64, vma_pages, max_pages - vma->vm_pgoff);
            unsigned long base_pfn =
                (unsigned long)(context->mapping.io_phys >> PAGE_SHIFT) + vma->vm_pgoff;
            unsigned long addr = vma->vm_start;
            u64 i;

            /* Populate the whole BAR1 VMA inside one lock acquisition (matching stock
             * nvidia_fault, nv-mmap.c:292-310). vmf_insert_pfn_prot converts -EBUSY on
             * already-present PTEs to VM_FAULT_NOPAGE, keeping concurrent faults safe. */
            for (i = 0; i < num_pages; i++) {
                ret = vmf_insert_pfn_prot(vma, addr, base_pfn + (unsigned long)i,
                                          vma->vm_page_prot);
                if (ret != VM_FAULT_NOPAGE)
                    break;
                addr += PAGE_SIZE;
                if ((i & 1023ULL) == 1023ULL)
                    cond_resched();
            }
        }
    }
    mutex_unlock(&nv_rs_rmapi_mmap_lock);
    return ret;
}
static const struct vm_operations_struct nv_rs_rmapi_io_vm_operations = {
    .fault = nv_rs_rmapi_io_fault,
};

/* The VRAM range [offset, offset + length) of BAR1 of GPU gpu_id (BAR1 runs in physical
 * mode, so a BAR1 offset is a VRAM address) was freed: every device-node file whose BAR1
 * mapping context overlaps it is revoked (a fresh mmap() of the context fails, a fault
 * gets SIGBUS) and all of that file's user PTEs are zapped (stock nv_revoke_gpu_mappings,
 * nv-mmap.c:786-799). Caller holds nv_rs_rmapi_lock, which keeps the listed contexts
 * alive: nv_rs_rmapi_release removes a context from the list under it. May sleep. */
void nv_rs_rmapi_revoke_bar1(u32 gpu_id, u64 offset, u64 length);
void nv_rs_rmapi_revoke_bar1(u32 gpu_id, u64 offset, u64 length)
{
    struct nv_rs_rmapi_file *ctx;
    unsigned long flags;
    unsigned int revoked_now = 0;
    u64 end = offset + length;

    if (!length)
        return;
    /* Lockless fast-path: ordered against os_map_video atomic_inc + smp_mb__after_atomic
     * before publishing mapping.valid = 1. */
    smp_mb();
    if (atomic_read(&nv_rs_bar1_active_mappings) == 0)
        return;
    if (end < offset)
        end = U64_MAX;
    mutex_lock(&nv_rs_rmapi_mmap_lock);
    spin_lock_irqsave(&nv_rs_rmapi_files_lock, flags);
    list_for_each_entry(ctx, &nv_rs_rmapi_files, file_node) {
        const struct nv_rs_rmapi_gpu_node *node;
        u64 lo, hi;
        if (ctx->gpu < 0 || ctx->gpu >= NV_RS_RMAPI_MAX_GPUS ||
            !smp_load_acquire(&ctx->mapping.valid) || !ctx->mapping.is_bar1 ||
            ctx->mapping.revoked)
            continue;
        node = &nv_rs_rmapi_gpu_nodes[ctx->gpu];
        if (nv_rs_rmapi_node_gpu_id(node) != gpu_id || ctx->mapping.io_phys < node->bar1)
            continue;
        lo = ctx->mapping.io_phys - node->bar1;
        hi = lo + ctx->mapping.io_bytes;
        if (hi <= offset || lo >= end)
            continue;
        ctx->mapping.revoked = true;
        ctx->mapping.zap_pending = ctx->has_space;
        if (ctx->mapping.bar1_counted) {
            ctx->mapping.bar1_counted = false;
            revoked_now++;
        }
    }
    spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, flags);
    for (;;) {
        struct address_space *space = NULL;
        spin_lock_irqsave(&nv_rs_rmapi_files_lock, flags);
        list_for_each_entry(ctx, &nv_rs_rmapi_files, file_node) {
            if (ctx->mapping.zap_pending) {
                ctx->mapping.zap_pending = false;
                space = &ctx->space;
                break;
            }
        }
        spin_unlock_irqrestore(&nv_rs_rmapi_files_lock, flags);
        if (!space)
            break;
        unmap_mapping_range(space, 0, 0, 1);
    }
    /* Decrement only after every revoked context has had its PTEs zapped. */
    if (revoked_now)
        atomic_sub((int)revoked_now, &nv_rs_bar1_active_mappings);
    mutex_unlock(&nv_rs_rmapi_mmap_lock);
}

/* nvidia_mmap_helper for the control node (nv-mmap.c): a file without a mapping context
 * is refused with EINVAL (always the case for a device-node file here: BAR mappings do
 * not exist), the offset must be 0, the mapping starts at the context's page and must end
 * inside the allocation (ERANGE). The pages are inserted at once with vm_insert_page,
 * whose page references keep them alive while mapped.
 *
 * Differences from the original: a private mapping is refused with EINVAL (the original
 * turns it into a shared one by setting VM_SHARED afterwards); the pages are always mapped
 * cached (the original applies the allocation's cache type to the protection, after
 * changing the pages' kernel attributes at allocation); a read-only context is applied
 * before the pages are inserted, not after.
 *
 * The context is immutable once valid and holds a use of the allocation until the file is
 * released, so nothing is locked here. */
static inline void nv_rs_vm_flags_set(struct vm_area_struct *vma, vm_flags_t flags)
{
#if defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, flags);
#else
    vma->vm_flags |= flags;
#endif
}

static inline void nv_rs_vm_flags_clear(struct vm_area_struct *vma, vm_flags_t flags)
{
#if defined(NV_RS_HAVE_VM_FLAGS_SET) || LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_clear(vma, flags);
#else
    vma->vm_flags &= ~flags;
#endif
}

static int nv_rs_rmapi_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    const struct nv_rs_rmapi_mapping *mapping = &context->mapping;
    unsigned long address = vma->vm_start;
    u64 pages = (vma->vm_end - vma->vm_start) >> PAGE_SHIFT;
    if (!smp_load_acquire(&mapping->valid))
        return -EINVAL;
    if (vma->vm_pgoff != 0 || !(vma->vm_flags & VM_SHARED))
        return -EINVAL;
    if (mapping->is_io) {
        unsigned long size = vma->vm_end - vma->vm_start;
        if (!size || size > mapping->io_bytes)
            return -ERANGE;
        if (!nv_rs_rmapi_bar1_prot_writable(mapping->protection)) {
            nv_rs_vm_flags_clear(vma, VM_WRITE | VM_MAYWRITE);
            vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
        }
        if (mapping->caching == 2)
            vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
        else
            vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
        nv_rs_vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
        if (mapping->is_bar1) {
            /* VRAM: revocable, filled by nv_rs_rmapi_io_fault. A revoked context (its
             * memory was freed) cannot be mapped again. */
            int revoked;
            mutex_lock(&nv_rs_rmapi_mmap_lock);
            revoked = mapping->revoked;
            mutex_unlock(&nv_rs_rmapi_mmap_lock);
            if (revoked)
                return -EINVAL;
            vma->vm_ops = &nv_rs_rmapi_io_vm_operations;
            return 0;
        }
        return io_remap_pfn_range(vma, vma->vm_start, mapping->io_phys >> PAGE_SHIFT,
                                  size, vma->vm_page_prot);
    }
    if (pages > mapping->alloc->count ||
        mapping->page_index > mapping->alloc->count - pages)
        return -ERANGE;
    if (!(mapping->protection & 2) ||
        (mapping->alloc->user_pinned && !mapping->alloc->writable)) {
        nv_rs_vm_flags_clear(vma, VM_WRITE | VM_MAYWRITE);
        vma->vm_page_prot = vm_get_page_prot(vma->vm_flags);
    }
    /* Match the allocation PAT attribute: WB (0, default coherent sysmem) stays cached,
     * WC (2, write-combined pushbuffers/host allocs) gets pgprot_writecombine, and UC (1)
     * gets pgprot_noncached. */
    vma->vm_page_prot = nv_rs_rmapi_cache_pgprot(vma->vm_page_prot,
                                                 mapping->alloc->effective_cache);
    nv_rs_vm_flags_set(vma, VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTDUMP);
    vma->vm_ops = &nv_rs_rmapi_vm_operations;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 2, 0)
    if (pages > 0) {
        unsigned long nr = (unsigned long)pages;
        /* gsp_debug only: host-allocation phase counter (plan item 3.2). */
        bool timed = nv_rs_gsp_debug_enabled();
        u64 t0 = timed ? ktime_get_ns() : 0;
        int err = vm_insert_pages(vma, address,
                                  &mapping->alloc->pages[mapping->page_index], &nr);
        if (timed) {
            u64 ns = ktime_get_ns() - t0;

            atomic64_add((s64)ns, &nv_rs_spc[NV_RS_SPC_INSERT_NS]);
            atomic64_add((s64)(pages - nr), &nv_rs_spc[NV_RS_SPC_INSERT_PAGES]);
            atomic64_inc(&nv_rs_spc[NV_RS_SPC_INSERT_CALLS]);
            /* Diag 0x003d, mappings of 512 pages or more only: a = allocation token, b = first
             * page << 32 | pages inserted, c = vm_insert_pages ns, d = 0. */
            if (pages >= NV_RS_SYSMEM_CHUNK_PAGES)
                nv_rs_gsp_diag(0x003d, mapping->alloc->token,
                               (mapping->page_index << 32) | (u64)(pages - nr), ns, 0);
        }
        if (err || nr != 0)
            return -EAGAIN;
    }
#else
    {
        u64 index;
        for (index = mapping->page_index; index < mapping->page_index + pages; index++) {
            /* On failure the caller removes the area and with it the pages inserted so far. */
            if (vm_insert_page(vma, address, mapping->alloc->pages[index]))
                return -EAGAIN;
            address += PAGE_SIZE;
        }
    }
#endif
    return 0;
}

/* Match stock 580.178.04 nvidia_poll (nv.c:2291-2305): queue waiter on blocking fd,
 * report EPOLLIN | EPOLLPRI when either a data-bearing event is queued or a dataless
 * notification fired (clearing dataless_event_pending on consumption). */
static __poll_t nv_rs_rmapi_poll(struct file *file, poll_table *wait)
{
    struct nv_rs_rmapi_file *context = file->private_data;
    unsigned long flags;
    __poll_t mask = 0;

    if (!(file->f_flags & O_NONBLOCK))
        poll_wait(file, &context->wait, wait);

    spin_lock_irqsave(&context->event_lock, flags);
    if (context->event_head != context->event_tail || context->dataless_event_pending) {
        mask = EPOLLIN | EPOLLPRI;
        context->dataless_event_pending = false;
    }
    spin_unlock_irqrestore(&context->event_lock, flags);
    return mask;
}

static const struct file_operations nv_rs_rmapi_operations = {
    .owner = THIS_MODULE, .open = nv_rs_rmapi_open, .release = nv_rs_rmapi_release,
    .unlocked_ioctl = nv_rs_rmapi_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_rmapi_compat_ioctl,
#endif
    .mmap = nv_rs_rmapi_mmap, .poll = nv_rs_rmapi_poll,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};
static const struct file_operations nv_rs_rmapi_gpu_operations = {
    .owner = THIS_MODULE, .open = nv_rs_rmapi_gpu_open_file, .release = nv_rs_rmapi_release,
    .unlocked_ioctl = nv_rs_rmapi_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_rmapi_compat_ioctl,
#endif
    .mmap = nv_rs_rmapi_mmap, .poll = nv_rs_rmapi_poll,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};
static struct miscdevice nv_rs_rmapi_device = {
    .minor = MISC_DYNAMIC_MINOR, .name = "nvidia-rs-rmapi-ctl",
    .fops = &nv_rs_rmapi_operations, .mode = 0600,
};

/* Lists the GPU on the control node and creates its device node
 * /dev/nvidia-rs-rmapi-gpu<minor>. Returns the minor number or a negative errno. */
int nv_rs_rmapi_node_gpu_add(struct pci_dev *pdev, u32 boot0, u32 boot42)
{
    struct nv_rs_rmapi_gpu gpu = {
        .domain = pci_domain_nr(pdev->bus), .bus = pdev->bus->number,
        .slot = PCI_SLOT(pdev->devfn), .function = PCI_FUNC(pdev->devfn),
        .vendor = pdev->vendor, .device = pdev->device, .irq = pdev->irq,
        .bar0 = pci_resource_start(pdev, 0), .bar0_size = pci_resource_len(pdev, 0),
        .bar1 = pci_resource_start(pdev, 1), .bar1_size = pci_resource_len(pdev, 1),
        .bar2 = pci_resource_start(pdev, 3), .bar2_size = pci_resource_len(pdev, 3),
        .subsystem_vendor = pdev->subsystem_vendor, .subsystem = pdev->subsystem_device,
        .revision = pdev->revision, .boot0 = boot0, .boot42 = boot42,
    };
    struct nv_rs_rmapi_gpu_node *node;
    struct nv_rs_p2p_topo p2p_topo;
    bool have_p2p_topo;
    int minor, result;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    have_p2p_topo = (nv_rs_pci_p2p_topology(pdev, &p2p_topo) == 0);
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_add(nv_rs_rmapi_state, &gpu);
    if (minor >= NV_RS_RMAPI_MAX_GPUS ||
        (minor >= 0 && (nv_rs_rmapi_gpu_nodes[minor].live ||
                        nv_rs_rmapi_gpu_nodes[minor].removing))) {
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, gpu.domain, gpu.bus, gpu.slot);
        minor = -ENOSPC;
    } else if (minor >= 0) {
        if (have_p2p_topo)
            nv_rs_rmapi_set_gpu_p2p_topo(nv_rs_rmapi_state, (u32)minor, &p2p_topo);
        node = &nv_rs_rmapi_gpu_nodes[minor];
        memset(&node->misc, 0, sizeof(node->misc));
        snprintf(node->name, sizeof(node->name), "nvidia-rs-rmapi-gpu%d", minor);
        node->misc.minor = MISC_DYNAMIC_MINOR;
        node->misc.name = node->name;
        node->misc.fops = &nv_rs_rmapi_gpu_operations;
        node->misc.mode = 0600;
        node->bar0 = gpu.bar0;
        node->bar0_size = gpu.bar0_size;
        node->bar1 = gpu.bar1;
        node->bar1_size = gpu.bar1_size;
        node->read32 = NULL;
        node->release = NULL;
        node->cookie = NULL;
        node->owner = NULL;
        node->pdev = pdev;
        atomic_set(&node->runtime_start_users, 0);
        node->numa_status = 0;
        node->minor_index = minor;
        node->live = true;
        node->registered = true;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor < 0)
        return minor;
    /* Registered outside the lock: an open may arrive at once and takes the lock. */
    result = misc_register(&node->misc);
    if (result) {
        mutex_lock(&nv_rs_rmapi_lock);
        node->live = false;
        node->registered = false;
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, gpu.domain, gpu.bus, gpu.slot);
        mutex_unlock(&nv_rs_rmapi_lock);
        return result;
    }
    nv_rs_modeset_register_gpu(((gpu.domain & 0xffffU) << 16) | ((u32)gpu.bus << 8) | (u32)gpu.slot,
                               gpu.domain, gpu.bus, gpu.slot, gpu.function, &pdev->dev);
#ifdef CONFIG_PROC_FS
    if (nv_rs_proc_gpus) {
        snprintf(node->bdf, sizeof(node->bdf), "%04x:%02x:%02x.%u",
                 gpu.domain, gpu.bus, gpu.slot, gpu.function);
        node->proc_dir = proc_mkdir(node->bdf, nv_rs_proc_gpus);
        if (node->proc_dir) {
            proc_create_single_data("information", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_info_show, node);
            proc_create_single_data("power", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_power_show, node);
            proc_create_single_data("registry", 0444, node->proc_dir,
                                    nv_rs_proc_gpu_registry_show, node);
        }
    }
#endif
    return minor;
}

int nv_rs_rmapi_node_gpu_reader(struct pci_dev *pdev,
                                int (*read32)(void *cookie, u64 offset, u32 *value),
                                void (*release)(void *cookie), void *cookie)
{
    int minor;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                                  pdev->bus->number, PCI_SLOT(pdev->devfn));
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        nv_rs_rmapi_gpu_nodes[minor].read32 = read32;
        nv_rs_rmapi_gpu_nodes[minor].release = release;
        nv_rs_rmapi_gpu_nodes[minor].cookie = cookie;
        minor = 0;
    } else {
        minor = -ENOENT;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    return minor;
}

int nv_rs_rmapi_node_gpu_runtime(struct pci_dev *pdev, struct nv_rs_gpu_owner *owner)
{
    int minor;
    if (!nv_rs_rmapi_state)
        return -ENODEV;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                                  pdev->bus->number, PCI_SLOT(pdev->devfn));
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        nv_rs_rmapi_gpu_nodes[minor].owner = owner;
        minor = 0;
    } else {
        minor = -ENOENT;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    return minor;
}

/* PCI shutdown path (reboot/poweroff/kexec): mark the device node not-live and stop the
 * GPU's background VRAM scrubber, without running an untimed runtime teardown or
 * deregistering misc devices under shutdown. */
void nv_rs_rmapi_node_gpu_shutdown(struct pci_dev *pdev)
{
    u32 gpu_id = ((u32)pci_domain_nr(pdev->bus) & 0xffffU) << 16 |
                 (u32)pdev->bus->number << 8 | (u32)PCI_SLOT(pdev->devfn);
    int bg_slot = -1;
    int minor;
    if (!nv_rs_rmapi_state)
        return;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                                  pdev->bus->number, PCI_SLOT(pdev->devfn));
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        nv_rs_rmapi_gpu_nodes[minor].live = false;
        nv_rs_rmapi_gpu_nodes[minor].generation++;
        nv_rs_rmapi_gpu_nodes[minor].owner = NULL;
    }
    /* Stop future background VRAM scrubber kicks and passes, wait for any running pass
     * after dropping the lock, then boundedly quiesce any CE scrub rounds already in flight
     * (pure sysmem semaphore polling, no BAR0 or GSP RPC) before pci_clear_master(). */
    if (nv_rs_fb_bg_live)
        bg_slot = nv_rs_fb_bg_stop_gpu(gpu_id);
    mutex_unlock(&nv_rs_rmapi_lock);
    if (bg_slot >= 0 && bg_slot < (int)NV_RS_FB_BG_SLOTS)
        cancel_delayed_work_sync(&nv_rs_fb_bg_work[bg_slot]);
    mutex_lock(&nv_rs_rmapi_lock);
    if (nv_rs_rmapi_state)
        nv_rs_ce_scrub_shutdown_gpu(gpu_id);
    mutex_unlock(&nv_rs_rmapi_lock);
}

/* The PCI function is leaving. Files of its device node may still be open: they keep
 * working as files (their clients are freed at release), but the GPU is gone from the
 * table, its devices are freed here and new opens fail. */
void nv_rs_rmapi_node_gpu_remove(struct pci_dev *pdev)
{
    void (*release)(void *cookie) = NULL;
    void *cookie = NULL;
    struct nv_rs_gpu_owner *owner = NULL;
    int minor;
    if (!nv_rs_rmapi_state)
        return;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                                  pdev->bus->number, PCI_SLOT(pdev->devfn));
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS &&
        (nv_rs_rmapi_gpu_nodes[minor].live || nv_rs_rmapi_gpu_nodes[minor].registered)) {
        nv_rs_rmapi_gpu_nodes[minor].live = false;
        nv_rs_rmapi_gpu_nodes[minor].removing = true;
        nv_rs_rmapi_gpu_nodes[minor].generation++;
        release = nv_rs_rmapi_gpu_nodes[minor].release;
        cookie = nv_rs_rmapi_gpu_nodes[minor].cookie;
        owner = nv_rs_rmapi_gpu_nodes[minor].owner;
        nv_rs_rmapi_gpu_nodes[minor].read32 = NULL;
        nv_rs_rmapi_gpu_nodes[minor].release = NULL;
        nv_rs_rmapi_gpu_nodes[minor].cookie = NULL;
        nv_rs_rmapi_gpu_nodes[minor].owner = NULL;
    } else {
        minor = -1;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor >= 0)
        wait_event(nv_rs_rmapi_owner_wq,
                   atomic_read(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users) == 0);
    if (owner)
        nv_rs_gpu_owner_runtime_stop(owner);
    if (minor >= 0) {
#ifdef CONFIG_PROC_FS
        if (nv_rs_rmapi_gpu_nodes[minor].proc_dir) {
            proc_remove(nv_rs_rmapi_gpu_nodes[minor].proc_dir);
            nv_rs_rmapi_gpu_nodes[minor].proc_dir = NULL;
        }
#endif
        if (nv_rs_rmapi_gpu_nodes[minor].registered)
            misc_deregister(&nv_rs_rmapi_gpu_nodes[minor].misc);
        /* Remove the Rust GPU entry only after misc_deregister. removing stays set through
         * nv_rs_rmapi_gpu_remove, whose session end (runtime_engines=0) scrubs the freed VRAM
         * through BAR1 (nv_rs_rmapi_gpu_bar1, F18), and is cleared in the same locked section,
         * so a concurrent probe still finds the minor free afterwards and never sees it in
         * between. */
        mutex_lock(&nv_rs_rmapi_lock);
        nv_rs_rmapi_gpu_nodes[minor].registered = false;
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                               pdev->bus->number, PCI_SLOT(pdev->devfn));
        nv_rs_rmapi_gpu_nodes[minor].removing = false;
        mutex_unlock(&nv_rs_rmapi_lock);
    } else {
        mutex_lock(&nv_rs_rmapi_lock);
        nv_rs_rmapi_gpu_remove(nv_rs_rmapi_state, pci_domain_nr(pdev->bus),
                               pdev->bus->number, PCI_SLOT(pdev->devfn));
        mutex_unlock(&nv_rs_rmapi_lock);
    }
    nv_rs_modeset_unregister_gpu((((u32)pci_domain_nr(pdev->bus) & 0xffffU) << 16) |
                                 ((u32)pdev->bus->number << 8) | (u32)PCI_SLOT(pdev->devfn));
    if (release)
        release(cookie);
}

int nv_rs_rmapi_kernel_open_gpu(u32 gpu_id)
{
    u32 domain = (gpu_id >> 16) & 0xffffU;
    u8 bus = (u8)((gpu_id >> 8) & 0xffU);
    u8 slot = (u8)(gpu_id & 0xffU);
    struct nv_rs_gpu_owner *owner = NULL;
    struct nv_rs_rmapi_gpu_node *node;
    u64 open_gen = 0;
    int minor, result;

    if (!nv_rs_rmapi_state)
        return -ENODEV;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS && nv_rs_rmapi_gpu_nodes[minor].live) {
        open_gen = nv_rs_rmapi_gpu_nodes[minor].generation;
        owner = nv_rs_rmapi_gpu_nodes[minor].owner;
        if (owner)
            atomic_inc(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users);
    } else {
        minor = -ENODEV;
    }
    mutex_unlock(&nv_rs_rmapi_lock);
    if (minor < 0)
        return minor;
    if (owner) {
        result = nv_rs_runtime_engines() ? nv_rs_gpu_owner_runtime_start(owner) : 0;
        if (atomic_dec_and_test(&nv_rs_rmapi_gpu_nodes[minor].runtime_start_users))
            wake_up_all(&nv_rs_rmapi_owner_wq);
        if (result) {
            mutex_lock(&nv_rs_rmapi_lock);
            if (nv_rs_rmapi_gpu_nodes[minor].live &&
                nv_rs_rmapi_gpu_nodes[minor].generation == open_gen)
                nv_rs_rmapi_gpu_set_status(nv_rs_rmapi_state, (u32)minor,
                                           nv_rs_errno_to_nv_status(result));
            mutex_unlock(&nv_rs_rmapi_lock);
            return result;
        }
    }
    mutex_lock(&nv_rs_rmapi_lock);
    node = &nv_rs_rmapi_gpu_nodes[minor];
    result = (node->live && node->generation == open_gen)
                 ? nv_rs_rmapi_gpu_open(nv_rs_rmapi_state, (u32)minor)
                 : -ENODEV;
    if (!result)
        nv_rs_rmapi_read_attach_registers(node, (u32)minor);
    mutex_unlock(&nv_rs_rmapi_lock);
    return result;
}

void nv_rs_rmapi_kernel_close_gpu(u32 gpu_id)
{
    u32 domain = (gpu_id >> 16) & 0xffffU;
    u8 bus = (u8)((gpu_id >> 8) & 0xffU);
    u8 slot = (u8)(gpu_id & 0xffU);
    int minor;

    if (!nv_rs_rmapi_state)
        return;
    mutex_lock(&nv_rs_rmapi_lock);
    minor = nv_rs_rmapi_gpu_minor(nv_rs_rmapi_state, domain, bus, slot);
    if (minor >= 0 && minor < NV_RS_RMAPI_MAX_GPUS)
        nv_rs_rmapi_gpu_release(nv_rs_rmapi_state, (u32)minor);
    mutex_unlock(&nv_rs_rmapi_lock);
}

/* Caller holds nv_rs_rmapi_lock (the UVM fault work, which may only trylock it). */
u32 nv_rs_rmapi_handle_rc_fault_locked(u32 gpu_id, u64 inst_ptr, u64 fault_va, u32 xid_code)
{
    u32 chid = 0;
    u32 tsg_id = 0;
    u32 diag[3] = {0, 0, 0};
    u32 notified = 0;
    char bdf[32];

    lockdep_assert_held(&nv_rs_rmapi_lock);
    if (!nv_rs_rmapi_state || !inst_ptr)
        return 0;
    snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0",
             (gpu_id >> 16) & 0xffffu, (gpu_id >> 8) & 0xffu, gpu_id & 0xffu);
    notified = nv_rs_rmapi_rc_recover_fault(gpu_id, inst_ptr, xid_code, &chid, &tsg_id, diag);
    pr_err("NVRM: Xid (PCI:%s): %u, pid=%d, name=%s, Channel %08x, TSG %u, FaultVA 0x%llx (inst=0x%llx notified=%u gr_st=0x%x ctx=0x%x eng=0x%x)\n",
           bdf, xid_code, task_pid_nr(current), current->comm,
           chid, tsg_id, (unsigned long long)fault_va,
           (unsigned long long)inst_ptr, notified, diag[0], diag[1], diag[2]);
    return notified;
}

int nv_rs_rmapi_node_init(void)
{
    void *state;
    int result;
    if (nv_rs_rmapi_state_align() > ARCH_KMALLOC_MINALIGN ||
        nv_rs_rmapi_state_size() > 8 * 1024 * 1024)
        return -EINVAL;
    state = kvzalloc(nv_rs_rmapi_state_size(), GFP_KERNEL);
    if (!state)
        return -ENOMEM;
    nv_rs_fb_bg_init();
    result = nv_rs_rmapi_init(state);
    if (result) {
        nv_rs_fb_bg_stop_all();
        kvfree(state);
        return result;
    }
    {
        /* The chipset input of the host capabilities: the first host bridge the PCI core
         * lists (configuration ids only; nothing of a GPU is touched). */
        struct pci_dev *bridge = pci_get_class(PCI_CLASS_BRIDGE_HOST << 8, NULL);
        if (bridge) {
            nv_rs_rmapi_set_host_bridge(state, bridge->vendor, bridge->device);
            pci_dev_put(bridge);
        }
        nv_rs_rmapi_set_force_p2p(state, force_p2p);
        nv_rs_rmapi_set_p2p_policy(state, nv_rs_ga100_p2p_policy(),
                                   nv_rs_ga100_force_unsafe_p2p(),
                                   nv_rs_dyn_bar1_p2p(),
                                   nv_rs_ga100_bar1_p2p(),
                                   nv_rs_gb202_bar1_p2p());
        nv_rs_rmapi_set_gsp_vmm_ipc(state, nv_rs_gsp_vmm_ipc());
        nv_rs_rmapi_set_gsp_abi(gsp_abi);
    }
    nv_rs_rmapi_state = state;
    result = misc_register(&nv_rs_rmapi_device);
    if (result) {
        nv_rs_rmapi_state = NULL;
        nv_rs_fb_bg_stop_all();
        kvfree(state);
    } else {
        nv_rs_proc_init();
        if (!vram_scrub)
            pr_warn("nvidia_rs: vram_scrub=0: freed VRAM is not scrubbed; a process can read "
                    "VRAM another process freed (A/B cost attribution only)\n");
        if (vram_scrub_unsafe_owner_reuse)
            pr_warn("nvidia_rs: vram_scrub_unsafe_owner_reuse=1: a process gets VRAM it freed "
                    "itself back without zeroing; it can read its own stale bytes there (A/B "
                    "comparison only)\n");
    }
    return result;
}

void nv_rs_rmapi_node_exit(void)
{
    nv_rs_rc_notifier_stop();
    /* Before any GPU state goes: no background scrub pass runs after this. */
    nv_rs_fb_bg_stop_all();
    if (!nv_rs_rmapi_state)
        return;
    /* Deregistration waits for no one: open files pin the module, so none exist here. The
     * PCI driver removes its GPUs' device nodes before this runs; a node that is still
     * live is removed here. */
    {
        int gpu;
        for (gpu = 0; gpu < NV_RS_RMAPI_MAX_GPUS; gpu++) {
            if (nv_rs_rmapi_gpu_nodes[gpu].live) {
                nv_rs_rmapi_gpu_nodes[gpu].live = false;
                nv_rs_rmapi_gpu_nodes[gpu].generation++;
                misc_deregister(&nv_rs_rmapi_gpu_nodes[gpu].misc);
                if (nv_rs_rmapi_gpu_nodes[gpu].release)
                    nv_rs_rmapi_gpu_nodes[gpu].release(nv_rs_rmapi_gpu_nodes[gpu].cookie);
                nv_rs_rmapi_gpu_nodes[gpu].read32 = NULL;
                nv_rs_rmapi_gpu_nodes[gpu].release = NULL;
            }
        }
    }
    nv_rs_proc_exit();
    misc_deregister(&nv_rs_rmapi_device);
    /* Every file is released by now, and with it every client and its memory objects: the
     * list is empty and no record exists. Anything else is a leak: it is reported, and
     * what is still on the list is freed. Note: sysmem pages quarantined after an L2 evict
     * failure remain held on this list until module exit; freeing them at rmmod is safe
     * because device teardown (quiesce_gb202 / PCI remove) clears PCI bus mastering before
     * nv_rs_rmapi_node_exit() runs. */
    if (nv_rs_rmapi_alloc_total)
        pr_err("nvidia_rs: rmapi memory: %llu pages still allocated at node exit\n",
               nv_rs_rmapi_alloc_total);
    {
        int bkt;
        struct hlist_node *tmp;
        struct nv_rs_rmapi_alloc *alloc;
        nv_rs_rmapi_alloc_mru = NULL;
        hash_for_each_safe(nv_rs_rmapi_alloc_ht, bkt, tmp, alloc, hnode) {
            alloc->users = 1;
            nv_rs_rmapi_alloc_put(alloc);
        }
    }
    nv_rs_rmapi_close(nv_rs_rmapi_state, U64_MAX);
    nv_rs_rmapi_trim_page_pools(0);
    kvfree(nv_rs_rmapi_state);
    nv_rs_rmapi_state = NULL;
    if (atomic_read(&nv_rs_bar1_active_mappings) != 0)
        pr_err("nvidia_rs: rmapi bar1: %d active BAR1 mappings still counted at node exit\n",
               atomic_read(&nv_rs_bar1_active_mappings));
    if (atomic64_read(&nv_rs_rmapi_kvalloc_live) != 0)
        pr_err("nvidia_rs: rmapi slab: %lld dynamic allocations still live at node exit\n",
               (long long)atomic64_read(&nv_rs_rmapi_kvalloc_live));
}
