//! Kernel Copy-Engine page-table writer (`uvm_pt_ce_write=1`, optimization wave plan 2.3).
//!
//! Eliminates CPU BAR1 store overhead when `uvm_pt_vidmem` stores 4 KiB leaf page tables in
//! VRAM by DMA-copying bulk (`>= 64` PTE) updates from a pre-allocated `256 KiB` coherent
//! sysmem staging buffer directly into VRAM page-table pages via a dedicated physical-mode
//! kernel Copy Engine channel (`0xc56f`/`0xc6b5` on GA100, `0xca6f`/`0xcab5` on GB202).
//!
//! # Lock Hierarchy (Zero Inversion Proof)
//! - Canonical driver lock order: `nv_rs_rmapi_lock` (when taken) -> `nv_rs_uvm_lock` ->
//!   `GspRpcGuard` (`nv_rs_gsp_rpc_mutex`); `mmap_lock` -> `nv_rs_uvm_lock`.
//! - `CE_PT_ENGINES` and its scratch buffers are guarded SOLELY by `nv_rs_uvm_lock` (NEVER
//!   `nv_rs_rmapi_lock` and NEVER shared with `ce_scrub`).
//! - Lifecycle init (`init_for_pool`) and teardown (`teardown_for_pool`) run from
//!   `uvm_node::pt_pool_ensure` / `uvm_node::pt_pool_retire`, where `nv_rs_rmapi_lock ->
//!   nv_rs_uvm_lock` are already held.
//! - Hot-path `staging_buffer` and `submit_and_wait` run under `nv_rs_uvm_lock` ONLY: they
//!   NEVER take `nv_rs_rmapi_lock`, perform ZERO heap/DMA allocations, acquire `GspRpcGuard`
//!   with a bounded wait (`CE_PT_DOORBELL_WAIT_NS`) for `ring_usermode_doorbell_for_ce_pt`,
//!   and poll coherent sysmem RAM for CE semaphore completion under the scrubber runtime
//!   watchdog (`4 s` stall / `8 s` max, starting strictly after doorbell return).
//! - Fail-closed runtime error recovery (modeled on `ce_scrub::fail_lane`, lock-legal under
//!   `nv_rs_uvm_lock -> GspRpcGuard`): on a refused doorbell (after restoring USERD `GP_PUT`),
//!   RC hit, or watchdog timeout, sends immediate `STOP_CHANNEL`, re-reads the CE semaphore (if
//!   reached, the batch completed cleanly and needs no fallback), and frees the GSP-RM client.
//!   BAR1 fallback runs ONLY after GSP-RM confirms both channel stop and client free; if
//!   unconfirmed (or during PCI `.shutdown`), returns `SubmitOutcome::UnconfirmedQuarantine` so
//!   the caller quarantines every pool page named by the batch for the session, links zero
//!   `PDE0` entries, and fails the operation cleanly instead of reporting success.
//! - `note_rc`, `quiesce_shutdown_wait`, and `mark_unstopped_gpu` are 100% lock-free atomics.
//!   `abandon_tree_of_unstopped_gpu` acquires `nv_rs_uvm_lock` under `nv_rs_rmapi_lock` via
//!   `nv_rs_uvm_ce_pt_abandon` (`uvm_node.c`) right beside `ce_scrub` in `gsp_end_session`.

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::ce_pt_channel as pt;
use nv_rs_core::gpu::ce_scrub_channel as scrub;
use nv_rs_core::gpu::gsp_cuda_mem_580::{
    ctrl_cmd, encode_tsg_promote_fault_bufs, AllocMemoryV1301, SetPageDirectoryParams,
    NV_RAMIN_ALLOC_SIZE, NV_VASPACE_ALLOC_PARAMS_BYTES, ROBUST_CHANNEL_FAST_PATH_ERROR,
    SET_PAGE_DIR_CTRL_BYTES, TSG_PROMOTE_FAULT_BUF_BYTES,
};
use nv_rs_core::rmapi::gsp_route::{
    decode_ga100_work_submit_token, NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX,
};
use nv_rs_core::rmapi::status;
use nv_rs_core::uvm::pushbuffer::{sema_reached, CePhysCopyOp};

pub(crate) const MAX_CE_PT_GPUS: usize = 8;

/// `gsp_diag` tags (`0x00a8..=0x00aa`, disjoint from `PT_DIAG_*` `0x00a0..=0x00a7`).
const DIAG_CE_PT_INIT: u32 = 0x00a8;
const DIAG_CE_PT_FALLBACK: u32 = 0x00a9;
const DIAG_CE_PT_TEARDOWN: u32 = 0x00aa;

/// `nv_rs_uvm_ce_pt_log` event IDs (must match `kernel-open/nvidia/uvm_node.c`).
const LOG_READY: u32 = 1;
const LOG_SETUP_FAILED: u32 = 2;
const LOG_RUNTIME_FALLBACK: u32 = 3;
const LOG_TEARDOWN: u32 = 4;
const LOG_PCE_OVERLAP: u32 = 5;
const LOG_UNCONFIRMED_QUARANTINE: u32 = 6;
const LOG_PCE_PROVENANCE: u32 = 7;

mod pce_src {
    pub const LIVE: u64 = 0;
    pub const CACHED: u64 = 1;
    pub const MISMATCH: u64 = 2;
    pub const LIVE_ZERO: u64 = 3;
    pub const UNAVAILABLE: u64 = 4;
}

mod step {
    pub const PROFILE: u64 = 1;
    pub const META: u64 = 2;
    pub const CLIENT: u64 = 3;
    pub const DEVICE: u64 = 4;
    pub const SUBDEVICE: u64 = 5;
    pub const CE_SELECT: u64 = 6;
    pub const DMA: u64 = 7;
    pub const VASPACE: u64 = 8;
    pub const PAGE_TREE: u64 = 9;
    pub const PAGE_DIR: u64 = 10;
    pub const TSG: u64 = 11;
    pub const FAULT_BUFS: u64 = 12;
    pub const USERD: u64 = 13;
    pub const CHANNEL: u64 = 14;
    pub const COPY: u64 = 15;
    pub const SCHEDULE: u64 = 16;
    pub const TOKEN: u64 = 17;
    pub const SELFTEST: u64 = 18;
}

pub(crate) mod fallback_reason {
    pub const SHUTDOWN: u64 = 1;
    #[cfg_attr(test, allow(dead_code))]
    pub const SESSION_GONE: u64 = 2;
    pub const RC_HIT: u64 = 3;
    pub const ENCODE_FAILED: u64 = 4;
    pub const DOORBELL_REFUSED: u64 = 5;
    pub const TIMEOUT: u64 = 6;
}

/// Outcome of a synchronous CE page-table batch submission (`submit_and_wait`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubmitOutcome {
    /// Hardware released the trailing `FLUSH_ENABLE | FLUSH_TYPE_SYS` CE semaphore at or past
    /// `ticket`; every copy in the batch is globally visible in VRAM.
    Done,
    /// Batch did not complete in hardware AND GSP-RM confirmed channel stop and client free
    /// (or nothing was published on a retired channel). Caller may safely rewrite every op over
    /// BAR1 and sync before linking new `PDE0`s.
    FallbackBar1,
    /// Channel stop/free was NOT confirmed by GSP-RM (or the GPU is shutting down). Hardware may
    /// still execute the queued batch later. Caller MUST quarantine every pool page named by the
    /// batch for the session, link zero `PDE0` entries, and fail the operation cleanly.
    UnconfirmedQuarantine,
}

/// Outcome of `init_for_pool` indicating whether `test_fb` may safely return to `VidPtPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InitOutcome {
    /// Channel is live and passed the 2-batch self-test; `test_fb` is zeroed and safe to free.
    Ready,
    /// Writer disabled or skipped before touching `test_fb`; `test_fb` is safe to free.
    NotAttempted,
    /// Setup or self-test failed, and channel stop/free was confirmed (or self-test never ran);
    /// `test_fb` is zeroed and safe to free.
    FailedConfirmed,
    /// Self-test ran and failed, and channel stop/free was NOT confirmed; caller MUST leak
    /// `test_fb` out of `VidPtPool` for the session without touching it.
    FailedUnconfirmed,
}

extern "C" {
    fn nv_rs_uvm_pt_ce_write() -> bool;
    fn nv_rs_uvm_ce_pt_log(gpu_id: u32, event: u32, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_uvm_ce_pt_abandon(gpu_id: u32);
    fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_gsp_vas_replay() -> bool;
    fn nv_rs_ce_scrub_wmb();
    fn nv_rs_ce_scrub_rmb();
    fn nv_rs_clock_ktime_ns() -> u64;
    fn nv_rs_os_busy_us(us: u32);
    fn nv_rs_os_sleep_range_us(min_us: u32, max_us: u32);
    fn nv_rs_uvm_pt_io_write64(io_page: *mut c_void, offset: u32, val: u64);
    fn nv_rs_uvm_pt_io_read64(io_page: *mut c_void, offset: u32) -> u64;
    fn nv_rs_uvm_pt_io_zero(io_page: *mut c_void);
    fn nv_rs_uvm_pt_io_flush(io: *mut c_void);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Idle,
    Ready,
    Failed,
}

struct CePtEngine {
    gpu_id: u32,
    session: u64,
    state: State,
    profile: pt::CePtChipProfile,
    h_client: u32,
    channel_created: bool,
    client_unconfirmed: bool,
    ce: u32,
    engine_type: u32,
    pce_mask: u32,
    runlist: u32,
    chid: u32,
    token: u32,
    ring_dma: u64,
    ring_phys: u64,
    ring_cpu: *mut u8,
    staging_dma: u64,
    staging_phys: u64,
    staging_cpu: *mut u8,
    userd_dma: u64,
    userd_phys: u64,
    userd_cpu: *mut u8,
    inst_dma: u64,
    inst_phys: u64,
    mthd_dma: u64,
    mthd_phys: u64,
    mthd_bytes: u64,
    mthd_stride: u64,
    tree_live: bool,
    tree_kept: bool,
    tree_session: u64,
    gp_put: u32,
    next_ticket: u32,
    ops_total: u64,
    bytes_total: u64,
    ns_total: u64,
    fallbacks_total: u64,
}

impl CePtEngine {
    const EMPTY: Self = Self {
        gpu_id: 0,
        session: 0,
        state: State::Idle,
        profile: pt::CePtChipProfile::ga100(),
        h_client: 0,
        channel_created: false,
        client_unconfirmed: false,
        ce: 0,
        engine_type: 0,
        pce_mask: 0,
        runlist: 0,
        chid: 0,
        token: 0,
        ring_dma: 0,
        ring_phys: 0,
        ring_cpu: ptr::null_mut(),
        staging_dma: 0,
        staging_phys: 0,
        staging_cpu: ptr::null_mut(),
        userd_dma: 0,
        userd_phys: 0,
        userd_cpu: ptr::null_mut(),
        inst_dma: 0,
        inst_phys: 0,
        mthd_dma: 0,
        mthd_phys: 0,
        mthd_bytes: 0,
        mthd_stride: 0,
        tree_live: false,
        tree_kept: false,
        tree_session: 0,
        gp_put: 0,
        next_ticket: 1,
        ops_total: 0,
        bytes_total: 0,
        ns_total: 0,
        fallbacks_total: 0,
    };

    fn clear_channel(&mut self) {
        self.h_client = 0;
        self.channel_created = false;
        self.ce = 0;
        self.engine_type = 0;
        self.pce_mask = 0;
        self.runlist = 0;
        self.chid = 0;
        self.token = 0;
        self.ring_dma = 0;
        self.ring_phys = 0;
        self.ring_cpu = ptr::null_mut();
        self.staging_dma = 0;
        self.staging_phys = 0;
        self.staging_cpu = ptr::null_mut();
        self.userd_dma = 0;
        self.userd_phys = 0;
        self.userd_cpu = ptr::null_mut();
        self.inst_dma = 0;
        self.inst_phys = 0;
        self.mthd_dma = 0;
        self.mthd_phys = 0;
        self.mthd_bytes = 0;
        self.mthd_stride = 0;
        self.gp_put = 0;
        self.next_ticket = 1;
    }
}

/// Guarded SOLELY by `nv_rs_uvm_lock` (never `nv_rs_rmapi_lock`).
static mut CE_PT_ENGINES: [CePtEngine; MAX_CE_PT_GPUS] =
    [const { CePtEngine::EMPTY }; MAX_CE_PT_GPUS];
/// BSS scratch for RM parameter structs during `init_for_pool` (guarded by `nv_rs_uvm_lock`).
static mut CE_PT_PARAMS: [u8; 0x200] = [0u8; 0x200];
const _: () = assert!(NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX <= 0x200);
/// BSS scratch for pushbuffer encoding (guarded by `nv_rs_uvm_lock`, keeps stack tiny).
static mut CE_PT_PB_SCRATCH: [u32; pt::CE_PT_PB_BLOCK_WORDS] = [0u32; pt::CE_PT_PB_BLOCK_WORDS];

/// Lock-free readiness / RC / shutdown-quiesce atomics.
static CE_PT_READY_GPU: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static CE_PT_READY_SESSION: [AtomicU64; MAX_CE_PT_GPUS] =
    [const { AtomicU64::new(0) }; MAX_CE_PT_GPUS];
static CE_PT_IN_FLIGHT: [AtomicBool; MAX_CE_PT_GPUS] =
    [const { AtomicBool::new(false) }; MAX_CE_PT_GPUS];
static CE_PT_UNSTOPPED_GPU: [AtomicU32; MAX_CE_PT_GPUS] =
    [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];

/// Row 5 lock-free RC isolation mailboxes.
static RC_GPU: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static RC_ARMED: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static RC_CHID: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static RC_ENGINE: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static RC_PER_RUNLIST: [AtomicBool; MAX_CE_PT_GPUS] =
    [const { AtomicBool::new(false) }; MAX_CE_PT_GPUS];
static RC_HIT: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];
static RC_XID: [AtomicU32; MAX_CE_PT_GPUS] = [const { AtomicU32::new(0) }; MAX_CE_PT_GPUS];

/// Global session-cumulative telemetry counters (`ce_pt_ops`, `ce_pt_bytes`, `ce_pt_ns`,
/// `ce_pt_fallbacks`).
static STAT_CE_PT_OPS: AtomicU64 = AtomicU64::new(0);
static STAT_CE_PT_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_CE_PT_NS: AtomicU64 = AtomicU64::new(0);
static STAT_CE_PT_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_FALLBACK_CLOCK_NS: AtomicU64 = AtomicU64::new(1_000_000);

#[inline]
unsafe fn ktime_ns() -> u64 {
    let t = nv_rs_clock_ktime_ns();
    #[cfg(test)]
    if t == 0 {
        return TEST_FALLBACK_CLOCK_NS.fetch_add(1_000, Ordering::SeqCst);
    }
    t
}

#[inline]
pub(crate) fn enabled() -> bool {
    unsafe { nv_rs_uvm_pt_ce_write() }
}

/// Snapshot of global `(ce_pt_ops, ce_pt_bytes, ce_pt_ns, ce_pt_fallbacks)` telemetry.
#[cfg(test)]
#[inline]
pub(crate) fn telemetry_snapshot() -> (u64, u64, u64, u64) {
    (
        STAT_CE_PT_OPS.load(Ordering::Relaxed),
        STAT_CE_PT_BYTES.load(Ordering::Relaxed),
        STAT_CE_PT_NS.load(Ordering::Relaxed),
        STAT_CE_PT_FALLBACKS.load(Ordering::Relaxed),
    )
}

#[inline]
pub(crate) fn note_external_fallback(gpu_id: u32) {
    STAT_CE_PT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        if let Some(slot) = slot_of(gpu_id) {
            let e = engine_mut(slot);
            e.fallbacks_total = e.fallbacks_total.wrapping_add(1);
        }
    }
}

#[inline]
unsafe fn engine_mut(slot: usize) -> &'static mut CePtEngine {
    &mut (*ptr::addr_of_mut!(CE_PT_ENGINES))[slot]
}

#[inline]
unsafe fn slot_of(gpu_id: u32) -> Option<usize> {
    let mut i = 0usize;
    while i < MAX_CE_PT_GPUS {
        if engine_mut(i).gpu_id == gpu_id {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
const fn align_up_4k(v: u64) -> u64 {
    (v + 0xfff) & !0xfff
}

#[inline]
unsafe fn ring_word(e: &CePtEngine, byte_off: u64) -> *mut u32 {
    e.ring_cpu.add(byte_off as usize).cast::<u32>()
}

#[inline]
unsafe fn ring_qword(e: &CePtEngine, byte_off: u64) -> *mut u64 {
    e.ring_cpu.add(byte_off as usize).cast::<u64>()
}

#[inline]
unsafe fn userd_word(e: &CePtEngine, byte_off: u64) -> *mut u32 {
    e.userd_cpu.add(byte_off as usize).cast::<u32>()
}

#[inline]
unsafe fn disarm_rc_slot(slot: usize) {
    RC_ARMED[slot].store(0, Ordering::Release);
    RC_GPU[slot].store(0, Ordering::Release);
    RC_HIT[slot].store(0, Ordering::Release);
}

#[inline]
unsafe fn channel_owned_for_rpc(e: &CePtEngine, gpu_id: u32) -> bool {
    if e.session == 0
        || crate::gsp_bringup::is_gpu_shutdown(gpu_id)
        || crate::gsp_bringup::session_is_fatal(gpu_id)
    {
        return false;
    }
    #[cfg(test)]
    if test_hooks::sim_rpc_active() {
        return !test_hooks::sim_session_unowned();
    }
    crate::gsp_bringup::session_generation(gpu_id) == Some(e.session)
}

/// Lock-free readiness check for `(gpu_id, session)`.
#[inline]
pub(crate) fn is_ready(gpu_id: u32, session: u64) -> bool {
    if gpu_id == 0 || session == 0 || !enabled() {
        return false;
    }
    let mut i = 0usize;
    while i < MAX_CE_PT_GPUS {
        if CE_PT_READY_GPU[i].load(Ordering::Acquire) == gpu_id
            && CE_PT_READY_SESSION[i].load(Ordering::Acquire) == session
        {
            return RC_HIT[i].load(Ordering::Acquire) == 0
                && !crate::gsp_bringup::is_gpu_shutdown(gpu_id);
        }
        i += 1;
    }
    false
}

/// Returns `(staging_cpu, staging_phys, zero_page_phys)` when the CE PT engine for
/// `(gpu_id, session)` is ready. Caller holds `nv_rs_uvm_lock`.
pub(crate) unsafe fn staging_buffer(gpu_id: u32, session: u64) -> Option<(*mut u8, u64, u64)> {
    if !enabled() || !is_ready(gpu_id, session) {
        return None;
    }
    let slot = slot_of(gpu_id)?;
    let e = engine_mut(slot);
    if e.state != State::Ready
        || e.session != session
        || e.staging_cpu.is_null()
        || e.ring_cpu.is_null()
    {
        return None;
    }
    Some((
        e.staging_cpu,
        e.staging_phys,
        e.ring_phys + pt::CE_PT_ZERO_PAGE_OFFSET,
    ))
}

/// Lock-free Row 5 RC isolation hook called by `gsp_bringup::handle_rc_record`.
/// Returns `true` if `(gpu_id, chid, engine_type)` matched an armed internal CE PT channel
/// (suppressing forwarding into user-channel `rc_notify_targets`).
///
/// L5: skips `ROBUST_CHANNEL_FAST_PATH_ERROR` (returns `false`, matching `ce_scrub::note_rc` and
/// stock `kernel_gsp.c:606-611`), because a FAST_PATH record is not a channel kill.
pub(crate) fn note_rc(gpu_id: u32, chid: u32, engine_type: u32, except_type: u32) -> bool {
    if gpu_id == 0 || except_type == ROBUST_CHANNEL_FAST_PATH_ERROR {
        return false;
    }
    let mut i = 0usize;
    while i < MAX_CE_PT_GPUS {
        if RC_GPU[i].load(Ordering::Acquire) == gpu_id && RC_ARMED[i].load(Ordering::Acquire) != 0 {
            let ch_match = RC_CHID[i].load(Ordering::Acquire) == chid;
            let eng_match = !RC_PER_RUNLIST[i].load(Ordering::Acquire)
                || RC_ENGINE[i].load(Ordering::Acquire) == engine_type;
            if ch_match && eng_match {
                RC_XID[i].store(except_type, Ordering::Release);
                RC_HIT[i].store(1, Ordering::Release);
                CE_PT_READY_GPU[i].store(0, Ordering::Release);
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Sticky lock-free marker set when GSP-RM teardown could not verify GPU stop (never cleared
/// by later `init_for_pool` calls): ensures `CE_PT_PAGE_TREES[slot]` is abandoned rather than
/// freed if the GPU could still walk it.
pub(crate) fn mark_unstopped_gpu(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    for slot in CE_PT_UNSTOPPED_GPU.iter() {
        let cur = slot.load(Ordering::Acquire);
        if cur == gpu_id {
            return;
        }
        if cur == 0
            && slot
                .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
    }
}

fn gpu_marked_unstopped(gpu_id: u32) -> bool {
    if gpu_id == 0 {
        return false;
    }
    for slot in CE_PT_UNSTOPPED_GPU.iter() {
        if slot.load(Ordering::Acquire) == gpu_id {
            return true;
        }
    }
    false
}

/// M1: Called by `rmapi_node::gsp_end_session` right beside `ce_scrub::abandon_tree_of_unstopped_gpu`
/// when GSP-RM could not be verified stopped. Marks `gpu_id` unstopped (sticky) and takes
/// `nv_rs_uvm_lock` under `nv_rs_rmapi_lock` via `nv_rs_uvm_ce_pt_abandon` (`uvm_node.c`) to
/// abandon any kept CE PT sysmem page tree immediately without freeing its pages.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and NOT `nv_rs_uvm_lock`.
#[inline(never)]
pub(crate) unsafe fn abandon_tree_of_unstopped_gpu(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    mark_unstopped_gpu(gpu_id);
    nv_rs_uvm_ce_pt_abandon(gpu_id);
}

/// Inner body of [`abandon_tree_of_unstopped_gpu`], invoked from `nv_rs_uvm_ce_pt_abandon_locked`
/// with `nv_rs_uvm_lock` held.
#[inline(never)]
pub(crate) unsafe fn abandon_tree_of_unstopped_gpu_locked(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    mark_unstopped_gpu(gpu_id);
    let Some(slot) = slot_of(gpu_id) else {
        return;
    };
    let e = engine_mut(slot);
    if e.tree_live {
        crate::uvm_node::abandon_ce_pt_page_tree(slot);
        e.tree_live = false;
        e.tree_kept = false;
        e.tree_session = 0;
    }
}

/// Lock-free PCI `.shutdown` quiesce wait called from `nv_rs_gsp_mark_shutdown` after marking
/// `gpu_id` shut down and before `pci_clear_master`: clears readiness immediately so no new
/// batch starts, then waits up to `CE_PT_SHUTDOWN_QUIESCE_NS` (20 ms) while any already-in-flight
/// waiter continues polling its CE semaphore for up to `CE_PT_SHUTDOWN_QUIESCE_NS` before clearing
/// `CE_PT_IN_FLIGHT` (skipping BAR1 fallback on shutdown).
pub(crate) fn quiesce_shutdown_wait(gpu_id: u32) {
    let mut i = 0usize;
    while i < MAX_CE_PT_GPUS {
        let g = CE_PT_READY_GPU[i].load(Ordering::Acquire);
        if g != 0 && (gpu_id == 0 || g == gpu_id) {
            CE_PT_READY_GPU[i].store(0, Ordering::Release);
        }
        i += 1;
    }
    let deadline = unsafe { ktime_ns() }.saturating_add(effective_shutdown_quiesce_ns());
    let mut polls = 0u32;
    loop {
        polls = polls.wrapping_add(1);
        let mut busy = false;
        let mut j = 0usize;
        while j < MAX_CE_PT_GPUS {
            if CE_PT_IN_FLIGHT[j].load(Ordering::Acquire) {
                let g = RC_GPU[j].load(Ordering::Acquire);
                if gpu_id == 0 || g == 0 || g == gpu_id {
                    busy = true;
                    break;
                }
            }
            j += 1;
        }
        if !busy || polls >= 100_000 || unsafe { ktime_ns() } >= deadline {
            break;
        }
        core::hint::spin_loop();
    }
}

#[inline(never)]
unsafe fn rm_alloc(
    gpu_id: u32,
    h_root: u32,
    h_parent: u32,
    h_new: u32,
    class: u32,
    params: &mut [u8],
) -> NvStatus {
    let mut top = [0u8; 0x20];
    wr32(&mut top, 0x00, h_root);
    wr32(&mut top, 0x04, h_parent);
    wr32(&mut top, 0x08, h_new);
    wr32(&mut top, 0x0c, class);
    crate::gsp_bringup::forward_escape(gpu_id, 0x2b, &mut top, params)
        .unwrap_or(status::INVALID_STATE)
}

#[inline(never)]
unsafe fn rm_control(
    gpu_id: u32,
    h_client: u32,
    h_object: u32,
    cmd: u32,
    params: &mut [u8],
) -> NvStatus {
    #[cfg(test)]
    if let Some(st) = test_hooks::on_sim_rm_control(gpu_id, h_client, h_object, cmd, params) {
        return st;
    }
    let mut top = [0u8; 0x20];
    wr32(&mut top, 0x00, h_client);
    wr32(&mut top, 0x04, h_object);
    wr32(&mut top, 0x08, cmd);
    wr32(&mut top, 0x18, params.len() as u32);
    crate::gsp_bringup::forward_escape(gpu_id, 0x2a, &mut top, params)
        .unwrap_or(status::INVALID_STATE)
}

#[inline(never)]
unsafe fn rm_free(gpu_id: u32, h_client: u32, h_parent: u32, h_object: u32) -> NvStatus {
    #[cfg(test)]
    if let Some(st) = test_hooks::on_sim_rm_free(gpu_id, h_client, h_parent, h_object) {
        return st;
    }
    let mut top = [0u8; 0x10];
    wr32(&mut top, 0x00, h_client);
    wr32(&mut top, 0x04, h_parent);
    wr32(&mut top, 0x08, h_object);
    crate::gsp_bringup::forward_escape(gpu_id, 0x29, &mut top, &mut [])
        .unwrap_or(status::INVALID_STATE)
}

#[inline(never)]
unsafe fn rm_register_sysmem_page(
    gpu_id: u32,
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    phys: u64,
    params: &mut [u8],
) -> NvStatus {
    const OS02_FLAGS: u32 = 0x4000_0010;
    let hdr = AllocMemoryV1301::for_host_sysmem(
        h_client,
        h_device,
        h_memory,
        OS02_FLAGS,
        scrub::SCRUB_USERD_BYTES,
        1,
    );
    let Some(total) = AllocMemoryV1301::encoded_len(1) else {
        return status::INVALID_LIMIT;
    };
    if params.len() < total || hdr.encode(&[phys], &mut params[..total]).is_err() {
        return status::INVALID_ARGUMENT;
    }
    let mut top = [0u8; 0x38];
    wr32(&mut top, 0x00, h_client);
    wr32(&mut top, 0x04, h_device);
    wr32(&mut top, 0x08, h_memory);
    wr32(&mut top, 0x0c, hdr.class);
    wr32(&mut top, 0x10, OS02_FLAGS);
    wr64(&mut top, 0x20, scrub::SCRUB_USERD_BYTES - 1);
    crate::gsp_bringup::forward_escape(gpu_id, 0x27, &mut top, &mut params[..total])
        .unwrap_or(status::INVALID_STATE)
}

#[inline]
unsafe fn alloc_dma_for_pt(gpu_id: u32, session: u64, size: usize) -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some(res) = test_hooks::alloc_mock_dma(size) {
        return Some(res);
    }
    crate::gsp_bringup::alloc_session_dma_in(gpu_id, session, size)
}

#[inline]
unsafe fn dma_cpu_ptr_for_pt(gpu_id: u32, handle: u64) -> Option<(*mut u8, usize)> {
    #[cfg(test)]
    if let Some(res) = test_hooks::mock_dma_cpu_ptr(handle) {
        return Some(res);
    }
    crate::gsp_bringup::session_dma_cpu_ptr(gpu_id, handle)
}

#[inline]
unsafe fn free_dma_for_pt(gpu_id: u32, handle: u64) {
    #[cfg(test)]
    if test_hooks::free_mock_dma(handle) {
        return;
    }
    crate::gsp_bringup::free_session_dma(gpu_id, handle);
}

#[inline(never)]
unsafe fn query_token(gpu_id: u32, h_client: u32, h_channel: u32) -> Option<u32> {
    let mut b = [0u8; pt::WORK_SUBMIT_TOKEN_BYTES];
    if rm_control(
        gpu_id,
        h_client,
        h_channel,
        ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN,
        &mut b,
    ) == NvStatus::OK
    {
        return Some(u32::from_le_bytes(b));
    }
    b = [0u8; pt::WORK_SUBMIT_TOKEN_BYTES];
    if rm_control(
        gpu_id,
        h_client,
        h_channel,
        ctrl_cmd::GPFIFO_INTERNAL_GET_WORK_SUBMIT_TOKEN,
        &mut b,
    ) == NvStatus::OK
    {
        return Some(u32::from_le_bytes(b));
    }
    None
}

/// Queries `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` (`0x2080_2a02`) for logical copy engine `ce`
/// and emits per-LCE provenance (`LOG_PCE_PROVENANCE`, D6):
/// - On GB202 (`use_blackwell_cache`): a live `OK` returning `0` stays `0`, a live non-zero mask
///   that disagrees with `ce_pt_pce_mask_cached` fails that LCE closed (`Some(0)`), and a failed
///   live `0x2080_2a02` falls back to the cached Blackwell CE mapping plan from `GSP_GPU_META`.
#[inline(never)]
unsafe fn query_pce_mask(
    gpu_id: u32,
    h_client: u32,
    ce: u32,
    use_blackwell_cache: bool,
) -> Option<u32> {
    let mut q = [0u8; scrub::CE_GET_CE_PCE_MASK_BYTES];
    if !scrub::encode_ce_pce_mask_query(&mut q, ce) {
        return None;
    }
    let st = rm_control(
        gpu_id,
        h_client,
        pt::H_PT_SUBDEVICE,
        scrub::CMD_CE_GET_CE_PCE_MASK,
        &mut q,
    );
    let planned = if use_blackwell_cache {
        crate::rmapi_node::ce_pt_pce_mask_cached(gpu_id, ce)
    } else {
        None
    };
    let plan_u64 = u64::from(planned.unwrap_or(0));
    if st == NvStatus::OK {
        let live = scrub::decode_ce_pce_mask(&q);
        if let Some(m) = live {
            let packed = (u64::from(m) << 32) | plan_u64;
            if m == 0 {
                nv_rs_uvm_ce_pt_log(
                    gpu_id,
                    LOG_PCE_PROVENANCE,
                    u64::from(ce),
                    u64::from(st.0),
                    packed,
                    pce_src::LIVE_ZERO,
                );
                return Some(0);
            }
            if use_blackwell_cache && planned != Some(m) {
                nv_rs_uvm_ce_pt_log(
                    gpu_id,
                    LOG_PCE_PROVENANCE,
                    u64::from(ce),
                    u64::from(st.0),
                    packed,
                    pce_src::MISMATCH,
                );
                return Some(0);
            }
            nv_rs_uvm_ce_pt_log(
                gpu_id,
                LOG_PCE_PROVENANCE,
                u64::from(ce),
                u64::from(st.0),
                packed,
                pce_src::LIVE,
            );
            return Some(m);
        }
        nv_rs_uvm_ce_pt_log(
            gpu_id,
            LOG_PCE_PROVENANCE,
            u64::from(ce),
            u64::from(st.0),
            plan_u64,
            pce_src::UNAVAILABLE,
        );
        return None;
    }
    if use_blackwell_cache {
        if let Some(cached) = planned {
            nv_rs_uvm_ce_pt_log(
                gpu_id,
                LOG_PCE_PROVENANCE,
                u64::from(ce),
                u64::from(st.0),
                plan_u64,
                pce_src::CACHED,
            );
            return Some(cached);
        }
    }
    nv_rs_uvm_ce_pt_log(
        gpu_id,
        LOG_PCE_PROVENANCE,
        u64::from(ce),
        u64::from(st.0),
        plan_u64,
        pce_src::UNAVAILABLE,
    );
    None
}

#[inline(never)]
unsafe fn claim_slot(gpu_id: u32) -> Option<usize> {
    if let Some(i) = slot_of(gpu_id) {
        return Some(i);
    }
    if let Some(i) = slot_of(0) {
        let e = engine_mut(i);
        e.gpu_id = gpu_id;
        e.session = 0;
        e.state = State::Idle;
        e.client_unconfirmed = false;
        return Some(i);
    }
    let mut i = 0usize;
    while i < MAX_CE_PT_GPUS {
        let e = engine_mut(i);
        if e.h_client == 0 {
            let live = crate::gsp_bringup::session_generation(e.gpu_id);
            let holds_live =
                live.is_some_and(|g| g == e.session || (e.tree_live && g == e.tree_session));
            if !holds_live {
                CE_PT_READY_GPU[i].store(0, Ordering::Release);
                disarm_rc_slot(i);
                if e.tree_live {
                    if gpu_marked_unstopped(e.gpu_id) {
                        crate::uvm_node::abandon_ce_pt_page_tree(i);
                    } else {
                        crate::uvm_node::destroy_ce_pt_page_tree(i);
                    }
                    e.tree_live = false;
                    e.tree_kept = false;
                    e.tree_session = 0;
                }
                e.clear_channel();
                e.client_unconfirmed = false;
                e.gpu_id = gpu_id;
                e.session = 0;
                e.state = State::Idle;
                e.ops_total = 0;
                e.bytes_total = 0;
                e.ns_total = 0;
                e.fallbacks_total = 0;
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Frees GSP-RM client objects and session DMA for `slot`, modeled on `ce_scrub::destroy_channel`.
///
/// M1 invariant: when the client cannot be freed (fatal, shut-down, or stale session, or
/// `STOP_CHANNEL` / `rm_free` returns non-OK), sets `gone = false` and KEEPS the sysmem page
/// tree (`tree_kept = true`), session DMA, and Row 5 RC mailbox intact so an unstopped GPU
/// channel can never walk freed host memory or leak RCs to user channels. Returns `gone`
/// (`true` only when the channel is verifiably stopped and freed).
#[inline(never)]
unsafe fn destroy_channel(
    slot: usize,
    gpu_id: u32,
    skip_stop: bool,
    prior_stop_ok: bool,
) -> bool {
    CE_PT_READY_GPU[slot].store(0, Ordering::Release);
    CE_PT_READY_SESSION[slot].store(0, Ordering::Release);
    let e = engine_mut(slot);
    let own = channel_owned_for_rpc(e, gpu_id);
    let cl = e.h_client;
    let mut gone = !e.client_unconfirmed;
    if cl != 0 {
        if !own {
            gone = false;
        } else {
            let stop_ok = if skip_stop {
                prior_stop_ok
            } else if e.channel_created {
                let mut immediate = [1u8; 1];
                rm_control(
                    gpu_id,
                    cl,
                    pt::H_PT_CHANNEL,
                    scrub::CMD_STOP_CHANNEL,
                    &mut immediate,
                ) == NvStatus::OK
            } else {
                true
            };
            let free_st = rm_free(gpu_id, cl, cl, cl);
            if !stop_ok || free_st != NvStatus::OK {
                gone = false;
            }
        }
    }

    if gone {
        // Disarm RC mailbox strictly AFTER confirmed STOP_CHANNEL and rm_free (Row 5 + M1).
        disarm_rc_slot(slot);
        // D2: honor flush_gpu_l2_sysmem's contract. On GB202, a failed L2 sysmem evict means
        // dirty GPU L2 lines may still target cached USERD/RAMIN/method DMA or sysmem PT pages,
        // so those buffers MUST be quarantined (never freed back to Linux).
        let evict_ok = if e.profile.evict_l2_on_sysmem_free && own {
            if e.tree_live {
                if let Some(root) = crate::uvm_node::ce_pt_page_tree_root(slot) {
                    crate::rmapi_node::flush_gpu_tlb_aperture(gpu_id, root, false);
                }
            }
            crate::rmapi_node::flush_gpu_l2_sysmem(
                gpu_id,
                crate::gsp_bringup::evict_reason::UVM_DESTROY,
                pt::H_PT_CHANNEL,
            )
        } else {
            true
        };
        if own && evict_ok {
            for h in [e.ring_dma, e.staging_dma, e.userd_dma, e.inst_dma, e.mthd_dma] {
                if h != 0 {
                    free_dma_for_pt(gpu_id, h);
                }
            }
        }
        if e.tree_live && !e.tree_kept {
            if !evict_ok || gpu_marked_unstopped(gpu_id) {
                crate::uvm_node::abandon_ce_pt_page_tree(slot);
            } else {
                crate::uvm_node::destroy_ce_pt_page_tree(slot);
            }
            e.tree_live = false;
            e.tree_session = 0;
        }
    } else if e.tree_live {
        // Unconfirmed stop/free: keep page tree, DMA, and RC mailbox until session teardown
        // verifies GPU stop (or `abandon_tree_of_unstopped_gpu` abandons it permanently).
        e.tree_kept = true;
    }

    e.client_unconfirmed = !gone;
    e.clear_channel();
    gone
}

/// Initializes the per-GPU CE page-table channel when `uvm_pt_ce_write=1` and a `VidPtPool`
/// becomes active. Runs a two-batch guard-banded DMA copy self-test on `(test_fb_phys, test_io)`
/// before marking the engine `Ready`; any failure cleans up fail-closed and reports whether
/// `test_fb_phys` may safely return to `VidPtPool`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock`.
#[inline(never)]
pub(crate) unsafe fn init_for_pool(
    gpu_id: u32,
    session: u64,
    test_fb_phys: u64,
    test_io: *mut c_void,
) -> InitOutcome {
    if !enabled() || gpu_id == 0 || session == 0 || test_fb_phys == 0 || test_io.is_null() {
        return InitOutcome::NotAttempted;
    }
    if crate::gsp_bringup::is_gpu_shutdown(gpu_id) || crate::gsp_bringup::session_is_fatal(gpu_id) {
        return InitOutcome::NotAttempted;
    }
    let Some(slot) = claim_slot(gpu_id) else {
        return InitOutcome::NotAttempted;
    };
    {
        let e = engine_mut(slot);
        if e.session == session && e.state == State::Ready {
            return InitOutcome::Ready;
        }
        if e.tree_live && e.tree_kept && e.tree_session == session {
            // Earlier channel in this session had an unconfirmed free and may still walk its kept
            // page tree: refuse a new channel until the session ends (ce_scrub::init_gpu parity).
            e.session = session;
            e.state = State::Failed;
            return InitOutcome::NotAttempted;
        }
        if e.h_client != 0 {
            let _ = destroy_channel(slot, gpu_id, false, true);
        }
        // Any remaining page tree belongs to an earlier session: abandon if the GPU was marked
        // unstopped (sticky), otherwise destroy now that that session ended cleanly.
        if e.tree_live {
            if gpu_marked_unstopped(gpu_id) {
                crate::uvm_node::abandon_ce_pt_page_tree(slot);
            } else {
                crate::uvm_node::destroy_ce_pt_page_tree(slot);
            }
            e.tree_live = false;
            e.tree_kept = false;
            e.tree_session = 0;
        }
        disarm_rc_slot(slot);
        e.client_unconfirmed = false;
        e.session = session;
        e.state = State::Failed;
        e.ops_total = 0;
        e.bytes_total = 0;
        e.ns_total = 0;
        e.fallbacks_total = 0;
    }

    match setup_inner(slot, gpu_id, session, test_fb_phys, test_io) {
        Ok(()) => {
            // Re-zero the temporary page cleanly before returning it to the pool.
            nv_rs_uvm_pt_io_zero(test_io);
            nv_rs_uvm_pt_io_flush(test_io);
            let e = engine_mut(slot);
            e.state = State::Ready;
            CE_PT_READY_SESSION[slot].store(session, Ordering::Release);
            CE_PT_READY_GPU[slot].store(gpu_id, Ordering::Release);
            nv_rs_gsp_diag(
                DIAG_CE_PT_INIT,
                (u64::from(gpu_id) << 32) | u64::from(e.ce),
                u64::from(e.pce_mask),
                (u64::from(e.runlist) << 32) | u64::from(e.chid),
                u64::from(e.token),
            );
            nv_rs_uvm_ce_pt_log(
                gpu_id,
                LOG_READY,
                u64::from(e.ce),
                u64::from(e.pce_mask),
                u64::from(e.chid),
                u64::from(e.runlist),
            );
            InitOutcome::Ready
        }
        Err((s_step, st, detail)) => {
            let ce = engine_mut(slot).ce;
            // L2: stop and confirm channel FIRST before touching test_io or handing test_fb back.
            let confirmed = destroy_channel(slot, gpu_id, false, true);
            engine_mut(slot).state = State::Failed;
            nv_rs_gsp_diag(
                DIAG_CE_PT_INIT,
                (u64::from(gpu_id) << 32) | 0x8000_0000 | s_step,
                u64::from(st.0),
                detail,
                u64::from(ce),
            );
            nv_rs_uvm_ce_pt_log(
                gpu_id,
                LOG_SETUP_FAILED,
                s_step,
                u64::from(st.0),
                detail,
                u64::from(ce),
            );
            if s_step == step::SELFTEST {
                if confirmed {
                    nv_rs_uvm_pt_io_zero(test_io);
                    nv_rs_uvm_pt_io_flush(test_io);
                    InitOutcome::FailedConfirmed
                } else {
                    // Channel may still write test_fb: leave test_io untouched and leak test_fb!
                    InitOutcome::FailedUnconfirmed
                }
            } else {
                InitOutcome::FailedConfirmed
            }
        }
    }
}

#[inline(never)]
unsafe fn setup_inner(
    slot: usize,
    gpu_id: u32,
    session: u64,
    test_fb_phys: u64,
    test_io: *mut c_void,
) -> Result<(), (u64, NvStatus, u64)> {
    let Some((chip, family, chip_impl)) = crate::gsp_bringup::session_identity(gpu_id) else {
        return Err((step::PROFILE, status::NOT_SUPPORTED, 0));
    };
    let Some(profile) = pt::CePtChipProfile::for_chip(chip, Some(family), chip_impl) else {
        return Err((step::PROFILE, status::NOT_SUPPORTED, chip_impl.unwrap_or(0) as u64));
    };
    let is_615 = crate::rmapi_node::is_gsp_abi_615();
    if profile.use_blackwell_ce_caps && is_615 {
        return Err((step::PROFILE, status::NOT_SUPPORTED, 615));
    }
    let mmu_v3 = crate::rmapi_node::gpu_uses_mmu_v3(gpu_id);
    if mmu_v3 != profile.mmu_v3 {
        return Err((step::META, status::INVALID_STATE, u64::from(mmu_v3)));
    }
    let mthd_bytes = crate::rmapi_node::ce_scrub_fault_buf_size(gpu_id)
        .filter(|&b| b != 0)
        .ok_or((step::META, status::INVALID_STATE, 0))?;
    let mthd_stride = align_up_4k(u64::from(mthd_bytes));

    let params = &mut *ptr::addr_of_mut!(CE_PT_PARAMS);

    // 1. Allocate privileged GSP-RM root client handle (disjoint namespace 0xc1e0_7000..703f).
    //    Matches ce_scrub.rs: 0-byte empty params and retry only on INSERT_DUPLICATE_NAME.
    let mut cl = 0u32;
    let mut last_st = status::INVALID_STATE;
    let mut attempt = 0u32;
    while attempt < pt::CE_PT_CLIENT_ATTEMPTS {
        let cand = pt::ce_pt_client_handle(slot as u32, attempt);
        let st = rm_alloc(gpu_id, cand, cand, cand, scrub::NV01_ROOT, &mut params[..pt::CLIENT_ALLOC_PARAMS_BYTES]);
        if st == NvStatus::OK {
            cl = cand;
            break;
        }
        last_st = st;
        if st != status::INSERT_DUPLICATE_NAME {
            break;
        }
        attempt += 1;
    }
    if cl == 0 {
        return Err((step::CLIENT, last_st, u64::from(attempt)));
    }
    {
        let e = engine_mut(slot);
        e.profile = profile;
        e.h_client = cl;
        e.mthd_bytes = u64::from(mthd_bytes);
        e.mthd_stride = mthd_stride;
    }

    // 2. Device (NV0080_ALLOC_PARAMETERS = 0x38 bytes) + Subdevice (4 bytes), exact ce_scrub parity.
    if !scrub::encode_device_alloc(params, cl) {
        return Err((step::DEVICE, status::INVALID_ARGUMENT, 0));
    }
    let st = rm_alloc(
        gpu_id,
        cl,
        cl,
        pt::H_PT_DEVICE,
        scrub::NV01_DEVICE_0,
        &mut params[..pt::DEVICE_ALLOC_PARAMS_BYTES],
    );
    if st != NvStatus::OK {
        return Err((step::DEVICE, st, 0));
    }
    scrub::zero_params(&mut params[..pt::SUBDEVICE_ALLOC_PARAMS_BYTES]);
    let st = rm_alloc(
        gpu_id,
        cl,
        pt::H_PT_DEVICE,
        pt::H_PT_SUBDEVICE,
        scrub::NV20_SUBDEVICE_0,
        &mut params[..pt::SUBDEVICE_ALLOC_PARAMS_BYTES],
    );
    if st != NvStatus::OK {
        return Err((step::SUBDEVICE, st, 0));
    }

    // 3. Discover async non-GRCE Copy Engine with PCEs disjoint from active CE scrub lanes (L3).
    scrub::zero_params(&mut params[..scrub::CE_GET_ALL_CAPS_BYTES]);
    let caps_st = crate::rmapi_node::ce_pt_all_caps(
        gpu_id,
        cl,
        pt::H_PT_SUBDEVICE,
        profile.use_blackwell_ce_caps,
        &mut params[..scrub::CE_GET_ALL_CAPS_BYTES],
    );
    let caps_slice = (caps_st == NvStatus::OK).then_some(&params[..scrub::CE_GET_ALL_CAPS_BYTES]);
    let (avoid_pce, avoid_ce) = crate::ce_scrub::active_pce_and_ce_masks(gpu_id);
    let Some((ce, pce_mask, overlapped)) = pt::select_pt_ce(
        &profile,
        caps_slice,
        avoid_pce,
        avoid_ce,
        |eng| crate::rmapi_node::ce_scrub_runlist(gpu_id, eng).is_some(),
        |ce_idx| query_pce_mask(gpu_id, cl, ce_idx, profile.use_blackwell_ce_caps),
    ) else {
        let detail = (u64::from(avoid_pce) << 32) | u64::from(avoid_ce);
        return Err((step::CE_SELECT, caps_st, detail));
    };
    if overlapped {
        nv_rs_uvm_ce_pt_log(
            gpu_id,
            LOG_PCE_OVERLAP,
            u64::from(ce),
            u64::from(pce_mask),
            u64::from(avoid_pce),
            u64::from(avoid_ce),
        );
    }
    let engine_type = pt::pt_copy_engine_type(ce);
    {
        let e = engine_mut(slot);
        e.ce = ce;
        e.engine_type = engine_type;
        e.pce_mask = pce_mask;
    }

    // 4. Allocate session DMA: 16 KiB ring (includes permanent 4 KiB zero page),
    //    256 KiB staging buffer, 4 KiB USERD, RAMIN instance, 2x fault method buffers.
    let (ring_dma, ring_phys) = alloc_dma_for_pt(gpu_id, session, pt::CE_PT_RING_BYTES as usize)
        .ok_or((step::DMA, status::NO_MEMORY, pt::CE_PT_RING_BYTES))?;
    engine_mut(slot).ring_dma = ring_dma;
    engine_mut(slot).ring_phys = ring_phys;

    let (staging_dma, staging_phys) =
        alloc_dma_for_pt(gpu_id, session, pt::CE_PT_STAGING_BYTES)
            .ok_or((step::DMA, status::NO_MEMORY, pt::CE_PT_STAGING_BYTES as u64))?;
    engine_mut(slot).staging_dma = staging_dma;
    engine_mut(slot).staging_phys = staging_phys;

    let (userd_dma, userd_phys) =
        alloc_dma_for_pt(gpu_id, session, scrub::SCRUB_USERD_BYTES as usize)
            .ok_or((step::DMA, status::NO_MEMORY, scrub::SCRUB_USERD_BYTES))?;
    engine_mut(slot).userd_dma = userd_dma;
    engine_mut(slot).userd_phys = userd_phys;

    let inst_bytes = align_up_4k(NV_RAMIN_ALLOC_SIZE);
    let (inst_dma, inst_phys) = alloc_dma_for_pt(gpu_id, session, inst_bytes as usize)
        .ok_or((step::DMA, status::NO_MEMORY, inst_bytes))?;
    engine_mut(slot).inst_dma = inst_dma;
    engine_mut(slot).inst_phys = inst_phys;

    let mthd_total = 2 * mthd_stride;
    let (mthd_dma, mthd_phys) = alloc_dma_for_pt(gpu_id, session, mthd_total as usize)
        .ok_or((step::DMA, status::NO_MEMORY, mthd_total))?;
    engine_mut(slot).mthd_dma = mthd_dma;
    engine_mut(slot).mthd_phys = mthd_phys;

    // D8: verify 4 KiB alignment on all 5 session DMA buffers (5-bit mismatch mask in detail)
    // and verify CE physical address limits on ring_phys and staging_phys (the buffers addressed
    // by physical CE DMA source/ring offsets).
    let align_bad = u64::from((ring_phys & 0xfff) != 0)
        | (u64::from((staging_phys & 0xfff) != 0) << 1)
        | (u64::from((userd_phys & 0xfff) != 0) << 2)
        | (u64::from((inst_phys & 0xfff) != 0) << 3)
        | (u64::from((mthd_phys & 0xfff) != 0) << 4);
    if align_bad != 0 {
        return Err((step::DMA, status::INVALID_ADDRESS, align_bad));
    }
    let addr_lim = profile.ce_addr_limit();
    if staging_phys.checked_add(pt::CE_PT_STAGING_BYTES as u64).is_none_or(|e| e > addr_lim)
        || ring_phys.checked_add(pt::CE_PT_RING_BYTES).is_none_or(|e| e > addr_lim)
    {
        return Err((step::DMA, status::INVALID_LIMIT, staging_phys));
    }

    let (ring_cpu, ring_len) = dma_cpu_ptr_for_pt(gpu_id, ring_dma)
        .ok_or((step::DMA, status::INVALID_STATE, ring_dma))?;
    let (staging_cpu, staging_len) = dma_cpu_ptr_for_pt(gpu_id, staging_dma)
        .ok_or((step::DMA, status::INVALID_STATE, staging_dma))?;
    let (userd_cpu, userd_len) = dma_cpu_ptr_for_pt(gpu_id, userd_dma)
        .ok_or((step::DMA, status::INVALID_STATE, userd_dma))?;
    if ring_cpu.is_null()
        || ring_len < pt::CE_PT_RING_BYTES as usize
        || staging_cpu.is_null()
        || staging_len < pt::CE_PT_STAGING_BYTES
        || userd_cpu.is_null()
        || userd_len < scrub::SCRUB_USERD_BYTES as usize
    {
        return Err((step::DMA, status::INVALID_STATE, 1));
    }
    {
        let e = engine_mut(slot);
        e.ring_cpu = ring_cpu;
        e.staging_cpu = staging_cpu;
        e.userd_cpu = userd_cpu;
    }

    // 5. VASpace + Page Tree + SetPageDirectory
    pt::encode_pt_vaspace_alloc(params, nv_rs_gsp_vas_replay(), mmu_v3);
    let st = rm_alloc(
        gpu_id,
        cl,
        pt::H_PT_DEVICE,
        pt::H_PT_VASPACE,
        scrub::FERMI_VASPACE_A,
        &mut params[..NV_VASPACE_ALLOC_PARAMS_BYTES],
    );
    if st != NvStatus::OK {
        return Err((step::VASPACE, st, 0));
    }
    let root = crate::uvm_node::build_ce_pt_page_tree(
        slot,
        gpu_id,
        pt::CE_PT_VA_BASE,
        ring_phys,
        pt::CE_PT_RING_BYTES,
    )
    .ok_or((step::PAGE_TREE, status::NO_MEMORY, ring_phys))?;
    {
        let e = engine_mut(slot);
        e.tree_live = true;
        e.tree_kept = false;
        e.tree_session = session;
    }
    let pd = SetPageDirectoryParams::for_uvm_vaspace(
        root,
        profile.pdb_entries(),
        true,
        pt::H_PT_VASPACE,
        0,
    );
    let mut pbuf = [0u8; SET_PAGE_DIR_CTRL_BYTES];
    if pd.encode(&mut pbuf).is_err() {
        return Err((step::PAGE_DIR, status::INVALID_ARGUMENT, root));
    }
    let st = rm_control(
        gpu_id,
        cl,
        pt::H_PT_DEVICE,
        ctrl_cmd::DMA_SET_PAGE_DIRECTORY,
        &mut pbuf,
    );
    if st != NvStatus::OK {
        return Err((step::PAGE_DIR, st, root));
    }
    crate::rmapi_node::flush_gpu_tlb_aperture(gpu_id, root, false);

    // 6. TSG + Fault Method Buffers (normal interleave so PT updates are not starved behind
    //    LOW-interleave background scrubbing)
    let Some(tsg_bytes) = scrub::encode_tsg_alloc(params, pt::H_PT_VASPACE, engine_type, is_615)
    else {
        return Err((step::TSG, status::INVALID_ARGUMENT, 0));
    };
    let st = rm_alloc(
        gpu_id,
        cl,
        pt::H_PT_DEVICE,
        pt::H_PT_TSG,
        scrub::KEPLER_CHANNEL_GROUP_A,
        &mut params[..tsg_bytes],
    );
    if st != NvStatus::OK {
        return Err((step::TSG, st, u64::from(engine_type)));
    }
    let mthd = [mthd_phys, mthd_phys + mthd_stride];
    {
        let Ok(fb) = <&mut [u8; TSG_PROMOTE_FAULT_BUF_BYTES]>::try_from(
            &mut params[..TSG_PROMOTE_FAULT_BUF_BYTES],
        ) else {
            return Err((step::FAULT_BUFS, status::INVALID_ARGUMENT, 0));
        };
        encode_tsg_promote_fault_bufs(&mthd, u64::from(mthd_bytes), fb);
    }
    let st = rm_control(
        gpu_id,
        cl,
        pt::H_PT_TSG,
        ctrl_cmd::TSG_PROMOTE_FAULT_METHOD_BUFFERS,
        &mut params[..TSG_PROMOTE_FAULT_BUF_BYTES],
    );
    if st != NvStatus::OK && st != status::NOT_SUPPORTED {
        return Err((step::FAULT_BUFS, st, u64::from(mthd_bytes)));
    }

    // 7. USERD + Channel + Copy Object + Schedule + Work Submit Token
    let st = rm_register_sysmem_page(
        gpu_id,
        cl,
        pt::H_PT_DEVICE,
        pt::H_PT_USERD,
        userd_phys,
        params,
    );
    if st != NvStatus::OK {
        return Err((step::USERD, st, userd_phys));
    }
    let alloc = scrub::ScrubChannelAlloc {
        h_userd: pt::H_PT_USERD,
        engine_type,
        gpfifo_va: pt::CE_PT_GPFIFO_VA,
        inst_phys,
        userd_phys,
        mthd_phys: mthd[0],
        mthd_bytes: u64::from(mthd_bytes),
    };
    let Some(chan_bytes) = scrub::encode_channel_alloc(params, &alloc, is_615) else {
        return Err((step::CHANNEL, status::INVALID_ARGUMENT, 0));
    };
    let st = rm_alloc(
        gpu_id,
        cl,
        pt::H_PT_TSG,
        pt::H_PT_CHANNEL,
        profile.channel_class,
        &mut params[..chan_bytes],
    );
    if st != NvStatus::OK {
        return Err((step::CHANNEL, st, u64::from(profile.channel_class)));
    }
    engine_mut(slot).channel_created = true;
    scrub::encode_copy_alloc(params, engine_type);
    let st = rm_alloc(
        gpu_id,
        cl,
        pt::H_PT_CHANNEL,
        pt::H_PT_COPY,
        profile.ce_class,
        &mut params[..scrub::COPY_ALLOC_PARAMS_BYTES],
    );
    if st != NvStatus::OK {
        return Err((step::COPY, st, u64::from(profile.ce_class)));
    }
    scrub::encode_gpfifo_schedule(params);
    let st = rm_control(
        gpu_id,
        cl,
        pt::H_PT_CHANNEL,
        scrub::CMD_GPFIFO_SCHEDULE,
        &mut params[..scrub::GPFIFO_SCHEDULE_BYTES],
    );
    if st != NvStatus::OK {
        return Err((step::SCHEDULE, st, 0));
    }
    let Some(token) = query_token(gpu_id, cl, pt::H_PT_CHANNEL) else {
        return Err((step::TOKEN, status::INVALID_STATE, 0));
    };
    if profile.require_doorbell_bit30 && (token & pt::GB202_DOORBELL_TOKEN_BIT30) == 0 {
        return Err((step::TOKEN, status::INVALID_STATE, u64::from(token)));
    }
    let (runlist, chid) = decode_ga100_work_submit_token(token);
    if let Some(table_rl) = crate::rmapi_node::ce_scrub_runlist(gpu_id, engine_type) {
        if table_rl != runlist {
            return Err((step::TOKEN, status::INVALID_STATE, u64::from(token)));
        }
    }
    if !profile.per_runlist_chram {
        crate::rmapi_node::ce_scrub_reserve_chid(gpu_id, chid);
    }

    // Arm Row 5 RC isolation mailbox before the self-test doorbell rings.
    {
        let e = engine_mut(slot);
        e.runlist = runlist;
        e.chid = chid;
        e.token = token;
        e.gp_put = 0;
        e.next_ticket = 1;
        ptr::write_volatile(ring_word(e, pt::CE_PT_CE_SEMA_OFFSET), 0);
        ptr::write_volatile(ring_word(e, pt::CE_PT_HOST_SEMA_OFFSET), 0);
    }
    RC_CHID[slot].store(chid, Ordering::Release);
    RC_ENGINE[slot].store(engine_type, Ordering::Release);
    RC_PER_RUNLIST[slot].store(profile.per_runlist_chram, Ordering::Release);
    RC_HIT[slot].store(0, Ordering::Release);
    RC_XID[slot].store(0, Ordering::Release);
    RC_GPU[slot].store(gpu_id, Ordering::Release);
    RC_ARMED[slot].store(1, Ordering::Release);

    // 8. Two-batch DMA self-test (M4 + L2):
    //    - All guard, sentinel, and body qwords have bit 0 (PTE VALID) CLEAR.
    //    - Batch 1 (pushbuffer block 0): staging copy [64..320) + pipelined zero-page copy
    //      [320..448), verifying guards [0..64) and [448..512) untouched + body + zeros exact.
    //    - Batch 2 (pushbuffer block 1): rewrites the same staging offsets [0..512) (full 4 KiB)
    //      with distinct values and copies all 512 qwords into test_fb, proving block-1 ping-pong,
    //      full-page copy, and coherent sysmem visibility across reused staging lines.
    //    - L2: on failure, do NOT touch test_io here; init_for_pool stops and confirms channel
    //      first before deciding whether to zero+free or leak test_fb.
    if !run_selftest(slot, gpu_id, session, test_fb_phys, test_io) {
        return Err((step::SELFTEST, status::INVALID_DATA, test_fb_phys));
    }
    Ok(())
}

#[inline(never)]
unsafe fn run_selftest(
    slot: usize,
    gpu_id: u32,
    session: u64,
    test_fb_phys: u64,
    test_io: *mut c_void,
) -> bool {
    // L2: every qword has bit 0 (PTE VALID) clear (`((val & 1) == 0)`).
    const GUARD_LO: u64 = 0x5a5a_ce70_1111_0000;
    const GUARD_HI: u64 = 0xa5a5_ce70_2222_0000;
    const SENTINEL: u64 = 0x0bad_0bad_0bad_0ba0;
    const BODY1_BASE: u64 = 0xdead_beef_705c_0000;
    const BODY2_BASE: u64 = 0xcafe_babe_705c_0000;
    const FIRST_SLOT: usize = 64;
    const STAGE_SLOTS: usize = 256;
    const ZERO_START: usize = FIRST_SLOT + STAGE_SLOTS; // 320
    const ZERO_SLOTS: usize = 128;
    const END_SLOT: usize = ZERO_START + ZERO_SLOTS; // 448

    // Batch 1 pre-fill over BAR1: guards + non-zero unwritten sentinel in both target ranges.
    let mut i = 0usize;
    while i < 512 {
        let g = if i < FIRST_SLOT {
            GUARD_LO | ((i as u64) << 1)
        } else if i >= END_SLOT {
            GUARD_HI | ((i as u64) << 1)
        } else {
            SENTINEL
        };
        nv_rs_uvm_pt_io_write64(test_io, (i as u32) * 8, g);
        i += 1;
    }
    nv_rs_uvm_pt_io_flush(test_io);

    let e = engine_mut(slot);
    let stg = e.staging_cpu as *mut u64;
    let mut k = 0usize;
    while k < STAGE_SLOTS {
        ptr::write_volatile(stg.add(k), BODY1_BASE | ((k as u64) << 1));
        k += 1;
    }
    let ops1 = [
        CePhysCopyOp {
            src_pa: e.staging_phys,
            dst_pa: test_fb_phys + (FIRST_SLOT as u64) * 8,
            bytes: (STAGE_SLOTS as u32) * 8,
        },
        CePhysCopyOp {
            src_pa: e.ring_phys + pt::CE_PT_ZERO_PAGE_OFFSET,
            dst_pa: test_fb_phys + (ZERO_START as u64) * 8,
            bytes: (ZERO_SLOTS as u32) * 8,
        },
    ];
    if submit_and_wait_slot(slot, gpu_id, session, &ops1, true) != SubmitOutcome::Done {
        return false;
    }
    let mut j = 0usize;
    while j < 512 {
        let got = nv_rs_uvm_pt_io_read64(test_io, (j as u32) * 8);
        let want = if j < FIRST_SLOT {
            GUARD_LO | ((j as u64) << 1)
        } else if j < ZERO_START {
            BODY1_BASE | (((j - FIRST_SLOT) as u64) << 1)
        } else if j < END_SLOT {
            0
        } else {
            GUARD_HI | ((j as u64) << 1)
        };
        if got != want {
            return false;
        }
        j += 1;
    }

    // Batch 2 (pushbuffer block 1): rewrite same staging offsets [0..512) (full 4 KiB page)
    // and copy over the entire test page.
    let e = engine_mut(slot);
    let stg = e.staging_cpu as *mut u64;
    let mut m = 0usize;
    while m < 512 {
        ptr::write_volatile(stg.add(m), BODY2_BASE | ((m as u64) << 1));
        m += 1;
    }
    let ops2 = [CePhysCopyOp {
        src_pa: e.staging_phys,
        dst_pa: test_fb_phys,
        bytes: 4096,
    }];
    if submit_and_wait_slot(slot, gpu_id, session, &ops2, true) != SubmitOutcome::Done {
        return false;
    }
    let mut r = 0usize;
    while r < 512 {
        let got = nv_rs_uvm_pt_io_read64(test_io, (r as u32) * 8);
        let want = BODY2_BASE | ((r as u64) << 1);
        if got != want {
            return false;
        }
        r += 1;
    }
    true
}

/// Submits a batch of `1..=64` coherent-sysmem -> local-FB physical DMA copies and waits
/// synchronously for the trailing `FLUSH_ENABLE_TRUE | FLUSH_TYPE_SYS` CE semaphore release.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock` ONLY (NEVER acquires `nv_rs_rmapi_lock`). Returns
/// [`SubmitOutcome::Done`] when every copy is globally visible in VRAM,
/// [`SubmitOutcome::FallbackBar1`] ONLY when GSP-RM confirmed the channel stopped and freed
/// (safe for BAR1 rewrite), or [`SubmitOutcome::UnconfirmedQuarantine`] when stop could not
/// be confirmed (caller MUST quarantine all batch pages and fail the operation).
#[inline(never)]
pub(crate) unsafe fn submit_and_wait(
    gpu_id: u32,
    session: u64,
    ops: &[CePhysCopyOp],
) -> SubmitOutcome {
    if ops.is_empty() || ops.len() > pt::CE_PT_MAX_BATCH_OPS {
        return SubmitOutcome::FallbackBar1;
    }
    let Some(slot) = slot_of(gpu_id) else {
        note_external_fallback(gpu_id);
        return SubmitOutcome::FallbackBar1;
    };
    let e = engine_mut(slot);
    if e.state != State::Ready || e.session != session {
        note_external_fallback(gpu_id);
        return SubmitOutcome::FallbackBar1;
    }
    submit_and_wait_slot(slot, gpu_id, session, ops, false)
}

#[inline(never)]
unsafe fn record_failure_diag_and_log(
    slot: usize,
    gpu_id: u32,
    reason: u64,
    detail: u64,
    selftest: bool,
    confirmed: bool,
) {
    if selftest {
        return;
    }
    let e = engine_mut(slot);
    e.fallbacks_total = e.fallbacks_total.wrapping_add(1);
    let fb = STAT_CE_PT_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
    let tag_bits = if confirmed { 0 } else { 0x8000_0000u64 };
    nv_rs_gsp_diag(
        DIAG_CE_PT_FALLBACK,
        (u64::from(gpu_id) << 32) | tag_bits | reason,
        detail,
        e.ops_total,
        fb,
    );
    if confirmed {
        nv_rs_uvm_ce_pt_log(
            gpu_id,
            LOG_RUNTIME_FALLBACK,
            reason,
            e.ops_total,
            e.bytes_total,
            fb,
        );
    } else {
        nv_rs_uvm_ce_pt_log(
            gpu_id,
            LOG_UNCONFIRMED_QUARANTINE,
            reason,
            detail,
            e.ops_total,
            fb,
        );
    }
}

/// Fail-closed recovery for a batch already published to GPFIFO / USERD `GP_PUT` (H1),
/// modeled on `ce_scrub::fail_lane` under `nv_rs_uvm_lock -> GspRpcGuard`:
/// 1. Disables readiness immediately.
/// 2. Sends immediate `STOP_CHANNEL` when the session is owned, then re-reads the CE semaphore;
///    if the semaphore reached `ticket`, the batch completed cleanly -> retires the channel and
///    returns [`SubmitOutcome::Done`] (no BAR1 rewrite needed).
/// 3. Otherwise frees the client via [`destroy_channel`]. Returns [`SubmitOutcome::FallbackBar1`]
///    ONLY when GSP-RM confirmed both `STOP_CHANNEL` and `rm_free`; otherwise returns
///    [`SubmitOutcome::UnconfirmedQuarantine`].
#[inline(never)]
unsafe fn stop_and_retire_after_publish(
    slot: usize,
    gpu_id: u32,
    ticket: u32,
    reason: u64,
    detail: u64,
    selftest: bool,
) -> SubmitOutcome {
    CE_PT_READY_GPU[slot].store(0, Ordering::Release);
    CE_PT_READY_SESSION[slot].store(0, Ordering::Release);
    let e = engine_mut(slot);
    e.state = State::Failed;

    let own = channel_owned_for_rpc(e, gpu_id);
    let cl = e.h_client;
    let sema_ptr = if e.ring_cpu.is_null() {
        ptr::null()
    } else {
        ring_word(e, pt::CE_PT_CE_SEMA_OFFSET).cast_const()
    };

    let mut stop_ok = false;
    if own && cl != 0 && e.channel_created {
        let mut immediate = [1u8; 1];
        let st = rm_control(
            gpu_id,
            cl,
            pt::H_PT_CHANNEL,
            scrub::CMD_STOP_CHANNEL,
            &mut immediate,
        );
        stop_ok = st == NvStatus::OK;
    }

    // Re-read CE semaphore after STOP_CHANNEL: if hardware finished the batch right before/during
    // stop, it is globally visible in VRAM and needs no BAR1 rewrite or quarantine.
    let completed_late = !sema_ptr.is_null() && sema_reached(ptr::read_volatile(sema_ptr), ticket);
    if completed_late {
        nv_rs_ce_scrub_rmb();
    }

    let free_confirmed = destroy_channel(slot, gpu_id, true, stop_ok);
    CE_PT_IN_FLIGHT[slot].store(false, Ordering::Release);

    if completed_late {
        record_failure_diag_and_log(slot, gpu_id, reason, detail, selftest, true);
        return SubmitOutcome::Done;
    }

    let confirmed = stop_ok && free_confirmed;
    record_failure_diag_and_log(slot, gpu_id, reason, detail, selftest, confirmed);
    if confirmed {
        SubmitOutcome::FallbackBar1
    } else {
        SubmitOutcome::UnconfirmedQuarantine
    }
}

#[inline(never)]
unsafe fn fail_before_publish(
    slot: usize,
    gpu_id: u32,
    reason: u64,
    detail: u64,
    selftest: bool,
    is_shutdown: bool,
) -> SubmitOutcome {
    CE_PT_READY_GPU[slot].store(0, Ordering::Release);
    CE_PT_READY_SESSION[slot].store(0, Ordering::Release);
    engine_mut(slot).state = State::Failed;
    let confirmed = destroy_channel(slot, gpu_id, false, true);
    if is_shutdown {
        // L1: never run BAR1 fallback on a GPU being shut down.
        record_failure_diag_and_log(slot, gpu_id, reason, detail, selftest, false);
        return SubmitOutcome::UnconfirmedQuarantine;
    }
    record_failure_diag_and_log(slot, gpu_id, reason, detail, selftest, confirmed);
    if confirmed {
        SubmitOutcome::FallbackBar1
    } else {
        SubmitOutcome::UnconfirmedQuarantine
    }
}

#[inline(never)]
unsafe fn submit_and_wait_slot(
    slot: usize,
    gpu_id: u32,
    session: u64,
    ops: &[CePhysCopyOp],
    selftest: bool,
) -> SubmitOutcome {
    if crate::gsp_bringup::is_gpu_shutdown(gpu_id) {
        return fail_before_publish(slot, gpu_id, fallback_reason::SHUTDOWN, 0, selftest, true);
    }
    if RC_HIT[slot].load(Ordering::Acquire) != 0 {
        let xid = RC_XID[slot].load(Ordering::Acquire);
        return fail_before_publish(
            slot,
            gpu_id,
            fallback_reason::RC_HIT,
            u64::from(xid),
            selftest,
            false,
        );
    }
    #[cfg(not(test))]
    if crate::gsp_bringup::live_session_generation(gpu_id) != Some(session) {
        return fail_before_publish(
            slot,
            gpu_id,
            fallback_reason::SESSION_GONE,
            0,
            selftest,
            false,
        );
    }

    let t_submit_start = ktime_ns();
    let e = engine_mut(slot);
    let gp_slot = e.gp_put;
    let ticket = e.next_ticket;
    let pb_buf = &mut *ptr::addr_of_mut!(CE_PT_PB_SCRATCH);
    let Some(words) = pt::encode_pt_copy_batch(&e.profile, ops, ticket, pb_buf) else {
        return fail_before_publish(
            slot,
            gpu_id,
            fallback_reason::ENCODE_FAILED,
            ops.len() as u64,
            selftest,
            false,
        );
    };
    let Some(gp_entry) = pt::ce_pt_gp_entry(gp_slot, words) else {
        return fail_before_publish(
            slot,
            gpu_id,
            fallback_reason::ENCODE_FAILED,
            words as u64,
            selftest,
            false,
        );
    };

    // Write pushbuffer block into coherent sysmem ring (ping-pong slot 0/1).
    let pb_dst = ring_word(e, pt::pb_block_offset(gp_slot));
    let mut i = 0usize;
    while i < words {
        ptr::write_volatile(pb_dst.add(i), pb_buf[i]);
        i += 1;
    }
    // Order staging PTE stores + pushbuffer writes before GPFIFO entry + GP_PUT.
    nv_rs_ce_scrub_wmb();
    ptr::write_volatile(ring_qword(e, pt::gpfifo_entry_offset(gp_slot)), gp_entry);
    nv_rs_ce_scrub_wmb();

    let next_put = (gp_slot + 1) % pt::CE_PT_GPFIFO_ENTRIES;
    let gp_put_ptr = userd_word(e, scrub::USERD_GP_PUT);
    ptr::write_volatile(gp_put_ptr, next_put);
    if e.profile.readback_gp_put {
        let _ = ptr::read_volatile(gp_put_ptr.cast_const());
    }
    nv_rs_ce_scrub_wmb();

    CE_PT_IN_FLIGHT[slot].store(true, Ordering::Release);
    let ring_res = ring_doorbell_for_engine(gpu_id, session, e, gp_slot, words, ticket);
    if let Err(refuse_code) = ring_res {
        // H1 item 4: restore USERD GP_PUT before stopping & retiring the channel.
        ptr::write_volatile(gp_put_ptr, gp_slot);
        if e.profile.readback_gp_put {
            let _ = ptr::read_volatile(gp_put_ptr.cast_const());
        }
        nv_rs_ce_scrub_wmb();
        return stop_and_retire_after_publish(
            slot,
            gpu_id,
            ticket,
            fallback_reason::DOORBELL_REFUSED,
            u64::from(refuse_code),
            selftest,
        );
    }

    // Advance gp_put and ticket only once doorbell succeeded.
    e.gp_put = next_put;
    e.next_ticket = ticket.wrapping_add(1).max(1);

    // L4: start the completion watchdog strictly AFTER the doorbell returns (excluding GspRpcGuard wait).
    let t_wait_start = ktime_ns();
    let stall_ns = effective_stall_ns(selftest);
    let deadline_ns = t_wait_start.saturating_add(stall_ns);
    let spin_until = t_wait_start.saturating_add(pt::CE_PT_SPIN_NS);
    let ce_sema_ptr = ring_word(e, pt::CE_PT_CE_SEMA_OFFSET).cast_const();
    let host_sema_ptr = ring_word(e, pt::CE_PT_HOST_SEMA_OFFSET).cast_const();
    let gp_get_ptr = userd_word(e, scrub::USERD_GP_GET).cast_const();

    let mut progress_ns = t_wait_start;
    let mut last_ce = ptr::read_volatile(ce_sema_ptr);
    let mut last_host = ptr::read_volatile(host_sema_ptr);
    let mut last_gp_get = ptr::read_volatile(gp_get_ptr);
    let mut shutdown_deadline: Option<u64> = None;
    let mut spins = 0u32;

    enum WaitExit {
        Completed,
        RcHit(u32),
        TimedOut(u32, u32),
        ShutdownExpired(u32),
    }

    let exit = loop {
        #[cfg(test)]
        test_hooks::on_poll(slot, gpu_id, e);

        let got = ptr::read_volatile(ce_sema_ptr);
        if sema_reached(got, ticket) {
            nv_rs_ce_scrub_rmb();
            #[cfg(test)]
            test_hooks::record_order(test_hooks::OrderEvent::CeSemaObserved(ticket));
            break WaitExit::Completed;
        }

        // L1: on PCI .shutdown while a batch is in flight, KEEP CE_PT_IN_FLIGHT set and continue
        // polling the CE semaphore up to CE_PT_SHUTDOWN_QUIESCE_NS (20 ms) before giving up.
        if shutdown_deadline.is_none() && crate::gsp_bringup::is_gpu_shutdown(gpu_id) {
            let now = ktime_ns();
            shutdown_deadline = Some(now.saturating_add(effective_shutdown_quiesce_ns()));
        }

        if let Some(sd) = shutdown_deadline {
            spins = spins.wrapping_add(1);
            if cfg!(test) || (spins & 0x3f) == 0 {
                let now = ktime_ns();
                if now >= sd || spins >= 100_000 {
                    if sema_reached(ptr::read_volatile(ce_sema_ptr), ticket) {
                        nv_rs_ce_scrub_rmb();
                        #[cfg(test)]
                        test_hooks::record_order(test_hooks::OrderEvent::CeSemaObserved(ticket));
                        break WaitExit::Completed;
                    }
                    break WaitExit::ShutdownExpired(got);
                }
                nv_rs_os_busy_us(1);
            } else {
                core::hint::spin_loop();
            }
            continue;
        }

        if RC_HIT[slot].load(Ordering::Acquire) != 0 {
            let xid = RC_XID[slot].load(Ordering::Acquire);
            break WaitExit::RcHit(xid);
        }

        spins = spins.wrapping_add(1);
        if cfg!(test) || (spins & 0x3f) == 0 {
            let now = ktime_ns();
            let host = ptr::read_volatile(host_sema_ptr);
            let gp_get = ptr::read_volatile(gp_get_ptr);
            if got != last_ce || host != last_host || gp_get != last_gp_get {
                last_ce = got;
                last_host = host;
                last_gp_get = gp_get;
                progress_ns = now;
            }
            let hung = if selftest {
                now >= deadline_ns
            } else {
                pt::pt_wait_hung(now, deadline_ns, progress_ns, stall_ns)
            };
            if hung || spins >= 32_000_000 {
                if sema_reached(ptr::read_volatile(ce_sema_ptr), ticket) {
                    nv_rs_ce_scrub_rmb();
                    #[cfg(test)]
                    test_hooks::record_order(test_hooks::OrderEvent::CeSemaObserved(ticket));
                    break WaitExit::Completed;
                }
                break WaitExit::TimedOut(got, host);
            }
            if !cfg!(test) {
                if now >= spin_until {
                    nv_rs_os_sleep_range_us(10, 25);
                } else {
                    nv_rs_os_busy_us(1);
                }
            }
        } else {
            core::hint::spin_loop();
        }
    };

    match exit {
        WaitExit::Completed => {
            CE_PT_IN_FLIGHT[slot].store(false, Ordering::Release);
            if shutdown_deadline.is_some() {
                // Batch completed within the shutdown quiesce window: mark engine failed so no
                // future batch starts, keep tree/DMA (shutdown), and report Done cleanly.
                CE_PT_READY_GPU[slot].store(0, Ordering::Release);
                CE_PT_READY_SESSION[slot].store(0, Ordering::Release);
                e.state = State::Failed;
                let _ = destroy_channel(slot, gpu_id, false, true);
                return SubmitOutcome::Done;
            }
            if !selftest {
                let elapsed = ktime_ns().saturating_sub(t_submit_start);
                let mut bytes = 0u64;
                let mut k = 0usize;
                while k < ops.len() {
                    bytes = bytes.wrapping_add(u64::from(ops[k].bytes));
                    k += 1;
                }
                let ops_n = ops.len() as u64;
                e.ops_total = e.ops_total.wrapping_add(ops_n);
                e.bytes_total = e.bytes_total.wrapping_add(bytes);
                e.ns_total = e.ns_total.wrapping_add(elapsed);
                STAT_CE_PT_OPS.fetch_add(ops_n, Ordering::Relaxed);
                STAT_CE_PT_BYTES.fetch_add(bytes, Ordering::Relaxed);
                STAT_CE_PT_NS.fetch_add(elapsed, Ordering::Relaxed);
            }
            SubmitOutcome::Done
        }
        WaitExit::RcHit(xid) => stop_and_retire_after_publish(
            slot,
            gpu_id,
            ticket,
            fallback_reason::RC_HIT,
            u64::from(xid),
            selftest,
        ),
        WaitExit::TimedOut(got, host) => stop_and_retire_after_publish(
            slot,
            gpu_id,
            ticket,
            fallback_reason::TIMEOUT,
            (u64::from(got) << 32) | u64::from(host),
            selftest,
        ),
        WaitExit::ShutdownExpired(got) => {
            CE_PT_IN_FLIGHT[slot].store(false, Ordering::Release);
            fail_before_publish(
                slot,
                gpu_id,
                fallback_reason::SHUTDOWN,
                u64::from(got),
                selftest,
                true,
            )
        }
    }
}

#[inline]
unsafe fn ring_doorbell_for_engine(
    gpu_id: u32,
    session: u64,
    e: &CePtEngine,
    gp_slot: u32,
    words: usize,
    ticket: u32,
) -> Result<(), u32> {
    #[cfg(test)]
    if let Some(res) = test_hooks::on_doorbell(gpu_id, e, gp_slot, words, ticket) {
        return res;
    }
    let _ = (gp_slot, words, ticket);
    crate::gsp_bringup::ring_usermode_doorbell_for_ce_pt(gpu_id, session, e.token)
}

#[inline]
fn effective_stall_ns(selftest: bool) -> u64 {
    #[cfg(test)]
    {
        let ov = test_hooks::timeout_override_ns();
        if ov != 0 {
            return ov;
        }
    }
    if selftest {
        pt::CE_PT_SELFTEST_TIMEOUT_NS
    } else {
        pt::CE_PT_RUNTIME_STALL_NS
    }
}

#[inline]
fn effective_shutdown_quiesce_ns() -> u64 {
    #[cfg(test)]
    {
        let ov = test_hooks::shutdown_quiesce_override_ns();
        if ov != 0 {
            return ov;
        }
    }
    pt::CE_PT_SHUTDOWN_QUIESCE_NS
}

/// Tears down the CE PT channel for `(gpu_id, session)` and emits telemetry summary.
/// Called from `uvm_node::pt_pool_retire` BEFORE unmapping or freeing the VRAM PT pool.
/// Returns `true` when stop and free were confirmed (or no channel was active), `false` when
/// unconfirmed (page tree, DMA, and RC mailbox kept intact).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock`.
#[inline(never)]
pub(crate) unsafe fn teardown_for_pool(gpu_id: u32, session: u64) -> bool {
    if gpu_id == 0 {
        return true;
    }
    let Some(slot) = slot_of(gpu_id) else {
        return true;
    };
    let e = engine_mut(slot);
    if session != 0 && e.session != session && e.session != 0 {
        return true;
    }
    let ops = e.ops_total;
    let bytes = e.bytes_total;
    let ns = e.ns_total;
    let fb = e.fallbacks_total;
    let had_activity = e.state == State::Ready || ops != 0 || fb != 0 || e.h_client != 0;
    let confirmed = destroy_channel(slot, gpu_id, false, true);
    e.state = State::Idle;
    e.session = 0;
    if had_activity {
        nv_rs_gsp_diag(DIAG_CE_PT_TEARDOWN, ops, bytes, ns, fb);
        nv_rs_uvm_ce_pt_log(gpu_id, LOG_TEARDOWN, ops, bytes, ns, fb);
    }
    confirmed
}

#[cfg(test)]
pub(crate) fn test_pt_ce_write_param() -> bool {
    test_hooks::PARAM_ENABLED.load(Ordering::SeqCst)
}

#[cfg(test)]
pub(crate) mod test_hooks {
    extern crate std;
    use super::*;
    use nv_rs_core::uvm::pushbuffer::{
        method_inc, CE_LAUNCH_DMA, CE_LINE_LENGTH_IN, CE_OFFSET_IN_UPPER, CE_SET_SEMAPHORE_A,
        CE_SET_SRC_PHYS_MODE, HOST_SEMAPHORE_A, HOST_SEM_ADDR_LO, HOST_SET_OBJECT, SUBCH_RM,
    };
    use std::sync::Mutex;
    use std::vec::Vec;

    pub(crate) static PARAM_ENABLED: AtomicBool = AtomicBool::new(false);
    static TIMEOUT_NS: AtomicU64 = AtomicU64::new(0);
    static SHUTDOWN_QUIESCE_NS: AtomicU64 = AtomicU64::new(0);
    /// 0=off (call real ring_usermode_doorbell_for_ce_pt), 1=stepped exec, 2=doorbell_refuse,
    /// 3=hang/timeout (queues batch without completing on polls), 4=RC on poll 2.
    static SIM_MODE: AtomicU32 = AtomicU32::new(0);
    /// When true, `rm_control`/`rm_free` in runtime failure/teardown use synthetic test hooks
    /// instead of `forward_escape`. False for real `init_for_pool` / `forward_escape` tests (M4).
    static SIM_RPC_ACTIVE: AtomicBool = AtomicBool::new(false);
    static SIM_SESSION_UNOWNED: AtomicBool = AtomicBool::new(false);
    static SIM_STOP_OK: AtomicBool = AtomicBool::new(true);
    static SIM_FREE_OK: AtomicBool = AtomicBool::new(true);
    static SIM_LATE_COMPLETE_ON_STOP: AtomicBool = AtomicBool::new(false);
    static SIM_SHUTDOWN_ON_POLL: AtomicU32 = AtomicU32::new(0);
    static SIM_SHUTDOWN_COMPLETE_POLL: AtomicU32 = AtomicU32::new(0);
    static SIM_RC_ON_POLL: AtomicU32 = AtomicU32::new(0);
    static SIM_PROGRESS_POLLS: AtomicU32 = AtomicU32::new(0);
    /// M4 self-test fault injection: 0=none, 1=clobber lo guard, 2=short copy, 3=skip copy.
    static SIM_SELFTEST_FAULT: AtomicU32 = AtomicU32::new(0);

    static SIM_DOORBELLS: AtomicU64 = AtomicU64::new(0);
    static SIM_COPIES: AtomicU64 = AtomicU64::new(0);
    static SIM_STOP_CALLS: AtomicU64 = AtomicU64::new(0);
    static SIM_FREE_CALLS: AtomicU64 = AtomicU64::new(0);
    static SIM_FB_BASE: AtomicU64 = AtomicU64::new(0);
    static SIM_FB_HOST: AtomicU64 = AtomicU64::new(0);
    static SIM_FB_SIZE: AtomicU64 = AtomicU64::new(0);

    /// Unified ordering trace for M2 / M5 tests (only populated when enabled).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum OrderEvent {
        Bar1Write(u64),
        PtPoolSync,
        Doorbell(u32),
        HostSema(u32),
        CopyDone(u32),
        CeSema(u32),
        CeSemaObserved(u32),
        Pde0Write(u64),
        FlushTlb(u32, u64),
    }

    static ORDER_TRACE_ENABLED: AtomicBool = AtomicBool::new(false);
    static ORDER_TRACE: Mutex<Vec<OrderEvent>> = Mutex::new(Vec::new());

    pub(crate) fn start_order_trace() {
        ORDER_TRACE.lock().unwrap().clear();
        ORDER_TRACE_ENABLED.store(true, Ordering::SeqCst);
    }

    pub(crate) fn stop_order_trace() -> Vec<OrderEvent> {
        ORDER_TRACE_ENABLED.store(false, Ordering::SeqCst);
        core::mem::take(&mut *ORDER_TRACE.lock().unwrap())
    }

    pub(crate) fn record_order(ev: OrderEvent) {
        if ORDER_TRACE_ENABLED.load(Ordering::Relaxed) {
            if let Ok(mut v) = ORDER_TRACE.lock() {
                v.push(ev);
            }
        }
    }

    struct PendingCopy {
        src_pa: u64,
        dst_pa: u64,
        len: usize,
        snapshot: Vec<u8>,
    }

    struct PendingBatch {
        ring_cpu: usize,
        userd_cpu: usize,
        gp_slot: u32,
        ce_ticket: u32,
        host_ticket: u32,
        ops: Vec<PendingCopy>,
        polls: u32,
        host_released: bool,
        executed: bool,
    }

    static PENDING_BATCH: Mutex<Option<PendingBatch>> = Mutex::new(None);

    /// Mock DMA allocator for driving real `init_for_pool` / `setup_inner` in host tests (M4).
    static MOCK_DMA_ENABLED: AtomicBool = AtomicBool::new(false);
    static MOCK_DMA_NEXT_HANDLE: AtomicU64 = AtomicU64::new(0x100);
    static MOCK_DMA_ALLOCS: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());

    pub(crate) fn enable_mock_dma(fb_base: u64, fb_host: usize, fb_size: u64) {
        SIM_FB_BASE.store(fb_base, Ordering::SeqCst);
        SIM_FB_HOST.store(fb_host as u64, Ordering::SeqCst);
        SIM_FB_SIZE.store(fb_size, Ordering::SeqCst);
        MOCK_DMA_ALLOCS.lock().unwrap().clear();
        MOCK_DMA_NEXT_HANDLE.store(0x100, Ordering::SeqCst);
        MOCK_DMA_ENABLED.store(true, Ordering::SeqCst);
    }

    pub(crate) fn disable_and_free_mock_dma() -> usize {
        MOCK_DMA_ENABLED.store(false, Ordering::SeqCst);
        let leaked = core::mem::take(&mut *MOCK_DMA_ALLOCS.lock().unwrap());
        let remaining = leaked.len();
        for (_h, ptr_u, size) in leaked {
            let layout = std::alloc::Layout::from_size_align(size, 4096).unwrap();
            unsafe { std::alloc::dealloc(ptr_u as *mut u8, layout) };
        }
        remaining
    }

    pub(super) unsafe fn alloc_mock_dma(size: usize) -> Option<(u64, u64)> {
        if !MOCK_DMA_ENABLED.load(Ordering::SeqCst) {
            return None;
        }
        let aligned = (size + 0xfff) & !0xfff;
        let layout = std::alloc::Layout::from_size_align(aligned, 4096).unwrap();
        let ptr = std::alloc::alloc_zeroed(layout);
        assert!(!ptr.is_null());
        let handle = MOCK_DMA_NEXT_HANDLE.fetch_add(1, Ordering::SeqCst);
        MOCK_DMA_ALLOCS.lock().unwrap().push((handle, ptr as usize, aligned));
        Some((handle, ptr as u64))
    }

    pub(super) unsafe fn mock_dma_cpu_ptr(handle: u64) -> Option<(*mut u8, usize)> {
        if !MOCK_DMA_ENABLED.load(Ordering::SeqCst) {
            return None;
        }
        let v = MOCK_DMA_ALLOCS.lock().unwrap();
        v.iter()
            .find(|(h, _, _)| *h == handle)
            .map(|(_, p, sz)| (*p as *mut u8, *sz))
    }

    pub(super) unsafe fn free_mock_dma(handle: u64) -> bool {
        if !MOCK_DMA_ENABLED.load(Ordering::SeqCst) {
            return false;
        }
        let mut v = MOCK_DMA_ALLOCS.lock().unwrap();
        if let Some(pos) = v.iter().position(|(h, _, _)| *h == handle) {
            let (_h, ptr_u, size) = v.remove(pos);
            let layout = std::alloc::Layout::from_size_align(size, 4096).unwrap();
            std::alloc::dealloc(ptr_u as *mut u8, layout);
            return true;
        }
        true
    }

    pub(crate) fn mock_dma_live_count() -> usize {
        MOCK_DMA_ALLOCS.lock().unwrap().len()
    }

    pub(crate) fn timeout_override_ns() -> u64 {
        TIMEOUT_NS.load(Ordering::SeqCst)
    }

    pub(crate) fn shutdown_quiesce_override_ns() -> u64 {
        SHUTDOWN_QUIESCE_NS.load(Ordering::SeqCst)
    }

    pub(crate) fn sim_rpc_active() -> bool {
        SIM_RPC_ACTIVE.load(Ordering::SeqCst)
    }

    pub(crate) fn sim_session_unowned() -> bool {
        SIM_SESSION_UNOWNED.load(Ordering::SeqCst)
    }

    pub(crate) fn doorbell_count() -> u64 {
        SIM_DOORBELLS.load(Ordering::SeqCst)
    }

    pub(crate) fn copy_count() -> u64 {
        SIM_COPIES.load(Ordering::SeqCst)
    }

    pub(crate) fn stop_calls() -> u64 {
        SIM_STOP_CALLS.load(Ordering::SeqCst)
    }

    pub(crate) fn free_calls() -> u64 {
        SIM_FREE_CALLS.load(Ordering::SeqCst)
    }

    pub(crate) fn reset_stats() {
        STAT_CE_PT_OPS.store(0, Ordering::SeqCst);
        STAT_CE_PT_BYTES.store(0, Ordering::SeqCst);
        STAT_CE_PT_NS.store(0, Ordering::SeqCst);
        STAT_CE_PT_FALLBACKS.store(0, Ordering::SeqCst);
        SIM_DOORBELLS.store(0, Ordering::SeqCst);
        SIM_COPIES.store(0, Ordering::SeqCst);
        SIM_STOP_CALLS.store(0, Ordering::SeqCst);
        SIM_FREE_CALLS.store(0, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_mode(mode: u32) {
        SIM_MODE.store(mode, Ordering::SeqCst);
    }

    pub(crate) fn set_timeout_ns(ns: u64) {
        TIMEOUT_NS.store(ns, Ordering::SeqCst);
    }

    pub(crate) fn set_shutdown_quiesce_ns(ns: u64) {
        SHUTDOWN_QUIESCE_NS.store(ns, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_stop_free_ok(stop_ok: bool, free_ok: bool) {
        SIM_STOP_OK.store(stop_ok, Ordering::SeqCst);
        SIM_FREE_OK.store(free_ok, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_late_complete_on_stop(enable: bool) {
        SIM_LATE_COMPLETE_ON_STOP.store(enable, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_shutdown_on_poll(shutdown_poll: u32, complete_poll: u32) {
        SIM_SHUTDOWN_ON_POLL.store(shutdown_poll, Ordering::SeqCst);
        SIM_SHUTDOWN_COMPLETE_POLL.store(complete_poll, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_progress_polls(polls: u32) {
        SIM_PROGRESS_POLLS.store(polls, Ordering::SeqCst);
    }

    pub(crate) fn set_sim_selftest_fault(fault: u32) {
        SIM_SELFTEST_FAULT.store(fault, Ordering::SeqCst);
    }

    pub(crate) fn slot_exists(gpu_id: u32) -> bool {
        unsafe { slot_of(gpu_id).is_some() }
    }

    pub(crate) fn engine_ce(gpu_id: u32) -> Option<(u32, u32)> {
        unsafe {
            let slot = slot_of(gpu_id)?;
            let e = engine_mut(slot);
            Some((e.ce, e.pce_mask))
        }
    }

    pub(crate) fn tree_kept(gpu_id: u32) -> bool {
        unsafe { slot_of(gpu_id).is_some_and(|s| engine_mut(s).tree_kept) }
    }

    pub(crate) fn tree_live(gpu_id: u32) -> bool {
        unsafe { slot_of(gpu_id).is_some_and(|s| engine_mut(s).tree_live) }
    }

    pub(crate) fn rc_armed(gpu_id: u32) -> bool {
        unsafe {
            slot_of(gpu_id).is_some_and(|s| RC_ARMED[s].load(Ordering::SeqCst) != 0)
        }
    }

    pub(crate) fn clear_all_for_test(gpu_id: u32) {
        for s in CE_PT_UNSTOPPED_GPU.iter() {
            if gpu_id == 0 || s.load(Ordering::SeqCst) == gpu_id {
                s.store(0, Ordering::SeqCst);
            }
        }
        unsafe {
            let mut i = 0usize;
            while i < MAX_CE_PT_GPUS {
                let e = engine_mut(i);
                if gpu_id == 0 || e.gpu_id == gpu_id {
                    CE_PT_READY_GPU[i].store(0, Ordering::SeqCst);
                    CE_PT_READY_SESSION[i].store(0, Ordering::SeqCst);
                    CE_PT_IN_FLIGHT[i].store(false, Ordering::SeqCst);
                    disarm_rc_slot(i);
                    if e.tree_live {
                        crate::uvm_node::destroy_ce_pt_page_tree(i);
                        e.tree_live = false;
                        e.tree_kept = false;
                        e.tree_session = 0;
                    }
                    e.clear_channel();
                    e.client_unconfirmed = false;
                    e.gpu_id = 0;
                    e.session = 0;
                    e.state = State::Idle;
                }
                i += 1;
            }
        }
        *PENDING_BATCH.lock().unwrap() = None;
        SIM_MODE.store(0, Ordering::SeqCst);
        SIM_RPC_ACTIVE.store(false, Ordering::SeqCst);
        SIM_SESSION_UNOWNED.store(false, Ordering::SeqCst);
        SIM_STOP_OK.store(true, Ordering::SeqCst);
        SIM_FREE_OK.store(true, Ordering::SeqCst);
        SIM_LATE_COMPLETE_ON_STOP.store(false, Ordering::SeqCst);
        SIM_SHUTDOWN_ON_POLL.store(0, Ordering::SeqCst);
        SIM_SHUTDOWN_COMPLETE_POLL.store(0, Ordering::SeqCst);
        SIM_RC_ON_POLL.store(0, Ordering::SeqCst);
        SIM_PROGRESS_POLLS.store(0, Ordering::SeqCst);
        SIM_SELFTEST_FAULT.store(0, Ordering::SeqCst);
        TIMEOUT_NS.store(0, Ordering::SeqCst);
        SHUTDOWN_QUIESCE_NS.store(0, Ordering::SeqCst);
        ORDER_TRACE_ENABLED.store(false, Ordering::SeqCst);
        ORDER_TRACE.lock().unwrap().clear();
    }

    unsafe fn execute_pending(b: &mut PendingBatch, check_snapshot: bool) {
        if b.executed {
            return;
        }
        let fb_base = SIM_FB_BASE.load(Ordering::SeqCst);
        let fb_host = SIM_FB_HOST.load(Ordering::SeqCst) as *mut u8;
        let fb_size = SIM_FB_SIZE.load(Ordering::SeqCst);
        let fault = SIM_SELFTEST_FAULT.load(Ordering::SeqCst);

        for op in &b.ops {
            if check_snapshot {
                let cur = core::slice::from_raw_parts(op.src_pa as *const u8, op.len);
                assert_eq!(
                    cur,
                    &op.snapshot[..],
                    "M2 violation: staging bytes mutated before CE DMA completed"
                );
            }
            assert!(op.dst_pa >= fb_base && op.dst_pa + (op.len as u64) <= fb_base + fb_size);
            let dst_off = (op.dst_pa - fb_base) as usize;
            if fault == 3 {
                // Skip body copy (body stays unwritten sentinel)
                continue;
            }
            let copy_len = if fault == 2 && op.len > 8 {
                op.len - 8
            } else {
                op.len
            };
            ptr::copy_nonoverlapping(op.src_pa as *const u8, fb_host.add(dst_off), copy_len);
            if fault == 1 && (dst_off & 0xfff) >= 8 {
                // Clobber lower guard qword (slot 0) of the target 4 KiB page
                let page_off = dst_off & !0xfff;
                ptr::write_volatile(fb_host.add(page_off) as *mut u64, 0x1111_2222_3333_4444);
            }
            SIM_COPIES.fetch_add(1, Ordering::SeqCst);
        }
        b.executed = true;
        record_order(OrderEvent::CopyDone(b.ce_ticket));
        if b.ring_cpu != 0 {
            let ring_ptr = b.ring_cpu as *mut u8;
            let ce_ptr = ring_ptr.add(pt::CE_PT_CE_SEMA_OFFSET as usize).cast::<u32>();
            ptr::write_volatile(ce_ptr, b.ce_ticket);
            record_order(OrderEvent::CeSema(b.ce_ticket));
        }
        if b.userd_cpu != 0 {
            let userd_ptr = b.userd_cpu as *mut u8;
            let gp_get_ptr = userd_ptr.add(scrub::USERD_GP_GET as usize).cast::<u32>();
            ptr::write_volatile(gp_get_ptr, (b.gp_slot + 1) % pt::CE_PT_GPFIFO_ENTRIES);
        }
    }

    /// Replays a queued pending batch (for H1 late-completion regression tests).
    pub(crate) unsafe fn replay_pending_batch_now() -> bool {
        let mut guard = PENDING_BATCH.lock().unwrap();
        let Some(ref mut b) = *guard else {
            return false;
        };
        if b.executed {
            return false;
        }
        execute_pending(b, false);
        true
    }

    pub(super) unsafe fn on_sim_rm_control(
        _gpu_id: u32,
        _h_client: u32,
        _h_object: u32,
        cmd: u32,
        _params: &mut [u8],
    ) -> Option<NvStatus> {
        if !SIM_RPC_ACTIVE.load(Ordering::SeqCst) {
            return None;
        }
        if cmd == scrub::CMD_STOP_CHANNEL {
            SIM_STOP_CALLS.fetch_add(1, Ordering::SeqCst);
            if SIM_LATE_COMPLETE_ON_STOP.load(Ordering::SeqCst) {
                let mut guard = PENDING_BATCH.lock().unwrap();
                if let Some(ref mut b) = *guard {
                    execute_pending(b, false);
                }
            }
            if SIM_STOP_OK.load(Ordering::SeqCst) {
                return Some(NvStatus::OK);
            }
            return Some(status::INVALID_STATE);
        }
        Some(NvStatus::OK)
    }

    pub(super) unsafe fn on_sim_rm_free(
        _gpu_id: u32,
        _h_client: u32,
        _h_parent: u32,
        _h_object: u32,
    ) -> Option<NvStatus> {
        if !SIM_RPC_ACTIVE.load(Ordering::SeqCst) {
            return None;
        }
        SIM_FREE_CALLS.fetch_add(1, Ordering::SeqCst);
        if SIM_FREE_OK.load(Ordering::SeqCst) {
            Some(NvStatus::OK)
        } else {
            Some(status::INVALID_STATE)
        }
    }

    /// Installs a simulated live CE PT engine backed by host memory standing in for coherent
    /// sysmem ring/staging/USERD and mapped onto the `FakePool` host VRAM buffer.
    pub(crate) struct FakeCePtGuard {
        slot: usize,
        gpu_id: u32,
        ring: *mut u8,
        staging: *mut u8,
        userd: *mut u8,
    }

    impl FakeCePtGuard {
        pub(crate) fn install(
            gpu_id: u32,
            session: u64,
            profile: pt::CePtChipProfile,
            fb_base: u64,
            fb_host: usize,
            fb_size: u64,
        ) -> Self {
            PARAM_ENABLED.store(true, Ordering::SeqCst);
            SIM_MODE.store(1, Ordering::SeqCst);
            SIM_RPC_ACTIVE.store(true, Ordering::SeqCst);
            SIM_SESSION_UNOWNED.store(false, Ordering::SeqCst);
            SIM_STOP_OK.store(true, Ordering::SeqCst);
            SIM_FREE_OK.store(true, Ordering::SeqCst);
            SIM_LATE_COMPLETE_ON_STOP.store(false, Ordering::SeqCst);
            SIM_SHUTDOWN_ON_POLL.store(0, Ordering::SeqCst);
            SIM_SHUTDOWN_COMPLETE_POLL.store(0, Ordering::SeqCst);
            SIM_RC_ON_POLL.store(0, Ordering::SeqCst);
            SIM_PROGRESS_POLLS.store(0, Ordering::SeqCst);
            SIM_SELFTEST_FAULT.store(0, Ordering::SeqCst);
            TIMEOUT_NS.store(5_000_000, Ordering::SeqCst);
            SHUTDOWN_QUIESCE_NS.store(20_000, Ordering::SeqCst);
            SIM_FB_BASE.store(fb_base, Ordering::SeqCst);
            SIM_FB_HOST.store(fb_host as u64, Ordering::SeqCst);
            SIM_FB_SIZE.store(fb_size, Ordering::SeqCst);
            *PENDING_BATCH.lock().unwrap() = None;
            reset_stats();

            let ring_layout =
                std::alloc::Layout::from_size_align(pt::CE_PT_RING_BYTES as usize, 4096).unwrap();
            let stg_layout =
                std::alloc::Layout::from_size_align(pt::CE_PT_STAGING_BYTES, 4096).unwrap();
            let userd_layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
            let ring = unsafe { std::alloc::alloc_zeroed(ring_layout) };
            let staging = unsafe { std::alloc::alloc_zeroed(stg_layout) };
            let userd = unsafe { std::alloc::alloc_zeroed(userd_layout) };
            assert!(!ring.is_null() && !staging.is_null() && !userd.is_null());

            let slot = unsafe { claim_slot(gpu_id).expect("ce_pt slot") };
            unsafe {
                let e = engine_mut(slot);
                e.clear_channel();
                e.client_unconfirmed = false;
                e.gpu_id = gpu_id;
                e.session = session;
                e.state = State::Ready;
                e.profile = profile;
                e.h_client = pt::ce_pt_client_handle(slot as u32, 0);
                e.channel_created = true;
                e.ce = if profile.use_blackwell_ce_caps { 5 } else { 2 };
                e.engine_type = pt::pt_copy_engine_type(e.ce);
                e.chid = 7;
                e.runlist = if profile.use_blackwell_ce_caps { 0xe } else { 4 };
                e.token = (e.runlist << 16)
                    | e.chid
                    | if profile.require_doorbell_bit30 {
                        pt::GB202_DOORBELL_TOKEN_BIT30
                    } else {
                        0
                    };
                e.ring_cpu = ring;
                e.ring_phys = ring as u64;
                e.staging_cpu = staging;
                e.staging_phys = staging as u64;
                e.userd_cpu = userd;
                e.userd_phys = userd as u64;
                e.gp_put = 0;
                e.next_ticket = 1;
                e.ops_total = 0;
                e.bytes_total = 0;
                e.ns_total = 0;
                e.fallbacks_total = 0;
            }
            RC_CHID[slot].store(7, Ordering::SeqCst);
            RC_ENGINE[slot].store(
                pt::pt_copy_engine_type(if profile.use_blackwell_ce_caps { 5 } else { 2 }),
                Ordering::SeqCst,
            );
            RC_PER_RUNLIST[slot].store(profile.per_runlist_chram, Ordering::SeqCst);
            RC_HIT[slot].store(0, Ordering::SeqCst);
            RC_GPU[slot].store(gpu_id, Ordering::SeqCst);
            RC_ARMED[slot].store(1, Ordering::SeqCst);
            CE_PT_READY_SESSION[slot].store(session, Ordering::SeqCst);
            CE_PT_READY_GPU[slot].store(gpu_id, Ordering::SeqCst);

            Self {
                slot,
                gpu_id,
                ring,
                staging,
                userd,
            }
        }

        pub(crate) fn userd_gp_put(&self) -> u32 {
            unsafe {
                ptr::read_volatile(
                    self.userd.add(scrub::USERD_GP_PUT as usize).cast::<u32>() as *const u32
                )
            }
        }
    }

    impl Drop for FakeCePtGuard {
        fn drop(&mut self) {
            unsafe { crate::uvm_node::reset_ce_pt_batch_for_test() };
            CE_PT_READY_GPU[self.slot].store(0, Ordering::SeqCst);
            CE_PT_READY_SESSION[self.slot].store(0, Ordering::SeqCst);
            CE_PT_IN_FLIGHT[self.slot].store(false, Ordering::SeqCst);
            unsafe { disarm_rc_slot(self.slot) };
            unsafe {
                let e = engine_mut(self.slot);
                e.clear_channel();
                e.client_unconfirmed = false;
                e.gpu_id = 0;
                e.session = 0;
                e.state = State::Idle;
                let ring_layout =
                    std::alloc::Layout::from_size_align(pt::CE_PT_RING_BYTES as usize, 4096)
                        .unwrap();
                let stg_layout =
                    std::alloc::Layout::from_size_align(pt::CE_PT_STAGING_BYTES, 4096).unwrap();
                let userd_layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
                std::alloc::dealloc(self.ring, ring_layout);
                std::alloc::dealloc(self.staging, stg_layout);
                std::alloc::dealloc(self.userd, userd_layout);
            }
            *PENDING_BATCH.lock().unwrap() = None;
            SIM_MODE.store(0, Ordering::SeqCst);
            SIM_RPC_ACTIVE.store(false, Ordering::SeqCst);
            SIM_SESSION_UNOWNED.store(false, Ordering::SeqCst);
            SIM_STOP_OK.store(true, Ordering::SeqCst);
            SIM_FREE_OK.store(true, Ordering::SeqCst);
            SIM_LATE_COMPLETE_ON_STOP.store(false, Ordering::SeqCst);
            SIM_SHUTDOWN_ON_POLL.store(0, Ordering::SeqCst);
            SIM_SHUTDOWN_COMPLETE_POLL.store(0, Ordering::SeqCst);
            SIM_RC_ON_POLL.store(0, Ordering::SeqCst);
            SIM_PROGRESS_POLLS.store(0, Ordering::SeqCst);
            SIM_SELFTEST_FAULT.store(0, Ordering::SeqCst);
            TIMEOUT_NS.store(0, Ordering::SeqCst);
            SHUTDOWN_QUIESCE_NS.store(0, Ordering::SeqCst);
            PARAM_ENABLED.store(false, Ordering::SeqCst);
            ORDER_TRACE_ENABLED.store(false, Ordering::SeqCst);
            ORDER_TRACE.lock().unwrap().clear();
            let _ = self.gpu_id;
        }
    }

    /// M2 + M3: counts EVERY doorbell regardless of `SIM_MODE`; in sim mode, parses pushbuffer
    /// and snapshots staging bytes WITHOUT executing copies or releasing semaphores yet.
    pub(super) unsafe fn on_doorbell(
        _gpu_id: u32,
        e: &CePtEngine,
        gp_slot: u32,
        words: usize,
        ticket: u32,
    ) -> Option<Result<(), u32>> {
        SIM_DOORBELLS.fetch_add(1, Ordering::SeqCst);
        let mode = SIM_MODE.load(Ordering::SeqCst);
        if mode == 0 {
            return None;
        }
        record_order(OrderEvent::Doorbell(ticket));

        let pb = ring_word(e, pt::pb_block_offset(gp_slot));
        let mut idx = 0usize;
        assert_eq!(ptr::read_volatile(pb.add(idx)), method_inc(SUBCH_RM, HOST_SET_OBJECT, 1));
        assert_eq!(ptr::read_volatile(pb.add(idx + 1)), e.profile.ce_class & 0xffff);
        idx += 2;
        assert_eq!(ptr::read_volatile(pb.add(idx)), method_inc(SUBCH_RM, CE_SET_SRC_PHYS_MODE, 2));
        assert_eq!(ptr::read_volatile(pb.add(idx + 1)), 1); // COHERENT_SYSMEM
        assert_eq!(ptr::read_volatile(pb.add(idx + 2)), 0); // LOCAL_FB
        idx += 3;

        let mut ops = Vec::new();
        let mut ce_ticket = 0u32;
        let mut host_ticket = 0u32;

        while idx < words {
            let hdr = ptr::read_volatile(pb.add(idx));
            if hdr == method_inc(SUBCH_RM, CE_OFFSET_IN_UPPER, 4) {
                let src_hi = u64::from(ptr::read_volatile(pb.add(idx + 1)));
                let src_lo = u64::from(ptr::read_volatile(pb.add(idx + 2)));
                let dst_hi = u64::from(ptr::read_volatile(pb.add(idx + 3)));
                let dst_lo = u64::from(ptr::read_volatile(pb.add(idx + 4)));
                idx += 5;
                assert_eq!(ptr::read_volatile(pb.add(idx)), method_inc(SUBCH_RM, CE_LINE_LENGTH_IN, 1));
                let len = ptr::read_volatile(pb.add(idx + 1)) as usize;
                idx += 2;
                assert_eq!(ptr::read_volatile(pb.add(idx)), method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
                let _launch = ptr::read_volatile(pb.add(idx + 1));
                idx += 2;
                let src_pa = (src_hi << 32) | src_lo;
                let dst_pa = (dst_hi << 32) | dst_lo;
                let snapshot = core::slice::from_raw_parts(src_pa as *const u8, len).to_vec();
                ops.push(PendingCopy {
                    src_pa,
                    dst_pa,
                    len,
                    snapshot,
                });
            } else if hdr == method_inc(SUBCH_RM, CE_SET_SEMAPHORE_A, 3) {
                ce_ticket = ptr::read_volatile(pb.add(idx + 3));
                idx += 4;
                assert_eq!(ptr::read_volatile(pb.add(idx)), method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
                let launch = ptr::read_volatile(pb.add(idx + 1));
                assert_eq!(launch & 0x0f, 0x0c); // TRANSFER_NONE | FLUSH_ENABLE | SEMA_ONE_WORD
                idx += 2;
            } else if hdr == method_inc(SUBCH_RM, HOST_SEM_ADDR_LO, 5) {
                assert!(e.profile.use_host_sem_5c);
                host_ticket = ptr::read_volatile(pb.add(idx + 3));
                idx += 6;
            } else if hdr == method_inc(SUBCH_RM, HOST_SEMAPHORE_A, 4) {
                assert!(!e.profile.use_host_sem_5c);
                host_ticket = ptr::read_volatile(pb.add(idx + 3));
                idx += 5;
            } else {
                panic!("unexpected CE PT pushbuffer word 0x{:08x} at {}", hdr, idx);
            }
        }
        assert_eq!(idx, words);

        *PENDING_BATCH.lock().unwrap() = Some(PendingBatch {
            ring_cpu: e.ring_cpu as usize,
            userd_cpu: e.userd_cpu as usize,
            gp_slot,
            ce_ticket,
            host_ticket,
            ops,
            polls: 0,
            host_released: false,
            executed: false,
        });

        if mode == 2 {
            return Some(Err(pt::doorbell_refuse::BAD_TIME0));
        }
        Some(Ok(()))
    }

    /// M2 stepped simulator: advances pending batch on each poll inside `submit_and_wait_slot`.
    /// Poll 1 releases `HOST_SEMA` (BEFORE copy -> kills `M1b`).
    /// Poll 2 injects mid-wait RC (`M10`) or shutdown (`L1`) if configured.
    /// Poll 3 checks staging snapshot immutability, executes copies, and releases `CE_SEMA`.
    pub(super) unsafe fn on_poll(_slot: usize, gpu_id: u32, e: &CePtEngine) {
        let mode = SIM_MODE.load(Ordering::SeqCst);
        if mode == 0 {
            return;
        }
        let mut guard = PENDING_BATCH.lock().unwrap();
        let Some(ref mut b) = *guard else {
            return;
        };
        b.polls = b.polls.wrapping_add(1);

        let shutdown_at = SIM_SHUTDOWN_ON_POLL.load(Ordering::SeqCst);
        if shutdown_at != 0 && b.polls == shutdown_at {
            crate::gsp_bringup::tests::test_set_gpu_shutdown_flag(gpu_id, true);
        }

        let rc_at = SIM_RC_ON_POLL.load(Ordering::SeqCst);
        if (mode == 4 && b.polls == 2) || (rc_at != 0 && b.polls == rc_at) {
            let _ = note_rc(gpu_id, e.chid, e.engine_type, 31);
            return;
        }

        if mode == 3 {
            // Hang mode: optionally show GP_GET progress for a few polls (testing watchdog),
            // never release CE_SEMA.
            let prog = SIM_PROGRESS_POLLS.load(Ordering::SeqCst);
            if prog != 0 && b.polls <= prog && b.userd_cpu != 0 {
                let gp_get_ptr = (b.userd_cpu as *mut u8)
                    .add(scrub::USERD_GP_GET as usize)
                    .cast::<u32>();
                ptr::write_volatile(gp_get_ptr, b.polls);
            }
            return;
        }

        let sd_complete = SIM_SHUTDOWN_COMPLETE_POLL.load(Ordering::SeqCst);
        if shutdown_at != 0 {
            if sd_complete != 0 && b.polls == sd_complete {
                execute_pending(b, true);
            }
            return;
        }

        if mode == 1 {
            if b.polls == 1 && !b.host_released {
                b.host_released = true;
                if b.ring_cpu != 0 {
                    let host_ptr = (b.ring_cpu as *mut u8)
                        .add(pt::CE_PT_HOST_SEMA_OFFSET as usize)
                        .cast::<u32>();
                    ptr::write_volatile(host_ptr, b.host_ticket);
                    record_order(OrderEvent::HostSema(b.host_ticket));
                }
            } else if b.polls >= 3 && !b.executed {
                execute_pending(b, true);
            }
        }
    }
}
