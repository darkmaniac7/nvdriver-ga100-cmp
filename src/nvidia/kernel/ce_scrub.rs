//! Kernel-owned physical-mode copy-engine VRAM scrubber: one GSP-RM client per GPU with one
//! channel ("lane") per eligible async copy engine.
//!
//! Stock 580.178.04 zeroes freed VRAM of a GSP-RM GPU from CPU-side kernel RM with a
//! physical-mode CeUtils channel (GSP-RM itself has scrub-on-free off, `mem_mgr_ga100.c:120-145`).
//! This module is that scrubber for nvidia_rs, on up to [`plan::SCRUB_MAX_LANES`] copy engines at
//! once: a persistent kernel GSP-RM client per GPU built with the golden-context client sequence
//! (root, device, subdevice, externally owned VA space with a CPU-built sysmem page tree), then
//! per lane a TSG on its copy engine with fault method buffers, an `AMPERE_CHANNEL_GPFIFO_A`
//! with `internalFlags` `PRIVILEGE_KERNEL`, an `AMPERE_DMA_COPY_A` object, `GPFIFO_SCHEDULE`,
//! the work-submit token and the usermode doorbell. The lanes sit on the async logical copy
//! engines in `vram_scrub_ce_mask` whose physical copy engines are disjoint
//! (`NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK`), never on a GRCE, at most `vram_scrub_ce_lanes` of
//! them (`ce_scrub_adapter.c`; stock UVM uses COPY2..9 of this board the same way). Rings,
//! USERD pages, instance blocks and fault method buffers of all lanes live in four coherent
//! sysmem buffers; the layout, the RM parameters and the memset blocks (16-byte remap
//! elements, launches of at most 256 MiB, flushed one-word CE semaphore on a round's last
//! launch) come from `nv_rs_core::gpu::ce_scrub_channel`.
//!
//! On by default on GA100 only (`vram_scrub_ce`): other chips log once and keep the BAR1 path.
//! Both GSP-RM ABIs build lanes: under `gsp_abi=615` the TSG (0x1c bytes) and the channel
//! (0x178 bytes, `hHandleVASpace@0x20`) take the 615.71.09 layout, since `forward_escape_615`
//! forwards them unchanged; every other block the setup sends is the same in both ABIs.
//!
//! Rounds are asynchronous. A lane keeps a FIFO of outstanding rounds with monotonic tickets:
//! every round starts with a `NON_PIPELINED` launch, so rounds complete in order and one CE
//! semaphore per lane tells which tickets are done. [`submit_ranges`], [`lane_progress`] and
//! [`wait_ticket`] serve the background scrubber; [`memset_zero_result`] splits a synchronous
//! scrub over the ready lanes (idle ones first, or water-filled by what each has queued with
//! `vram_scrub_sync_split=1`) and waits for every part. With `vram_scrub_stats` the session
//! report also gets each synchronous scrub's lanes and the work queued ahead of it, and each
//! lane's busy time and time idle while DIRTY memory waited, since the previous report
//! ([`take_session_stats`]).
//!
//! Safety: a physical-mode CE write bypasses the MMU, so a wrong address corrupts memory.
//! Every range is checked against [`crate::rmapi_node::ce_scrub_fb_bounds`] (the CPU-RM VRAM
//! allocator's region inside GSP-RM's usable FB, 4 KiB aligned), and a lane is used only after
//! its own self-test passed in this session:
//! - phase A (every lane, every session, all lanes at once): a 2 MiB chunk per lane is filled
//!   with a pattern through BAR1, the lane zeroes only its middle 1 MiB (one round of four
//!   256 KiB launches) and the BAR1 readback must show exactly that (the first lane reads all
//!   of it in the first session of a module load, the others sample both edges and every
//!   64 KiB); a second round of eight launches then zeroes the whole chunk, checked at its edges;
//! - phase B (once per module load and copy engine): one 256 MiB launch per lane (64 MiB when
//!   that does not fit) zeroes its body of a shared chunk between 1 MiB guards, all lanes at
//!   once and then one alone, checked through BAR1 windows at both body edges and the middle,
//!   and timed: the log gives the solo and aggregate GB/s. Until it passed, a lane uses 256 KiB
//!   launches, so no launch size runs that a self-test did not verify.
//!
//! Failures: an RC of a lane's ChID, a timeout or a refused doorbell fails that lane only: its
//! semaphore is read first (rounds up to it are done), the channel is stopped when it has work
//! queued, and its TSG is freed. The others keep running. A second lane failure in the session,
//! a TSG free GSP-RM did not confirm, or a ready scrubber left without a ready lane trips the
//! breaker: every lane is stopped and the client is freed, and the GPU is unavailable for the
//! rest of the session (logged once). The watchdog of a lane that serves scrubs allows for the
//! user channels it shares its copy engine with: a round times out only past its deadline (at
//! least stock's 4 s, `plan::SCRUB_STALL_NS`) and once the lane stopped moving (no GPFIFO entry
//! fetched, no semaphore released for that long), or a stall window after its deadline in any
//! case (`plan::round_hung`); the session-start self-tests keep a short deadline, since nothing
//! else runs on the copy engines then.
//! [`memset_zero_result`] and [`lane_progress`] tell the caller whether GSP-RM confirmed the
//! free of a failed lane's channel: when it did not, the copy engine may still write what that
//! lane was given, so the caller keeps it from everyone for the rest of the session.
//!
//! Locking: the scrubber state is guarded by `nv_rs_rmapi_lock`, which callers of every entry
//! point except [`available`], [`ready_lanes`] and [`note_rc`] hold. Those three use atomics
//! only; [`note_rc`] runs in the GSP event paths, including the threaded IRQ handler, which must
//! never take `nv_rs_rmapi_lock`. Submitting takes the GSP RPC mutex for the doorbell (and for
//! RPCs when a lane fails), which the documented order allows below `nv_rs_rmapi_lock`,
//! `nv_rs_uvm_lock` and `rm_api`; waits sleep, so nothing here runs in atomic context.
//!
//! Sessions: a slot's state belongs to one GSP session generation. [`teardown_gpu`] retires
//! the slot for the session it ends instead of resetting it, as the channel VRAM slab and the
//! page-table pool do: `boot_gsp_rm` over a live session drops `nv_rs_rmapi_lock` before
//! `install` tears that session down, and an RM open in that window must not build a channel
//! whose DMA `install` then frees. Every entry point that touches a lane also checks that the
//! live session is still the one it was built in (runtime DMA handle ids restart in every
//! session). Tickets restart at 1 in every session.
//!
//! Teardown waits (bounded) for every lane's newest round, then frees the client before the FB
//! allocator, BAR1 or the session go away. DMA and page tables are released only after GSP-RM
//! confirmed the free; otherwise they stay with the session (whose teardown frees runtime DMA
//! after a verified stop of GSP-RM) and the page tree is freed when a later session claims the
//! slot. A teardown that cannot verify the stop keeps the session's DMA for good, and the page
//! tree is given up with it ([`abandon_tree_of_unstopped_gpu`]).

#![cfg(not(nv_rs_edu_guest))]

use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::ce_scrub_channel as plan;
#[cfg(test)]
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::gsp_cuda_mem_580::{
    ctrl_cmd, encode_tsg_promote_fault_bufs, AllocMemoryV1301, SetPageDirectoryParams,
    NV_RAMIN_ALLOC_SIZE, NV_VASPACE_ALLOC_PARAMS_BYTES, SET_PAGE_DIR_CTRL_BYTES,
    TSG_PROMOTE_FAULT_BUF_BYTES,
};
use nv_rs_core::rmapi::gsp_route::{
    decode_ga100_work_submit_token, NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX,
};
use nv_rs_core::rmapi::status;

const MAX_SCRUBBERS: usize = crate::uvm_node::SCRUB_PAGE_TREE_SLOTS;
const MAX_LANES: usize = plan::SCRUB_MAX_LANES;
/// Logical copy engines a GPU has at most (`plan::SCRUB_MAX_LCE`).
const MAX_CE: usize = plan::SCRUB_MAX_LCE as usize;

extern "C" {
    fn nv_rs_vram_scrub_ce() -> bool;
    /// Module parameter `vram_scrub_ce_gb202` (`ce_scrub_adapter.c`, opt-in, default false).
    fn nv_rs_vram_scrub_ce_gb202() -> bool;
    /// Module parameter `vram_scrub_ce_lanes`, clamped to 1..8 (`ce_scrub_adapter.c`).
    fn nv_rs_vram_scrub_ce_lanes() -> u32;
    /// Module parameter `vram_scrub_ce_mask` (`ce_scrub_adapter.c`).
    fn nv_rs_vram_scrub_ce_mask() -> u32;
    /// Module parameter `vram_scrub_sync_split` (`ce_scrub_adapter.c`; `plan::plan_sync_scrub`).
    fn nv_rs_vram_scrub_sync_split() -> u32;
    /// Module parameter `vram_scrub_stats` (`rmapi_node.c`): keep the session counters of
    /// [`take_session_stats`].
    fn nv_rs_vram_scrub_stats() -> bool;
    /// Module parameter `gsp_vas_replay` (`rmapi_node.c`).
    fn nv_rs_gsp_vas_replay() -> bool;
    fn nv_rs_ce_scrub_log(event: u32, gpu_id: u32, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_ce_scrub_wmb();
    fn nv_rs_ce_scrub_rmb();
    fn nv_rs_ce_scrub_io_fill(io: *mut c_void, size: u64, seed: u64);
    fn nv_rs_ce_scrub_io_check(
        io: *mut c_void,
        offset: u64,
        size: u64,
        seed: u64,
        expect_zero: bool,
        first_off: *mut u64,
        first_val: *mut u64,
    ) -> u64;
    fn nv_rs_rmapi_node_assert_held();
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_unlock();
    fn nv_rs_rmapi_gpu_bar1(gpu_id: u32, phys_out: *mut u64, size_out: *mut u64) -> i32;
    fn nv_rs_chan_vram_ioremap(phys: u64, size: u64) -> *mut c_void;
    fn nv_rs_chan_vram_iounmap(io: *mut c_void);
    /// `ktime_get_ns` (`clock_adapter.c`).
    fn nv_rs_clock_ktime_ns() -> u64;
    fn nv_rs_os_busy_us(us: u32);
    fn nv_rs_os_sleep_range_us(min_us: u32, max_us: u32);
    fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
}

// Log events of `nv_rs_ce_scrub_log` (ce_scrub_adapter.c).
/// Summary once the scrubber is ready: a = lanes, b = their COPY mask, c = full readback << 32
/// | union of their PCE masks, d = phase A ns.
const LOG_READY: u32 = 1;
/// Phase B: a = lanes << 32 | body MiB, b = all-lane ns, c = solo ns, d = aggregate GB/s x100
/// << 32 | solo GB/s x100.
const LOG_BANDWIDTH: u32 = 2;
const LOG_SETUP_FAILED: u32 = 4;
/// A lane's oldest round timed out: a = ticket, b = milliseconds since the lane last moved
/// << 32 | lane (`0xffffffff` if never moved), c = CE semaphore << 32 | host semaphore,
/// d = GP_GET << 32 | GP_PUT (`GP_GET = 0xffffffff` on GB202 where USERD omits GPGet).
const LOG_TIMEOUT: u32 = 6;
const LOG_REFUSED: u32 = 8;
const LOG_FREE_FAILED: u32 = 9;
const LOG_SESSION_GONE: u32 = 10;
const LOG_BAR1_PATTERN: u32 = 11;
/// Phase B skipped: a = reason (`skip::*`), b = launch size the lanes keep.
const LOG_LARGE_SKIPPED: u32 = 14;
/// A lane is up: a = lane << 32 | CE, b = PCE mask << 32 | interleave status, c = runlist << 32
/// | chid, d = token.
const LOG_LANE: u32 = 15;
/// LCE-to-PCE map entry: a = CE, b = raw query status, c = PCE mask (or `live << 32 | planned`
/// when `d == 2`), d = provenance (`0` live, `1` cached fallback on live query failure,
/// `2` live/plan mismatch rejected).
const LOG_PCE: u32 = 16;
/// A lane failed: a = lane << 32 | CE, b = reason (`why::*`) << 32 | detail, c = done ticket,
/// d = confirmed (1: GSP-RM confirmed its channel is gone). Detail per reason:
/// `why::TIMEOUT` = CE semaphore word, `why::RC` = Xid (`except_type`), `why::DOORBELL` =
/// `ce_scrub_channel::doorbell_refuse::*` (`1..=15`), `why::SELFTEST` = `0`.
const LOG_LANE_FAILED: u32 = 17;
/// Chip/ABI gate skip (once per module load): a = GSP chip family, b = reason
/// (`0` unsupported chip, `1` GB202 opt-in off, `2` GB202 refused under `gsp_abi=615`).
const LOG_NOT_GA100: u32 = 18;
/// A lane could not be built and is left out: a = lane << 32 | CE, b = step, c = status,
/// d = detail.
const LOG_LANE_SETUP_FAILED: u32 = 19;
/// A lane's self-test readback was wrong: a = kind (`kind::*`) << 48 | lane << 32 | CE,
/// b = bad words (body or left) << 32 | bad words (guard), c = first offset, d = its value.
const LOG_LANE_SELFTEST: u32 = 20;
/// A lane passed its self-tests: a = lane << 32 | CE, b = (full_readback << 63) | launch_bytes,
/// c = CE semaphore << 32 | host semaphore, d = bytes per microsecond (phase B, 0 when unknown).
const LOG_LANE_READY: u32 = 21;
/// The breaker ended copy-engine scrubbing for the session: a = lane failures, b = confirmed.
const LOG_BREAKER: u32 = 22;

/// `gsp_diag` tag (printed with `gsp_debug=1`): a = gpu_id << 32 | step, b = NV status,
/// c, d = step details (for `step::TSG` and `step::CHANNEL`, d = the parameter bytes sent:
/// 0x14 and 0x170 under `gsp_abi=580`, 0x1c and 0x178 under `gsp_abi=615`).
const DIAG_STEP: u32 = 0x0ce0;

/// Setup steps reported by `LOG_SETUP_FAILED`, `LOG_LANE_SETUP_FAILED` and `DIAG_STEP`.
mod step {
    pub const NO_BAR1: u64 = 1;
    pub const META: u64 = 2;
    pub const DMA: u64 = 3;
    pub const CLIENT: u64 = 4;
    pub const DEVICE: u64 = 5;
    pub const SUBDEVICE: u64 = 6;
    pub const CE_CAPS: u64 = 7;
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
    pub const SELFTEST_ALLOC: u64 = 18;
    pub const SELFTEST_MAP: u64 = 19;
    /// No lane passed its self-test.
    pub const NO_LANE: u64 = 21;
    /// `DIAG_STEP` only: the TSG interleave level (best effort).
    pub const INTERLEAVE: u64 = 22;
    /// `DIAG_STEP` only: a client of a session that is no longer live was forgotten unfreed.
    pub const STALE_CLIENT: u64 = 0x82;
    /// `DIAG_STEP` only: the session's GSP-RM was not verifiably stopped, so the page tree a
    /// slot kept was given up unfreed.
    pub const TREE_ABANDONED: u64 = 0x83;
}

/// Why phase B did not run (`LOG_LARGE_SKIPPED`).
mod skip {
    pub const NO_VRAM: u64 = 1;
    pub const OUTSIDE: u64 = 2;
    pub const NO_MAP: u64 = 3;
}

/// Why a lane failed (`LOG_LANE_FAILED`).
mod why {
    pub const TIMEOUT: u64 = 1;
    pub const RC: u64 = 2;
    pub const DOORBELL: u64 = 3;
    pub const SELFTEST: u64 = 4;
}

/// Which self-test check a lane failed (`LOG_LANE_SELFTEST`).
mod kind {
    /// Phase A body or guard bands wrong.
    pub const BODY: u64 = 1;
    /// Phase A second round left words not zero.
    pub const SECOND: u64 = 2;
    /// Phase B body or guards wrong.
    pub const LARGE: u64 = 3;
}

/// Busy-poll window of a scrub before the wait starts sleeping.
const SCRUB_SPIN_NS: u64 = 50_000;
/// Busy-poll window of the self-test waits, so the measured times are not stretched by sleep
/// granularity (a one-time init cost of a few milliseconds).
const SELFTEST_SPIN_NS: u64 = 2_000_000;
/// Busy-poll window of the timed phase B launches.
const TIMING_SPIN_NS: u64 = 50_000_000;
/// Bound on the wait for a lane's rounds at teardown.
const TEARDOWN_WAIT_NS: u64 = 500_000_000;
/// Bounded wait for in-flight CE scrub rounds during PCI `.shutdown` before `pci_clear_master`.
const SHUTDOWN_QUIESCE_WAIT_NS: u64 = TEARDOWN_WAIT_NS;
/// Self-test pattern seed (mixed with the chunk or window address and the lane).
const SELFTEST_SEED: u64 = 0x5c5c_a5a5_0000_0000;
/// Rate assumed for a lane phase B has not timed: about 38 GB/s.
const DEFAULT_RATE_BYTES_PER_US: u64 = 38_000;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing attempted in `session` yet.
    Idle,
    /// Client built and at least one lane passed its self-test in `session`.
    Ready,
    /// Unavailable for the rest of `session` (logged once).
    Failed,
    /// Torn down in `session`, which is ending: nothing is built again until a later session.
    Retired,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneState {
    /// Not built in this session.
    Off,
    /// Built; its self-test has not passed yet.
    Up,
    /// Self-test passed: takes scrubs.
    Ready,
    /// Failed in this session; `Lane::confirmed` tells whether its channel is gone.
    Failed,
}

/// Outcome of [`memset_zero_result`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrubResult {
    /// The copy engines zeroed the whole range.
    Done,
    /// Nothing was written: the scrubber is not available in the live session, or the range is
    /// outside the scrub bounds or not 4 KiB aligned.
    Refused,
    /// A lane failed part way, and GSP-RM confirmed the free of every failed lane's channel,
    /// so nothing writes the range any more. It may be partly zeroed: zero it another way
    /// before it reaches anyone.
    Failed,
    /// A lane failed part way and GSP-RM did not confirm the free of its channel: it may still
    /// write zeros into the range later. Keep the range from everyone (quarantine) for the
    /// rest of the session, whatever else zeroed it.
    Unconfirmed,
}

/// Why [`submit_ranges`] did not submit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// Nothing was written: the lane is not ready, the ring is full, or a range is outside the
    /// scrub bounds or misaligned.
    Refused,
    /// The lane failed while the round was being submitted (refused doorbell): the round may
    /// or may not run, and the lane's failure state ([`lane_progress`]) decides its fate.
    Failed,
}

/// A lane as [`lane_progress`] reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneView {
    /// Takes rounds.
    pub ready: bool,
    /// Failed in this session.
    pub failed: bool,
    /// With `failed`: GSP-RM confirmed that the lane's channel is gone.
    pub confirmed: bool,
    /// Ticket of the newest round known complete (rounds complete in order).
    pub done: u64,
    /// Bytes of the rounds still outstanding.
    pub queued: u64,
    /// Largest launch the lane's self-test verified.
    pub max_launch: u64,
    /// Bytes per microsecond the lane zeroes (an estimate).
    pub rate: u64,
}

struct Lane {
    state: LaneState,
    ce: u32,
    engine_type: u32,
    pce_mask: u32,
    runlist: u32,
    chid: u32,
    token: u32,
    /// Status of the TSG interleave level control (best effort).
    interleave_status: u32,
    /// GSP-RM holds the lane's TSG (and the objects under it) and USERD memory object.
    built: bool,
    /// Largest launch the self-tests verified for the lane in this session (0 before phase A).
    max_launch: u64,
    /// Bytes per microsecond, for ETAs.
    rate: u64,
    ring: plan::ScrubRing,
    /// After a failure: GSP-RM confirmed that the lane's channel is gone.
    confirmed: bool,
    /// Progress watch ([`check_lane`]): the lane's CE semaphore << 32 | host semaphore and its
    /// USERD GP_GET as last seen, and when one of them last changed (`ktime` ns, 0: never).
    seen_sema: u64,
    seen_get: u32,
    seen_ns: u64,
    /// Busy and idle-while-DIRTY time in this session (`vram_scrub_stats` only).
    usage: plan::LaneUse,
}

impl Lane {
    const EMPTY: Self = Self {
        state: LaneState::Off,
        ce: 0,
        engine_type: 0,
        pce_mask: 0,
        runlist: 0,
        chid: 0,
        token: 0,
        interleave_status: 0,
        built: false,
        max_launch: 0,
        rate: 0,
        ring: plan::ScrubRing::new(),
        confirmed: false,
        seen_sema: 0,
        seen_get: 0,
        seen_ns: 0,
        usage: plan::LaneUse::EMPTY,
    };
}

/// Words [`take_session_stats`] writes, in its order.
pub const SESSION_STATS: usize = 4 + 2 * MAX_LANES;
/// Synchronous scrubs ([`memset_zero_result`] calls that planned parts), the lanes they used
/// (summed), and the most bytes queued ahead on one of their lanes (summed, and the largest).
const STAT_SYNC_SCRUBS: usize = 0;
const STAT_SYNC_LANES: usize = 1;
const STAT_SYNC_QUEUE_BYTES: usize = 2;
const STAT_SYNC_QUEUE_MAX: usize = 3;
const STAT_SYNC_WORDS: usize = 4;

struct CeScrubber {
    gpu_id: u32,
    /// GSP session generation the state belongs to (`gsp_bringup::session_generation`).
    session: u64,
    /// Chip profile for this GPU's scrubber session (`GA100` vs opt-in `GB202`).
    profile: plan::ScrubChipProfile,
    state: State,
    /// GSP-RM client handle, 0 when no client exists.
    h_client: u32,
    /// The client's free was refused, or a client of a session that is no longer live was
    /// forgotten unfreed ([`destroy_channel`]): its channels may still run. Kept until a new
    /// client is built ([`CeScrubber::clear_channel`]), so a later destroy with no client left
    /// never takes the lanes for gone.
    client_unconfirmed: bool,
    /// Lanes the DMA buffers were sized for (lanes `0..n_lanes` exist).
    n_lanes: usize,
    ring_dma: u64,
    ring_phys: u64,
    ring_cpu: *mut u8,
    userd_dma: u64,
    userd_phys: u64,
    userd_cpu: *mut u8,
    inst_dma: u64,
    inst_phys: u64,
    mthd_dma: u64,
    mthd_phys: u64,
    mthd_bytes: u64,
    /// Bytes between two fault method buffers (`mthd_bytes` rounded up to 4 KiB).
    mthd_stride: u64,
    /// Lane failures in this session (the breaker trips at two).
    lane_failures: u32,
    /// The page-tree slot holds pages; they are freed only once the GPU cannot walk them.
    tree_live: bool,
    /// GSP-RM did not confirm the free of the client that used the page tree: the tree is
    /// kept until a later session claims the slot (the verified stop of this session's
    /// teardown ends every walk), never freed while this session lives, and given up for good
    /// when that teardown cannot verify the stop ([`abandon_tree_of_unstopped_gpu`]).
    tree_kept: bool,
    /// Session the page tree was built in.
    tree_session: u64,
    // Kept across the sessions of this GPU (one module load):
    /// Launch size phase B verified on each copy engine (0: not yet).
    ce_launch: [u64; MAX_CE],
    /// Bytes per microsecond phase B measured on each copy engine (all lanes at once).
    ce_rate: [u64; MAX_CE],
    /// The full phase A readback of the first lane was done.
    full_readback_done: bool,
    lanes: [Lane; MAX_LANES],
    // Session counters (`vram_scrub_stats` only), reset with the lanes:
    /// DIRTY memory waits, as the background scrubber last noted it ([`note_dirty`]).
    dirty: bool,
    /// `STAT_SYNC_*`.
    sync_stats: [u64; STAT_SYNC_WORDS],
}

impl CeScrubber {
    const EMPTY: Self = Self {
        gpu_id: 0,
        session: 0,
        profile: plan::ScrubChipProfile::ga100(),
        state: State::Idle,
        h_client: 0,
        client_unconfirmed: false,
        n_lanes: 0,
        ring_dma: 0,
        ring_phys: 0,
        ring_cpu: ptr::null_mut(),
        userd_dma: 0,
        userd_phys: 0,
        userd_cpu: ptr::null_mut(),
        inst_dma: 0,
        inst_phys: 0,
        mthd_dma: 0,
        mthd_phys: 0,
        mthd_bytes: 0,
        mthd_stride: 0,
        lane_failures: 0,
        tree_live: false,
        tree_kept: false,
        tree_session: 0,
        ce_launch: [0; MAX_CE],
        ce_rate: [0; MAX_CE],
        full_readback_done: false,
        lanes: [const { Lane::EMPTY }; MAX_LANES],
        dirty: false,
        sync_stats: [0; STAT_SYNC_WORDS],
    };

    /// Forgets the client's handles, DMA and lanes (the caller freed or deliberately left
    /// them; a client of an earlier session went with that session). What is kept across
    /// sessions stays.
    fn clear_channel(&mut self) {
        self.h_client = 0;
        self.client_unconfirmed = false;
        self.n_lanes = 0;
        self.ring_dma = 0;
        self.ring_phys = 0;
        self.ring_cpu = ptr::null_mut();
        self.userd_dma = 0;
        self.userd_phys = 0;
        self.userd_cpu = ptr::null_mut();
        self.inst_dma = 0;
        self.inst_phys = 0;
        self.mthd_dma = 0;
        self.mthd_phys = 0;
        self.mthd_bytes = 0;
        self.mthd_stride = 0;
        self.lane_failures = 0;
        let mut k = 0usize;
        while k < MAX_LANES {
            self.clear_lane(k);
            k += 1;
        }
        self.dirty = false;
        let mut w = 0usize;
        while w < STAT_SYNC_WORDS {
            self.sync_stats[w] = core::hint::black_box(0);
            w += 1;
        }
    }

    /// Resets lane `k` in place (no copy of the lane array).
    fn clear_lane(&mut self, k: usize) {
        let l = &mut self.lanes[k];
        l.state = LaneState::Off;
        l.ce = 0;
        l.engine_type = 0;
        l.pce_mask = 0;
        l.runlist = 0;
        l.chid = 0;
        l.token = 0;
        l.interleave_status = 0;
        l.built = false;
        l.max_launch = 0;
        l.rate = 0;
        l.ring.reset();
        l.confirmed = false;
        l.seen_sema = 0;
        l.seen_get = 0;
        l.seen_ns = 0;
        l.usage.reset();
    }

    /// Forgets what is kept across sessions (the slot goes to another GPU).
    fn clear_persistent(&mut self) {
        let mut c = 0usize;
        while c < MAX_CE {
            // black_box: a loop of zero stores must not become a memset call.
            self.ce_launch[c] = core::hint::black_box(0);
            self.ce_rate[c] = core::hint::black_box(0);
            c += 1;
        }
        self.full_readback_done = false;
    }
}

/// Guarded by `nv_rs_rmapi_lock`.
static mut SCRUBBERS: [CeScrubber; MAX_SCRUBBERS] = [const { CeScrubber::EMPTY }; MAX_SCRUBBERS];
/// RM parameter scratch of the setup path (guarded by `nv_rs_rmapi_lock`).
static mut PARAMS: [u8; 0x200] = [0u8; 0x200];
// It holds the largest block the setup sends, the 615.71.09 channel.
const _: () = assert!(NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX <= 0x200);

/// GPU of each slot while it is `Ready` (read by [`available`] without the lock), the session
/// it is ready in (stored before the GPU is published) and its ready lanes.
static READY_GPU: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
/// Lock-free active CE/PCE masks per scrubber slot so `ce_pt` picks a disjoint copy engine (L3).
static SCRUB_ACTIVE_GPU: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
static SCRUB_ACTIVE_PCE_MASK: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
static SCRUB_ACTIVE_CE_MASK: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
static READY_SESSION: [AtomicU64; MAX_SCRUBBERS] = [const { AtomicU64::new(0) }; MAX_SCRUBBERS];
static READY_MASK: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
/// RC mailboxes, written by [`note_rc`] from the GSP event paths: the GPU a slot watches
/// (`RC_GPU != 0` once published), and per lane the channel it watches (armed), and whether an
/// RC hit it.
static RC_GPU: [AtomicU32; MAX_SCRUBBERS] = [const { AtomicU32::new(0) }; MAX_SCRUBBERS];
static RC_ARMED: [[AtomicU32; MAX_LANES]; MAX_SCRUBBERS] =
    [const { [const { AtomicU32::new(0) }; MAX_LANES] }; MAX_SCRUBBERS];
static RC_CHID: [[AtomicU32; MAX_LANES]; MAX_SCRUBBERS] =
    [const { [const { AtomicU32::new(0) }; MAX_LANES] }; MAX_SCRUBBERS];
static RC_ENGINE: [[AtomicU32; MAX_LANES]; MAX_SCRUBBERS] =
    [const { [const { AtomicU32::new(0) }; MAX_LANES] }; MAX_SCRUBBERS];
static RC_HIT: [[AtomicU32; MAX_LANES]; MAX_SCRUBBERS] =
    [const { [const { AtomicU32::new(0) }; MAX_LANES] }; MAX_SCRUBBERS];
static RC_XID: [[AtomicU32; MAX_LANES]; MAX_SCRUBBERS] =
    [const { [const { AtomicU32::new(0) }; MAX_LANES] }; MAX_SCRUBBERS];
/// `LOG_NOT_GA100` was logged.
static NOT_GA100_LOGGED: AtomicBool = AtomicBool::new(false);

/// A lane failure as `fail_lane` records it.
#[derive(Clone, Copy)]
enum LaneFail {
    /// The oldest outstanding round timed out ([`check_lane`]); `idle_ms` since the lane last
    /// moved.
    Timeout {
        ticket: u64,
        sema: u32,
        host_sema: u32,
        gp: u64,
        idle_ms: u64,
    },
    Rc,
    Doorbell { reason: u32 },
    /// A self-test readback was wrong (logged by the self-test).
    SelfTest,
}

#[inline]
unsafe fn scrubber(slot: usize) -> &'static mut CeScrubber {
    &mut *ptr::addr_of_mut!(SCRUBBERS[slot])
}

/// High-resolution monotonic time. The spin windows, the round budgets and the bandwidth log
/// all need sub-millisecond resolution; the jiffies clock (`nv_rs_clock_monotonic_ns`) would
/// quantize them to the tick.
#[inline]
unsafe fn now_ns() -> u64 {
    nv_rs_clock_ktime_ns()
}

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    let mut i = 0usize;
    while i < 4 {
        buf[off + i] = b[i];
        i += 1;
    }
}

#[inline]
fn wr64(buf: &mut [u8], off: usize, v: u64) {
    wr32(buf, off, v as u32);
    wr32(buf, off + 4, (v >> 32) as u32);
}

#[inline]
fn align_up_4k(v: u64) -> u64 {
    (v + 0xfff) & !0xfff
}

unsafe fn slot_of(gpu_id: u32) -> Option<usize> {
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        if scrubber(i).gpu_id == gpu_id {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// A slot of another GPU that holds nothing of a live session: no client, and neither its
/// state nor its page tree belongs to the session its GPU has now. Generations are never
/// reused, so a different or missing live generation means that session ended, and its
/// teardown verified that GSP-RM stopped: one that could not gave the tree up
/// ([`abandon_tree_of_unstopped_gpu`]), so a tree still held here is safe to free.
unsafe fn stale_slot() -> Option<usize> {
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        let s = scrubber(i);
        if s.gpu_id != 0 && s.h_client == 0 {
            let live = crate::gsp_bringup::session_generation(s.gpu_id);
            let holds_live =
                live.is_some_and(|g| g == s.session || (s.tree_live && g == s.tree_session));
            if !holds_live {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Disarms every RC mailbox of `slot` and stops publishing its GPU to [`note_rc`].
unsafe fn disarm_slot(slot: usize) {
    RC_GPU[slot].store(0, Ordering::Release);
    let mut k = 0usize;
    while k < MAX_LANES {
        RC_ARMED[slot][k].store(0, Ordering::Release);
        k += 1;
    }
}

/// The slot of `gpu_id`, else a free slot, else a stale one ([`stale_slot`]), reset for it.
unsafe fn claim_slot(gpu_id: u32) -> Option<usize> {
    if let Some(i) = slot_of(gpu_id) {
        return Some(i);
    }
    let i = match slot_of(0) {
        Some(i) => i,
        None => stale_slot()?,
    };
    READY_GPU[i].store(0, Ordering::Release);
    READY_MASK[i].store(0, Ordering::Release);
    disarm_slot(i);
    let s = scrubber(i);
    if s.tree_live {
        // Only a stale slot can hold one: the session that walked it is gone.
        crate::uvm_node::destroy_scrub_page_tree(i);
    }
    s.tree_live = false;
    s.tree_kept = false;
    s.tree_session = 0;
    s.clear_channel();
    s.clear_persistent();
    s.gpu_id = gpu_id;
    s.session = 0;
    s.state = State::Idle;
    Some(i)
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
    let mut top = [0u8; 0x10];
    wr32(&mut top, 0x00, h_client);
    wr32(&mut top, 0x04, h_parent);
    wr32(&mut top, 0x08, h_object);
    crate::gsp_bringup::forward_escape(gpu_id, 0x29, &mut top, &mut [])
        .unwrap_or(status::INVALID_STATE)
}

/// Registers one sysmem page at DMA address `phys` as `NV01_MEMORY_LIST_SYSTEM` `h_memory`
/// (`ALLOC_MEMORY`, as the golden client registers its USERD).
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
        plan::SCRUB_USERD_BYTES,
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
    wr64(&mut top, 0x20, plan::SCRUB_USERD_BYTES - 1);
    crate::gsp_bringup::forward_escape(gpu_id, 0x27, &mut top, &mut params[..total])
        .unwrap_or(status::INVALID_STATE)
}

#[inline]
unsafe fn diag_step(gpu_id: u32, step: u64, st: NvStatus, c: u64, d: u64) {
    nv_rs_gsp_diag(
        DIAG_STEP,
        (u64::from(gpu_id) << 32) | step,
        u64::from(st.0),
        c,
        d,
    );
}

/// Setup failure: (step, NV status, detail).
#[derive(Clone, Copy)]
struct SetupError {
    step: u64,
    status: u32,
    detail: u64,
}

#[inline]
fn setup_err(step: u64, st: NvStatus, detail: u64) -> SetupError {
    SetupError {
        step,
        status: st.0,
        detail,
    }
}

#[inline]
unsafe fn check(gpu_id: u32, step: u64, st: NvStatus, detail: u64) -> Result<(), SetupError> {
    diag_step(gpu_id, step, st, detail, 0);
    if st == NvStatus::OK {
        Ok(())
    } else {
        Err(setup_err(step, st, detail))
    }
}

/// [`check`] of a step whose parameter block has the size of the GSP-RM ABI: `DIAG_STEP`
/// also gives the `bytes` sent.
#[inline]
unsafe fn check_sent(
    gpu_id: u32,
    step: u64,
    st: NvStatus,
    detail: u64,
    bytes: usize,
) -> Result<(), SetupError> {
    diag_step(gpu_id, step, st, detail, bytes as u64);
    if st == NvStatus::OK {
        Ok(())
    } else {
        Err(setup_err(step, st, detail))
    }
}

#[inline(never)]
unsafe fn alloc_dma(gpu_id: u32, bytes: u64) -> Result<(u64, u64), SetupError> {
    crate::gsp_bringup::alloc_session_dma(gpu_id, bytes as usize)
        .ok_or_else(|| setup_err(step::DMA, status::NO_MEMORY, bytes))
}

#[inline(never)]
unsafe fn dma_cpu(gpu_id: u32, handle: u64, bytes: u64) -> Result<*mut u8, SetupError> {
    match crate::gsp_bringup::session_dma_cpu_ptr(gpu_id, handle) {
        Some((p, len)) if !p.is_null() && len as u64 >= bytes => Ok(p),
        _ => Err(setup_err(step::DMA, status::INVALID_STATE, handle)),
    }
}

/// `vram_scrub_ce_lanes`, 1..8.
#[inline]
unsafe fn lanes_param() -> usize {
    (nv_rs_vram_scrub_ce_lanes() as usize).clamp(1, MAX_LANES)
}

/// Picks the copy engines of the lanes of `slot` (`plan::select_scrub_lanes`): every present
/// async CE with a runlist is asked for its PCE mask and logged (the LCE-to-PCE map); the
/// lanes are the CEs of `vram_scrub_ce_mask` with disjoint, non-empty masks, at most
/// `vram_scrub_ce_lanes` of them. When the caps query fails, one lane on COPY2 (stock's pick on
/// this board) if the mask allows it. Fills the lanes' CE, engine type and PCE mask and returns
/// how many.
#[inline(never)]
unsafe fn choose_lanes(slot: usize, gpu_id: u32, h_client: u32, params: &mut [u8]) -> usize {
    let s = scrubber(slot);
    let profile = s.profile;
    let ce_mask = nv_rs_vram_scrub_ce_mask();
    let max_lanes = lanes_param();
    let mut out = [(0u32, 0u32); MAX_LANES];
    let mut n = 0usize;
    if params.len() >= plan::CE_GET_ALL_CAPS_BYTES {
        plan::zero_params(&mut params[..plan::CE_GET_ALL_CAPS_BYTES]);
        let st = crate::rmapi_node::ce_scrub_all_caps(
            gpu_id,
            h_client,
            plan::H_SUBDEVICE,
            profile.use_blackwell_ce_caps,
            &mut params[..plan::CE_GET_ALL_CAPS_BYTES],
        );
        diag_step(gpu_id, step::CE_CAPS, st, u64::from(ce_mask), max_lanes as u64);
        if st == NvStatus::OK {
            n = plan::select_scrub_lanes_for_profile(
                &profile,
                &params[..plan::CE_GET_ALL_CAPS_BYTES],
                ce_mask,
                max_lanes,
                |engine_type| unsafe {
                    crate::rmapi_node::ce_scrub_runlist(gpu_id, engine_type).is_some()
                },
                |ce| unsafe { query_pce_mask(gpu_id, h_client, ce, profile.use_blackwell_ce_caps) },
                &mut out,
            );
        } else if profile.allow_copy2_fallback
            && ce_mask & (1u32 << plan::SCRUB_FALLBACK_CE) != 0
        {
            out[0] = (plan::SCRUB_FALLBACK_CE, 0);
            n = 1;
        }
    }
    // L3: when the CE PT writer is also enabled and >=2 disjoint async scrub lanes exist,
    // reserve the highest-index async CE for CE PT updates so scrubber and PT writer stay on
    // disjoint PCEs. At default uvm_pt_ce_write=N this is a no-op.
    if crate::ce_pt::enabled() && n > 1 {
        n -= 1;
    }
    let mut active_pce = 0u32;
    let mut active_ce = 0u32;
    let mut k = 0usize;
    while k < n {
        let l = &mut s.lanes[k];
        l.ce = out[k].0;
        l.engine_type = plan::copy_engine_type(out[k].0);
        l.pce_mask = out[k].1;
        active_pce |= out[k].1;
        if out[k].0 < 32 {
            active_ce |= 1u32 << out[k].0;
        }
        k += 1;
    }
    SCRUB_ACTIVE_PCE_MASK[slot].store(active_pce, Ordering::Release);
    SCRUB_ACTIVE_CE_MASK[slot].store(active_ce, Ordering::Release);
    SCRUB_ACTIVE_GPU[slot].store(if n != 0 { gpu_id } else { 0 }, Ordering::Release);
    n
}

/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` of copy engine `ce` on the scrubber's subdevice, logged
/// (`LOG_PCE`): `None` when the query failed. On Blackwell (`use_blackwell_cache`), a live `OK`
/// returning `0` is treated as no PCE (never overridden by cache); a live non-zero mask that
/// differs from or lacks a planned mask in `gsp_init_blackwell_ce_mappings` fails the LCE closed;
/// and the cached mask is used only when the live `0x2080_2a02` query fails (logging the raw
/// status and cached provenance flag).
#[inline(never)]
unsafe fn query_pce_mask(
    gpu_id: u32,
    h_client: u32,
    ce: u32,
    use_blackwell_cache: bool,
) -> Option<u32> {
    let mut q = [0u8; plan::CE_GET_CE_PCE_MASK_BYTES];
    if !plan::encode_ce_pce_mask_query(&mut q, ce) {
        return None;
    }
    let st = rm_control(
        gpu_id,
        h_client,
        plan::H_SUBDEVICE,
        plan::CMD_CE_GET_CE_PCE_MASK,
        &mut q,
    );
    if st == NvStatus::OK {
        let live = plan::decode_ce_pce_mask(&q);
        if use_blackwell_cache {
            if let Some(m) = live {
                if m != 0 {
                    let planned = crate::rmapi_node::ce_scrub_pce_mask_cached(gpu_id, ce);
                    if planned != Some(m) {
                        nv_rs_ce_scrub_log(
                            LOG_PCE,
                            gpu_id,
                            u64::from(ce),
                            u64::from(st.0),
                            (u64::from(m) << 32) | u64::from(planned.unwrap_or(0)),
                            2,
                        );
                        return Some(0);
                    }
                }
            }
        }
        nv_rs_ce_scrub_log(
            LOG_PCE,
            gpu_id,
            u64::from(ce),
            0,
            u64::from(live.unwrap_or(0)),
            0,
        );
        return live;
    }
    if use_blackwell_cache {
        if let Some(cached) = crate::rmapi_node::ce_scrub_pce_mask_cached(gpu_id, ce) {
            nv_rs_ce_scrub_log(
                LOG_PCE,
                gpu_id,
                u64::from(ce),
                u64::from(st.0),
                u64::from(cached),
                1,
            );
            return Some(cached);
        }
    }
    nv_rs_ce_scrub_log(LOG_PCE, gpu_id, u64::from(ce), u64::from(st.0), 0, 0);
    None
}

/// Queries the work-submit token of channel `h_channel` (`0xc36f_0108`, falling back to the
/// internal `0xc36f_0301`).
#[inline(never)]
unsafe fn query_token(gpu_id: u32, h_client: u32, h_channel: u32) -> Option<u32> {
    let mut b = [0u8; 4];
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
    b = [0u8; 4];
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

/// Builds the client of `slot`: client, device, subdevice, the lanes' copy engines, the DMA of
/// all lanes (one ring buffer, one USERD buffer, one instance-block buffer, one method buffer),
/// the VA space with the page tree mapping every ring, and the page directory. Returns the
/// number of lanes. On error the caller tears down whatever was built.
#[inline(never)]
unsafe fn create_client(slot: usize, gpu_id: u32) -> Result<usize, SetupError> {
    let s = scrubber(slot);
    let (fb_lo, fb_hi) = crate::rmapi_node::ce_scrub_fb_bounds(gpu_id)
        .ok_or_else(|| setup_err(step::META, status::INVALID_STATE, 1))?;
    diag_step(gpu_id, step::META, NvStatus::OK, fb_lo, fb_hi);
    let mthd_bytes = crate::rmapi_node::ce_scrub_fault_buf_size(gpu_id)
        .ok_or_else(|| setup_err(step::META, status::INVALID_STATE, 0))?;
    s.mthd_bytes = u64::from(mthd_bytes);
    s.mthd_stride = align_up_4k(s.mthd_bytes);

    // Client: a handle of the reserved range, moving on when GSP-RM already has one.
    let mut st = status::INVALID_STATE;
    let mut attempt = 0u32;
    while attempt < plan::SCRUB_CLIENT_ATTEMPTS {
        let h = plan::scrub_client_handle(slot as u32, attempt);
        st = rm_alloc(gpu_id, h, h, h, plan::NV01_ROOT, &mut []);
        if st == NvStatus::OK {
            s.h_client = h;
            break;
        }
        if st != status::INSERT_DUPLICATE_NAME {
            break;
        }
        attempt += 1;
    }
    check(gpu_id, step::CLIENT, st, u64::from(attempt))?;
    let cl = s.h_client;
    let params = &mut *ptr::addr_of_mut!(PARAMS);

    plan::encode_device_alloc(params, cl);
    let st = rm_alloc(
        gpu_id,
        cl,
        cl,
        plan::H_DEVICE,
        plan::NV01_DEVICE_0,
        &mut params[..0x38],
    );
    check(gpu_id, step::DEVICE, st, 0)?;

    plan::zero_params(&mut params[..4]);
    let st = rm_alloc(
        gpu_id,
        cl,
        plan::H_DEVICE,
        plan::H_SUBDEVICE,
        plan::NV20_SUBDEVICE_0,
        &mut params[..4],
    );
    check(gpu_id, step::SUBDEVICE, st, 0)?;

    let n = choose_lanes(slot, gpu_id, cl, params);
    if n == 0 {
        return Err(setup_err(
            step::CE_CAPS,
            status::NOT_SUPPORTED,
            u64::from(nv_rs_vram_scrub_ce_mask()),
        ));
    }
    s.n_lanes = n;

    // Coherent sysmem of every lane: rings (pushbuffer, GPFIFO, semaphores), USERD pages,
    // instance blocks, fault method buffers (two per lane). Handles are recorded at once so
    // teardown can release them.
    let ring_bytes = plan::rings_bytes(n);
    let (dma, phys) = alloc_dma(gpu_id, ring_bytes)?;
    s.ring_dma = dma;
    s.ring_phys = phys;
    let (dma, phys) = alloc_dma(gpu_id, n as u64 * plan::SCRUB_USERD_BYTES)?;
    s.userd_dma = dma;
    s.userd_phys = phys;
    let (dma, phys) = alloc_dma(gpu_id, n as u64 * align_up_4k(NV_RAMIN_ALLOC_SIZE))?;
    s.inst_dma = dma;
    s.inst_phys = phys;
    let (dma, phys) = alloc_dma(gpu_id, n as u64 * 2 * s.mthd_stride)?;
    s.mthd_dma = dma;
    s.mthd_phys = phys;
    s.ring_cpu = dma_cpu(gpu_id, s.ring_dma, ring_bytes)?;
    s.userd_cpu = dma_cpu(gpu_id, s.userd_dma, n as u64 * plan::SCRUB_USERD_BYTES)?;
    if (s.ring_phys | s.userd_phys | s.inst_phys | s.mthd_phys) & 0xfff != 0 {
        return Err(setup_err(step::DMA, status::INVALID_ADDRESS, s.ring_phys));
    }

    // VA space, its CPU-built page tree mapping every ring, and the page directory. Like
    // every space sent to GSP-RM, not fault-capable unless gsp_vas_replay: a fault of a
    // scrubber channel is then RC'd by GSP-RM (note_rc) instead of stalling it in a fault
    // buffer nobody services.
    let mmu_v3 = crate::rmapi_node::gpu_uses_mmu_v3(gpu_id);
    if mmu_v3 != s.profile.mmu_v3 {
        return Err(setup_err(
            step::META,
            status::INVALID_STATE,
            u64::from(mmu_v3),
        ));
    }
    plan::encode_vaspace_alloc(params, nv_rs_gsp_vas_replay(), mmu_v3);
    let st = rm_alloc(
        gpu_id,
        cl,
        plan::H_DEVICE,
        plan::H_VASPACE,
        plan::FERMI_VASPACE_A,
        &mut params[..NV_VASPACE_ALLOC_PARAMS_BYTES],
    );
    check(gpu_id, step::VASPACE, st, 0)?;
    let root = crate::uvm_node::build_scrub_page_tree(
        slot,
        gpu_id,
        plan::SCRUB_VA_BASE,
        s.ring_phys,
        ring_bytes,
    )
    .ok_or_else(|| setup_err(step::PAGE_TREE, status::NO_MEMORY, s.ring_phys))?;
    s.tree_live = true;
    s.tree_session = s.session;
    let pd = SetPageDirectoryParams::for_uvm_vaspace(
        root,
        s.profile.pdb_entries(),
        true,
        plan::H_VASPACE,
        0,
    );
    let mut pbuf = [0u8; SET_PAGE_DIR_CTRL_BYTES];
    if pd.encode(&mut pbuf).is_err() {
        return Err(setup_err(step::PAGE_DIR, status::INVALID_ARGUMENT, root));
    }
    let st = rm_control(
        gpu_id,
        cl,
        plan::H_DEVICE,
        ctrl_cmd::DMA_SET_PAGE_DIRECTORY,
        &mut pbuf,
    );
    check(gpu_id, step::PAGE_DIR, st, root)?;
    // The page tree is sysmem-rooted.
    crate::rmapi_node::flush_gpu_tlb_aperture(gpu_id, root, false);
    Ok(n)
}

/// Builds lane `k` of `slot` on its copy engine: TSG and its fault method buffers, interleave
/// level LOW (best effort), USERD, channel, copy object, schedule, token. Arms its RC mailbox.
/// The TSG and the channel take the layout of the active `gsp_abi` (`forward_escape` picks
/// `forward_escape_615`, which forwards them unchanged, from the same module parameter).
/// On error the caller drops the lane ([`drop_lane`]).
#[inline(never)]
unsafe fn create_lane(slot: usize, gpu_id: u32, k: usize) -> Result<(), SetupError> {
    let s = scrubber(slot);
    let cl = s.h_client;
    let params = &mut *ptr::addr_of_mut!(PARAMS);
    let engine_type = s.lanes[k].engine_type;
    let kk = k as u64;
    let is_615 = crate::rmapi_node::is_gsp_abi_615();
    if s.profile.use_blackwell_ce_caps && is_615 {
        return Err(setup_err(step::CHANNEL, status::NOT_SUPPORTED, 615));
    }

    let Some(tsg_bytes) = plan::encode_tsg_alloc(params, plan::H_VASPACE, engine_type, is_615)
    else {
        return Err(setup_err(step::TSG, status::INVALID_ARGUMENT, 0));
    };
    let st = rm_alloc(
        gpu_id,
        cl,
        plan::H_DEVICE,
        plan::h_tsg(k),
        plan::KEPLER_CHANNEL_GROUP_A,
        &mut params[..tsg_bytes],
    );
    check_sent(gpu_id, step::TSG, st, u64::from(engine_type), tsg_bytes)?;
    s.lanes[k].built = true;
    let mthd = [
        s.mthd_phys + 2 * kk * s.mthd_stride,
        s.mthd_phys + (2 * kk + 1) * s.mthd_stride,
    ];
    {
        let Ok(fb) = <&mut [u8; TSG_PROMOTE_FAULT_BUF_BYTES]>::try_from(
            &mut params[..TSG_PROMOTE_FAULT_BUF_BYTES],
        ) else {
            return Err(setup_err(step::FAULT_BUFS, status::INVALID_ARGUMENT, 0));
        };
        encode_tsg_promote_fault_bufs(&mthd, s.mthd_bytes, fb);
    }
    let st = rm_control(
        gpu_id,
        cl,
        plan::h_tsg(k),
        ctrl_cmd::TSG_PROMOTE_FAULT_METHOD_BUFFERS,
        &mut params[..TSG_PROMOTE_FAULT_BUF_BYTES],
    );
    // As the golden TSG: NOT_SUPPORTED means GSP-RM owns the buffers itself.
    let st = if st == status::NOT_SUPPORTED {
        NvStatus::OK
    } else {
        st
    };
    check(gpu_id, step::FAULT_BUFS, st, s.mthd_bytes)?;

    // Interleave level LOW: the scrubber TSG yields to user TSGs on a shared runlist. Best
    // effort: a refusal is only logged with the lane.
    let mut level = [0u8; plan::TSG_SET_INTERLEAVE_LEVEL_BYTES];
    plan::encode_tsg_interleave_level(&mut level, plan::TSG_INTERLEAVE_LEVEL_LOW);
    let st = rm_control(
        gpu_id,
        cl,
        plan::h_tsg(k),
        plan::CMD_TSG_SET_INTERLEAVE_LEVEL,
        &mut level,
    );
    diag_step(gpu_id, step::INTERLEAVE, st, kk, 0);
    s.lanes[k].interleave_status = st.0;

    let userd_phys = s.userd_phys + kk * plan::SCRUB_USERD_BYTES;
    let st = rm_register_sysmem_page(gpu_id, cl, plan::H_DEVICE, plan::h_userd(k), userd_phys, params);
    check(gpu_id, step::USERD, st, userd_phys)?;

    let alloc = plan::ScrubChannelAlloc {
        h_userd: plan::h_userd(k),
        engine_type,
        gpfifo_va: plan::lane_gpfifo_va(k),
        inst_phys: s.inst_phys + kk * align_up_4k(NV_RAMIN_ALLOC_SIZE),
        userd_phys,
        mthd_phys: mthd[0],
        mthd_bytes: s.mthd_bytes,
    };
    let Some(chan_bytes) = plan::encode_channel_alloc(params, &alloc, is_615) else {
        return Err(setup_err(step::CHANNEL, status::INVALID_ARGUMENT, 0));
    };
    let st = rm_alloc(
        gpu_id,
        cl,
        plan::h_tsg(k),
        plan::h_channel(k),
        s.profile.channel_class,
        &mut params[..chan_bytes],
    );
    check_sent(gpu_id, step::CHANNEL, st, u64::from(engine_type), chan_bytes)?;

    plan::encode_copy_alloc(params, engine_type);
    let st = rm_alloc(
        gpu_id,
        cl,
        plan::h_channel(k),
        plan::h_copy(k),
        s.profile.ce_class,
        &mut params[..plan::COPY_ALLOC_PARAMS_BYTES],
    );
    check(gpu_id, step::COPY, st, u64::from(engine_type))?;

    plan::encode_gpfifo_schedule(params);
    let st = rm_control(
        gpu_id,
        cl,
        plan::h_channel(k),
        plan::CMD_GPFIFO_SCHEDULE,
        &mut params[..plan::GPFIFO_SCHEDULE_BYTES],
    );
    check(gpu_id, step::SCHEDULE, st, 0)?;

    let Some(token) = query_token(gpu_id, cl, plan::h_channel(k)) else {
        return Err(setup_err(step::TOKEN, status::INVALID_STATE, 0));
    };
    let (runlist, chid) = decode_ga100_work_submit_token(token);
    let table_runlist = crate::rmapi_node::ce_scrub_runlist(gpu_id, engine_type);
    diag_step(
        gpu_id,
        step::TOKEN,
        NvStatus::OK,
        u64::from(token),
        u64::from(table_runlist.unwrap_or(u32::MAX)),
    );
    if table_runlist.is_some_and(|rl| rl != runlist) {
        return Err(setup_err(
            step::TOKEN,
            status::INVALID_STATE,
            u64::from(token),
        ));
    }
    if s.profile.require_doorbell_bit30 && (token & plan::GB202_DOORBELL_TOKEN_BIT30) == 0 {
        return Err(setup_err(
            step::TOKEN,
            status::INVALID_STATE,
            u64::from(token),
        ));
    }
    if !s.profile.per_runlist_chram {
        crate::rmapi_node::ce_scrub_reserve_chid(gpu_id, chid);
    }

    // Tickets start at 1, and the CE semaphore word (zeroed with the ring) at 0.
    ptr::write_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET), 0);
    let l = &mut s.lanes[k];
    l.token = token;
    l.runlist = runlist;
    l.chid = chid;
    l.ring.reset();
    l.seen_sema = 0;
    l.seen_get = 0;
    l.seen_ns = 0;
    l.max_launch = 0;
    l.state = LaneState::Up;
    let (ce, pce_mask, interleave) = (l.ce, l.pce_mask, l.interleave_status);
    // Watch RCs of this lane's channel from now on.
    RC_HIT[slot][k].store(0, Ordering::Relaxed);
    RC_XID[slot][k].store(0, Ordering::Relaxed);
    RC_CHID[slot][k].store(chid, Ordering::Relaxed);
    RC_ENGINE[slot][k].store(engine_type, Ordering::Relaxed);
    RC_ARMED[slot][k].store(1, Ordering::Release);
    nv_rs_ce_scrub_log(
        LOG_LANE,
        gpu_id,
        (kk << 32) | u64::from(ce),
        (u64::from(pce_mask) << 32) | u64::from(interleave),
        (u64::from(runlist) << 32) | u64::from(chid),
        u64::from(token),
    );
    Ok(())
}

/// Lane `k` could not be built (`e`): what GSP-RM holds of it is freed (no work was ever
/// submitted on it, so nothing can write VRAM for it), and it stays out of this session.
#[inline(never)]
unsafe fn drop_lane(slot: usize, gpu_id: u32, k: usize, e: SetupError) {
    RC_ARMED[slot][k].store(0, Ordering::Release);
    let s = scrubber(slot);
    let cl = s.h_client;
    if s.lanes[k].built && cl != 0 {
        let st = rm_free(gpu_id, cl, plan::H_DEVICE, plan::h_tsg(k));
        diag_step(gpu_id, 0x84, st, k as u64, 0);
    }
    if cl != 0 {
        // Absent when the failure came first; the status does not matter.
        let _ = rm_free(gpu_id, cl, plan::H_DEVICE, plan::h_userd(k));
    }
    nv_rs_ce_scrub_log(
        LOG_LANE_SETUP_FAILED,
        gpu_id,
        ((k as u64) << 32) | u64::from(s.lanes[k].ce),
        e.step,
        u64::from(e.status),
        e.detail,
    );
    s.lanes[k].built = false;
    s.lanes[k].state = LaneState::Off;
}

/// Word at byte `off` of lane `k`'s ring.
#[inline]
unsafe fn lane_word(s: &CeScrubber, k: usize, off: u64) -> *mut u32 {
    s.ring_cpu
        .add((plan::lane_ring_offset(k) + off) as usize)
        .cast::<u32>()
}

/// Word at byte `off` of lane `k`'s USERD page.
#[inline]
unsafe fn userd_word(s: &CeScrubber, k: usize, off: u64) -> *mut u32 {
    s.userd_cpu
        .add((k as u64 * plan::SCRUB_USERD_BYTES + off) as usize)
        .cast::<u32>()
}

/// Whether lane `k` of `slot` runs rounds: built and its ring memory live.
#[inline]
unsafe fn lane_running(s: &CeScrubber, k: usize) -> bool {
    k < s.n_lanes
        && matches!(s.lanes[k].state, LaneState::Up | LaneState::Ready)
        && !s.ring_cpu.is_null()
}

/// Reads lane `k`'s CE semaphore and retires the rounds it reached. Returns the lane's done
/// ticket.
#[inline(never)]
unsafe fn poll_lane(slot: usize, k: usize) -> u64 {
    let s = scrubber(slot);
    if !lane_running(s, k) {
        return s.lanes[k].ring.done;
    }
    let sema = ptr::read_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET).cast_const());
    if s.lanes[k].ring.retire(sema) != 0 {
        // The semaphore before anything the copy engine wrote.
        nv_rs_ce_scrub_rmb();
        if s.lanes[k].ring.outstanding() == 0
            && s.state == State::Ready
            && s.lanes[k].state == LaneState::Ready
            && nv_rs_vram_scrub_stats()
        {
            let dirty = s.dirty;
            s.lanes[k].usage.stop(now_ns(), dirty);
        }
    }
    s.lanes[k].ring.done
}

/// Frees the scrubber client of `slot` on GSP-RM (after stopping every lane with work
/// queued) and, once GSP-RM confirmed the free, everything the lanes could reach. Every lane
/// still running ends `Failed` with its done ticket read first; a failed lane whose own free
/// was not confirmed takes the client's outcome. Returns `true` when nothing is left that the
/// GPU could still use, so VRAM the lanes wrote may be handed out again.
///
/// Client handles and runtime DMA ids only mean something in the session the client was built
/// in. When that session is no longer the live one (its teardown owns that DMA), nothing is
/// sent or freed, the page tree is kept until a later session claims the slot, and a client
/// left behind makes the result `false` (not confirmed). An outcome that is not confirmed
/// stays so for the client's lanes: a later call, with no client left to free, confirms
/// nothing ([`CeScrubber::client_unconfirmed`]).
#[inline(never)]
unsafe fn destroy_channel(slot: usize, gpu_id: u32) -> bool {
    READY_GPU[slot].store(0, Ordering::Release);
    READY_MASK[slot].store(0, Ordering::Release);
    SCRUB_ACTIVE_GPU[slot].store(0, Ordering::Release);
    SCRUB_ACTIVE_PCE_MASK[slot].store(0, Ordering::Release);
    SCRUB_ACTIVE_CE_MASK[slot].store(0, Ordering::Release);
    let s = scrubber(slot);
    let own = s.session != 0 && crate::gsp_bringup::session_generation(gpu_id) == Some(s.session);
    let mut gone = !s.client_unconfirmed;
    // The done tickets first: the rounds up to them stay done whatever happens next.
    let mut k = 0usize;
    while k < s.n_lanes {
        poll_lane(slot, k);
        k += 1;
    }
    if s.h_client != 0 {
        let cl = s.h_client;
        if !own {
            gone = false;
            diag_step(
                gpu_id,
                step::STALE_CLIENT,
                status::INVALID_STATE,
                u64::from(cl),
                s.session,
            );
        } else {
            let mut k = 0usize;
            while k < s.n_lanes {
                if lane_running(s, k) && s.lanes[k].ring.outstanding() != 0 {
                    // A round may still be running: stop the channel before freeing it.
                    let mut immediate = [1u8; 1];
                    let st = rm_control(
                        gpu_id,
                        cl,
                        plan::h_channel(k),
                        plan::CMD_STOP_CHANNEL,
                        &mut immediate,
                    );
                    diag_step(gpu_id, 0x80, st, k as u64, 0);
                }
                k += 1;
            }
            let st = rm_free(gpu_id, cl, cl, cl);
            diag_step(gpu_id, 0x81, st, u64::from(cl), 0);
            if st != NvStatus::OK {
                gone = false;
                nv_rs_ce_scrub_log(
                    LOG_FREE_FAILED,
                    gpu_id,
                    u64::from(cl),
                    u64::from(st.0),
                    0,
                    0,
                );
            }
        }
    }
    // Row 5: disarmed only now, after STOP_CHANNEL and the client free.
    disarm_slot(slot);
    // vram_scrub_stats: the lanes leave service now, so their open spans close.
    let now = if nv_rs_vram_scrub_stats() {
        now_ns().max(1)
    } else {
        0
    };
    let mut k = 0usize;
    while k < s.n_lanes {
        let l = &mut s.lanes[k];
        match l.state {
            LaneState::Up | LaneState::Ready => {
                l.state = LaneState::Failed;
                l.confirmed = gone;
            }
            LaneState::Failed if !l.confirmed => l.confirmed = gone,
            _ => {}
        }
        l.ring.abandon();
        l.built = false;
        if now != 0 {
            l.usage.end(now);
        }
        k += 1;
    }
    if gone && own {
        let has_dma = s.ring_dma != 0
            || s.userd_dma != 0
            || s.inst_dma != 0
            || s.mthd_dma != 0
            || (s.tree_live && !s.tree_kept);
        let mut tlb_flushed = false;
        let evict_ok = if s.profile.evict_l2_on_sysmem_free && has_dma {
            // N6: match SysmemPageTree::destroy's TLB-first invariant before evicting GPU L2
            // sysmem, while still keeping page-table pages allocated until L2 evict succeeds.
            if s.tree_live && !s.tree_kept {
                crate::uvm_node::flush_scrub_page_tree_tlb(slot);
                tlb_flushed = true;
            }
            // On GB202, cached lane sysmem (instance/RAMFC, USERD, method buffers, ring, and
            // page-table pages) must be evicted from GPU L2 before returning the pages to Linux.
            matches!(
                crate::gsp_bringup::flush_gpu_l2_sysmem(
                    gpu_id,
                    crate::gsp_bringup::evict_reason::CE_SCRUB_FREE,
                    s.h_client,
                    0,
                    0,
                ),
                crate::gsp_bringup::GspEvictOutcome::GspHandled(
                    nv_rs_core::gpu::chip_arch::EvictStatus::Ok
                        | nv_rs_core::gpu::chip_arch::EvictStatus::Disabled
                )
            )
        } else {
            true
        };
        if evict_ok {
            if s.tree_live && !s.tree_kept {
                if tlb_flushed {
                    crate::uvm_node::destroy_scrub_page_tree_after_tlb(slot);
                } else {
                    crate::uvm_node::destroy_scrub_page_tree(slot);
                }
                s.tree_live = false;
            }
            let handles = [s.ring_dma, s.userd_dma, s.inst_dma, s.mthd_dma];
            let mut i = 0usize;
            while i < handles.len() {
                if handles[i] != 0 {
                    crate::gsp_bringup::free_session_dma(gpu_id, handles[i]);
                }
                i += 1;
            }
        } else if s.tree_live {
            // Evict did not confirm a clean L2 flush: keep lane DMA and page tree allocated until
            // session teardown after a verified stop of GSP-RM.
            s.tree_kept = true;
        }
    } else if s.tree_live {
        // The DMA stays in the session's runtime table (freed by the session teardown only
        // after a verified stop of GSP-RM); the page tree stays until a later session claims
        // this slot, or for good when that stop cannot be verified.
        s.tree_kept = true;
    }
    // Forget the client and the DMA, keep each lane's outcome (done ticket, confirmed) for the
    // callers that still resolve its rounds in this session.
    s.h_client = 0;
    s.client_unconfirmed = !gone;
    s.ring_dma = 0;
    s.ring_phys = 0;
    s.ring_cpu = ptr::null_mut();
    s.userd_dma = 0;
    s.userd_phys = 0;
    s.userd_cpu = ptr::null_mut();
    s.inst_dma = 0;
    s.inst_phys = 0;
    s.mthd_dma = 0;
    s.mthd_phys = 0;
    gone
}

/// Marks `slot` unavailable for the session, logs why (first failure only) and frees the
/// client. Returns whether it is gone (see [`destroy_channel`]).
#[inline(never)]
unsafe fn fail_gpu(slot: usize, gpu_id: u32, event: u32, a: u64, b: u64, c: u64, d: u64) -> bool {
    READY_GPU[slot].store(0, Ordering::Release);
    let s = scrubber(slot);
    if s.state != State::Failed {
        s.state = State::Failed;
        nv_rs_ce_scrub_log(event, gpu_id, a, b, c, d);
    }
    destroy_channel(slot, gpu_id)
}

/// Lane `k` of `slot` failed: its done ticket is read from its semaphore first (the rounds up
/// to it are done), its channel is stopped when it has rounds queued, and its TSG (with the
/// channel and copy object) and USERD object are freed. Its rounds past the done ticket become
/// FOREIGN when GSP-RM confirmed the free and QUARANTINE when it did not (the callers decide,
/// [`LaneView::confirmed`]). The other lanes keep running unless the breaker trips: a second
/// lane failure in the session, a free GSP-RM did not confirm, or no ready lane left once the
/// scrubber was ready end copy-engine scrubbing for the session ([`fail_gpu`]). A timeout
/// whose free GSP-RM confirmed fails only its lane, like an RC: the lane may just have waited
/// too long behind user work on its copy engine, and its channel is gone either way.
#[inline(never)]
unsafe fn fail_lane(slot: usize, gpu_id: u32, k: usize, f: LaneFail) {
    let s = scrubber(slot);
    if !lane_running(s, k) {
        return;
    }
    let done = poll_lane(slot, k);
    // Row 5: armed through STOP_CHANNEL and the frees below, whose RPC waits hand GSP-RM's RC
    // records for this channel to note_rc. The Xid of an RC failure is read first.
    let rc_xid = RC_XID[slot][k].load(Ordering::Acquire);
    READY_MASK[slot].fetch_and(!(1u32 << k), Ordering::AcqRel);
    let s = scrubber(slot);
    s.lanes[k].state = LaneState::Failed;
    s.lane_failures += 1;
    let own = s.session != 0 && crate::gsp_bringup::session_generation(gpu_id) == Some(s.session);
    let cl = s.h_client;
    let mut confirmed = false;
    if own && cl != 0 {
        if s.lanes[k].ring.outstanding() != 0 {
            let mut immediate = [1u8; 1];
            let st = rm_control(
                gpu_id,
                cl,
                plan::h_channel(k),
                plan::CMD_STOP_CHANNEL,
                &mut immediate,
            );
            diag_step(gpu_id, 0x85, st, k as u64, 0);
        }
        let st = rm_free(gpu_id, cl, plan::H_DEVICE, plan::h_tsg(k));
        diag_step(gpu_id, 0x86, st, k as u64, 0);
        confirmed = st == NvStatus::OK;
        let _ = rm_free(gpu_id, cl, plan::H_DEVICE, plan::h_userd(k));
    }
    RC_ARMED[slot][k].store(0, Ordering::Release);
    let l = &mut s.lanes[k];
    l.ring.abandon();
    l.confirmed = confirmed;
    if confirmed {
        l.built = false;
    }
    if nv_rs_vram_scrub_stats() {
        l.usage.end(now_ns());
    }
    let (reason, detail) = match f {
        LaneFail::Timeout { sema, .. } => (why::TIMEOUT, u64::from(sema)),
        LaneFail::Rc => (why::RC, u64::from(rc_xid)),
        LaneFail::Doorbell { reason } => (why::DOORBELL, u64::from(reason)),
        LaneFail::SelfTest => (why::SELFTEST, 0),
    };
    nv_rs_ce_scrub_log(
        LOG_LANE_FAILED,
        gpu_id,
        ((k as u64) << 32) | u64::from(l.ce),
        (reason << 32) | (detail & 0xffff_ffff),
        done,
        u64::from(confirmed),
    );
    if let LaneFail::Timeout {
        ticket,
        sema,
        host_sema,
        gp,
        idle_ms,
    } = f
    {
        nv_rs_ce_scrub_log(
            LOG_TIMEOUT,
            gpu_id,
            ticket,
            (idle_ms.min(0xffff_ffff) << 32) | k as u64,
            (u64::from(sema) << 32) | u64::from(host_sema),
            gp,
        );
    }
    let none_left = s.state == State::Ready && READY_MASK[slot].load(Ordering::Acquire) == 0;
    if s.lane_failures >= 2 || !confirmed || none_left {
        let failures = u64::from(s.lane_failures);
        fail_gpu(
            slot,
            gpu_id,
            LOG_BREAKER,
            failures,
            u64::from(confirmed),
            k as u64,
            reason,
        );
    }
}

#[cfg(test)]
static TEST_GP_PUT_READBACKS: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
unsafe fn readback_gp_put_word(gp_put_word: *const u32) {
    #[cfg(test)]
    TEST_GP_PUT_READBACKS.fetch_add(1, Ordering::SeqCst);
    let _ = ptr::read_volatile(gp_put_word);
}

/// Logs event 21 (`LOG_LANE_READY`) with both the CE semaphore word (`+0x4400`) and host
/// semaphore word (`+0x4410`) read from the lane's ring memory.
#[inline]
unsafe fn log_lane_ready(gpu_id: u32, s: &CeScrubber, k: usize, full_readback: bool) {
    let (ce_sema, host_sema) = if s.ring_cpu.is_null() {
        (0u32, 0u32)
    } else {
        (
            ptr::read_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET).cast_const()),
            ptr::read_volatile(lane_word(s, k, plan::SCRUB_HOST_SEMA_OFFSET).cast_const()),
        )
    };
    let l = &s.lanes[k];
    nv_rs_ce_scrub_log(
        LOG_LANE_READY,
        gpu_id,
        ((k as u64) << 32) | u64::from(l.ce),
        (u64::from(full_readback) << 63) | (l.max_launch & 0x7fff_ffff_ffff_ffff),
        (u64::from(ce_sema) << 32) | u64::from(host_sema),
        l.rate,
    );
}

/// USERD word at byte `off` of lane `k` (0 without a USERD mapping).
#[inline]
unsafe fn userd_read(s: &CeScrubber, k: usize, off: u64) -> u32 {
    if s.userd_cpu.is_null() {
        return 0;
    }
    ptr::read_volatile(userd_word(s, k, off).cast_const())
}

/// Progress watch of running lane `k` of `s` at `now`: when its CE semaphore, host semaphore
/// (released as the host takes each block) or USERD GP_GET differs from what the previous
/// check saw, the lane moved and `seen_ns` becomes `now`.
#[inline(never)]
unsafe fn watch_lane(s: &mut CeScrubber, k: usize, now: u64) {
    let sema = ptr::read_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET).cast_const());
    let host = ptr::read_volatile(lane_word(s, k, plan::SCRUB_HOST_SEMA_OFFSET).cast_const());
    let get = if s.profile.userd_has_gp_get {
        userd_read(s, k, plan::USERD_GP_GET)
    } else {
        0
    };
    let semas = (u64::from(sema) << 32) | u64::from(host);
    let l = &mut s.lanes[k];
    if semas != l.seen_sema || get != l.seen_get {
        l.seen_sema = semas;
        l.seen_get = get;
        l.seen_ns = now;
    }
}

/// Checks lane `k` while a caller waits on it at `now`: an RC of its channel or a timeout of
/// its oldest round fails the lane, and the end of its session fails the GPU. Every check with
/// rounds outstanding watches the lane for progress ([`watch_lane`]). The oldest round times
/// out once past its deadline; on a ready scrubber, whose lanes share their copy engines with
/// user channels, only once the lane also stopped moving for `plan::SCRUB_STALL_NS`, or a stall
/// window past the deadline in any case (`plan::round_hung`). Returns whether the lane is still
/// running.
#[inline(never)]
unsafe fn check_lane(slot: usize, gpu_id: u32, k: usize, now: u64) -> bool {
    let s = scrubber(slot);
    if !lane_running(s, k) {
        return false;
    }
    if crate::gsp_bringup::live_session_generation(gpu_id) != Some(s.session) {
        fail_gpu(slot, gpu_id, LOG_SESSION_GONE, 1, 0, 0, 0);
        return false;
    }
    if RC_HIT[slot][k].load(Ordering::Acquire) != 0 {
        fail_lane(slot, gpu_id, k, LaneFail::Rc);
        return false;
    }
    let Some(r) = s.lanes[k].ring.round(0) else {
        return true;
    };
    watch_lane(s, k, now);
    if now <= r.deadline_ns
        || (s.state == State::Ready && !plan::round_hung(now, r.deadline_ns, s.lanes[k].seen_ns))
    {
        return true;
    }
    // Last look before giving up.
    poll_lane(slot, k);
    let s = scrubber(slot);
    if s.lanes[k].ring.round(0).is_some_and(|o| o.ticket == r.ticket) {
        let sema = ptr::read_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET).cast_const());
        let host_sema =
            ptr::read_volatile(lane_word(s, k, plan::SCRUB_HOST_SEMA_OFFSET).cast_const());
        let gp_get = if s.profile.userd_has_gp_get {
            userd_read(s, k, plan::USERD_GP_GET)
        } else {
            u32::MAX
        };
        let gp_put = userd_read(s, k, plan::USERD_GP_PUT);
        let seen = s.lanes[k].seen_ns;
        let idle_ms = if seen == 0 {
            u64::MAX
        } else {
            now.saturating_sub(seen) / 1_000_000
        };
        fail_lane(
            slot,
            gpu_id,
            k,
            LaneFail::Timeout {
                ticket: r.ticket,
                sema,
                host_sema,
                gp: (u64::from(gp_get) << 32) | u64::from(gp_put),
                idle_ms,
            },
        );
        return false;
    }
    true
}

/// Writes one round over `ranges` on lane `k` of `slot`, split into launches of at most
/// `max_launch` bytes, into the lane's ring, publishes `GP_PUT` and rings the doorbell. Returns
/// the round's ticket. `Refused`: nothing was written (the lane does not run, a range is
/// outside the scrub bounds or misaligned, the ranges or launch size cannot be encoded, or the
/// GPFIFO or the round list is full). `Failed`: the doorbell was refused and the lane failed
/// ([`fail_lane`]).
#[inline(never)]
unsafe fn submit_lane(
    slot: usize,
    gpu_id: u32,
    k: usize,
    ranges: &[(u64, u64)],
    max_launch: u64,
) -> Result<u64, SubmitError> {
    let s = scrubber(slot);
    if !lane_running(s, k) || s.userd_cpu.is_null() || s.h_client == 0 {
        return Err(SubmitError::Refused);
    }
    // PCI .shutdown marked the GPU: write nothing. A refused doorbell would fail the lane,
    // trip the breaker over RPCs GSP-RM no longer answers, and make destroy_channel forget
    // the ring that the .shutdown quiesce polls for the rounds already in flight.
    if crate::gsp_bringup::is_gpu_shutdown(gpu_id) {
        return Err(SubmitError::Refused);
    }
    // Every range again, right before the physical-mode write is encoded.
    let mut r = 0usize;
    while r < ranges.len() {
        if !range_ok(gpu_id, ranges[r].0, ranges[r].1) {
            return Err(SubmitError::Refused);
        }
        r += 1;
    }
    let s = scrubber(slot);
    let launches = plan::round_launch_count(ranges, max_launch);
    if launches == 0 || launches > plan::SCRUB_MAX_LAUNCHES_PER_ROUND {
        return Err(SubmitError::Refused);
    }
    let Some((first, ticket)) = s.lanes[k].ring.reserve(launches as u32) else {
        return Err(SubmitError::Refused);
    };
    let payload = ticket as u32;
    let mut bytes = 0u64;
    let mut r = 0usize;
    while r < ranges.len() {
        bytes = bytes.saturating_add(ranges[r].1);
        r += 1;
    }
    let mut words = [0u32; plan::SCRUB_PB_BLOCK_MAX_WORDS];
    let profile = s.profile;
    let mut i = 0u32;
    while u64::from(i) < launches {
        let Some(launch) = plan::round_launch(ranges, max_launch, i) else {
            return Err(SubmitError::Refused);
        };
        let Some(n) = plan::encode_lane_scrub_block_for_profile(
            &profile,
            k,
            &launch,
            0,
            payload,
            &mut words,
        ) else {
            return Err(SubmitError::Refused);
        };
        let entry = (first + i) % plan::SCRUB_GPFIFO_ENTRIES;
        let Some(gp) = plan::lane_scrub_gp_entry_for_profile(&profile, k, entry, n) else {
            return Err(SubmitError::Refused);
        };
        // Entries past GP_PUT: the channel cannot see them until the publication below.
        let pb = lane_word(s, k, plan::pb_block_offset(entry));
        let mut w = 0usize;
        while w < n {
            ptr::write_volatile(pb.add(w), words[w]);
            w += 1;
        }
        let gpe = lane_word(s, k, plan::gpfifo_entry_offset(entry));
        ptr::write_volatile(gpe, gp as u32);
        ptr::write_volatile(gpe.add(1), (gp >> 32) as u32);
        i += 1;
    }
    // A ready scrubber's lanes share their copy engines with user channels; the self-tests
    // before it is ready run alone.
    let queued = s.lanes[k].ring.queued_bytes();
    let budget = plan::scrub_wait_budget_ns(queued.saturating_add(bytes), s.state == State::Ready);
    let now = now_ns();
    let deadline = now.saturating_add(budget);
    if s.lanes[k].ring.commit(launches as u32, bytes, deadline) != Some(ticket) {
        return Err(SubmitError::Refused);
    }
    if s.state == State::Ready && nv_rs_vram_scrub_stats() {
        s.lanes[k].usage.start(now);
    }
    // Blocks and GPFIFO entries before GP_PUT, GP_PUT before the doorbell (channelFillGpFifo).
    // wmb plus the uncached BAR0 doorbell write order the sysmem ring and USERD publication;
    // keep GA100's write path unchanged and gate the optional GP_PUT readback strictly to GB202.
    nv_rs_ce_scrub_wmb();
    let gp_put_word = userd_word(s, k, plan::USERD_GP_PUT);
    ptr::write_volatile(gp_put_word, s.lanes[k].ring.put);
    if profile.readback_gp_put {
        readback_gp_put_word(gp_put_word.cast_const());
    }
    nv_rs_ce_scrub_wmb();
    if let Err(reason) =
        crate::gsp_bringup::ring_usermode_doorbell_checked(gpu_id, s.session, s.lanes[k].token)
    {
        fail_lane(slot, gpu_id, k, LaneFail::Doorbell { reason });
        return Err(SubmitError::Failed);
    }
    Ok(ticket)
}

/// Polls lane `k` of `slot` until round `ticket` completed: busy for `spin_ns`, then in 20-50 us
/// sleeps; a round that timed out ([`check_lane`]), an RC of the lane or the end of its session
/// fails the lane (or the GPU) and ends the wait. Returns whether the round completed.
#[inline(never)]
unsafe fn wait_lane(slot: usize, gpu_id: u32, k: usize, ticket: u64, spin_ns: u64) -> bool {
    let start = now_ns();
    loop {
        if poll_lane(slot, k) >= ticket {
            return true;
        }
        let now = now_ns();
        if !check_lane(slot, gpu_id, k, now) {
            return scrubber(slot).lanes[k].ring.done >= ticket;
        }
        if now.saturating_sub(start) < spin_ns {
            nv_rs_os_busy_us(1);
        } else {
            nv_rs_os_sleep_range_us(20, 50);
        }
    }
}

/// Checks `[base, base + len)` against [`crate::rmapi_node::ce_scrub_fb_bounds`] (4 KiB
/// aligned, inside the CPU-RM VRAM allocator's region within GSP-RM's usable FB); a range
/// outside is logged.
#[inline(never)]
unsafe fn range_ok(gpu_id: u32, base: u64, len: u64) -> bool {
    let Some((lo, hi)) = crate::rmapi_node::ce_scrub_fb_bounds(gpu_id) else {
        nv_rs_ce_scrub_log(LOG_REFUSED, gpu_id, base, len, 0, 0);
        return false;
    };
    if !plan::scrub_extent_ok(base, len, lo, hi) {
        nv_rs_ce_scrub_log(LOG_REFUSED, gpu_id, base, len, lo, hi);
        return false;
    }
    true
}

/// One part of a synchronous scrub ([`run_parts`]).
#[derive(Clone, Copy)]
struct SyncPart {
    lane: u8,
    /// 0 running, 1 done, 2 failed.
    state: u8,
    next: u64,
    end: u64,
    /// Ticket of the part's round in flight, 0 for none.
    ticket: u64,
}

const PART_RUNNING: u8 = 0;
const PART_DONE: u8 = 1;
const PART_FAILED: u8 = 2;

/// Scratch of [`run_parts`] (guarded by `nv_rs_rmapi_lock`; never re-entered).
static mut SYNC_PARTS: [SyncPart; MAX_LANES] = [SyncPart {
    lane: 0,
    state: 0,
    next: 0,
    end: 0,
    ticket: 0,
}; MAX_LANES];

/// Zeroes the parts `SYNC_PARTS[..n]` (each on its lane, in rounds of at most 64 of the lane's
/// launches, the next round once the previous one is done) and waits for every part: busy for
/// `spin_ns`, then in 20-50 us sleeps. A part whose lane fails stops; the others still run to
/// the end, so nothing writes the range after this returns unless a failed lane's free was
/// not confirmed. Done when every part is; Unconfirmed when a failed part's lane is not
/// confirmed gone; otherwise Failed.
#[inline(never)]
unsafe fn run_parts(slot: usize, gpu_id: u32, n: usize, spin_ns: u64) -> ScrubResult {
    let parts = &mut *ptr::addr_of_mut!(SYNC_PARTS);
    let start = now_ns();
    loop {
        let mut pending = false;
        let mut i = 0usize;
        while i < n {
            if parts[i].state == PART_RUNNING {
                step_part(slot, gpu_id, &mut parts[i]);
                pending |= parts[i].state == PART_RUNNING;
            }
            i += 1;
        }
        if !pending {
            break;
        }
        if now_ns().saturating_sub(start) < spin_ns {
            nv_rs_os_busy_us(1);
        } else {
            nv_rs_os_sleep_range_us(20, 50);
        }
    }
    let s = scrubber(slot);
    let mut result = ScrubResult::Done;
    let mut i = 0usize;
    while i < n {
        if parts[i].state != PART_DONE {
            // A part whose lane failed: Unconfirmed when GSP-RM did not confirm that the
            // lane's channel is gone (it may still write the part).
            let l = &s.lanes[usize::from(parts[i].lane)];
            if l.state == LaneState::Failed && !l.confirmed {
                return ScrubResult::Unconfirmed;
            }
            result = ScrubResult::Failed;
        }
        i += 1;
    }
    result
}

/// One step of synchronous part `p`: retire its round when done, submit the next one, check
/// the lane.
#[inline(never)]
unsafe fn step_part(slot: usize, gpu_id: u32, p: &mut SyncPart) {
    let k = usize::from(p.lane);
    let done = poll_lane(slot, k);
    if p.ticket != 0 && done >= p.ticket {
        p.ticket = 0;
    }
    if !lane_running(scrubber(slot), k) {
        p.state = if p.ticket == 0 && p.next >= p.end {
            PART_DONE
        } else {
            PART_FAILED
        };
        return;
    }
    if p.ticket == 0 {
        if p.next >= p.end {
            p.state = PART_DONE;
            return;
        }
        let max = scrubber(slot).lanes[k].max_launch;
        let round = (p.end - p.next).min(plan::scrub_round_bytes(max));
        if round == 0 {
            p.state = PART_FAILED;
            return;
        }
        match submit_lane(slot, gpu_id, k, &[(p.next, round)], max) {
            Ok(t) => {
                p.ticket = t;
                p.next += round;
            }
            Err(SubmitError::Refused) => {
                // A full ring waits for older rounds; one that refuses with nothing queued
                // never will.
                if scrubber(slot).lanes[k].ring.outstanding() == 0 {
                    p.state = PART_FAILED;
                    return;
                }
            }
            Err(SubmitError::Failed) => {
                p.state = PART_FAILED;
                return;
            }
        }
    }
    if !check_lane(slot, gpu_id, k, now_ns()) {
        let l = &scrubber(slot).lanes[k];
        p.state = if p.next >= p.end && l.ring.done >= p.ticket {
            PART_DONE
        } else {
            PART_FAILED
        };
    }
}

/// Returns `true` when `gpu_id` has a ready CE scrubber in its current GSP session: built, at
/// least one lane passed its self-test and has no RC since. Lock-free and advisory:
/// [`memset_zero_result`] checks again under the lock.
pub fn available(gpu_id: u32) -> bool {
    ready_lanes(gpu_id) != 0
}

/// How [`init_gpu`] left the scrubber of `gpu_id` in the GPU's live GSP session, for the
/// `fb_carve_top_down` rule (`rmapi_node::fb_carve_refusal`): `None` while it is not settled
/// there (no slot, a slot of an earlier session, or [`init_gpu`] still running: it carves the
/// lane buffers and self-test chunks then), `Some(true)` when lanes take scrubs
/// ([`available`]), `Some(false)` when it failed, lost every lane or was retired. It reads the
/// slot through raw pointers, since its caller may run inside [`init_gpu`].
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock` and not the GSP RPC mutex.
pub unsafe fn settled(gpu_id: u32) -> Option<bool> {
    if gpu_id == 0 {
        return None;
    }
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        let s = ptr::addr_of!(SCRUBBERS[i]);
        if ptr::addr_of!((*s).gpu_id).read() == gpu_id {
            let session = ptr::addr_of!((*s).session).read();
            if session == 0
                || ptr::addr_of!((*s).state).read() == State::Idle
                || crate::gsp_bringup::session_generation(gpu_id) != Some(session)
            {
                return None;
            }
            return Some(available(gpu_id));
        }
        i += 1;
    }
    None
}

/// The lanes of `gpu_id` that take scrubs now (bit mask), lock-free and advisory like
/// [`available`].
pub fn ready_lanes(gpu_id: u32) -> u8 {
    if gpu_id == 0 {
        return 0;
    }
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        if READY_GPU[i].load(Ordering::Acquire) == gpu_id {
            if crate::gsp_bringup::live_session_generation(gpu_id)
                != Some(READY_SESSION[i].load(Ordering::Relaxed))
            {
                return 0;
            }
            let mask = READY_MASK[i].load(Ordering::Acquire);
            let mut ready = 0u8;
            let mut k = 0usize;
            while k < MAX_LANES {
                if mask & (1u32 << k) != 0 && RC_HIT[i][k].load(Ordering::Acquire) == 0 {
                    ready |= 1u8 << k;
                }
                k += 1;
            }
            return ready;
        }
        i += 1;
    }
    0
}

/// The parts of a synchronous scrub of `[fb_base, fb_base + len)` by scrubber `slot` over the
/// `ready` lanes, `queued[k]` bytes still queued on lane `k`: `plan::plan_sync_scrub` with the
/// split `vram_scrub_sync_split` asks for and parts of at least
/// `plan::SCRUB_SYNC_MIN_PART_BYTES`. Writes the lanes into `order` and the parts into `ranges`
/// and returns how many (0: refused). With `vram_scrub_stats` a planned scrub is counted
/// (`STAT_SYNC_*`): the lanes it uses and the most bytes queued ahead of it on one of them.
#[inline]
unsafe fn plan_sync_parts(
    slot: usize,
    ready: u8,
    queued: &[u64; MAX_LANES],
    fb_base: u64,
    len: u64,
    order: &mut [u8; MAX_LANES],
    ranges: &mut [(u64, u64); MAX_LANES],
) -> usize {
    let n = plan::plan_sync_scrub(
        nv_rs_vram_scrub_sync_split(),
        ready,
        queued,
        fb_base,
        len,
        plan::SCRUB_SYNC_MIN_PART_BYTES,
        order,
        ranges,
    );
    if n != 0 && nv_rs_vram_scrub_stats() {
        let mut ahead = 0u64;
        let mut i = 0usize;
        while i < n {
            ahead = ahead.max(queued[usize::from(order[i]) % MAX_LANES]);
            i += 1;
        }
        let st = &mut scrubber(slot).sync_stats;
        st[STAT_SYNC_SCRUBS] = st[STAT_SYNC_SCRUBS].saturating_add(1);
        st[STAT_SYNC_LANES] = st[STAT_SYNC_LANES].saturating_add(n as u64);
        st[STAT_SYNC_QUEUE_BYTES] = st[STAT_SYNC_QUEUE_BYTES].saturating_add(ahead);
        st[STAT_SYNC_QUEUE_MAX] = st[STAT_SYNC_QUEUE_MAX].max(ahead);
    }
    n
}

/// The slot of `gpu_id` when its scrubber is ready in the live session (under the lock).
#[inline(never)]
unsafe fn ready_slot(gpu_id: u32) -> Option<usize> {
    if gpu_id == 0 {
        return None;
    }
    let slot = slot_of(gpu_id)?;
    if READY_GPU[slot].load(Ordering::Acquire) != gpu_id {
        return None;
    }
    let s = scrubber(slot);
    // The rings, USERD and DMA handles belong to the session the client was built in. A later
    // session never uses them: its init_gpu resets the slot.
    if s.state != State::Ready || crate::gsp_bringup::session_generation(gpu_id) != Some(s.session)
    {
        READY_GPU[slot].store(0, Ordering::Release);
        return None;
    }
    Some(slot)
}

/// Zeroes `[fb_base, fb_base + len)` of `gpu_id`'s VRAM with the CE scrubber and waits for it.
/// The range is split into contiguous parts over the ready lanes (idle lanes first, then the
/// fewest queued bytes, lowest lane first; a lane busy with background rounds joins only for a
/// part longer than its queue, `plan::sync_lane_order`), or with `vram_scrub_sync_split=1`
/// water-filled over them by the bytes each still has queued (`plan::plan_water_fill`), each
/// part zeroed in rounds of up to 64 launches of the lane's verified size (256 MiB once phase B
/// passed).
///
/// [`ScrubResult::Refused`] when the scrubber is not available in the live session or the
/// range is not 4 KiB aligned or not inside [`crate::rmapi_node::ce_scrub_fb_bounds`]: nothing
/// was written. When a lane does not confirm completion (timeout, RC, session gone) it fails
/// ([`fail_lane`]): [`ScrubResult::Failed`] once GSP-RM confirmed the free of every failed
/// lane's channel, [`ScrubResult::Unconfirmed`] when it did not (the copy engine may still
/// write the range later). An RC that hit a lane before this call fails only that lane. An
/// empty range on an available scrubber is [`ScrubResult::Done`].
///
/// # Safety
/// Process context; the caller holds `nv_rs_rmapi_lock` and neither the GSP RPC mutex nor a
/// spinlock (the wait sleeps and the doorbell takes the RPC mutex). The caller owns the range:
/// VRAM it is handing out, releasing or cleaning up (an extent of the CPU-RM VRAM allocator, or
/// free space of it) that no BAR1 or GPU mapping, pin or running work reaches any more. This
/// function checks only the 4 KiB alignment and the scrub bounds; the physical-mode write
/// bypasses the MMU and zeroes whatever lies in the range.
pub unsafe fn memset_zero_result(gpu_id: u32, fb_base: u64, len: u64) -> ScrubResult {
    if gpu_id == 0 {
        return ScrubResult::Refused;
    }
    nv_rs_rmapi_node_assert_held();
    let Some(slot) = ready_slot(gpu_id) else {
        return ScrubResult::Refused;
    };
    // An RC seen before this scrub fails only that lane: its queued rounds belong to their
    // owners (the background scrubber resolves them), and this range was not touched.
    let mut k = 0usize;
    while k < MAX_LANES {
        if READY_MASK[slot].load(Ordering::Acquire) & (1u32 << k) != 0
            && RC_HIT[slot][k].load(Ordering::Acquire) != 0
        {
            fail_lane(slot, gpu_id, k, LaneFail::Rc);
        }
        k += 1;
    }
    let ready = READY_MASK[slot].load(Ordering::Acquire) as u8;
    if ready == 0 || scrubber(slot).state != State::Ready {
        return ScrubResult::Refused;
    }
    if len == 0 {
        return ScrubResult::Done;
    }
    if !range_ok(gpu_id, fb_base, len) {
        return ScrubResult::Refused;
    }
    let mut queued = [0u64; MAX_LANES];
    let mut k = 0usize;
    while k < MAX_LANES {
        if ready & (1u8 << k) != 0 {
            poll_lane(slot, k);
            queued[k] = scrubber(slot).lanes[k].ring.queued_bytes();
        }
        k += 1;
    }
    let mut order = [0u8; MAX_LANES];
    let mut ranges = [(0u64, 0u64); MAX_LANES];
    let n = plan_sync_parts(slot, ready, &queued, fb_base, len, &mut order, &mut ranges);
    if n == 0 {
        return ScrubResult::Refused;
    }
    let parts = &mut *ptr::addr_of_mut!(SYNC_PARTS);
    let mut i = 0usize;
    while i < n {
        parts[i] = SyncPart {
            lane: order[i],
            state: PART_RUNNING,
            next: ranges[i].0,
            end: ranges[i].0 + ranges[i].1,
            ticket: 0,
        };
        i += 1;
    }
    run_parts(slot, gpu_id, n, SCRUB_SPIN_NS)
}

/// [`memset_zero_result`] as a flag: `true` only for [`ScrubResult::Done`]. `false` does not
/// tell whether the copy engine may still write the range; a caller that hands the range to
/// anyone after a `false` uses [`memset_zero_result`] instead and keeps the range from everyone
/// on [`ScrubResult::Unconfirmed`].
///
/// # Safety
/// As for [`memset_zero_result`].
#[allow(dead_code)] // Kernel callers use memset_zero_result.
pub unsafe fn memset_zero(gpu_id: u32, fb_base: u64, len: u64) -> bool {
    memset_zero_result(gpu_id, fb_base, len) == ScrubResult::Done
}

/// Ticket the next round of lane `lane` of `gpu_id` gets, when the lane is ready in the live
/// session (a background round tags its claim with it before [`submit_ranges`]).
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
pub unsafe fn next_ticket(gpu_id: u32, lane: usize) -> Option<u64> {
    let slot = ready_slot(gpu_id)?;
    let s = scrubber(slot);
    if lane >= MAX_LANES || s.lanes[lane].state != LaneState::Ready {
        return None;
    }
    Some(s.lanes[lane].ring.last + 1)
}

/// Submits one round over `ranges` (at most [`plan::SCRUB_BG_ROUND_RANGES`] 4 KiB-aligned
/// ranges inside the scrub bounds) on lane `lane` of `gpu_id` with launches of at most
/// `max_launch` bytes (capped at the lane's verified size), without waiting. Returns the
/// round's ticket ([`next_ticket`] before the call). Never blocks; takes the GSP RPC mutex for
/// the doorbell.
///
/// # Safety
/// As for [`memset_zero_result`]; the caller owns the ranges (free memory it claimed).
pub unsafe fn submit_ranges(
    gpu_id: u32,
    lane: usize,
    ranges: &[(u64, u64)],
    max_launch: u64,
) -> Result<u64, SubmitError> {
    nv_rs_rmapi_node_assert_held();
    let Some(slot) = ready_slot(gpu_id) else {
        return Err(SubmitError::Refused);
    };
    if lane >= MAX_LANES
        || scrubber(slot).lanes[lane].state != LaneState::Ready
        || ranges.is_empty()
        || ranges.len() > plan::SCRUB_BG_ROUND_RANGES
    {
        return Err(SubmitError::Refused);
    }
    let max = max_launch.min(scrubber(slot).lanes[lane].max_launch);
    submit_lane(slot, gpu_id, lane, ranges, max)
}

/// Retires what the lanes of `gpu_id` completed, checks them (an RC or a round that timed out,
/// [`check_lane`], fails a lane, the end of the session the GPU) and describes them in `out`,
/// for the session generation `gen` only: a scrubber built in another session reports
/// nothing. Returns the mask of ready lanes.
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
pub unsafe fn lane_progress(gpu_id: u32, gen: u64, out: &mut [LaneView; MAX_LANES]) -> u8 {
    let mut k = 0usize;
    while k < MAX_LANES {
        out[k] = LaneView::default();
        k += 1;
    }
    if gpu_id == 0 {
        return 0;
    }
    let Some(slot) = slot_of(gpu_id) else {
        return 0;
    };
    if scrubber(slot).session != gen || gen == 0 {
        return 0;
    }
    let now = now_ns();
    let mut ready = 0u8;
    let mut k = 0usize;
    while k < scrubber(slot).n_lanes {
        poll_lane(slot, k);
        if scrubber(slot).lanes[k].state == LaneState::Ready {
            check_lane(slot, gpu_id, k, now);
        }
        let l = &scrubber(slot).lanes[k];
        out[k] = LaneView {
            ready: l.state == LaneState::Ready,
            failed: l.state == LaneState::Failed,
            confirmed: l.confirmed,
            done: l.ring.done,
            queued: l.ring.queued_bytes(),
            max_launch: l.max_launch,
            rate: if l.rate != 0 {
                l.rate
            } else {
                DEFAULT_RATE_BYTES_PER_US
            },
        };
        if out[k].ready {
            ready |= 1u8 << k;
        }
        k += 1;
    }
    ready
}

/// Waits until round `ticket` of lane `lane` of `gpu_id` completed or the lane failed (bounded
/// by the lane watchdog, [`check_lane`]). Returns whether it completed.
///
/// # Safety
/// As for [`memset_zero_result`].
pub unsafe fn wait_ticket(gpu_id: u32, lane: usize, ticket: u64) -> bool {
    nv_rs_rmapi_node_assert_held();
    let Some(slot) = slot_of(gpu_id) else {
        return false;
    };
    if lane >= MAX_LANES {
        return false;
    }
    if scrubber(slot).lanes[lane].ring.done >= ticket {
        return true;
    }
    wait_lane(slot, gpu_id, lane, ticket, SCRUB_SPIN_NS)
}

/// Lane failures of `gpu_id`'s scrubber in its latest session (for the session report).
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
pub unsafe fn lane_failures(gpu_id: u32) -> u32 {
    slot_of(gpu_id).map_or(0, |slot| scrubber(slot).lane_failures)
}

/// With `vram_scrub_stats`: whether DIRTY memory of `gpu_id` waits for zeroing now, as the
/// background scrubber sees it (`vram_scrub_bg.rs` `fb_bg_note_dirty`), for the
/// idle-while-DIRTY time of its ready lanes (`plan::LaneUse`). Nothing without the parameter
/// or a ready scrubber.
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
pub unsafe fn note_dirty(gpu_id: u32, dirty: bool) {
    if gpu_id == 0 || !nv_rs_vram_scrub_stats() {
        return;
    }
    let Some(slot) = slot_of(gpu_id) else {
        return;
    };
    let s = scrubber(slot);
    if s.state != State::Ready || s.dirty == dirty {
        return;
    }
    s.dirty = dirty;
    let now = now_ns();
    let mut k = 0usize;
    while k < s.n_lanes {
        if s.lanes[k].state == LaneState::Ready {
            s.lanes[k].usage.set_dirty(now, dirty);
        }
        k += 1;
    }
}

/// The `vram_scrub_stats` counters of `gpu_id`'s scrubber since the previous call for it (or
/// since its session set the scrubber up), into the first [`SESSION_STATS`] words of `out`
/// (nothing when `out` is shorter or the GPU has no scrubber): synchronous scrubs, the lanes they
/// used (summed), the most bytes queued ahead of each on one of its lanes (summed, then the
/// largest), then per lane its busy nanoseconds, then per lane its nanoseconds idle while DIRTY
/// memory waited (`plan::LaneUse::take`, open spans up to now). The counters then start over, so
/// a session report never repeats what an earlier one printed, also when a session ends without
/// setting the scrubber up (`init_gpu` returned early) or a boot over a live session reported it
/// before its end.
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
pub unsafe fn take_session_stats(gpu_id: u32, out: &mut [u64]) {
    if gpu_id == 0 || out.len() < SESSION_STATS {
        return;
    }
    let Some(slot) = slot_of(gpu_id) else {
        return;
    };
    let s = scrubber(slot);
    let mut w = 0usize;
    while w < STAT_SYNC_WORDS {
        out[w] = s.sync_stats[w];
        s.sync_stats[w] = core::hint::black_box(0);
        w += 1;
    }
    let now = now_ns();
    let mut k = 0usize;
    while k < MAX_LANES {
        let (busy, idle_dirty) = s.lanes[k].usage.take(now);
        out[STAT_SYNC_WORDS + k] = busy;
        out[STAT_SYNC_WORDS + MAX_LANES + k] = idle_dirty;
        k += 1;
    }
}

/// Counts self-test words that are wrong in `[off, off + len)` of the BAR1 window `io`, keeping
/// the first mismatch seen over all calls, its offset reported as `report_base + offset`.
#[inline(never)]
unsafe fn count_wrong(
    io: *mut c_void,
    report_base: u64,
    off: u64,
    len: u64,
    seed: u64,
    expect_zero: bool,
    first: &mut (u64, u64),
) -> u64 {
    let mut first_off = 0u64;
    let mut first_val = 0u64;
    let bad = nv_rs_ce_scrub_io_check(
        io,
        off,
        len,
        seed,
        expect_zero,
        &mut first_off,
        &mut first_val,
    );
    if bad != 0 && first.0 == u64::MAX {
        *first = (report_base.wrapping_add(first_off), first_val);
    }
    bad
}

/// Self-test pattern seed of lane `k`'s chunk at `chunk`.
#[inline]
fn chunk_seed(chunk: u64, k: usize) -> u64 {
    SELFTEST_SEED ^ chunk ^ (k as u64)
}

/// Self-test pattern seed of the phase B window at FB offset `at`.
#[inline]
fn window_seed(at: u64) -> u64 {
    SELFTEST_SEED ^ at
}

/// Self-test scratch (guarded by `nv_rs_rmapi_lock`): VRAM the self-test took from the FB
/// allocator, returned once the outcome is known, and the BAR1 windows mapped meanwhile.
struct SelfTest {
    bar1_phys: u64,
    bar1_size: u64,
    /// Phase A chunk of each lane (0 none) and its BAR1 mapping.
    chunk: [u64; MAX_LANES],
    io: [*mut c_void; MAX_LANES],
    ticket: [u64; MAX_LANES],
    /// Phase B chunk (0 none), its body size, and its BAR1 windows per lane.
    large: u64,
    large_body: u64,
    large_io: [[*mut c_void; plan::SELFTEST_LARGE_WINDOWS]; MAX_LANES],
    /// Phase B: the lanes it tests and when each one's launch completed.
    large_mask: u8,
    large_done_ns: [u64; MAX_LANES],
    /// Lane whose phase A chunk was read back whole in this session, plus one (0: none).
    full_lane: u8,
}

static mut SELFTEST: SelfTest = SelfTest {
    bar1_phys: 0,
    bar1_size: 0,
    chunk: [0; MAX_LANES],
    io: [ptr::null_mut(); MAX_LANES],
    ticket: [0; MAX_LANES],
    large: 0,
    large_body: 0,
    large_io: [[ptr::null_mut(); plan::SELFTEST_LARGE_WINDOWS]; MAX_LANES],
    large_mask: 0,
    large_done_ns: [0; MAX_LANES],
    full_lane: 0,
};

#[inline]
unsafe fn selftest() -> &'static mut SelfTest {
    &mut *ptr::addr_of_mut!(SELFTEST)
}

/// Lanes of `slot` that run (built, not failed), as a mask.
#[inline(never)]
unsafe fn running_mask(slot: usize) -> u8 {
    let s = scrubber(slot);
    let mut m = 0u8;
    let mut k = 0usize;
    while k < s.n_lanes {
        if lane_running(s, k) {
            m |= 1u8 << k;
        }
        k += 1;
    }
    m
}

/// Phase A, step 1: takes a 2 MiB chunk for every running lane of `slot`, maps it through
/// BAR1 and fills it with the lane's pattern. A lane whose chunk cannot be had or mapped is
/// dropped (it never ran); a pattern that did not land through BAR1 fails the GPU.
#[inline(never)]
unsafe fn phase_a_prepare(slot: usize, gpu_id: u32) -> bool {
    let t = selftest();
    let mut k = 0usize;
    while k < MAX_LANES {
        if running_mask(slot) & (1u8 << k) == 0 {
            k += 1;
            continue;
        }
        let Some(chunk) = crate::rmapi_node::chan_pool_fb_alloc(
            gpu_id,
            plan::SELFTEST_CHUNK_BYTES,
            plan::SELFTEST_ALIGN,
        ) else {
            drop_lane(
                slot,
                gpu_id,
                k,
                setup_err(
                    step::SELFTEST_ALLOC,
                    status::NO_MEMORY,
                    plan::SELFTEST_CHUNK_BYTES,
                ),
            );
            k += 1;
            continue;
        };
        t.chunk[k] = chunk;
        let in_bounds = crate::rmapi_node::ce_scrub_fb_bounds(gpu_id).is_some_and(|(lo, hi)| {
            plan::scrub_extent_ok(chunk, plan::SELFTEST_CHUNK_BYTES, lo, hi)
        });
        let in_bar1 = chunk
            .checked_add(plan::SELFTEST_CHUNK_BYTES)
            .is_some_and(|end| end <= t.bar1_size);
        if in_bounds && in_bar1 {
            t.io[k] = nv_rs_chan_vram_ioremap(t.bar1_phys + chunk, plan::SELFTEST_CHUNK_BYTES);
        }
        if t.io[k].is_null() {
            drop_lane(
                slot,
                gpu_id,
                k,
                setup_err(step::SELFTEST_MAP, status::INVALID_STATE, chunk),
            );
            k += 1;
            continue;
        }
        // Pattern through BAR1; it must have landed around both edges of the body first.
        let seed = chunk_seed(chunk, k);
        nv_rs_ce_scrub_io_fill(t.io[k], plan::SELFTEST_CHUNK_BYTES, seed);
        let (body, body_len) = plan::selftest_body(chunk);
        let body_off = body - chunk;
        let mut first = (u64::MAX, 0u64);
        let pre = count_wrong(t.io[k], 0, body_off - 0x1000, 0x2000, seed, false, &mut first)
            + count_wrong(
                t.io[k],
                0,
                body_off + body_len - 0x1000,
                0x2000,
                seed,
                false,
                &mut first,
            );
        if pre != 0 {
            fail_gpu(slot, gpu_id, LOG_BAR1_PATTERN, pre, first.0, first.1, 0);
            return false;
        }
        k += 1;
    }
    true
}

/// Submits `ranges_of(chunk)` on every running lane with a phase A chunk (launches of
/// [`plan::SELFTEST_LAUNCH_BYTES`]) back to back, then waits for all of them. A lane whose
/// round did not complete has failed ([`fail_lane`]).
#[inline(never)]
unsafe fn phase_a_round(slot: usize, gpu_id: u32, whole: bool) {
    let t = selftest();
    let mut k = 0usize;
    while k < MAX_LANES {
        t.ticket[k] = 0;
        if t.chunk[k] != 0 && running_mask(slot) & (1u8 << k) != 0 {
            let (base, len) = if whole {
                (t.chunk[k], plan::SELFTEST_CHUNK_BYTES)
            } else {
                plan::selftest_body(t.chunk[k])
            };
            match submit_lane(slot, gpu_id, k, &[(base, len)], plan::SELFTEST_LAUNCH_BYTES) {
                Ok(ticket) => t.ticket[k] = ticket,
                Err(SubmitError::Refused) => fail_lane(slot, gpu_id, k, LaneFail::SelfTest),
                Err(SubmitError::Failed) => {}
            }
        }
        k += 1;
    }
    let mut k = 0usize;
    while k < MAX_LANES {
        if t.ticket[k] != 0 {
            wait_lane(slot, gpu_id, k, t.ticket[k], SELFTEST_SPIN_NS);
        }
        k += 1;
    }
}

/// Phase A readback of lane `k` after its body round: the whole chunk when `full` (body zero,
/// both guard bands unchanged), else the sampled windows (`plan::selftest_sample_window`).
/// Returns `(body words wrong, guard words wrong, first mismatch)`.
#[inline(never)]
unsafe fn phase_a_check_body(k: usize, full: bool) -> (u64, u64, (u64, u64)) {
    let t = selftest();
    let chunk = t.chunk[k];
    let io = t.io[k];
    let seed = chunk_seed(chunk, k);
    let (body, body_len) = plan::selftest_body(chunk);
    let body_off = body - chunk;
    let mut first = (u64::MAX, 0u64);
    if full {
        let guard_bad = count_wrong(io, 0, 0, plan::SELFTEST_GUARD_BYTES, seed, false, &mut first)
            + count_wrong(
                io,
                0,
                body_off + body_len,
                plan::SELFTEST_GUARD_BYTES,
                seed,
                false,
                &mut first,
            );
        let body_bad = count_wrong(io, 0, body_off, body_len, seed, true, &mut first);
        return (body_bad, guard_bad, first);
    }
    let (mut body_bad, mut guard_bad) = (0u64, 0u64);
    let mut w = 0usize;
    while w < plan::SELFTEST_SAMPLE_WINDOWS {
        if let Some(win) = plan::selftest_sample_window(w) {
            let bad = count_wrong(io, 0, win.offset, win.len, seed, win.zero, &mut first);
            if win.zero {
                body_bad += bad;
            } else {
                guard_bad += bad;
            }
        }
        w += 1;
    }
    (body_bad, guard_bad, first)
}

/// Phase A readback of lane `k` after the whole-chunk round: 4 KiB windows at both chunk ends
/// and around both former guard-band edges must read zero. Returns the words left and the
/// first one.
#[inline(never)]
unsafe fn phase_a_check_whole(k: usize) -> (u64, (u64, u64)) {
    let t = selftest();
    let chunk = t.chunk[k];
    let seed = chunk_seed(chunk, k);
    let (body, body_len) = plan::selftest_body(chunk);
    let body_off = body - chunk;
    let windows = [
        0,
        body_off - 0x1000,
        body_off,
        body_off + body_len - 0x1000,
        body_off + body_len,
        plan::SELFTEST_CHUNK_BYTES - 0x1000,
    ];
    let mut first = (u64::MAX, 0u64);
    let mut left = 0u64;
    let mut w = 0usize;
    while w < windows.len() {
        left += count_wrong(t.io[k], 0, windows[w], 0x1000, seed, true, &mut first);
        w += 1;
    }
    (left, first)
}

/// Logs a wrong self-test readback of lane `k` and fails the lane.
#[inline(never)]
unsafe fn selftest_wrong(slot: usize, gpu_id: u32, k: usize, what: u64, a: u64, b: u64, first: (u64, u64)) {
    let ce = scrubber(slot).lanes[k].ce;
    nv_rs_ce_scrub_log(
        LOG_LANE_SELFTEST,
        gpu_id,
        (what << 48) | ((k as u64) << 32) | u64::from(ce),
        (a.min(0xffff_ffff) << 32) | b.min(0xffff_ffff),
        first.0,
        first.1,
    );
    fail_lane(slot, gpu_id, k, LaneFail::SelfTest);
}

/// Phase A on every lane of `slot` at once (every session): the body round, its readback (the
/// first lane reads its whole chunk in the first session of a module load, every other check
/// samples), the whole-chunk round and its edge windows. A lane that passes may use launches
/// of [`plan::SELFTEST_LAUNCH_BYTES`]. Returns `false` when the GPU failed.
#[inline(never)]
unsafe fn phase_a(slot: usize, gpu_id: u32) -> bool {
    if !phase_a_prepare(slot, gpu_id) {
        return false;
    }
    phase_a_round(slot, gpu_id, false);
    let full = !scrubber(slot).full_readback_done;
    let mut first_lane = true;
    selftest().full_lane = 0;
    let mut k = 0usize;
    while k < MAX_LANES {
        if selftest().chunk[k] != 0 && running_mask(slot) & (1u8 << k) != 0 {
            let (body_bad, guard_bad, first) = phase_a_check_body(k, full && first_lane);
            if full && first_lane {
                scrubber(slot).full_readback_done = true;
                selftest().full_lane = (k + 1) as u8;
            }
            first_lane = false;
            if body_bad != 0 || guard_bad != 0 {
                selftest_wrong(slot, gpu_id, k, kind::BODY, body_bad, guard_bad, first);
            }
        }
        k += 1;
    }
    if scrubber(slot).state == State::Failed {
        return false;
    }
    // Hand the chunks back clean (the guard bands hold the pattern). This second round of
    // eight launches moves every ring and payload on.
    phase_a_round(slot, gpu_id, true);
    let mut k = 0usize;
    while k < MAX_LANES {
        if selftest().chunk[k] != 0 && running_mask(slot) & (1u8 << k) != 0 {
            let (left, first) = phase_a_check_whole(k);
            if left != 0 {
                selftest_wrong(slot, gpu_id, k, kind::SECOND, left, 0, first);
            } else {
                // Launches of the size this test verified are usable from here on.
                scrubber(slot).lanes[k].max_launch = plan::SELFTEST_LAUNCH_BYTES;
            }
        }
        k += 1;
    }
    scrubber(slot).state != State::Failed
}

/// Unmaps every phase B window that is mapped.
#[inline(never)]
unsafe fn unmap_large_windows() {
    let t = selftest();
    let mut k = 0usize;
    while k < MAX_LANES {
        let mut w = 0usize;
        while w < plan::SELFTEST_LARGE_WINDOWS {
            if !t.large_io[k][w].is_null() {
                nv_rs_chan_vram_iounmap(t.large_io[k][w]);
                t.large_io[k][w] = ptr::null_mut();
            }
            w += 1;
        }
        k += 1;
    }
}

/// FB offset of window `w` of phase B body `j` (lane `j`-th of the test).
#[inline]
unsafe fn large_window_at(j: usize, w: usize) -> Option<u64> {
    let t = selftest();
    let win = plan::selftest_large_window_for(w, t.large_body)?;
    let body = plan::selftest_large_body_at(t.large, j, t.large_body);
    Some(body - plan::SELFTEST_LARGE_GUARD_BYTES + win.offset)
}

/// Fills the windows of phase B body `j` (lane `k`) with their pattern and checks that it
/// landed. Returns the words wrong.
#[inline(never)]
unsafe fn large_fill(k: usize, j: usize) -> u64 {
    let t = selftest();
    let span = 2 * plan::SELFTEST_WINDOW_BYTES;
    let mut first = (u64::MAX, 0u64);
    let mut bad = 0u64;
    let mut w = 0usize;
    while w < plan::SELFTEST_LARGE_WINDOWS {
        if let Some(at) = large_window_at(j, w) {
            nv_rs_ce_scrub_io_fill(t.large_io[k][w], span, window_seed(at));
            bad += count_wrong(t.large_io[k][w], at, 0, span, window_seed(at), false, &mut first);
        }
        w += 1;
    }
    bad
}

/// Checks the windows of phase B body `j` (lane `k`) after its launch: the halves inside the
/// body read zero, the halves in a guard still hold the pattern. Returns `(body words wrong,
/// guard words wrong, first mismatch)`.
#[inline(never)]
unsafe fn large_check(k: usize, j: usize) -> (u64, u64, (u64, u64)) {
    let t = selftest();
    let half = plan::SELFTEST_WINDOW_BYTES;
    let mut first = (u64::MAX, 0u64);
    let (mut body_bad, mut guard_bad) = (0u64, 0u64);
    let mut w = 0usize;
    while w < plan::SELFTEST_LARGE_WINDOWS {
        if let (Some(win), Some(at)) = (
            plan::selftest_large_window_for(w, t.large_body),
            large_window_at(j, w),
        ) {
            let seed = window_seed(at);
            let low = count_wrong(t.large_io[k][w], at, 0, half, seed, win.low_zero, &mut first);
            let high = count_wrong(t.large_io[k][w], at, half, half, seed, win.high_zero, &mut first);
            if win.low_zero {
                body_bad += low;
            } else {
                guard_bad += low;
            }
            if win.high_zero {
                body_bad += high;
            } else {
                guard_bad += high;
            }
        }
        w += 1;
    }
    (body_bad, guard_bad, first)
}

/// Phase B, step 1: the chunk for the lanes in `t.large_mask` (256 MiB bodies, else 64 MiB),
/// inside the scrub bounds and BAR1, with every window mapped and filled. Returns the reason it
/// cannot run (`skip::*`), 0 when it can.
#[inline(never)]
unsafe fn phase_b_prepare(slot: usize, gpu_id: u32) -> u64 {
    let t = selftest();
    let lanes = t.large_mask.count_ones() as usize;
    let mut body = plan::SELFTEST_LARGE_BODY_BYTES;
    let mut chunk = None;
    while chunk.is_none() {
        chunk = crate::rmapi_node::chan_pool_fb_alloc(
            gpu_id,
            plan::selftest_large_chunk_bytes(lanes, body),
            plan::SELFTEST_ALIGN,
        );
        if chunk.is_none() {
            if body == plan::SELFTEST_LARGE_FALLBACK_BODY_BYTES {
                return skip::NO_VRAM;
            }
            body = plan::SELFTEST_LARGE_FALLBACK_BODY_BYTES;
        }
    }
    let chunk = chunk.unwrap_or(0);
    let bytes = plan::selftest_large_chunk_bytes(lanes, body);
    t.large = chunk;
    t.large_body = body;
    let in_bounds = crate::rmapi_node::ce_scrub_fb_bounds(gpu_id)
        .is_some_and(|(lo, hi)| plan::scrub_extent_ok(chunk, bytes, lo, hi));
    let in_bar1 = chunk.checked_add(bytes).is_some_and(|end| end <= t.bar1_size);
    if !in_bounds || !in_bar1 {
        return skip::OUTSIDE;
    }
    let mut j = 0usize;
    let mut k = 0usize;
    while k < MAX_LANES {
        if t.large_mask & (1u8 << k) != 0 {
            let mut w = 0usize;
            while w < plan::SELFTEST_LARGE_WINDOWS {
                let Some(at) = large_window_at(j, w) else {
                    return skip::NO_MAP;
                };
                t.large_io[k][w] =
                    nv_rs_chan_vram_ioremap(t.bar1_phys + at, 2 * plan::SELFTEST_WINDOW_BYTES);
                if t.large_io[k][w].is_null() {
                    return skip::NO_MAP;
                }
                w += 1;
            }
            let pre = large_fill(k, j);
            if pre != 0 {
                fail_gpu(slot, gpu_id, LOG_BAR1_PATTERN, pre, chunk, 0, 0);
                return skip::NO_MAP;
            }
            j += 1;
        }
        k += 1;
    }
    0
}

/// Phase B, step 2: one launch per lane in `t.large_mask` on its body, back to back after
/// `t0`; waits for all of them (busy, so the completion times are exact), recording when each
/// one's semaphore was seen. Returns the time the last one completed.
#[inline(never)]
unsafe fn phase_b_run(slot: usize, gpu_id: u32, mask: u8, t0: u64) -> u64 {
    let t = selftest();
    let body = t.large_body;
    let mut j = 0usize;
    let mut k = 0usize;
    while k < MAX_LANES {
        t.ticket[k] = 0;
        t.large_done_ns[k] = 0;
        if t.large_mask & (1u8 << k) != 0 {
            if mask & (1u8 << k) != 0 && running_mask(slot) & (1u8 << k) != 0 {
                let at = plan::selftest_large_body_at(t.large, j, body);
                match submit_lane(slot, gpu_id, k, &[(at, body)], body) {
                    Ok(ticket) => t.ticket[k] = ticket,
                    Err(SubmitError::Refused) => fail_lane(slot, gpu_id, k, LaneFail::SelfTest),
                    Err(SubmitError::Failed) => {}
                }
            }
            j += 1;
        }
        k += 1;
    }
    let mut last = t0;
    loop {
        let mut pending = false;
        let now = now_ns();
        let mut k = 0usize;
        while k < MAX_LANES {
            if t.ticket[k] != 0 && t.large_done_ns[k] == 0 {
                if poll_lane(slot, k) >= t.ticket[k] {
                    t.large_done_ns[k] = now;
                    last = last.max(now);
                } else if check_lane(slot, gpu_id, k, now) {
                    pending = true;
                }
            }
            k += 1;
        }
        if !pending {
            break;
        }
        if now.saturating_sub(t0) < TIMING_SPIN_NS {
            nv_rs_os_busy_us(1);
        } else {
            nv_rs_os_sleep_range_us(20, 50);
        }
    }
    last
}

/// Phase B (once per module load and copy engine) on the lanes of `slot` whose copy engine has
/// no verified launch size yet: every such lane zeroes its own body of one chunk with ONE
/// launch, all at once, timed and checked; then the first passing lane zeroes its body alone,
/// timed and checked again. Logs the solo and aggregate GB/s. Lanes on verified copy engines
/// take the launch size and rate recorded then. Returns `false` when the GPU failed.
#[inline(never)]
unsafe fn phase_b(slot: usize, gpu_id: u32) -> bool {
    let t = selftest();
    let s = scrubber(slot);
    t.large_mask = 0;
    let mut k = 0usize;
    while k < s.n_lanes {
        if lane_running(s, k) {
            let ce = s.lanes[k].ce as usize;
            if ce < MAX_CE && s.ce_launch[ce] != 0 {
                s.lanes[k].max_launch = s.ce_launch[ce];
                s.lanes[k].rate = s.ce_rate[ce];
            } else {
                t.large_mask |= 1u8 << k;
            }
        }
        k += 1;
    }
    if t.large_mask == 0 {
        return true;
    }
    let why = phase_b_prepare(slot, gpu_id);
    if scrubber(slot).state == State::Failed {
        return false;
    }
    if why != 0 {
        nv_rs_ce_scrub_log(
            LOG_LARGE_SKIPPED,
            gpu_id,
            why,
            plan::SELFTEST_LAUNCH_BYTES,
            u64::from(t.large_mask),
            0,
        );
        return true;
    }
    let body = t.large_body;
    // All lanes at once.
    let t0 = now_ns();
    let all_end = phase_b_run(slot, gpu_id, t.large_mask, t0);
    let mut passed = 0u8;
    let mut solo_lane = None;
    let mut j = 0usize;
    let mut k = 0usize;
    while k < MAX_LANES {
        if t.large_mask & (1u8 << k) != 0 {
            if t.large_done_ns[k] != 0 && running_mask(slot) & (1u8 << k) != 0 {
                let (body_bad, guard_bad, first) = large_check(k, j);
                if body_bad != 0 || guard_bad != 0 {
                    selftest_wrong(slot, gpu_id, k, kind::LARGE, body_bad, guard_bad, first);
                } else {
                    passed |= 1u8 << k;
                    if solo_lane.is_none() {
                        solo_lane = Some((k, j));
                    }
                }
            }
            j += 1;
        }
        k += 1;
    }
    if scrubber(slot).state == State::Failed {
        return false;
    }
    // Each passing lane's rate with every lane running: the basis of its ETAs.
    let mut rate = [0u64; MAX_LANES];
    let mut k = 0usize;
    while k < MAX_LANES {
        if passed & (1u8 << k) != 0 {
            let ns = t.large_done_ns[k].saturating_sub(t0).max(1);
            rate[k] = (body.saturating_mul(1000) / ns).max(1);
        }
        k += 1;
    }
    let Some((solo_k, solo_j)) = solo_lane else {
        return true;
    };
    // One lane alone, on a fresh pattern.
    let mut solo_ns = 0u64;
    if large_fill(solo_k, solo_j) == 0 {
        let t1 = now_ns();
        let end = phase_b_run(slot, gpu_id, 1u8 << solo_k, t1);
        if t.large_done_ns[solo_k] != 0 {
            let (body_bad, guard_bad, first) = large_check(solo_k, solo_j);
            if body_bad != 0 || guard_bad != 0 {
                selftest_wrong(slot, gpu_id, solo_k, kind::LARGE, body_bad, guard_bad, first);
                passed &= !(1u8 << solo_k);
            } else {
                solo_ns = end.saturating_sub(t1);
            }
        }
    }
    if scrubber(slot).state == State::Failed {
        return false;
    }
    let lanes = u64::from(t.large_mask.count_ones());
    let all_ns = all_end.saturating_sub(t0);
    let agg = plan::throughput_gbps_x100(lanes * body, all_ns);
    let solo = plan::throughput_gbps_x100(body, solo_ns);
    nv_rs_ce_scrub_log(
        LOG_BANDWIDTH,
        gpu_id,
        (lanes << 32) | (body >> 20),
        all_ns,
        solo_ns,
        (agg.min(0xffff_ffff) << 32) | solo.min(0xffff_ffff),
    );
    // The lanes that passed use launches of the body size; their concurrent rate is the ETA
    // basis. Both are kept for later sessions of this module load.
    let s = scrubber(slot);
    let mut k = 0usize;
    while k < MAX_LANES {
        if passed & (1u8 << k) != 0 && lane_running(s, k) {
            let ce = s.lanes[k].ce as usize;
            s.lanes[k].max_launch = body;
            s.lanes[k].rate = rate[k];
            if ce < MAX_CE {
                s.ce_launch[ce] = body;
                s.ce_rate[ce] = rate[k];
            }
        }
        k += 1;
    }
    true
}

/// Gives the self-test VRAM back to the FB allocator: a phase A chunk unless its lane failed
/// without GSP-RM confirming that its channel is gone, the phase B chunk unless any lane did
/// (the copy engine could still write it then: it stays allocated for the session). Unmaps every
/// window first.
#[inline(never)]
unsafe fn selftest_release(slot: usize, gpu_id: u32) {
    let t = selftest();
    let s = scrubber(slot);
    let mut any_unconfirmed = false;
    let mut k = 0usize;
    while k < MAX_LANES {
        if !t.io[k].is_null() {
            nv_rs_chan_vram_iounmap(t.io[k]);
            t.io[k] = ptr::null_mut();
        }
        let unconfirmed = s.lanes[k].state == LaneState::Failed && !s.lanes[k].confirmed;
        any_unconfirmed |= unconfirmed;
        if t.chunk[k] != 0 {
            if !unconfirmed {
                crate::rmapi_node::chan_pool_fb_free(gpu_id, t.chunk[k]);
            }
            t.chunk[k] = 0;
        }
        t.ticket[k] = 0;
        k += 1;
    }
    unmap_large_windows();
    if t.large != 0 {
        if !any_unconfirmed {
            crate::rmapi_node::chan_pool_fb_free(gpu_id, t.large);
        }
        t.large = 0;
    }
    t.large_body = 0;
    t.large_mask = 0;
}

/// Builds the CE scrubber of `gpu_id` for its current GSP session: the client, one lane per
/// copy engine `choose_lanes` picks, then the self-tests (phase A every session, phase B once
/// per module load and copy engine); only lanes that passed take scrubs, and only a GPU with
/// at least one makes [`available`] true. Called once per session from
/// `gsp_sync_static_info`, after the static info, FB allocator and runlist table are usable.
/// Every failure is logged and leaves the lane, or the GPU, unavailable (callers use BAR1).
/// Does nothing unless `vram_scrub_ce`, and nothing on a chip other than GA100 (logged once).
///
/// # Safety
/// Process context; the caller holds `nv_rs_rmapi_lock`.
pub unsafe fn init_gpu(gpu_id: u32) {
    if gpu_id == 0 || !nv_rs_vram_scrub_ce() {
        return;
    }
    nv_rs_rmapi_node_assert_held();
    let Some(session) = crate::gsp_bringup::session_generation(gpu_id) else {
        return;
    };
    let family = crate::gsp_bringup::session_family(gpu_id);
    let arch_family = crate::gsp_bringup::session_arch_family(gpu_id);
    let chip_impl = crate::gsp_bringup::session_chip_implementation(gpu_id);
    let gb202_enabled = nv_rs_vram_scrub_ce_gb202();
    let Some(profile) = family.and_then(|f| {
        plan::ScrubChipProfile::for_chip(f, arch_family, chip_impl, gb202_enabled)
    }) else {
        // GA100 by default, GB202 (impl 0x2) only with vram_scrub_ce_gb202=1; other chips keep BAR1.
        if !NOT_GA100_LOGGED.swap(true, Ordering::Relaxed) {
            let gb202_gated = family
                .is_some_and(|f| plan::ScrubChipProfile::is_gb202(f, arch_family, chip_impl))
                && !gb202_enabled;
            nv_rs_ce_scrub_log(
                LOG_NOT_GA100,
                gpu_id,
                family.map_or(0, |f| f as u64),
                u64::from(gb202_gated),
                0,
                0,
            );
        }
        return;
    };
    // Row 1: GB202 CE scrubber is validated against 580.178.04 headers only; fail closed under
    // gsp_abi=615 without claiming a slot or issuing any scrubber RPCs.
    if profile.use_blackwell_ce_caps && crate::rmapi_node::is_gsp_abi_615() {
        if !NOT_GA100_LOGGED.swap(true, Ordering::Relaxed) {
            nv_rs_ce_scrub_log(
                LOG_NOT_GA100,
                gpu_id,
                family.map_or(0, |f| f as u64),
                2,
                0,
                0,
            );
        }
        return;
    }
    let Some(slot) = claim_slot(gpu_id) else {
        return;
    };
    {
        let s = scrubber(slot);
        if s.session == session && s.state != State::Idle {
            // Attempted already, failed, or retired by a teardown of this (ending) session.
            return;
        }
        if s.tree_live && s.tree_kept && s.tree_session == session {
            // GSP-RM did not confirm the free of this session's earlier scrubber client, which
            // may still walk the kept page tree: no new channel until the session is gone.
            s.session = session;
            s.state = State::Failed;
            return;
        }
        // What the slot still holds belongs to an earlier session: its GSP-RM objects and DMA
        // went with that session's teardown, so only a kept page tree is left, and only after
        // a verified stop of GSP-RM (abandon_tree_of_unstopped_gpu).
        READY_GPU[slot].store(0, Ordering::Release);
        READY_MASK[slot].store(0, Ordering::Release);
        disarm_slot(slot);
        if s.tree_live {
            crate::uvm_node::destroy_scrub_page_tree(slot);
            s.tree_live = false;
            s.tree_kept = false;
        }
        s.clear_channel();
        s.profile = profile;
        s.session = session;
        s.state = State::Idle;
    }
    if crate::gsp_bringup::physical_bar1_session(gpu_id) != Some(session) {
        // Without physical-mode BAR1 (offset == FB address) the self-test cannot read the
        // chunks back, so no lane is ever trusted.
        fail_gpu(slot, gpu_id, LOG_SETUP_FAILED, step::NO_BAR1, 0, 0, 0);
        return;
    }
    let t = selftest();
    if nv_rs_rmapi_gpu_bar1(gpu_id, &mut t.bar1_phys, &mut t.bar1_size) != 0 {
        fail_gpu(slot, gpu_id, LOG_SETUP_FAILED, step::NO_BAR1, 1, 0, 0);
        return;
    }
    RC_GPU[slot].store(gpu_id, Ordering::Release);

    let n = match create_client(slot, gpu_id) {
        Ok(n) => n,
        Err(e) => {
            fail_gpu(
                slot,
                gpu_id,
                LOG_SETUP_FAILED,
                e.step,
                u64::from(e.status),
                e.detail,
                0,
            );
            return;
        }
    };
    let mut k = 0usize;
    while k < n {
        if let Err(e) = create_lane(slot, gpu_id, k) {
            drop_lane(slot, gpu_id, k, e);
        }
        k += 1;
    }
    if running_mask(slot) == 0 {
        fail_gpu(slot, gpu_id, LOG_SETUP_FAILED, step::NO_LANE, 0, n as u64, 0);
        return;
    }

    let t0 = now_ns();
    let ok = phase_a(slot, gpu_id) && phase_b(slot, gpu_id);
    let phase_a_ns = now_ns().saturating_sub(t0);
    if ok {
        let s = scrubber(slot);
        let full_lane = usize::from(selftest().full_lane);
        let mut mask = 0u32;
        let (mut ces, mut pces) = (0u64, 0u64);
        let mut k = 0usize;
        while k < s.n_lanes {
            if lane_running(s, k) && s.lanes[k].max_launch != 0 {
                let l = &mut s.lanes[k];
                l.state = LaneState::Ready;
                mask |= 1u32 << k;
                ces |= 1u64 << l.ce;
                pces |= u64::from(l.pce_mask);
                log_lane_ready(gpu_id, s, k, full_lane == k + 1);
            }
            k += 1;
        }
        if mask != 0 {
            s.state = State::Ready;
            READY_SESSION[slot].store(session, Ordering::Relaxed);
            READY_MASK[slot].store(mask, Ordering::Release);
            READY_GPU[slot].store(gpu_id, Ordering::Release);
            nv_rs_ce_scrub_log(
                LOG_READY,
                gpu_id,
                u64::from(mask.count_ones()),
                ces,
                (u64::from(full_lane != 0) << 32) | (pces & 0xffff_ffff),
                phase_a_ns,
            );
        } else {
            fail_gpu(slot, gpu_id, LOG_SETUP_FAILED, step::NO_LANE, 1, n as u64, 0);
        }
    }
    // The self-test VRAM: back to the allocator, unless a copy engine GSP-RM may still run
    // could write it.
    selftest_release(slot, gpu_id);
}

/// Frees the CE scrubber of `gpu_id` before its session goes away: waits (bounded) for every
/// lane's newest round, then frees the client and, once GSP-RM confirmed that, the DMA and page
/// tree. If the free fails (fatal session) the memory is left for the session teardown.
///
/// The slot is then retired for the live session rather than reset: [`init_gpu`] builds
/// nothing more in it. Every caller is about to end that session, and `boot_gsp_rm` drops
/// `nv_rs_rmapi_lock` before `install` replaces it, so an RM open in between must not build a
/// channel whose DMA `install` frees. A GPU with no slot yet gets one just to carry that mark.
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`, and the session, BAR1 and FB allocator of `gpu_id` are
/// still in place.
pub unsafe fn teardown_gpu(gpu_id: u32) {
    if gpu_id == 0 || !nv_rs_vram_scrub_ce() {
        return;
    }
    nv_rs_rmapi_node_assert_held();
    let live = crate::gsp_bringup::session_generation(gpu_id);
    let slot = match slot_of(gpu_id) {
        Some(i) => i,
        None if live.is_some() => match claim_slot(gpu_id) {
            Some(i) => i,
            None => return,
        },
        None => return,
    };
    READY_GPU[slot].store(0, Ordering::Release);
    if scrubber(slot).h_client != 0 && live == Some(scrubber(slot).session) {
        let deadline = now_ns().saturating_add(TEARDOWN_WAIT_NS);
        let mut k = 0usize;
        while k < scrubber(slot).n_lanes {
            let last = scrubber(slot).lanes[k].ring.last;
            while lane_running(scrubber(slot), k)
                && poll_lane(slot, k) < last
                && now_ns() < deadline
            {
                let now = now_ns();
                if !check_lane(slot, gpu_id, k, now) {
                    break;
                }
                nv_rs_os_sleep_range_us(20, 50);
            }
            k += 1;
        }
    }
    destroy_channel(slot, gpu_id);
    let s = scrubber(slot);
    match live {
        Some(g) => {
            s.session = g;
            s.state = State::Retired;
        }
        None => {
            // No live session to protect: release the slot unless it keeps a page tree.
            s.session = 0;
            s.state = State::Idle;
            if !s.tree_live {
                s.gpu_id = 0;
            }
        }
    }
}

/// [`teardown_gpu`] for callers holding no driver lock (`boot_gsp_rm` over a live session).
///
/// # Safety
/// As for [`teardown_gpu`], without `nv_rs_rmapi_lock` held.
pub unsafe fn teardown_gpu_unlocked(gpu_id: u32) {
    if !nv_rs_vram_scrub_ce() {
        return;
    }
    nv_rs_rmapi_node_lock();
    teardown_gpu(gpu_id);
    nv_rs_rmapi_node_unlock();
}

/// Tears down every CE scrubber (node exit, before the GSP-RM sessions go).
///
/// # Safety
/// No driver lock held.
pub unsafe fn teardown_all_unlocked() {
    if !nv_rs_vram_scrub_ce() {
        return;
    }
    nv_rs_rmapi_node_lock();
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        let gpu_id = scrubber(i).gpu_id;
        if gpu_id != 0 {
            teardown_gpu(gpu_id);
        }
        i += 1;
    }
    nv_rs_rmapi_node_unlock();
}

/// The GSP-RM teardown of `gpu_id` could not verify that GSP-RM stopped: it kept the session's
/// DMA set and retired the device (`gsp_bringup::teardown_gsp_rm`). A page tree the GPU's slot
/// still holds was kept because GSP-RM never confirmed the free of the scrubber client that
/// used it, so that channel may still walk it: give it up unfreed, as the DMA set is, instead of
/// letting a later claim of the slot ([`claim_slot`], [`stale_slot`], [`init_gpu`]) free it. Its
/// pages stay allocated for good.
///
/// # Safety
/// The caller holds `nv_rs_rmapi_lock`.
/// Lock-free union of `(pce_mask, ce_bitmask)` currently owned by CE scrubber lanes on `gpu_id`
/// so `ce_pt` selects a copy engine whose PCEs no scrubber lane uses (L3).
pub(crate) fn active_pce_and_ce_masks(gpu_id: u32) -> (u32, u32) {
    if gpu_id == 0 {
        return (0, 0);
    }
    let mut pce = 0u32;
    let mut ce = 0u32;
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        if SCRUB_ACTIVE_GPU[i].load(Ordering::Acquire) == gpu_id {
            pce |= SCRUB_ACTIVE_PCE_MASK[i].load(Ordering::Acquire);
            ce |= SCRUB_ACTIVE_CE_MASK[i].load(Ordering::Acquire);
        }
        i += 1;
    }
    (pce, ce)
}

#[cfg(test)]
pub(crate) fn test_set_active_masks(slot: usize, gpu_id: u32, pce_mask: u32, ce_mask: u32) {
    SCRUB_ACTIVE_PCE_MASK[slot].store(pce_mask, Ordering::SeqCst);
    SCRUB_ACTIVE_CE_MASK[slot].store(ce_mask, Ordering::SeqCst);
    SCRUB_ACTIVE_GPU[slot].store(gpu_id, Ordering::SeqCst);
}

pub unsafe fn abandon_tree_of_unstopped_gpu(gpu_id: u32) {
    if gpu_id == 0 || !nv_rs_vram_scrub_ce() {
        return;
    }
    nv_rs_rmapi_node_assert_held();
    let Some(slot) = slot_of(gpu_id) else {
        return;
    };
    let s = scrubber(slot);
    if s.tree_live {
        diag_step(
            gpu_id,
            step::TREE_ABANDONED,
            status::INVALID_STATE,
            s.tree_session,
            u64::from(s.tree_kept),
        );
        crate::uvm_node::abandon_scrub_page_tree(slot);
        s.tree_live = false;
        s.tree_kept = false;
        s.tree_session = 0;
    }
}

/// Whether lane `k` of `slot` has completed its last queued CE launch (CE semaphore reached
/// `ring.last`) and the host FIFO has reached that round (host semaphore reached `ring.last`).
/// Reads sysmem only (zero BAR0 access, zero GSP RPCs).
#[inline(never)]
unsafe fn lane_quiesced(slot: usize, k: usize) -> bool {
    let s = scrubber(slot);
    if !lane_running(s, k) {
        return true;
    }
    let last = s.lanes[k].ring.last;
    if last == 0 {
        return true;
    }
    if poll_lane(slot, k) < last {
        return false;
    }
    let host = ptr::read_volatile(lane_word(s, k, plan::SCRUB_HOST_SEMA_OFFSET).cast_const());
    if (host.wrapping_sub(last as u32) as i32) < 0 {
        return false;
    }
    nv_rs_ce_scrub_rmb();
    true
}

/// PCI `.shutdown` quiesce for `gpu_id` (Row 7): called from `rmapi_node.c`
/// `nv_rs_rmapi_node_gpu_shutdown` after `nv_rs_gsp_mark_shutdown` and after cancelling the
/// GPU's background scrub work item, BEFORE `pci_clear_master(pdev)`.
///
/// Disarms new CE scrubber submissions immediately, then polls for at most
/// `SHUTDOWN_QUIESCE_WAIT_NS` once holding `nv_rs_rmapi_lock` over sysmem CE and host semaphore
/// words only (zero BAR0 reads/writes, zero GSP RPCs, zero per-poll RPC mutex takes, zero
/// DMA/page-tree frees) until every active lane's in-flight round completes, the lane takes an
/// RC, or the poll deadline expires.
/// Returns the number of lanes that still had unquiesced work when the wait ended (`0` on a
/// clean quiesce or when the GPU had no active CE lanes).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ce_scrub_shutdown_gpu(gpu_id: u32) -> u32 {
    if gpu_id == 0 || !nv_rs_vram_scrub_ce() {
        return 0;
    }
    nv_rs_rmapi_node_assert_held();
    let Some(slot) = slot_of(gpu_id) else {
        return 0;
    };
    READY_GPU[slot].store(0, Ordering::Release);
    READY_MASK[slot].store(0, Ordering::Release);
    let mut pending = 0u32;
    let s = scrubber(slot);
    let own = s.h_client != 0
        && s.n_lanes > 0
        && !s.ring_cpu.is_null()
        && s.session != 0
        && crate::gsp_bringup::session_generation(gpu_id) == Some(s.session);
    if own {
        // A fatal session only means GSP-RM stopped answering RPCs; the copy engines may still
        // run the rounds queued before. Polling sysmem costs no RPC, and the deadline bounds a
        // wedged GPU, so a fatal session is waited for like any other (no RPC mutex per poll).
        let deadline = now_ns().saturating_add(SHUTDOWN_QUIESCE_WAIT_NS);
        let n_lanes = s.n_lanes;
        loop {
            let mut still_running = false;
            let mut k = 0usize;
            while k < n_lanes {
                if !lane_quiesced(slot, k) && RC_HIT[slot][k].load(Ordering::Acquire) == 0 {
                    still_running = true;
                }
                k += 1;
            }
            if !still_running || now_ns() >= deadline {
                break;
            }
            nv_rs_os_sleep_range_us(20, 50);
        }
        let mut k = 0usize;
        while k < n_lanes {
            if !lane_quiesced(slot, k) {
                pending += 1;
                let l = &mut scrubber(slot).lanes[k];
                if matches!(l.state, LaneState::Up | LaneState::Ready) {
                    l.state = LaneState::Failed;
                    l.confirmed = false;
                }
            }
            k += 1;
        }
    }
    disarm_slot(slot);
    scrubber(slot).state = State::Retired;
    pending
}

/// GSP-RM reported `RC_TRIGGERED` for `(chid, engine_type)` on `gpu_id`: if that is an armed
/// internal scrubber lane's channel, mark it so the next wait or scrub fails that lane and return
/// `true` so callers do not forward the internal RC to user-channel `rc_notify_targets` delivery
/// (Row 5: per-runlist ChIDs on GB202 can collide with user channels on other runlists). A
/// FAST_PATH record (`ROBUST_CHANNEL_FAST_PATH_ERROR`) is no RC of the channel it names: it only
/// asks CPU-RM to acknowledge, and stock returns before any RC handling (`kernel_gsp.c:606-611`),
/// so it fails no lane and returns `false`. Atomic operations only (IRQ context safe).
pub fn note_rc(gpu_id: u32, chid: u32, engine_type: u32, except_type: u32) -> bool {
    if gpu_id == 0
        || except_type == nv_rs_core::gpu::gsp_cuda_mem_580::ROBUST_CHANNEL_FAST_PATH_ERROR
    {
        return false;
    }
    let mut matched = false;
    let mut i = 0usize;
    while i < MAX_SCRUBBERS {
        if RC_GPU[i].load(Ordering::Acquire) == gpu_id {
            let mut k = 0usize;
            while k < MAX_LANES {
                if RC_ARMED[i][k].load(Ordering::Acquire) != 0
                    && RC_CHID[i][k].load(Ordering::Relaxed) == chid
                    && RC_ENGINE[i][k].load(Ordering::Relaxed) == engine_type
                {
                    RC_XID[i][k].store(except_type, Ordering::Relaxed);
                    RC_HIT[i][k].store(1, Ordering::Release);
                    matched = true;
                }
                k += 1;
            }
        }
        i += 1;
    }
    matched
}

#[cfg(test)]
pub(crate) fn test_arm_rc_mailbox(slot: usize, lane: usize, gpu_id: u32, chid: u32, engine_type: u32) {
    RC_HIT[slot][lane].store(0, Ordering::Relaxed);
    RC_XID[slot][lane].store(0, Ordering::Relaxed);
    RC_CHID[slot][lane].store(chid, Ordering::Relaxed);
    RC_ENGINE[slot][lane].store(engine_type, Ordering::Relaxed);
    RC_ARMED[slot][lane].store(1, Ordering::Release);
    RC_GPU[slot].store(gpu_id, Ordering::Release);
}

#[cfg(test)]
pub(crate) fn test_disarm_rc_mailbox(slot: usize) {
    unsafe { disarm_slot(slot) };
    let mut k = 0usize;
    while k < MAX_LANES {
        RC_HIT[slot][k].store(0, Ordering::Relaxed);
        RC_XID[slot][k].store(0, Ordering::Relaxed);
        k += 1;
    }
}

#[cfg(test)]
pub(crate) fn test_rc_hit(slot: usize, lane: usize) -> (u32, u32) {
    (
        RC_HIT[slot][lane].load(Ordering::Acquire),
        RC_XID[slot][lane].load(Ordering::Acquire),
    )
}

/// Host tests: arms the RC mailbox of lane 2 of the last scrubber slot for `(gpu_id, chid,
/// engine_type)` with no hit yet and the slot's other lanes disarmed, or disarms the slot
/// (`gpu_id == 0`), through [`test_disarm_rc_mailbox`] and [`test_arm_rc_mailbox`], the one
/// way host tests arm the RC mailboxes. Returns the lane's `(hit, exceptType)` before the
/// call. `tests::a_fast_path_rc_record_fails_no_lane` uses the same slot, and the RC mailboxes
/// are global, so callers hold `test_lock` as that test does.
#[cfg(test)]
pub(crate) fn test_arm_rc_lane(gpu_id: u32, chid: u32, engine_type: u32) -> (u32, u32) {
    let (slot, lane) = (MAX_SCRUBBERS - 1, 2usize);
    let before = test_rc_hit(slot, lane);
    test_disarm_rc_mailbox(slot);
    if gpu_id != 0 {
        test_arm_rc_mailbox(slot, lane, gpu_id, chid, engine_type);
    }
    before
}

/// A scrubber for host tests here and in `vram_scrub_bg.rs`: ready in session `session` for
/// `gpu_id` in scrubber slot `slot` (it must be free), lanes `0..lanes` ready with host memory
/// for their rings and USERD pages, a client, 64 MiB launches and the GA100 chip profile, and
/// published as `init_gpu` publishes it, so [`next_ticket`], [`submit_ranges`],
/// [`lane_progress`] and the internal paths take it. The profile picks the block and GPFIFO
/// encoding (N4), so a GB202 profile another test left in the slot must not carry over. A
/// submitted round rings its doorbell, which needs a live GA100 session of `session`
/// (`gsp_bringup::tests::test_install_fake_ga100_session`), on ranges inside the GPU's scrub
/// bounds (`rmapi_node::test_scrub_bounds`). Dropping it gives the slot back.
#[cfg(test)]
pub(crate) struct TestScrubber {
    slot: usize,
    _ring: Vec<u64>,
    _userd: Vec<u64>,
}

#[cfg(test)]
impl TestScrubber {
    pub(crate) unsafe fn new(slot: usize, gpu_id: u32, session: u64, lanes: usize) -> Self {
        assert!(slot < MAX_SCRUBBERS && (1..=MAX_LANES).contains(&lanes));
        assert_eq!(scrubber(slot).gpu_id, 0, "slot {slot} in use");
        let mut ring = vec![0u64; (plan::rings_bytes(MAX_LANES) / 8) as usize];
        let mut userd = vec![0u64; (MAX_LANES as u64 * plan::SCRUB_USERD_BYTES / 8) as usize];
        let s = scrubber(slot);
        s.clear_channel();
        s.profile = plan::ScrubChipProfile::ga100();
        s.gpu_id = gpu_id;
        s.session = session;
        s.state = State::Ready;
        s.h_client = plan::scrub_client_handle(slot as u32, 0);
        s.n_lanes = lanes;
        s.ring_cpu = ring.as_mut_ptr().cast::<u8>();
        s.userd_cpu = userd.as_mut_ptr().cast::<u8>();
        for (k, l) in s.lanes.iter_mut().enumerate().take(lanes) {
            l.state = LaneState::Ready;
            l.built = true;
            l.token = 0x1d + k as u32;
            l.max_launch = plan::SCRUB_BG_LAUNCH_BYTES;
        }
        READY_SESSION[slot].store(session, Ordering::Relaxed);
        READY_MASK[slot].store((1u32 << lanes) - 1, Ordering::Release);
        READY_GPU[slot].store(gpu_id, Ordering::Release);
        TestScrubber {
            slot,
            _ring: ring,
            _userd: userd,
        }
    }

    /// Every round queued on lane `k` so far completes: its CE semaphore reaches the lane's
    /// newest ticket, so the next poll retires them.
    pub(crate) unsafe fn complete(&self, k: usize) {
        let s = scrubber(self.slot);
        ptr::write_volatile(lane_word(s, k, plan::SCRUB_CE_SEMA_OFFSET), s.lanes[k].ring.last as u32);
    }

    /// DIRTY memory waits, as the scrubber last noted it ([`note_dirty`]).
    pub(crate) unsafe fn dirty(&self) -> bool {
        scrubber(self.slot).dirty
    }

    /// Lane `k`'s busy and idle-while-DIRTY nanoseconds up to `now`, open spans included
    /// (`plan::LaneUse::totals`).
    pub(crate) unsafe fn lane_use(&self, k: usize, now: u64) -> (u64, u64) {
        scrubber(self.slot).lanes[k].usage.totals(now)
    }
}

#[cfg(test)]
impl Drop for TestScrubber {
    fn drop(&mut self) {
        unsafe {
            READY_GPU[self.slot].store(0, Ordering::Release);
            READY_MASK[self.slot].store(0, Ordering::Release);
            READY_SESSION[self.slot].store(0, Ordering::Relaxed);
            disarm_slot(self.slot);
            let s = scrubber(self.slot);
            s.clear_channel();
            s.state = State::Idle;
            s.session = 0;
            s.gpu_id = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_cuda_mem_580::ROBUST_CHANNEL_FAST_PATH_ERROR;

    /// [`settled`], the `fb_carve_top_down` rule's view of the scrubber: not settled until
    /// `init_gpu` leaves `Idle` in the GPU's live session, ready only while a lane takes scrubs,
    /// down once it failed, lost its lanes or was retired; a slot of another session is not
    /// settled for this one.
    #[test]
    fn settled_follows_the_live_session_and_the_ready_lanes() {
        // A GPU id no other test uses: the scrubber slots and their atomics are global.
        const GPU: u32 = 0x00fe_7300;
        let (gs, pci) = crate::gsp_bringup::tests::test_install_fake_ga100_session(GPU, &[]);
        let live = crate::gsp_bringup::session_generation(GPU).expect("live session");
        unsafe {
            assert_eq!(settled(GPU), None, "no slot: init_gpu has not run");
            assert_eq!(settled(0), None);
            let slot = claim_slot(GPU).expect("slot");
            assert_eq!(settled(GPU), None, "a claimed slot belongs to no session yet");
            scrubber(slot).session = live;
            scrubber(slot).state = State::Idle;
            assert_eq!(settled(GPU), None, "init_gpu is still running");
            scrubber(slot).state = State::Failed;
            assert_eq!(settled(GPU), Some(false));
            scrubber(slot).state = State::Retired;
            assert_eq!(settled(GPU), Some(false));
            scrubber(slot).state = State::Ready;
            assert_eq!(settled(GPU), Some(false), "ready, but no lane published");
            RC_HIT[slot][0].store(0, Ordering::Relaxed);
            READY_SESSION[slot].store(live, Ordering::Relaxed);
            READY_MASK[slot].store(1, Ordering::Release);
            READY_GPU[slot].store(GPU, Ordering::Release);
            assert_eq!(settled(GPU), Some(true));
            RC_HIT[slot][0].store(1, Ordering::Relaxed);
            assert_eq!(settled(GPU), Some(false), "its only lane took an RC");
            RC_HIT[slot][0].store(0, Ordering::Relaxed);
            assert_eq!(settled(GPU), Some(true));
            scrubber(slot).session = live.wrapping_add(1);
            assert_eq!(settled(GPU), None, "a slot of another session");

            READY_GPU[slot].store(0, Ordering::Release);
            READY_MASK[slot].store(0, Ordering::Release);
            READY_SESSION[slot].store(0, Ordering::Relaxed);
            scrubber(slot).session = 0;
            scrubber(slot).state = State::Idle;
            scrubber(slot).gpu_id = 0;
        }
        crate::gsp_bringup::tests::test_retire_fake_ga100_session(gs, pci);
        assert_eq!(unsafe { settled(GPU) }, None);
    }

    /// A FAST_PATH record naming an armed lane's channel and engine fails no lane; an ordinary
    /// RC of the same channel still does (merge-train S7).
    #[test]
    fn a_fast_path_rc_record_fails_no_lane() {
        // The RC mailboxes are global. The GPU id is this test's own; the mailbox slot is also
        // the one test_arm_rc_lane arms (the F3 S6 test), so both hold test_lock.
        let _serial = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7100;
        let (i, k) = (MAX_SCRUBBERS - 1, 2usize);
        let (chid, engine) = (0x1d_u32, 0x0e_u32);
        RC_CHID[i][k].store(chid, Ordering::Relaxed);
        RC_ENGINE[i][k].store(engine, Ordering::Relaxed);
        RC_HIT[i][k].store(0, Ordering::Relaxed);
        RC_XID[i][k].store(0, Ordering::Relaxed);
        RC_ARMED[i][k].store(1, Ordering::Release);
        RC_GPU[i].store(GPU, Ordering::Release);

        assert!(!note_rc(GPU, chid, engine, ROBUST_CHANNEL_FAST_PATH_ERROR));
        assert_eq!(RC_HIT[i][k].load(Ordering::Acquire), 0);
        assert_eq!(RC_XID[i][k].load(Ordering::Acquire), 0);

        // Same (gpu, chid) on a different engine (e.g. user GR channel on a per-runlist ChID
        // chip) must NOT match the scrub lane.
        assert!(!note_rc(GPU, chid, 1, 31));
        assert_eq!(RC_HIT[i][k].load(Ordering::Acquire), 0);

        // exceptType 31 (an MMU fault RC) on the armed scrub lane returns true and sets RC_HIT.
        assert!(note_rc(GPU, chid, engine, 31));
        assert_eq!(RC_HIT[i][k].load(Ordering::Acquire), 1);
        assert_eq!(RC_XID[i][k].load(Ordering::Acquire), 31);

        // The same (chid, engine) on another GPU is that GPU's user channel: no match.
        RC_HIT[i][k].store(0, Ordering::Relaxed);
        assert!(!note_rc(GPU + 1, chid, engine, 31));
        assert_eq!(RC_HIT[i][k].load(Ordering::Acquire), 0);
        // A lane fail_lane or drop_lane disarmed (RC_GPU stays set) matches nothing: a user
        // channel may already own its ChID on the same copy engine.
        RC_ARMED[i][k].store(0, Ordering::Release);
        assert!(!note_rc(GPU, chid, engine, 31));
        assert_eq!(RC_HIT[i][k].load(Ordering::Acquire), 0);

        RC_GPU[i].store(0, Ordering::Release);
        RC_ARMED[i][k].store(0, Ordering::Release);
        RC_HIT[i][k].store(0, Ordering::Relaxed);
        RC_XID[i][k].store(0, Ordering::Relaxed);
    }

    /// What the mock GSP-RM received: (escape, class for `0x2b` and `0x27` or command for
    /// `0x2a`, parameter bytes).
    static LANE_RPCS: std::sync::Mutex<Vec<(u32, u32, Vec<u8>)>> =
        std::sync::Mutex::new(Vec::new());
    /// Work-submit token the mock hands out: runlist 0x0c, ChID 0x1d (GA100 doorbell format).
    const MOCK_TOKEN: u32 = (0x0c << 16) | 0x1d;

    fn mock_lane_rpc(
        _gpu_id: u32,
        escape: u32,
        top: &mut [u8],
        params: &mut [u8],
    ) -> Option<NvStatus> {
        let rd = |o: usize| u32::from_le_bytes([top[o], top[o + 1], top[o + 2], top[o + 3]]);
        let code = match escape {
            0x27 | 0x2b => rd(0x0c),
            0x2a => rd(0x08),
            _ => 0,
        };
        if escape == 0x2a && code == ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN {
            params[..4].copy_from_slice(&MOCK_TOKEN.to_le_bytes());
        }
        LANE_RPCS.lock().unwrap().push((escape, code, params.to_vec()));
        Some(NvStatus::OK)
    }

    /// Sets `gsp_abi` through the module-parameter path and routes `forward_escape` to
    /// [`mock_lane_rpc`]; on drop, the hook goes and `gsp_abi` is back at the source default
    /// (620). Other host tests change both too (the F3 call-site tests, which put them back
    /// with `gsp_bringup::TestGlobalsRestore`), so the mock holds `test_lock` for its life,
    /// or runs under the caller's ([`Self::install_held`]).
    struct LaneRpcMock {
        _serial: Option<std::sync::MutexGuard<'static, ()>>,
    }

    impl LaneRpcMock {
        fn install(gsp_abi: u32) -> Self {
            let serial = crate::test_lock::lock();
            Self::hook(gsp_abi);
            LaneRpcMock {
                _serial: Some(serial),
            }
        }

        /// [`Self::install`] for a test that holds `test_lock` (`_held`) for longer than the
        /// mock lives: the lock is not reentrant, so taking it again would hang the test.
        fn install_held(_held: &std::sync::MutexGuard<'static, ()>, gsp_abi: u32) -> Self {
            Self::hook(gsp_abi);
            LaneRpcMock { _serial: None }
        }

        fn hook(gsp_abi: u32) {
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(gsp_abi);
            LANE_RPCS.lock().unwrap().clear();
            crate::gsp_bringup::test_set_forward_escape_hook(Some(mock_lane_rpc));
        }
    }

    impl Drop for LaneRpcMock {
        fn drop(&mut self) {
            crate::gsp_bringup::test_set_forward_escape_hook(None);
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
        }
    }

    /// Mock scrubber memory of [`build_mock_lane`]: USERD pages, instance blocks and fault
    /// method buffers (two 8 KiB buffers per lane).
    const MOCK_USERD: u64 = 0x1_0000_0000;
    const MOCK_INST: u64 = 0x1_0001_0000;
    const MOCK_MTHD: u64 = 0x1_0002_0000;
    const MOCK_MTHD_BYTES: u64 = 0x2000;
    /// The lane [`build_mock_lane`] builds, on COPY5.
    const MOCK_LANE: usize = 3;
    const MOCK_CE: u32 = 5;

    /// Builds lane [`MOCK_LANE`] of a mock scrubber under `gsp_abi` and returns every RM call
    /// that reached (mock) GSP-RM, in order.
    unsafe fn build_mock_lane(gsp_abi: u32) -> Vec<(u32, u32, Vec<u8>)> {
        // A GPU id and slot no other test uses (the scrubber state and RC mailboxes are global).
        const GPU: u32 = 0x00fe_7200;
        let (slot, k) = (MAX_SCRUBBERS - 2, MOCK_LANE);
        let _mock = LaneRpcMock::install(gsp_abi);
        let mut ring = vec![0u64; (plan::rings_bytes(MAX_LANES) / 8) as usize];
        let s = scrubber(slot);
        s.clear_channel();
        s.gpu_id = GPU;
        s.profile = plan::ScrubChipProfile::ga100();
        s.h_client = plan::scrub_client_handle(slot as u32, 0);
        s.n_lanes = MOCK_LANE + 1;
        s.ring_cpu = ring.as_mut_ptr().cast::<u8>();
        s.userd_phys = MOCK_USERD;
        s.inst_phys = MOCK_INST;
        s.mthd_phys = MOCK_MTHD;
        s.mthd_bytes = MOCK_MTHD_BYTES;
        s.mthd_stride = MOCK_MTHD_BYTES;
        s.lanes[k].ce = MOCK_CE;
        s.lanes[k].engine_type = plan::copy_engine_type(MOCK_CE);
        let built = create_lane(slot, GPU, k).is_ok();
        let lane = (s.lanes[k].runlist, s.lanes[k].chid, s.lanes[k].token);
        // Nothing stays armed or pointing at the ring.
        RC_ARMED[slot][k].store(0, Ordering::Release);
        s.clear_channel();
        s.gpu_id = 0;
        drop(ring);
        assert!(built, "gsp_abi={gsp_abi}: create_lane failed");
        assert_eq!(lane, (0x0c, 0x1d, MOCK_TOKEN), "gsp_abi={gsp_abi}");
        let rpcs = LANE_RPCS.lock().unwrap().clone();
        rpcs
    }

    fn put32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// `NV_MEMORY_DESC_PARAMS` `{base, size, ADDR_SYSMEM, CACHED}`.
    fn put_sysmem_desc(b: &mut [u8], off: usize, base: u64, size: u64) {
        put64(b, off, base);
        put64(b, off + 0x08, size);
        put32(b, off + 0x10, 1);
        put32(b, off + 0x14, 0);
    }

    /// The mock lane's `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS`, byte for byte, at the offsets
    /// GCC gives for the stock `nvos.h`: 580.178.04 = 0x14 bytes;
    /// 615.71.09 = 0x1c (adds `reserved@0x14` and `internalFlags@0x18`).
    fn expected_tsg(is_615: bool) -> Vec<u8> {
        let mut b = vec![0u8; if is_615 { 0x1c } else { 0x14 }];
        put32(&mut b, 0x08, plan::H_VASPACE); // hVASpace
        put32(&mut b, 0x0c, 0x0e); // engineType = COPY5
        // hObjectError@0x00, hObjectEccError@0x04, bIsCallingContextVgpuPlugin@0x10 and on
        // 615 reserved@0x14 and internalFlags@0x18 stay 0: TSG_ID_VALID clear, so GSP-RM picks
        // the TSG ID (kernel_channel_group_api.c:273-281), as for the golden TSG.
        b
    }

    /// The mock lane's `NV_CHANNEL_ALLOC_PARAMS`, byte for byte, at the GCC offsets of the stock
    /// `alloc_channel.h`: 615.71.09 inserts `hHandleVASpace@0x20`, which moves `hUserdMemory` 4
    /// bytes and every field from `userdOffset` on 8 bytes (0x170 -> 0x178 bytes).
    fn expected_channel(is_615: bool) -> Vec<u8> {
        // (size, hUserdMemory[0], engineType, instanceMem, userdMem, ramfcMem, mthdbufMem,
        //  internalFlags)
        let (size, h_userd, engine, inst, userd, ramfc, mthd, iflags) = if is_615 {
            (0x178, 0x24, 0x88, 0x98, 0xb0, 0xc8, 0xe0, 0xfc)
        } else {
            (0x170, 0x20, 0x80, 0x90, 0xa8, 0xc0, 0xd8, 0xf4)
        };
        let k = MOCK_LANE as u64;
        let mut b = vec![0u8; size];
        put64(&mut b, 0x08, plan::lane_gpfifo_va(MOCK_LANE)); // gpFifoOffset
        put32(&mut b, 0x10, 128); // gpFifoEntries
        put32(&mut b, 0x14, 0x20); // flags: PRIVILEGED_CHANNEL (NVOS04 5:5)
        put32(&mut b, h_userd, plan::h_userd(MOCK_LANE));
        put32(&mut b, engine, 0x0e); // COPY5
        put_sysmem_desc(&mut b, inst, MOCK_INST + k * 0x1000, 0x1000);
        put_sysmem_desc(&mut b, userd, MOCK_USERD + k * 0x1000, 0x200);
        put_sysmem_desc(&mut b, ramfc, MOCK_INST + k * 0x1000, 0x200);
        put_sysmem_desc(&mut b, mthd, MOCK_MTHD + 2 * k * MOCK_MTHD_BYTES, MOCK_MTHD_BYTES);
        // PRIVILEGE_KERNEL, no error and no ECC error notifier.
        put32(&mut b, iflags, 0x16);
        // hObjectError, hObjectBuffer, hContextShare, hVASpace (the TSG's), the 615
        // hHandleVASpace, the other subdevices' USERD handles, userdOffset, cid, subDeviceId,
        // hObjectEccError, hPhysChannelGroup, both notifier descriptors, ProcessID,
        // SubProcessID and the tail stay 0.
        b
    }

    fn sent<'a>(rpcs: &'a [(u32, u32, Vec<u8>)], escape: u32, code: u32) -> &'a [u8] {
        let hits: Vec<_> = rpcs.iter().filter(|r| r.0 == escape && r.1 == code).collect();
        assert_eq!(hits.len(), 1, "escape {escape:#x} code {code:#x}");
        &hits[0].2
    }

    /// S13 (B): a scrubber lane's TSG reaches GSP-RM in the layout of the active `gsp_abi`
    /// (`forward_escape_615` forwards it unchanged): 0x14 bytes on 580.178.04, 0x1c on
    /// 615.71.09, `hVASpace` and `engineType` at their GCC offsets and every other byte 0.
    #[test]
    fn lane_tsg_takes_the_layout_of_the_gsp_abi() {
        for (gsp_abi, is_615) in [(580, false), (615, true)] {
            let rpcs = unsafe { build_mock_lane(gsp_abi) };
            assert_eq!(
                sent(&rpcs, 0x2b, plan::KEPLER_CHANNEL_GROUP_A),
                &expected_tsg(is_615)[..],
                "gsp_abi={gsp_abi}"
            );
        }
    }

    /// S13 (B): a scrubber lane's channel reaches GSP-RM in the layout of the active
    /// `gsp_abi`: 0x170 bytes on 580.178.04, 0x178 on 615.71.09, every field the lane sets at
    /// its GCC offset (`hUserdMemory`, `engineType`, the four memory descriptors and
    /// `internalFlags` move with 615's `hHandleVASpace`) and every other byte 0.
    #[test]
    fn lane_channel_takes_the_layout_of_the_gsp_abi() {
        for (gsp_abi, is_615) in [(580, false), (615, true)] {
            let rpcs = unsafe { build_mock_lane(gsp_abi) };
            assert_eq!(
                sent(&rpcs, 0x2b, plan::AMPERE_CHANNEL_GPFIFO_A),
                &expected_channel(is_615)[..],
                "gsp_abi={gsp_abi}"
            );
        }
    }

    /// S13 (B): the lane's other RM calls (fault method buffers, interleave level, USERD
    /// registration, copy object, schedule, token) are the same calls with the same bytes on
    /// both ABIs, as their stock 580.178.04 and 615.71.09 headers are (GCC layout check,
    /// stock open-gpu-kernel-modules headers).
    #[test]
    fn lane_rpcs_besides_tsg_and_channel_do_not_depend_on_the_gsp_abi() {
        let r580 = unsafe { build_mock_lane(580) };
        let r615 = unsafe { build_mock_lane(615) };
        for (rpcs, is_615) in [(&r580, false), (&r615, true)] {
            let order: Vec<(u32, u32)> = rpcs.iter().map(|r| (r.0, r.1)).collect();
            assert_eq!(
                order,
                [
                    (0x2b, plan::KEPLER_CHANNEL_GROUP_A),
                    (0x2a, ctrl_cmd::TSG_PROMOTE_FAULT_METHOD_BUFFERS),
                    (0x2a, plan::CMD_TSG_SET_INTERLEAVE_LEVEL),
                    (0x27, plan::NV01_MEMORY_LIST_SYSTEM),
                    (0x2b, plan::AMPERE_CHANNEL_GPFIFO_A),
                    (0x2b, plan::AMPERE_DMA_COPY_A),
                    (0x2a, plan::CMD_GPFIFO_SCHEDULE),
                    (0x2a, ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN),
                ],
                "615={is_615}"
            );
        }
        let abi_independent = |rpcs: &[(u32, u32, Vec<u8>)]| -> Vec<(u32, u32, Vec<u8>)> {
            rpcs.iter()
                .filter(|r| {
                    !(r.0 == 0x2b
                        && (r.1 == plan::KEPLER_CHANNEL_GROUP_A
                            || r.1 == plan::AMPERE_CHANNEL_GPFIFO_A))
                })
                .cloned()
                .collect()
        };
        assert_eq!(abi_independent(&r580[..]), abi_independent(&r615[..]));
    }

    /// Takes scrubber slot `i` for a test (it must be free) and returns the guard that gives it
    /// back, with the module-parameter stand-ins and the test clock reset, also when the test
    /// fails.
    unsafe fn test_slot(i: usize) -> crate::rmapi_node::OnDrop<impl FnMut()> {
        assert_eq!(scrubber(i).gpu_id, 0, "slot {i} in use");
        crate::rmapi_node::OnDrop(move || unsafe {
            crate::rmapi_node::test_reset_scrub_params();
            let s = scrubber(i);
            s.clear_channel();
            s.state = State::Idle;
            s.gpu_id = 0;
        })
    }

    /// Plan item 4.2: with `vram_scrub_stats` the background scrubber's DIRTY notes start and
    /// end the idle-while-DIRTY time of the ready, idle lanes only, and `take_session_stats`
    /// reports the synchronous scrub counters and each lane's time, open spans up to now, then
    /// starts them over, so the next report holds only what came after. Off, a note changes
    /// nothing and reads no clock.
    #[test]
    fn scrub_stats_follow_the_dirty_notes_of_ready_lanes() {
        use crate::rmapi_node::test_set_vram_scrub_stats as set_stats;
        use crate::rmapi_node::test_trace::set_clock_step_ns;
        // A GPU id and scrubber slot no other test uses (build_mock_lane takes slot
        // MAX_SCRUBBERS - 2 with GPU 0x00fe_7200).
        const GPU: u32 = 0x00fe_7400;
        let i = MAX_SCRUBBERS - 4;
        let _serial = crate::test_lock::lock();
        unsafe {
            let _restore = test_slot(i);
            {
                let s = scrubber(i);
                s.gpu_id = GPU;
                s.state = State::Ready;
                s.n_lanes = 3;
                for k in 0..3 {
                    s.lanes[k].state = LaneState::Ready;
                }
                // Lane 2 has rounds outstanding since 1 ns.
                s.lanes[2].usage.start(1);
                s.sync_stats = [4, 9, 3 << 20, 2 << 20];
            }
            set_clock_step_ns(10);
            set_stats(false);
            note_dirty(GPU, true);
            assert!(!scrubber(i).dirty);
            assert_eq!(now_ns(), 0, "the clock was read");
            // On, clock step 10 ns: DIRTY memory waits from 10 ns; lanes 0 and 1 are idle.
            set_stats(true);
            note_dirty(GPU, true);
            note_dirty(GPU, true);
            let mut out = [7u64; SESSION_STATS + 1];
            take_session_stats(GPU, &mut out);
            assert_eq!(&out[..4], &[4, 9, 3 << 20, 2 << 20]);
            assert_eq!(&out[4..12], &[0, 0, 19, 0, 0, 0, 0, 0], "busy ns at 20");
            assert_eq!(&out[12..20], &[10, 10, 0, 0, 0, 0, 0, 0], "idle-while-DIRTY ns at 20");
            assert_eq!(out[SESSION_STATS], 7, "nothing written past the counters");
            // The next report counts from 20 ns. No DIRTY memory from 30 ns: the idle spans
            // close after 10 ns each; lane 2 stays busy.
            note_dirty(GPU, false);
            take_session_stats(GPU, &mut out);
            assert_eq!(&out[..4], &[0, 0, 0, 0], "the scrub counters start over");
            assert_eq!(&out[4..12], &[0, 0, 20, 0, 0, 0, 0, 0]);
            assert_eq!(&out[12..20], &[10, 10, 0, 0, 0, 0, 0, 0]);
            // A failed lane is out of service: the next note (at 50 ns) passes it by.
            scrubber(i).lanes[0].state = LaneState::Failed;
            note_dirty(GPU, true);
            take_session_stats(GPU, &mut out);
            assert_eq!(&out[12..20], &[0, 10, 0, 0, 0, 0, 0, 0]);
            assert_eq!(out[4 + 2], 20);
            // Too short an output, or another GPU: nothing written.
            let mut short = [7u64; SESSION_STATS - 1];
            take_session_stats(GPU, &mut short);
            assert!(short.iter().all(|&v| v == 7));
            let mut other = [7u64; SESSION_STATS];
            take_session_stats(GPU + 1, &mut other);
            assert!(other.iter().all(|&v| v == 7));
        }
    }

    /// `vram_scrub_sync_split` reaches the plan of a synchronous scrub (`plan_sync_parts`, which
    /// `memset_zero_result` plans with): 0, and any value but 1, the equal split, 1 the water
    /// fill. With `vram_scrub_stats` each planned scrub counts its lanes and the most work queued
    /// ahead of it on one of them; a refused one counts nothing, and nothing counts without it.
    #[test]
    fn the_split_switch_and_the_scrub_counters_reach_the_plan() {
        use crate::rmapi_node::test_set_vram_scrub_stats as set_stats;
        use crate::rmapi_node::test_set_vram_scrub_sync_split as set_split;
        const MIB: u64 = 1 << 20;
        // A GPU id no other test uses (settled_follows_the_live_session_and_the_ready_lanes
        // has 0x00fe_7300): the scrubber slots and their atomics are global.
        const GPU: u32 = 0x00fe_7700;
        const BASE: u64 = 0x2000_0000;
        let i = MAX_SCRUBBERS - 3;
        let _serial = crate::test_lock::lock();
        unsafe {
            let _restore = test_slot(i);
            scrubber(i).gpu_id = GPU;
            scrubber(i).state = State::Ready;
            // Every lane holds two 128 MiB background rounds: a 512 MiB scrub goes to 2 lanes by
            // the equal split, to all 8 by the water fill.
            let q = [256 * MIB; MAX_LANES];
            let expect = |split: u32, q: &[u64; MAX_LANES], len: u64| {
                let mut o = [0u8; MAX_LANES];
                let mut r = [(0u64, 0u64); MAX_LANES];
                let min = plan::SCRUB_SYNC_MIN_PART_BYTES;
                let n = plan::plan_sync_scrub(split, 0xff, q, BASE, len, min, &mut o, &mut r);
                (n, o, r)
            };
            let plan = |q: &[u64; MAX_LANES], len: u64| {
                let mut o = [0u8; MAX_LANES];
                let mut r = [(0u64, 0u64); MAX_LANES];
                let n = plan_sync_parts(i, 0xff, q, BASE, len, &mut o, &mut r);
                (n, o, r)
            };
            for (split, lanes) in [(0u32, 2usize), (1, 8), (2, 2), (u32::MAX, 2)] {
                set_split(split);
                let got = plan(&q, 512 * MIB);
                assert_eq!(got, expect(split, &q, 512 * MIB), "split {split}");
                assert_eq!(got.0, lanes, "split {split}");
            }
            assert_eq!(scrubber(i).sync_stats, [0; STAT_SYNC_WORDS], "counted without the stats");
            // With the stats: the water fill over 8 lanes 256 MiB behind; then the equal split of
            // 8 MiB over the idle lane and the one 1 MiB behind; then a refused range.
            set_stats(true);
            set_split(1);
            assert_eq!(plan(&q, 512 * MIB).0, 8);
            assert_eq!(scrubber(i).sync_stats, [1, 8, 256 * MIB, 256 * MIB]);
            set_split(0);
            let q = [0, MIB, 64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB];
            let got = plan(&q, 8 * MIB);
            assert_eq!(got, expect(0, &q, 8 * MIB));
            assert_eq!((got.0, &got.1[..2]), (2, &[0u8, 1][..]));
            assert_eq!(scrubber(i).sync_stats, [2, 10, 257 * MIB, 256 * MIB]);
            assert_eq!(plan(&q, MIB + 8).0, 0);
            assert_eq!(scrubber(i).sync_stats, [2, 10, 257 * MIB, 256 * MIB]);
        }
    }

    /// Plan item 4.2 wiring, the session report: with `vram_scrub_stats` the report of a GPU
    /// (`rmapi_node.rs` `fbs_note_lane_failures`, here through
    /// `fb_session_end_finish_report_only`) takes its scrubber's counters since the previous
    /// report and prints them from `fbs::CE_SYNC_SCRUBS` (word 40) on, then they start over.
    /// Without it those words are 0 and the scrubber keeps its counters; the lane failures are
    /// reported either way.
    #[test]
    fn the_session_report_takes_the_scrubber_counters() {
        use crate::rmapi_node::test_scrub_report_only as report;
        use crate::rmapi_node::test_set_vram_scrub_stats as set_stats;
        use crate::rmapi_node::test_trace::set_clock_step_ns;
        // A GPU id and scrubber slot no other test uses.
        const GPU: u32 = 0x00fe_7500;
        // fbs::CE_SYNC_SCRUBS and fbs::LANE_FAILS (rmapi_node.rs).
        const CE: usize = 40;
        const LANE_FAILS: usize = 31;
        const BUSY: usize = CE + STAT_SYNC_WORDS;
        const IDLE: usize = BUSY + MAX_LANES;
        // fbs::STATS_END, the end of these words; the report's last word, fbs::COUNT - 1,
        // is the GB202 t0_disambig word (0 here: no GB202 session).
        const END: usize = CE + SESSION_STATS;
        let i = MAX_SCRUBBERS - 5;
        let _serial = crate::test_lock::lock();
        unsafe {
            let _restore = test_slot(i);
            {
                let s = scrubber(i);
                s.gpu_id = GPU;
                s.state = State::Ready;
                s.n_lanes = 2;
                s.lanes[0].state = LaneState::Ready;
                s.lanes[1].state = LaneState::Ready;
                s.lane_failures = 1;
                s.sync_stats = [3, 6, 5 << 20, 4 << 20];
                // Lane 1 busy since 1 ns; lane 0 idle while DIRTY memory waits since 5 ns.
                s.lanes[1].usage.start(1);
                s.lanes[0].usage.set_dirty(5, true);
            }
            set_stats(false);
            let rep = report(GPU);
            assert_eq!(rep.len(), END + 1);
            assert_eq!(rep[LANE_FAILS], 1);
            assert!(rep[CE..].iter().all(|&v| v == 0), "{:?}", &rep[CE..]);
            assert_eq!(scrubber(i).sync_stats, [3, 6, 5 << 20, 4 << 20]);
            // On, the clock at 100 ns (it steps 100 ns a read): lane 1 was busy 99 ns, lane 0
            // idle while DIRTY 95 ns.
            set_stats(true);
            set_clock_step_ns(100);
            assert_eq!(now_ns(), 0);
            let rep = report(GPU);
            assert_eq!(rep[LANE_FAILS], 1);
            assert_eq!(&rep[CE..BUSY], &[3, 6, 5 << 20, 4 << 20]);
            assert_eq!(&rep[BUSY..IDLE], &[0, 99, 0, 0, 0, 0, 0, 0], "busy ns");
            assert_eq!(&rep[IDLE..END], &[95, 0, 0, 0, 0, 0, 0, 0], "idle-while-DIRTY ns");
            assert_eq!(rep[END], 0);
            assert_eq!(scrubber(i).sync_stats, [0; STAT_SYNC_WORDS]);
            // The next report (at 200 ns) holds only what came after.
            let rep = report(GPU);
            assert_eq!(&rep[CE..BUSY], &[0; STAT_SYNC_WORDS]);
            assert_eq!(&rep[BUSY..IDLE], &[0, 100, 0, 0, 0, 0, 0, 0]);
            assert_eq!(&rep[IDLE..END], &[100, 0, 0, 0, 0, 0, 0, 0]);
            assert_eq!(rep[END], 0);
        }
    }

    /// Plan item 4.2 wiring, the lanes: with `vram_scrub_stats` a ready lane is busy from the
    /// round `submit_lane` queues on its empty ring to the poll that retires its last round
    /// (`poll_lane`), idle while DIRTY memory waits otherwise, and whatever span is open closes
    /// when the lane fails (`fail_lane`) or the scrubber's channel goes (`destroy_channel`).
    /// Without the parameter the rounds run the same and nothing is kept.
    #[test]
    fn lane_use_follows_submit_retire_failure_and_teardown() {
        use crate::rmapi_node::test_set_vram_scrub_stats as set_stats;
        use crate::rmapi_node::test_trace::set_clock_step_ns;
        // A GPU id and scrubber slot no other test uses.
        const GPU: u32 = 0x00fe_7600;
        const MIB: u64 = 1 << 20;
        // Long after anything here: a span still open grows between two looks this late.
        const LATER: u64 = 1 << 40;
        let slot = MAX_SCRUBBERS - 6;
        let _serial = crate::test_lock::lock();
        unsafe {
            // A live GA100 session of generation 0x6d6d (its doorbell writes land in a fake
            // BAR0), RM calls that succeed, scrub bounds [2 MiB, 64 MiB), two ready lanes.
            let (sess, pci) = crate::gsp_bringup::tests::test_install_fake_ga100_session(GPU, &[]);
            let _session = crate::rmapi_node::OnDrop(move || {
                crate::gsp_bringup::tests::test_retire_fake_ga100_session(sess, pci)
            });
            let _rpc = LaneRpcMock::install_held(&_serial, 580);
            let _bounds = crate::rmapi_node::test_scrub_bounds(GPU, 64 * MIB, true);
            let _params = crate::rmapi_node::OnDrop(crate::rmapi_node::test_reset_scrub_params);
            let t = TestScrubber::new(slot, GPU, 0x6d6d, 2);
            // (busy span open, idle-while-DIRTY span open) of lane k.
            let open = |k: usize| {
                let (a, b) = (t.lane_use(k, LATER), t.lane_use(k, LATER + 1000));
                (b.0 > a.0, b.1 > a.1)
            };
            // Off: a round is queued and retired, and nothing is kept.
            set_stats(false);
            assert_eq!(submit_lane(slot, GPU, 0, &[(2 * MIB, 4 * MIB)], 64 * MIB), Ok(1));
            t.complete(0);
            assert_eq!(poll_lane(slot, 0), 1);
            assert_eq!(scrubber(slot).lanes[0].usage, plan::LaneUse::EMPTY);
            // On: DIRTY memory waits, so both idle lanes count idle-while-DIRTY time.
            set_stats(true);
            set_clock_step_ns(10);
            note_dirty(GPU, true);
            assert_eq!((open(0), open(1)), ((false, true), (false, true)));
            // Two rounds on lane 0: busy from the first, its idle span closed.
            assert_eq!(submit_lane(slot, GPU, 0, &[(2 * MIB, 4 * MIB)], 64 * MIB), Ok(2));
            assert_eq!(submit_lane(slot, GPU, 0, &[(8 * MIB, 2 * MIB)], 64 * MIB), Ok(3));
            assert_eq!(open(0), (true, false), "submit_lane");
            let idle = t.lane_use(0, LATER).1;
            assert!(idle > 0);
            // The poll that retires the last one ends the busy span and, DIRTY memory still
            // waiting, starts idle-while-DIRTY time again.
            t.complete(0);
            assert_eq!(poll_lane(slot, 0), 3);
            assert_eq!(open(0), (false, true), "poll_lane");
            let busy = t.lane_use(0, LATER).0;
            assert!(busy > 0);
            // A round on lane 1, then lane 0 fails (an RC; GSP-RM confirms the free, and lane 1
            // keeps running): every span of lane 0 closes.
            assert_eq!(submit_lane(slot, GPU, 1, &[(16 * MIB, 4 * MIB)], 64 * MIB), Ok(1));
            assert_eq!(open(1), (true, false));
            fail_lane(slot, GPU, 0, LaneFail::Rc);
            let s = scrubber(slot);
            assert!(s.state == State::Ready && s.lanes[0].state == LaneState::Failed);
            assert!(s.lanes[1].state == LaneState::Ready);
            assert_eq!(open(0), (false, false), "fail_lane");
            assert_eq!(t.lane_use(0, LATER).0, busy);
            assert!(t.lane_use(0, LATER).1 > idle);
            // The channel goes with lane 1's round in flight: its busy span closes.
            assert!(destroy_channel(slot, GPU));
            assert_eq!(open(1), (false, false), "destroy_channel");
            assert!(t.lane_use(1, LATER).0 > 0);
        }
    }

    struct Gb202InitGuard {
        gpu: u32,
        sess: usize,
    }

    impl Drop for Gb202InitGuard {
        fn drop(&mut self) {
            unsafe {
                if let Some(slot) = slot_of(self.gpu) {
                    let s = scrubber(slot);
                    disarm_slot(slot);
                    s.clear_channel();
                    s.gpu_id = 0;
                    s.session = 0;
                    s.state = State::Idle;
                    s.profile = plan::ScrubChipProfile::ga100();
                }
            }
            crate::rmapi_node::test_set_vram_scrub_ce(false, false);
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
            crate::gsp_bringup::test_set_forward_escape_hook(None);
            crate::gsp_bringup::tests::retire_fake_session(self.sess);
        }
    }

    /// Default-off side-lane gate (Row 18): with `vram_scrub_ce=1` and `vram_scrub_ce_gb202=0`,
    /// `init_gpu` on GB202 must be a complete no-op (no slot claimed, zero GSP RPCs). Positive
    /// control: flipping `vram_scrub_ce_gb202=1` claims a slot (and fails cleanly at `NO_BAR1`
    /// with zero RPCs because the mock session has no physical BAR1).
    #[test]
    fn gb202_init_gpu_is_noop_when_vram_scrub_ce_gb202_disabled() {
        use core::sync::atomic::AtomicUsize;
        static RPC_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn count_rpc(
            _gpu: u32,
            _esc: u32,
            _top: &mut [u8],
            _params: &mut [u8],
        ) -> Option<NvStatus> {
            RPC_CALLS.fetch_add(1, Ordering::SeqCst);
            Some(status::NOT_SUPPORTED)
        }

        let _lock = crate::test_lock::lock();
        // A GPU id no other test uses (settled_follows_the_live_session_and_the_ready_lanes
        // has 0x00fe_7300): the scrubber slots and their atomics are global.
        const GPU: u32 = 0x00fe_7800;
        RPC_CALLS.store(0, Ordering::SeqCst);
        let sess = crate::gsp_bringup::tests::install_fake_session(
            GPU,
            0x7800,
            ptr::null_mut(),
            ArchFamily::Blackwell2,
        );
        let _guard = Gb202InitGuard { gpu: GPU, sess };
        unsafe {
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(580);
            crate::gsp_bringup::test_set_forward_escape_hook(Some(count_rpc));
            crate::rmapi_node::test_set_vram_scrub_ce(true, false);
            init_gpu(GPU);
            assert_eq!(
                slot_of(GPU),
                None,
                "must not claim a slot when vram_scrub_ce_gb202 is off"
            );
            assert!(!available(GPU));
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0, "must issue zero RPCs");

            // Positive control (Row 18): enabling vram_scrub_ce_gb202 admits GB202 into init_gpu,
            // claiming a slot and stopping cleanly at step::NO_BAR1 with zero RPCs.
            crate::rmapi_node::test_set_vram_scrub_ce(true, true);
            init_gpu(GPU);
            let slot = slot_of(GPU).expect("positive control: GB202=1 must claim a slot");
            assert_eq!(scrubber(slot).profile, plan::ScrubChipProfile::gb202());
            assert!(scrubber(slot).state == State::Failed);
            assert!(!available(GPU));
            assert_eq!(
                RPC_CALLS.load(Ordering::SeqCst),
                0,
                "stops at NO_BAR1 before any GSP RPC"
            );
        }
    }

    /// Row 1 + Row 17: even with `vram_scrub_ce=1` and `vram_scrub_ce_gb202=1`, `init_gpu` fails
    /// closed (no slot claimed, zero RPCs) on GB202 under `gsp_abi=615` and on non-GB202
    /// Blackwell2 dies (e.g. GB203 impl `0x3`) under `gsp_abi=580`.
    #[test]
    fn gb202_init_gpu_fails_closed_under_gsp_abi_615_and_refuses_non_gb202() {
        use core::sync::atomic::AtomicUsize;
        static RPC_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn count_rpc(
            _gpu: u32,
            _esc: u32,
            _top: &mut [u8],
            _params: &mut [u8],
        ) -> Option<NvStatus> {
            RPC_CALLS.fetch_add(1, Ordering::SeqCst);
            Some(status::NOT_SUPPORTED)
        }

        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7301;
        RPC_CALLS.store(0, Ordering::SeqCst);
        let sess = crate::gsp_bringup::tests::install_fake_session(
            GPU,
            0x7301,
            ptr::null_mut(),
            ArchFamily::Blackwell2,
        );
        let _guard = Gb202InitGuard { gpu: GPU, sess };
        unsafe {
            crate::gsp_bringup::test_set_forward_escape_hook(Some(count_rpc));
            crate::rmapi_node::test_set_vram_scrub_ce(true, true);

            // 1. gsp_abi=615 on GB202: fail closed (no slot, 0 RPCs).
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(615);
            init_gpu(GPU);
            assert_eq!(slot_of(GPU), None, "GB202 must fail closed under gsp_abi=615");
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);

            // 2. Non-GB202 Blackwell2 die (GB203, impl 0x3) under gsp_abi=580: refused (Row 17).
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(580);
            crate::gsp_bringup::tests::set_fake_session_boot(sess, 0, 0x1b3a_1000);
            init_gpu(GPU);
            assert_eq!(slot_of(GPU), None, "GB203 (impl 0x3) must be refused");
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);

            // 3. Positive control: GB202 (impl 0x2) under gsp_abi=580 claims the slot.
            crate::gsp_bringup::tests::set_fake_session_boot(sess, 0, 0x1b2a_1000);
            init_gpu(GPU);
            assert!(slot_of(GPU).is_some(), "GB202 under gsp_abi=580 must claim slot");
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);
        }
    }

    /// RAII cleanup guard for slot-based CE scrubber host tests (N7): restores global scrubber
    /// slot, RC mailboxes, `GSP_GPU_META`, `GSP_FB_ALLOC`, `forward_escape` hook, `gsp_abi`,
    /// `vram_scrub_ce*`, log capture, and any installed fake session even if an assertion panics.
    struct CeScrubSlotGuard {
        slot: usize,
        gpu: u32,
        saved_gpu: u32,
        saved_profile: plan::ScrubChipProfile,
        saved_session: u64,
        sess: Option<usize>,
        prev_l2_evict: Option<bool>,
    }

    impl CeScrubSlotGuard {
        unsafe fn new(slot: usize, gpu: u32) -> Self {
            let sc = scrubber(slot);
            Self {
                slot,
                gpu,
                saved_gpu: sc.gpu_id,
                saved_profile: sc.profile,
                saved_session: sc.session,
                sess: None,
                prev_l2_evict: None,
            }
        }
    }

    impl Drop for CeScrubSlotGuard {
        fn drop(&mut self) {
            unsafe {
                disarm_slot(self.slot);
                let sc = scrubber(self.slot);
                sc.clear_channel();
                // Page-tree flags survive clear_channel (kept across sessions): a test
                // that failed between setting and clearing them must not leave them.
                sc.tree_live = false;
                sc.tree_kept = false;
                sc.tree_session = 0;
                sc.gpu_id = self.saved_gpu;
                sc.profile = self.saved_profile;
                sc.session = self.saved_session;
                sc.state = State::Idle;
                crate::rmapi_node::test_purge_ce_scrub_fb_bounds(self.gpu);
            }
            if let Some(sess) = self.sess.take() {
                crate::gsp_bringup::tests::retire_fake_session(sess);
            }
            if let Some(prev) = self.prev_l2_evict.take() {
                crate::gsp_bringup::tests::TEST_L2_EVICT_ENABLED.store(prev, Ordering::SeqCst);
            }
            crate::rmapi_node::test_set_vram_scrub_ce(false, false);
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
            crate::gsp_bringup::test_set_forward_escape_hook(None);
            crate::rmapi_node::test_clear_ce_scrub_logs();
        }
    }

    /// GB202 lane discovery (`choose_lanes` + `rmapi_node::ce_scrub_all_caps` + Row 8 / N4 PCE):
    /// - Uses `0x2080_2a0b`, strips `ce_stubbed_mask = 0xce` (COPY2 stubbed!), and selects
    ///   strictly `COPY4 (PCE 0x3)` + `COPY5 (PCE 0xc)` when `0x2080_2a02` fails (cached fallback).
    /// - Row 8: treats a live `OK` returning `0` as no PCE (never overridden by cache) and fails a
    ///   lane closed if live `0x2080_2a02` returns a mask that differs from the cached plan.
    /// - N4: treats a missing plan (`ce_scrub_pce_mask_cached == None`) on GB202 as a mismatch and
    ///   fails that LCE closed instead of accepting an unplanned live non-zero mask.
    /// - Fails closed with `0` lanes when `ce_init_failed` is true OR when caps queries fail
    ///   (NEVER falls back to stubbed `COPY2` on GB202, unlike GA100).
    #[test]
    fn gb202_choose_lanes_strips_stubs_uses_cache_and_never_falls_back_to_copy2() {
        use core::sync::atomic::AtomicU32;
        use nv_rs_core::rmapi::gsp_route;

        // MODE 0 = 2a02 fails (cache fallback); MODE 1 = all RPCs fail;
        // MODE 2 = 2a02 OK returning 0 (live 0 -> no PCE, no cache override);
        // MODE 3 = 2a02 OK returning mismatch 0xf on COPY4 and matching 0xc on COPY5;
        // MODE 4 = 2a02 OK returning 0x3 on COPY4 (missing plan -> N4 reject) and 0xc on COPY5.
        static MODE: AtomicU32 = AtomicU32::new(0);
        static SAW_2A0B: AtomicU32 = AtomicU32::new(0);

        fn mock_caps_rpc(
            _gpu: u32,
            esc: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<NvStatus> {
            if esc != 0x2a {
                return Some(status::NOT_SUPPORTED);
            }
            let cmd = u32::from_le_bytes(top[8..12].try_into().unwrap());
            let mode = MODE.load(Ordering::SeqCst);
            if mode == 1 {
                return Some(status::NOT_SUPPORTED);
            }
            match cmd {
                gsp_route::CMD_CE_GET_ALL_PHYSICAL_CAPS => {
                    SAW_2A0B.fetch_add(1, Ordering::SeqCst);
                    // Raw GSP caps: LCE0 GRCE, stubbed LCE2 (poison trap!), LCE4, LCE5.
                    params[0] = plan::CE_CAPS_GRCE | 0xe2;
                    params[1] = 0x03;
                    params[4] = 0xe0; // LCE2 raw non-zero: must be stripped by stubbed=0xce!
                    params[5] = 0x03;
                    params[8] = 0xe0; // LCE4
                    params[9] = 0x03;
                    params[10] = 0xe0; // LCE5
                    params[11] = 0x03;
                    params[128..136].copy_from_slice(&0x35u64.to_le_bytes());
                    Some(NvStatus::OK)
                }
                plan::CMD_CE_GET_CE_PCE_MASK => match mode {
                    0 => Some(status::NOT_SUPPORTED),
                    2 => {
                        // Live OK with mask = 0: must NOT fall back to cache (Row 8).
                        params[4..8].copy_from_slice(&0u32.to_le_bytes());
                        Some(NvStatus::OK)
                    }
                    3 => {
                        let eng = u32::from_le_bytes(params[0..4].try_into().unwrap());
                        let mask = if eng == plan::copy_engine_type(4) {
                            0x0fu32 // mismatches planned 0x03 -> must fail closed!
                        } else if eng == plan::copy_engine_type(5) {
                            0x0cu32 // matches planned 0x0c -> accepted
                        } else {
                            0u32
                        };
                        params[4..8].copy_from_slice(&mask.to_le_bytes());
                        Some(NvStatus::OK)
                    }
                    4 => {
                        let eng = u32::from_le_bytes(params[0..4].try_into().unwrap());
                        let mask = if eng == plan::copy_engine_type(4) {
                            0x03u32 // live non-zero but missing from plan -> must fail closed (N4)
                        } else if eng == plan::copy_engine_type(5) {
                            0x0cu32 // matches planned 0x0c -> accepted
                        } else {
                            0u32
                        };
                        params[4..8].copy_from_slice(&mask.to_le_bytes());
                        Some(NvStatus::OK)
                    }
                    _ => Some(status::NOT_SUPPORTED),
                },
                _ => Some(status::NOT_SUPPORTED),
            }
        }

        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7302;
        let slot = MAX_SCRUBBERS - 1;
        let mut pce_masks = [0u32; 20];
        pce_masks[0] = 0x0c; // LCE0 (GRCE0)
        pce_masks[2] = 0x03; // Poison cached mask on stubbed LCE2: must be ignored!
        pce_masks[4] = 0x03; // LCE4 (COPY4)
        pce_masks[5] = 0x0c; // LCE5 (COPY5)
        let runlists = [
            (plan::copy_engine_type(0), 0x09u8),
            (plan::copy_engine_type(2), 0x0bu8),
            (plan::copy_engine_type(4), 0x0du8),
            (plan::copy_engine_type(5), 0x0eu8),
        ];

        unsafe {
            let _guard = CeScrubSlotGuard::new(slot, GPU);
            crate::gsp_bringup::test_set_forward_escape_hook(Some(mock_caps_rpc));
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();

            // 1. Happy path: 0x2080_2a0b + stubbed=0xce strips COPY2, cached PCE yields COPY4+COPY5.
            MODE.store(0, Ordering::SeqCst);
            SAW_2A0B.store(0, Ordering::SeqCst);
            crate::rmapi_node::test_install_ce_scrub_meta(
                GPU, false, 0xce, 0x10, 0x20, &pce_masks, &runlists,
            );
            assert_eq!(crate::rmapi_node::ce_scrub_pce_mask_cached(GPU, 2), None);
            assert_eq!(crate::rmapi_node::ce_scrub_pce_mask_cached(GPU, 4), Some(0x03));
            assert_eq!(crate::rmapi_node::ce_scrub_pce_mask_cached(GPU, 5), Some(0x0c));
            let mut buf = [0u8; 0x200];
            let n = choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf);
            assert_eq!(SAW_2A0B.load(Ordering::SeqCst), 1);
            assert_eq!(n, 2);
            assert_eq!((s.lanes[0].ce, s.lanes[0].pce_mask), (4, 0x03));
            assert_eq!((s.lanes[1].ce, s.lanes[1].pce_mask), (5, 0x0c));

            // 2. Row 8: live OK returning 0 is treated as no PCE (never overridden by cache).
            MODE.store(2, Ordering::SeqCst);
            s.clear_channel();
            assert_eq!(choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf), 0);

            // 3. Row 8: live OK mismatch on COPY4 (0xf != planned 0x3) fails COPY4 closed,
            // leaving only matching COPY5 (0xc).
            MODE.store(3, Ordering::SeqCst);
            s.clear_channel();
            let n_mis = choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf);
            assert_eq!(n_mis, 1);
            assert_eq!((s.lanes[0].ce, s.lanes[0].pce_mask), (5, 0x0c));

            // 4. N4: missing plan for COPY4 (ce_pce_masks[4] = 0 -> None) must fail COPY4 closed
            // even when live 0x2080_2a02 returns OK with non-zero mask 0x3, logging provenance 2.
            let mut missing_plan = pce_masks;
            missing_plan[4] = 0;
            crate::rmapi_node::test_install_ce_scrub_meta(
                GPU, false, 0xce, 0x10, 0x20, &missing_plan, &runlists,
            );
            crate::rmapi_node::test_clear_ce_scrub_logs();
            MODE.store(4, Ordering::SeqCst);
            s.clear_channel();
            let n_unplanned = choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf);
            assert_eq!(n_unplanned, 1, "unplanned COPY4 must fail closed (N4)");
            assert_eq!((s.lanes[0].ce, s.lanes[0].pce_mask), (5, 0x0c));
            let logs = crate::rmapi_node::test_take_ce_scrub_logs();
            assert!(
                logs.iter().any(|&(ev, g, a, _b, c, d)| ev == LOG_PCE
                    && g == GPU
                    && a == 4
                    && c == (0x03u64 << 32)
                    && d == 2),
                "missing plan must log LOG_PCE mismatch d=2 with planned=0: {logs:?}"
            );

            // 5. Negative control: ce_init_failed=true -> fail closed, 0 lanes (no COPY2 fallback!).
            MODE.store(0, Ordering::SeqCst);
            s.clear_channel();
            crate::rmapi_node::test_install_ce_scrub_meta(
                GPU, true, 0xce, 0x10, 0x20, &pce_masks, &runlists,
            );
            assert_eq!(crate::rmapi_node::ce_scrub_pce_mask_cached(GPU, 4), None);
            assert_eq!(choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf), 0);

            // 6. Negative control: caps RPC failure on GB202 -> fail closed, 0 lanes (no COPY2!).
            MODE.store(1, Ordering::SeqCst);
            s.clear_channel();
            crate::rmapi_node::test_install_ce_scrub_meta(
                GPU, false, 0xce, 0x10, 0x20, &pce_masks, &runlists,
            );
            assert_eq!(choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf), 0);

            // 7. Positive control: caps RPC failure on GA100 still falls back to COPY2.
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::ga100();
            assert_eq!(choose_lanes(slot, GPU, 0xc1e0_5c00, &mut buf), 1);
            assert_eq!(s.lanes[0].ce, plan::SCRUB_FALLBACK_CE);
        }
    }

    /// GB202 `create_lane` under `gsp_abi=580` allocates `0xca6f` (0x170 B) + `0xcab5`, requires
    /// bit 30 in the work-submit token (failing closed when clear), preserves bit 30 in `l.token`,
    /// skips `ce_scrub_reserve_chid` into GA100's global ChID bitmap, and fails closed under
    /// `gsp_abi=615` (whereas GA100 still reserves).
    #[test]
    fn gb202_create_lane_uses_blackwell_classes_requires_bit30_and_skips_global_chid_reserve() {
        use core::sync::atomic::AtomicU32;
        static RET_TOKEN: AtomicU32 = AtomicU32::new(0x400d_0003);
        static ALLOC_CHAN_CLASS: AtomicU32 = AtomicU32::new(0);
        static ALLOC_CHAN_BYTES: AtomicU32 = AtomicU32::new(0);
        static ALLOC_COPY_CLASS: AtomicU32 = AtomicU32::new(0);

        fn mock_lane_rpc(
            _gpu: u32,
            esc: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<NvStatus> {
            match esc {
                0x2b => {
                    let h_new = u32::from_le_bytes(top[8..12].try_into().unwrap());
                    let class = u32::from_le_bytes(top[12..16].try_into().unwrap());
                    if h_new == plan::h_channel(0) {
                        ALLOC_CHAN_CLASS.store(class, Ordering::SeqCst);
                        ALLOC_CHAN_BYTES.store(params.len() as u32, Ordering::SeqCst);
                    } else if h_new == plan::h_copy(0) {
                        ALLOC_COPY_CLASS.store(class, Ordering::SeqCst);
                    }
                    Some(NvStatus::OK)
                }
                0x27 => Some(NvStatus::OK),
                0x2a => {
                    let cmd = u32::from_le_bytes(top[8..12].try_into().unwrap());
                    if cmd == ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN && params.len() >= 4 {
                        params[0..4]
                            .copy_from_slice(&RET_TOKEN.load(Ordering::SeqCst).to_le_bytes());
                    }
                    Some(NvStatus::OK)
                }
                _ => Some(NvStatus::OK),
            }
        }

        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7303;
        let slot = MAX_SCRUBBERS - 1;
        let mut ring_mem = [0u8; plan::SCRUB_RING_BYTES as usize];
        let mut userd_mem = [0u8; plan::SCRUB_USERD_BYTES as usize];
        let pce_masks = [0u32; 20];
        let runlists = [
            (plan::copy_engine_type(2), 0x02u8),
            (plan::copy_engine_type(4), 0x0du8),
        ];

        unsafe {
            let _guard = CeScrubSlotGuard::new(slot, GPU);
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(580);
            crate::gsp_bringup::test_set_forward_escape_hook(Some(mock_lane_rpc));
            crate::rmapi_node::test_install_ce_scrub_meta(
                GPU, false, 0xce, 0x10, 0x20, &pce_masks, &runlists,
            );
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.h_client = 0xc1e0_5c00;
            s.n_lanes = 1;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.ring_phys = 0x1_0000_0000;
            s.userd_phys = 0x1_0001_0000;
            s.inst_phys = 0x1_0002_0000;
            s.mthd_phys = 0x1_0003_0000;
            s.mthd_bytes = 0x2000;
            s.mthd_stride = 0x2000;
            s.lanes[0].ce = 4;
            s.lanes[0].engine_type = plan::copy_engine_type(4);
            s.lanes[0].pce_mask = 0x03;

            // 1. Negative control: missing bit 30 on GB202 fails closed at step::TOKEN.
            crate::rmapi_node::test_reset_ce_scrub_reserve_chid_calls();
            RET_TOKEN.store(0x000d_0003, Ordering::SeqCst);
            let err = create_lane(slot, GPU, 0)
                .expect_err("token without bit 30 must fail closed on GB202");
            assert_eq!(err.step, step::TOKEN);
            assert_eq!(
                ALLOC_CHAN_CLASS.load(Ordering::SeqCst),
                plan::BLACKWELL_CHANNEL_GPFIFO_B
            );
            assert_eq!(ALLOC_CHAN_BYTES.load(Ordering::SeqCst), 0x170);
            assert_eq!(
                ALLOC_COPY_CLASS.load(Ordering::SeqCst),
                plan::BLACKWELL_DMA_COPY_B
            );
            assert_eq!(crate::rmapi_node::test_reset_ce_scrub_reserve_chid_calls(), 0);

            // 2. Valid GB202 token with bit 30 (0x400d_0003): succeeds, preserves bit 30,
            // and skips ce_scrub_reserve_chid into GA100's global ChID bitmap.
            RET_TOKEN.store(0x400d_0003, Ordering::SeqCst);
            assert!(create_lane(slot, GPU, 0).is_ok(), "valid GB202 bit-30 token must succeed");
            assert_eq!(s.lanes[0].token, 0x400d_0003);
            assert_eq!(s.lanes[0].runlist, 0x0d);
            assert_eq!(s.lanes[0].chid, 3);
            assert_eq!(
                crate::rmapi_node::test_reset_ce_scrub_reserve_chid_calls(),
                0,
                "per-runlist CHRAM on GB202 must not call ce_scrub_reserve_chid"
            );

            // 3. Defense-in-depth (Row 1): create_lane refuses GB202 under gsp_abi=615.
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(615);
            let err615 = create_lane(slot, GPU, 0)
                .expect_err("GB202 create_lane must fail closed under gsp_abi=615");
            assert_eq!(err615.step, step::CHANNEL);
            assert_eq!(err615.status, status::NOT_SUPPORTED.0);
            assert_eq!(err615.detail, 615);
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(580);

            // 4. Positive control: GA100 uses 0xc56f/0xc6b5, accepts bit-30 clear, and
            // DOES call ce_scrub_reserve_chid.
            s.profile = plan::ScrubChipProfile::ga100();
            s.lanes[0].ce = 2;
            s.lanes[0].engine_type = plan::copy_engine_type(2);
            RET_TOKEN.store(0x0002_0005, Ordering::SeqCst);
            assert!(create_lane(slot, GPU, 0).is_ok(), "GA100 create_lane must succeed");
            assert_eq!(
                ALLOC_CHAN_CLASS.load(Ordering::SeqCst),
                plan::AMPERE_CHANNEL_GPFIFO_A
            );
            assert_eq!(
                ALLOC_COPY_CLASS.load(Ordering::SeqCst),
                plan::AMPERE_DMA_COPY_A
            );
            assert_eq!(s.lanes[0].token, 0x0002_0005);
            assert_eq!(s.lanes[0].runlist, 0x02);
            assert_eq!(s.lanes[0].chid, 5);
            assert_eq!(
                crate::rmapi_node::test_reset_ce_scrub_reserve_chid_calls(),
                1,
                "GA100 must reserve ChID in global bitmap"
            );
        }
    }

    /// Row 15: GB202 `destroy_channel` runs GPU L2 sysmem evict (`flush_gpu_l2_sysmem`) before
    /// freeing lane sysmem and keeps `tree_live` / `tree_kept` set when the evict fails (e.g.
    /// `boot_dead != 0`); GA100 performs no L2 evict on `destroy_channel`. Full real-tree N6
    /// TLB-before-L2-evict-before-free ordering is verified by
    /// `destroy_channel_orders_tlb_evict_free_on_gb202_and_keeps_ga100_order`.
    #[test]
    fn gb202_destroy_channel_evicts_l2_before_free_and_keeps_tree_on_evict_fault() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7304;
        const GEN: u64 = 0x7304;
        let slot = MAX_SCRUBBERS - 1;
        let mut pci = crate::gsp_bringup::tests::FakePci::default();

        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            guard.prev_l2_evict = Some(
                crate::gsp_bringup::tests::TEST_L2_EVICT_ENABLED.swap(true, Ordering::SeqCst),
            );
            let sess = crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                pci.token(),
                ArchFamily::Blackwell2,
            );
            guard.sess = Some(sess);

            let s = scrubber(slot);
            // 1. Healthy GB202: destroy_channel invokes XAL_EP L2 sysmem evict and clears tree_live.
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.h_client = 0; // skip RM_FREE RPC, focus on DMA/evict teardown path
            s.ring_dma = 1;
            s.tree_live = true;
            s.tree_kept = false;
            assert!(destroy_channel(slot, GPU));
            assert!(
                !pci.bar0_reads.is_empty(),
                "GB202 destroy_channel must run XAL_EP L2 sysmem evict before freeing lane sysmem"
            );
            assert!(!s.tree_live);
            assert!(!s.tree_kept);

            // 2. Evict fault (boot_dead != 0): destroy_channel must NOT free page tree / DMA early.
            let reads_before = pci.bar0_reads.len();
            pci.boot_dead = -5;
            s.session = GEN;
            s.profile = plan::ScrubChipProfile::gb202();
            s.ring_dma = 1;
            s.tree_live = true;
            s.tree_kept = false;
            assert!(destroy_channel(slot, GPU));
            assert_eq!(pci.bar0_reads.len(), reads_before);
            assert!(s.tree_live, "page tree must remain allocated on L2 evict fault");
            assert!(s.tree_kept, "tree_kept must latch on L2 evict fault");
            pci.boot_dead = 0;

            // 3. GA100 control: destroy_channel performs no L2 evict BAR0 reads.
            crate::gsp_bringup::tests::retire_fake_session(guard.sess.take().unwrap());
            let mut ga_pci = crate::gsp_bringup::tests::FakePci::default();
            let ga_sess = crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN + 1,
                ga_pci.token(),
                ArchFamily::Ampere,
            );
            guard.sess = Some(ga_sess);
            s.session = GEN + 1;
            s.profile = plan::ScrubChipProfile::ga100();
            s.ring_dma = 1;
            s.tree_live = true;
            s.tree_kept = false;
            assert!(destroy_channel(slot, GPU));
            assert!(ga_pci.bar0_reads.is_empty());
            assert!(!s.tree_live);
            assert!(!s.tree_kept);
        }
    }

    /// N6 (both chips, real scrub page tree): GB202 issues the TLB invalidate before any L2 evict
    /// BAR0 access and frees page-table pages only after an Ok evict (kept on a failed one); GA100
    /// keeps one TLB invalidate, no evict, then the free.
    #[test]
    fn destroy_channel_orders_tlb_evict_free_on_gb202_and_keeps_ga100_order() {
        use crate::rmapi_node::test_trace::{TraceEvent, TraceSession};
        use core::sync::atomic::AtomicPtr;
        use nv_rs_core::gpu::chip_arch::{
            NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
        };
        static PCI: AtomicPtr<crate::gsp_bringup::tests::FakePci> = AtomicPtr::new(ptr::null_mut());
        static SEQ: std::sync::Mutex<Vec<(u32, usize)>> = std::sync::Mutex::new(Vec::new());
        fn hook(_gpu: u32, esc: u32, _top: &mut [u8], _params: &mut [u8]) -> Option<NvStatus> {
            let p = PCI.load(Ordering::SeqCst);
            let reads = if p.is_null() {
                usize::MAX
            } else {
                unsafe { (*p).bar0_reads.len() }
            };
            SEQ.lock().unwrap_or_else(|e| e.into_inner()).push((esc, reads));
            Some(NvStatus::OK)
        }
        struct OrderCleanup;
        impl Drop for OrderCleanup {
            fn drop(&mut self) {
                PCI.store(ptr::null_mut(), Ordering::SeqCst);
                crate::rmapi_node::test_trace::set_clock_step_ns(0);
            }
        }
        let trace = TraceSession::start();
        let _order_cleanup = OrderCleanup;
        const GPU: u32 = 0x00fe_7399;
        const ROOT: u64 = 0x1_2345_0000;
        const ROOT_CPU: usize = 0xfeed_0000;
        let slot = MAX_SCRUBBERS - 1;
        let mut report = Vec::new();
        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            guard.prev_l2_evict = Some(
                crate::gsp_bringup::tests::TEST_L2_EVICT_ENABLED.swap(true, Ordering::SeqCst),
            );
            crate::gsp_bringup::test_set_forward_escape_hook(Some(hook));
            for case in 0..3u64 {
                let gb = case != 1;
                let mut pci = crate::gsp_bringup::tests::FakePci::default();
                if case == 2 {
                    pci.bar0_reg_values.insert(u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH), 0x05);
                    pci.bar0_reg_values
                        .insert(u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED), 0x8000_0004);
                    crate::rmapi_node::test_trace::set_clock_step_ns(60_000_000);
                }
                PCI.store(&mut pci, Ordering::SeqCst);
                let gen = 0x7399 + case;
                guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                    GPU,
                    gen,
                    pci.token(),
                    if gb { ArchFamily::Blackwell2 } else { ArchFamily::Ampere },
                ));
                crate::uvm_node::test_install_scrub_tree(slot, GPU, ROOT, ROOT_CPU);
                let s = scrubber(slot);
                s.gpu_id = GPU;
                s.session = gen;
                s.clear_channel();
                s.profile = if gb {
                    plan::ScrubChipProfile::gb202()
                } else {
                    plan::ScrubChipProfile::ga100()
                };
                s.h_client = 0;
                s.ring_dma = 1;
                s.tree_live = true;
                s.tree_kept = false;
                SEQ.lock().unwrap_or_else(|e| e.into_inner()).clear();
                let _ = trace.take();
                assert!(destroy_channel(slot, GPU));
                let seq = SEQ.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let ev = trace.take();
                let reads = pci.bar0_reads.len();
                report.push((seq, reads, ev, s.tree_live, s.tree_kept));
                crate::rmapi_node::test_trace::set_clock_step_ns(0);
                if s.tree_live {
                    crate::uvm_node::abandon_scrub_page_tree(slot);
                    s.tree_live = false;
                    s.tree_kept = false;
                }
                PCI.store(ptr::null_mut(), Ordering::SeqCst);
                crate::gsp_bringup::tests::retire_fake_session(guard.sess.take().unwrap());
            }
        }
        let free = TraceEvent::FreePtPage(ROOT_CPU);
        let tlb = TraceEvent::FlushTlb(GPU, ROOT, false);
        let (seq, reads, ev, live, kept) = &report[0];
        assert_eq!(seq.len(), 1, "GB202: exactly one TLB invalidate");
        assert_eq!(seq[0].1, 0, "GB202: TLB invalidate before any L2 evict BAR0 access");
        assert!(*reads > 0, "GB202: the L2 evict ran");
        assert_eq!(ev.iter().filter(|e| **e == tlb).count(), 1);
        assert!(ev.contains(&free) && !*live && !*kept);
        let (seq, reads, ev, live, kept) = &report[1];
        assert_eq!(seq.len(), 1, "GA100: exactly one TLB invalidate");
        assert_eq!(*reads, 0, "GA100: no L2 evict");
        assert_eq!(ev.iter().filter(|e| **e == tlb).count(), 1);
        assert!(ev.contains(&free) && !*live && !*kept);
        let (_seq, _reads, ev, live, kept) = &report[2];
        assert!(!ev.contains(&free), "GB202: no page-table free after a failed evict");
        assert!(*live && *kept);
    }

    /// GSP-RM can still send RC_TRIGGERED for a lane while
    /// `fail_lane` runs STOP_CHANNEL and the TSG free, or while `destroy_channel` runs
    /// STOP_CHANNEL and the client free. The RPC wait hands each such record to
    /// `handle_rc_record`, which asks [`note_rc`] first, so the record must still read as the
    /// lane's. If not, it goes to the gsp_fault ledger, the RC notifier queue and the RC_ERROR
    /// wake under the lane's ChID, which on GB202 is also the ChID of user channels on other
    /// runlists (both scrub lanes and the user GR channel can receive ChID 1 on separate runlists on GB202).
    /// Once GSP-RM confirmed the free, nothing may stay armed: a user channel can take the ChID.
    #[test]
    fn rc_records_during_lane_stop_and_free_still_belong_to_the_lane() {
        use std::sync::Mutex;
        static NOTES: Mutex<Vec<(u32, u32, bool)>> = Mutex::new(Vec::new());
        static TARGET: AtomicU64 = AtomicU64::new(0);
        const GPU: u32 = 0x00fe_7e55;
        const GEN: u64 = 0x7e55;
        const SLOT: usize = MAX_SCRUBBERS - 1;
        fn rpc_with_trailing_rc(
            _gpu: u32,
            esc: u32,
            top: &mut [u8],
            _params: &mut [u8],
        ) -> Option<NvStatus> {
            let rd = |o: usize| u32::from_le_bytes([top[o], top[o + 1], top[o + 2], top[o + 3]]);
            let what = match esc {
                0x29 | 0x2a => rd(0x08),
                _ => 0,
            };
            let t = TARGET.load(Ordering::SeqCst);
            // GSP-RM posts an RC_TRIGGERED for the lane before its reply to this RPC.
            let mine = note_rc(GPU, (t >> 32) as u32, t as u32, 31);
            NOTES.lock().unwrap_or_else(|e| e.into_inner()).push((esc, what, mine));
            Some(NvStatus::OK)
        }
        struct RcMailboxCleanup;
        impl Drop for RcMailboxCleanup {
            fn drop(&mut self) {
                let mut k = 0usize;
                while k < MAX_LANES {
                    RC_HIT[SLOT][k].store(0, Ordering::Relaxed);
                    RC_XID[SLOT][k].store(0, Ordering::Relaxed);
                    k += 1;
                }
                NOTES.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
        }
        let _lock = crate::test_lock::lock();
        let _rc_cleanup = RcMailboxCleanup;
        let mut ring_buf = vec![0u8; plan::rings_bytes(2) as usize];
        let mut userd_buf = vec![0u8; 2 * plan::SCRUB_USERD_BYTES as usize];
        let mut pci = crate::gsp_bringup::tests::FakePci::default();
        let (e4, e5) = (plan::copy_engine_type(4), plan::copy_engine_type(5));
        let (during_fail, during_destroy, after);
        unsafe {
            let mut guard = CeScrubSlotGuard::new(SLOT, GPU);
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                pci.token(),
                ArchFamily::Blackwell2,
            ));
            crate::gsp_bringup::test_set_forward_escape_hook(Some(rpc_with_trailing_rc));
            NOTES.lock().unwrap_or_else(|e| e.into_inner()).clear();
            let s = scrubber(SLOT);
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.state = State::Ready;
            s.h_client = 0xc1e0_7e55;
            s.n_lanes = 2;
            s.ring_cpu = ring_buf.as_mut_ptr();
            s.userd_cpu = userd_buf.as_mut_ptr();
            // Both lanes on ChID 1 of their own runlist, matching GB202 per-runlist ChID assignment.
            for (k, e) in [(0usize, e4), (1usize, e5)] {
                s.lanes[k].state = LaneState::Ready;
                s.lanes[k].ce = 4 + k as u32;
                s.lanes[k].engine_type = e;
                s.lanes[k].chid = 1;
                s.lanes[k].built = true;
                let _ = s.lanes[k].ring.reserve(1).unwrap();
                assert_eq!(s.lanes[k].ring.commit(1, 0x10_0000, u64::MAX), Some(1));
                RC_HIT[SLOT][k].store(0, Ordering::Relaxed);
                RC_XID[SLOT][k].store(0, Ordering::Relaxed);
                RC_CHID[SLOT][k].store(1, Ordering::Relaxed);
                RC_ENGINE[SLOT][k].store(e, Ordering::Relaxed);
                RC_ARMED[SLOT][k].store(1, Ordering::Release);
            }
            RC_GPU[SLOT].store(GPU, Ordering::Release);
            READY_SESSION[SLOT].store(GEN, Ordering::Relaxed);
            READY_MASK[SLOT].store(0b11, Ordering::Relaxed);
            READY_GPU[SLOT].store(GPU, Ordering::Release);

            // Lane 0 times out: fail_lane stops its channel, then frees its TSG and USERD.
            TARGET.store((1u64 << 32) | u64::from(e4), Ordering::SeqCst);
            fail_lane(
                SLOT,
                GPU,
                0,
                LaneFail::Timeout {
                    ticket: 1,
                    sema: 0,
                    host_sema: 0,
                    gp: 0,
                    idle_ms: 0,
                },
            );
            during_fail = core::mem::take(&mut *NOTES.lock().unwrap_or_else(|e| e.into_inner()));
            // Teardown: destroy_channel stops lane 1, then frees the client.
            TARGET.store((1u64 << 32) | u64::from(e5), Ordering::SeqCst);
            let gone = destroy_channel(SLOT, GPU);
            during_destroy =
                core::mem::take(&mut *NOTES.lock().unwrap_or_else(|e| e.into_inner()));
            after = (gone, note_rc(GPU, 1, e4, 31), note_rc(GPU, 1, e5, 31));
        }
        assert!(!during_fail.is_empty() && !during_destroy.is_empty(), "both reach GSP-RM");
        assert!(
            during_fail.iter().chain(during_destroy.iter()).all(|n| n.2),
            "lane RC records sent during STOP_CHANNEL or a free went to user delivery: \
             fail_lane {during_fail:x?}, destroy_channel {during_destroy:x?}"
        );
        assert_eq!(after, (true, false, false), "a lane freed for good must not stay armed");
    }

    /// Row 7: PCI `.shutdown` (`nv_rs_ce_scrub_shutdown_gpu`) stops new submissions and boundedly
    /// waits for in-flight CE scrub rounds (both CE and host semaphores) using sysmem polling only
    /// (zero BAR0 access, zero GSP RPCs):
    /// 1. Lane completes mid-wait (CE sema lands on sleep 1, host sema on sleep 2) -> quiesces
    ///    cleanly (`pending == 0`, `ring.outstanding() == 0`, `READY_GPU == 0`, `State::Retired`).
    /// 2. Wedged lane never advances -> returns cleanly when clock reaches `SHUTDOWN_QUIESCE_WAIT_NS`
    ///    (`pending == 1`, lane marked `Failed` / unconfirmed).
    /// 3. Fatal session -> still waits boundedly (sysmem polling only, zero RPCs).
    #[test]
    fn pci_shutdown_quiesces_inflight_scrub_lanes_bounded_without_bar0_or_rpc() {
        use core::sync::atomic::AtomicPtr;
        static RING_PTR: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());
        static SLEEP_CALLS: AtomicU32 = AtomicU32::new(0);
        static RPC_CALLS: AtomicU32 = AtomicU32::new(0);
        fn advance_semas(_min: u32, _max: u32) {
            let n = SLEEP_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            let base = RING_PTR.load(Ordering::SeqCst);
            if base.is_null() {
                return;
            }
            unsafe {
                if n == 1 {
                    // CE semaphore lands first; host semaphore still behind -> keep waiting.
                    ptr::write_volatile(
                        base.add(plan::SCRUB_CE_SEMA_OFFSET as usize).cast::<u32>(),
                        1,
                    );
                } else if n == 2 {
                    // Host semaphore lands next -> lane fully quiesced.
                    ptr::write_volatile(
                        base.add(plan::SCRUB_HOST_SEMA_OFFSET as usize).cast::<u32>(),
                        1,
                    );
                }
            }
        }
        fn count_sleeps(_min: u32, _max: u32) {
            let n = SLEEP_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 64 {
                // An unbounded wait: land both semaphores so the loop ends and the asserts
                // below fail, instead of hanging the test binary (no gate has a timeout).
                let base = RING_PTR.load(Ordering::SeqCst);
                if !base.is_null() {
                    unsafe {
                        ptr::write_volatile(
                            base.add(plan::SCRUB_CE_SEMA_OFFSET as usize).cast::<u32>(),
                            1,
                        );
                        ptr::write_volatile(
                            base.add(plan::SCRUB_HOST_SEMA_OFFSET as usize).cast::<u32>(),
                            1,
                        );
                    }
                }
            }
        }
        fn forbid_rpc(_gpu: u32, _esc: u32, _top: &mut [u8], _params: &mut [u8]) -> Option<NvStatus> {
            RPC_CALLS.fetch_add(1, Ordering::SeqCst);
            Some(NvStatus::OK)
        }
        struct ShutdownCleanup;
        impl Drop for ShutdownCleanup {
            fn drop(&mut self) {
                RING_PTR.store(ptr::null_mut(), Ordering::SeqCst);
                crate::rmapi_node::test_set_sleep_range_hook(None);
                crate::rmapi_node::test_trace::set_clock_step_ns(0);
            }
        }

        let _lock = crate::test_lock::lock();
        let _cleanup = ShutdownCleanup;
        const GPU: u32 = 0x00fe_739b;
        const GEN: u64 = 0x739b;
        let slot = MAX_SCRUBBERS - 1;
        let mut ring_buf = vec![0u8; plan::SCRUB_RING_BYTES as usize];
        let mut userd_buf = vec![0u8; plan::SCRUB_USERD_BYTES as usize];
        let mut pci = crate::gsp_bringup::tests::FakePci::default();

        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            crate::rmapi_node::test_set_vram_scrub_ce(true, true);
            crate::gsp_bringup::test_set_forward_escape_hook(Some(forbid_rpc));
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                pci.token(),
                ArchFamily::Blackwell2,
            ));

            // Case 1: in-flight round finishes across two sleep ticks (CE sema then host sema).
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.state = State::Ready;
            s.h_client = 0xc1e0_739b;
            s.n_lanes = 1;
            s.ring_cpu = ring_buf.as_mut_ptr();
            s.userd_cpu = userd_buf.as_mut_ptr();
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].ce = 4;
            let _ = s.lanes[0].ring.reserve(1).unwrap();
            assert_eq!(s.lanes[0].ring.commit(1, 0x10_0000, u64::MAX), Some(1));
            READY_SESSION[slot].store(GEN, Ordering::Relaxed);
            READY_MASK[slot].store(1, Ordering::Relaxed);
            READY_GPU[slot].store(GPU, Ordering::Release);

            RING_PTR.store(ring_buf.as_mut_ptr(), Ordering::SeqCst);
            SLEEP_CALLS.store(0, Ordering::SeqCst);
            RPC_CALLS.store(0, Ordering::SeqCst);
            crate::rmapi_node::test_trace::set_clock_step_ns(1_000_000);
            crate::rmapi_node::test_set_sleep_range_hook(Some(advance_semas));

            // Simulate PCI .shutdown mark having already fired (as in pci_driver.c).
            crate::gsp_bringup::nv_rs_gsp_mark_shutdown(GPU);
            let pending = nv_rs_ce_scrub_shutdown_gpu(GPU);
            assert_eq!(pending, 0, "in-flight lane must quiesce once CE and host semas land");
            assert_eq!(SLEEP_CALLS.load(Ordering::SeqCst), 2, "must wait for host sema too");
            assert_eq!(scrubber(slot).lanes[0].ring.outstanding(), 0);
            assert_eq!(READY_GPU[slot].load(Ordering::Acquire), 0);
            assert_eq!(READY_MASK[slot].load(Ordering::Acquire), 0);
            assert!(scrubber(slot).state == State::Retired);
            assert!(pci.bar0_reads.is_empty() && pci.bar0_writes.is_empty());
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);

            // Case 2: wedged lane (semas stuck at 0) exits cleanly at SHUTDOWN_QUIESCE_WAIT_NS.
            ring_buf.fill(0);
            let s = scrubber(slot);
            s.state = State::Ready;
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].confirmed = true;
            s.lanes[0].ring = plan::ScrubRing::new();
            let _ = s.lanes[0].ring.reserve(1).unwrap();
            assert_eq!(s.lanes[0].ring.commit(1, 0x10_0000, u64::MAX), Some(1));
            SLEEP_CALLS.store(0, Ordering::SeqCst);
            crate::rmapi_node::test_trace::set_clock_step_ns(100_000_000);
            crate::rmapi_node::test_set_sleep_range_hook(Some(count_sleeps));
            let pending = nv_rs_ce_scrub_shutdown_gpu(GPU);
            assert_eq!(pending, 1, "wedged lane must return pending=1 after bounded wait");
            assert!(
                (1..=6).contains(&SLEEP_CALLS.load(Ordering::SeqCst)),
                "must bound sleeps to SHUTDOWN_QUIESCE_WAIT_NS"
            );
            assert!(scrubber(slot).lanes[0].state == LaneState::Failed);
            assert!(!scrubber(slot).lanes[0].confirmed);
            assert!(pci.bar0_reads.is_empty() && pci.bar0_writes.is_empty());
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);

            // Case 3: a fatal session is still waited for, boundedly, with zero RPCs.
            ring_buf.fill(0);
            let s = scrubber(slot);
            s.state = State::Ready;
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].ring = plan::ScrubRing::new();
            let _ = s.lanes[0].ring.reserve(1).unwrap();
            assert_eq!(s.lanes[0].ring.commit(1, 0x10_0000, u64::MAX), Some(1));
            crate::gsp_bringup::tests::set_fake_session_fatal(guard.sess.unwrap(), true);
            SLEEP_CALLS.store(0, Ordering::SeqCst);
            let pending = nv_rs_ce_scrub_shutdown_gpu(GPU);
            assert_eq!(pending, 1);
            assert!(
                (1..=6).contains(&SLEEP_CALLS.load(Ordering::SeqCst)),
                "a fatal session must still be waited for, boundedly"
            );
            assert!(pci.bar0_reads.is_empty() && pci.bar0_writes.is_empty());
            assert_eq!(RPC_CALLS.load(Ordering::SeqCst), 0);
        }
    }

    /// Row 2 (M04/M05) + Row 6 (M06):
    /// - Event 21 (`LOG_LANE_READY`) packs BOTH CE semaphore (hi32) and host semaphore (lo32).
    /// - Event 6 (`LOG_TIMEOUT`) packs BOTH CE semaphore (hi32) and host semaphore (lo32).
    /// - On GB202 (`userd_has_gp_get == false`), `watch_lane` ignores `USERD_GP_GET` (`0x88`) and
    ///   `check_lane` timeout logs `GP_GET = 0xffffffff`, while GA100 reads `USERD_GP_GET`.
    #[test]
    fn row2_and_row6_lane_ready_and_timeout_log_host_sema_and_skip_gb202_gp_get() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7305;
        const GEN: u64 = 0x7305;
        let slot = MAX_SCRUBBERS - 1;
        let mut ring_mem = [0u8; plan::SCRUB_RING_BYTES as usize];
        let mut userd_mem = [0u8; plan::SCRUB_USERD_BYTES as usize];
        let mut pci = crate::gsp_bringup::tests::FakePci::default();

        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                pci.token(),
                ArchFamily::Blackwell2,
            ));
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.h_client = 0; // avoid RM_FREE RPC inside fail_lane
            s.n_lanes = 1;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.lanes[0].ce = 4;
            s.lanes[0].state = LaneState::Up;
            s.lanes[0].max_launch = 256u64 << 20;
            s.lanes[0].rate = 145_840;

            // M04: event 21 (LOG_LANE_READY) must log both ce_sema (hi32) and host_sema (lo32).
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_CE_SEMA_OFFSET), 0x0000_0004);
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_HOST_SEMA_OFFSET), 0x0000_0005);
            crate::rmapi_node::test_clear_ce_scrub_logs();
            log_lane_ready(GPU, s, 0, true);
            let ready_logs = crate::rmapi_node::test_take_ce_scrub_logs();
            assert_eq!(ready_logs.len(), 1);
            let (ev, g, a, b, c, d) = ready_logs[0];
            assert_eq!((ev, g, a), (LOG_LANE_READY, GPU, 4));
            assert_eq!(b >> 63, 1, "full_readback bit must be set");
            assert_eq!(b & 0x7fff_ffff_ffff_ffff, 256u64 << 20);
            assert_eq!(c, (0x04u64 << 32) | 0x05u64, "M04: event 21 must carry ce_sema << 32 | host_sema");
            assert_eq!(d, 145_840);

            // M06 (GB202 watch_lane): non-zero sentinel at USERD_GP_GET (0x88) must NOT be read
            // or count as movement on GB202.
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_CE_SEMA_OFFSET), 0);
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_HOST_SEMA_OFFSET), 0);
            ptr::write_volatile(userd_word(s, 0, plan::USERD_GP_GET), 0x1357_9bdf);
            ptr::write_volatile(userd_word(s, 0, plan::USERD_GP_PUT), 0x0000_0007);
            s.lanes[0].seen_sema = 0;
            s.lanes[0].seen_get = 0;
            s.lanes[0].seen_ns = 0;
            watch_lane(s, 0, 1_000_000);
            assert_eq!(s.lanes[0].seen_get, 0, "M06: GB202 watch_lane must not read USERD_GP_GET");
            assert_eq!(s.lanes[0].seen_ns, 0, "M06: GB202 GP_GET sentinel must not update seen_ns");

            // M05 + M06 (GB202 timeout): event 6 carries ce_sema << 32 | host_sema AND GP_GET = 0xffffffff.
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_CE_SEMA_OFFSET), 0x0000_0011);
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_HOST_SEMA_OFFSET), 0x0000_0022);
            s.lanes[0].seen_sema = (0x11u64 << 32) | 0x22u64;
            s.lanes[0].seen_ns = 0;
            s.lanes[0].ring.last = 0x11;
            s.lanes[0].ring.done = 0x11;
            let (_first, ticket) = s.lanes[0].ring.reserve(1).unwrap();
            assert_eq!(s.lanes[0].ring.commit(1, 0x10_0000, 100), Some(ticket));
            crate::rmapi_node::test_clear_ce_scrub_logs();
            assert!(!check_lane(slot, GPU, 0, 500));
            let to_logs = crate::rmapi_node::test_take_ce_scrub_logs();
            let timeout = to_logs
                .iter()
                .find(|e| e.0 == LOG_TIMEOUT)
                .expect("expected LOG_TIMEOUT event 6");
            assert_eq!(timeout.2, ticket);
            assert_eq!(
                timeout.4,
                (0x11u64 << 32) | 0x22u64,
                "M05: event 6 must carry ce_sema << 32 | host_sema"
            );
            assert_eq!(
                timeout.5,
                (0xffff_ffffu64 << 32) | 0x07u64,
                "M06: GB202 timeout must report GP_GET=0xffffffff and real GP_PUT"
            );

            // Positive control (GA100): watch_lane DOES read USERD_GP_GET and timeout logs it.
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::ga100();
            s.h_client = 0;
            s.n_lanes = 1;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.lanes[0].ce = 2;
            s.lanes[0].state = LaneState::Up;
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_CE_SEMA_OFFSET), 0x0000_0011);
            ptr::write_volatile(lane_word(s, 0, plan::SCRUB_HOST_SEMA_OFFSET), 0x0000_0022);
            ptr::write_volatile(userd_word(s, 0, plan::USERD_GP_GET), 0x1357_9bdf);
            ptr::write_volatile(userd_word(s, 0, plan::USERD_GP_PUT), 0x0000_0007);
            s.lanes[0].seen_sema = (0x11u64 << 32) | 0x22u64;
            s.lanes[0].seen_get = 0;
            s.lanes[0].seen_ns = 0;
            watch_lane(s, 0, 1_000_000);
            assert_eq!(s.lanes[0].seen_get, 0x1357_9bdf, "GA100 must read USERD_GP_GET");
            assert_eq!(s.lanes[0].seen_ns, 1_000_000);
            s.lanes[0].ring.last = 0x11;
            s.lanes[0].ring.done = 0x11;
            let (_f2, ticket2) = s.lanes[0].ring.reserve(1).unwrap();
            assert_eq!(s.lanes[0].ring.commit(1, 0x10_0000, 100), Some(ticket2));
            crate::rmapi_node::test_clear_ce_scrub_logs();
            assert!(!check_lane(slot, GPU, 0, 500));
            let ga_logs = crate::rmapi_node::test_take_ce_scrub_logs();
            let ga_to = ga_logs
                .iter()
                .find(|e| e.0 == LOG_TIMEOUT)
                .expect("expected GA100 LOG_TIMEOUT");
            assert_eq!(ga_to.4, (0x11u64 << 32) | 0x22u64);
            assert_eq!(ga_to.5, (0x1357_9bdfu64 << 32) | 0x07u64);
        }
    }

    /// Row 11 (M10 + GA100 USERD parity) + Event 17 doorbell refusal detail:
    /// - On GA100, `submit_lane` writes only `USERD.GPPut` (`0x8c`, leaving all other USERD bytes
    ///   zero), emits 24-word GA100 pushbuffer + GPFIFO entry, performs ZERO `GP_PUT` readbacks
    ///   (M10), and writes a single BAR0 doorbell with zero BAR0 reads.
    /// - On GB202 (`vram_scrub_ce_gb202=1`), `submit_lane` emits 25-word GB202 pushbuffer +
    ///   GPFIFO entry, performs 1 `GP_PUT` readback, reads `TIME_0`, and rings doorbell.
    /// - When the doorbell is refused (`boot_dead != 0`), event 17 (`LOG_LANE_FAILED`) carries
    ///   `why::DOORBELL` with exact `doorbell_refuse::BOOT_DEAD` detail (`0x9`).
    #[test]
    fn row11_submit_lane_preserves_ga100_userd_no_readback_and_logs_doorbell_reason() {
        use nv_rs_core::gpu::ce_scrub_channel::doorbell_refuse;
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_7306;
        const GEN: u64 = 0x7306;
        const GA_TOKEN: u32 = 0x0002_0005;
        const GB_TOKEN: u32 = 0x400d_0003;
        let time0 = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x80;
        let doorbell = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x90;
        let slot = MAX_SCRUBBERS - 1;
        let mut ring_mem = [0u8; plan::SCRUB_RING_BYTES as usize];
        let mut userd_mem = [0u8; plan::SCRUB_USERD_BYTES as usize];

        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            crate::rmapi_node::test_seed_ce_scrub_fb_bounds(
                GPU,
                0x0020_0000,
                0x0fff_ffff,
                0x2000_0000,
            );

            // 1. GA100 submit_lane: USERD parity + ZERO GP_PUT readbacks (M10).
            let mut ga_pci = crate::gsp_bringup::tests::FakePci::default();
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                ga_pci.token(),
                ArchFamily::Ampere,
            ));
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::ga100();
            s.h_client = 0xc1e0_5c06;
            s.n_lanes = 1;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.lanes[0].ce = 2;
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].token = GA_TOKEN;

            TEST_GP_PUT_READBACKS.store(0, Ordering::SeqCst);
            let ticket = submit_lane(slot, GPU, 0, &[(0x0020_0000, 0x0010_0000)], 0x1000_0000)
                .ok()
                .expect("GA100 submit_lane must succeed");
            assert_eq!(ticket, 1);
            assert_eq!(
                TEST_GP_PUT_READBACKS.load(Ordering::SeqCst),
                0,
                "M10: GA100 submit_lane must not read back USERD.GPPut"
            );
            assert_eq!(
                ptr::read_volatile(userd_word(s, 0, plan::USERD_GP_PUT).cast_const()),
                1
            );
            // Every USERD byte outside GP_PUT (0x8c..0x90) stays 0 (GA100 USERD layout invariant).
            for (idx, &byte) in userd_mem.iter().enumerate() {
                if !(0x8c..0x90).contains(&idx) {
                    assert_eq!(byte, 0, "unexpected non-zero GA100 USERD byte at +{idx:#x}");
                }
            }
            let mut exp_ga_pb = [0u32; plan::SCRUB_PB_BLOCK_MAX_WORDS];
            let launch = plan::ScrubLaunch {
                dst_pa: 0x0020_0000,
                bytes: 0x0010_0000,
                index: 0,
                last: true,
            };
            let ga_n = plan::encode_lane_scrub_block_for_profile(
                &plan::ScrubChipProfile::ga100(),
                0,
                &launch,
                0,
                1,
                &mut exp_ga_pb,
            )
            .unwrap();
            assert_eq!(ga_n, 24);
            let pb0 = lane_word(s, 0, plan::pb_block_offset(0));
            for w in 0..ga_n {
                assert_eq!(ptr::read_volatile(pb0.add(w).cast_const()), exp_ga_pb[w]);
            }
            let gpe0 = lane_word(s, 0, plan::gpfifo_entry_offset(0));
            let got_gp = u64::from(ptr::read_volatile(gpe0.cast_const()))
                | (u64::from(ptr::read_volatile(gpe0.add(1).cast_const())) << 32);
            assert_eq!(got_gp, plan::lane_scrub_gp_entry(0, 0, 24).unwrap());
            assert!(ga_pci.bar0_reads.is_empty());
            assert_eq!(ga_pci.bar0_writes, [(doorbell, GA_TOKEN)]);
            assert_eq!(
                crate::gsp_bringup::session_doorbell_t0_disambig(GPU),
                0,
                "GA100 doorbells never count t0_disambig"
            );

            // 2. GB202 submit_lane: 25-word block, 1 GP_PUT readback, TIME_0 read + doorbell write.
            crate::gsp_bringup::tests::retire_fake_session(guard.sess.take().unwrap());
            let mut gb_pci = crate::gsp_bringup::tests::FakePci::default();
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN + 1,
                gb_pci.token(),
                ArchFamily::Blackwell2,
            ));
            crate::rmapi_node::test_set_vram_scrub_ce(true, true);
            ring_mem.fill(0);
            userd_mem.fill(0);
            s.session = GEN + 1;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.h_client = 0xc1e0_5c06;
            s.n_lanes = 1;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.lanes[0].ce = 4;
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].token = GB_TOKEN;

            TEST_GP_PUT_READBACKS.store(0, Ordering::SeqCst);
            let gb_ticket = submit_lane(slot, GPU, 0, &[(0x0020_0000, 0x0010_0000)], 0x1000_0000)
                .ok()
                .expect("GB202 submit_lane must succeed");
            assert_eq!(gb_ticket, 1);
            assert_eq!(TEST_GP_PUT_READBACKS.load(Ordering::SeqCst), 1);
            let gpe0 = lane_word(s, 0, plan::gpfifo_entry_offset(0));
            let got_gb_gp = u64::from(ptr::read_volatile(gpe0.cast_const()))
                | (u64::from(ptr::read_volatile(gpe0.add(1).cast_const())) << 32);
            assert_eq!(
                got_gb_gp,
                plan::lane_scrub_gp_entry_for_profile(&plan::ScrubChipProfile::gb202(), 0, 0, 25)
                    .unwrap()
            );
            assert_eq!(gb_pci.bar0_reads, [time0]);
            assert_eq!(gb_pci.bar0_writes, [(doorbell, GB_TOKEN)]);

            // 3. Refused doorbell (boot_dead != 0): event 17 carries doorbell_refuse::BOOT_DEAD.
            gb_pci.boot_dead = -5;
            crate::rmapi_node::test_clear_ce_scrub_logs();
            let res = submit_lane(slot, GPU, 0, &[(0x0020_0000, 0x0010_0000)], 0x1000_0000);
            assert!(matches!(res, Err(SubmitError::Failed)));
            let logs = crate::rmapi_node::test_take_ce_scrub_logs();
            let ev17 = logs
                .iter()
                .find(|e| e.0 == LOG_LANE_FAILED)
                .expect("expected LOG_LANE_FAILED event 17");
            assert_eq!(ev17.3 >> 32, why::DOORBELL);
            assert_eq!(
                ev17.3 & 0xffff_ffff,
                u64::from(doorbell_refuse::BOOT_DEAD),
                "event 17 detail must record exact doorbell refusal reason"
            );
        }
    }

    /// Row 7 (DL2): once PCI `.shutdown` marks the GPU (`nv_rs_gsp_mark_shutdown`), any
    /// concurrent `submit_lane` refuses before writing USERD or ringing the doorbell so it does
    /// not trip the breaker or clear `h_client`/`ring_cpu`, leaving `nv_rs_ce_scrub_shutdown_gpu`
    /// free to poll and boundedly quiesce rounds already in flight.
    #[test]
    fn submit_lane_refuses_after_shutdown_mark_and_preserves_inflight_quiesce() {
        static SLEEPS: AtomicU32 = AtomicU32::new(0);
        static RPCS: AtomicU32 = AtomicU32::new(0);
        fn count_sleeps(_min: u32, _max: u32) {
            SLEEPS.fetch_add(1, Ordering::SeqCst);
        }
        fn gpu_is_lost(_gpu: u32, _esc: u32, _top: &mut [u8], _params: &mut [u8]) -> Option<NvStatus> {
            // What forward_escape answers once .shutdown marked the session (NV_ERR_GPU_IS_LOST).
            RPCS.fetch_add(1, Ordering::SeqCst);
            Some(NvStatus(0x0f))
        }
        struct ProbeCleanup;
        impl Drop for ProbeCleanup {
            fn drop(&mut self) {
                crate::rmapi_node::test_set_sleep_range_hook(None);
                crate::rmapi_node::test_trace::set_clock_step_ns(0);
            }
        }
        let _lock = crate::test_lock::lock();
        let _cleanup = ProbeCleanup;
        const GPU: u32 = 0x00fe_739c;
        const GEN: u64 = 0x739c;
        const TOKEN0: u32 = 0x400d_0003;
        const TOKEN1: u32 = 0x400e_0004;
        let slot = MAX_SCRUBBERS - 1;
        let mut ring_mem = vec![0u8; 2 * plan::SCRUB_RING_BYTES as usize];
        let mut userd_mem = vec![0u8; 2 * plan::SCRUB_USERD_BYTES as usize];
        let mut pci = crate::gsp_bringup::tests::FakePci::default();
        unsafe {
            let mut guard = CeScrubSlotGuard::new(slot, GPU);
            crate::rmapi_node::test_seed_ce_scrub_fb_bounds(GPU, 0x0020_0000, 0x0fff_ffff, 0x2000_0000);
            crate::rmapi_node::test_set_vram_scrub_ce(true, true);
            guard.sess = Some(crate::gsp_bringup::tests::install_fake_session(
                GPU,
                GEN,
                pci.token(),
                ArchFamily::Blackwell2,
            ));
            crate::gsp_bringup::test_set_forward_escape_hook(Some(gpu_is_lost));
            let s = scrubber(slot);
            s.gpu_id = GPU;
            s.session = GEN;
            s.clear_channel();
            s.profile = plan::ScrubChipProfile::gb202();
            s.state = State::Ready;
            s.h_client = 0xc1e0_739c;
            s.n_lanes = 2;
            s.ring_cpu = ring_mem.as_mut_ptr();
            s.userd_cpu = userd_mem.as_mut_ptr();
            s.lanes[0].ce = 4;
            s.lanes[0].state = LaneState::Ready;
            s.lanes[0].token = TOKEN0;
            s.lanes[1].ce = 5;
            s.lanes[1].state = LaneState::Ready;
            s.lanes[1].token = TOKEN1;
            READY_SESSION[slot].store(GEN, Ordering::Relaxed);
            READY_MASK[slot].store(3, Ordering::Relaxed);
            READY_GPU[slot].store(GPU, Ordering::Release);

            // Before .shutdown: lane 0 takes a round and its doorbell rings.
            let t0 = submit_lane(slot, GPU, 0, &[(0x0020_0000, 0x0010_0000)], 0x1000_0000)
                .ok()
                .expect("lane 0 submit before .shutdown");
            assert_eq!(t0, 1);
            assert_eq!(RPCS.load(Ordering::SeqCst), 0);

            // pci_driver.c nv_rs_shutdown, step 2: the mark.
            crate::gsp_bringup::nv_rs_gsp_mark_shutdown(GPU);

            // The submitter that was running when the mark landed submits once more, on lane 1.
            let res = submit_lane(slot, GPU, 1, &[(0x0030_0000, 0x0010_0000)], 0x1000_0000);
            let refused_at_doorbell = matches!(res, Err(SubmitError::Failed));
            let rpcs_after_refusal = RPCS.load(Ordering::SeqCst);

            // Lane 0's round is still in flight: neither semaphore reached ticket 1.
            let ce0 = ptr::read_volatile(
                ring_mem.as_ptr().add(plan::SCRUB_CE_SEMA_OFFSET as usize).cast::<u32>(),
            );
            let host0 = ptr::read_volatile(
                ring_mem.as_ptr().add(plan::SCRUB_HOST_SEMA_OFFSET as usize).cast::<u32>(),
            );
            assert_eq!((ce0, host0), (0, 0));

            // nv_rs_rmapi_node_gpu_shutdown: the quiesce.
            SLEEPS.store(0, Ordering::SeqCst);
            crate::rmapi_node::test_trace::set_clock_step_ns(100_000_000);
            crate::rmapi_node::test_set_sleep_range_hook(Some(count_sleeps));
            let pending = nv_rs_ce_scrub_shutdown_gpu(GPU);
            let sleeps = SLEEPS.load(Ordering::SeqCst);
            let sc = scrubber(slot);
            assert!(matches!(res, Err(SubmitError::Refused)));
            assert!(!refused_at_doorbell);
            assert_eq!(rpcs_after_refusal, 0, "post-mark submit must send zero RPCs");
            assert_eq!(sc.h_client, 0xc1e0_739c, "client must stay intact for quiesce");
            assert!(!sc.ring_cpu.is_null(), "ring mapping must stay intact for quiesce");
            assert!(sc.lanes[0].state == LaneState::Failed && !sc.lanes[0].confirmed);
            assert_eq!(pending, 1, "quiesce must observe lane 0 in flight");
            assert!(
                (1..=6).contains(&sleeps),
                "quiesce must run a bounded wait while lane 0 is in flight (sleeps={sleeps})"
            );
        }
    }
}
