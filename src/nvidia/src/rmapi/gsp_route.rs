//! CPU-RM vs GSP-RM routing and handle tracking for Turing-Blackwell live GSP sessions.
//!
//! Stock 580.178.04 splits RM API traffic cleanly between host CPU-RM and per-GPU GSP-RM:
//! - Control-node system escapes (`CHECK_VERSION_STR`, `CARD_INFO`, `SYS_PARAMS`,
//!   `ATTACH_GPUS_TO_FD`, `NUMA_INFO`, `WAIT_OPEN_COMPLETE`, `REGISTER_FD`, OS events)
//!   stay on the host.
//! - Root client allocation (`NV01_ROOT_CLIENT`, classes `0x0`, `0x1`, `0x41`) runs in
//!   CPU-RM first so the host owns handle generation and client validation. `ALLOC_ROOT`
//!   is mirrored lazily to each GSP-RM session the first time that client targets that GPU,
//!   matching `rpcAllocShareDevice_v03_00` in 580.178.04 `rpc.c`.
//! - Client-level controls (`NV0000_CTRL_CMD_*`, where `hObject == hClient` or
//!   `(cmd >> 16) == 0`) stay in CPU-RM because GSP-RM only knows its own GPU, not host
//!   PCI topology (`PROBED_IDS`, `ATTACHED_IDS`, `ID_INFO`, `GET_PCI_INFO`, `BUILD_VERSION`).
//! - Device (`0x0080`), Subdevice (`0x2080`), and BAR0 register-window classes
//!   (`0xc361`/`0xc461`/`0xc561`/`0xc661`/`0x90e6`) are tracked in both CPU-RM (for
//!   access control, handle resolution, and `NV_ESC_RM_MAP_MEMORY` / `mmap`) and GSP-RM.
//! - All other GPU-scoped object allocs, controls, frees, dups, and DMA mappings under a
//!   live GSP-RM GPU route directly to GSP-RM and never fall through to the Volta tables.

use crate::gpu::gsp_cuda_mem_580::{
    self, class_id, ChannelAllocParamsView, MemoryAllocParamsView,
};
use crate::rmapi::client::{UserWrite, UserWrites};
use crate::rmapi::node::max_params_for_abi;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Maximum `(gpu_id, hClient)` mirrored root pairs tracked concurrently.
pub const MAX_GSP_CLIENTS: usize = 512;
/// Maximum `(hClient, hObject) -> (gpu_id, hClass)` GSP-owned handles tracked concurrently.
pub const MAX_GSP_OBJECTS: usize = 32768;
/// Maximum distinct GSP-RM GPUs a single client can target concurrently.
pub const MAX_CLIENT_GPUS: usize = 8;
/// Maximum GSP-tracked memory allocations (VIDMEM `0x40` + host sysmem `0x3e`/`0x71`).
pub const MAX_GSP_MEMORIES: usize = 16384;
/// Maximum GSP-tracked GPFIFO channels (`0xc56f` etc.) for UVM channel retention.
pub const MAX_GSP_CHANNELS: usize = 2048;
/// Maximum GSP-tracked TSG channel groups (`0xa06c`) with promoted fault method buffers.
pub const MAX_GSP_TSGS: usize = 1024;
/// Maximum GSP-tracked `0x90f1` VA spaces for UVM `SET_PAGE_DIRECTORY` / `UNSET_PAGE_DIRECTORY`.
pub const MAX_GSP_VASPACES: usize = 1024;
/// Maximum GSP-tracked `0x2080` subdevice-to-device ancestry links.
pub const MAX_GSP_SUBDEVICES: usize = 1024;
/// Maximum active BAR1 CPU mappings of GSP-owned `0x40` video memory objects.
pub const MAX_GSP_BAR1_MAPS: usize = 1024;
/// Maximum concurrent CPU-RM contiguous `0x40` VIDMEM allocations tracked per driver.
pub const MAX_GSP_FB_ALLOCS: usize = 16384;

/// NVOS21/NVOS64 root client classes.
pub const CLASS_DEVICE: u32 = 0x0080;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
/// `NV2080_CTRL_CMD_GPU_GET_NAME_STRING` (`ctrl2080gpu.h:318`).
pub const CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
/// `NV2080_CTRL_CMD_GPU_GET_GID_INFO` (`ctrl2080gpu.h:1775`, 16-byte binary UUID capture for UVM).
pub const CMD_GPU_GET_GID_INFO_580: u32 = 0x2080_014a;
/// Legacy alias kept for existing callers/tests.
pub const CMD_GPU_GET_GID_INFO: u32 = 0x2080_0110;
/// `RM_USER_SHARED_DATA` (`gpu_user_shared_data.c:77`, 100% CPU-RM local).
pub const CLASS_USER_SHARED_DATA: u32 = 0x00de;
/// `NV50_P2P` (100% CPU-RM local).
pub const CLASS_P2P: u32 = 0x503b;
/// `NV50_THIRD_PARTY_P2P` (100% CPU-RM local).
pub const CLASS_THIRD_PARTY_P2P: u32 = 0x503c;
/// `FERMI_VASPACE_A` (mirrored in both local CPU-RM and GSP-RM).
pub const CLASS_FERMI_VASPACE_A: u32 = 0x90f1;
/// `NV50_MEMORY_VIRTUAL` (GSP-tracked virtual memory reservation).
pub const CLASS_NV50_MEMORY_VIRTUAL: u32 = 0x50a0;
/// `NV_ESC_RM_ALLOC` top-level `NVOS64_PARAMETERS` byte length.
pub const NVOS64_LEN: usize = 0x30;

/// Metadata for a memory allocation associated with a live GSP-RM session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspMemoryMeta {
    pub client: u32,
    pub object: u32,
    pub gpu_id: u32,
    pub class: u32,
    pub is_video: bool,
    pub gpu_cacheable: bool,
    pub gsp_registered: bool,
    pub pte_kind: u8,
    pub phys_or_token: u64,
    pub bar1_offset: u64,
    pub size: u64,
    /// Owning `0x503c` `NV50_THIRD_PARTY_P2P` handle when registered via `0x503c_0104` (`0` = none).
    pub p2p_owner: u32,
    /// Parent device handle (`h_parent`) stored for deferred `ALLOC_MEMORY` (`0x81`/`0x82`) registration.
    pub h_device: u32,
    /// `NVOS02` flags computed at allocation time for deferred GSP-RM registration.
    pub os02_flags: u32,
    /// True when this route entry holds its own retained OS sysmem refcount (e.g. `0x34` dup
    /// of a `0x3e`/`0x71` object without a matching `node.classes.memory` entry).
    pub owns_os_ref: bool,
    /// True when this route entry holds an independent `GSP_FB_ALLOC` VRAM pin (e.g. `0x3d06`/`0x3d0c`
    /// POSIX FD import or `0x34` dup of a VRAM allocation), released on free/client teardown.
    pub owns_vram_pin: bool,
    /// True when the allocation/handle was created read-only (`NVOS02_FLAGS` bit 21 or RO `0x71`).
    pub read_only: bool,
    /// True only for VMM/POSIX-FD or cross-GPU sysmem imports (never same-GPU `0x34` dups, `dF3`).
    pub is_vmm_import: bool,
}

const _: () = assert!(core::mem::size_of::<GspMemoryMeta>() == 64);

impl GspMemoryMeta {
    pub const EMPTY: Self = Self {
        client: 0,
        object: 0,
        gpu_id: 0,
        class: 0,
        is_video: false,
        gpu_cacheable: false,
        gsp_registered: false,
        pte_kind: 0,
        phys_or_token: 0,
        bar1_offset: 0,
        size: 0,
        p2p_owner: 0,
        h_device: 0,
        os02_flags: 0,
        owns_os_ref: false,
        owns_vram_pin: false,
        read_only: false,
        is_vmm_import: false,
    };
}

/// Default `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` index when
/// `NVC36F_CTRL_CMD_GPFIFO_SET_WORK_SUBMIT_TOKEN_NOTIF_INDEX` (`0xc36f_010a`) is not called.
pub const DEFAULT_WORK_SUBMIT_NOTIF_INDEX: u32 = 1;

/// Composite key for per-runlist channel RAM (`bUsePerRunlistChram = NV_TRUE` on Blackwell).
/// On GB10x/GB20x, independent runlists can allocate identical `chid` values (e.g. `chid = 0`
/// on both GR0 and CE0), so host channel and USERD lookups must include `runlist_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PerRunlistChramKey {
    pub gpu_id: u32,
    pub runlist_id: u32,
    pub chid: u32,
}

/// Computes `(userd_page_index, userd_byte_offset_in_page)` for `chid` within a per-runlist
/// 4 KiB USERD page array (`NV_RAMUSERD_SIZE = 512` bytes, 8 channels per 4 KiB page).
#[inline]
pub const fn userd_slot_within_page(chid: u32) -> (u32, u32) {
    (chid / 8, (chid % 8) * 512)
}

/// Metadata for a GSP-owned GPFIFO channel (`0xc56f` on GA100, `0xca6f` on GB202) exposed to UVM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspChannelMeta {
    pub client: u32,
    pub object: u32,
    pub gpu_id: u32,
    pub class: u32,
    pub tsg_handle: u32,
    pub vaspace_handle: u32,
    pub engine_type: u32,
    pub runlist_id: u32,
    pub chid: u32,
    pub inst_phys: u64,
    /// Physical address of this channel's 512-byte USERD window (`userdMem` base).
    pub userd_phys: u64,
    pub h_object_error: u32,
    pub work_submit_notif_index: u32,
    /// Verbatim GSP-returned `workSubmitToken` (preserves bit 30 on GB202), or `NO_WORK_SUBMIT_TOKEN`.
    pub work_submit_token: u32,
    /// Session DMA handles owned by this channel (`0` = none), freed on channel free/teardown.
    pub dma_inst: u64,
    pub dma_userd: u64,
    pub dma_mthdbuf: u64,
    /// Pinned caller-supplied USERD backing allocation (`userd_backing == 0` when using fallback `dma_userd`).
    pub userd_is_video: bool,
    pub userd_gpu_id: u32,
    pub userd_backing: u64,
    /// Packed channel boolean flags (`FLAG_CHID_HW`, `FLAG_NOTIF_SYSMEM_ON_GSP`,
    /// `FLAG_NOTIF_IS_VIDEO`, `FLAG_ECC_NOTIF_IS_VIDEO`, `FLAG_ERR_NOTIF_ON_GSP`). Packing
    /// these keeps `size_of::<GspChannelMeta>() <= 128` so kernel codegen lowers copies
    /// inline without emitting external `memcpy@GOTPCREL` relocations (S15).
    pub flags: u8,
    /// Pinned backing of the error notifier forwarded to GSP-RM (`notif_backing == 0`: none).
    pub notif_gpu_id: u32,
    pub notif_backing: u64,
    /// Pinned backing of the ECC notifier forwarded to GSP-RM when it is another handle than
    /// the error notifier (`ecc_notif_backing == 0`: none).
    pub ecc_notif_gpu_id: u32,
    pub ecc_notif_backing: u64,
}

const _: () = assert!(core::mem::size_of::<GspChannelMeta>() <= 128);

impl GspChannelMeta {
    /// Sentinel value indicating no authoritative GSP `workSubmitToken` has been recorded yet.
    pub const NO_WORK_SUBMIT_TOKEN: u32 = u32::MAX;

    /// `chid` is a hardware ChID (CPU-RM chosen or decoded from a GSP workSubmitToken).
    pub const FLAG_CHID_HW: u8 = 1 << 0;
    /// GSP-RM holds this channel's SYSMEM error/ECC notifier (CPU-RM computes workSubmitToken).
    pub const FLAG_NOTIF_SYSMEM_ON_GSP: u8 = 1 << 1;
    /// Error notifier pinned backing resides in video memory (`true`) vs sysmem (`false`).
    pub const FLAG_NOTIF_IS_VIDEO: u8 = 1 << 2;
    /// ECC notifier pinned backing resides in video memory (`true`) vs sysmem (`false`).
    pub const FLAG_ECC_NOTIF_IS_VIDEO: u8 = 1 << 3;
    /// GSP-RM holds this channel's error notifier: the `GSP_RM_ALLOC` that allocated the channel
    /// carried it (an FBMEM one always, a SYSMEM one only when registered and sent with a
    /// CPU-owned ChID, [`NotifierSlots::sent`](gsp_cuda_mem_580::NotifierSlots::sent)), so
    /// GSP-RM writes it when it RCs the channel (`kernel_rc_notification.c:85-90, 353-363`).
    /// Clear for a channel without an error notifier, and for one whose SYSMEM notifier stayed
    /// off GSP (every user channel of a GPU without CPU-owned ChIDs, such as GB202).
    pub const FLAG_ERR_NOTIF_ON_GSP: u8 = 1 << 4;

    #[inline]
    pub const fn pack_flags(
        chid_hw: bool,
        notif_sysmem_on_gsp: bool,
        notif_is_video: bool,
        ecc_notif_is_video: bool,
    ) -> u8 {
        (if chid_hw { Self::FLAG_CHID_HW } else { 0 })
            | (if notif_sysmem_on_gsp { Self::FLAG_NOTIF_SYSMEM_ON_GSP } else { 0 })
            | (if notif_is_video { Self::FLAG_NOTIF_IS_VIDEO } else { 0 })
            | (if ecc_notif_is_video { Self::FLAG_ECC_NOTIF_IS_VIDEO } else { 0 })
    }

    #[inline]
    pub const fn chid_hw(&self) -> bool {
        (self.flags & Self::FLAG_CHID_HW) != 0
    }

    #[inline]
    pub fn set_chid_hw(&mut self, v: bool) {
        if v {
            self.flags |= Self::FLAG_CHID_HW;
        } else {
            self.flags &= !Self::FLAG_CHID_HW;
        }
    }

    #[inline]
    pub const fn notif_sysmem_on_gsp(&self) -> bool {
        (self.flags & Self::FLAG_NOTIF_SYSMEM_ON_GSP) != 0
    }

    #[inline]
    pub const fn notif_is_video(&self) -> bool {
        (self.flags & Self::FLAG_NOTIF_IS_VIDEO) != 0
    }

    #[inline]
    pub const fn ecc_notif_is_video(&self) -> bool {
        (self.flags & Self::FLAG_ECC_NOTIF_IS_VIDEO) != 0
    }

    /// [`Self::FLAG_ERR_NOTIF_ON_GSP`]: GSP-RM holds (and writes) this channel's error notifier.
    #[inline]
    pub const fn err_notif_on_gsp(&self) -> bool {
        (self.flags & Self::FLAG_ERR_NOTIF_ON_GSP) != 0
    }

    /// Whether CPU-RM writes this channel's error notifier when an `RC_TRIGGERED` record names
    /// it, under `rc_notifier_cpu_write` `mode`: [`RC_CPU_WRITE_ALL`] every channel,
    /// [`RC_CPU_WRITE_AUTO`] only one whose error notifier GSP-RM does not hold,
    /// [`RC_CPU_WRITE_OFF`] (and any other value) none. Never a channel of a kernel scrubber
    /// client (`server::is_kernel_scrub_client`), whatever the mode: a CE scrubber lane is no
    /// user channel and has no user notifier. Lanes are not in the route table today
    /// (`ce_scrub` allocates them straight through `forward_escape`, with no error notifier);
    /// this keeps a lane out of the writer should one ever be tracked.
    #[inline]
    pub const fn rc_cpu_write_wanted(&self, mode: u32) -> bool {
        if crate::rmapi::server::is_kernel_scrub_client(self.client) {
            return false;
        }
        match mode {
            RC_CPU_WRITE_ALL => true,
            RC_CPU_WRITE_AUTO => !self.err_notif_on_gsp(),
            _ => false,
        }
    }

    /// Whether binding an engine to this channel after its allocation leaves its `runlist_id`
    /// as it is. On a GPU with per-runlist ChIDs (`per_runlist_chid`), a channel with a hardware
    /// ChID and a work submit token got both from GSP-RM's token, which names its runlist
    /// exactly, and the RC notifier finds the channel by that runlist
    /// ([`GspRouteTable::rc_notify_targets_per_runlist`]). The late lookups
    /// (`NV906F_CTRL_GET_CLASS_ENGINEID`, a descendant engine object) index the device info
    /// table, which is keyed by RM engine type, with an NV2080 engine number and may guess on a
    /// miss, so they could only move it (NVDEC, NVENC, NVJPEG, OFA, COPY10 and up). Everywhere
    /// else (GA100, where the late binding is what gives an unbound channel its runlist, and a
    /// channel whose runlist is not known) the runlist follows the bound engine as before.
    #[inline]
    pub const fn late_bind_keeps_runlist(&self, per_runlist_chid: bool) -> bool {
        per_runlist_chid && self.chid_hw() && self.work_submit_token != Self::NO_WORK_SUBMIT_TOKEN
    }

    /// Binds `engine_type` to a channel allocated without one, with `runlist_id` the late
    /// lookup's runlist of it, unless [`Self::late_bind_keeps_runlist`].
    #[inline]
    pub fn bind_engine_late(&mut self, engine_type: u32, runlist_id: u32, per_runlist_chid: bool) {
        if !self.late_bind_keeps_runlist(per_runlist_chid) {
            self.runlist_id = runlist_id;
        }
        self.engine_type = engine_type;
    }

    pub const EMPTY: Self = Self {
        client: 0,
        object: 0,
        gpu_id: 0,
        class: 0,
        tsg_handle: 0,
        vaspace_handle: 0,
        engine_type: 0,
        runlist_id: 0,
        chid: 0,
        inst_phys: 0,
        userd_phys: 0,
        h_object_error: 0,
        work_submit_notif_index: DEFAULT_WORK_SUBMIT_NOTIF_INDEX,
        work_submit_token: Self::NO_WORK_SUBMIT_TOKEN,
        dma_inst: 0,
        dma_userd: 0,
        dma_mthdbuf: 0,
        userd_is_video: false,
        userd_gpu_id: 0,
        userd_backing: 0,
        flags: 0,
        notif_gpu_id: 0,
        notif_backing: 0,
        ecc_notif_gpu_id: 0,
        ecc_notif_backing: 0,
    };

    /// Composite `(gpu_id, runlist_id, chid)` key isolating channels across per-runlist CHRAMs.
    #[inline]
    pub const fn chram_key(&self) -> PerRunlistChramKey {
        PerRunlistChramKey {
            gpu_id: self.gpu_id,
            runlist_id: self.runlist_id,
            chid: self.chid,
        }
    }
}

/// Upper bound of [`GspRouteTable::rc_notify_targets`]: channels of one TSG notified per
/// `RC_TRIGGERED` record.
pub const MAX_RC_NOTIFY_TARGETS: usize = 256;

/// `rc_notifier_cpu_write` (`rmapi_node.c`) 0: CPU-RM writes no error notifier of an RC'd
/// channel; GSP-RM writes those it holds.
pub const RC_CPU_WRITE_OFF: u32 = 0;
/// `rc_notifier_cpu_write` 1: CPU-RM writes the error notifier of every channel an
/// `RC_TRIGGERED` record names, as stock CPU-RM does under Confidential Computing
/// (`_kgspRpcRCTriggered` -> `krcErrorSetNotifier`, `kernel_gsp.c:693-701`).
pub const RC_CPU_WRITE_ALL: u32 = 1;
/// `rc_notifier_cpu_write` 2 (default): only the error notifiers GSP-RM does not hold
/// ([`GspChannelMeta::err_notif_on_gsp`] clear), so every notifier of an RC'd channel is
/// written exactly once, by GSP-RM or by CPU-RM.
pub const RC_CPU_WRITE_AUTO: u32 = 2;

/// Whether the GSP event paths queue an `RC_TRIGGERED` record of a GPU for the RC notifier
/// under `rc_notifier_cpu_write` `mode`: [`RC_CPU_WRITE_ALL`] always,
/// [`RC_CPU_WRITE_AUTO`] while the GPU is armed ([`RcAutoGpus`]: it allocated a channel whose
/// SYSMEM error notifier GSP-RM does not hold in its current GSP session, or an allocation that
/// may give it one is under way, [`RcAutoArm`]), [`RC_CPU_WRITE_OFF`] (and any other value)
/// never. A record that is not queued wakes the RC listeners from the event path at once.
pub const fn rc_notifier_queues(mode: u32, gpu_armed: bool) -> bool {
    match mode {
        RC_CPU_WRITE_ALL => true,
        RC_CPU_WRITE_AUTO => gpu_armed,
        _ => false,
    }
}

/// Most GPUs [`RcAutoGpus`] tells apart; past that every GPU counts as armed.
pub const RC_AUTO_GPU_SLOTS: usize = 16;

/// GPUs whose `RC_TRIGGERED` records `rc_notifier_cpu_write=2` queues for the RC notifier: each
/// was armed before GSP-RM got a channel of it whose SYSMEM error notifier GSP-RM does not hold
/// ([`NotifierSlots::leaves_sysmem_err_off_gsp`](gsp_cuda_mem_580::NotifierSlots::leaves_sysmem_err_off_gsp)),
/// in its current GSP session. An allocation that armed its GPU and ends without such a channel
/// disarms it again ([`RcAutoArm`]). On GA100 at defaults no channel arms its GPU, so its records
/// keep the direct wake of the event paths. Lock-free: [`Self::armed`] runs in the GSP event
/// paths (threaded IRQ handler included); [`Self::arm`] and an allocation's [`Self::disarm`] run
/// under `nv_rs_rmapi_lock`, and the session end's [`Self::disarm`] too.
pub struct RcAutoGpus {
    /// GPU ids, 0 for a free slot.
    gpus: [core::sync::atomic::AtomicU32; RC_AUTO_GPU_SLOTS],
    /// A GPU found no free slot: every GPU counts as armed from then on.
    overflow: core::sync::atomic::AtomicBool,
}

impl RcAutoGpus {
    pub const fn new() -> Self {
        #[allow(clippy::declare_interior_mutable_const)]
        const FREE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
        Self {
            gpus: [FREE; RC_AUTO_GPU_SLOTS],
            overflow: core::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Arms `gpu_id` (0 is no GPU). Idempotent.
    pub fn arm(&self, gpu_id: u32) {
        use core::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        if gpu_id == 0 || self.gpus.iter().any(|g| g.load(Acquire) == gpu_id) {
            return;
        }
        for g in &self.gpus {
            if g.compare_exchange(0, gpu_id, AcqRel, Acquire).is_ok() {
                return;
            }
        }
        self.overflow.store(true, Release);
    }

    /// `gpu_id` is armed.
    pub fn armed(&self, gpu_id: u32) -> bool {
        use core::sync::atomic::Ordering::Acquire;
        gpu_id != 0
            && (self.overflow.load(Acquire) || self.gpus.iter().any(|g| g.load(Acquire) == gpu_id))
    }

    /// `gpu_id`'s GSP session ended, or the allocation that armed it ended without a channel
    /// that needs the CPU write ([`RcAutoArm`]): it is armed again when it needs to be.
    pub fn disarm(&self, gpu_id: u32) {
        use core::sync::atomic::Ordering::{AcqRel, Acquire};
        if gpu_id == 0 {
            return;
        }
        for g in &self.gpus {
            let _ = g.compare_exchange(gpu_id, 0, AcqRel, Acquire);
        }
    }
}

impl Default for RcAutoGpus {
    fn default() -> Self {
        Self::new()
    }
}

/// What one channel allocation (`gsp_exec_channel_alloc`) does to its GPU's arm in
/// [`RcAutoGpus`] under `rc_notifier_cpu_write=2`. The GPU is armed before every `GSP_RM_ALLOC`
/// attempt that gives GSP-RM the channel without its SYSMEM error notifier
/// ([`NotifierSlots::leaves_sysmem_err_off_gsp`](gsp_cuda_mem_580::NotifierSlots::leaves_sysmem_err_off_gsp)),
/// whatever the attempt then returns, so that no record of such a channel misses the queue. An
/// allocation that armed a GPU nothing had armed before gives the arm back once it is clear
/// that it left no channel whose error notifier only CPU-RM can write:
/// - it failed with any status but a timeout (after a timeout GSP-RM may still allocate the
///   channel, so the arm stays);
/// - its channel was allocated with the error notifier on GSP (a ChID collision that a fresh
///   ChID resolved after the attempt without the notifier failed);
/// - the channel was freed on GSP-RM again because CPU-RM could not track it.
///
/// Records queued while it was armed stay queued and are applied as usual: they name channels
/// whose notifier GSP-RM holds, or no channel. So a GA100 is armed only once it allocated a
/// channel that needs the CPU write (or after a timed-out attempt), until its GSP session ends,
/// and its records otherwise keep the direct wake of the event paths. Allocations, and so every
/// arm, run under `nv_rs_rmapi_lock`: no other allocation arms the GPU in between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcAutoArm {
    /// The GPU was armed when the allocation started (an earlier channel of its session needs
    /// the CPU write): this allocation never disarms it.
    was_armed: bool,
    /// This allocation armed the GPU.
    armed_here: bool,
}

impl RcAutoArm {
    /// An allocation on a GPU that was armed ([`RcAutoGpus::armed`]) when it started, or not.
    pub const fn new(was_armed: bool) -> Self {
        Self {
            was_armed,
            armed_here: false,
        }
    }

    /// Before an attempt that sends `slots` for an error notifier in aperture `err`: `true` when
    /// the GPU must be armed first ([`RcAutoGpus::arm`]).
    pub fn arm_before_attempt(
        &mut self,
        slots: gsp_cuda_mem_580::NotifierSlots,
        err: gsp_cuda_mem_580::NotifierAperture,
    ) -> bool {
        let arm = slots.leaves_sysmem_err_off_gsp(err);
        if arm && !self.was_armed {
            self.armed_here = true;
        }
        arm
    }

    /// After the last attempt, which returned GSP-RM status `status` (0: the channel was
    /// allocated, with its error notifier on GSP when `err_notif_on_gsp`): `true` when the GPU
    /// must be disarmed again ([`RcAutoGpus::disarm`]).
    pub const fn disarm_after_alloc(&self, status: u32, err_notif_on_gsp: bool) -> bool {
        if !self.armed_here || status == crate::rmapi::cpu_rm_fast_ctrl::NV_ERR_TIMEOUT {
            return false;
        }
        status != 0 || err_notif_on_gsp
    }

    /// GSP-RM allocated the channel but CPU-RM could not track it, and the free that followed
    /// `freed` it: `true` when the GPU must be disarmed again. A channel GSP-RM may still hold
    /// keeps the arm.
    pub const fn disarm_after_untracked_free(&self, freed: bool) -> bool {
        self.armed_here && freed
    }
}

/// `b` of the gsp_debug diag 0x0f36, which `gsp_exec_channel_alloc` emits for every channel
/// GSP-RM allocated: `internalFlags << 32 | attempt << 8` (the `ChannelAllocAttempt` code of
/// the attempt that allocated it) and three bits:
/// - bit 0: a SYSMEM notifier of the channel is on GSP-RM;
/// - bit 1: GSP-RM holds the channel's error notifier
///   ([`GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP`]), so GSP-RM writes it when it RCs the channel;
/// - bit 2: the GPU is armed for the RC notifier once the allocation settled ([`RcAutoGpus`],
///   [`RcAutoArm`]), so `rc_notifier_cpu_write=2` queues its RC records.
///
/// GA100 at defaults: bits 0 and 1 set, bit 2 clear. A GB20x user channel: bit 2 only.
pub const fn channel_alloc_diag_b(
    internal_flags: u32,
    attempt: u32,
    sysmem_on_gsp: bool,
    err_notif_on_gsp: bool,
    gpu_armed: bool,
) -> u64 {
    ((internal_flags as u64) << 32)
        | ((attempt as u64) << 8)
        | ((gpu_armed as u64) << 2)
        | ((err_notif_on_gsp as u64) << 1)
        | (sysmem_on_gsp as u64)
}

/// How the ChID of an `NV_VGPU_MSG_EVENT_RC_TRIGGERED` record names a channel of its GPU, as
/// stock resolves the record's ChID manager before looking the ChID up (`_kgspRpcRCTriggered`,
/// `kernel_gsp.c:613-626`: `kfifoGetChidMgrFromType`, then `kfifoChidMgrGetKernelChannel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RcChidSpace {
    /// One ChID space per GPU (`bUsePerRunlistChram == NV_FALSE`: GA100 and every chip before
    /// Blackwell), where `kfifoGetChidMgr` returns the GPU's only ChID manager: `(gpu_id, chid)`
    /// names the channel ([`GspRouteTable::rc_notify_targets`]).
    PerGpu,
    /// Per-runlist channel RAM (`bUsePerRunlistChram == NV_TRUE`: Blackwell, Rubin): one ChID
    /// space per runlist, so `(gpu_id, runlist, chid)` names the channel
    /// ([`GspRouteTable::rc_notify_targets_per_runlist`]). Holds the runlist of the record's
    /// engine, `None` when it did not resolve.
    PerRunlist(Option<u32>),
}

/// Metadata for a GSP-owned TSG (`0xa06c` `KEPLER_CHANNEL_GROUP_A`) owning promoted
/// per-runqueue fault method buffers (`0xa06c_010a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspTsgMeta {
    pub client: u32,
    pub object: u32,
    pub gpu_id: u32,
    /// Handle the TSG was allocated under (its Device), so a Device free can drop it and its
    /// channels ([`GspRouteTable::remove_children_of`]); `0` when unknown.
    pub parent: u32,
    pub engine_type: u32,
    pub dma_rq: [u64; 2],
    pub phys_rq: [u64; 2],
    pub mthdbuf_size: u64,
}

impl GspTsgMeta {
    pub const EMPTY: Self = Self {
        client: 0,
        object: 0,
        gpu_id: 0,
        parent: 0,
        engine_type: 0,
        dma_rq: [0; 2],
        phys_rq: [0; 2],
        mthdbuf_size: 0,
    };
}

/// Metadata for a GSP-owned `0x90f1` (`FERMI_VASPACE_A`) object for UVM page-dir binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspVaSpaceMeta {
    pub client: u32,
    pub object: u32,
    pub device_handle: u32,
    pub gpu_id: u32,
    pub root_phys: u64,
}

impl GspVaSpaceMeta {
    const EMPTY: Self = Self {
        client: 0,
        object: 0,
        device_handle: 0,
        gpu_id: 0,
        root_phys: 0,
    };
}

/// Active CPU BAR1 mapping record for a GSP-owned `0x40` VIDMEM object (`NV_ESC_RM_MAP_MEMORY`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspBar1Mapping {
    pub client: u32,
    pub memory: u32,
    pub gpu_id: u32,
    pub address: u64,
}

impl GspBar1Mapping {
    const EMPTY: Self = Self {
        client: 0,
        memory: 0,
        gpu_id: 0,
        address: 0,
    };
}

/// Fill of one fixed-capacity table for the `gsp_route_hwm` status: the
/// entries a scan walks now (the table's high-water mark; the live count of a hash table), the
/// most in use at once since load, and the capacity. A high-water mark grows only when every
/// entry below it is in use (an insert takes the lowest free entry first), so its peak is the
/// peak in use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableFill {
    pub now: u32,
    pub peak: u32,
    pub cap: u32,
}

impl TableFill {
    #[inline]
    pub const fn of(now: usize, peak: usize, cap: usize) -> Self {
        Self {
            now: now as u32,
            peak: peak as u32,
            cap: cap as u32,
        }
    }
}

/// Tables in [`GspRouteTable::fill`], in its order.
pub const GSP_ROUTE_FILL_TABLES: usize = 7;

/// Raises a table's since-load peak to its count after an insert grew it. Only the peak is
/// written: what the table holds and answers is the same with or without it.
#[inline(always)]
pub(crate) fn raise_peak(peak: &mut usize, count: usize) {
    if count > *peak {
        *peak = count;
    }
}

/// Fixed-capacity `#![no_std]` routing table tracking which clients, object handles,
/// memory allocations, BAR1 mappings, VA spaces, and channels belong to live GSP-RM sessions.
pub struct GspRouteTable {
    /// `(gpu_id, h_client)`; `h_client == 0` marks a free slot.
    clients: [(u32, u32); MAX_GSP_CLIENTS],
    clients_hwm: usize,
    /// `(h_client, h_object, gpu_id, h_class)`; `h_client == 0` marks a free slot.
    objects: [(u32, u32, u32, u32); MAX_GSP_OBJECTS],
    objects_hwm: usize,
    memories: [GspMemoryMeta; MAX_GSP_MEMORIES],
    memories_hwm: usize,
    channels: [GspChannelMeta; MAX_GSP_CHANNELS],
    channels_hwm: usize,
    tsgs: [GspTsgMeta; MAX_GSP_TSGS],
    tsgs_hwm: usize,
    vaspaces: [GspVaSpaceMeta; MAX_GSP_VASPACES],
    vaspaces_hwm: usize,
    /// `(h_client, h_subdevice, h_device, gpu_id)`; `h_client == 0` marks a free slot.
    subdevices: [(u32, u32, u32, u32); MAX_GSP_SUBDEVICES],
    subdevices_hwm: usize,
    bar1_maps: [GspBar1Mapping; MAX_GSP_BAR1_MAPS],
    bar1_maps_hwm: usize,
    /// Since-load peaks of the `*_hwm` marks ([`TableFill`]), in [`Self::fill`] order: clients,
    /// objects, memories, channels, TSGs, VA spaces, BAR1 maps. Written only where a mark grows
    /// and read only by [`Self::fill`]; [`Self::clear_all`] keeps them.
    peaks: [usize; GSP_ROUTE_FILL_TABLES],
    /// Writes of a live entry by [`Self::track_object`] since load. Every other writer of
    /// `objects` only clears slots, so "this handle has no route" stays true while this count
    /// stands still ([`Self::object_adds`]). [`Self::clear_all`] keeps it.
    object_adds: u64,
}

impl GspRouteTable {
    pub const fn new() -> Self {
        Self {
            clients: [(0, 0); MAX_GSP_CLIENTS],
            clients_hwm: 0,
            objects: [(0, 0, 0, 0); MAX_GSP_OBJECTS],
            objects_hwm: 0,
            memories: [GspMemoryMeta::EMPTY; MAX_GSP_MEMORIES],
            memories_hwm: 0,
            channels: [GspChannelMeta::EMPTY; MAX_GSP_CHANNELS],
            channels_hwm: 0,
            tsgs: [GspTsgMeta::EMPTY; MAX_GSP_TSGS],
            tsgs_hwm: 0,
            vaspaces: [GspVaSpaceMeta::EMPTY; MAX_GSP_VASPACES],
            vaspaces_hwm: 0,
            subdevices: [(0, 0, 0, 0); MAX_GSP_SUBDEVICES],
            subdevices_hwm: 0,
            bar1_maps: [GspBar1Mapping::EMPTY; MAX_GSP_BAR1_MAPS],
            bar1_maps_hwm: 0,
            peaks: [0; GSP_ROUTE_FILL_TABLES],
            object_adds: 0,
        }
    }

    /// The `gsp_route_hwm` fill of each table: clients, objects, memories, channels, TSGs, VA
    /// spaces, BAR1 maps.
    pub fn fill(&self) -> [TableFill; GSP_ROUTE_FILL_TABLES] {
        let p = &self.peaks;
        [
            TableFill::of(self.clients_hwm, p[0], MAX_GSP_CLIENTS),
            TableFill::of(self.objects_hwm, p[1], MAX_GSP_OBJECTS),
            TableFill::of(self.memories_hwm, p[2], MAX_GSP_MEMORIES),
            TableFill::of(self.channels_hwm, p[3], MAX_GSP_CHANNELS),
            TableFill::of(self.tsgs_hwm, p[4], MAX_GSP_TSGS),
            TableFill::of(self.vaspaces_hwm, p[5], MAX_GSP_VASPACES),
            TableFill::of(self.bar1_maps_hwm, p[6], MAX_GSP_BAR1_MAPS),
        ]
    }

    #[inline]
    fn trim_clients_hwm(&mut self) {
        while self.clients_hwm > 0 && self.clients[self.clients_hwm - 1].1 == 0 {
            self.clients_hwm -= 1;
        }
    }

    #[inline]
    fn trim_objects_hwm(&mut self) {
        while self.objects_hwm > 0 && self.objects[self.objects_hwm - 1].0 == 0 {
            self.objects_hwm -= 1;
        }
    }

    #[inline]
    fn trim_memories_hwm(&mut self) {
        while self.memories_hwm > 0 && self.memories[self.memories_hwm - 1].client == 0 {
            self.memories_hwm -= 1;
        }
    }

    #[inline]
    fn trim_channels_hwm(&mut self) {
        while self.channels_hwm > 0 && self.channels[self.channels_hwm - 1].client == 0 {
            self.channels_hwm -= 1;
        }
    }

    #[inline]
    fn trim_tsgs_hwm(&mut self) {
        while self.tsgs_hwm > 0 && self.tsgs[self.tsgs_hwm - 1].client == 0 {
            self.tsgs_hwm -= 1;
        }
    }

    #[inline]
    fn trim_vaspaces_hwm(&mut self) {
        while self.vaspaces_hwm > 0 && self.vaspaces[self.vaspaces_hwm - 1].client == 0 {
            self.vaspaces_hwm -= 1;
        }
    }

    #[inline]
    fn trim_subdevices_hwm(&mut self) {
        while self.subdevices_hwm > 0 && self.subdevices[self.subdevices_hwm - 1].0 == 0 {
            self.subdevices_hwm -= 1;
        }
    }

    #[inline]
    fn trim_bar1_maps_hwm(&mut self) {
        while self.bar1_maps_hwm > 0 && self.bar1_maps[self.bar1_maps_hwm - 1].client == 0 {
            self.bar1_maps_hwm -= 1;
        }
    }

    /// Records exact `(client, subdevice) -> (device, gpu_id)` ancestry for `CLASS_SUBDEVICE`
    /// handles so Device-free cleanup never misattributes a sibling Device's subdevice.
    pub fn track_subdevice(
        &mut self,
        client: u32,
        subdevice: u32,
        device: u32,
        gpu_id: u32,
    ) -> bool {
        if client == 0 || subdevice == 0 || device == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < self.subdevices_hwm {
            let s = self.subdevices[i];
            if s.0 == client && s.1 == subdevice {
                self.subdevices[i] = (client, subdevice, device, gpu_id);
                return true;
            }
            if s.0 == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.subdevices[slot] = (client, subdevice, device, gpu_id);
            return true;
        }
        if self.subdevices_hwm < MAX_GSP_SUBDEVICES {
            self.subdevices[self.subdevices_hwm] = (client, subdevice, device, gpu_id);
            self.subdevices_hwm += 1;
            return true;
        }
        false
    }

    /// Returns the exact parent `device` handle for `(client, subdevice)`, if tracked.
    pub fn lookup_subdevice_device(&self, client: u32, subdevice: u32) -> Option<u32> {
        if client == 0 || subdevice == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < self.subdevices_hwm {
            let s = self.subdevices[i];
            if s.0 == client && s.1 == subdevice {
                return Some(s.2);
            }
            i += 1;
        }
        None
    }

    /// Removes all subdevice ancestry records parented directly under `(client, device)`,
    /// retires each child subdevice's generic object route and P2P ownership mark from `self`,
    /// and writes the retired subdevice handles into `out_subdevs` for caller share/local cleanup.
    /// Sibling Devices' subdevices and their generic object routes remain untouched.
    pub fn remove_device_subdevices(
        &mut self,
        client: u32,
        device: u32,
        out_subdevs: &mut [u32],
    ) -> usize {
        if client == 0 || device == 0 {
            return 0;
        }
        let mut n = 0usize;
        let mut i = 0usize;
        while i < self.subdevices_hwm {
            let s = self.subdevices[i];
            if s.0 == client && s.2 == device {
                let sub = s.1;
                self.subdevices[i] = (0, 0, 0, 0);
                if n < out_subdevs.len() {
                    out_subdevs[n] = sub;
                    n += 1;
                }
                let mut o = 0usize;
                while o < self.objects_hwm {
                    if self.objects[o].0 == client && self.objects[o].1 == sub {
                        self.objects[o] = (0, 0, 0, 0);
                    }
                    o += 1;
                }
                self.clear_p2p_owner(client, sub);
            }
            i += 1;
        }
        self.trim_subdevices_hwm();
        self.trim_objects_hwm();
        n
    }

    #[inline]
    fn matches_device_parent<F: Fn(u32) -> Option<bool>>(
        &self,
        client: u32,
        h_device: u32,
        mem_parent: u32,
        classify_parent: &F,
    ) -> bool {
        if mem_parent == h_device {
            return true;
        }
        if mem_parent == 0 || mem_parent == client {
            return false;
        }
        if let Some(parent_dev) = self.lookup_subdevice_device(client, mem_parent) {
            return parent_dev == h_device;
        }
        classify_parent(mem_parent).unwrap_or(false)
    }

    pub fn is_client_mirrored(&self, gpu_id: u32, client: u32) -> bool {
        if client == 0 {
            return false;
        }
        let mut i = 0;
        while i < self.clients_hwm {
            if self.clients[i] == (gpu_id, client) {
                return true;
            }
            i += 1;
        }
        false
    }

    pub fn mark_client_mirrored(&mut self, gpu_id: u32, client: u32) -> bool {
        if client == 0 {
            return false;
        }
        if self.is_client_mirrored(gpu_id, client) {
            return true;
        }
        let mut i = 0;
        while i < self.clients_hwm {
            if self.clients[i].1 == 0 {
                self.clients[i] = (gpu_id, client);
                return true;
            }
            i += 1;
        }
        if self.clients_hwm < MAX_GSP_CLIENTS {
            self.clients[self.clients_hwm] = (gpu_id, client);
            self.clients_hwm += 1;
            raise_peak(&mut self.peaks[0], self.clients_hwm);
            true
        } else {
            false
        }
    }

    pub fn remove_client_from_gpu(&mut self, gpu_id: u32, client: u32) {
        let mut i = 0;
        while i < self.clients_hwm {
            if self.clients[i] == (gpu_id, client) {
                self.clients[i] = (0, 0);
            }
            i += 1;
        }
        self.trim_clients_hwm();
    }

    pub fn gpus_for_client(&self, client: u32, out: &mut [u32; MAX_CLIENT_GPUS]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut count = 0;
        let mut i = 0;
        while i < self.clients_hwm && count < MAX_CLIENT_GPUS {
            if self.clients[i].1 == client {
                out[count] = self.clients[i].0;
                count += 1;
            }
            i += 1;
        }
        count
    }

    pub fn track_object(&mut self, client: u32, object: u32, gpu_id: u32, class: u32) -> bool {
        if client == 0 || object == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < self.objects_hwm {
            let entry = self.objects[i];
            if entry.0 == client && entry.1 == object {
                if entry.3 != class {
                    return false;
                }
                self.objects[i] = (client, object, gpu_id, class);
                self.object_adds = self.object_adds.wrapping_add(1);
                return true;
            }
            if entry.0 == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.objects[slot] = (client, object, gpu_id, class);
            self.object_adds = self.object_adds.wrapping_add(1);
            true
        } else if self.objects_hwm < MAX_GSP_OBJECTS {
            self.objects[self.objects_hwm] = (client, object, gpu_id, class);
            self.object_adds = self.object_adds.wrapping_add(1);
            self.objects_hwm += 1;
            raise_peak(&mut self.peaks[1], self.objects_hwm);
            true
        } else {
            false
        }
    }

    pub fn lookup_subdevice(&self, client: u32, gpu_id: u32) -> Option<u32> {
        if client == 0 || gpu_id == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.objects_hwm {
            let entry = self.objects[i];
            if entry.0 == client && entry.2 == gpu_id && entry.3 == CLASS_SUBDEVICE {
                return Some(entry.1);
            }
            i += 1;
        }
        None
    }

    pub fn lookup_object(&self, client: u32, object: u32) -> Option<(u32, u32)> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.objects_hwm {
            let entry = self.objects[i];
            if entry.0 == client && entry.1 == object {
                return Some((entry.2, entry.3));
            }
            i += 1;
        }
        None
    }

    /// How often [`Self::track_object`] has written a live entry since load. A caller that
    /// found no route for a handle may keep that answer until this moves: nothing else can
    /// make a handle appear in the table.
    pub fn object_adds(&self) -> u64 {
        self.object_adds
    }

    /// `(gpu_id, class)` of the entry in slot `slot` when it is the live entry of
    /// `(client, object)`. A live key is in the table once ([`Self::track_object`] is the only
    /// writer of live entries and rewrites a key it finds in place), so this is what
    /// [`Self::lookup_object`] answers whenever it is `Some`.
    pub fn object_at(&self, slot: usize, client: u32, object: u32) -> Option<(u32, u32)> {
        if client == 0 || object == 0 || slot >= self.objects_hwm {
            return None;
        }
        let entry = self.objects[slot];
        (entry.0 == client && entry.1 == object).then_some((entry.2, entry.3))
    }

    /// [`Self::lookup_object`] with the slot of the entry: `(slot, gpu_id, class)`.
    pub fn lookup_object_slot(&self, client: u32, object: u32) -> Option<(usize, u32, u32)> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.objects_hwm {
            let entry = self.objects[i];
            if entry.0 == client && entry.1 == object {
                return Some((i, entry.2, entry.3));
            }
            i += 1;
        }
        None
    }

    pub fn track_memory(&mut self, meta: GspMemoryMeta) -> bool {
        if meta.client == 0 || meta.object == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < self.memories_hwm {
            let entry = &self.memories[i];
            if entry.client == meta.client && entry.object == meta.object {
                self.memories[i] = meta;
                return true;
            }
            if entry.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.memories[slot] = meta;
            true
        } else if self.memories_hwm < MAX_GSP_MEMORIES {
            self.memories[self.memories_hwm] = meta;
            self.memories_hwm += 1;
            raise_peak(&mut self.peaks[2], self.memories_hwm);
            true
        } else {
            false
        }
    }

    pub fn lookup_memory(&self, client: u32, object: u32) -> Option<GspMemoryMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.memories_hwm {
            let entry = &self.memories[i];
            if entry.client == client && entry.object == object {
                return Some(*entry);
            }
            i += 1;
        }
        None
    }

    pub fn lookup_memory_mut(&mut self, client: u32, object: u32) -> Option<&mut GspMemoryMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.memories_hwm {
            if self.memories[i].client == client && self.memories[i].object == object {
                return Some(&mut self.memories[i]);
            }
            i += 1;
        }
        None
    }

    /// Clears `p2p_owner` on all tracked memory allocations owned by freed `0x503c` handle.
    pub fn clear_p2p_owner(&mut self, client: u32, p2p_handle: u32) {
        if client == 0 || p2p_handle == 0 {
            return;
        }
        let mut i = 0;
        while i < self.memories_hwm {
            if self.memories[i].client == client && self.memories[i].p2p_owner == p2p_handle {
                self.memories[i].p2p_owner = 0;
            }
            i += 1;
        }
    }

    pub fn track_channel(&mut self, meta: GspChannelMeta) -> bool {
        if meta.client == 0 || meta.object == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < self.channels_hwm {
            let entry = &self.channels[i];
            if entry.client == meta.client && entry.object == meta.object {
                self.channels[i] = meta;
                return true;
            }
            if entry.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.channels[slot] = meta;
            true
        } else if self.channels_hwm < MAX_GSP_CHANNELS {
            self.channels[self.channels_hwm] = meta;
            self.channels_hwm += 1;
            raise_peak(&mut self.peaks[3], self.channels_hwm);
            true
        } else {
            false
        }
    }

    pub fn lookup_channel(&self, client: u32, object: u32) -> Option<GspChannelMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.channels_hwm {
            let entry = self.channels[i];
            if entry.client == client && entry.object == object {
                return Some(entry);
            }
            i += 1;
        }
        None
    }

    pub fn lookup_channel_mut(&mut self, client: u32, object: u32) -> Option<&mut GspChannelMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.channels_hwm {
            if self.channels[i].client == client && self.channels[i].object == object {
                return Some(&mut self.channels[i]);
            }
            i += 1;
        }
        None
    }

    /// The tracked channel in slot `index` (`index < MAX_GSP_CHANNELS`, else `None`); free
    /// slots have `client == 0`.
    pub fn channel_slot(&self, index: usize) -> Option<&GspChannelMeta> {
        self.channels.get(index)
    }

    /// Channel slots whose error notifier an `NV_VGPU_MSG_EVENT_RC_TRIGGERED` record names:
    /// the channel with hardware ChID `chid` on `gpu_id`, plus every other channel of its TSG
    /// when `scope` is `RC_NOTIFIER_SCOPE_TSG` (`krcErrorSetNotifier`,
    /// `kernel_rc_notification.c:270-287`). GA100-class GPUs keep one ChID space per GPU
    /// (`bUsePerRunlistChram == NV_FALSE`), so `(gpu_id, chid)` identifies the channel, as
    /// `kfifoChidMgrGetKernelChannel` does in `_kgspRpcRCTriggered` (`kernel_gsp.c:620-626`).
    /// Only channels whose `chid` is a hardware ChID (`chid_hw`) can match. The TSG is the
    /// channel's parent only when that parent is a tracked `KEPLER_CHANNEL_GROUP_A`: a channel
    /// allocated straight under its Device gets an internal TSG of its own in stock
    /// (`kernel_channel.c:382-410`), so it is notified alone. Writes up to `out.len()` slot
    /// indices, the RC'd channel first, and returns how many.
    pub fn rc_notify_targets(&self, gpu_id: u32, chid: u32, scope: u32, out: &mut [u16]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut hit: Option<usize> = None;
        let mut i = 0;
        while i < self.channels_hwm {
            let c = &self.channels[i];
            if c.client != 0 && c.gpu_id == gpu_id && c.chid_hw() && c.chid == chid {
                hit = Some(i);
                break;
            }
            i += 1;
        }
        let Some(first) = hit else {
            return 0;
        };
        out[0] = first as u16;
        let mut n = 1usize;
        let (client, tsg) = (self.channels[first].client, self.channels[first].tsg_handle);
        if scope != gsp_cuda_mem_580::RC_NOTIFIER_SCOPE_TSG
            || tsg == 0
            || self.lookup_tsg(client, tsg).is_none()
        {
            return n;
        }
        let mut j = 0;
        while j < self.channels_hwm && n < out.len() {
            let c = &self.channels[j];
            if j != first && c.client == client && c.gpu_id == gpu_id && c.tsg_handle == tsg {
                out[n] = j as u16;
                n += 1;
            }
            j += 1;
        }
        n
    }

    /// The channel slots an `RC_TRIGGERED` record names on `gpu_id`, in the ChID space of that
    /// GPU: [`Self::rc_notify_targets`] for [`RcChidSpace::PerGpu`] (unchanged, the GA100
    /// path), [`Self::rc_notify_targets_per_runlist`] for [`RcChidSpace::PerRunlist`].
    pub fn rc_notify_targets_in(
        &self,
        gpu_id: u32,
        space: RcChidSpace,
        chid: u32,
        scope: u32,
        out: &mut [u16],
    ) -> usize {
        match space {
            RcChidSpace::PerGpu => self.rc_notify_targets(gpu_id, chid, scope, out),
            RcChidSpace::PerRunlist(runlist_id) => {
                self.rc_notify_targets_per_runlist(gpu_id, runlist_id, chid, scope, out)
            }
        }
    }

    /// [`Self::rc_notify_targets`] for a GPU with per-runlist channel RAM
    /// (`bUsePerRunlistChram == NV_TRUE`), where every runlist has a ChID space of its own and one
    /// ChID names a channel on each runlist. Stock looks an `RC_TRIGGERED` record's ChID up in
    /// the ChID manager of the record's engine (`kfifoGetChidMgrFromType`, `kernel_gsp.c:613-626`),
    /// so the RC'd channel is the one tracked with hardware ChID `chid` on runlist `runlist_id`
    /// of `gpu_id` ([`Self::lookup_channel_by_chram`]'s key), never a channel that has the same
    /// ChID on another runlist. `runlist_id` is the runlist of the record's engine; `None` (it
    /// did not resolve) matches nothing, as stock returns before notifying anyone when
    /// `kfifoGetChidMgrFromType` fails. With `RC_NOTIFIER_SCOPE_TSG` the rest of the matched
    /// channel's TSG follows, as in [`Self::rc_notify_targets`]. Writes up to `out.len()` slot
    /// indices, the RC'd channel first, and returns how many.
    pub fn rc_notify_targets_per_runlist(
        &self,
        gpu_id: u32,
        runlist_id: Option<u32>,
        chid: u32,
        scope: u32,
        out: &mut [u16],
    ) -> usize {
        let Some(runlist_id) = runlist_id else {
            return 0;
        };
        if out.is_empty() {
            return 0;
        }
        let key = PerRunlistChramKey {
            gpu_id,
            runlist_id,
            chid,
        };
        let mut i = 0;
        while i < self.channels_hwm {
            let c = &self.channels[i];
            if c.client != 0 && c.chid_hw() && c.chram_key() == key {
                out[0] = i as u16;
                return 1 + self.rc_notify_tsg_peers(i, scope, &mut out[1..]);
            }
            i += 1;
        }
        0
    }

    /// The other channels of channel slot `first`'s TSG for an RC of `scope`
    /// ([`Self::rc_notify_targets_per_runlist`]): none unless `scope` is
    /// `RC_NOTIFIER_SCOPE_TSG` and the channel's parent is a tracked TSG (a channel allocated
    /// under its Device has an internal TSG of its own in stock, `kernel_channel.c:382-410`).
    /// Writes up to `out.len()` slot indices and returns how many.
    fn rc_notify_tsg_peers(&self, first: usize, scope: u32, out: &mut [u16]) -> usize {
        let c = &self.channels[first];
        let (client, gpu_id, tsg) = (c.client, c.gpu_id, c.tsg_handle);
        if scope != gsp_cuda_mem_580::RC_NOTIFIER_SCOPE_TSG
            || tsg == 0
            || self.lookup_tsg(client, tsg).is_none()
        {
            return 0;
        }
        let mut n = 0usize;
        let mut j = 0;
        while j < self.channels_hwm && n < out.len() {
            let p = &self.channels[j];
            if j != first && p.client == client && p.gpu_id == gpu_id && p.tsg_handle == tsg {
                out[n] = j as u16;
                n += 1;
            }
            j += 1;
        }
        n
    }

    /// Looks up a tracked channel by composite `(gpu_id, runlist_id, chid)` key so channels
    /// sharing the same `chid` on different runlists (`bUsePerRunlistChram = NV_TRUE`) never collide.
    pub fn lookup_channel_by_chram(
        &self,
        gpu_id: u32,
        runlist_id: u32,
        chid: u32,
    ) -> Option<GspChannelMeta> {
        if gpu_id == 0 {
            return None;
        }
        let key = PerRunlistChramKey {
            gpu_id,
            runlist_id,
            chid,
        };
        let mut i = 0;
        while i < self.channels_hwm {
            let entry = self.channels[i];
            if entry.client != 0 && entry.chram_key() == key {
                return Some(entry);
            }
            i += 1;
        }
        None
    }

    /// Resolves the tracked 512-byte USERD physical address keyed by `(gpu_id, runlist_id, chid)`.
    pub fn lookup_userd_phys(&self, gpu_id: u32, runlist_id: u32, chid: u32) -> Option<u64> {
        self.lookup_channel_by_chram(gpu_id, runlist_id, chid)
            .filter(|ch| ch.userd_phys != 0)
            .map(|ch| ch.userd_phys)
    }

    pub fn track_tsg(&mut self, meta: GspTsgMeta) -> bool {
        if meta.client == 0 || meta.object == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < self.tsgs_hwm {
            let entry = &self.tsgs[i];
            if entry.client == meta.client && entry.object == meta.object {
                self.tsgs[i] = meta;
                return true;
            }
            if entry.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.tsgs[slot] = meta;
            true
        } else if self.tsgs_hwm < MAX_GSP_TSGS {
            self.tsgs[self.tsgs_hwm] = meta;
            self.tsgs_hwm += 1;
            raise_peak(&mut self.peaks[4], self.tsgs_hwm);
            true
        } else {
            false
        }
    }

    pub fn lookup_tsg(&self, client: u32, object: u32) -> Option<GspTsgMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.tsgs_hwm {
            let entry = self.tsgs[i];
            if entry.client == client && entry.object == object {
                return Some(entry);
            }
            i += 1;
        }
        None
    }

    /// Returns `true` if any tracked video memory handle still references `(gpu_id, fb_offset)`.
    pub fn has_vidmem_at(&self, gpu_id: u32, fb_offset: u64) -> bool {
        let mut i = 0;
        while i < self.memories_hwm {
            let m = &self.memories[i];
            if m.client != 0 && m.is_video && m.gpu_id == gpu_id && m.phys_or_token == fb_offset {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Returns `true` when any live non-pin (primary/GSP-duped) VRAM handle still names
    /// `(gpu_id, fb_offset)`. Imported/duped pin handles (`owns_vram_pin`) hold independent
    /// `GSP_FB_ALLOC` pins and are released via `unpin`, not `release_or_defer`.
    pub fn has_non_pin_vidmem_at(&self, gpu_id: u32, fb_offset: u64) -> bool {
        let mut i = 0;
        while i < self.memories_hwm {
            let m = &self.memories[i];
            if m.client != 0
                && m.is_video
                && !m.owns_vram_pin
                && m.gpu_id == gpu_id
                && m.phys_or_token == fb_offset
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Collects all active channels owned by `client` (so DMA handles can be freed on client close).
    pub fn collect_client_channels(&self, client: u32, out: &mut [GspChannelMeta]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.channels_hwm && n < out.len() {
            if self.channels[i].client == client {
                out[n] = self.channels[i];
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// The sysmem pins (`nv_rs_rmapi_alloc` tokens) that tracked channels of `gpu_id` hold:
    /// caller-supplied USERD and the error / ECC notifiers forwarded to GSP-RM. A GPU purge drops
    /// these entries, so it collects them first and releases them only once the GSP-RM teardown
    /// verified that GSP-RM stopped; when it could not, the pins are kept for good, as the
    /// session's DMA set is. VRAM pins are left to `GSP_FB_ALLOC`, whose state is reset with the
    /// GPU. Writes up to `out.len()` tokens and returns how many.
    pub fn collect_gpu_sysmem_pins(&self, gpu_id: u32, out: &mut [u64]) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < self.channels_hwm {
            let c = &self.channels[i];
            if c.client != 0 && c.gpu_id == gpu_id {
                let pins = [
                    (c.userd_is_video, c.userd_backing),
                    (c.notif_is_video(), c.notif_backing),
                    (c.ecc_notif_is_video(), c.ecc_notif_backing),
                ];
                let mut k = 0;
                while k < pins.len() {
                    let (is_video, backing) = pins[k];
                    if !is_video && backing != 0 && n < out.len() {
                        out[n] = backing;
                        n += 1;
                    }
                    k += 1;
                }
            }
            i += 1;
        }
        n
    }

    /// Collects all active TSGs owned by `client` (so fault method buffer DMA handles can be freed).
    pub fn collect_client_tsgs(&self, client: u32, out: &mut [GspTsgMeta]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.tsgs_hwm && n < out.len() {
            if self.tsgs[i].client == client {
                out[n] = self.tsgs[i];
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Collects `(gpu_id, fb_offset, size)` for all `is_video` allocations owned by `client`.
    pub fn collect_client_vidmem(&self, client: u32, out: &mut [(u32, u64, u64)]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.memories_hwm && n < out.len() {
            let m = self.memories[i];
            if m.client == client && m.is_video && !m.owns_vram_pin {
                out[n] = (m.gpu_id, m.phys_or_token, m.size);
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// True when at least one object-route slot is free for a new `(client, object)` handle.
    pub fn has_object_slot_free(&self) -> bool {
        if self.objects_hwm < MAX_GSP_OBJECTS {
            return true;
        }
        let mut i = 0usize;
        while i < self.objects_hwm {
            if self.objects[i].0 == 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// True when at least one memory-route slot is free for a new `(client, object)` handle.
    pub fn has_memory_slot_free(&self) -> bool {
        if self.memories_hwm < MAX_GSP_MEMORIES {
            return true;
        }
        let mut i = 0usize;
        while i < self.memories_hwm {
            if self.memories[i].client == 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Non-destructively collects `(gpu_id, fb_offset)` for every `owns_vram_pin` VRAM handle of
    /// `client` parented under `h_device` or a confirmed child `CLASS_SUBDEVICE` (via exact
    /// subdevice ancestry in `self.subdevices` or `classify_parent`; never wildcarded by GPU).
    pub fn collect_device_vram_pins<F: Fn(u32) -> Option<bool>>(
        &self,
        client: u32,
        h_device: u32,
        classify_parent: F,
        out_pins: &mut [(u32, u64)],
    ) -> usize {
        if client == 0 || h_device == 0 {
            return 0;
        }
        let mut n = 0usize;
        let mut i = 0usize;
        while i < self.memories_hwm && n < out_pins.len() {
            let m = self.memories[i];
            if m.client == client
                && self.matches_device_parent(client, h_device, m.h_device, &classify_parent)
                && m.is_video
                && m.owns_vram_pin
            {
                out_pins[n] = (m.gpu_id, m.phys_or_token);
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Removes every `owns_vram_pin` VRAM handle of `client` parented under `h_device` or a
    /// confirmed child `CLASS_SUBDEVICE` (using exact subdevice ancestry in `self.subdevices` or
    /// `classify_parent`, never wildcarding sibling Devices on the same GPU).
    pub fn remove_device_vram_pins<F: Fn(u32) -> Option<bool>>(
        &mut self,
        client: u32,
        h_device: u32,
        classify_parent: F,
        out_pins: &mut [(u32, u64)],
        out_objs: &mut [u32],
    ) -> usize {
        if client == 0 || h_device == 0 {
            return 0;
        }
        let mut n = 0usize;
        let mut i = 0usize;
        while i < self.memories_hwm {
            let m = self.memories[i];
            if m.client == client
                && self.matches_device_parent(client, h_device, m.h_device, &classify_parent)
                && m.is_video
                && m.owns_vram_pin
            {
                let obj = m.object;
                if n < out_pins.len() && n < out_objs.len() {
                    out_pins[n] = (m.gpu_id, m.phys_or_token);
                    out_objs[n] = obj;
                    n += 1;
                }
                self.memories[i] = GspMemoryMeta::EMPTY;
                let mut o = 0usize;
                while o < self.objects_hwm {
                    if self.objects[o].0 == client && self.objects[o].1 == obj {
                        self.objects[o] = (0, 0, 0, 0);
                        break;
                    }
                    o += 1;
                }
            }
            i += 1;
        }
        n
    }

    /// Removes every route-only `owns_os_ref` host sysmem handle of `client` parented under
    /// `h_device` or a confirmed child `CLASS_SUBDEVICE` (exact ancestry only), invoking
    /// `on_removed(obj)` for each removed handle so callers can drop RM share grants immediately
    /// and recording `(gpu_id, token, gpu_cacheable)` into `out_sysmem` for post-flush page
    /// release. Handles parented under the client root (`h_device == client`) are never matched.
    pub fn remove_device_dup_sysmem<F, G>(
        &mut self,
        client: u32,
        h_device: u32,
        classify_parent: F,
        mut on_removed: G,
        out_sysmem: &mut [(u32, u64, bool)],
    ) -> usize
    where
        F: Fn(u32) -> Option<bool>,
        G: FnMut(u32),
    {
        if client == 0 || h_device == 0 || h_device == client {
            return 0;
        }
        let mut n = 0usize;
        let mut i = 0usize;
        while i < self.memories_hwm {
            let m = self.memories[i];
            let parent_matches =
                self.matches_device_parent(client, h_device, m.h_device, &classify_parent);
            if m.client == client
                && parent_matches
                && !m.is_video
                && m.owns_os_ref
                && m.phys_or_token != 0
            {
                let obj = m.object;
                if n < out_sysmem.len() {
                    out_sysmem[n] = (m.gpu_id, m.phys_or_token, m.gpu_cacheable);
                    n += 1;
                }
                self.memories[i] = GspMemoryMeta::EMPTY;
                let mut o = 0usize;
                while o < self.objects_hwm {
                    if self.objects[o].0 == client && self.objects[o].1 == obj {
                        self.objects[o] = (0, 0, 0, 0);
                        break;
                    }
                    o += 1;
                }
                on_removed(obj);
            }
            i += 1;
        }
        n
    }

    /// Collects `(gpu_id, fb_offset)` for every VRAM handle owned by `client` that holds an
    /// independent `GSP_FB_ALLOC` pin (`owns_vram_pin == true`).
    pub fn collect_client_vram_pins(&self, client: u32, out: &mut [(u32, u64)]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.memories_hwm && n < out.len() {
            let m = self.memories[i];
            if m.client == client && m.is_video && m.owns_vram_pin {
                out[n] = (m.gpu_id, m.phys_or_token);
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Writes the clients mirrored on `gpu_id` (each once) into `out`; returns their number.
    /// The GSP session teardown frees each of them there before it scrubs (stock frees a
    /// client, and with it its channels, before its scrub-on-free runs).
    pub fn clients_on_gpu(&self, gpu_id: u32, out: &mut [u32]) -> usize {
        if gpu_id == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.clients_hwm && n < out.len() {
            let (gpu, client) = self.clients[i];
            if client != 0 && gpu == gpu_id && !out[..n].contains(&client) {
                out[n] = client;
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Collects every active channel on `gpu_id`, whatever client owns it.
    pub fn collect_gpu_channels(&self, gpu_id: u32, out: &mut [GspChannelMeta]) -> usize {
        if gpu_id == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.channels_hwm && n < out.len() {
            if self.channels[i].client != 0 && self.channels[i].gpu_id == gpu_id {
                out[n] = self.channels[i];
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// The active channel on `gpu_id` whose instance block starts at `inst_phys` (the 4 KiB
    /// aligned instance pointer of an MMU fault packet, `clc369.h` `INST_LO`/`INST_HI`).
    pub fn channel_by_instance(&self, gpu_id: u32, inst_phys: u64) -> Option<GspChannelMeta> {
        self.channel_by_instance_matching(gpu_id, inst_phys, |_| true)
    }

    /// [`GspRouteTable::channel_by_instance`] among the channels `accept` takes (the caller's
    /// aperture check): a channel at the same number in the other aperture does not hide the
    /// one that matches.
    pub fn channel_by_instance_matching(
        &self,
        gpu_id: u32,
        inst_phys: u64,
        mut accept: impl FnMut(&GspChannelMeta) -> bool,
    ) -> Option<GspChannelMeta> {
        let inst = inst_phys & !0xfff;
        if gpu_id == 0 || inst == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.channels_hwm {
            let c = &self.channels[i];
            if c.client != 0 && c.gpu_id == gpu_id && (c.inst_phys & !0xfff) == inst && accept(c) {
                return Some(*c);
            }
            i += 1;
        }
        None
    }

    /// Collects every active TSG on `gpu_id`, whatever client owns it.
    pub fn collect_gpu_tsgs(&self, gpu_id: u32, out: &mut [GspTsgMeta]) -> usize {
        if gpu_id == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.tsgs_hwm && n < out.len() {
            if self.tsgs[i].client != 0 && self.tsgs[i].gpu_id == gpu_id {
                out[n] = self.tsgs[i];
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Collects `(client, fb_offset, size)` for every `is_video` route entry on `gpu_id` (a
    /// duplicated range appears once per handle naming it).
    pub fn collect_gpu_vidmem(&self, gpu_id: u32, out: &mut [(u32, u64, u64)]) -> usize {
        if gpu_id == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.memories_hwm && n < out.len() {
            let m = self.memories[i];
            if m.client != 0 && m.is_video && m.gpu_id == gpu_id {
                out[n] = (m.client, m.phys_or_token, m.size);
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Collects `(client, os_token, gpu_cacheable)` for every duped sysmem route entry on
    /// `gpu_id` that holds its own retained OS page refcount (`owns_os_ref == true`).
    pub fn collect_gpu_dup_sysmem(&self, gpu_id: u32, out: &mut [(u32, u64, bool)]) -> usize {
        if gpu_id == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.memories_hwm && n < out.len() {
            let m = self.memories[i];
            if m.client != 0
                && m.gpu_id == gpu_id
                && !m.is_video
                && m.owns_os_ref
                && m.phys_or_token != 0
            {
                out[n] = (m.client, m.phys_or_token, m.gpu_cacheable);
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Collects `(gpu_id, os_token, gpu_cacheable)` for all duped sysmem allocations owned by
    /// `client` that hold their own retained OS page refcount (`owns_os_ref == true`).
    pub fn collect_client_dup_sysmem(&self, client: u32, out: &mut [(u32, u64, bool)]) -> usize {
        if client == 0 {
            return 0;
        }
        let mut n = 0;
        let mut i = 0;
        while i < self.memories_hwm && n < out.len() {
            let m = self.memories[i];
            if m.client == client && !m.is_video && m.owns_os_ref && m.phys_or_token != 0 {
                out[n] = (m.gpu_id, m.phys_or_token, m.gpu_cacheable);
                n += 1;
            }
            i += 1;
        }
        n
    }

    pub fn track_vaspace(&mut self, meta: GspVaSpaceMeta) -> bool {
        if meta.client == 0 || meta.object == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0;
        while i < self.vaspaces_hwm {
            let entry = &self.vaspaces[i];
            if entry.client == meta.client && entry.object == meta.object {
                self.vaspaces[i] = meta;
                return true;
            }
            if entry.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.vaspaces[slot] = meta;
            true
        } else if self.vaspaces_hwm < MAX_GSP_VASPACES {
            self.vaspaces[self.vaspaces_hwm] = meta;
            self.vaspaces_hwm += 1;
            raise_peak(&mut self.peaks[5], self.vaspaces_hwm);
            true
        } else {
            false
        }
    }

    pub fn lookup_vaspace(&self, client: u32, object: u32) -> Option<GspVaSpaceMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0;
        while i < self.vaspaces_hwm {
            let entry = self.vaspaces[i];
            if entry.client == client && entry.object == object {
                return Some(entry);
            }
            i += 1;
        }
        None
    }

    pub fn set_vaspace_root_phys(&mut self, client: u32, object: u32, root_phys: u64) -> bool {
        let mut i = 0;
        while i < self.vaspaces_hwm {
            if self.vaspaces[i].client == client && self.vaspaces[i].object == object {
                self.vaspaces[i].root_phys = root_phys;
                return true;
            }
            i += 1;
        }
        false
    }

    /// Whether [`Self::track_bar1_mapping`] has a free slot. `NV_ESC_RM_MAP_MEMORY` asks before
    /// it maps, so it never makes a BAR1 mapping that a later unmap or update could not find.
    pub fn bar1_mapping_slot_free(&self) -> bool {
        if self.bar1_maps_hwm < MAX_GSP_BAR1_MAPS {
            return true;
        }
        let mut i = 0;
        while i < self.bar1_maps_hwm {
            if self.bar1_maps[i].client == 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    pub fn track_bar1_mapping(&mut self, map: GspBar1Mapping) -> bool {
        if map.client == 0 || map.memory == 0 {
            return false;
        }
        let mut i = 0;
        while i < self.bar1_maps_hwm {
            if self.bar1_maps[i].client == 0 {
                self.bar1_maps[i] = map;
                return true;
            }
            i += 1;
        }
        if self.bar1_maps_hwm < MAX_GSP_BAR1_MAPS {
            self.bar1_maps[self.bar1_maps_hwm] = map;
            self.bar1_maps_hwm += 1;
            raise_peak(&mut self.peaks[6], self.bar1_maps_hwm);
            true
        } else {
            false
        }
    }

    pub fn take_bar1_mapping(
        &mut self,
        client: u32,
        memory: u32,
        address: u64,
    ) -> Option<GspBar1Mapping> {
        let mut i = 0;
        while i < self.bar1_maps_hwm {
            let entry = self.bar1_maps[i];
            if entry.client == client && entry.memory == memory && entry.address == address {
                self.bar1_maps[i] = GspBar1Mapping::EMPTY;
                self.trim_bar1_maps_hwm();
                return Some(entry);
            }
            i += 1;
        }
        None
    }

    pub fn update_bar1_mapping(
        &mut self,
        client: u32,
        memory: u32,
        old_address: u64,
        new_address: u64,
    ) -> bool {
        let mut i = 0;
        while i < self.bar1_maps_hwm {
            if self.bar1_maps[i].client == client
                && self.bar1_maps[i].memory == memory
                && self.bar1_maps[i].address == old_address
            {
                self.bar1_maps[i].address = new_address;
                return true;
            }
            i += 1;
        }
        false
    }

    /// Returns `true` if `client` still has any tracked object of `class` on `gpu_id`.
    pub fn has_client_object_of_class(&self, client: u32, gpu_id: u32, class: u32) -> bool {
        if client == 0 || gpu_id == 0 {
            return false;
        }
        let mut i = 0;
        while i < self.objects_hwm {
            if self.objects[i].0 == client
                && self.objects[i].2 == gpu_id
                && self.objects[i].3 == class
            {
                return true;
            }
            i += 1;
        }
        false
    }

    pub fn remove_object(&mut self, client: u32, object: u32) {
        if client == 0 || object == 0 {
            return;
        }
        let mut i = 0;
        while i < self.objects_hwm {
            if self.objects[i].0 == client && self.objects[i].1 == object {
                self.objects[i] = (0, 0, 0, 0);
            }
            i += 1;
        }
        let mut m = 0;
        while m < self.memories_hwm {
            if self.memories[m].client == client && self.memories[m].object == object {
                self.memories[m] = GspMemoryMeta::EMPTY;
            }
            m += 1;
        }
        let mut c = 0;
        while c < self.channels_hwm {
            if self.channels[c].client == client && self.channels[c].object == object {
                self.channels[c] = GspChannelMeta::EMPTY;
            }
            c += 1;
        }
        let mut t = 0;
        while t < self.tsgs_hwm {
            if self.tsgs[t].client == client && self.tsgs[t].object == object {
                self.tsgs[t] = GspTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut v = 0;
        while v < self.vaspaces_hwm {
            if self.vaspaces[v].client == client && self.vaspaces[v].object == object {
                self.vaspaces[v] = GspVaSpaceMeta::EMPTY;
            }
            v += 1;
        }
        let mut s = 0;
        while s < self.subdevices_hwm {
            if self.subdevices[s].0 == client && self.subdevices[s].1 == object {
                self.subdevices[s] = (0, 0, 0, 0);
            }
            s += 1;
        }
        let mut b = 0;
        while b < self.bar1_maps_hwm {
            if self.bar1_maps[b].client == client && self.bar1_maps[b].memory == object {
                self.bar1_maps[b] = GspBar1Mapping::EMPTY;
            }
            b += 1;
        }
        self.trim_objects_hwm();
        self.trim_memories_hwm();
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_vaspaces_hwm();
        self.trim_subdevices_hwm();
        self.trim_bar1_maps_hwm();
    }

    /// Drops the channels and TSGs GSP-RM freed together with `parent` of `client` (a TSG or a
    /// Device), as stock's resource server frees the descendants of a freed object: the channels
    /// allocated under `parent`, the TSGs allocated under it, and the channels of those TSGs.
    /// Their ChIDs go back to the pool with the parent (`CpuRmFastCtrlState::remove_object`), so
    /// an entry left here would name another channel once its ChID is reused
    /// ([`Self::rc_notify_targets`], the token and channel-list lookups). Copies the dropped
    /// channels and TSGs into `chans` and `tsgs`, for the caller to release what they hold, and
    /// returns how many of each were copied. An entry beyond an output's length is dropped all
    /// the same and what it holds stays allocated, so outputs of `MAX_GSP_CHANNELS` and
    /// `MAX_GSP_TSGS` entries lose nothing. The children's handle entries stay: GSP-RM answers a
    /// later free or control of such a handle itself.
    pub fn remove_children_of(
        &mut self,
        client: u32,
        parent: u32,
        chans: &mut [GspChannelMeta],
        tsgs: &mut [GspTsgMeta],
    ) -> (usize, usize) {
        if client == 0 || parent == 0 {
            return (0, 0);
        }
        // Channels first, while the TSG entries still name their parents.
        let mut nc = 0usize;
        let mut c = 0usize;
        while c < self.channels_hwm {
            let ch = self.channels[c];
            let under = ch.client == client
                && ch.tsg_handle != 0
                && (ch.tsg_handle == parent
                    || self
                        .lookup_tsg(client, ch.tsg_handle)
                        .is_some_and(|t| t.parent == parent));
            if under {
                if nc < chans.len() {
                    chans[nc] = ch;
                    nc += 1;
                }
                self.channels[c] = GspChannelMeta::EMPTY;
            }
            c += 1;
        }
        let mut nt = 0usize;
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            let tsg = self.tsgs[t];
            if tsg.client == client && tsg.parent == parent {
                if nt < tsgs.len() {
                    tsgs[nt] = tsg;
                    nt += 1;
                }
                self.tsgs[t] = GspTsgMeta::EMPTY;
            }
            t += 1;
        }
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        (nc, nt)
    }

    pub fn purge_client(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        let mut i = 0;
        while i < self.clients_hwm {
            if self.clients[i].1 == client {
                self.clients[i] = (0, 0);
            }
            i += 1;
        }
        let mut j = 0;
        while j < self.objects_hwm {
            if self.objects[j].0 == client {
                self.objects[j] = (0, 0, 0, 0);
            }
            j += 1;
        }
        let mut m = 0;
        while m < self.memories_hwm {
            if self.memories[m].client == client {
                self.memories[m] = GspMemoryMeta::EMPTY;
            }
            m += 1;
        }
        let mut c = 0;
        while c < self.channels_hwm {
            if self.channels[c].client == client {
                self.channels[c] = GspChannelMeta::EMPTY;
            }
            c += 1;
        }
        let mut t = 0;
        while t < self.tsgs_hwm {
            if self.tsgs[t].client == client {
                self.tsgs[t] = GspTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut v = 0;
        while v < self.vaspaces_hwm {
            if self.vaspaces[v].client == client {
                self.vaspaces[v] = GspVaSpaceMeta::EMPTY;
            }
            v += 1;
        }
        let mut s = 0;
        while s < self.subdevices_hwm {
            if self.subdevices[s].0 == client {
                self.subdevices[s] = (0, 0, 0, 0);
            }
            s += 1;
        }
        let mut b = 0;
        while b < self.bar1_maps_hwm {
            if self.bar1_maps[b].client == client {
                self.bar1_maps[b] = GspBar1Mapping::EMPTY;
            }
            b += 1;
        }
        self.trim_clients_hwm();
        self.trim_objects_hwm();
        self.trim_memories_hwm();
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_vaspaces_hwm();
        self.trim_subdevices_hwm();
        self.trim_bar1_maps_hwm();
    }

    pub fn purge_gpu(&mut self, gpu_id: u32) {
        let mut i = 0;
        while i < self.clients_hwm {
            if self.clients[i].0 == gpu_id {
                self.clients[i] = (0, 0);
            }
            i += 1;
        }
        let mut j = 0;
        while j < self.objects_hwm {
            if self.objects[j].0 != 0 && self.objects[j].2 == gpu_id {
                self.objects[j] = (0, 0, 0, 0);
            }
            j += 1;
        }
        let mut m = 0;
        while m < self.memories_hwm {
            if self.memories[m].client != 0 && self.memories[m].gpu_id == gpu_id {
                self.memories[m] = GspMemoryMeta::EMPTY;
            }
            m += 1;
        }
        let mut c = 0;
        while c < self.channels_hwm {
            if self.channels[c].client != 0 && self.channels[c].gpu_id == gpu_id {
                self.channels[c] = GspChannelMeta::EMPTY;
            }
            c += 1;
        }
        let mut t = 0;
        while t < self.tsgs_hwm {
            if self.tsgs[t].client != 0 && self.tsgs[t].gpu_id == gpu_id {
                self.tsgs[t] = GspTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut v = 0;
        while v < self.vaspaces_hwm {
            if self.vaspaces[v].client != 0 && self.vaspaces[v].gpu_id == gpu_id {
                self.vaspaces[v] = GspVaSpaceMeta::EMPTY;
            }
            v += 1;
        }
        let mut s = 0;
        while s < self.subdevices_hwm {
            if self.subdevices[s].0 != 0 && self.subdevices[s].3 == gpu_id {
                self.subdevices[s] = (0, 0, 0, 0);
            }
            s += 1;
        }
        let mut b = 0;
        while b < self.bar1_maps_hwm {
            if self.bar1_maps[b].client != 0 && self.bar1_maps[b].gpu_id == gpu_id {
                self.bar1_maps[b] = GspBar1Mapping::EMPTY;
            }
            b += 1;
        }
        self.trim_clients_hwm();
        self.trim_objects_hwm();
        self.trim_memories_hwm();
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_vaspaces_hwm();
        self.trim_subdevices_hwm();
        self.trim_bar1_maps_hwm();
    }

    pub fn clear_all(&mut self) {
        let mut i = 0;
        while i < self.clients_hwm {
            // black_box prevents LLVM loop-idiom recognition from emitting a GOT memset.
            self.clients[i] = core::hint::black_box((0, 0));
            i += 1;
        }
        let mut j = 0;
        while j < self.objects_hwm {
            self.objects[j] = core::hint::black_box((0, 0, 0, 0));
            j += 1;
        }
        let mut m = 0;
        while m < self.memories_hwm {
            self.memories[m] = core::hint::black_box(GspMemoryMeta::EMPTY);
            m += 1;
        }
        let mut c = 0;
        while c < self.channels_hwm {
            self.channels[c] = core::hint::black_box(GspChannelMeta::EMPTY);
            c += 1;
        }
        let mut t = 0;
        while t < self.tsgs_hwm {
            self.tsgs[t] = core::hint::black_box(GspTsgMeta::EMPTY);
            t += 1;
        }
        let mut v = 0;
        while v < self.vaspaces_hwm {
            self.vaspaces[v] = core::hint::black_box(GspVaSpaceMeta::EMPTY);
            v += 1;
        }
        let mut s = 0;
        while s < self.subdevices_hwm {
            self.subdevices[s] = core::hint::black_box((0, 0, 0, 0));
            s += 1;
        }
        let mut b = 0;
        while b < self.bar1_maps_hwm {
            self.bar1_maps[b] = core::hint::black_box(GspBar1Mapping::EMPTY);
            b += 1;
        }
        self.clients_hwm = 0;
        self.objects_hwm = 0;
        self.memories_hwm = 0;
        self.channels_hwm = 0;
        self.tsgs_hwm = 0;
        self.vaspaces_hwm = 0;
        self.subdevices_hwm = 0;
        self.bar1_maps_hwm = 0;
    }
}

impl Default for GspRouteTable {
    fn default() -> Self {
        Self::new()
    }
}

/// `NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO` (`ctrl2080tmr.h`).
pub const CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: u32 = 0x2080_0406;

/// `NV_ERR_BUFFER_TOO_SMALL` (`nvstatuscodes.h`).
pub const STATUS_BUFFER_TOO_SMALL: NvStatus = NvStatus(0x0000_0002);

/// Largest flat `_V2` parameter block supported by the V1-to-V2 control translator
/// (`NV2080_CTRL_FB_GET_INFO_V2_PARAMS` = 1028 bytes, GCC-verified against 580.178.04).
pub const V2_CTRL_MAX_BYTES: usize = 1028;

/// Returns `true` when an `NV_ESC_RM_CONTROL` call targets the host CPU-RM client object
/// (`NV0000_CTRL_CMD_*`) or host-only `0xcb33` object and must not be forwarded to GSP-RM.
pub const fn is_cpu_rm_control(client: u32, object: u32, cmd: u32) -> bool {
    object == client || (cmd >> 16) == 0 || (cmd >> 16) == 0xcb33
}

/// Parameter-aware CPU-RM vs GSP-RM routing for `NV_ESC_RM_CONTROL`.
///
/// Mirrors 580.178.04 `subdevice_ctrl_timer_kernel.c:319-350` for `0x2080_0406`
/// (`NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO`):
/// - `cpuClkId >> 4 == 1` (`PROCESSOR_GSP`, e.g. `0x14`): forward to GSP-RM.
/// - `cpuClkId >> 4 != 1` (`PROCESSOR_CPU` or invalid): handle locally in CPU-RM.
/// `NV2080_CTRL_CMD_GPU_COMPUTE_POLICY` (CPU-RM local).
pub const CMD_GPU_COMPUTE_POLICY: u32 = 0x2080_0195;
/// `NV2080_CTRL_CMD_GPU_SET_COMPUTE_POLICY_CONFIG` (8 bytes: `config.type@0`,
/// `config.data.timeslice@4`). Stock runs it in CPU-RM (flags 0x107: PRIVILEGED, no
/// ROUTE_TO_PHYSICAL); here it goes to GSP-RM unless `compute_policy_local=1`.
pub const CMD_GPU_SET_COMPUTE_POLICY: u32 = 0x2080_0194;
/// `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST` (CPU-RM local).
pub const CMD_GPU_GET_ENGINE_CLASSLIST: u32 = 0x2080_0124;
/// `NV0080_CTRL_CMD_PERF_CUDA_LIMIT_CONTROL` (CPU-RM refcount control, 1 byte).
pub const CMD_PERF_SET_CUDA_LIMIT: u32 = 0x0080_1909;
/// `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` (340 bytes: `engineCount@0`, `engineList[84]@4`).
pub const CMD_GPU_GET_ENGINES_V2: u32 = 0x2080_0170;
/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` (8 bytes: `ceEngineType@0`, `pceMask@4`).
pub const CMD_CE_GET_CE_PCE_MASK: u32 = 0x2080_2a02;
/// `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` (0 bytes, `ctrl2080internal.h:1166`).
pub const CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0a70;
/// `NV2080_CTRL_CMD_CE_GET_CAPS_V2` (8 bytes: `ceEngineType@0`, `capsTbl[2]@4`).
pub const CMD_CE_GET_CAPS_V2: u32 = 0x2080_2a03;
/// `NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB` (4 bytes: `stubbedCeMask@0`).
pub const CMD_CE_UPDATE_CLASS_DB: u32 = 0x2080_2a06;
/// `NV2080_CTRL_CMD_CE_GET_PHYSICAL_CAPS` (8 bytes: `ceEngineType@0`, `capsTbl[2]@4`).
pub const CMD_CE_GET_PHYSICAL_CAPS: u32 = 0x2080_2a07;
/// `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (136 bytes: `capsTbl[64][2]` + `u64 present`).
pub const CMD_CE_GET_ALL_CAPS: u32 = 0x2080_2a0a;
/// `NV2080_CTRL_CMD_CE_GET_ALL_PHYSICAL_CAPS` (136 bytes: `capsTbl[64][2]` + `u64 present`).
pub const CMD_CE_GET_ALL_PHYSICAL_CAPS: u32 = 0x2080_2a0b;
/// `NV2080_CTRL_CMD_CE_UPDATE_PCE_LCE_MAPPINGS_V2` (156 bytes).
pub const CMD_CE_UPDATE_PCE_LCE_MAPPINGS_V2: u32 = 0x2080_2a0d;
/// `NV2080_CTRL_CMD_INTERNAL_CE_GET_PCE_CONFIG_FOR_LCE_TYPE` (28 bytes).
pub const CMD_CE_GET_PCE_CONFIG_FOR_LCE_TYPE: u32 = 0x2080_2a0f;
/// `NV2080_CTRL_CE_LCE_TYPE_SCRUB` (`ctrl2080ce.h`).
pub const CE_LCE_TYPE_SCRUB: u32 = 3;
/// Byte size of `NV2080_CTRL_CE_UPDATE_PCE_LCE_MAPPINGS_V2_PARAMS`.
pub const CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES: usize = 156;
/// Byte size of `NV2080_CTRL_INTERNAL_CE_GET_PCE_CONFIG_FOR_LCE_TYPE_PARAMS`.
pub const CE_GET_PCE_CONFIG_FOR_LCE_TYPE_BYTES: usize = 28;
/// `NV2080_CTRL_CE_UPDATE_PCE_LCE_MAPPINGS_INVALID_LCE` (`ctrl2080ce.h`).
pub const CE_INVALID_LCE: u32 = 0xf;

pub fn is_cpu_rm_control_with_params(client: u32, object: u32, cmd: u32, params: &[u8]) -> bool {
    if is_cpu_rm_control(client, object, cmd) {
        return true;
    }
    if (cmd & 0xffff_ff00) == 0x2080_3d00
        || matches!(
            cmd >> 16,
            CLASS_USER_SHARED_DATA | CLASS_P2P | CLASS_THIRD_PARTY_P2P
        )
    {
        return true;
    }
    if matches!(
        cmd,
        CMD_GPU_COMPUTE_POLICY
            | CMD_GPU_GET_ENGINE_CLASSLIST
            | 0x2080_1801 // NV2080_CTRL_CMD_BUS_GET_PCI_INFO
            | 0x2080_1803 // NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO
            | 0x0080_1806 // NV0080_CTRL_CMD_DMA_ADV_SCHED_GET_VA_CAPS
            | 0x0080_180d // NV0080_CTRL_CMD_DMA_GET_CAPS
            | 0x003e_0102 // NV003E_CTRL_CMD_GET_SURFACE_NUM_PHYS_PAGES
            | 0x003e_0103 // NV003E_CTRL_CMD_GET_SURFACE_PHYS_PAGES
            | CMD_PERF_SET_CUDA_LIMIT // NV0080_CTRL_CMD_PERF_CUDA_LIMIT_CONTROL
    ) {
        return true;
    }
    if cmd == CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO {
        return params.is_empty() || (params[0] >> 4) != 1;
    }
    false
}

/// [`is_cpu_rm_control_with_params`] under the `compute_policy_local` module parameter: when
/// it is set, `NV2080_CTRL_CMD_GPU_SET_COMPUTE_POLICY_CONFIG` (`0x2080_0194`) also stays in
/// CPU-RM beside GET (`0x2080_0195`), so the timeslice an administrator sets is the one GET
/// answers and CUDA reads. Off (the default), the answer is `is_cpu_rm_control_with_params`'s.
#[inline]
pub fn is_cpu_rm_control_with_policy(
    client: u32,
    object: u32,
    cmd: u32,
    params: &[u8],
    compute_policy_local: bool,
) -> bool {
    (compute_policy_local && cmd == CMD_GPU_SET_COMPUTE_POLICY)
        || is_cpu_rm_control_with_params(client, object, cmd, params)
}

/// Static per-architecture class lists for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST` (`0x2080_0124`).
/// Stored as `static` slices so no stack array or GOT `memcpy` is emitted.
static GA100_GR_CLASSES: [u32; 3] = [0xc6c0, 0xc697, 0x902d];
static GA100_COPY_CLASSES: [u32; 1] = [0xc6b5];
static GA100_HOST_CLASSES: [u32; 4] = [0xc56f, 0xc561, 0xa06c, 0x9067];
static GA100_NVDEC_CLASSES: [u32; 1] = [0xc6b0];

static ADA_GR_CLASSES: [u32; 3] = [0xc9c0, 0xc997, 0x902d];
static ADA_COPY_CLASSES: [u32; 1] = [0xc8b5];

static GH100_GR_CLASSES: [u32; 3] = [0xcbc0, 0xcb97, 0x902d];
static GH100_COPY_CLASSES: [u32; 1] = [0xc8b5];
static GH100_HOST_CLASSES: [u32; 6] = [0xc86f, 0xc56f, 0xc661, 0xc561, 0xa06c, 0x9067];

static GB100_GR_CLASSES: [u32; 4] = [0xcdc0, 0xcd97, 0xcd40, 0x902d];
static GB100_COPY_CLASSES: [u32; 1] = [0xc9b5];
static GB100_HOST_CLASSES: [u32; 7] = [0xc96f, 0xc86f, 0xc56f, 0xc661, 0xc561, 0xa06c, 0x9067];

/// Verified against MIT open-gpu-kernel-modules 580.178.04 `src/nvidia/generated/g_gpu_class_list.c:2834-2934`.
static GB202_GR_CLASSES: [u32; 4] = [0xcec0, 0xce97, 0xcd40, 0x902d];
static GB202_COPY_CLASSES: [u32; 1] = [0xcab5];
static GB202_HOST_CLASSES: [u32; 9] = [
    0xca6f, 0xc96f, 0xc86f, 0xc56f, 0xc761, 0xc661, 0xc561, 0xa06c, 0x9067,
];
static GB202_NVDEC_CLASSES: [u32; 1] = [0xcfb0];

/// Returns the static GA100 class list slice for a 580.178.04 `NV2080_ENGINE_TYPE_*` value.
pub fn ga100_engine_classlist(engine_type: u32) -> &'static [u32] {
    match engine_type {
        // NV2080_ENGINE_TYPE_GR0 (1)
        0x01 => &GA100_GR_CLASSES,
        // NV2080_ENGINE_TYPE_COPY0..COPY9 (0x09..=0x12)
        0x09..=0x12 => &GA100_COPY_CLASSES,
        // NV2080_ENGINE_TYPE_NVDEC0..NVDEC4 (0x13..=0x17)
        0x13..=0x17 => &GA100_NVDEC_CLASSES,
        // NV2080_ENGINE_TYPE_SW (0x22) | NV2080_ENGINE_TYPE_HOST (0x27)
        0x22 | 0x27 => &GA100_HOST_CLASSES,
        _ => &[],
    }
}

/// Returns the architecture-appropriate engine classlist for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST`
/// (`0x2080_0124`) from `(PMC_BOOT_0, PMC_BOOT_42)`, preferring `PMC_BOOT_42` when valid.
pub fn engine_classlist_for_boot(boot0: u32, boot42: u32, engine_type: u32) -> &'static [u32] {
    let arch = if boot42 != 0 && boot42 != u32::MAX {
        (boot42 >> 24) & 0x3f
    } else {
        ((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)
    };
    match arch {
        0x1b | 0x1c => match engine_type {
            0x01..=0x08 => &GB202_GR_CLASSES,
            0x09..=0x12 => &GB202_COPY_CLASSES,
            0x13..=0x17 => &GB202_NVDEC_CLASSES,
            0x22 | 0x27 => &GB202_HOST_CLASSES,
            _ => &[],
        },
        0x1a => match engine_type {
            0x01..=0x08 => &GB100_GR_CLASSES,
            0x09..=0x12 => &GB100_COPY_CLASSES,
            0x13..=0x17 => &GB202_NVDEC_CLASSES,
            0x22 | 0x27 => &GB100_HOST_CLASSES,
            _ => &[],
        },
        0x18 => match engine_type {
            0x01..=0x08 => &GH100_GR_CLASSES,
            0x09..=0x12 => &GH100_COPY_CLASSES,
            0x13..=0x17 => &GA100_NVDEC_CLASSES,
            0x22 | 0x27 => &GH100_HOST_CLASSES,
            _ => &[],
        },
        0x19 => match engine_type {
            0x01 => &ADA_GR_CLASSES,
            0x09..=0x12 => &ADA_COPY_CLASSES,
            0x13..=0x17 => &GA100_NVDEC_CLASSES,
            0x22 | 0x27 => &GA100_HOST_CLASSES,
            _ => &[],
        },
        _ => ga100_engine_classlist(engine_type),
    }
}

/// Returns the architecture-appropriate engine classlist for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST`
/// (`0x2080_0124`) based on `PMC_BOOT_0`.
pub fn engine_classlist_for_boot0(boot0: u32, engine_type: u32) -> &'static [u32] {
    engine_classlist_for_boot(boot0, 0, engine_type)
}

fn fill_engine_classlist_ctrl(
    classes: &'static [u32],
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    let requested = rd_u32(params, 4) as usize;
    let list_ptr = rd_u64(params, 8);
    if list_ptr == 0 {
        wr_u32(params, 4, classes.len() as u32);
        return status::OK;
    }
    if requested < classes.len() || nested.len() < classes.len() * 4 {
        wr_u32(params, 4, classes.len() as u32);
        return STATUS_BUFFER_TOO_SMALL;
    }
    let mut i = 0usize;
    while i < classes.len() {
        wr_u32(nested, i * 4, classes[i]);
        i += 1;
    }
    wr_u32(params, 4, classes.len() as u32);
    status::OK
}

/// Local CPU-RM handler for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST` (`0x2080_0124`, 16 B:
/// `engineType@0`, `numClasses@4`, `classList@8`) on GA100.
#[inline(never)]
pub fn ga100_engine_classlist_ctrl(params: &mut [u8], nested: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let engine_type = rd_u32(params, 0);
    fill_engine_classlist_ctrl(ga100_engine_classlist(engine_type), params, nested)
}

/// Architecture-aware CPU-RM handler for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST` (`0x2080_0124`)
/// preferring `PMC_BOOT_42` when valid (`!= 0 && != u32::MAX`).
#[inline(never)]
pub fn engine_classlist_ctrl_for_boot(
    boot0: u32,
    boot42: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let engine_type = rd_u32(params, 0);
    fill_engine_classlist_ctrl(
        engine_classlist_for_boot(boot0, boot42, engine_type),
        params,
        nested,
    )
}

/// Architecture-aware CPU-RM handler for `NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST` (`0x2080_0124`).
#[inline(never)]
pub fn engine_classlist_ctrl_for_boot0(
    boot0: u32,
    params: &mut [u8],
    nested: &mut [u8],
) -> NvStatus {
    engine_classlist_ctrl_for_boot(boot0, 0, params, nested)
}

/// Result of encoding a pointer-bearing v1 `RM_CONTROL` into its flat 580.178.04 `_V2` wire form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2Encoded {
    /// Zero-length list query that completes immediately with `NV_OK` without an RPC.
    ShortCircuitOk,
    /// Send `GSP_RM_CONTROL` with `v2_cmd` and `&mut v2_buf[..v2_len]`.
    Call { v2_cmd: u32, v2_len: usize },
}

#[derive(Clone, Copy)]
enum V2CtrlKind {
    /// `(count: u32 @ 0, list: NvP64 @ 8 [, grRouteInfo @ 16])` ->
    /// `(count: u32 @ 0, list: [8B; max] @ 4 [, grRouteInfo @ gr_route_off])`.
    InfoList {
        v2_cmd: u32,
        v1_params_len: usize,
        v2_params_len: usize,
        max_count: usize,
        has_v1_gr_route: bool,
        gr_route_off: usize,
    },
    /// `(count: u32 @ 0, list: NvP64 @ 8)` -> `(count: u32 @ 0, list: [u32; max] @ 4)`.
    U32List {
        v2_cmd: u32,
        v2_params_len: usize,
        max_count: usize,
    },
    /// `(size: u32 @ 0, tbl: NvP64 @ 8 [, instanceId: u32 @ 16])` or
    /// `(ceEngineType: u32 @ 0, size: u32 @ 4, tbl: NvP64 @ 8)` -> flat `capsTbl`.
    CapsTbl {
        v2_cmd: u32,
        v1_params_len: usize,
        v2_params_len: usize,
        tbl_size: usize,
        ce_engine_type: bool,
        v1_instance_off: usize,
        v2_instance_off: usize,
    },
}

/// `sizeof(NV2080_CTRL_GR_GET_INFO_V2_PARAMS)` (`NV2080_CTRL_CMD_GR_GET_INFO_V2`, `0x2080_1228`)
/// of the active GSP-RM ABI: 488 bytes under 580.178.04 (`grInfoList[58]`, `grRouteInfo` at
/// 472), 528 under 615.71.09 (`grInfoList[63]`, at 512). GSP-RM refuses any other `paramsSize`
/// with `NV_ERR_INVALID_PARAM_STRUCT` (`resControlLookup`). In both layouts the count is at 0
/// and the first entry's index and data at 4 and 8.
pub const fn gr_get_info_v2_bytes(is_615: bool) -> usize {
    if is_615 {
        528
    } else {
        488
    }
}

const fn v2_spec_for_cmd(cmd: u32, is_615: bool) -> Option<V2CtrlKind> {
    match cmd {
        // NV2080_CTRL_CMD_GR_GET_INFO (32B) -> _V2:
        // 580: 488B (list[58]@4, grRouteInfo@472); 615: 528B (list[63]@4, grRouteInfo@512).
        0x2080_1201 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x2080_1228,
            v1_params_len: 32,
            v2_params_len: if is_615 { 528 } else { 488 },
            max_count: if is_615 { 63 } else { 58 },
            has_v1_gr_route: true,
            gr_route_off: if is_615 { 512 } else { 472 },
        }),
        // NV2080_CTRL_CMD_BUS_GET_INFO (16B) -> _V2 (420B: count@0, list[52]@4)
        0x2080_1802 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x2080_1823,
            v1_params_len: 16,
            v2_params_len: 420,
            max_count: 52,
            has_v1_gr_route: false,
            gr_route_off: 0,
        }),
        // NV2080_CTRL_CMD_BIOS_GET_INFO (16B) -> _V2 (124B: count@0, list[15]@4)
        0x2080_0802 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x2080_0810,
            v1_params_len: 16,
            v2_params_len: 124,
            max_count: 15,
            has_v1_gr_route: false,
            gr_route_off: 0,
        }),
        // NV2080_CTRL_CMD_GPU_GET_INFO (16B) -> _V2:
        // 580: 564B (list[70]@4); 615: 580B (list[72]@4).
        0x2080_0101 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x2080_0102,
            v1_params_len: 16,
            v2_params_len: if is_615 { 580 } else { 564 },
            max_count: if is_615 { 72 } else { 70 },
            has_v1_gr_route: false,
            gr_route_off: 0,
        }),
        // NV2080_CTRL_CMD_FB_GET_INFO (16B) -> _V2 (1028B: count@0, list[128]@4)
        0x2080_1301 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x2080_1303,
            v1_params_len: 16,
            v2_params_len: 1028,
            max_count: 128,
            has_v1_gr_route: false,
            gr_route_off: 0,
        }),
        // NV0080_CTRL_CMD_GR_GET_INFO (16B) -> _V2:
        // 580: 488B (list[58]@4, grRouteInfo@472); 615: 528B (list[63]@4, grRouteInfo@512).
        0x0080_1104 => Some(V2CtrlKind::InfoList {
            v2_cmd: 0x0080_1110,
            v1_params_len: 16,
            v2_params_len: if is_615 { 528 } else { 488 },
            max_count: if is_615 { 63 } else { 58 },
            has_v1_gr_route: false,
            gr_route_off: if is_615 { 512 } else { 472 },
        }),
        // NV2080_CTRL_CMD_GPU_GET_ENGINES (16B) -> _V2 (340B: engineCount@0, engineList[84]@4)
        0x2080_0123 => Some(V2CtrlKind::U32List {
            v2_cmd: 0x2080_0170,
            v2_params_len: 340,
            max_count: 84,
        }),
        // NV0080_CTRL_CMD_GPU_GET_CLASSLIST (16B) -> _V2 (804B: numClasses@0, classList[200]@4)
        0x0080_0201 => Some(V2CtrlKind::U32List {
            v2_cmd: 0x0080_0292,
            v2_params_len: 804,
            max_count: 200,
        }),
        // NV0080_CTRL_CMD_GR_GET_CAPS (16B) -> _V2 (48B: capsTbl[23]@0, grRouteInfo@24, bCapsPopulated@40)
        0x0080_1102 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1109,
            v1_params_len: 16,
            v2_params_len: 48,
            tbl_size: 23,
            ce_engine_type: false,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        // NV0080_CTRL_CMD_FB_GET_CAPS (16B) -> _V2 (3B: capsTbl[3]@0)
        0x0080_1301 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1307,
            v1_params_len: 16,
            v2_params_len: 3,
            tbl_size: 3,
            ce_engine_type: false,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        // NV0080_CTRL_CMD_HOST_GET_CAPS (16B) -> _V2 (3B: capsTbl[3]@0)
        0x0080_1401 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1402,
            v1_params_len: 16,
            v2_params_len: 3,
            tbl_size: 3,
            ce_engine_type: false,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        // NV0080_CTRL_CMD_FIFO_GET_CAPS (16B) -> _V2 (2B: capsTbl[2]@0)
        0x0080_1701 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1713,
            v1_params_len: 16,
            v2_params_len: 2,
            tbl_size: 2,
            ce_engine_type: false,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        // NV0080_CTRL_CMD_MSENC_GET_CAPS (16B: size@0, ptr@8) -> _V2:
        // 580: 12B (capsTbl[5]@0, instanceId@8); 615: 12B (capsTbl[6]@0, instanceId@8).
        0x0080_1b01 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1b02,
            v1_params_len: 16,
            v2_params_len: 12,
            tbl_size: if is_615 { 6 } else { 5 },
            ce_engine_type: false,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        // NV0080_CTRL_CMD_BSP_GET_CAPS (24B: size@0, ptr@8, instanceId@16) -> _V2 (12B: capsTbl[8]@0, instanceId@8)
        0x0080_1c01 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x0080_1c02,
            v1_params_len: 24,
            v2_params_len: 12,
            tbl_size: 8,
            ce_engine_type: false,
            v1_instance_off: 16,
            v2_instance_off: 8,
        }),
        // NV2080_CTRL_CMD_CE_GET_CAPS (16B: ceEngineType@0, capsTblSize@4, capsTbl@8) -> _V2 (8B: ceEngineType@0, capsTbl[2]@4)
        0x2080_2a01 => Some(V2CtrlKind::CapsTbl {
            v2_cmd: 0x2080_2a03,
            v1_params_len: 16,
            v2_params_len: 8,
            tbl_size: 2,
            ce_engine_type: true,
            v1_instance_off: 0,
            v2_instance_off: 0,
        }),
        _ => None,
    }
}

#[inline]
fn novec_zero(dst: &mut [u8]) {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = core::hint::black_box(0u8);
        i += 1;
    }
}

#[inline]
fn novec_copy(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    while i < n {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
}

#[inline]
fn rd_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn rd_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn wr_u64(buf: &mut [u8], off: usize, val: u64) {
    let b = val.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

#[inline]
fn wr_u32(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

/// Encodes a pointer-bearing v1 `RM_CONTROL` into its exact 580.178.04 flat inline `_V2` buffer.
#[inline(never)]
pub fn v1_ctrl_encode_to_v2(
    cmd: u32,
    params: &[u8],
    nested: &[u8],
    v2_buf: &mut [u8],
) -> Option<Result<V2Encoded, NvStatus>> {
    v1_ctrl_encode_to_v2_for_abi(cmd, params, nested, v2_buf, false)
}

/// Encodes a pointer-bearing v1 `RM_CONTROL` into its exact 580.178.04 or 615.71.09 flat inline
/// `_V2` buffer. Never touches heap or large stack buffers; caller supplies `v2_buf` of at least
/// [`V2_CTRL_MAX_BYTES`] bytes.
#[inline(never)]
pub fn v1_ctrl_encode_to_v2_for_abi(
    cmd: u32,
    params: &[u8],
    nested: &[u8],
    v2_buf: &mut [u8],
    is_615: bool,
) -> Option<Result<V2Encoded, NvStatus>> {
    let spec = v2_spec_for_cmd(cmd, is_615)?;
    match spec {
        V2CtrlKind::InfoList {
            v2_cmd,
            v1_params_len,
            v2_params_len,
            max_count,
            has_v1_gr_route,
            gr_route_off,
        } => {
            if params.len() < v1_params_len || v2_buf.len() < v2_params_len {
                return Some(Err(status::INVALID_PARAM_STRUCT));
            }
            let count = rd_u32(params, 0) as usize;
            let list_ptr = rd_u64(params, 8);
            if count == 0 {
                return Some(Ok(V2Encoded::ShortCircuitOk));
            }
            if list_ptr == 0 {
                return Some(Err(status::INVALID_POINTER));
            }
            if count > max_count || nested.len() < count * 8 {
                return Some(Err(status::INVALID_ARGUMENT));
            }
            let out = &mut v2_buf[..v2_params_len];
            novec_zero(out);
            wr_u32(out, 0, count as u32);
            novec_copy(&mut out[4..4 + count * 8], &nested[..count * 8]);
            if has_v1_gr_route {
                novec_copy(&mut out[gr_route_off..gr_route_off + 16], &params[16..32]);
            }
            Some(Ok(V2Encoded::Call {
                v2_cmd,
                v2_len: v2_params_len,
            }))
        }
        V2CtrlKind::U32List {
            v2_cmd,
            v2_params_len,
            max_count: _,
        } => {
            if params.len() < 16 || v2_buf.len() < v2_params_len {
                return Some(Err(status::INVALID_PARAM_STRUCT));
            }
            novec_zero(&mut v2_buf[..v2_params_len]);
            Some(Ok(V2Encoded::Call {
                v2_cmd,
                v2_len: v2_params_len,
            }))
        }
        V2CtrlKind::CapsTbl {
            v2_cmd,
            v1_params_len,
            v2_params_len,
            tbl_size,
            ce_engine_type,
            v1_instance_off,
            v2_instance_off,
        } => {
            if params.len() < v1_params_len || v2_buf.len() < v2_params_len {
                return Some(Err(status::INVALID_PARAM_STRUCT));
            }
            let size_off = if ce_engine_type { 4 } else { 0 };
            let caps_size = rd_u32(params, size_off) as usize;
            let caps_ptr = rd_u64(params, 8);
            if caps_ptr == 0 {
                return Some(Err(status::INVALID_POINTER));
            }
            if caps_size == 0 || caps_size > tbl_size || nested.len() < caps_size {
                return Some(Err(status::INVALID_ARGUMENT));
            }
            let out = &mut v2_buf[..v2_params_len];
            novec_zero(out);
            if ce_engine_type {
                wr_u32(out, 0, rd_u32(params, 0));
            }
            if v1_instance_off != 0 {
                wr_u32(out, v2_instance_off, rd_u32(params, v1_instance_off));
            }
            Some(Ok(V2Encoded::Call {
                v2_cmd,
                v2_len: v2_params_len,
            }))
        }
    }
}

/// Decodes a successful 580.178.04 `_V2` `GSP_RM_CONTROL` reply back into the caller v1 buffers.
#[inline(never)]
pub fn v1_ctrl_decode_from_v2(
    cmd: u32,
    v2_buf: &[u8],
    params: &mut [u8],
    nested: &mut [u8],
) -> Result<(), NvStatus> {
    v1_ctrl_decode_from_v2_for_abi(cmd, v2_buf, params, nested, false)
}

/// Decodes a successful 580.178.04 or 615.71.09 `_V2` `GSP_RM_CONTROL` reply back into the
/// caller v1 `params` and `nested` kernel buffers.
#[inline(never)]
pub fn v1_ctrl_decode_from_v2_for_abi(
    cmd: u32,
    v2_buf: &[u8],
    params: &mut [u8],
    nested: &mut [u8],
    is_615: bool,
) -> Result<(), NvStatus> {
    let Some(spec) = v2_spec_for_cmd(cmd, is_615) else {
        return Err(status::NOT_SUPPORTED);
    };
    match spec {
        V2CtrlKind::InfoList {
            v1_params_len,
            v2_params_len,
            max_count,
            has_v1_gr_route,
            gr_route_off,
            ..
        } => {
            if params.len() < v1_params_len || v2_buf.len() < v2_params_len {
                return Err(status::INVALID_PARAM_STRUCT);
            }
            let count = (rd_u32(params, 0) as usize).min(max_count);
            let bytes = count * 8;
            if nested.len() < bytes {
                return Err(status::INVALID_ARGUMENT);
            }
            novec_copy(&mut nested[..bytes], &v2_buf[4..4 + bytes]);
            if has_v1_gr_route {
                novec_copy(&mut params[16..32], &v2_buf[gr_route_off..gr_route_off + 16]);
            }
            Ok(())
        }
        V2CtrlKind::U32List {
            v2_params_len,
            max_count,
            ..
        } => {
            if params.len() < 16 || v2_buf.len() < v2_params_len {
                return Err(status::INVALID_PARAM_STRUCT);
            }
            let v1_count = rd_u32(params, 0) as usize;
            let list_ptr = rd_u64(params, 8);
            let actual = (rd_u32(v2_buf, 0) as usize).min(max_count);
            if list_ptr != 0 {
                if v1_count < actual || nested.len() < actual * 4 {
                    return Err(STATUS_BUFFER_TOO_SMALL);
                }
                novec_copy(&mut nested[..actual * 4], &v2_buf[4..4 + actual * 4]);
            }
            wr_u32(params, 0, actual as u32);
            Ok(())
        }
        V2CtrlKind::CapsTbl {
            v1_params_len,
            v2_params_len,
            tbl_size,
            ce_engine_type,
            ..
        } => {
            if params.len() < v1_params_len || v2_buf.len() < v2_params_len {
                return Err(status::INVALID_PARAM_STRUCT);
            }
            let size_off = if ce_engine_type { 4 } else { 0 };
            let v2_tbl_off = if ce_engine_type { 4 } else { 0 };
            let caps_size = (rd_u32(params, size_off) as usize).min(tbl_size);
            if nested.len() < caps_size {
                return Err(status::INVALID_ARGUMENT);
            }
            novec_copy(&mut nested[..caps_size], &v2_buf[v2_tbl_off..v2_tbl_off + caps_size]);
            Ok(())
        }
    }
}

/// Returns `true` for any embedded-pointer `RM_CONTROL` command listed in 580.178.04
/// `embedded_param_copy.c` that does not have a `_V2` translator above.
///
/// Forwarding any of these raw over `GSP_RM_CONTROL` passes an unmapped userspace `NvP64`
/// pointer into RISC-V GSP-RM and crashes GSP (`GSP_MAILBOX0 = 0xca`).
pub const fn is_untranslated_pointer_control(cmd: u32) -> bool {
    let cls = cmd >> 16;
    if matches!(cls, 0x402c | 0xb06f | 0xa0bc) {
        return true;
    }
    matches!(
        cmd,
        0x2080_1336 // NV2080_CTRL_CMD_FB_GET_AMAP_CONF
            | 0x83de_0315 // NV83DE_CTRL_CMD_DEBUG_READ_MEMORY
            | 0x83de_0316 // NV83DE_CTRL_CMD_DEBUG_WRITE_MEMORY
            | 0x83de_0326 // NV83DE_CTRL_CMD_DEBUG_READ_BATCH_MEMORY
            | 0x83de_0327 // NV83DE_CTRL_CMD_DEBUG_WRITE_BATCH_MEMORY
            | 0x2080_0803 // NV2080_CTRL_CMD_BIOS_GET_NBSI
            | 0x2080_0806 // NV2080_CTRL_CMD_BIOS_GET_NBSI_OBJ
            | 0x2080_0122 // NV2080_CTRL_CMD_GPU_EXEC_REG_OPS
            | 0x2080_0610 // NV2080_CTRL_CMD_I2C_ACCESS
            | 0x2080_2204 // NV2080_CTRL_CMD_RC_READ_VIRTUAL_MEM
            | 0x0080_180f // NV0080_CTRL_CMD_DMA_UPDATE_PDE_2
            | 0x2080_2402 // NV2080_CTRL_CMD_NVD_GET_DUMP
            | 0x0041_0110 // NV0041_CTRL_CMD_GET_SURFACE_INFO
            | 0x2080_01e8 // NV2080_CTRL_CMD_GPU_RPC_GSP_TEST
            | 0x2080_016e // NV2080_CTRL_GPU_GET_NVENC_SW_SESSION_INFO
            | 0x2080_1310 // NV2080_CTRL_CMD_FB_GET_BAR1_OFFSET
            | 0x2080_1327 // NV2080_CTRL_CMD_FB_GET_COMPBITCOPY_INFO
            | 0x2080_1349 // NV2080_CTRL_CMD_FB_GET_CLIENT_ALLOCATION_INFO
            | 0x2080_110b // NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS
            | 0x2080_2002 // NV2080_CTRL_CMD_PERF_GET_LEVEL_INFO
            | 0x0080_1802 // NV0080_CTRL_CMD_DMA_FILL_PTE_MEM
            | 0x90f1_0101 // NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT
            | 0x0041_0114 // NV0041_CTRL_CMD_GET_FBMEM_BUS_ADDR
            | 0x003e_0103 // NV003E_CTRL_CMD_GET_SURFACE_PHYS_PAGES
            | 0x0073_0120 // NV0073_CTRL_CMD_SYSTEM_EXECUTE_ACPI_METHOD
            | 0x2080_01f2 // NV2080_CTRL_CMD_GSP_CRYPTO_CONTROL (615.71.09)
            | 0xa083_0103 // NVA083_CTRL_CMD_VIRTUAL_DISPLAY_GET_DEFAULT_EDID (615.71.09)
    )
}

/// `NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS` (`ctrl2080fifo.h:339`).
pub const CMD_FIFO_DISABLE_CHANNELS: u32 = 0x2080_110b;
/// `sizeof(NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS)` (`ctrl2080fifo.h:345-355`): `bDisable`
/// at 0, `numChannels` at 4, `bOnlyDisableScheduling` at 8, `bRewindGpPut` at 9,
/// `pRunlistPreemptEvent` (`NvP64`, 8-byte aligned) at 16, `hClientList[64]` at 24 and
/// `hChannelList[64]` at 280.
pub const FIFO_DISABLE_CHANNELS_PARAMS_BYTES: usize = 536;
/// `NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES` (`ctrl2080fifo.h:341`).
pub const FIFO_DISABLE_CHANNELS_MAX_ENTRIES: u32 = 64;
const FIFO_DISABLE_CHANNELS_NUM_OFF: usize = 4;
const FIFO_DISABLE_CHANNELS_EVENT_OFF: usize = 16;
const FIFO_DISABLE_CHANNELS_CLIENTS_OFF: usize = 24;
const FIFO_DISABLE_CHANNELS_CHANNELS_OFF: usize = 280;

/// Whether a user `NV2080_CTRL_CMD_FIFO_DISABLE_CHANNELS` may go to GSP-RM as it is. The
/// command is on the pointer denylist ([`is_untranslated_pointer_control`]) for
/// `pRunlistPreemptEvent`, a kernel event handle: stock refuses a non-NULL one from a user
/// client with `NV_ERR_INSUFFICIENT_PERMISSIONS` and forwards everything else to GSP-RM as the
/// flat struct (`subdeviceCtrlCmdFifoDisableChannels_IMPL`, `kernel_fifo_ctrl.c:747-783`; FINN
/// does not serialize this interface). Here it goes only with the exact struct size, a NULL
/// `pRunlistPreemptEvent`, at most [`FIFO_DISABLE_CHANNELS_MAX_ENTRIES`] channels, and each of
/// the first `numChannels` entries naming a client the caller owns (`owns_client`) and a
/// channel route of that client (`is_channel`), so a caller can stop only its own channels;
/// GSP-RM gets the client handles as they are. `Err` is the status to answer,
/// `NV_ERR_INSUFFICIENT_PERMISSIONS`.
pub fn fifo_disable_channels_check(
    params: &[u8],
    owns_client: &dyn Fn(u32) -> bool,
    is_channel: &dyn Fn(u32, u32) -> bool,
) -> Result<(), NvStatus> {
    if params.len() != FIFO_DISABLE_CHANNELS_PARAMS_BYTES
        || rd_u64(params, FIFO_DISABLE_CHANNELS_EVENT_OFF) != 0
    {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    let count = rd_u32(params, FIFO_DISABLE_CHANNELS_NUM_OFF);
    if count > FIFO_DISABLE_CHANNELS_MAX_ENTRIES {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    let mut i = 0usize;
    while i < count as usize {
        let client = rd_u32(params, FIFO_DISABLE_CHANNELS_CLIENTS_OFF + 4 * i);
        let channel = rd_u32(params, FIFO_DISABLE_CHANNELS_CHANNELS_OFF + 4 * i);
        if !owns_client(client) || !is_channel(client, channel) {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        i += 1;
    }
    Ok(())
}

/// Returns `true` for Linux OS-event classes whose fd translation runs locally in CPU-RM.
pub const fn is_os_event_class(class: u32) -> bool {
    matches!(class, 0x0005 | 0x0078 | 0x0079 | 0x007e)
}

/// Returns `true` for BAR0 register-window classes that userspace maps via `NV_ESC_RM_MAP_MEMORY`.
pub const fn is_register_window_class(class: u32) -> bool {
    matches!(class, 0xc361 | 0xc461 | 0xc561 | 0xc661 | 0xc761 | 0x90e6)
}

/// Returns `true` for classes mirrored in both local `ControlNode` and live GSP-RM.
/// `AMPERE_USERMODE_A` (`0xc561`) and `GF100_SUBDEVICE_MASTER` (`0x90e6`) remain 100%
/// CPU-RM local (matching 580.178.04 `usermode_api.c`).
pub const fn is_mirror_local_alloc_class(class: u32) -> bool {
    class == CLASS_DEVICE || class == CLASS_SUBDEVICE || class == CLASS_FERMI_VASPACE_A
}

/// Handles `0x0000_0d01` (`NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE`, 12 bytes) for
/// GSP-tracked memory handles (`0x40` vidmem -> `ADDR_SPACE_FBMEM = 2`, `0x3e`/`0x71` sysmem ->
/// `ADDR_SPACE_SYSMEM = 1`, `0x50a0` virtual -> `INVALID_ARGUMENT`). Returns `None` for handles
/// not in `routes` so CPU-RM (`node.classes`) handles `0xc461`/`0xc561`/`0xde`/local memory.
pub fn gsp_addr_space_type_ctrl(
    routes: &GspRouteTable,
    h_client: u32,
    params: &mut [u8],
) -> Option<NvStatus> {
    if params.len() < 12 {
        return None;
    }
    let h_obj = rd_u32(params, 0);
    if let Some(meta) = routes.lookup_memory(h_client, h_obj) {
        let addr_space = if meta.is_video {
            crate::rmapi::memory::ADDR_SPACE_FBMEM
        } else {
            crate::rmapi::memory::ADDR_SPACE_SYSMEM
        };
        wr_u32(params, 8, addr_space);
        return Some(NvStatus::OK);
    }
    if matches!(
        routes.lookup_object(h_client, h_obj),
        Some((_, CLASS_NV50_MEMORY_VIRTUAL))
    ) {
        return Some(crate::rmapi::status::INVALID_ARGUMENT);
    }
    None
}

/// Handles `0x0041_0110` (`NV0041_CTRL_CMD_GET_SURFACE_INFO`, 16 bytes + nested `(index, data)`
/// pairs) for GSP-tracked `0x40` vidmem or sysmem handles, matching `gpu.rs:5356`.
pub fn gsp_mem_surface_info_ctrl(
    meta: &GspMemoryMeta,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    if params.len() != 16 {
        return crate::rmapi::status::INVALID_ARGUMENT;
    }
    let count = rd_u32(params, 0) as usize;
    let list_ptr = rd_u64(params, 8);
    if count == 0 || list_ptr == 0 {
        return NvStatus::OK;
    }
    if count > 64 || nested.len() < count * 8 {
        return crate::rmapi::status::INVALID_ARGUMENT;
    }
    let mut i = 0;
    while i < count {
        let idx = rd_u32(nested, i * 8);
        let val = match idx {
            1 => 0, // ATTRS (uncompressed, non-tiled)
            2 => meta.size as u32,
            3 => (meta.size >> 32) as u32,
            5 => 0, // COMPR_COVERAGE
            7 => {
                let pages = meta.size >> 12;
                if pages > u32::MAX as u64 {
                    return crate::rmapi::status::OUT_OF_RANGE;
                }
                pages as u32
            }
            8 => 0, // ATTRS2
            9 => {
                if meta.is_video {
                    crate::rmapi::memory::ADDR_SPACE_FBMEM
                } else {
                    crate::rmapi::memory::ADDR_SPACE_SYSMEM
                }
            }
            _ => return crate::rmapi::status::INVALID_ARGUMENT,
        };
        wr_u32(nested, i * 8 + 4, val);
        i += 1;
    }
    NvStatus::OK
}

/// Handles `0x0080_170d` (`NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST`, 24 bytes + nested
/// `pChannelHandleList` -> `pChannelList`) using authoritative hardware `chid` values recorded
/// in `GspRouteTable` on `0xc56f` channel allocation.
pub fn gsp_fifo_channellist_ctrl(
    routes: &GspRouteTable,
    client: u32,
    params: &[u8],
    nested: &mut [u8],
) -> NvStatus {
    if params.len() != 24 {
        return crate::rmapi::status::INVALID_ARGUMENT;
    }
    let num = rd_u32(params, 0) as usize;
    if num == 0 {
        return NvStatus::OK;
    }
    if num > crate::rmapi::node::CHANNEL_LIST_MAX as usize
        || num.checked_mul(4).is_none_or(|bytes| nested.len() < bytes)
    {
        return crate::rmapi::status::INVALID_ARGUMENT;
    }
    let mut i = 0;
    while i < num {
        let h_chan = rd_u32(nested, i * 4);
        let Some(ch) = routes.lookup_channel(client, h_chan) else {
            return crate::rmapi::status::INVALID_OBJECT_HANDLE;
        };
        wr_u32(nested, i * 4, ch.chid);
        i += 1;
    }
    NvStatus::OK
}

/// Patches `NV2080_CTRL_CE_GET_ALL_CAPS_PARAMS.present` (`+128..+136`) when GSP-RM returns
/// populated `capsTbl[64][2]` (`0..128`) with `present == 0`.
///
/// Matches 580.178.04 `kernel_ce_shared.c:317-335`, where CPU-RM populates the `present` bitmask
/// after fetching physical CE capabilities from GSP-RM.
pub fn patch_ce_all_caps_present(params: &mut [u8]) {
    if params.len() < 136 || rd_u64(params, 128) != 0 {
        return;
    }
    let mut mask = 0u64;
    let mut i = 0usize;
    while i < 64 {
        if params[i * 2] != 0 || params[i * 2 + 1] != 0 {
            mask |= 1u64 << i;
        }
        i += 1;
    }
    wr_u64(params, 128, mask);
}

/// Returns `true` when `(boot0, boot42)` identifies a Blackwell or Rubin GPU whose GSP-RM
/// `CE_GET_PHYSICAL_CAPS` relies on CPU-RM `kceMapAsyncLceDefault_GB202` +
/// `kceAssignCeCaps_GB100` to expose `CE_SYSMEM_READ` and `CE_SYSMEM_WRITE`.
pub fn is_blackwell_or_rubin_boot(boot0: u32, boot42: u32) -> bool {
    use crate::gpu::chip_arch::{decode_arch_impl_from_boot, ArchFamily};
    let (arch, _) = decode_arch_impl_from_boot(boot0, boot42);
    matches!(
        ArchFamily::from_boot42_arch(arch),
        Some(ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin)
    )
}

/// Returns `true` when `(boot0, boot42)` identifies a discrete GB202/203/205/206/207 GPU
/// (`arch == 0x1b`, `impl in {2, 3, 5, 6, 7}`) whose CPU-RM boot path runs
/// `kceMapAsyncLceDefault_GB202` + `kceMapPceLceForGRCE_GB202` (`kernel_ce_gb202.c:106-262`).
/// Explicitly excludes GB20B (`0xb`) and GB20C (`0xc`), which use `kernel_ce_gb20b.c`.
pub fn is_blackwell2_boot(boot0: u32, boot42: u32) -> bool {
    use crate::gpu::chip_arch::{decode_arch_impl_from_boot, ArchFamily};
    let (arch, impl_id) = decode_arch_impl_from_boot(boot0, boot42);
    matches!(
        ArchFamily::from_boot42_arch(arch),
        Some(ArchFamily::Blackwell2)
    ) && matches!(impl_id, 0x2 | 0x3 | 0x5 | 0x6 | 0x7)
}

/// Returns `true` when `(boot0, boot42)` is a Blackwell2 implementation outside `{2, 3, 5, 6, 7}`
/// (e.g. GB20B `0xb` / GB20C `0xc`) whose CE mapping HAL is not yet implemented, so CE init
/// must fail closed instead of guessing caps.
pub fn is_unsupported_blackwell2_boot(boot0: u32, boot42: u32) -> bool {
    use crate::gpu::chip_arch::{decode_arch_impl_from_boot, ArchFamily};
    let (arch, impl_id) = decode_arch_impl_from_boot(boot0, boot42);
    matches!(
        ArchFamily::from_boot42_arch(arch),
        Some(ArchFamily::Blackwell2)
    ) && !matches!(impl_id, 0x2 | 0x3 | 0x5 | 0x6 | 0x7)
}

/// Resolves `(ArchFamily, gpu_arch, gpu_implementation)` from `GpuFacts::arch()`
/// (`[arch, impl_id, rev]`) for RM-to-UVM registration. Returns `None` when `arch == 0`
/// or unknown instead of silently falling back to Ampere (`0x170`).
pub const fn resolve_uvm_gpu_arch(
    arch_triplet: [u32; 3],
) -> Option<(crate::gpu::chip_arch::ArchFamily, u32, u32)> {
    let arch = arch_triplet[0];
    let impl_id = arch_triplet[1];
    if arch == 0 {
        return None;
    }
    match crate::gpu::chip_arch::ArchFamily::from_boot42_arch(arch >> 4) {
        Some(family) => Some((family, arch, impl_id)),
        None => None,
    }
}

/// Maps `NV2080_ENGINE_TYPE_COPY0..19` (`cl2080_notification.h:291-400`) to LCE index `0..19`.
pub const fn nv2080_copy_engine_index(engine_type: u32) -> Option<u32> {
    if engine_type >= 0x09 && engine_type <= 0x12 {
        Some(engine_type - 0x09)
    } else if engine_type >= 0x34 && engine_type <= 0x3d {
        Some(engine_type - 0x34 + 10)
    } else {
        None
    }
}

/// Returns `true` if `engine_type` is a copy engine whose LCE bit is set in `stubbed_ce_mask`.
pub const fn is_ce_engine_stubbed(engine_type: u32, stubbed_ce_mask: u32) -> bool {
    match nv2080_copy_engine_index(engine_type) {
        Some(idx) if idx < 32 => (stubbed_ce_mask & (1u32 << idx)) != 0,
        _ => false,
    }
}

/// Returns `true` for DMA copy engine object classes (`0xa0b5..=0xcab5`).
pub const fn is_copy_engine_class(h_class: u32) -> bool {
    matches!(
        h_class,
        0xa0b5
            | 0xb0b5
            | 0xc0b5
            | 0xc1b5
            | 0xc3b5
            | 0xc5b5
            | 0xc6b5
            | 0xc7b5
            | 0xc8b5
            | 0xc9b5
            | 0xcab5
    )
}

/// Result of `build_gb202_pce_lce_mapping_v2`: bitmasks of LCE indices and per-LCE PCE
/// masks assigned by `kceGetMappings_GB202` (`kernel_ce_gb202.c:106-262`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gb202CeMappingPlan {
    pub sysmem_read_mask: u32,
    pub sysmem_write_mask: u32,
    pub expose_ce_mask: u32,
    pub shared_grce0_lce: Option<u32>,
    pub pce_masks: [u32; 20],
}

/// Builds a 156-byte `NV2080_CTRL_CE_UPDATE_PCE_LCE_MAPPINGS_V2_PARAMS` payload matching
/// 580.178.04 `kceMapAsyncLceDefault_GB202` + `kceMapPceLceForGRCE_GB202` +
/// `kceGetMappings_GA100` (`kernel_ce_gb202.c:106-262`, `kernel_ce_ga100.c:296-312`,
/// `kernel_ce.c:726-805`).
///
/// Fails closed (`None`) on any empty or out-of-range `0x2080_2a0f` config rather than
/// falling back to a board-specific hardcoded mapping.
pub fn build_gb202_pce_lce_mapping_v2(
    num_lces: u32,
    num_pces_per_lce: u32,
    supported_pce_mask: u32,
    supported_lce_mask: u32,
    out_params: &mut [u8],
) -> Option<Gb202CeMappingPlan> {
    const ASYNC_LCE_MASK: u32 = 0xffff_fff0;
    const ODD_ASYNC_LCE_MASK: u32 = 0xaaaa_aaa0;
    const GRCE_CONFIG_SHARED_BIT: u32 = 1u32 << 30;
    const GB202_PCE2LCE_SIZE: usize = 4;

    if out_params.len() < CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES {
        return None;
    }
    let mut z = 0usize;
    while z < CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES {
        out_params[z] = core::hint::black_box(0u8);
        z += 1;
    }

    // GB202/203/205/206/207 has at most GB202_PCE2LCE_SIZE (4) PCEs; reject PCE indices >= 4.
    let valid_cfg = num_lces > 0
        && num_lces <= 2
        && num_pces_per_lce > 0
        && num_pces_per_lce <= (GB202_PCE2LCE_SIZE as u32)
        && supported_pce_mask != 0
        && (supported_pce_mask & !0x0fu32) == 0
        && (supported_lce_mask & ASYNC_LCE_MASK) != 0;
    if !valid_cfg {
        return None;
    }

    // Initialize pceLceMap[32] (@0..128) to INVALID_LCE (0xf) and grceConfig[4] (@128..144)
    // to 0 (matching stock kernel_ce_ga100.c:296-312 where unshared GRCE slots encode 0).
    let mut i = 0usize;
    while i < 32 {
        wr_u32(out_params, i * 4, CE_INVALID_LCE);
        i += 1;
    }

    let mut plan = Gb202CeMappingPlan {
        sysmem_read_mask: 0,
        sysmem_write_mask: 0,
        expose_ce_mask: 0,
        shared_grce0_lce: None,
        pce_masks: [0u32; 20],
    };
    let mut pce_mask = supported_pce_mask;
    let mut lce_mask = supported_lce_mask & ASYNC_LCE_MASK;

    let mut lce_slot = 0u32;
    while lce_slot < num_lces {
        if lce_mask == 0 {
            break;
        }
        let lce_idx = lce_mask.trailing_zeros();
        let mut pce_assigned = 0u32;
        while pce_assigned < num_pces_per_lce {
            if pce_mask == 0 {
                break;
            }
            let pce_idx = pce_mask.trailing_zeros();
            if (pce_idx as usize) < 32 {
                wr_u32(out_params, (pce_idx as usize) * 4, lce_idx);
            }
            if (lce_idx as usize) < plan.pce_masks.len() && pce_idx < 32 {
                plan.pce_masks[lce_idx as usize] |= 1u32 << pce_idx;
            }
            pce_mask &= !(1u32 << pce_idx);
            pce_assigned += 1;
        }
        lce_mask &= !(1u32 << lce_idx);
        if pce_assigned > 0 && lce_idx < 32 {
            plan.expose_ce_mask |= 1u32 << lce_idx;
            if lce_slot == 0 {
                plan.sysmem_read_mask |= 1u32 << lce_idx;
            } else if lce_slot == 1 {
                plan.sysmem_write_mask |= 1u32 << lce_idx;
            }
        }
        lce_slot += 1;
    }

    if plan.expose_ce_mask == 0 {
        return None;
    }

    // kceMapPceLceForGRCE_GB202: share GRCE 0 with the first mapped odd async LCE;
    // leave grceConfig[1..3] = 0 (stock kernel_ce_ga100.c:296-312).
    let mut pce_idx = 0usize;
    while pce_idx < GB202_PCE2LCE_SIZE {
        let mapped = rd_u32(out_params, pce_idx * 4);
        if mapped != CE_INVALID_LCE && mapped < 32 && ((1u32 << mapped) & ODD_ASYNC_LCE_MASK) != 0 {
            wr_u32(out_params, 128, GRCE_CONFIG_SHARED_BIT | (mapped & 0xf));
            plan.shared_grce0_lce = Some(mapped);
            if (mapped as usize) < plan.pce_masks.len() {
                plan.pce_masks[0] = plan.pce_masks[mapped as usize];
            }
            break;
        }
        pce_idx += 1;
    }
    // Fail closed if no odd async LCE was mapped for GRCE0 sharing (grceConfig[0] == 0).
    if plan.shared_grce0_lce.is_none() {
        let mut cz = 0usize;
        while cz < CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES {
            out_params[cz] = core::hint::black_box(0u8);
            cz += 1;
        }
        return None;
    }
    wr_u32(out_params, 144, plan.expose_ce_mask);
    out_params[148] = 1; // bUpdateNvlinkPceLce = NV_TRUE
    wr_u32(out_params, 152, 0); // shimInstance = 0
    Some(plan)
}

/// Removes stubbed `NV2080_ENGINE_TYPE_COPY*` entries from a
/// `NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS` (`0x2080_0170`, 340-byte) reply so userspace
/// never enumerates or allocates channels on 0-PCE LCEs (`kceUpdateClassDB_KERNEL`).
pub fn filter_engines_v2_stubbed_ces(params: &mut [u8], stubbed_ce_mask: u32) {
    if params.len() < 340 || stubbed_ce_mask == 0 {
        return;
    }
    let count = (rd_u32(params, 0) as usize).min(84);
    let mut write_idx = 0usize;
    let mut read_idx = 0usize;
    while read_idx < count {
        let eng = rd_u32(params, 4 + read_idx * 4);
        if !is_ce_engine_stubbed(eng, stubbed_ce_mask) {
            wr_u32(params, 4 + write_idx * 4, eng);
            write_idx += 1;
        }
        read_idx += 1;
    }
    let mut z = write_idx;
    while z < count {
        wr_u32(params, 4 + z * 4, 0);
        z += 1;
    }
    wr_u32(params, 0, write_idx as u32);
}

/// Single-source Blackwell LCE sysmem read/write capability bits shared by both
/// `apply_blackwell_ce_all_caps` (`0x2080_2a0a`) and `apply_blackwell_ce_caps_v2`
/// (`0x2080_2a03`) so both controls always agree and never invent `CE_SYSMEM` (`0x20`).
pub const fn blackwell_lce_sysmem_caps_bits(
    lce_idx: u32,
    stubbed_ce_mask: u32,
    sysmem_read_mask: u32,
    sysmem_write_mask: u32,
) -> u8 {
    const CE_SYSMEM_READ: u8 = 0x04;
    const CE_SYSMEM_WRITE: u8 = 0x08;
    if lce_idx >= 32 {
        return 0;
    }
    let bit = 1u32 << lce_idx;
    if (stubbed_ce_mask & bit) != 0 {
        return 0;
    }
    let mut bits = 0u8;
    if (sysmem_read_mask & bit) != 0 {
        bits |= CE_SYSMEM_READ;
    }
    if (sysmem_write_mask & bit) != 0 {
        bits |= CE_SYSMEM_WRITE;
    }
    bits
}

/// Derives fallback `(sysmem_read_mask, sysmem_write_mask)` from a `0x2080_2a0a`/`0x2080_2a0b`
/// 136-byte caps reply when neither bit was populated by GSP-RM on a non-GB202 Blackwell GPU.
/// Preserves existing non-GRCE READ/WRITE assignments and selects distinct present non-GRCE
/// async LCEs (`idx >= 4`) for any missing direction. Returns `(read_mask, write_mask, changed)`.
pub fn derive_blackwell_ce_sysmem_masks_from_caps(
    params: &[u8],
    stubbed_ce_mask: u32,
) -> (u32, u32, bool) {
    const CE_GRCE: u8 = 0x01;
    const CE_SYSMEM_READ: u8 = 0x04;
    const CE_SYSMEM_WRITE: u8 = 0x08;
    const CE_SYSMEM: u8 = 0x20;
    if params.len() < 136 {
        return (0, 0, false);
    }
    let present = rd_u64(params, 128) & !u64::from(stubbed_ce_mask);
    if present == 0 {
        return (0, 0, false);
    }
    let mut read_idx = usize::MAX;
    let mut write_idx = usize::MAX;
    let mut i = 0usize;
    while i < 32 {
        if (present & (1u64 << i)) != 0 && (params[i * 2] & CE_GRCE) == 0 {
            if read_idx == usize::MAX && (params[i * 2] & CE_SYSMEM_READ) != 0 {
                read_idx = i;
            }
            if write_idx == usize::MAX && (params[i * 2] & CE_SYSMEM_WRITE) != 0 {
                write_idx = i;
            }
        }
        i += 1;
    }
    let had_both = read_idx != usize::MAX && write_idx != usize::MAX;
    if !had_both {
        let mut pass = 0usize;
        while pass < 2 && (read_idx == usize::MAX || write_idx == usize::MAX) {
            let mut idx = 4usize;
            while idx < 32 && (read_idx == usize::MAX || write_idx == usize::MAX) {
                if idx != read_idx
                    && idx != write_idx
                    && (present & (1u64 << idx)) != 0
                    && (params[idx * 2] & CE_GRCE) == 0
                {
                    let has_sysmem = (params[idx * 2] & CE_SYSMEM) != 0;
                    if pass == 1 || has_sysmem {
                        if read_idx == usize::MAX {
                            read_idx = idx;
                        } else if write_idx == usize::MAX {
                            write_idx = idx;
                        }
                    }
                }
                idx += 1;
            }
            pass += 1;
        }
    }
    let read_mask = if read_idx < 32 { 1u32 << read_idx } else { 0 };
    let write_mask = if write_idx < 32 { 1u32 << write_idx } else { 0 };
    (read_mask, write_mask, !had_both && (read_mask != 0 || write_mask != 0))
}

/// Applies stock 580 `subdeviceCtrlCmdCeGetAllCaps_IMPL` (`kernel_ce_shared.c:309-335`)
/// post-processing on Blackwell: strips stubbed LCEs (`stubbed_ce_mask`), rebuilds the
/// `present` bitmask, and applies `SYSMEM_READ` / `SYSMEM_WRITE` via the single-source
/// [`blackwell_lce_sysmem_caps_bits`] helper without ORing `CE_SYSMEM`.
///
/// When `sysmem_read_mask == 0 && sysmem_write_mask == 0` and `allow_fallback` is `true`
/// (strictly gated off for GB202/203/205/206/207 where `0x2a0f`/`0x2a0d` is authoritative),
/// returns `Some((derived_read, derived_write))` so the caller can cache the exact same
/// assignment for `0x2080_2a03` and log the fallback.
pub fn apply_blackwell_ce_all_caps(
    params: &mut [u8],
    stubbed_ce_mask: u32,
    sysmem_read_mask: u32,
    sysmem_write_mask: u32,
    allow_fallback: bool,
) -> Option<(u32, u32)> {
    if params.len() < 136 {
        return None;
    }
    let mut i = 0usize;
    while i < 32 {
        if (stubbed_ce_mask & (1u32 << i)) != 0 {
            params[i * 2] = 0;
            params[i * 2 + 1] = 0;
        }
        i += 1;
    }
    let mut eff_read = sysmem_read_mask & !stubbed_ce_mask;
    let mut eff_write = sysmem_write_mask & !stubbed_ce_mask;
    let mut fallback_derived = None;
    if (eff_read | eff_write) == 0 && allow_fallback {
        let (dr, dw, changed) = derive_blackwell_ce_sysmem_masks_from_caps(params, stubbed_ce_mask);
        if changed {
            eff_read = dr;
            eff_write = dw;
            fallback_derived = Some((dr, dw));
        }
    }
    let active_assigned = eff_read | eff_write;
    i = 0;
    while i < 32 {
        let bits = blackwell_lce_sysmem_caps_bits(i as u32, stubbed_ce_mask, eff_read, eff_write);
        if bits != 0 {
            params[i * 2] |= bits;
        }
        i += 1;
    }
    let mut present =
        (rd_u64(params, 128) | u64::from(active_assigned)) & !u64::from(stubbed_ce_mask);
    i = 0;
    while i < 64 {
        let is_stubbed = i < 32 && (stubbed_ce_mask & (1u32 << i)) != 0;
        if !is_stubbed && (params[i * 2] != 0 || params[i * 2 + 1] != 0) {
            present |= 1u64 << i;
        }
        i += 1;
    }
    wr_u64(params, 128, present);
    fallback_derived
}

/// Applies Blackwell single-engine CE caps post-processing (`0x2080_2a03` / `0x2080_2a07`)
/// using the exact same [`blackwell_lce_sysmem_caps_bits`] assignment as `0x2080_2a0a`
/// (no divergent COPY4/COPY5 guessing fallback, no `CE_SYSMEM` OR).
/// Returns `false` if the queried copy engine is stubbed (`NV_ERR_NOT_SUPPORTED`).
pub fn apply_blackwell_ce_caps_v2(
    params: &mut [u8],
    stubbed_ce_mask: u32,
    sysmem_read_mask: u32,
    sysmem_write_mask: u32,
) -> bool {
    if params.len() < 8 {
        return true;
    }
    let eng = rd_u32(params, 0);
    if is_ce_engine_stubbed(eng, stubbed_ce_mask) {
        return false;
    }
    if let Some(idx) = nv2080_copy_engine_index(eng) {
        let bits = blackwell_lce_sysmem_caps_bits(
            idx,
            stubbed_ce_mask,
            sysmem_read_mask,
            sysmem_write_mask,
        );
        if bits != 0 {
            params[4] |= bits;
        }
    }
    true
}

/// Computes `GR_CTX_BUFFER_MAIN` (`bid=0`) size matching 580.178.04
/// `kgraphicsGetMainCtxBufferSize_IMPL(..., bIncludeSubctxHdrs = NV_TRUE)`
/// (`kernel_graphics.c:1743-1776`): aligns `engine[0].size` up to 4 KiB and appends
/// `4096 * max_subctx` bytes for per-VEID subcontext headers (defaulting to 64 subcontexts
/// = +256 KiB when `max_subctx == 0`).
pub const fn compute_gr_main_ctx_size(raw_engine0_size: u64, max_subctx: u32) -> u64 {
    if raw_engine0_size == 0 {
        return 0;
    }
    let aligned = (raw_engine0_size.saturating_add(0xfff)) & !0xfff;
    let subctx = if max_subctx == 0 { 64 } else { max_subctx };
    aligned.saturating_add(0x1000u64.saturating_mul(subctx as u64))
}

/// Problem #7: Decides whether GR context buffer sizing succeeded for this GPU.
/// On GA100 (`is_ga100 == true`), built-in measured GA100 defaults remain a fallback
/// when `0x2080_0a32` is unavailable. Off GA100 (e.g. GB202), GA100's `0x1d0000` MAIN
/// default would severely under-allocate and overflow VRAM, so internal handles,
/// valid `0x2080_1228` subcontext info, a passing `0x2080_0a32` query, and a non-zero
/// `raw_main` are mandatory.
pub const fn gr_ctx_buf_sizes_ok(
    is_ga100: bool,
    has_internal_handles: bool,
    subctx_info_ok: bool,
    ctx_info_ok: bool,
    raw_main: u64,
) -> bool {
    if is_ga100 {
        true
    } else {
        has_internal_handles && subctx_info_ok && ctx_info_ok && raw_main != 0
    }
}

/// Maximum concurrent GPUs tracked for per-GPU golden GR context capture and page trees
/// (matches `MAX_GSP_SESSIONS` and `GSP_GPU_META`).
pub const MAX_GOLDEN_CTX_GPUS: usize = 8;

/// Sticky per-GPU lifecycle state of one-shot RM-managed golden GR context capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoldenCtxStatus {
    /// Capture has not run yet for this GPU session.
    Unattempted,
    /// Capture succeeded and `GOLD_CLIENT` was cleanly freed on GSP-RM.
    Ready,
    /// Capture failed or `GOLD_CLIENT` free failed; latched closed for this GPU.
    Failed,
}

/// Decision returned by [`GoldenCtxTable::begin_capture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoldenCaptureAction {
    /// Already captured cleanly; proceed with user GR operations.
    AlreadyReady,
    /// Run the one-shot golden capture sequence now.
    RunCapture,
    /// Latched failed or golden tree leaked on this GPU; fail closed without retrying.
    FailClosed,
}

/// Disposition returned by [`GoldenCtxTable::finish_capture`] for this GPU golden page tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoldenTreeDisposition {
    /// No golden page tree was built in this attempt (or tree is already leaked); do nothing.
    NoTree,
    /// `GOLD_CLIENT` was cleanly freed; safe to destroy this GPU golden page tree.
    DestroyTree,
    /// `GOLD_CLIENT` free failed while a tree was built; latch tree leaked and never free it.
    LeakTree,
}

/// Per-GPU golden context capture latch and leak record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenCtxSlot {
    pub gpu_id: u32,
    pub status: GoldenCtxStatus,
    pub tree_leaked: bool,
}

impl GoldenCtxSlot {
    pub const EMPTY: Self = Self {
        gpu_id: 0,
        status: GoldenCtxStatus::Unattempted,
        tree_leaked: false,
    };
}

/// Fixed-capacity per-GPU tracker enforcing one-shot golden GR capture and sticky fail-closed
/// semantics (stock fails GPU state load instead of retrying golden capture).
pub struct GoldenCtxTable {
    slots: [GoldenCtxSlot; MAX_GOLDEN_CTX_GPUS],
}

impl GoldenCtxTable {
    pub const fn new() -> Self {
        Self {
            slots: [GoldenCtxSlot::EMPTY; MAX_GOLDEN_CTX_GPUS],
        }
    }

    fn find_slot(&self, gpu_id: u32) -> Option<usize> {
        if gpu_id == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            if self.slots[i].gpu_id == gpu_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_or_alloc_slot(&mut self, gpu_id: u32) -> Option<usize> {
        if gpu_id == 0 {
            return None;
        }
        let mut free_idx = None;
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            if self.slots[i].gpu_id == gpu_id {
                return Some(i);
            }
            if self.slots[i].gpu_id == 0 && !self.slots[i].tree_leaked && free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }
        let idx = free_idx?;
        self.slots[idx] = GoldenCtxSlot {
            gpu_id,
            status: GoldenCtxStatus::Unattempted,
            tree_leaked: false,
        };
        Some(idx)
    }

    /// Evaluates whether `gpu_id` is ready, should run its one-shot capture, or must fail closed.
    pub fn begin_capture(&mut self, gpu_id: u32) -> GoldenCaptureAction {
        let Some(idx) = self.find_or_alloc_slot(gpu_id) else {
            return GoldenCaptureAction::FailClosed;
        };
        let slot = self.slots[idx];
        if slot.tree_leaked {
            return GoldenCaptureAction::FailClosed;
        }
        match slot.status {
            GoldenCtxStatus::Ready => GoldenCaptureAction::AlreadyReady,
            GoldenCtxStatus::Failed => GoldenCaptureAction::FailClosed,
            GoldenCtxStatus::Unattempted => GoldenCaptureAction::RunCapture,
        }
    }

    /// Latches `gpu_id` as failed when pre-capture setup (e.g. FB/DMA allocation) fails.
    pub fn fail_early(&mut self, gpu_id: u32) {
        if let Some(idx) = self.find_or_alloc_slot(gpu_id) {
            self.slots[idx].status = GoldenCtxStatus::Failed;
        }
    }

    /// Records the result of a capture attempt and returns `(golden_ready, tree_disposition)`.
    ///
    /// - Any capture failure or `GOLD_CLIENT` free failure latches `GoldenCtxStatus::Failed`.
    /// - If `GOLD_CLIENT` was created and its free failed while a page tree was built,
    ///   `tree_leaked` is latched permanently and `LeakTree` is returned so the tree is never
    ///   destroyed or rebuilt while the GPU may still walk its PDB.
    pub fn finish_capture(
        &mut self,
        gpu_id: u32,
        capture_ok: bool,
        client_created: bool,
        gold_client_freed: bool,
        tree_built: bool,
    ) -> (bool, GoldenTreeDisposition) {
        let Some(idx) = self.find_or_alloc_slot(gpu_id) else {
            return (
                false,
                if client_created && !gold_client_freed && tree_built {
                    GoldenTreeDisposition::LeakTree
                } else {
                    GoldenTreeDisposition::NoTree
                },
            );
        };
        let slot = &mut self.slots[idx];
        if client_created && !gold_client_freed {
            slot.status = GoldenCtxStatus::Failed;
            if tree_built {
                slot.tree_leaked = true;
                return (false, GoldenTreeDisposition::LeakTree);
            }
            return (false, GoldenTreeDisposition::NoTree);
        }
        if !capture_ok || slot.tree_leaked {
            slot.status = GoldenCtxStatus::Failed;
            let disp = if tree_built && !slot.tree_leaked {
                GoldenTreeDisposition::DestroyTree
            } else {
                GoldenTreeDisposition::NoTree
            };
            return (false, disp);
        }
        slot.status = GoldenCtxStatus::Ready;
        let disp = if tree_built {
            GoldenTreeDisposition::DestroyTree
        } else {
            GoldenTreeDisposition::NoTree
        };
        (true, disp)
    }

    /// Returns `true` iff `gpu_id` completed golden capture cleanly with no leaked golden tree.
    pub fn is_ready(&self, gpu_id: u32) -> bool {
        self.find_slot(gpu_id).is_some_and(|i| {
            self.slots[i].status == GoldenCtxStatus::Ready && !self.slots[i].tree_leaked
        })
    }

    /// Returns `true` iff `gpu_id` is latched failed or has a leaked golden page tree.
    pub fn is_failed(&self, gpu_id: u32) -> bool {
        self.find_slot(gpu_id).is_some_and(|i| {
            self.slots[i].status == GoldenCtxStatus::Failed || self.slots[i].tree_leaked
        })
    }

    /// Returns `true` iff `gpu_id` has a leaked golden page tree.
    pub fn is_tree_leaked(&self, gpu_id: u32) -> bool {
        self.find_slot(gpu_id)
            .is_some_and(|i| self.slots[i].tree_leaked)
    }

    /// Resets healthy per-GPU capture state (`gpu_id == 0` for all GPUs).
    /// Entries with `tree_leaked == true` are intentionally retained as `Failed + tree_leaked`
    /// so a leaked golden tree can never be forgotten, destroyed, or rebuilt.
    pub fn clear_gpu(&mut self, gpu_id: u32) {
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            if gpu_id == 0 || self.slots[i].gpu_id == gpu_id {
                if self.slots[i].tree_leaked {
                    self.slots[i].status = GoldenCtxStatus::Failed;
                } else {
                    self.slots[i] = GoldenCtxSlot::EMPTY;
                }
            }
            i += 1;
        }
    }
}

/// Slot-selection decision for per-GPU golden page tree construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoldenTreeBuildPlan {
    /// Build into `slot` (destroying any prior non-leaked tree in `slot` first if `destroy_existing`).
    UseSlot { slot: usize, destroy_existing: bool },
    /// Refused because `gpu_id == 0`, this GPU already has a leaked golden tree, or slots are full.
    Refused,
}

/// Metadata for one per-GPU golden page tree slot in `uvm_node`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenTreeSlotMeta {
    pub gpu_id: u32,
    pub active: bool,
    pub leaked: bool,
}

impl GoldenTreeSlotMeta {
    pub const EMPTY: Self = Self {
        gpu_id: 0,
        active: false,
        leaked: false,
    };
}

/// Per-GPU golden page tree registry enforcing GPU isolation and non-destruction of leaked trees.
pub struct GoldenTreeRegistry {
    slots: [GoldenTreeSlotMeta; MAX_GOLDEN_CTX_GPUS],
}

impl GoldenTreeRegistry {
    pub const fn new() -> Self {
        Self {
            slots: [GoldenTreeSlotMeta::EMPTY; MAX_GOLDEN_CTX_GPUS],
        }
    }

    /// Plans where to build a golden page tree for `gpu_id`. Refuses unconditionally if `gpu_id`
    /// already has a leaked tree so the live GPU PDB can never be destroyed or overwritten.
    pub fn plan_build(&self, gpu_id: u32) -> GoldenTreeBuildPlan {
        if gpu_id == 0 {
            return GoldenTreeBuildPlan::Refused;
        }
        let mut free_idx = None;
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            let s = self.slots[i];
            if s.gpu_id == gpu_id {
                if s.leaked {
                    return GoldenTreeBuildPlan::Refused;
                }
                return GoldenTreeBuildPlan::UseSlot {
                    slot: i,
                    destroy_existing: s.active,
                };
            }
            if !s.leaked && !s.active && s.gpu_id == 0 && free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }
        match free_idx {
            Some(slot) => GoldenTreeBuildPlan::UseSlot {
                slot,
                destroy_existing: false,
            },
            None => GoldenTreeBuildPlan::Refused,
        }
    }

    /// Marks `slot` active for `gpu_id` after page-tree construction succeeds.
    pub fn commit_build(&mut self, slot: usize, gpu_id: u32) {
        if slot < MAX_GOLDEN_CTX_GPUS && !self.slots[slot].leaked {
            self.slots[slot].gpu_id = gpu_id;
            self.slots[slot].active = true;
        }
    }

    /// Clears `slot` if page-tree construction failed before GSP ever received its PDB.
    pub fn abort_build(&mut self, slot: usize) {
        if slot < MAX_GOLDEN_CTX_GPUS && !self.slots[slot].leaked {
            self.slots[slot] = GoldenTreeSlotMeta::EMPTY;
        }
    }

    /// Permanently pins the golden tree slot of `gpu_id` as leaked so neither destroy nor
    /// rebuild nor module cleanup will ever free its page-table pages.
    pub fn mark_leaked(&mut self, gpu_id: u32) {
        if gpu_id == 0 {
            return;
        }
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            if self.slots[i].gpu_id == gpu_id {
                self.slots[i].leaked = true;
                return;
            }
            i += 1;
        }
    }

    /// Returns the slot index to destroy for `gpu_id`, or `None` if absent or leaked.
    pub fn plan_destroy(&self, gpu_id: u32) -> Option<usize> {
        if gpu_id == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_GOLDEN_CTX_GPUS {
            let s = self.slots[i];
            if s.gpu_id == gpu_id {
                return (!s.leaked).then_some(i);
            }
            i += 1;
        }
        None
    }

    /// Clears `slot` after a non-leaked tree has been destroyed.
    pub fn commit_destroy(&mut self, slot: usize) {
        if slot < MAX_GOLDEN_CTX_GPUS && !self.slots[slot].leaked {
            self.slots[slot] = GoldenTreeSlotMeta::EMPTY;
        }
    }

    /// Returns `true` iff `slot` is safe to destroy/free during module cleanup (`!leaked`).
    pub fn can_cleanup_slot(&self, slot: usize) -> bool {
        slot < MAX_GOLDEN_CTX_GPUS && !self.slots[slot].leaked
    }

    /// Returns slot metadata for inspection/testing.
    pub fn slot_meta(&self, slot: usize) -> Option<GoldenTreeSlotMeta> {
        self.slots.get(slot).copied()
    }
}

/// Bounds `GR_CTX_BUFFER_FECS_EVENT` (`bid=9`) sysmem backing size between 4 KiB and 4 MiB
/// so larger GB202 FECS event buffers are not silently truncated at 128 KiB.
pub const fn clamp_fecs_event_ctx_size(alloc_size: u64) -> u64 {
    let aligned = (alloc_size.saturating_add(0xfff)) & !0xfff;
    if aligned < 0x1000 {
        0x1000
    } else if aligned > 0x40_0000 {
        0x40_0000
    } else {
        aligned
    }
}

/// Computes `NV2080_CTRL_GR_GET_CTX_BUFFER_SIZE_PARAMS.totalBufferSize` from a populated
/// `NV2080_CTRL_GR_GET_CTX_BUFFER_INFO_PARAMS` (`0x2080_1219`, 5136 bytes) buffer.
///
/// Matches 580.178.04 `subdeviceCtrlCmdKGrGetCtxBufferSize_IMPL` (`kernel_graphics.c:4170-4186`):
/// walks each `(alignment@+0x00, size@+0x08)` entry in `ctxBufferInfo[0..count]` (`0x10 + i*0x50`),
/// adds `alignment` whenever alignment changes, and adds `align_up(size, alignment)`.
pub fn sum_gr_ctx_buffer_size(buf: &[u8]) -> Option<u64> {
    if buf.len() < 0x10 {
        return None;
    }
    let count = (rd_u32(buf, 0x08) as usize).min(64);
    if count == 0 || buf.len() < 0x10 + count * 0x50 {
        return None;
    }
    let mut total = 0u64;
    let mut prev_align = 0u64;
    let mut i = 0usize;
    while i < count {
        let base = 0x10 + i * 0x50;
        let alignment = rd_u64(buf, base);
        let size = rd_u64(buf, base + 8);
        if prev_align != alignment {
            total = total.saturating_add(alignment);
            prev_align = alignment;
        }
        let aligned = if alignment == 0 {
            size
        } else if alignment.is_power_of_two() {
            let mask = alignment - 1;
            size.saturating_add(mask) & !mask
        } else {
            size.div_ceil(alignment).saturating_mul(alignment)
        };
        total = total.saturating_add(aligned);
        i += 1;
    }
    (total != 0).then_some(total)
}

/// `NV_VIRTUAL_FUNCTION_DOORBELL_RUNLIST_DOORBELL_ENABLE` (`1 << 30`, GB202 `dev_vm.h:30-32`).
pub const GB202_WORK_SUBMIT_TOKEN_RUNLIST_DOORBELL_ENABLE: u32 = 1 << 30;

/// Encodes a GA100 GPFIFO doorbell `workSubmitToken` from `(runlist_id, chid)`.
#[inline]
pub const fn encode_ga100_work_submit_token(runlist_id: u32, chid: u32) -> u32 {
    ((runlist_id & 0x7f) << 16) | (chid & 0xfff)
}

/// Encodes a GB202 GPFIFO doorbell `workSubmitToken` from `(runlist_id, chid)` with bit 30 set.
#[inline]
pub const fn encode_gb202_work_submit_token(runlist_id: u32, chid: u32) -> u32 {
    GB202_WORK_SUBMIT_TOKEN_RUNLIST_DOORBELL_ENABLE | ((runlist_id & 0x7f) << 16) | (chid & 0xfff)
}

/// Encodes a GPFIFO doorbell `workSubmitToken` matching `(boot0, boot42)` (prefers `boot42` when valid).
#[inline]
pub const fn encode_work_submit_token_for_boot(
    boot0: u32,
    boot42: u32,
    runlist_id: u32,
    chid: u32,
) -> u32 {
    let arch = if boot42 != 0 && boot42 != u32::MAX {
        (boot42 >> 24) & 0x3f
    } else {
        ((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)
    };
    if matches!(arch, 0x1b | 0x1c) {
        encode_gb202_work_submit_token(runlist_id, chid)
    } else {
        encode_ga100_work_submit_token(runlist_id, chid)
    }
}

/// Encodes a GPFIFO doorbell `workSubmitToken` matching `boot0` (bit 30 set on GB202 `0x1b`).
#[inline]
pub const fn encode_work_submit_token_for_boot0(boot0: u32, runlist_id: u32, chid: u32) -> u32 {
    encode_work_submit_token_for_boot(boot0, 0, runlist_id, chid)
}

/// Decodes a GA100/GB202 GPFIFO doorbell `workSubmitToken` into `(runlist_id, chid)`.
#[inline]
pub const fn decode_ga100_work_submit_token(token: u32) -> (u32, u32) {
    ((token >> 16) & 0x7f, token & 0xfff)
}

/// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`) wire sizes:
/// 580.178.04 uses 16 engineData words (entry stride 100B, total 3212B);
/// 615.71.09 appends `ENGINE_INFO_TYPE_IS_PREEMPTABLE` (17 words, stride 104B, total 3340B).
pub const FIFO_DEVICE_INFO_TABLE_BYTES_580: usize = gsp_cuda_mem_580::FIFO_DEVICE_INFO_TABLE_BYTES;
pub const FIFO_DEVICE_INFO_TABLE_BYTES_615: usize =
    gsp_cuda_mem_580::FIFO_DEVICE_INFO_TABLE_615_BYTES;
pub const FIFO_DEVICE_INFO_TABLE_BYTES_MAX: usize = FIFO_DEVICE_INFO_TABLE_BYTES_615;

/// `RM_ENGINE_TYPE` of an `NV2080_ENGINE_TYPE`, as stock `gpuGetRmEngineType_IMPL`
/// (`gpu_engine_type.c:50-147`) converts the engine an `RC_TRIGGERED` record names
/// (`nv2080EngineType`) before it resolves the record's ChID manager by that engine
/// (`kernel_gsp.c:597, 613-618`). The device info table ([`parse_fifo_device_info_table`]) keys
/// engines by `RM_ENGINE_TYPE`, and the two numberings agree only for GR0..GR7 and
/// COPY0..COPY9 (`cl2080_notification.h:281-371`, `gpu_engine_type.h:34-118`):
/// `COMP_DECOMP_COPYn` is COPYn, and NVDEC, NVENC, the other units, NVJPEG, OFA and
/// COPY10..COPY19 move. `None` for `NV2080_ENGINE_TYPE_NULL` and for every type stock maps to
/// `RM_ENGINE_TYPE_NULL` or `RM_ENGINE_TYPE_LAST`.
pub const fn rm_engine_type_of_nv2080(nv2080: u32) -> Option<u32> {
    let rm = match nv2080 {
        // GR0..GR7, COPY0..COPY9.
        0x01..=0x12 => nv2080,
        // NVDEC0..NVDEC7 -> 0x1d..0x24; NVENC0..NVENC2 -> 0x25..0x27.
        0x13..=0x1d => nv2080 + 0x0a,
        // VP, ME, PPP, MPEG, SW, TSEC, VIC, MP, SEC2, HOST, DPU, PMU, FBFLCN -> 0x29..0x35;
        // NVJPEG0..NVJPEG7 -> 0x36..0x3d; OFA0 -> 0x3e.
        0x1e..=0x33 => nv2080 + 0x0b,
        // COPY10..COPY19 -> 0x13..0x1c.
        0x34..=0x3d => nv2080 - 0x21,
        // OFA1.
        0x3e => 0x3f,
        // NVENC3.
        0x3f => 0x28,
        // COMP_DECOMP_COPY0..COMP_DECOMP_COPY19 -> COPY0..COPY19.
        0x40..=0x53 => nv2080 - 0x37,
        _ => return None,
    };
    Some(rm)
}

/// Runlist of RM engine type `rm_engine` in an `RM_ENGINE_TYPE -> runlist` map of the device
/// info table ([`parse_fifo_device_info_table`]); `None` when the table holds no host-driven
/// engine of that type.
pub const fn engine_runlist(map: &[u8; 64], rm_engine: u32) -> Option<u32> {
    if rm_engine as usize >= map.len() {
        return None;
    }
    let runlist = map[rm_engine as usize];
    if runlist < 0x80 {
        Some(runlist as u32)
    } else {
        None
    }
}

/// Parses one chunk of `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`) into
/// `out_map[rm_engine_type] = runlist_id`. Automatically selects 104-byte stride for 615
/// (3340-byte buffer) and 100-byte stride for 580 (3212-byte buffer).
///
/// Uses GCC-verified `ctrl2080fifo.h` / `engine_info.h` indices (unchanged in 580 and 615):
/// `engineData[2] = RM_ENGINE_TYPE`, `engineData[3] = RUNLIST`, `engineData[12] = IS_HOST_DRIVEN`.
/// Returns `(entries_mapped, b_more)`.
pub fn parse_fifo_device_info_table(buf: &[u8], out_map: &mut [u8; 64]) -> (usize, bool) {
    if buf.len() < 12 {
        return (0, false);
    }
    let stride = if buf.len() >= FIFO_DEVICE_INFO_TABLE_BYTES_615 {
        gsp_cuda_mem_580::FIFO_DEVICE_ENTRY_615_BYTES
    } else {
        100usize
    };
    let num = (rd_u32(buf, 4) as usize).min(32);
    let b_more = buf[8] != 0;
    let mut mapped = 0usize;
    let mut i = 0usize;
    while i < num {
        let off = 12 + i * stride;
        if off + stride > buf.len() {
            break;
        }
        let is_host_driven = rd_u32(buf, off + 12 * 4);
        if is_host_driven != 0 {
            let rm_eng = rd_u32(buf, off + 2 * 4) as usize;
            let rl = rd_u32(buf, off + 3 * 4);
            if rm_eng < out_map.len() && rl < 0x80 {
                out_map[rm_eng] = rl as u8;
                mapped += 1;
            }
        }
        i += 1;
    }
    (mapped, b_more)
}

/// Returns `true` for host system-memory classes (`0x3e` `NV01_MEMORY_SYSTEM` and `0x71`
/// `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`) whose backing Linux pages must be allocated or pinned
/// in CPU-RM before registering their physical PFN array with GSP-RM via `ALLOC_MEMORY` (`0x04`).
pub const fn is_host_sysmem_class(class: u32) -> bool {
    matches!(class, class_id::MEMORY_SYSTEM | class_id::MEMORY_OS_DESCRIPTOR)
}

/// Returns `true` for GSP-allocated video memory (`0x40` `NV01_MEMORY_LOCAL_USER`).
pub const fn is_gsp_vidmem_class(class: u32) -> bool {
    class == class_id::MEMORY_LOCAL_USER
}

/// Returns `true` for GA100 compute, copy-engine, GPFIFO, TSG, context-share, usermode,
/// and VASpace classes (`0xc6c0`, `0xc6b5`, `0xc56f`, `0xc561`, `0xa06c`, `0x90f1`, `0x9067`).
pub const fn is_ga100_cuda_class(class: u32) -> bool {
    gsp_cuda_mem_580::is_ga100_cuda_class(class)
}

/// Extracts `(size, vram_offset, pte_kind)` from a successful 128-byte
/// `NV_MEMORY_ALLOCATION_PARAMS` reply for `0x40` (`NV01_MEMORY_LOCAL_USER`).
pub fn extract_vidmem_alloc_meta(params: &[u8]) -> Option<(u64, u64, u8)> {
    let view = MemoryAllocParamsView::decode(params)?;
    let size = if view.size != 0 {
        view.size
    } else if view.limit != 0 {
        view.limit.saturating_add(1)
    } else {
        return None;
    };
    Some((size, view.offset, (view.format & 0xff) as u8))
}

/// 615.71.09 driver version identity (MIT-derived from `nvUnixVersion.h` & `nvBldVer.h`).
pub const DRIVER_VERSION_615: &[u8] = b"615.71.09";
pub const DRIVER_VERSION_615_Z: &[u8] = b"615.71.09\0";
pub const VERSION_615: &[u8] = b"rel/gpu_drv/r615/r616_69-202";
pub const VERSION_615_Z: &[u8] = b"rel/gpu_drv/r615/r616_69-202\0";
pub const DRIVER_BRANCH_615: &[u8] = b"r616_69";
pub const TITLE_615: &[u8] = b"Private r616_69 rel/gpu_drv/r615/r616_69-202 unknown";
pub const TITLE_615_Z: &[u8] = b"Private r616_69 rel/gpu_drv/r615/r616_69-202 unknown\0";
pub const CHANGELIST_615: u32 = 38_888_698;

/// Handles `NV_ESC_CHECK_VERSION_STR` (`0xd2`, 72-byte `nv_ioctl_rm_api_version_t`) for
/// either `580.178.04` (`is_615 == false`) or `615.71.09` (`is_615 == true`).
/// Returns `0` on query (`2`) or version match, or `-22` (`-EINVAL`) on mismatch/malformed.
#[inline(never)]
pub fn version_check_for_abi(bytes: &mut [u8], is_615: bool) -> i32 {
    if bytes.len() != 72 {
        return -22;
    }
    let expected_ver = if is_615 {
        DRIVER_VERSION_615
    } else {
        nv_rs_abi::DRIVER_VERSION
    };
    let cmd = rd_u32(bytes, 0);
    // reply = NV_RM_API_VERSION_REPLY_RECOGNIZED (1)
    wr_u32(bytes, 4, 1);
    let relaxed = cmd == u32::from(b'1');
    let query = cmd == u32::from(b'2');
    let mut matched = false;
    if !query {
        let mut i = 0usize;
        while i <= expected_ver.len() && i < 64 {
            let expected = if i < expected_ver.len() {
                expected_ver[i]
            } else {
                0
            };
            let actual = bytes[8 + i];
            if actual != expected {
                break;
            }
            if expected == 0 || (relaxed && expected == b'.') {
                matched = true;
                break;
            }
            i += 1;
        }
    }
    if !query && !matched {
        bytes[8 + 63] = core::hint::black_box(0);
        let mut i = 0usize;
        while i < 64 {
            let b = bytes[8 + i];
            if b == 0 {
                break;
            }
            if b < 0x20 || b == 0x7f {
                bytes[8 + i] = core::hint::black_box(b'?');
            }
            i += 1;
        }
    }
    if query || !matched {
        let mut i = 0usize;
        while i < expected_ver.len() {
            bytes[8 + i] = core::hint::black_box(expected_ver[i]);
            i += 1;
        }
        bytes[8 + expected_ver.len()] = core::hint::black_box(0);
    }
    if query || matched {
        0
    } else {
        -22
    }
}

/// 0x0000_013e `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2` (1032 bytes) for `615.71.09`.
#[inline(never)]
pub fn build_version_v2_615(params: &mut [u8]) -> NvStatus {
    if params.len() != 1032 {
        return status::INVALID_PARAM_STRUCT;
    }
    novec_zero(params);
    novec_copy(&mut params[0..DRIVER_VERSION_615.len()], DRIVER_VERSION_615);
    novec_copy(&mut params[256..256 + VERSION_615.len()], VERSION_615);
    novec_copy(
        &mut params[512..512 + DRIVER_BRANCH_615.len()],
        DRIVER_BRANCH_615,
    );
    novec_copy(&mut params[768..768 + TITLE_615.len()], TITLE_615);
    wr_u32(params, 1024, CHANGELIST_615);
    wr_u32(params, 1028, CHANGELIST_615);
    status::OK
}

/// 0x0000_0101 `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION` (40 bytes) for `615.71.09`.
#[inline(never)]
pub fn build_version_615(params: &mut [u8], writes: &mut UserWrites) -> NvStatus {
    writes.count = 0;
    if params.len() != 40 {
        return status::INVALID_PARAM_STRUCT;
    }
    let texts = [DRIVER_VERSION_615_Z, VERSION_615_Z, TITLE_615_Z];
    let required = TITLE_615_Z
        .len()
        .max(VERSION_615_Z.len())
        .max(DRIVER_VERSION_615_Z.len());
    let a0 = rd_u64(params, 8);
    let a1 = rd_u64(params, 16);
    let a2 = rd_u64(params, 24);
    if a0 == 0 || a1 == 0 || a2 == 0 {
        wr_u32(params, 0, required as u32);
        return status::OK;
    }
    if (rd_u32(params, 0) as usize) < required {
        return status::INVALID_PARAM_STRUCT;
    }
    let addrs = [a0, a1, a2];
    let mut i = 0usize;
    while i < 3 {
        writes.writes[i] = UserWrite {
            address: addrs[i],
            text: texts[i],
        };
        i += 1;
    }
    writes.count = 3;
    wr_u32(params, 32, CHANGELIST_615);
    wr_u32(params, 36, CHANGELIST_615);
    status::OK
}

/// `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (`0xa06c`) wire sizes (GCC-verified):
/// 580.178.04 = 20B; 615.71.09 = 28B (adds `reserved@0x14` + `internalFlags@0x18`).
pub const TSG_ALLOC_PARAMS_BYTES_580: usize =
    gsp_cuda_mem_580::NV_CHANNEL_GROUP_ALLOC_PARAMS_BYTES;
pub const TSG_ALLOC_PARAMS_BYTES_615: usize =
    gsp_cuda_mem_580::NV_CHANNEL_GROUP_ALLOC_PARAMS_615_BYTES;

/// Copies caller-owned `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` (`0x00..0x10`) for 615.71.09
/// and zeroes kernel-owned tail fields (`bIsCallingContextVgpuPlugin@0x10`, `reserved@0x14`,
/// `internalFlags@0x18`), matching `kernel_channel_group_api.c:125-126`.
#[inline(never)]
pub fn scrub_tsg_alloc_params_615(
    dst: &mut [u8; TSG_ALLOC_PARAMS_BYTES_615],
    src: &[u8],
) -> bool {
    if src.len() < TSG_ALLOC_PARAMS_BYTES_615 {
        return false;
    }
    novec_zero(dst);
    novec_copy(&mut dst[0..16], &src[0..16]);
    true
}

/// `NV_CHANNEL_ALLOC_PARAMS` (`0xc56f`/`0xc86f`/`0xc96f`) wire sizes (GCC-verified):
/// 580.178.04 = 368B; 615.71.09 = 376B (inserts `hHandleVASpace@0x20` right after `hVASpace@0x1c`).
pub const NV_CHANNEL_ALLOC_PARAMS_BYTES_580: usize =
    gsp_cuda_mem_580::NV_CHANNEL_ALLOC_PARAMS_BYTES;
pub const NV_CHANNEL_ALLOC_PARAMS_BYTES_615: usize =
    gsp_cuda_mem_580::NV_CHANNEL_ALLOC_PARAMS_615_BYTES;
pub const NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX: usize = NV_CHANNEL_ALLOC_PARAMS_BYTES_615;

/// GCC-verified field offsets of `NV_CHANNEL_ALLOC_PARAMS` for 580.178.04 vs 615.71.09.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelAllocLayout {
    pub size: usize,
    pub h_userd_memory: usize,
    pub userd_offset: usize,
    pub engine_type: usize,
    pub cid: usize,
    pub subdevice_id: usize,
    pub h_object_ecc_error: usize,
    pub instance_mem: usize,
    pub userd_mem: usize,
    pub ramfc_mem: usize,
    pub mthdbuf_mem: usize,
    pub h_phys_channel_group: usize,
    pub internal_flags: usize,
    pub error_notifier_mem: usize,
    pub ecc_error_notifier_mem: usize,
    pub process_id: usize,
    pub sub_process_id: usize,
}

impl ChannelAllocLayout {
    pub const R580: Self = Self {
        size: NV_CHANNEL_ALLOC_PARAMS_BYTES_580,
        h_userd_memory: 0x20,
        userd_offset: 0x40,
        engine_type: 0x80,
        cid: 0x84,
        subdevice_id: 0x88,
        h_object_ecc_error: 0x8c,
        instance_mem: 0x90,
        userd_mem: 0xa8,
        ramfc_mem: 0xc0,
        mthdbuf_mem: 0xd8,
        h_phys_channel_group: 0xf0,
        internal_flags: 0xf4,
        error_notifier_mem: 0xf8,
        ecc_error_notifier_mem: 0x110,
        process_id: 0x128,
        sub_process_id: 0x12c,
    };

    pub const R615: Self = Self {
        size: NV_CHANNEL_ALLOC_PARAMS_BYTES_615,
        h_userd_memory: gsp_cuda_mem_580::CHANNEL_ALLOC_615_USERD_MEM_OFF,
        userd_offset: gsp_cuda_mem_580::CHANNEL_ALLOC_615_USERD_OFFSET_OFF,
        engine_type: gsp_cuda_mem_580::CHANNEL_ALLOC_615_ENGINE_TYPE_OFF,
        cid: gsp_cuda_mem_580::CHANNEL_ALLOC_615_CID_OFF,
        subdevice_id: gsp_cuda_mem_580::CHANNEL_ALLOC_615_CID_OFF + 4,
        h_object_ecc_error: gsp_cuda_mem_580::CHANNEL_ALLOC_615_CID_OFF + 8,
        instance_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_INSTANCE_MEM_OFF,
        userd_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_USERD_MEM_DESC_OFF,
        ramfc_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_RAMFC_MEM_OFF,
        mthdbuf_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_MTHDBUF_MEM_OFF,
        h_phys_channel_group: gsp_cuda_mem_580::CHANNEL_ALLOC_615_PHYS_CHANNEL_GROUP_OFF,
        internal_flags: gsp_cuda_mem_580::CHANNEL_ALLOC_615_INTERNAL_FLAGS_OFF,
        error_notifier_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_ERROR_NOTIFIER_MEM_OFF,
        ecc_error_notifier_mem: gsp_cuda_mem_580::CHANNEL_ALLOC_615_ECC_ERROR_NOTIFIER_MEM_OFF,
        process_id: gsp_cuda_mem_580::CHANNEL_ALLOC_615_PROCESS_ID_OFF,
        sub_process_id: gsp_cuda_mem_580::CHANNEL_ALLOC_615_SUB_PROCESS_ID_OFF,
    };

    #[inline]
    pub const fn for_abi(is_615: bool) -> Self {
        if is_615 {
            Self::R615
        } else {
            Self::R580
        }
    }

    /// [`Self::for_abi`] as a reference to the constant. Kernel code that hands the layout to
    /// other functions uses this one: a by-value copy passed by address is materialized on the
    /// stack with a `memcpy` (a GOT relocation `check_kernel_module.py` refuses).
    #[inline]
    pub const fn for_abi_ref(is_615: bool) -> &'static Self {
        if is_615 {
            &Self::R615
        } else {
            &Self::R580
        }
    }
}

/// Copies caller-owned head bytes of `NV_CHANNEL_ALLOC_PARAMS` into `dst`, zeroing `cid` and
/// every kernel-owned field from `instanceMem` onwards for either 580.178.04 or 615.71.09.
#[inline(never)]
pub fn scrub_channel_alloc_params_for_abi(dst: &mut [u8], src: &[u8], is_615: bool) -> bool {
    let abi = if is_615 {
        crate::gpu::gsp_rpc::GspAbiVersion::R615
    } else {
        crate::gpu::gsp_rpc::GspAbiVersion::R580
    };
    gsp_cuda_mem_580::scrub_channel_alloc_params_for_abi(abi, dst, src)
}

/// One `NV_MEMORY_DESC_PARAMS` of a channel alloc block: `(base, size, addressSpace,
/// cacheAttrib)`.
pub type ChannelMemDesc = (u64, u64, u32, u32);

/// The kernel-owned fields CPU-RM writes into GSP-RM's copy of a client channel's
/// `NV_CHANNEL_ALLOC_PARAMS` (stock `_kchannelSendChannelAllocRpc`,
/// `kernel_channel.c:2704-2860`), ahead of each attempt's notifier slots
/// (`gsp_cuda_mem_580::ChannelNotifiers::apply`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelAllocKernelFields {
    pub instance_mem: ChannelMemDesc,
    pub userd_mem: ChannelMemDesc,
    pub ramfc_mem: ChannelMemDesc,
    pub mthdbuf_mem: ChannelMemDesc,
    /// `internalFlags`: privilege (1:0) and the planned notifier types (3:2, 5:4).
    pub internal_flags: u32,
    /// `ProcessID`: the client creator's PID (S12).
    pub process_id: u32,
}

/// Writes `f` into a channel alloc block of `layout` built by
/// [`scrub_channel_alloc_params_for_abi`], plus `hObjectBuffer = 0` (stock
/// `_kchannelSendChannelAllocRpc` never forwards it). Every other byte is left as it is: the
/// caller-owned head, `cid`, `hPhysChannelGroup`, both notifier slots, `SubProcessID` and the
/// CC fields. `buf` holds at least `layout.size` bytes. Always inlined, so the kernel's
/// channel alloc keeps no copy of `f` on its stack (`gsp_exec_channel_alloc` frame).
#[inline(always)]
pub fn encode_channel_alloc_kernel_fields(
    buf: &mut [u8],
    layout: &ChannelAllocLayout,
    f: &ChannelAllocKernelFields,
) {
    use gsp_cuda_mem_580::write_mem_desc;
    let (base, size, aspace, cache) = f.instance_mem;
    write_mem_desc(buf, layout.instance_mem, base, size, aspace, cache);
    let (base, size, aspace, cache) = f.userd_mem;
    write_mem_desc(buf, layout.userd_mem, base, size, aspace, cache);
    let (base, size, aspace, cache) = f.ramfc_mem;
    write_mem_desc(buf, layout.ramfc_mem, base, size, aspace, cache);
    let (base, size, aspace, cache) = f.mthdbuf_mem;
    write_mem_desc(buf, layout.mthdbuf_mem, base, size, aspace, cache);
    wr_u32(buf, 0x04, 0);
    wr_u32(buf, layout.internal_flags, f.internal_flags);
    wr_u32(buf, layout.process_id, f.process_id);
}

/// `internalFlags` of GOLD_CHAN: `PRIVILEGE_KERNEL` with `ERROR_NOTIFIER_TYPE_NONE` for both
/// notifiers (0x16).
pub const GOLDEN_CHANNEL_INTERNAL_FLAGS: u32 = gsp_cuda_mem_580::channel_internal_flags(
    gsp_cuda_mem_580::INTERNALFLAGS_PRIVILEGE_KERNEL,
    gsp_cuda_mem_580::ERROR_NOTIFIER_TYPE_NONE,
    gsp_cuda_mem_580::ERROR_NOTIFIER_TYPE_NONE,
);

/// GOLD_CHAN's `NV_CHANNEL_ALLOC_PARAMS` (the golden-image channel of `gsp_ensure_golden_ctx`
/// step 8) as a block of `layout`, 580.178.04 or 615.71.09: 32 GPFIFO entries,
/// `NVOS04_FLAGS_PRIVILEGED_CHANNEL` (0x20), `hUserdMemory[0]` = `h_userd`, engine
/// `NV2080_ENGINE_TYPE_GR0`, cached SYSMEM `instanceMem` (4 KiB) and `ramfcMem` (512 B) at
/// `inst_phys`, `userdMem` (512 B) at `userd_phys`, `mthdbufMem`, and
/// [`GOLDEN_CHANNEL_INTERNAL_FLAGS`]. Every other byte of the block is zero: no notifiers, no
/// `hObjectBuffer`, `hVASpace` 0 (GOLD_TSG carries GOLD_VAS), and under 615.71.09 no
/// `hHandleVASpace`. At 580 offsets a 615.71.09 block would carry `PRIVILEGE_KERNEL` in
/// `mthdbufMem.cacheAttrib` (0xf4) and a zero `internalFlags` (0xfc). Returns the block size;
/// `buf` holds at least `layout.size` bytes.
#[inline(never)]
pub fn encode_golden_channel_alloc(
    buf: &mut [u8],
    layout: &ChannelAllocLayout,
    h_userd: u32,
    inst_phys: u64,
    userd_phys: u64,
    mthdbuf_phys: u64,
    mthdbuf_size: u64,
) -> usize {
    use gsp_cuda_mem_580::{
        write_mem_desc, ADDR_SYSMEM, CACHE_CACHED, NV_RAMIN_ALLOC_SIZE, NV_RAMIN_RAMFC_SIZE,
        NV_RAMUSERD_SIZE,
    };
    let n = layout.size;
    novec_zero(&mut buf[..n]);
    wr_u32(buf, 0x10, 32); // gpFifoEntries
    wr_u32(buf, 0x14, 0x20); // flags: NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE
    wr_u32(buf, layout.h_userd_memory, h_userd);
    wr_u32(buf, layout.engine_type, 1); // NV2080_ENGINE_TYPE_GR0
    write_mem_desc(buf, layout.instance_mem, inst_phys, NV_RAMIN_ALLOC_SIZE, ADDR_SYSMEM, CACHE_CACHED);
    write_mem_desc(buf, layout.userd_mem, userd_phys, NV_RAMUSERD_SIZE, ADDR_SYSMEM, CACHE_CACHED);
    write_mem_desc(buf, layout.ramfc_mem, inst_phys, NV_RAMIN_RAMFC_SIZE, ADDR_SYSMEM, CACHE_CACHED);
    write_mem_desc(buf, layout.mthdbuf_mem, mthdbuf_phys, mthdbuf_size, ADDR_SYSMEM, CACHE_CACHED);
    wr_u32(buf, layout.internal_flags, GOLDEN_CHANNEL_INTERNAL_FLAGS);
    n
}

/// `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` of a kernel-built TSG (GOLD_TSG): 20 B under
/// 580.178.04, 28 B under 615.71.09 (`reserved@0x14`, `internalFlags@0x18`), all zero but
/// `hVASpace@0x08` and `engineType@0x0c`. Returns the block size; `buf` holds at least that.
#[inline(never)]
pub fn encode_tsg_alloc_for_abi(
    buf: &mut [u8],
    is_615: bool,
    h_vaspace: u32,
    engine_type: u32,
) -> usize {
    let n = if is_615 {
        TSG_ALLOC_PARAMS_BYTES_615
    } else {
        TSG_ALLOC_PARAMS_BYTES_580
    };
    novec_zero(&mut buf[..n]);
    wr_u32(buf, 0x08, h_vaspace);
    wr_u32(buf, 0x0c, engine_type);
    n
}

/// `NV503B_ALLOC_PARAMETERS` (`0x503b` `NV50_P2P`) wire size in 615.71.09 (72->88B,
/// appending `l2pFabricP2PInfo` + `p2lFabricP2PInfo`).
pub const NV503B_ALLOC_PARAMS_BYTES_615: usize = 88;

/// Returns the 615.71.09 parameter size override for all `NV_ESC_RM_ALLOC` classes whose
/// alloc struct grew between 580.178.04 and 615.71.09 (GCC-verified across all 160 common
/// classes in `resource_list.h`): `0x503b` (72->88), `0xa06c` (20->28), and all GPFIFO
/// channel classes (368->376).
pub const fn alloc_param_size_override_for_abi(
    class: u32,
    has_ptr: bool,
    is_615: bool,
) -> Option<usize> {
    if !is_615 || !has_ptr {
        return None;
    }
    match class {
        0x503b => Some(NV503B_ALLOC_PARAMS_BYTES_615),
        class_id::KEPLER_CHANNEL_GROUP_A => Some(TSG_ALLOC_PARAMS_BYTES_615),
        0x906f | 0xa06f | 0xa16f | 0xb06f | 0xc06f | 0xc36f | 0xc46f | 0xc56f | 0xc86f
        | 0xc96f | 0xca6f => Some(NV_CHANNEL_ALLOC_PARAMS_BYTES_615),
        _ => None,
    }
}

/// Returns `(input_ptr, output_ptr, byte_len)` for V1 info-list controls whose max element
/// count grew in 615.71.09 (`0x2080_1201`: 58->63, `0x2080_0101`: 70->72, `0x0080_1104`: 58->63).
pub fn v1_nested_plan_for_abi_615(top: &[u8], params: &[u8]) -> Option<(u64, u64, usize)> {
    if top.len() != 0x20 {
        return None;
    }
    let cmd = rd_u32(top, 8);
    let max_count = match (cmd, params.len()) {
        (0x2080_1201, 32) => 63u32,
        (0x2080_0101, 16) => 72u32,
        (0x0080_1104, 16) => 63u32,
        _ => return None,
    };
    let count = rd_u32(params, 0);
    let list_ptr = rd_u64(params, 8);
    if count != 0 && count <= max_count && list_ptr != 0 {
        Some((list_ptr, list_ptr, 8 * count as usize))
    } else {
        None
    }
}

/// Extracts `(h_vaspace, engine_type, chid)` from a 368-byte 580.178.04 `NV_CHANNEL_ALLOC_PARAMS` buffer.
pub fn extract_channel_alloc_meta(params: &[u8]) -> Option<(u32, u32, u32)> {
    let view = ChannelAllocParamsView::decode(params)?;
    Some((view.h_vaspace, view.engine_type, view.cid))
}

/// Extracts `(h_vaspace, engine_type, chid)` from an `NV_CHANNEL_ALLOC_PARAMS` buffer for
/// 580.178.04 (368B) or 615.71.09 (376B).
pub fn extract_channel_alloc_meta_for_abi(params: &[u8], is_615: bool) -> Option<(u32, u32, u32)> {
    let layout = ChannelAllocLayout::for_abi(is_615);
    if params.len() < layout.size {
        return None;
    }
    Some((
        rd_u32(params, 0x1c),
        rd_u32(params, layout.engine_type),
        rd_u32(params, layout.cid),
    ))
}

/// Extracts `(pAllocParms, paramsSize)` from a 48-byte `NVOS64_PARAMETERS` block when the
/// caller supplied an explicit non-zero parameter buffer within the active ABI ceiling
/// (`0x2_0000` on 580, `0x20_0000` on 615).
pub fn nvos64_params_copy_for_abi(top: &[u8], is_615: bool) -> Option<(u64, usize)> {
    if top.len() != NVOS64_LEN {
        return None;
    }
    let address = u64::from_le_bytes([
        top[16], top[17], top[18], top[19], top[20], top[21], top[22], top[23],
    ]);
    let size = u32::from_le_bytes([top[32], top[33], top[34], top[35]]) as usize;
    if address != 0 && size != 0 && size <= max_params_for_abi(is_615) {
        Some((address, size))
    } else {
        None
    }
}

/// 580-default wrapper around [`nvos64_params_copy_for_abi`].
pub fn nvos64_params_copy(top: &[u8]) -> Option<(u64, usize)> {
    nvos64_params_copy_for_abi(top, false)
}

/// Extracts a 16-byte binary GPU UUID from a successful `NV2080_CTRL_CMD_GPU_GET_GID_INFO`
/// (`0x2080_0110`) reply buffer (`flags & 3 == 0`, `length == 16`, `data` at offset 12).
pub fn extract_binary_gid_uuid(params: &[u8]) -> Option<[u8; 16]> {
    if params.len() < 28 {
        return None;
    }
    let flags = u32::from_le_bytes([params[4], params[5], params[6], params[7]]);
    let length = u32::from_le_bytes([params[8], params[9], params[10], params[11]]);
    if (flags & 3) != 0 || length != 16 {
        return None;
    }
    let mut uuid = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        uuid[i] = params[12 + i];
        i += 1;
    }
    Some(uuid)
}

/// Result of releasing the last RM handle on a CPU-RM `0x40` FB allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbRelease {
    NotFound,
    /// Active channel USERD or UVM pins remain; VRAM stays reserved until the last pin drops.
    Deferred,
    /// No pins remain; slot is released and the caller must revoke BAR1 mappings for `size` bytes.
    Free(u64),
}

/// Result of dropping one external pin (channel USERD / UVM mapping / `dup_memory`) on an FB extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbUnpin {
    NotFound,
    /// Either other pins remain or an RM handle still owns the extent.
    Held,
    /// Last pin dropped on a deferred-free extent; slot is released and caller must revoke BAR1.
    Release(u64),
}

/// Power-of-two open-addressing hash table capacity for active FB allocations
/// (<= 50% load factor at `MAX_GSP_FB_ALLOCS` = 16384).
const GSP_FB_ALLOC_BUCKETS: usize = 32768;
const GSP_FB_ALLOC_MASK: usize = GSP_FB_ALLOC_BUCKETS - 1;
/// Pool of disjoint free-extent nodes across all GPUs. After [`GspFbAllocator::compact_join`] a
/// region holds at most (its live allocations) + 1 + 2 x (its special extents) free extents
/// (see [`GspFbAllocator::insert_free_extent`]); with the per-region caps on special extents
/// that is at most `MAX_GSP_FB_ALLOCS + MAX_CLIENT_GPUS + 2 * (64 + 34) * MAX_CLIENT_GPUS`
/// (17960) nodes for all regions together, plus the one an insert adds.
const GSP_FB_MAX_FREE_EXTENTS: usize = 32768;
/// Live SCRUB extents a region may hold: [`GspFbAllocator::claim_for_scrub`] stops at this cap.
pub const FB_MAX_SCRUB_EXTENTS: u32 = 64;
/// QUARANTINE extents per region and session the node bound allows for: two per lane round
/// (2 rounds x 8 lanes) plus one synchronous scrub, twice. The kernel's scrub breaker (one
/// unconfirmed free ends copy-engine scrubbing for the session) keeps the real count far below.
pub const FB_MAX_QUARANTINE_EXTENTS: u32 = 34;
const _: () = assert!(
    GSP_FB_MAX_FREE_EXTENTS
        >= MAX_GSP_FB_ALLOCS
            + MAX_CLIENT_GPUS
            + 2 * (FB_MAX_SCRUB_EXTENTS as usize + FB_MAX_QUARANTINE_EXTENTS as usize)
                * MAX_CLIENT_GPUS
            + 1
);
// Extent ids are 1-based `u16`s; the kick mask has one bit per region slot.
const _: () = assert!(GSP_FB_MAX_FREE_EXTENTS < u16::MAX as usize);
const _: () = assert!(MAX_CLIENT_GPUS <= 32);
/// 1-based sentinel for "no extent node" so all-zero `.bss` is a valid empty allocator.
const EXTENT_NONE: u16 = 0;
/// Bit 31 of `pin_flags` marks an allocation whose RM handle was freed while external pins remained.
const DEFERRED_FREE_BIT: u32 = 1u32 << 31;
/// Bit 30 of `pin_flags` marks a kernel-internal allocation (made with owner
/// [`FB_TAG_FOREIGN`]: channel slab, page-table pool, GR context buffers), as opposed to one a
/// user owner made through `0x40`. Only the unload scrub reads it.
const KERNEL_ALLOC_BIT: u32 = 1u32 << 30;
const PIN_COUNT_MASK: u32 = !(DEFERRED_FREE_BIT | KERNEL_ALLOC_BIT);

const FB_ALIGN_4K: u64 = 0x1000;
const FB_ALIGN_64K: u64 = 0x1_0000;
const FB_ALIGN_2M: u64 = 0x20_0000;
const FB_ALIGN_512M: u64 = 0x2000_0000;
const FB_ALIGN_256M: u64 = 0x1000_0000;
const FB_ALIGN_128M: u64 = 0x0800_0000;

/// Content tag of a free FB extent or a live allocation: contents unknown, reachable by more
/// than one owner (dup, P2P, UVM dup), or left by an owner that is gone. Such memory is
/// scrubbed before any owner can reach it. Also the owner kernel-internal callers pass.
pub const FB_TAG_FOREIGN: u64 = u64::MAX;
/// Content tag: known to be zero in this GSP session. A prescrub finish produces it
/// (rmapi_node.rs `nv_rs_fb_prescrub_finish`), as do a completed background scrub
/// ([`GspFbAllocator::complete_scrubs`]) and a rollback of a range that came CLEAN or was just
/// zeroed ([`GspFbAllocator::free_with_tag`]). `0` is never an owner (owners are kernel
/// addresses or `KERNEL_MODESET_OWNER`). Any other tag value that is not special
/// ([`fb_tag_is_special`]) is the `Caller::owner` whose bytes the range holds.
pub const FB_TAG_CLEAN: u64 = 0;

/// High 16 bits of a SCRUB tag ([`fb_tag_scrub`]).
const FB_TAG_SCRUB_PREFIX: u64 = 0x5c5c;
/// High 16 bits of a QUARANTINE tag ([`fb_tag_quarantine`]).
const FB_TAG_QUARANTINE_PREFIX: u64 = 0x5c51;
const FB_TAG_TICKET_MASK: u64 = (1u64 << 40) - 1;
const FB_TAG_GEN_MASK: u64 = (1u64 << 48) - 1;

/// Special tag of a free extent that background scrub round `ticket` (its low 40 bits) of
/// copy-engine lane `lane` is zeroing: counted as free, never carved, merged only with the
/// identical tag, and retagged only by [`GspFbAllocator::complete_scrubs`] and
/// [`GspFbAllocator::forget_session_tags`]. The `0x5c5c` prefix cannot be an owner: owners are
/// canonical kernel addresses (`0xffff...`) or `KERNEL_MODESET_OWNER` (`0x4d4f...`).
#[inline]
pub const fn fb_tag_scrub(lane: u8, ticket: u64) -> u64 {
    (FB_TAG_SCRUB_PREFIX << 48) | ((lane as u64) << 40) | (ticket & FB_TAG_TICKET_MASK)
}

/// Special tag of a free extent that a writer may still reach (a copy engine whose channel
/// free GSP-RM did not confirm), set in GSP session generation `gen` (its low 48 bits): counted
/// as used, never handed out in that session, zeroed by the unload walk, and FOREIGN again at
/// the next session ([`GspFbAllocator::forget_session_tags`]).
#[inline]
pub const fn fb_tag_quarantine(gen: u64) -> u64 {
    (FB_TAG_QUARANTINE_PREFIX << 48) | (gen & FB_TAG_GEN_MASK)
}

/// Persistent peer-TLB-failure quarantine tag (`F9`): survives owner `forget_session_tags` and
/// `purge_gpu` + `seed_gpu` until the accessor GPU completes an `ALL_PDB` invalidate or unload.
pub const FB_TAG_PEER_QUARANTINE: u64 = fb_tag_quarantine(FB_TAG_GEN_MASK);

/// Max tracked cross-GPU peer quarantine spans surviving owner session restarts (`F9`).
pub const MAX_PEER_QUARANTINE_SPANS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PeerQuarantineSpan {
    accessor_gpu: u32,
    owner_gpu: u32,
    start: u64,
    end: u64,
}

impl PeerQuarantineSpan {
    const EMPTY: Self = Self {
        accessor_gpu: 0,
        owner_gpu: 0,
        start: 0,
        end: 0,
    };
}

/// Whether `tag` is a SCRUB tag ([`fb_tag_scrub`]).
#[inline]
pub const fn fb_tag_is_scrub(tag: u64) -> bool {
    tag >> 48 == FB_TAG_SCRUB_PREFIX
}

/// Whether `tag` is a QUARANTINE tag ([`fb_tag_quarantine`]).
#[inline]
pub const fn fb_tag_is_quarantine(tag: u64) -> bool {
    tag >> 48 == FB_TAG_QUARANTINE_PREFIX
}

/// Whether `tag` is special (SCRUB or QUARANTINE): such an extent is never carved, and merges
/// only with an extent of the identical tag.
#[inline]
pub const fn fb_tag_is_special(tag: u64) -> bool {
    fb_tag_is_scrub(tag) || fb_tag_is_quarantine(tag)
}

/// `(lane, ticket)` of a SCRUB tag (the ticket's low 40 bits), `None` for any other tag.
#[inline]
pub const fn fb_tag_scrub_parts(tag: u64) -> Option<(u8, u64)> {
    if fb_tag_is_scrub(tag) {
        Some(((tag >> 40) as u8, tag & FB_TAG_TICKET_MASK))
    } else {
        None
    }
}

/// Tag of two adjacent ranges merged into one: equal tags stay, CLEAN takes the other side's
/// tag (zeros are nobody's data), and two different owners (or FOREIGN) give FOREIGN. A
/// special tag merges only with its identical tag (every merge path checks that first); should
/// a different pair ever reach here, the result is a QUARANTINE tag, so the range stays out of
/// this session instead of being handed out while a writer may still reach part of it.
#[inline]
pub const fn tag_join(a: u64, b: u64) -> u64 {
    debug_assert!(
        a == b || !(fb_tag_is_special(a) || fb_tag_is_special(b)),
        "special FB tags merge only with their identical tag"
    );
    if a == b || fb_tag_is_quarantine(a) {
        a
    } else if fb_tag_is_quarantine(b) {
        b
    } else if fb_tag_is_special(a) || fb_tag_is_special(b) {
        fb_tag_quarantine(0)
    } else if a == FB_TAG_CLEAN {
        b
    } else if b == FB_TAG_CLEAN {
        a
    } else {
        FB_TAG_FOREIGN
    }
}

/// Whether memory handed out with `src_tag` must be zeroed before user `owner` can reach it:
/// anything but known zeros, except the owner's own freed bytes when the opt-in
/// `owner_reuse` (`vram_scrub_unsafe_owner_reuse`) is on. FOREIGN memory is always zeroed,
/// whatever owner value the caller passes.
#[inline]
pub const fn fb_handout_needs_scrub(owner: u64, src_tag: u64, owner_reuse: bool) -> bool {
    src_tag != FB_TAG_CLEAN && !(owner_reuse && src_tag == owner && src_tag != FB_TAG_FOREIGN)
}

/// [`fb_handout_needs_scrub`] with the v1 owner rule (`owner_reuse` on): the owner's own bytes
/// and known zeros skip the scrub.
#[inline]
pub const fn fb_needs_scrub(owner: u64, src_tag: u64) -> bool {
    fb_handout_needs_scrub(owner, src_tag, true)
}

/// What a new FB allocation is for, which decides the free memory it prefers inside each
/// alignment tier ([`GspFbAllocator::alloc_v2`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbAllocClass {
    /// A user `0x40` hand-out, zeroed before it is reachable unless it came CLEAN (or, with
    /// the opt-in, it holds the owner's own bytes): own bytes (opt-in), CLEAN, then DIRTY.
    User,
    /// A kernel buffer GSP-RM exposes in a client VA (GR context buffers): zeroed unless it
    /// came CLEAN. Same order as `User`.
    KernelZeroed,
    /// A kernel pool that zeroes what it uses itself (channel slab, page-table pool, scrubber
    /// self-test chunks): DIRTY first, which keeps CLEAN memory for hand-outs, then CLEAN.
    KernelSelfZeroing,
    /// [`Self::KernelSelfZeroing`] carved top down (`fb_carve_top_down`): inside each alignment
    /// tier the highest fitting position of any carvable extent, CLEAN or DIRTY, as stock grows
    /// RM channel buffers down from the top of FB (`mem_desc.c:905-913`). The carve still raises
    /// the region's touched end, so the unload walk covers every non-CLEAN free byte below it.
    KernelSelfZeroingTopDown,
}

/// Result of [`GspFbAllocator::alloc_v2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbPick {
    /// Carved `[base, base + size)` out of free memory tagged `src`; the new allocation is
    /// tagged with the owner.
    Ready { base: u64, size: u64, src: u64 },
    /// Nothing fits. `scrub_inflight`: SCRUB extents exist, so waiting for the background
    /// rounds and retrying may succeed.
    NoFit { scrub_inflight: bool },
}

/// What became of a background scrub round ([`GspFbAllocator::complete_scrubs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FbScrubFate {
    /// Still running: the extent stays SCRUB.
    Pending,
    /// The round completed: the range is zero.
    Clean,
    /// The lane failed before the round completed and nothing writes the range any more.
    Foreign,
    /// The lane failed and may still write the range: QUARANTINE in this generation.
    Quarantine(u64),
}

/// Free bytes of a region by content class ([`GspFbAllocator::class_bytes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbClassBytes {
    /// Known zero in this session.
    pub clean: u64,
    /// FOREIGN, or (opt-in) an owner's freed bytes: zeroed before hand-out.
    pub dirty: u64,
    /// Being zeroed by background rounds: free, but not yet allocatable.
    pub scrub: u64,
    /// A writer may still reach it: counted as used.
    pub quar: u64,
}

/// Free-memory preference of one carve ([`GspFbAllocator::try_carve`]).
#[derive(Clone, Copy)]
enum CarvePref {
    /// The v1 [`GspFbAllocator::alloc`] rule: extents tagged with the owner first (FOREIGN
    /// ones for kernel callers), then CLEAN, then any other.
    Owner(u64),
    /// [`FbAllocClass::User`] and [`FbAllocClass::KernelZeroed`]: the given owner's own
    /// extents first ([`FB_TAG_CLEAN`]: none, the default), then CLEAN, then DIRTY.
    CleanFirst(u64),
    /// [`FbAllocClass::KernelSelfZeroing`]: DIRTY first, then CLEAN.
    DirtyFirst,
    /// [`FbAllocClass::KernelSelfZeroingTopDown`]: the highest fit of any carvable extent.
    TopDown,
}

impl CarvePref {
    /// Rank of a free extent tagged `tag` (0 best), or `None` when it may never be carved
    /// (special tags, I1).
    #[inline]
    const fn rank(self, tag: u64) -> Option<usize> {
        if fb_tag_is_special(tag) {
            return None;
        }
        Some(match self {
            CarvePref::Owner(owner) => {
                if tag == owner {
                    0
                } else if tag == FB_TAG_CLEAN {
                    1
                } else {
                    2
                }
            }
            CarvePref::CleanFirst(own) => {
                if own != FB_TAG_CLEAN && tag == own {
                    0
                } else if tag == FB_TAG_CLEAN {
                    1
                } else {
                    2
                }
            }
            CarvePref::DirtyFirst => {
                if tag == FB_TAG_CLEAN {
                    1
                } else {
                    0
                }
            }
            CarvePref::TopDown => 0,
        })
    }

    /// The best rank [`Self::rank`] can give any extent: 1 for [`CarvePref::CleanFirst`]
    /// without an own tag (every default hand-out: no extent ranks 0 then), else 0. A carve
    /// stops at the first fit of that rank, which is the one it picks.
    #[inline]
    const fn best_rank(self) -> usize {
        match self {
            CarvePref::CleanFirst(own) if own == FB_TAG_CLEAN => 1,
            _ => 0,
        }
    }
}

/// One active contiguous FB allocation owned by the CPU-RM `0x40` allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GspFbAllocEntry {
    base: u64,
    size: u64,
    /// Whose bytes the range may hold: the allocating owner, or [`FB_TAG_FOREIGN`] once it is
    /// shared, its owner is gone, or it is kernel-internal. Becomes the free extent's tag.
    tag: u64,
    gpu_id: u32,
    /// Bit 31 = `deferred_free`, bit 30 = kernel-internal, bits 29:0 = active external pin count.
    pin_flags: u32,
}

impl GspFbAllocEntry {
    const EMPTY: Self = Self {
        base: 0,
        size: 0,
        tag: 0,
        gpu_id: 0,
        pin_flags: 0,
    };

    #[inline]
    const fn pin_count(self) -> u32 {
        self.pin_flags & PIN_COUNT_MASK
    }

    #[inline]
    const fn is_deferred_free(self) -> bool {
        (self.pin_flags & DEFERRED_FREE_BIT) != 0
    }

    #[inline]
    const fn is_kernel_alloc(self) -> bool {
        (self.pin_flags & KERNEL_ALLOC_BIT) != 0
    }
}

/// One contiguous free VRAM span `[start, end)` in a per-GPU address-ordered doubly-linked list.
/// Indices are 1-based (`0 == EXTENT_NONE`) so all-zero memory is a valid empty pool.
/// Adjacent extents are merged only when their tags are equal (see [`tag_join`] for the
/// lossy merge that runs when nodes or contiguous space run out; it never touches a special
/// tag).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GspFbFreeExtent {
    start: u64,
    end: u64,
    /// [`FB_TAG_FOREIGN`], [`FB_TAG_CLEAN`], a special tag ([`fb_tag_scrub`],
    /// [`fb_tag_quarantine`]) or (opt-in only) the owner whose freed bytes the span holds.
    tag: u64,
    prev: u16,
    next: u16,
    gpu_slot: u8,
    in_use: bool,
    _pad: u16,
}

impl GspFbFreeExtent {
    const EMPTY: Self = Self {
        start: 0,
        end: 0,
        tag: 0,
        prev: EXTENT_NONE,
        next: EXTENT_NONE,
        gpu_slot: 0,
        in_use: false,
        _pad: 0,
    };
}

/// Per-GPU usable FB region seeded from `GspStaticConfigInfo.fbRegionInfoParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GspFbRegion {
    gpu_id: u32,
    free_head: u16,
    free_tail: u16,
    start: u64,
    end: u64,
    allocated_bytes: u64,
    free_bytes: u64,
    alloc_count: u32,
    free_extent_count: u32,
    /// End of the highest allocation carved (or range claimed for a background scrub) since
    /// the region was (re)seeded: nothing at or above it was handed out in this session, so it
    /// still holds what it held at seed time.
    touched_end: u64,
    /// Free bytes by content class (I5): DIRTY (FOREIGN, or an owner's bytes with the
    /// opt-in), SCRUB and QUARANTINE. CLEAN is `free_bytes` minus the three. Every change of a
    /// free extent's tag or length keeps them exact.
    dirty_bytes: u64,
    scrub_bytes: u64,
    quar_bytes: u64,
    /// CPU-reachable physical BAR1 upper bound (0 = unset or full VRAM coverage). When nonzero
    /// and strictly below `end` (e.g. 64 GiB BAR1 on an 80 GiB GPU), unbounded `User` allocations
    /// pack top-down from `end` with 256M/128M scrub-boundary alignment tiers while BAR1-constrained
    /// allocations (`alloc_v2_below`) carve bottom-up below `bar1_limit`.
    bar1_limit: u64,
    /// Free extents with a special tag (SCRUB or QUARANTINE), and the SCRUB ones among them.
    specials: u32,
    scrub_extents: u32,
}

impl GspFbRegion {
    const EMPTY: Self = Self {
        gpu_id: 0,
        free_head: EXTENT_NONE,
        free_tail: EXTENT_NONE,
        start: 0,
        end: 0,
        allocated_bytes: 0,
        free_bytes: 0,
        alloc_count: 0,
        free_extent_count: 0,
        touched_end: 0,
        dirty_bytes: 0,
        scrub_bytes: 0,
        quar_bytes: 0,
        bar1_limit: 0,
        specials: 0,
        scrub_extents: 0,
    };
}

/// Coalescing bottom-up first-fit CPU-RM framebuffer allocator for `0x40`
/// (`NV01_MEMORY_LOCAL_USER`) on live GSP-RM GPUs.
///
/// Spans 100% of the GSP-reported usable FB region `[usable_base, usable_limit]`
/// (keeping only the 2 MiB offset-0 guard so base 0 is never handed out), preserves
/// bottom-up contiguous 512 MiB / 2 MiB / 64 KiB aligned placement, tracks up to
/// `MAX_GSP_FB_ALLOCS` (16384) concurrent live allocations with O(1) hash lookup and
/// backward-shift deletion, and coalesces adjacent freed extents immediately.
///
/// Scrub tracking (stock scrubs every free with the copy engine, `pmaFreePages` ->
/// `scrubSubmitPages`, and hands out only zeroed memory): every free extent and allocation
/// carries a content tag. Free extents are CLEAN (zero in this session), DIRTY (FOREIGN, or
/// with the opt-in an owner's freed bytes), SCRUB (a background round zeroes them; free but not
/// allocatable) or QUARANTINE (a writer may still reach them; counted as used). A free folds
/// to FOREIGN ([`Self::release_entry_vram`]), so freed memory coalesces and every hand-out of
/// it is zeroed, the owner's own included. With `owner_reuse` (module parameter
/// `vram_scrub_unsafe_owner_reuse`) a free keeps its owner's tag and the owner takes its own
/// bytes back unscrubbed, the v1 rule. [`Self::alloc_v2`] prefers, inside each alignment tier,
/// CLEAN memory for hand-outs and DIRTY memory for self-zeroing kernel pools, and returns the
/// source tag so the caller zeroes what is not CLEAN. Special extents are never carved and
/// never merged except with their identical tag (I1); a new seed is FOREIGN, so an earlier
/// session or driver is never trusted, and CLEAN lasts one session
/// ([`Self::forget_session_tags`]).
/// Placement policy for a user vidmem allocation (`0x2b` / `0x40`) relative to the GPU's
/// CPU-reachable physical BAR1 window (`bar1_limit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserBar1Placement {
    /// Strictly must land below `bar1_limit` (`alloc_v2_below`, never spill `>= bar1_limit`).
    HardBar1,
    /// Prefer `< bar1_limit` first so `NV_ESC_RM_MAP_MEMORY` (`0x4e`) BAR1 mmaps succeed; spill
    /// `>= bar1_limit` only when `< bar1_limit` is genuinely full.
    PreferBar1,
    /// Opt-in BAR1 P2P promotion (`16 MiB < size <= 64 MiB`, `F7`): prefer `< bar1_limit` only
    /// while at least [`FB_BAR1_P2P_RESERVE_BYTES`] remains free below `bar1_limit`; once free
    /// BAR1 headroom drops to the reserve floor, spill top-down to `>= bar1_limit` so late
    /// `HardBar1` / `<= 16 MiB` `PreferBar1` workspaces stay below `bar1_limit`.
    PreferBar1Reserve,
    /// Large GPU-only allocation (`> 16 MiB` and `MAP_NOT_REQUIRED` on `0x2b`, or `NO_MAP` /
    /// `NEVER_MAP` on `0x40`, and `> 64 MiB` even with BAR1 P2P): allocate unbounded (packs
    /// top-down from region end when `end > bar1_limit`).
    GpuOnly,
}

/// Small control/USERD vidmem threshold (`64 KiB`) that strictly requires `< bar1_limit`.
pub const FB_BAR1_HARD_MAX_BYTES: u64 = 64u64 << 10;
/// Maximum size (`16 MiB`) for `PreferBar1` placement of user vidmem allocations, covering CUDA
/// context, pushbuffer, and small-slab pools (`2 MiB`, `3.5 MiB`, `4 MiB`, `8 MiB`, `16 MiB`)
/// even when `NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED` or `NVOS02_FLAGS_MAPPING_NO_MAP` is set.
pub const FB_BAR1_PREFER_MAX_BYTES: u64 = 16u64 << 20;
/// Maximum size (`64 MiB`) promoted from `GpuOnly` to `PreferBar1Reserve` when an admitted static
/// BAR1 P2P peer exists (`F7`), keeping multi-GiB weights/KV slabs packing top-down above BAR1.
pub const FB_BAR1_P2P_PREFER_MAX_BYTES: u64 = 64u64 << 20;
/// Minimum free BAR1 headroom (`1 GiB`) preserved below `bar1_limit` against promoted P2P
/// allocations (`F7`) so late `HardBar1` and `<= 16 MiB` IPC workspaces still land `< bar1_limit`.
pub const FB_BAR1_P2P_RESERVE_BYTES: u64 = 1u64 << 30;
/// `NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED` (`nvos.h:1460`).
pub const NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED: u32 = 0x0000_8000;
/// `NVOS32_ALLOC_FLAGS_KERNEL_MAPPING_MAP` (`nvos.h:1470`).
pub const NVOS32_ALLOC_FLAGS_KERNEL_MAPPING_MAP: u32 = 0x0200_0000;

/// Classifies a `0x2b` (`NV_MEMORY_ALLOCATION_PARAMS`) vidmem allocation's BAR1 placement.
#[inline]
pub const fn classify_0x2b_bar1_placement(req_size: u64, os32_flags: u32) -> UserBar1Placement {
    if (os32_flags & NVOS32_ALLOC_FLAGS_KERNEL_MAPPING_MAP) != 0
        || req_size <= FB_BAR1_HARD_MAX_BYTES
    {
        UserBar1Placement::HardBar1
    } else if (os32_flags & NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED) == 0
        || req_size <= FB_BAR1_PREFER_MAX_BYTES
    {
        UserBar1Placement::PreferBar1
    } else {
        UserBar1Placement::GpuOnly
    }
}

/// Classifies a `0x40` (`NV01_MEMORY_LOCAL_USER`, `NVOS02_FLAGS_*`) vidmem allocation's BAR1 placement.
#[inline]
pub const fn classify_0x40_bar1_placement(req_size: u64, os02_flags: u32) -> UserBar1Placement {
    let mapping_mode = (os02_flags >> 30) & 0x3; // 0=DEFAULT, 1=NO_MAP, 2=NEVER_MAP
    if req_size <= FB_BAR1_HARD_MAX_BYTES {
        UserBar1Placement::HardBar1
    } else if mapping_mode == 0 || req_size <= FB_BAR1_PREFER_MAX_BYTES {
        UserBar1Placement::PreferBar1
    } else {
        UserBar1Placement::GpuOnly
    }
}

/// BAR1-P2P-aware variant of [`classify_0x2b_bar1_placement`]: when `has_admitted_p2p_peer` is
/// false (default, or GPU has no admitted static BAR1 peer), returns the default baseline
/// classification; when true, promotes only `<= 64 MiB` `GpuOnly` buffers to `PreferBar1Reserve`
/// (`F7`) so multi-GiB weights/KV slabs keep packing top-down above `bar1_limit` and `1 GiB` of
/// BAR1 headroom stays reserved for late small workspaces.
#[inline]
pub const fn classify_0x2b_bar1_placement_for_p2p(
    req_size: u64,
    os32_flags: u32,
    has_admitted_p2p_peer: bool,
) -> UserBar1Placement {
    let base = classify_0x2b_bar1_placement(req_size, os32_flags);
    if has_admitted_p2p_peer
        && matches!(base, UserBar1Placement::GpuOnly)
        && req_size <= FB_BAR1_P2P_PREFER_MAX_BYTES
    {
        UserBar1Placement::PreferBar1Reserve
    } else {
        base
    }
}

/// BAR1-P2P-aware variant of [`classify_0x40_bar1_placement`] (`F7`).
#[inline]
pub const fn classify_0x40_bar1_placement_for_p2p(
    req_size: u64,
    os02_flags: u32,
    has_admitted_p2p_peer: bool,
) -> UserBar1Placement {
    let base = classify_0x40_bar1_placement(req_size, os02_flags);
    if has_admitted_p2p_peer
        && matches!(base, UserBar1Placement::GpuOnly)
        && req_size <= FB_BAR1_P2P_PREFER_MAX_BYTES
    {
        UserBar1Placement::PreferBar1Reserve
    } else {
        base
    }
}

pub struct GspFbAllocator {
    regions: [GspFbRegion; MAX_CLIENT_GPUS],
    allocs: [GspFbAllocEntry; GSP_FB_ALLOC_BUCKETS],
    extents: [GspFbFreeExtent; GSP_FB_MAX_FREE_EXTENTS],
    total_allocs: u32,
    free_node_head: u16,
    next_fresh_node: u16,
    /// Bit `i`: region slot `i` gained DIRTY bytes since the last [`Self::take_kick_mask`].
    kick_mask: u32,
    /// The v1 owner rule (opt-in `vram_scrub_unsafe_owner_reuse`): frees keep their owner's
    /// tag, and that owner's hand-outs take those bytes first without a scrub.
    owner_reuse: bool,
    /// Persistent peer-TLB-failure quarantine spans (`F9`) surviving owner `purge_gpu`/`seed_gpu`.
    peer_quar: [PeerQuarantineSpan; MAX_PEER_QUARANTINE_SPANS],
    /// Overflow fallback (`F9`): `(accessor_gpu, owner_gpu)` pairs whose whole owner region stays
    /// quarantined when all `MAX_PEER_QUARANTINE_SPANS` slots are occupied by distinct pairs.
    peer_quar_overflow: [(u32, u32); MAX_CLIENT_GPUS],
    /// Most entries in `allocs` at once since load (the `gsp_route_hwm` status); written only
    /// where an insert raises `total_allocs`, kept by [`Self::clear_all`].
    allocs_peak: usize,
}

impl GspFbAllocator {
    pub const fn new() -> Self {
        Self {
            regions: [GspFbRegion::EMPTY; MAX_CLIENT_GPUS],
            allocs: [GspFbAllocEntry::EMPTY; GSP_FB_ALLOC_BUCKETS],
            extents: [GspFbFreeExtent::EMPTY; GSP_FB_MAX_FREE_EXTENTS],
            total_allocs: 0,
            free_node_head: EXTENT_NONE,
            next_fresh_node: 0,
            kick_mask: 0,
            owner_reuse: false,
            peer_quar: [PeerQuarantineSpan::EMPTY; MAX_PEER_QUARANTINE_SPANS],
            peer_quar_overflow: [(0, 0); MAX_CLIENT_GPUS],
            allocs_peak: 0,
        }
    }

    /// The `gsp_route_hwm` fill of the allocation table: entries now, the most since load, and
    /// [`MAX_GSP_FB_ALLOCS`].
    pub fn alloc_fill(&self) -> TableFill {
        TableFill::of(self.total_allocs as usize, self.allocs_peak, MAX_GSP_FB_ALLOCS)
    }

    /// Selects the v1 owner rule (`vram_scrub_unsafe_owner_reuse`): a free keeps its owner's
    /// tag, and that owner gets those bytes back unscrubbed. Set once, before the first seed;
    /// [`Self::clear_all`] keeps it.
    pub fn set_owner_reuse(&mut self, on: bool) {
        self.owner_reuse = on;
    }

    /// Whether the v1 owner rule is on ([`Self::set_owner_reuse`]).
    pub fn owner_reuse(&self) -> bool {
        self.owner_reuse
    }

    /// Adds `len` free bytes tagged `tag` to `slot`'s class counters; DIRTY bytes also set the
    /// region's kick bit (a background scrubber has work).
    #[inline]
    fn class_add(&mut self, slot: usize, tag: u64, len: u64) {
        let r = &mut self.regions[slot];
        if tag == FB_TAG_CLEAN {
            return;
        }
        if fb_tag_is_scrub(tag) {
            r.scrub_bytes = r.scrub_bytes.saturating_add(len);
        } else if fb_tag_is_quarantine(tag) {
            r.quar_bytes = r.quar_bytes.saturating_add(len);
        } else {
            r.dirty_bytes = r.dirty_bytes.saturating_add(len);
            if len != 0 {
                self.kick_mask |= 1u32 << slot;
            }
        }
    }

    /// Removes `len` free bytes tagged `tag` from `slot`'s class counters.
    #[inline]
    fn class_sub(&mut self, slot: usize, tag: u64, len: u64) {
        let r = &mut self.regions[slot];
        if tag == FB_TAG_CLEAN {
            return;
        }
        if fb_tag_is_scrub(tag) {
            r.scrub_bytes = r.scrub_bytes.saturating_sub(len);
        } else if fb_tag_is_quarantine(tag) {
            r.quar_bytes = r.quar_bytes.saturating_sub(len);
        } else {
            r.dirty_bytes = r.dirty_bytes.saturating_sub(len);
        }
    }

    /// Counts one free extent tagged `tag` into (`add`) or out of `slot`'s special counts.
    #[inline]
    fn count_special(&mut self, slot: usize, tag: u64, add: bool) {
        if !fb_tag_is_special(tag) {
            return;
        }
        let scrub = fb_tag_is_scrub(tag);
        let r = &mut self.regions[slot];
        if add {
            r.specials = r.specials.saturating_add(1);
            if scrub {
                r.scrub_extents = r.scrub_extents.saturating_add(1);
            }
        } else {
            r.specials = r.specials.saturating_sub(1);
            if scrub {
                r.scrub_extents = r.scrub_extents.saturating_sub(1);
            }
        }
    }

    /// Retags free extent `id` of `slot` (same span), keeping the counters exact. The caller
    /// restores "touching equal tags are merged" afterwards when it matters.
    #[inline]
    fn retag_extent(&mut self, slot: usize, id: u16, tag: u64) {
        let idx = usize::from(id - 1);
        let old = self.extents[idx].tag;
        if old == tag {
            return;
        }
        let len = self.extents[idx].end - self.extents[idx].start;
        self.class_sub(slot, old, len);
        self.count_special(slot, old, false);
        self.extents[idx].tag = tag;
        self.class_add(slot, tag, len);
        self.count_special(slot, tag, true);
    }

    /// Tag a released allocation's bytes take in the free list: CLEAN stays CLEAN (a prescrub
    /// finish, a rollback of a range that came CLEAN or was just zeroed), a special tag is
    /// kept, an owner's tag is kept only with `owner_reuse`, and anything else (FOREIGN, an
    /// owner by default) becomes FOREIGN.
    #[inline]
    fn fold_free_tag(&self, tag: u64) -> u64 {
        if tag == FB_TAG_CLEAN
            || fb_tag_is_special(tag)
            || (self.owner_reuse && tag != FB_TAG_FOREIGN)
        {
            tag
        } else {
            FB_TAG_FOREIGN
        }
    }

    /// Whether two touching free extents tagged `a` and `b` may merge: equal tags always; with
    /// `lossy`, any two tags neither of which is special (I1).
    #[inline]
    const fn may_join(a: u64, b: u64, lossy: bool) -> bool {
        a == b || (lossy && !fb_tag_is_special(a) && !fb_tag_is_special(b))
    }

    #[inline]
    fn align_up(v: u64, align: u64) -> Option<u64> {
        let mask = align.checked_sub(1)?;
        Some(v.checked_add(mask)? & !mask)
    }

    #[inline]
    fn hash_slot(gpu_id: u32, base: u64) -> usize {
        let mut x = (base >> 12) ^ (u64::from(gpu_id).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        (x as usize) & GSP_FB_ALLOC_MASK
    }

    #[inline]
    fn find_region_slot(&self, gpu_id: u32) -> Option<usize> {
        if gpu_id == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            if self.regions[i].gpu_id == gpu_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    fn alloc_extent_node(&mut self) -> Option<u16> {
        if self.free_node_head != EXTENT_NONE {
            let id = self.free_node_head;
            let idx = usize::from(id - 1);
            self.free_node_head = self.extents[idx].next;
            self.extents[idx] = GspFbFreeExtent::EMPTY;
            return Some(id);
        }
        if usize::from(self.next_fresh_node) < GSP_FB_MAX_FREE_EXTENTS {
            self.next_fresh_node += 1;
            let id = self.next_fresh_node;
            self.extents[usize::from(id - 1)] = GspFbFreeExtent::EMPTY;
            return Some(id);
        }
        None
    }

    #[inline]
    fn recycle_extent_node(&mut self, id: u16) {
        if id == EXTENT_NONE || usize::from(id) > GSP_FB_MAX_FREE_EXTENTS {
            return;
        }
        let idx = usize::from(id - 1);
        self.extents[idx] = GspFbFreeExtent {
            start: 0,
            end: 0,
            tag: 0,
            prev: EXTENT_NONE,
            next: self.free_node_head,
            gpu_slot: 0,
            in_use: false,
            _pad: 0,
        };
        self.free_node_head = id;
    }

    fn recycle_region_extents(&mut self, slot: usize) {
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let next = self.extents[usize::from(cur - 1)].next;
            self.recycle_extent_node(cur);
            cur = next;
        }
        let r = &mut self.regions[slot];
        r.free_head = EXTENT_NONE;
        r.free_tail = EXTENT_NONE;
        r.free_bytes = 0;
        r.free_extent_count = 0;
        r.dirty_bytes = 0;
        r.scrub_bytes = 0;
        r.quar_bytes = 0;
        r.specials = 0;
        r.scrub_extents = 0;
        self.kick_mask &= !(1u32 << slot);
    }

    /// Inserts `[start, end)` holding `tag` into `slot`'s address-ordered free list, coalescing
    /// with the adjacent left and/or right free extent when its tag is equal. When the node pool
    /// is exhausted, merges every adjacent pair it may ([`Self::compact_join`]) and retries once.
    /// That retry cannot fail. After the compaction, two touching extents of a region stay
    /// apart only when one of them is special, so the extents of a region number at most its
    /// gaps + 1 + 2 x its special extents, and every gap holds a live allocation or the range
    /// being inserted. Over all regions that is at most `MAX_GSP_FB_ALLOCS + MAX_CLIENT_GPUS +
    /// 2 * (FB_MAX_SCRUB_EXTENTS + FB_MAX_QUARANTINE_EXTENTS) * MAX_CLIENT_GPUS` (9768), and the
    /// insert needs one more node than that: below `GSP_FB_MAX_FREE_EXTENTS` (16384). The caps
    /// on special extents are kept by [`Self::claim_for_scrub`] (SCRUB) and by the kernel's
    /// scrub breaker (QUARANTINE).
    #[inline(never)]
    fn insert_free_extent(&mut self, slot: usize, start: u64, end: u64, tag: u64) -> bool {
        if end <= start {
            return false;
        }
        if self.insert_free_extent_once(slot, start, end, tag) {
            return true;
        }
        self.compact_join();
        self.insert_free_extent_once(slot, start, end, tag)
    }

    #[inline(never)]
    fn insert_free_extent_once(&mut self, slot: usize, start: u64, end: u64, tag: u64) -> bool {
        let span = end - start;
        let mut cur = self.regions[slot].free_head;
        let mut prev = EXTENT_NONE;
        while cur != EXTENT_NONE {
            let e = self.extents[usize::from(cur - 1)];
            if e.start >= end {
                break;
            }
            prev = cur;
            cur = e.next;
        }
        let merge_left = prev != EXTENT_NONE
            && self.extents[usize::from(prev - 1)].end == start
            && self.extents[usize::from(prev - 1)].tag == tag;
        let merge_right = cur != EXTENT_NONE
            && self.extents[usize::from(cur - 1)].start == end
            && self.extents[usize::from(cur - 1)].tag == tag;

        if merge_left && merge_right {
            let right_idx = usize::from(cur - 1);
            let right_end = self.extents[right_idx].end;
            let right_next = self.extents[right_idx].next;
            let left_idx = usize::from(prev - 1);
            self.extents[left_idx].end = right_end;
            self.extents[left_idx].next = right_next;
            if right_next != EXTENT_NONE {
                self.extents[usize::from(right_next - 1)].prev = prev;
            } else {
                self.regions[slot].free_tail = prev;
            }
            self.recycle_extent_node(cur);
            self.regions[slot].free_extent_count =
                self.regions[slot].free_extent_count.saturating_sub(1);
            // Two extents of `tag` became one.
            self.count_special(slot, tag, false);
        } else if merge_left {
            self.extents[usize::from(prev - 1)].end = end;
        } else if merge_right {
            self.extents[usize::from(cur - 1)].start = start;
        } else {
            let Some(new_id) = self.alloc_extent_node() else {
                return false;
            };
            self.count_special(slot, tag, true);
            self.extents[usize::from(new_id - 1)] = GspFbFreeExtent {
                start,
                end,
                tag,
                prev,
                next: cur,
                gpu_slot: slot as u8,
                in_use: true,
                _pad: 0,
            };
            if prev != EXTENT_NONE {
                self.extents[usize::from(prev - 1)].next = new_id;
            } else {
                self.regions[slot].free_head = new_id;
            }
            if cur != EXTENT_NONE {
                self.extents[usize::from(cur - 1)].prev = new_id;
            } else {
                self.regions[slot].free_tail = new_id;
            }
            self.regions[slot].free_extent_count =
                self.regions[slot].free_extent_count.saturating_add(1);
        }
        self.regions[slot].free_bytes = self.regions[slot].free_bytes.saturating_add(span);
        self.class_add(slot, tag, span);
        true
    }

    /// Folds the free extent that follows `cur` in `slot`'s list into `cur` (the caller checked
    /// that they touch, and that they may merge: [`Self::may_join`]); the merged extent takes the
    /// [`tag_join`] of both tags.
    #[inline]
    fn absorb_next(&mut self, slot: usize, cur: u16) {
        let idx = usize::from(cur - 1);
        let next = self.extents[idx].next;
        if next == EXTENT_NONE {
            return;
        }
        let left = self.extents[idx];
        let right = self.extents[usize::from(next - 1)];
        debug_assert!(
            Self::may_join(left.tag, right.tag, true),
            "a special FB extent merges only with its identical tag"
        );
        let joined = tag_join(left.tag, right.tag);
        self.class_sub(slot, left.tag, left.end - left.start);
        self.class_sub(slot, right.tag, right.end - right.start);
        self.count_special(slot, left.tag, false);
        self.count_special(slot, right.tag, false);
        self.class_add(slot, joined, right.end - left.start);
        self.count_special(slot, joined, true);
        self.extents[idx].end = right.end;
        self.extents[idx].tag = joined;
        self.extents[idx].next = right.next;
        if right.next != EXTENT_NONE {
            self.extents[usize::from(right.next - 1)].prev = cur;
        } else {
            self.regions[slot].free_tail = cur;
        }
        self.recycle_extent_node(next);
        self.regions[slot].free_extent_count =
            self.regions[slot].free_extent_count.saturating_sub(1);
    }

    /// Merges physically adjacent free extents of `slot`: all of them that may merge (the
    /// merged extent takes [`tag_join`] of both; a special extent merges only with its
    /// identical tag), or with `equal_only` just those with equal tags. Returns the number of
    /// nodes recycled.
    #[inline(never)]
    fn merge_adjacent(&mut self, slot: usize, equal_only: bool) -> u32 {
        let mut merged = 0u32;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let idx = usize::from(cur - 1);
            let next = self.extents[idx].next;
            if next == EXTENT_NONE {
                break;
            }
            let right = self.extents[usize::from(next - 1)];
            if self.extents[idx].end == right.start
                && Self::may_join(self.extents[idx].tag, right.tag, !equal_only)
            {
                self.absorb_next(slot, cur);
                merged += 1;
                // Stay on `cur`: it may now touch the following extent too.
                continue;
            }
            cur = next;
        }
        merged
    }

    /// Lossy defragmentation of every region: merges each physically adjacent pair of free
    /// extents whatever their tags (two different owners become FOREIGN, so the next owner
    /// scrubs), except that a special extent merges only with its identical tag. Runs only when
    /// the node pool is exhausted. Returns the number of merges.
    #[inline(never)]
    fn compact_join(&mut self) -> u32 {
        let mut merged = 0u32;
        let mut slot = 0usize;
        while slot < MAX_CLIENT_GPUS {
            if self.regions[slot].gpu_id != 0 {
                merged += self.merge_adjacent(slot, false);
            }
            slot += 1;
        }
        merged
    }

    /// Whether every free-extent node is in use (a new extent or a middle split needs one).
    #[inline]
    fn extent_pool_exhausted(&self) -> bool {
        self.free_node_head == EXTENT_NONE
            && usize::from(self.next_fresh_node) >= GSP_FB_MAX_FREE_EXTENTS
    }

    /// Lossy merge for one request that no single free extent of `slot` can hold at any of
    /// `tiers` (strongest alignment first): for the strongest tier at which some run of
    /// physically touching free extents (their tags differ, or they would already be one
    /// extent) holds `size` bytes, merges the lowest such run alone (its tag becomes the
    /// [`tag_join`] of the run). That is the extent the unmerged allocator would have carved
    /// at that tier, so tags never cost alignment: a higher run that holds the request at
    /// 512 MiB or 2 MiB wins over a lower one that holds it only at 64 KiB. A special extent
    /// is never part of a run: it ends the run before it (I1). Returns the number of merges
    /// (0: no run can hold it).
    #[cfg(test)]
    fn merge_fitting_run(&mut self, slot: usize, size: u64, tiers: &[u64]) -> u32 {
        self.merge_fitting_run_bounded(slot, size, tiers, None, false)
    }

    #[inline(never)]
    fn merge_fitting_run_bounded(
        &mut self,
        slot: usize,
        size: u64,
        tiers: &[u64],
        max_end: Option<u64>,
        user_top_down: bool,
    ) -> u32 {
        let mut t = 0usize;
        while t < tiers.len() {
            let align = tiers[t];
            if user_top_down {
                let mut last = self.regions[slot].free_tail;
                while last != EXTENT_NONE {
                    if fb_tag_is_special(self.extents[usize::from(last - 1)].tag) {
                        last = self.extents[usize::from(last - 1)].prev;
                        continue;
                    }
                    let end = self.extents[usize::from(last - 1)].end;
                    let mut first = last;
                    let mut start = self.extents[usize::from(last - 1)].start;
                    let mut steps = 0u32;
                    loop {
                        let prev = self.extents[usize::from(first - 1)].prev;
                        if prev == EXTENT_NONE
                            || self.extents[usize::from(prev - 1)].end != start
                            || fb_tag_is_special(self.extents[usize::from(prev - 1)].tag)
                        {
                            break;
                        }
                        first = prev;
                        start = self.extents[usize::from(prev - 1)].start;
                        steps += 1;
                    }
                    if steps != 0 && Self::carve_fit_top(start, end, size, align).is_some() {
                        let mut k = 0u32;
                        while k < steps {
                            self.absorb_next(slot, first);
                            k += 1;
                        }
                        return steps;
                    }
                    last = self.extents[usize::from(first - 1)].prev;
                }
            } else {
                let mut first = self.regions[slot].free_head;
                while first != EXTENT_NONE {
                    let e0 = self.extents[usize::from(first - 1)];
                    if let Some(lim) = max_end {
                        if e0.start >= lim {
                            break;
                        }
                    }
                    if fb_tag_is_special(e0.tag) {
                        first = e0.next;
                        continue;
                    }
                    let start = e0.start;
                    let mut last = first;
                    let mut end = e0.end;
                    let mut steps = 0u32;
                    loop {
                        if let Some(lim) = max_end {
                            if end >= lim {
                                break;
                            }
                        }
                        let next = self.extents[usize::from(last - 1)].next;
                        if next == EXTENT_NONE
                            || self.extents[usize::from(next - 1)].start != end
                            || fb_tag_is_special(self.extents[usize::from(next - 1)].tag)
                        {
                            break;
                        }
                        last = next;
                        end = self.extents[usize::from(next - 1)].end;
                        steps += 1;
                    }
                    if steps != 0
                        && Self::carve_fit_bounded(start, end, size, align, max_end).is_some()
                    {
                        let mut k = 0u32;
                        while k < steps {
                            self.absorb_next(slot, first);
                            k += 1;
                        }
                        return steps;
                    }
                    first = self.extents[usize::from(last - 1)].next;
                }
            }
            t += 1;
        }
        0
    }

    fn find_alloc_slot(&self, gpu_id: u32, base: u64) -> Option<usize> {
        if gpu_id == 0 || base == 0 {
            return None;
        }
        let mut idx = Self::hash_slot(gpu_id, base);
        let mut steps = 0usize;
        while steps < GSP_FB_ALLOC_BUCKETS {
            let e = self.allocs[idx];
            if e.gpu_id == 0 {
                return None;
            }
            if e.gpu_id == gpu_id && e.base == base {
                return Some(idx);
            }
            idx = (idx + 1) & GSP_FB_ALLOC_MASK;
            steps += 1;
        }
        None
    }

    fn insert_alloc_entry(&mut self, entry: GspFbAllocEntry) -> bool {
        if (self.total_allocs as usize) >= MAX_GSP_FB_ALLOCS {
            return false;
        }
        let mut idx = Self::hash_slot(entry.gpu_id, entry.base);
        let mut steps = 0usize;
        while steps < GSP_FB_ALLOC_BUCKETS {
            if self.allocs[idx].gpu_id == 0 {
                self.allocs[idx] = entry;
                self.total_allocs = self.total_allocs.saturating_add(1);
                raise_peak(&mut self.allocs_peak, self.total_allocs as usize);
                return true;
            }
            idx = (idx + 1) & GSP_FB_ALLOC_MASK;
            steps += 1;
        }
        false
    }

    /// Removes the entry at `hole` using backward-shift deletion (zero tombstones).
    fn remove_alloc_slot(&mut self, hole: usize) -> GspFbAllocEntry {
        let removed = self.allocs[hole];
        let mut cur = hole;
        let mut next = (cur + 1) & GSP_FB_ALLOC_MASK;
        while self.allocs[next].gpu_id != 0 {
            let ideal = Self::hash_slot(self.allocs[next].gpu_id, self.allocs[next].base);
            if cur.wrapping_sub(ideal) & GSP_FB_ALLOC_MASK
                < next.wrapping_sub(ideal) & GSP_FB_ALLOC_MASK
            {
                self.allocs[cur] = self.allocs[next];
                cur = next;
            }
            next = (next + 1) & GSP_FB_ALLOC_MASK;
        }
        self.allocs[cur] = GspFbAllocEntry::EMPTY;
        self.total_allocs = self.total_allocs.saturating_sub(1);
        removed
    }

    /// Returns a removed allocation's bytes to the free list with the fold rule
    /// ([`Self::fold_free_tag`]): FOREIGN by default, CLEAN when the entry is CLEAN, the
    /// owner's tag only with `owner_reuse`. DIRTY bytes set the region's kick bit.
    fn release_entry_vram(&mut self, entry: GspFbAllocEntry) -> bool {
        let tag = self.fold_free_tag(entry.tag);
        self.release_entry_as(entry, tag)
    }

    /// Returns a removed allocation's bytes to the free list tagged `tag`.
    fn release_entry_as(&mut self, entry: GspFbAllocEntry, tag: u64) -> bool {
        let Some(slot) = self.find_region_slot(entry.gpu_id) else {
            return false;
        };
        self.regions[slot].allocated_bytes =
            self.regions[slot].allocated_bytes.saturating_sub(entry.size);
        self.regions[slot].alloc_count = self.regions[slot].alloc_count.saturating_sub(1);
        let end = entry.base.saturating_add(entry.size);
        self.insert_free_extent(slot, entry.base, end, tag)
    }

    /// Lowest `align`-aligned `[cand, cand + size)` inside `[start, end)`, if any.
    #[inline]
    fn carve_fit(start: u64, end: u64, size: u64, align: u64) -> Option<u64> {
        if end.saturating_sub(start) < size {
            return None;
        }
        let cand = Self::align_up(start, align)?;
        let cand_end = cand.checked_add(size)?;
        (cand_end <= end).then_some(cand)
    }

    /// Lowest `align`-aligned `[cand, cand + size)` inside `[start, end)` with `cand + size <= max_end`.
    #[inline]
    fn carve_fit_bounded(
        start: u64,
        end: u64,
        size: u64,
        align: u64,
        max_end: Option<u64>,
    ) -> Option<u64> {
        let lim = match max_end {
            Some(m) => end.min(m),
            None => end,
        };
        Self::carve_fit(start, lim, size, align)
    }

    /// The highest `align`-aligned start of a `size`-byte span inside `[start, end)` (`align`
    /// a power of two, as every tier is), or `None`.
    #[inline]
    fn carve_fit_top(start: u64, end: u64, size: u64, align: u64) -> Option<u64> {
        if align == 0 || !align.is_power_of_two() || end.saturating_sub(start) < size {
            return None;
        }
        let cand = (end - size) & !(align - 1);
        (cand >= start).then_some(cand)
    }

    /// Highest `align`-aligned start of a `size`-byte span inside `[start, end)` bounded by `max_end`.
    #[inline]
    fn carve_fit_top_bounded(
        start: u64,
        end: u64,
        size: u64,
        align: u64,
        max_end: Option<u64>,
    ) -> Option<u64> {
        let lim = match max_end {
            Some(m) => end.min(m),
            None => end,
        };
        Self::carve_fit_top(start, lim, size, align)
    }

    /// [`CarvePref::TopDown`]: the extent holding the highest fitting position of the region
    /// (bounded by `max_end` if given), scanning every extent (no early stop), or `EXTENT_NONE`.
    #[inline(never)]
    fn top_down_pick(&self, slot: usize, size: u64, align: u64, max_end: Option<u64>) -> u16 {
        let mut pick = EXTENT_NONE;
        let mut best = 0u64;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let e = self.extents[usize::from(cur - 1)];
            if let Some(lim) = max_end {
                if e.start >= lim {
                    break;
                }
            }
            if CarvePref::TopDown.rank(e.tag).is_some() {
                if let Some(at) = Self::carve_fit_top_bounded(e.start, e.end, size, align, max_end) {
                    if pick == EXTENT_NONE || at > best {
                        pick = cur;
                        best = at;
                    }
                }
            }
            cur = e.next;
        }
        pick
    }

    /// Carves a contiguous aligned `[cand, cand + size)` span for `owner` out of `slot`'s free
    /// list in one pass:
    /// - [`CarvePref::TopDown`] (`fb_carve_top_down` kernel chunks): scans every fitting extent
    ///   and carves the highest fitting position (kept separate from `>BAR1` user top-down).
    /// - `user_top_down` (`>BAR1` unbounded `User` allocations): walks from `free_tail` to pick
    ///   the highest fitting extent of the best `pref` rank (`CleanFirst`).
    /// - Default bottom-up: walks from `free_head` to pick the lowest fitting extent of the best
    ///   `pref` rank, bounded strictly below `max_end` when given.
    /// Returns `(cand, tag of the extent it came from)`; the new entry is tagged `owner`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_carve(
        &mut self,
        slot: usize,
        gpu_id: u32,
        size: u64,
        align: u64,
        owner: u64,
        pref: CarvePref,
        max_end: Option<u64>,
        user_top_down: bool,
    ) -> Option<(u64, u64)> {
        let class_top_down = matches!(pref, CarvePref::TopDown);
        let pick = if class_top_down {
            self.top_down_pick(slot, size, align, max_end)
        } else if user_top_down {
            let mut best = [EXTENT_NONE; 3];
            let stop = pref.best_rank();
            let mut cur = self.regions[slot].free_tail;
            while cur != EXTENT_NONE {
                let e = self.extents[usize::from(cur - 1)];
                if let Some(rank) = pref.rank(e.tag) {
                    if best[rank] == EXTENT_NONE
                        && Self::carve_fit_top(e.start, e.end, size, align).is_some()
                    {
                        best[rank] = cur;
                        if rank == stop {
                            break;
                        }
                    }
                }
                cur = e.prev;
            }
            if best[0] != EXTENT_NONE {
                best[0]
            } else if best[1] != EXTENT_NONE {
                best[1]
            } else {
                best[2]
            }
        } else {
            let mut best = [EXTENT_NONE; 3];
            let stop = pref.best_rank();
            let mut cur = self.regions[slot].free_head;
            while cur != EXTENT_NONE {
                let e = self.extents[usize::from(cur - 1)];
                if let Some(lim) = max_end {
                    if e.start >= lim {
                        break;
                    }
                }
                if let Some(rank) = pref.rank(e.tag) {
                    if best[rank] == EXTENT_NONE
                        && Self::carve_fit_bounded(e.start, e.end, size, align, max_end).is_some()
                    {
                        best[rank] = cur;
                        if rank == stop {
                            break;
                        }
                    }
                }
                cur = e.next;
            }
            if best[0] != EXTENT_NONE {
                best[0]
            } else if best[1] != EXTENT_NONE {
                best[1]
            } else {
                best[2]
            }
        };
        if pick == EXTENT_NONE {
            return None;
        }
        let idx = usize::from(pick - 1);
        let e = self.extents[idx];
        debug_assert!(!fb_tag_is_special(e.tag), "special FB extents are never carved");
        let cand = if class_top_down {
            Self::carve_fit_top_bounded(e.start, e.end, size, align, max_end)?
        } else if user_top_down {
            Self::carve_fit_top(e.start, e.end, size, align)?
        } else {
            Self::carve_fit_bounded(e.start, e.end, size, align, max_end)?
        };
        let cand_end = cand + size;
        // Middle split requires an extra node; acquire it before mutating state.
        let split_right = if cand > e.start && cand_end < e.end {
            Some(self.alloc_extent_node()?)
        } else {
            None
        };
        let entry = GspFbAllocEntry {
            base: cand,
            size,
            tag: owner,
            gpu_id,
            pin_flags: if owner == FB_TAG_FOREIGN {
                KERNEL_ALLOC_BIT
            } else {
                0
            },
        };
        if !self.insert_alloc_entry(entry) {
            if let Some(rid) = split_right {
                self.recycle_extent_node(rid);
            }
            return None;
        }

        if cand == e.start && cand_end == e.end {
            // Exact match: unlink `pick`.
            if e.prev != EXTENT_NONE {
                self.extents[usize::from(e.prev - 1)].next = e.next;
            } else {
                self.regions[slot].free_head = e.next;
            }
            if e.next != EXTENT_NONE {
                self.extents[usize::from(e.next - 1)].prev = e.prev;
            } else {
                self.regions[slot].free_tail = e.prev;
            }
            self.recycle_extent_node(pick);
            self.regions[slot].free_extent_count =
                self.regions[slot].free_extent_count.saturating_sub(1);
        } else if cand == e.start {
            // Prefix carve in place.
            self.extents[idx].start = cand_end;
        } else if cand_end == e.end {
            // Suffix carve in place.
            self.extents[idx].end = cand;
        } else if let Some(right_id) = split_right {
            // Middle split: `[e.start, cand)` stays in `pick`, `[cand_end, e.end)` goes into
            // `right_id` right after it, with the same tag.
            let old_next = e.next;
            self.extents[idx].end = cand;
            self.extents[idx].next = right_id;
            self.extents[usize::from(right_id - 1)] = GspFbFreeExtent {
                start: cand_end,
                end: e.end,
                tag: e.tag,
                prev: pick,
                next: old_next,
                gpu_slot: slot as u8,
                in_use: true,
                _pad: 0,
            };
            if old_next != EXTENT_NONE {
                self.extents[usize::from(old_next - 1)].prev = right_id;
            } else {
                self.regions[slot].free_tail = right_id;
            }
            self.regions[slot].free_extent_count =
                self.regions[slot].free_extent_count.saturating_add(1);
        }

        self.regions[slot].free_bytes = self.regions[slot].free_bytes.saturating_sub(size);
        self.class_sub(slot, e.tag, size);
        self.regions[slot].allocated_bytes =
            self.regions[slot].allocated_bytes.saturating_add(size);
        self.regions[slot].alloc_count = self.regions[slot].alloc_count.saturating_add(1);
        if cand_end > self.regions[slot].touched_end {
            self.regions[slot].touched_end = cand_end;
        }
        Some((cand, e.tag))
    }

    /// Seeds the CPU-RM `0x40` allocator for `gpu_id` with 100% of the GSP-reported usable FB
    /// region `[usable_base, usable_limit]` (inclusive), starting no earlier than 2 MiB so offset
    /// 0 is never handed out. The seeded span is [`FB_TAG_FOREIGN`]: nothing at load or session
    /// start proves the FB is zero (an earlier session or driver may have left data), so every
    /// first use by an owner is scrubbed. A seed (or a growth) sets the region's kick bit.
    #[inline(never)]
    pub fn seed_gpu(&mut self, gpu_id: u32, usable_base: u64, usable_limit: u64) -> bool {
        if gpu_id == 0 || usable_limit <= usable_base {
            return false;
        }
        let raw_start = usable_base.max(FB_ALIGN_2M);
        let Some(start) = Self::align_up(raw_start, FB_ALIGN_2M) else {
            return false;
        };
        let raw_end = usable_limit.saturating_add(1);
        let aligned_2m_end = raw_end & !(FB_ALIGN_2M - 1);
        let end = if aligned_2m_end > start {
            aligned_2m_end
        } else {
            raw_end & !(FB_ALIGN_4K - 1)
        };
        if end <= start {
            return false;
        }

        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            if self.regions[i].gpu_id == gpu_id {
                if self.regions[i].alloc_count == 0 {
                    self.recycle_region_extents(i);
                    self.regions[i].start = start;
                    self.regions[i].end = end;
                    self.regions[i].allocated_bytes = 0;
                    self.regions[i].touched_end = start;
                    return self.insert_seeded_span_with_peer_quarantine(i, gpu_id, start, end);
                }
                if self.regions[i].start == start && self.regions[i].end == end {
                    return true;
                }
                if self.regions[i].start == start && end > self.regions[i].end {
                    let old_end = self.regions[i].end;
                    self.regions[i].end = end;
                    return self.insert_seeded_span_with_peer_quarantine(i, gpu_id, old_end, end);
                }
                return false;
            }
            if self.regions[i].gpu_id == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        let Some(slot) = free_slot else {
            return false;
        };
        self.regions[slot] = GspFbRegion {
            gpu_id,
            start,
            end,
            touched_end: start,
            ..GspFbRegion::EMPTY
        };
        if !self.insert_seeded_span_with_peer_quarantine(slot, gpu_id, start, end) {
            self.regions[slot] = GspFbRegion::EMPTY;
            self.kick_mask &= !(1u32 << slot);
            return false;
        }
        true
    }

    pub fn region(&self, gpu_id: u32) -> Option<(u64, u64)> {
        let slot = self.find_region_slot(gpu_id)?;
        Some((self.regions[slot].start, self.regions[slot].end))
    }

    /// Configures the CPU-reachable BAR1 upper bound for `gpu_id` (`0` = unset / full coverage).
    /// When `bar1_limit != 0 && bar1_limit < region.end` (such as 64 GiB BAR1 on an 80 GiB GPU),
    /// unbounded `User` allocations pack top-down from `region.end` with `>BAR1` scrub-boundary
    /// tiers while BAR1-constrained allocations (`alloc_v2_below`) carve bottom-up below `bar1_limit`.
    /// When `bar1_limit == 0 || region.end <= bar1_limit`, placement is unchanged from the default.
    pub fn set_bar1_limit(&mut self, gpu_id: u32, bar1_limit: u64) -> bool {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return false;
        };
        self.regions[slot].bar1_limit = bar1_limit;
        true
    }

    /// Configured CPU-reachable BAR1 upper bound for `gpu_id` (`0` when unset).
    pub fn bar1_limit(&self, gpu_id: u32) -> u64 {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].bar1_limit)
    }

    /// Allocates a contiguous aligned range `[offset, offset + size)` for `gpu_id` on behalf of
    /// `owner` (a `Caller::owner`, or [`FB_TAG_FOREIGN`] for kernel-internal buffers) with the
    /// v1 placement rule: inside each alignment tier, extents tagged with the owner first
    /// (FOREIGN ones for kernel callers), then CLEAN memory, then anything else. Returns
    /// `(offset, size, src_tag)`: `src_tag` is the tag of the memory handed out, and the caller
    /// must scrub the range before anyone can read it unless `src_tag` is `owner` (with the
    /// opt-in) or [`FB_TAG_CLEAN`] (see [`fb_handout_needs_scrub`]). The new allocation is
    /// tagged `owner`. Kept for callers not converted to [`Self::alloc_v2`] and for tests.
    ///
    /// Preserves bottom-up contiguous aligned placement (the alignment tiers stay outermost,
    /// so alignment never gets worse to avoid a scrub):
    /// - `size >= 512 MiB`: tries 512 MiB alignment first (unlocking GA100 `PDE1` HUGE pages),
    ///   falling back to 2 MiB (then 64 KiB) when VRAM capacity or fragmentation prevents 512 MiB alignment.
    /// - `2 MiB <= size < 512 MiB`: tries 2 MiB alignment first (preserving contiguous conflict-free
    ///   HBM2e placement), falling back to 64 KiB only on fragmentation.
    /// - `size < 2 MiB`: tries 64 KiB alignment first (unlocking `PDE0` BIG pages), falling back
    ///   to 4 KiB only on fragmentation.
    ///
    /// When no tier can carve the request because free extents of different tags sit next to
    /// each other, the run the unmerged allocator would have used is merged (lossy, see
    /// [`tag_join`]): the lowest touching run that holds it at the strongest tier any run
    /// can serve ([`Self::merge_fitting_run`]), and the tiers run once more; when the
    /// free-extent node pool is exhausted, every region is compacted ([`Self::compact_join`])
    /// instead. Special extents are never carved and never part of a merge (I1), and
    /// QUARANTINE bytes do not count as allocatable.
    #[inline(never)]
    pub fn alloc(
        &mut self,
        gpu_id: u32,
        raw_size: u64,
        req_align: u64,
        owner: u64,
    ) -> Option<(u64, u64, u64)> {
        self.alloc_with(gpu_id, raw_size, req_align, owner, None, None)
            .ok()
    }

    /// [`Self::alloc`] with the placement of allocation class `class` inside each alignment
    /// tier (the tiers stay outermost):
    /// - [`FbAllocClass::User`] and [`FbAllocClass::KernelZeroed`]: the owner's own freed
    ///   bytes first (only with `owner_reuse`, never for owner FOREIGN), then CLEAN, then DIRTY;
    /// - [`FbAllocClass::KernelSelfZeroing`]: DIRTY first, then CLEAN;
    /// - [`FbAllocClass::KernelSelfZeroingTopDown`]: the highest fit, whatever its tag.
    ///
    /// `Ready { base, size, src }`: carved, and the caller zeroes it unless `src` says it need
    /// not ([`fb_handout_needs_scrub`]). `NoFit { scrub_inflight }`: nothing fits even after the
    /// lossy merge; `scrub_inflight` when SCRUB extents exist (waiting for the background
    /// rounds and retrying may succeed). A request larger than the free bytes minus QUARANTINE
    /// is `NoFit { scrub_inflight: false }` at once.
    #[inline(never)]
    pub fn alloc_v2(
        &mut self,
        gpu_id: u32,
        raw_size: u64,
        req_align: u64,
        owner: u64,
        class: FbAllocClass,
    ) -> FbPick {
        match self.alloc_with(gpu_id, raw_size, req_align, owner, Some(class), None) {
            Ok((base, size, src)) => FbPick::Ready { base, size, src },
            Err(scrub_inflight) => FbPick::NoFit { scrub_inflight },
        }
    }

    /// [`Self::alloc_v2`] constrained strictly below `max_end` (`base + size <= max_end`).
    /// Used for CPU-BAR1-mapped kernel/channel/PT/USERD allocations on GPUs where total VRAM
    /// exceeds the physical BAR1 aperture (e.g. 80 GiB VRAM with 64 GiB BAR1).
    #[inline(never)]
    pub fn alloc_v2_below(
        &mut self,
        gpu_id: u32,
        raw_size: u64,
        req_align: u64,
        owner: u64,
        class: FbAllocClass,
        max_end: u64,
    ) -> FbPick {
        match self.alloc_with(
            gpu_id,
            raw_size,
            req_align,
            owner,
            Some(class),
            Some(max_end),
        ) {
            Ok((base, size, src)) => FbPick::Ready { base, size, src },
            Err(scrub_inflight) => FbPick::NoFit { scrub_inflight },
        }
    }

    /// Two-tier BAR1-aware `User` allocation matching the kernel `0x2b`/`0x40` policy:
    /// - When `bar1_limit == 0` or `region.end <= bar1_limit` (full-VRAM BAR1): identical to
    ///   `alloc_v2(..., FbAllocClass::User)`.
    /// - When `region.end > bar1_limit`:
    ///   - `HardBar1`: strictly below `bar1_limit` (never spills `>= bar1_limit`).
    ///   - `PreferBar1`: tries `< bar1_limit` first, spilling unbounded only if `< bar1_limit`
    ///     cannot satisfy the request (propagating `NoFit { scrub_inflight: true }` if in-flight
    ///     scrubs could still make room).
    ///   - `GpuOnly`: unbounded allocation (packs top-down from region end).
    #[inline(never)]
    pub fn alloc_v2_user(
        &mut self,
        gpu_id: u32,
        raw_size: u64,
        req_align: u64,
        owner: u64,
        placement: UserBar1Placement,
    ) -> FbPick {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return FbPick::NoFit {
                scrub_inflight: false,
            };
        };
        let r = self.regions[slot];
        if r.bar1_limit == 0 || r.end <= r.bar1_limit {
            return self.alloc_v2(gpu_id, raw_size, req_align, owner, FbAllocClass::User);
        }
        match placement {
            UserBar1Placement::HardBar1 => {
                self.alloc_v2_below(gpu_id, raw_size, req_align, owner, FbAllocClass::User, r.bar1_limit)
            }
            UserBar1Placement::PreferBar1 => {
                let first = self.alloc_v2_below(
                    gpu_id,
                    raw_size,
                    req_align,
                    owner,
                    FbAllocClass::User,
                    r.bar1_limit,
                );
                match first {
                    FbPick::Ready { .. } => first,
                    FbPick::NoFit { scrub_inflight: inflight_below } => {
                        match self.alloc_v2(gpu_id, raw_size, req_align, owner, FbAllocClass::User) {
                            FbPick::Ready { base, size, src } => FbPick::Ready { base, size, src },
                            FbPick::NoFit { scrub_inflight: inflight_any } => FbPick::NoFit {
                                scrub_inflight: inflight_below || inflight_any,
                            },
                        }
                    }
                }
            }
            UserBar1Placement::PreferBar1Reserve => {
                let aligned = Self::align_up(raw_size, FB_ALIGN_4K).unwrap_or(u64::MAX);
                let free_below = self.free_bytes_below(slot, r.bar1_limit);
                let need_below = aligned.saturating_add(FB_BAR1_P2P_RESERVE_BYTES);
                let first = if free_below >= need_below {
                    self.alloc_v2_below(
                        gpu_id,
                        raw_size,
                        req_align,
                        owner,
                        FbAllocClass::User,
                        r.bar1_limit,
                    )
                } else {
                    FbPick::NoFit {
                        scrub_inflight: false,
                    }
                };
                match first {
                    FbPick::Ready { .. } => first,
                    FbPick::NoFit {
                        scrub_inflight: inflight_below,
                    } => match self.alloc_v2(gpu_id, raw_size, req_align, owner, FbAllocClass::User)
                    {
                        FbPick::Ready { base, size, src } => FbPick::Ready { base, size, src },
                        FbPick::NoFit {
                            scrub_inflight: inflight_any,
                        } => FbPick::NoFit {
                            scrub_inflight: inflight_below || inflight_any,
                        },
                    },
                }
            }
            UserBar1Placement::GpuOnly => {
                self.alloc_v2(gpu_id, raw_size, req_align, owner, FbAllocClass::User)
            }
        }
    }

    /// Free (non-quarantined) bytes strictly below `limit` for `gpu_id` (`0` if unseeded).
    pub fn free_bytes_below_gpu(&self, gpu_id: u32, limit: u64) -> u64 {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return 0;
        };
        self.free_bytes_below(slot, limit)
    }

    /// Free (non-quarantined) bytes strictly below `limit` in region `slot`.
    fn free_bytes_below(&self, slot: usize, limit: u64) -> u64 {
        let mut total = 0u64;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let e = &self.extents[usize::from(cur - 1)];
            if e.start >= limit {
                break;
            }
            if !fb_tag_is_quarantine(e.tag) {
                let hi = e.end.min(limit);
                total = total.saturating_add(hi.saturating_sub(e.start));
            }
            cur = e.next;
        }
        total
    }

    fn owner_has_full_peer_quarantine(&self, owner_gpu: u32) -> bool {
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            if self.peer_quar_overflow[i].1 == owner_gpu && owner_gpu != 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    fn peer_quarantine_covers(&self, owner_gpu: u32, start: u64, end: u64) -> bool {
        if self.owner_has_full_peer_quarantine(owner_gpu) {
            return true;
        }
        let mut i = 0usize;
        while i < MAX_PEER_QUARANTINE_SPANS {
            let sp = self.peer_quar[i];
            if sp.owner_gpu == owner_gpu && sp.start < end && sp.end > start {
                return true;
            }
            i += 1;
        }
        false
    }

    #[inline(never)]
    fn insert_seeded_span_with_peer_quarantine(
        &mut self,
        slot: usize,
        gpu_id: u32,
        span_start: u64,
        span_end: u64,
    ) -> bool {
        if span_end <= span_start {
            return true;
        }
        if self.owner_has_full_peer_quarantine(gpu_id) {
            return self.insert_free_extent(slot, span_start, span_end, FB_TAG_PEER_QUARANTINE);
        }
        let mut cur = span_start;
        while cur < span_end {
            let mut next_q_start = span_end;
            let mut next_q_end = span_end;
            let mut i = 0usize;
            while i < MAX_PEER_QUARANTINE_SPANS {
                let sp = self.peer_quar[i];
                if sp.owner_gpu == gpu_id && sp.end > cur && sp.start < span_end {
                    let qs = sp.start.max(cur);
                    let qe = sp.end.min(span_end);
                    if qs < next_q_start || (qs == next_q_start && qe > next_q_end) {
                        next_q_start = qs;
                        next_q_end = qe;
                    }
                }
                i += 1;
            }
            if next_q_start == span_end {
                return self.insert_free_extent(slot, cur, span_end, FB_TAG_FOREIGN);
            }
            loop {
                let mut grew = false;
                let mut j = 0usize;
                while j < MAX_PEER_QUARANTINE_SPANS {
                    let sp = self.peer_quar[j];
                    if sp.owner_gpu == gpu_id
                        && sp.end > next_q_end
                        && sp.start <= next_q_end
                    {
                        next_q_end = sp.end.min(span_end);
                        grew = true;
                    }
                    j += 1;
                }
                if !grew {
                    break;
                }
            }
            if next_q_start > cur {
                if !self.insert_free_extent(slot, cur, next_q_start, FB_TAG_FOREIGN) {
                    return false;
                }
            }
            if !self.insert_free_extent(slot, next_q_start, next_q_end, FB_TAG_PEER_QUARANTINE) {
                return false;
            }
            cur = next_q_end;
        }
        true
    }

    #[inline(never)]
    pub fn record_peer_quarantine(
        &mut self,
        accessor_gpu: u32,
        owner_gpu: u32,
        base: u64,
        size: u64,
    ) {
        if accessor_gpu == 0 || owner_gpu == 0 {
            return;
        }
        let resolved_size = if size > 0 {
            Self::align_up(size, FB_ALIGN_4K).unwrap_or(FB_ALIGN_4K)
        } else if let Some(idx) = self.find_alloc_slot(owner_gpu, base) {
            self.allocs[idx].size
        } else {
            FB_ALIGN_4K
        };
        let start = base & !(FB_ALIGN_4K - 1);
        let end = start.saturating_add(resolved_size);
        if end <= start {
            return;
        }
        let mut free_idx: Option<usize> = None;
        let mut same_pair_idx: Option<usize> = None;
        let mut i = 0usize;
        while i < MAX_PEER_QUARANTINE_SPANS {
            let sp = self.peer_quar[i];
            if sp.owner_gpu == 0 {
                if free_idx.is_none() {
                    free_idx = Some(i);
                }
            } else if sp.accessor_gpu == accessor_gpu && sp.owner_gpu == owner_gpu {
                if same_pair_idx.is_none() {
                    same_pair_idx = Some(i);
                }
                if sp.start <= end && sp.end >= start {
                    self.peer_quar[i].start = sp.start.min(start);
                    self.peer_quar[i].end = sp.end.max(end);
                    return;
                }
            }
            i += 1;
        }
        if let Some(idx) = free_idx {
            self.peer_quar[idx] = PeerQuarantineSpan {
                accessor_gpu,
                owner_gpu,
                start,
                end,
            };
        } else if let Some(idx) = same_pair_idx {
            self.peer_quar[idx].start = self.peer_quar[idx].start.min(start);
            self.peer_quar[idx].end = self.peer_quar[idx].end.max(end);
        } else {
            let mut k = 0usize;
            while k < MAX_CLIENT_GPUS {
                if self.peer_quar_overflow[k] == (accessor_gpu, owner_gpu) {
                    return;
                }
                if self.peer_quar_overflow[k].1 == 0 {
                    self.peer_quar_overflow[k] = (accessor_gpu, owner_gpu);
                    return;
                }
                k += 1;
            }
        }
    }

    #[inline(never)]
    pub fn clear_peer_quarantine_for_accessor(&mut self, accessor_gpu: u32) -> usize {
        if accessor_gpu == 0 {
            return 0;
        }
        let mut cleared = 0usize;
        let mut i = 0usize;
        while i < MAX_PEER_QUARANTINE_SPANS {
            if self.peer_quar[i].accessor_gpu == accessor_gpu {
                self.peer_quar[i] = PeerQuarantineSpan::EMPTY;
                cleared += 1;
            }
            i += 1;
        }
        let mut k = 0usize;
        while k < MAX_CLIENT_GPUS {
            if self.peer_quar_overflow[k].0 == accessor_gpu {
                self.peer_quar_overflow[k] = (0, 0);
                cleared += 1;
            }
            k += 1;
        }
        if cleared == 0 {
            return 0;
        }
        let mut slot = 0usize;
        while slot < MAX_CLIENT_GPUS {
            let owner_gpu = self.regions[slot].gpu_id;
            if owner_gpu != 0 && self.regions[slot].quar_bytes != 0 {
                let mut released_any = false;
                let mut cur = self.regions[slot].free_head;
                while cur != EXTENT_NONE {
                    let idx = usize::from(cur - 1);
                    let e = self.extents[idx];
                    if e.tag == FB_TAG_PEER_QUARANTINE
                        && !self.peer_quarantine_covers(owner_gpu, e.start, e.end)
                    {
                        self.retag_extent(slot, cur, FB_TAG_FOREIGN);
                        released_any = true;
                    }
                    cur = e.next;
                }
                if released_any {
                    self.merge_adjacent(slot, true);
                }
            }
            slot += 1;
        }
        cleared
    }

    /// Body of [`Self::alloc`] (`class` `None`: the v1 owner-first placement),
    /// [`Self::alloc_v2`], and [`Self::alloc_v2_below`]. `Ok((offset, size, src_tag))`, or
    /// `Err(scrub_inflight)`.
    #[inline(never)]
    fn alloc_with(
        &mut self,
        gpu_id: u32,
        raw_size: u64,
        req_align: u64,
        owner: u64,
        class: Option<FbAllocClass>,
        max_end: Option<u64>,
    ) -> Result<(u64, u64, u64), bool> {
        if raw_size == 0 || (self.total_allocs as usize) >= MAX_GSP_FB_ALLOCS {
            return Err(false);
        }
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return Err(false);
        };
        let Some(size) = Self::align_up(raw_size, FB_ALIGN_4K) else {
            return Err(false);
        };
        // QUARANTINE counts as used; SCRUB stays free (it becomes CLEAN), so a drain cannot
        // help a request larger than this.
        let r = &self.regions[slot];
        if size > r.free_bytes.saturating_sub(r.quar_bytes) {
            return Err(false);
        }
        if let Some(lim) = max_end {
            if lim <= r.start || size > lim.saturating_sub(r.start) {
                return Err(false);
            }
        }
        let exceeds_bar1 = r.bar1_limit != 0 && r.end > r.bar1_limit;
        let user_top_down =
            exceeds_bar1 && max_end.is_none() && matches!(class, Some(FbAllocClass::User));
        let min_req = if req_align.is_power_of_two() && req_align > FB_ALIGN_4K {
            req_align
        } else {
            FB_ALIGN_4K
        };
        // A tag of 0 means "known zero", and special tags mean scrub states: never let an
        // owner value produce either.
        let owner = if owner == FB_TAG_CLEAN || fb_tag_is_special(owner) {
            FB_TAG_FOREIGN
        } else {
            owner
        };
        let pref = match class {
            None => CarvePref::Owner(owner),
            Some(FbAllocClass::KernelSelfZeroing) => CarvePref::DirtyFirst,
            Some(FbAllocClass::KernelSelfZeroingTopDown) => CarvePref::TopDown,
            Some(FbAllocClass::User) | Some(FbAllocClass::KernelZeroed) => {
                CarvePref::CleanFirst(if self.owner_reuse && owner != FB_TAG_FOREIGN {
                    owner
                } else {
                    FB_TAG_CLEAN
                })
            }
        };
        // Gate 256M/128M scrub-boundary alignment tiers strictly to >BAR1 regions (T2/T7) so
        // full-BAR1 GPUs keep identical placement and unload walks.
        let (tiers, n_tiers) = Self::tier_aligns_for(size, min_req, exceeds_bar1);
        if let Some((cand, src_tag)) = self.alloc_tiers(
            slot,
            gpu_id,
            size,
            &tiers[..n_tiers],
            owner,
            pref,
            max_end,
            user_top_down,
        ) {
            return Ok((cand, size, src_tag));
        }
        let merged = if self.extent_pool_exhausted() {
            self.compact_join()
        } else {
            self.merge_fitting_run_bounded(slot, size, &tiers[..n_tiers], max_end, user_top_down)
        };
        if merged != 0 {
            if let Some((cand, src_tag)) = self.alloc_tiers(
                slot,
                gpu_id,
                size,
                &tiers[..n_tiers],
                owner,
                pref,
                max_end,
                user_top_down,
            ) {
                return Ok((cand, size, src_tag));
            }
        }
        Err(self.regions[slot].scrub_bytes != 0)
    }

    /// Standard 3-tier alignments for full-BAR1 regions (`512 MiB / 2 MiB / 64 KiB / 4 KiB`),
    /// strongest first (the last one is the weakest any carve may use).
    #[inline]
    fn tier_aligns(size: u64, min_req: u64) -> ([u64; 3], usize) {
        let mut tiers = [0u64; 3];
        let mut n = 0usize;
        if size >= FB_ALIGN_512M {
            tiers[n] = min_req.max(FB_ALIGN_512M);
            n += 1;
            if min_req <= FB_ALIGN_2M {
                tiers[n] = min_req.max(FB_ALIGN_2M);
                n += 1;
            }
            if min_req <= FB_ALIGN_64K {
                tiers[n] = min_req.max(FB_ALIGN_64K);
                n += 1;
            }
        } else if size >= FB_ALIGN_2M {
            tiers[n] = min_req.max(FB_ALIGN_2M);
            n += 1;
            if min_req <= FB_ALIGN_64K {
                tiers[n] = min_req.max(FB_ALIGN_64K);
                n += 1;
            }
        } else {
            tiers[n] = min_req.max(FB_ALIGN_64K);
            n += 1;
            if min_req == FB_ALIGN_4K {
                tiers[n] = FB_ALIGN_4K;
                n += 1;
            }
        }
        (tiers, n)
    }

    /// Alignment tiers for a `size`-byte request with minimum alignment `min_req`.
    ///
    /// When `scrub_tiers` is `false` (all full-BAR1 regions), returns the exact standard 3-tier
    /// sequence from [`Self::tier_aligns`]. When `scrub_tiers` is `true` (`>BAR1` regions),
    /// inserts `256 MiB` / `128 MiB` scrub-boundary tiers for exact `256 MiB` / `128 MiB`
    /// multiples of `size >= 256 MiB` whenever `min_req <= tier`, plus a `min_req.max(2 MiB)`
    /// fallback whenever weaker than the previous tier, so large allocations pack cleanly on
    /// `128 MiB` background CE scrub boundaries without stranding odd `128 MiB` holes.
    #[inline]
    fn tier_aligns_for(size: u64, min_req: u64, scrub_tiers: bool) -> ([u64; 5], usize) {
        if !scrub_tiers {
            let (base, n) = Self::tier_aligns(size, min_req);
            return ([base[0], base[1], base[2], 0, 0], n);
        }
        let mut tiers = [0u64; 5];
        let mut n = 0usize;
        if size >= FB_ALIGN_512M {
            tiers[n] = min_req.max(FB_ALIGN_512M);
            n += 1;
            if min_req <= FB_ALIGN_256M && (size & (FB_ALIGN_256M - 1)) == 0 {
                tiers[n] = FB_ALIGN_256M;
                n += 1;
            }
            if min_req <= FB_ALIGN_128M && (size & (FB_ALIGN_128M - 1)) == 0 {
                tiers[n] = FB_ALIGN_128M;
                n += 1;
            }
            let base_tier = min_req.max(FB_ALIGN_2M);
            if tiers[n - 1] > base_tier {
                tiers[n] = base_tier;
                n += 1;
            }
            if min_req <= FB_ALIGN_64K {
                tiers[n] = min_req.max(FB_ALIGN_64K);
                n += 1;
            }
        } else if size >= FB_ALIGN_256M {
            if min_req <= FB_ALIGN_256M && (size & (FB_ALIGN_256M - 1)) == 0 {
                tiers[n] = FB_ALIGN_256M;
                n += 1;
            }
            if min_req <= FB_ALIGN_128M && (size & (FB_ALIGN_128M - 1)) == 0 {
                tiers[n] = FB_ALIGN_128M;
                n += 1;
            }
            let base_tier = min_req.max(FB_ALIGN_2M);
            if n == 0 || tiers[n - 1] > base_tier {
                tiers[n] = base_tier;
                n += 1;
            }
            if min_req <= FB_ALIGN_64K {
                tiers[n] = min_req.max(FB_ALIGN_64K);
                n += 1;
            }
        } else {
            let (base, bn) = Self::tier_aligns(size, min_req);
            return ([base[0], base[1], base[2], 0, 0], bn);
        }
        (tiers, n)
    }

    /// The alignment tiers of [`Self::alloc`] and [`Self::alloc_v2`], outermost (alignment
    /// never gets worse to avoid a scrub), each carving with preference `pref`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn alloc_tiers(
        &mut self,
        slot: usize,
        gpu_id: u32,
        size: u64,
        tiers: &[u64],
        owner: u64,
        pref: CarvePref,
        max_end: Option<u64>,
        user_top_down: bool,
    ) -> Option<(u64, u64)> {
        let mut i = 0usize;
        while i < tiers.len() {
            if let Some(hit) = self.try_carve(
                slot,
                gpu_id,
                size,
                tiers[i],
                owner,
                pref,
                max_end,
                user_top_down,
            ) {
                return Some(hit);
            }
            i += 1;
        }
        None
    }

    /// Total bytes currently allocated (including deferred-free pinned extents) for `gpu_id`.
    pub fn allocated_bytes(&self, gpu_id: u32) -> u64 {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].allocated_bytes)
    }

    /// Total bytes of `gpu_id`'s free list, every class included (CLEAN, DIRTY, SCRUB and
    /// QUARANTINE; [`Self::class_bytes`] splits them). Memory reported free to clients is this
    /// minus the QUARANTINE bytes, which count as used.
    pub fn free_bytes(&self, gpu_id: u32) -> u64 {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].free_bytes)
    }

    /// Free bytes of `gpu_id` by content class (all zero when it has no region).
    pub fn class_bytes(&self, gpu_id: u32) -> FbClassBytes {
        let Some(s) = self.find_region_slot(gpu_id) else {
            return FbClassBytes::default();
        };
        let r = &self.regions[s];
        FbClassBytes {
            clean: r
                .free_bytes
                .saturating_sub(r.dirty_bytes)
                .saturating_sub(r.scrub_bytes)
                .saturating_sub(r.quar_bytes),
            dirty: r.dirty_bytes,
            scrub: r.scrub_bytes,
            quar: r.quar_bytes,
        }
    }

    /// Region slots that gained DIRTY bytes (a free, a seed, a lossy merge, a scrub that came
    /// back FOREIGN, a retired owner) since the last call, one bit per slot
    /// ([`Self::region_gpu_at`] names the GPU); clears them.
    pub fn take_kick_mask(&mut self) -> u32 {
        let mask = self.kick_mask;
        self.kick_mask = 0;
        mask
    }

    /// GPU of region slot `slot` (a bit of [`Self::take_kick_mask`]), 0 when the slot is empty.
    pub fn region_gpu_at(&self, slot: usize) -> u32 {
        if slot < MAX_CLIENT_GPUS {
            self.regions[slot].gpu_id
        } else {
            0
        }
    }

    /// Total managed span bytes `[start, end)` seeded for `gpu_id`.
    pub fn total_bytes(&self, gpu_id: u32) -> u64 {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].end.saturating_sub(self.regions[s].start))
    }

    /// Number of active live allocations currently tracked for `gpu_id`.
    pub fn alloc_count(&self, gpu_id: u32) -> usize {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].alloc_count as usize)
    }

    /// Number of coalesced disjoint free extents currently tracked for `gpu_id`.
    pub fn free_extent_count(&self, gpu_id: u32) -> usize {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].free_extent_count as usize)
    }

    /// Frees the live allocation at `(gpu_id, base)` (whatever its pins) with the fold rule
    /// ([`Self::release_entry_vram`]). Returns `false` when no such allocation exists.
    #[inline(never)]
    pub fn free(&mut self, gpu_id: u32, base: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        let entry = self.remove_alloc_slot(idx);
        self.release_entry_vram(entry);
        true
    }

    /// [`Self::free`] with the free extent tagged `tag` instead of the allocation's own tag:
    /// CLEAN for a range known to be zero (it came CLEAN, or it was just zeroed and nothing
    /// reached it, as at the rollback of a failed GSP-RM registration), QUARANTINE for one a
    /// writer may still reach. `tag` goes through the fold rule ([`Self::fold_free_tag`]), so
    /// an owner's tag is kept only with `owner_reuse`. Returns `false` when no such allocation
    /// exists.
    #[inline(never)]
    pub fn free_with_tag(&mut self, gpu_id: u32, base: u64, tag: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        let entry = self.remove_alloc_slot(idx);
        let tag = self.fold_free_tag(tag);
        self.release_entry_as(entry, tag);
        true
    }

    /// A live allocation of `gpu_id` at `base` that a writer may still reach (a copy-engine
    /// scrub whose channel free GSP-RM did not confirm) becomes a QUARANTINE free extent of
    /// session generation `gen`: counted as used, never carved in this session, zeroed by the
    /// unload walk, and its hash slot is freed. Refused (`false`, nothing changed) when no such
    /// allocation exists or it is pinned.
    #[inline(never)]
    pub fn quarantine_alloc(&mut self, gpu_id: u32, base: u64, gen: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        if self.allocs[idx].pin_count() != 0 {
            return false;
        }
        let entry = self.remove_alloc_slot(idx);
        self.release_entry_as(entry, fb_tag_quarantine(gen));
        true
    }

    /// Claims FOREIGN free memory of `gpu_id` for background scrub round `ticket` of lane
    /// `lane`: walks the free list bottom up and retags whole FOREIGN extents in place
    /// ([`fb_tag_scrub`]), or splits off a 4 KiB-aligned prefix of one, until `budget` bytes,
    /// `max_ranges` ranges (at most 8) or the region's [`FB_MAX_SCRUB_EXTENTS`] live SCRUB
    /// extents are reached. Extents tagged with an owner (only with `owner_reuse`) stay with
    /// their owner. A split needs a node: when the pool is exhausted, [`Self::compact_join`]
    /// runs and the walk restarts once; if that finds none either, the claim stops. Free bytes
    /// do not change (SCRUB counts as free). Raises the region's touched end to the end of what
    /// was claimed, so the unload walk covers a claim that comes back FOREIGN or QUARANTINE.
    /// Writes `(base, len)` of each claimed range into `out`, lowest first, and returns how
    /// many.
    #[inline(never)]
    pub fn claim_for_scrub(
        &mut self,
        gpu_id: u32,
        lane: u8,
        ticket: u64,
        budget: u64,
        max_ranges: usize,
        out: &mut [(u64, u64); 8],
    ) -> usize {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return 0;
        };
        let tag = fb_tag_scrub(lane, ticket);
        let max = if max_ranges < out.len() {
            max_ranges
        } else {
            out.len()
        };
        let mut left = budget & !(FB_ALIGN_4K - 1);
        let mut n = 0usize;
        let mut claimed_end = 0u64;
        let mut compacted = false;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE
            && n < max
            && left != 0
            && self.regions[slot].scrub_extents < FB_MAX_SCRUB_EXTENTS
        {
            let idx = usize::from(cur - 1);
            let e = self.extents[idx];
            if e.tag != FB_TAG_FOREIGN {
                cur = e.next;
                continue;
            }
            let len = e.end - e.start;
            if len <= left {
                self.retag_extent(slot, cur, tag);
                out[n] = (e.start, len);
                n += 1;
                left -= len;
                claimed_end = e.end;
                cur = e.next;
                continue;
            }
            // Split: `[e.start, e.start + left)` goes into a new node right before `cur`.
            let Some(id) = self.alloc_extent_node() else {
                if compacted {
                    break;
                }
                compacted = true;
                self.compact_join();
                // The merges may have reshaped the list (never the SCRUB extents just
                // claimed, which only merge with their identical tag): walk it again.
                cur = self.regions[slot].free_head;
                continue;
            };
            let split = e.start + left;
            self.extents[usize::from(id - 1)] = GspFbFreeExtent {
                start: e.start,
                end: split,
                tag,
                prev: e.prev,
                next: cur,
                gpu_slot: slot as u8,
                in_use: true,
                _pad: 0,
            };
            if e.prev != EXTENT_NONE {
                self.extents[usize::from(e.prev - 1)].next = id;
            } else {
                self.regions[slot].free_head = id;
            }
            self.extents[idx].prev = id;
            self.extents[idx].start = split;
            self.regions[slot].free_extent_count =
                self.regions[slot].free_extent_count.saturating_add(1);
            self.class_sub(slot, FB_TAG_FOREIGN, left);
            self.class_add(slot, tag, left);
            self.count_special(slot, tag, true);
            out[n] = (e.start, left);
            n += 1;
            claimed_end = split;
            left = 0;
        }
        if claimed_end > self.regions[slot].touched_end {
            self.regions[slot].touched_end = claimed_end;
        }
        n
    }

    /// Resolves the background scrub rounds of `gpu_id`: one pass over its free list asks
    /// `fate(lane, ticket)` (the ticket's low 40 bits) for every SCRUB extent and retags it
    /// CLEAN, FOREIGN or QUARANTINE (`Pending` leaves it), then merges touching extents of equal
    /// tags (a completed scrub joins its CLEAN neighbours). Returns the number of extents
    /// retagged.
    #[inline(never)]
    pub fn complete_scrubs<F: FnMut(u8, u64) -> FbScrubFate>(
        &mut self,
        gpu_id: u32,
        mut fate: F,
    ) -> u32 {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return 0;
        };
        if self.regions[slot].scrub_extents == 0 {
            return 0;
        }
        let mut done = 0u32;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let e = self.extents[usize::from(cur - 1)];
            if let Some((lane, ticket)) = fb_tag_scrub_parts(e.tag) {
                let to = match fate(lane, ticket) {
                    FbScrubFate::Pending => None,
                    FbScrubFate::Clean => Some(FB_TAG_CLEAN),
                    FbScrubFate::Foreign => Some(FB_TAG_FOREIGN),
                    FbScrubFate::Quarantine(gen) => Some(fb_tag_quarantine(gen)),
                };
                if let Some(tag) = to {
                    self.retag_extent(slot, cur, tag);
                    done += 1;
                }
            }
            cur = e.next;
        }
        if done != 0 {
            self.merge_adjacent(slot, true);
        }
        done
    }

    /// Increments the external pin count (channel USERD, UVM external map, `dup_memory`) on
    /// `(gpu_id, base)` so VRAM cannot be reused while still referenced.
    pub fn pin(&mut self, gpu_id: u32, base: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        let pins = self.allocs[idx].pin_count();
        let new_pins = if pins < PIN_COUNT_MASK { pins + 1 } else { PIN_COUNT_MASK };
        self.allocs[idx].pin_flags = (self.allocs[idx].pin_flags & !PIN_COUNT_MASK) | new_pins;
        true
    }

    /// Returns `true` when `(gpu_id, base)` has at least one active external pin.
    pub fn is_pinned(&self, gpu_id: u32, base: u64) -> bool {
        self.find_alloc_slot(gpu_id, base)
            .is_some_and(|idx| self.allocs[idx].pin_count() > 0)
    }

    /// Drops the RM handle ownership of `(gpu_id, base)`. Frees immediately if no pins remain,
    /// otherwise marks `deferred_free` so the extent stays reserved until the last pin drops.
    #[inline(never)]
    pub fn release_or_defer(&mut self, gpu_id: u32, base: u64) -> FbRelease {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return FbRelease::NotFound;
        };
        if self.allocs[idx].pin_count() == 0 {
            let entry = self.remove_alloc_slot(idx);
            self.release_entry_vram(entry);
            return FbRelease::Free(entry.size);
        }
        self.allocs[idx].pin_flags |= DEFERRED_FREE_BIT;
        FbRelease::Deferred
    }

    /// Decrements the external pin count on `(gpu_id, base)`. When the last pin drops on a
    /// deferred-free extent, releases the slot and returns `FbUnpin::Release(size)`.
    #[inline(never)]
    pub fn unpin(&mut self, gpu_id: u32, base: u64) -> FbUnpin {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return FbUnpin::NotFound;
        };
        let pins = self.allocs[idx].pin_count().saturating_sub(1);
        let deferred = self.allocs[idx].is_deferred_free();
        self.allocs[idx].pin_flags = (self.allocs[idx].pin_flags & !PIN_COUNT_MASK) | pins;
        if pins == 0 && deferred {
            let entry = self.remove_alloc_slot(idx);
            self.release_entry_vram(entry);
            return FbUnpin::Release(entry.size);
        }
        FbUnpin::Held
    }

    /// Opt-in (`owner_reuse`) only: the file whose context address is `owner` is closing
    /// (`nv_rs_rmapi_close`, before the context is freed and its address can be handed to a
    /// later open): every free extent and every live allocation still tagged `owner` (deferred
    /// frees and allocations other handles keep alive) becomes [`FB_TAG_FOREIGN`], so no later
    /// owner, including one that reuses the address, can receive those bytes unscrubbed. A
    /// special tag never equals an owner, so specials are left alone. Returns the number
    /// retagged.
    #[inline(never)]
    pub fn retire_owner(&mut self, owner: u64) -> u32 {
        if owner == FB_TAG_CLEAN || owner == FB_TAG_FOREIGN || fb_tag_is_special(owner) {
            return 0;
        }
        let mut retagged = 0u32;
        let mut j = 0usize;
        while j < GSP_FB_ALLOC_BUCKETS {
            if self.allocs[j].gpu_id != 0 && self.allocs[j].tag == owner {
                self.allocs[j].tag = FB_TAG_FOREIGN;
                retagged = retagged.saturating_add(1);
            }
            j += 1;
        }
        let mut slot = 0usize;
        while slot < MAX_CLIENT_GPUS {
            if self.regions[slot].gpu_id != 0 {
                let mut hit = false;
                let mut cur = self.regions[slot].free_head;
                while cur != EXTENT_NONE {
                    let idx = usize::from(cur - 1);
                    if self.extents[idx].tag == owner {
                        self.extents[idx].tag = FB_TAG_FOREIGN;
                        retagged = retagged.saturating_add(1);
                        hit = true;
                    }
                    cur = self.extents[idx].next;
                }
                if hit {
                    // Both tags are DIRTY, so the class counters stay; FOREIGN memory is
                    // background-scrub work an owner's tag was not.
                    self.kick_mask |= 1u32 << slot;
                    // Restore "adjacent equal tags are merged" around the retagged extents.
                    self.merge_adjacent(slot, true);
                }
            }
            slot += 1;
        }
        retagged
    }

    /// A new GSP session starts on `gpu_id`'s region while it still holds allocations of an
    /// earlier one (no reseed). Every session tag of the free list becomes [`FB_TAG_FOREIGN`]
    /// (scrubbed before an owner gets it): CLEAN was zero in that session, but a GPU reset in
    /// between may have dropped zeros still held in the GPU L2 (I3); SCRUB rounds of that
    /// session never report again (its teardown reset the GSP core); and QUARANTINE was kept
    /// from a writer of that session only. Returns the number retagged.
    #[inline(never)]
    pub fn forget_session_tags(&mut self, gpu_id: u32) -> u32 {
        let Some(slot) = self.find_region_slot(gpu_id) else {
            return 0;
        };
        let mut retagged = 0u32;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let idx = usize::from(cur - 1);
            let tag = self.extents[idx].tag;
            if (tag == FB_TAG_CLEAN || fb_tag_is_special(tag)) && tag != FB_TAG_PEER_QUARANTINE {
                self.retag_extent(slot, cur, FB_TAG_FOREIGN);
                retagged = retagged.saturating_add(1);
            }
            cur = self.extents[idx].next;
        }
        if retagged != 0 {
            self.merge_adjacent(slot, true);
        }
        retagged
    }

    /// Opt-in (`owner_reuse`) only: `accessor` (an owner, or [`FB_TAG_FOREIGN`] for a device
    /// or kernel consumer) can now reach the live allocation at `(gpu_id, base)`: unless it
    /// already is the allocation's tag, the allocation becomes [`FB_TAG_FOREIGN`] and is
    /// scrubbed before its next reuse. A special tag (never an owner's) is left alone. Returns
    /// `false` when no such allocation exists.
    pub fn taint(&mut self, gpu_id: u32, base: u64, accessor: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        let tag = self.allocs[idx].tag;
        if tag != accessor && !fb_tag_is_special(tag) {
            self.allocs[idx].tag = FB_TAG_FOREIGN;
        }
        true
    }

    /// Sets the tag of the live allocation at `(gpu_id, base)`; `false` when none exists.
    pub fn set_tag(&mut self, gpu_id: u32, base: u64, tag: u64) -> bool {
        let Some(idx) = self.find_alloc_slot(gpu_id, base) else {
            return false;
        };
        self.allocs[idx].tag = tag;
        true
    }

    /// Tag of the live allocation at `(gpu_id, base)`.
    pub fn alloc_tag(&self, gpu_id: u32, base: u64) -> Option<u64> {
        self.find_alloc_slot(gpu_id, base)
            .map(|idx| self.allocs[idx].tag)
    }

    /// Tag of the free extent of `gpu_id` that contains FB offset `addr`.
    /// Current pin count on the live allocation at `(gpu_id, base)` (`0` when absent or unpinned).
    pub fn pin_count(&self, gpu_id: u32, base: u64) -> u32 {
        self.find_alloc_slot(gpu_id, base)
            .map_or(0, |idx| self.allocs[idx].pin_count())
    }

    pub fn free_tag_at(&self, gpu_id: u32, addr: u64) -> Option<u64> {
        let slot = self.find_region_slot(gpu_id)?;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let e = &self.extents[usize::from(cur - 1)];
            if addr >= e.start && addr < e.end {
                return Some(e.tag);
            }
            if e.start > addr {
                return None;
            }
            cur = e.next;
        }
        None
    }

    /// End of the highest allocation carved (or range claimed for a background scrub) for
    /// `gpu_id` since its region was seeded (the region start when nothing was): free memory at
    /// or above it was never handed out in this session. `0` when `gpu_id` has no region.
    pub fn touched_end(&self, gpu_id: u32) -> u64 {
        self.find_region_slot(gpu_id)
            .map_or(0, |s| self.regions[s].touched_end)
    }

    /// The lowest part of a free extent of `gpu_id` whose tag is not [`FB_TAG_CLEAN`] (FOREIGN,
    /// an owner's, SCRUB or QUARANTINE) that lies at or above `from` and below `hi`, clipped
    /// to `[from, hi)`. A cursor for the unload scrub: the caller keeps no borrow between
    /// calls, so the list may change in between.
    pub fn next_unclean_free(&self, gpu_id: u32, from: u64, hi: u64) -> Option<(u64, u64)> {
        let slot = self.find_region_slot(gpu_id)?;
        let mut cur = self.regions[slot].free_head;
        while cur != EXTENT_NONE {
            let e = &self.extents[usize::from(cur - 1)];
            if e.start >= hi {
                return None;
            }
            if e.end > from && e.tag != FB_TAG_CLEAN {
                let start = e.start.max(from);
                let end = e.end.min(hi);
                if start < end {
                    return Some((start, end));
                }
            }
            cur = e.next;
        }
        None
    }

    /// The first live allocation of `gpu_id` a user owner made (not a kernel-internal one)
    /// whose tag is not [`FB_TAG_CLEAN`], in hash bucket `from` or later, as
    /// `(next bucket, base, size)`. A cursor for the unload scrub, like
    /// [`Self::next_unclean_free`].
    pub fn next_user_alloc(&self, gpu_id: u32, from: usize) -> Option<(usize, u64, u64)> {
        if gpu_id == 0 {
            return None;
        }
        let mut j = from;
        while j < GSP_FB_ALLOC_BUCKETS {
            let e = &self.allocs[j];
            if e.gpu_id == gpu_id && !e.is_kernel_alloc() && e.tag != FB_TAG_CLEAN {
                return Some((j + 1, e.base, e.size));
            }
            j += 1;
        }
        None
    }

    /// Writes the ids of the GPUs that have a seeded region into `out`; returns their number.
    pub fn region_gpu_ids(&self, out: &mut [u32; MAX_CLIENT_GPUS]) -> usize {
        let mut n = 0usize;
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            if self.regions[i].gpu_id != 0 {
                out[n] = self.regions[i].gpu_id;
                n += 1;
            }
            i += 1;
        }
        n
    }

    #[inline(never)]
    pub fn purge_gpu(&mut self, gpu_id: u32) {
        if gpu_id == 0 {
            return;
        }
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            if self.regions[i].gpu_id == gpu_id {
                self.recycle_region_extents(i);
                self.regions[i] = GspFbRegion::EMPTY;
            }
            i += 1;
        }
        let mut j = 0usize;
        while j < GSP_FB_ALLOC_BUCKETS {
            if self.allocs[j].gpu_id == gpu_id {
                let _ = self.remove_alloc_slot(j);
            } else {
                j += 1;
            }
        }
    }

    #[inline(never)]
    pub fn clear_all(&mut self) {
        let mut i = 0usize;
        while i < MAX_CLIENT_GPUS {
            self.regions[i] = core::hint::black_box(GspFbRegion::EMPTY);
            i += 1;
        }
        let mut j = 0usize;
        while j < GSP_FB_ALLOC_BUCKETS {
            self.allocs[j] = core::hint::black_box(GspFbAllocEntry::EMPTY);
            j += 1;
        }
        let mut k = 0usize;
        while k < GSP_FB_MAX_FREE_EXTENTS {
            self.extents[k] = core::hint::black_box(GspFbFreeExtent::EMPTY);
            k += 1;
        }
        self.total_allocs = 0;
        self.free_node_head = EXTENT_NONE;
        self.next_fresh_node = 0;
        self.kick_mask = 0;
        let mut q = 0usize;
        while q < MAX_PEER_QUARANTINE_SPANS {
            self.peer_quar[q] = PeerQuarantineSpan::EMPTY;
            q += 1;
        }
        let mut o = 0usize;
        while o < MAX_CLIENT_GPUS {
            self.peer_quar_overflow[o] = (0, 0);
            o += 1;
        }
        // `owner_reuse` is a module-load setting, not state: it stays.
    }
}

impl Default for GspFbAllocator {
    fn default() -> Self {
        Self::new()
    }
}

/// `NV2080_CTRL_CMD_BUS_GET_PCI_INFO_V2` (`0x2080_183c`, 28 B, added in 615.71.09).
pub const CMD_BUS_GET_PCI_INFO_V2: u32 = 0x2080_183c;
/// `NV2080_CTRL_CMD_BUS_GET_INFO_V2` (`0x2080_1823`, 420 B).
pub const CMD_BUS_GET_INFO_V2: u32 = 0x2080_1823;
/// GA100 `NV_PCFG + NV_XVE_REV_ID` (`0x88000 + 0x08`).
pub const GA100_PCFG_REV_ID_REG: u32 = 0x0008_8008;
/// GA100 `NV_PCFG + NV_XVE_LINK_CAPABILITIES` (`0x88000 + 0x84`).
pub const GA100_PCFG_LINK_CAPS_REG: u32 = 0x0008_8084;
/// GA100 `NV_PCFG + NV_XVE_LINK_CONTROL_STATUS` (`0x88000 + 0x88`).
pub const GA100_PCFG_LINK_CTRL_STATUS_REG: u32 = 0x0008_8088;

/// Fills 28-byte `NV2080_CTRL_BUS_GET_PCI_INFO_V2_PARAMS` (`0x2080_183c`), matching
/// open-gpu-kernel-modules 615.71.09 `src/nvidia/src/kernel/gpu/bus/kern_bus_ctrl.c:212-235`.
#[inline(never)]
pub fn fill_pci_info_v2(
    params: &mut [u8],
    pci_device_id: u32,
    pci_subsystem_id: u32,
    pci_revision: u32,
    xve_rev_id: Option<u32>,
) -> bool {
    if params.len() < 28 {
        return false;
    }
    wr_u32(params, 0x00, pci_device_id);
    wr_u32(params, 0x04, pci_subsystem_id);
    wr_u32(params, 0x08, pci_revision);
    wr_u32(params, 0x0c, pci_device_id >> 16);
    let rev_word = xve_rev_id.filter(|&v| v != 0 && v != 0xffff_ffff);
    let (prog_if, sub_class, base_class) = match rev_word {
        Some(v) => ((v >> 8) & 0xff, (v >> 16) & 0xff, (v >> 24) & 0xff),
        None => (0x00, 0x02, 0x03), // 3D controller default
    };
    wr_u32(params, 0x10, prog_if);
    wr_u32(params, 0x14, sub_class);
    wr_u32(params, 0x18, base_class);
    true
}

/// Returns `true` when `NV2080_CTRL_BUS_GET_INFO_V2_PARAMS` (`0x2080_1823`) has a non-empty
/// list whose entries are all CPU-RM PCIe link capabilities / control-status indices
/// (`kern_bus_ctrl.c:354-395`).
pub fn bus_info_v2_all_pcie_link_local(params: &[u8]) -> bool {
    if params.len() < 12 {
        return false;
    }
    let count = rd_u32(params, 0) as usize;
    if count == 0 || count > 52 || params.len() < 4 + count * 8 {
        return false;
    }
    let mut i = 0usize;
    while i < count {
        let idx = rd_u32(params, 4 + i * 8);
        if !matches!(idx, 0x03 | 0x05 | 0x07 | 0x09 | 0x16 | 0x17) {
            return false;
        }
        i += 1;
    }
    true
}

/// Backfills zeroed PCIe link capability/control-status entries in `NV2080_CTRL_BUS_GET_INFO_V2_PARAMS`
/// (`0x2080_1823` or v1->v2 `0x2080_1802`) from GA100 `NV_PCFG` `NV_XVE_LINK_CAPABILITIES` (`0x88084`)
/// and `NV_XVE_LINK_CONTROL_STATUS` (`0x88088`), matching 615.71.09 `kbifControlGetPCIEInfo_IMPL`.
#[inline(never)]
pub fn patch_bus_info_v2_pcie_link(
    params: &mut [u8],
    link_caps: Option<u32>,
    link_ctrl_status: Option<u32>,
) -> bool {
    if params.len() < 12 {
        return false;
    }
    let count = (rd_u32(params, 0) as usize).min(52);
    if params.len() < 4 + count * 8 {
        return false;
    }
    let caps = link_caps.filter(|&v| v != 0 && v != 0xffff_ffff);
    let lcs = link_ctrl_status.filter(|&v| v != 0 && v != 0xffff_ffff);
    let mut patched = false;
    let mut i = 0usize;
    while i < count {
        let off = 4 + i * 8;
        let idx = rd_u32(params, off);
        let cur = rd_u32(params, off + 4);
        if cur == 0 {
            match idx {
                0x03 | 0x05 | 0x16 => {
                    if let Some(v) = caps {
                        wr_u32(params, off + 4, v);
                        patched = true;
                    }
                }
                0x07 | 0x09 | 0x17 => {
                    if let Some(v) = lcs {
                        wr_u32(params, off + 4, v);
                        patched = true;
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    patched
}

/// Strict all-entries writer for a `NOT_SUPPORTED` `BUS_GET_INFO_V2` reply: returns `true`
/// (and overwrites every entry's `data` field, leaving no stale caller bytes behind) ONLY when
/// `count > 0`, every requested entry is a local PCIe link index, AND every entry has a valid
/// register reading (`!= 0 && != 0xffff_ffff`). On any missing register or non-link index,
/// leaves `params` untouched and returns `false` so `NOT_SUPPORTED` is preserved.
#[inline(never)]
pub fn fill_bus_info_v2_pcie_link_all(
    params: &mut [u8],
    link_caps: Option<u32>,
    link_ctrl_status: Option<u32>,
) -> bool {
    if params.len() < 12 {
        return false;
    }
    let count = rd_u32(params, 0) as usize;
    if count == 0 || count > 52 || params.len() < 4 + count * 8 {
        return false;
    }
    let caps = link_caps.filter(|&v| v != 0 && v != 0xffff_ffff);
    let lcs = link_ctrl_status.filter(|&v| v != 0 && v != 0xffff_ffff);
    let mut i = 0usize;
    while i < count {
        let idx = rd_u32(params, 4 + i * 8);
        let ok = match idx {
            0x03 | 0x05 | 0x16 => caps.is_some(),
            0x07 | 0x09 | 0x17 => lcs.is_some(),
            _ => false,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < count {
        let off = 4 + j * 8;
        let val = match rd_u32(params, off) {
            0x03 | 0x05 | 0x16 => caps.unwrap_or(0),
            _ => lcs.unwrap_or(0),
        };
        wr_u32(params, off + 4, val);
        j += 1;
    }
    true
}

/// Patches `NV2080_CTRL_FB_GET_INFO_V2_PARAMS` (`0x2080_1303`, and v1->v2 translated `0x2080_1301`)
/// entries for `INDEX_HEAP_SIZE (0x09)` and `INDEX_HEAP_FREE (0x16)` with real CPU-RM usable FB KiB,
/// clamping `free <= total <= ram_size`.
#[inline(never)]
pub fn patch_fb_info_v2_heap(
    params: &mut [u8],
    total_usable_kib: u32,
    free_usable_kib: u32,
) -> bool {
    if params.len() < 12 || total_usable_kib == 0 {
        return false;
    }
    let count = (rd_u32(params, 0) as usize).min(128);
    if params.len() < 4 + count * 8 {
        return false;
    }
    let mut ram_cap = u32::MAX;
    let mut i = 0usize;
    while i < count {
        let off = 4 + i * 8;
        if rd_u32(params, off) == 0x08 {
            let ram = rd_u32(params, off + 4);
            if ram != 0 {
                ram_cap = ram;
            }
        }
        i += 1;
    }
    let eff_total = if total_usable_kib <= ram_cap {
        total_usable_kib
    } else {
        ram_cap
    };
    let eff_free = if free_usable_kib <= eff_total {
        free_usable_kib
    } else {
        eff_total
    };
    let mut patched = false;
    let mut j = 0usize;
    while j < count {
        let off = 4 + j * 8;
        match rd_u32(params, off) {
            0x09 => {
                wr_u32(params, off + 4, eff_total);
                patched = true;
            }
            0x16 => {
                wr_u32(params, off + 4, eff_free);
                patched = true;
            }
            _ => {}
        }
        j += 1;
    }
    patched
}

static GENERIC_GPU_NAME_ASCII: &[u8] = b"NVIDIA Graphics Device";
static CMP170HX_NAME_ASCII: &[u8] = b"NVIDIA CMP 170HX";

/// Replaces GSP-RM's generic `"NVIDIA Graphics Device"` reply to
/// `NV2080_CTRL_CMD_GPU_GET_NAME_STRING` (`0x2080_0110`) with `"NVIDIA CMP 170HX"` when
/// PCI device ID is `0x2082` or `0x20c2` (handles ASCII `flags == 0` and UTF-16LE `flags == 1`).
#[inline(never)]
pub fn polish_cmp170hx_name_string(pci_device_id: u32, params: &mut [u8]) -> bool {
    if !matches!((pci_device_id >> 16) & 0xffff, 0x2082 | 0x20c2) || params.len() < 68 {
        return false;
    }
    let flags = rd_u32(params, 0);
    let src_len = GENERIC_GPU_NAME_ASCII.len();
    let dst_len = CMP170HX_NAME_ASCII.len();
    if flags == 0 {
        let mut i = 0usize;
        while i < src_len {
            if params[4 + i] != GENERIC_GPU_NAME_ASCII[i] {
                return false;
            }
            i += 1;
        }
        if params[4 + src_len] != 0 {
            return false;
        }
        let max_len = (params.len() - 4).min(128);
        let mut j = 0usize;
        while j < dst_len && j < max_len {
            params[4 + j] = core::hint::black_box(CMP170HX_NAME_ASCII[j]);
            j += 1;
        }
        while j < max_len {
            params[4 + j] = core::hint::black_box(0u8);
            j += 1;
        }
        return true;
    }
    if flags == 1 && params.len() >= 260 {
        let mut i = 0usize;
        while i < src_len {
            if params[4 + i * 2] != GENERIC_GPU_NAME_ASCII[i] || params[4 + i * 2 + 1] != 0 {
                return false;
            }
            i += 1;
        }
        if params[4 + src_len * 2] != 0 || params[4 + src_len * 2 + 1] != 0 {
            return false;
        }
        let mut j = 0usize;
        while j < dst_len {
            params[4 + j * 2] = core::hint::black_box(CMP170HX_NAME_ASCII[j]);
            params[4 + j * 2 + 1] = core::hint::black_box(0u8);
            j += 1;
        }
        while j < 128 {
            params[4 + j * 2] = core::hint::black_box(0u8);
            params[4 + j * 2 + 1] = core::hint::black_box(0u8);
            j += 1;
        }
        return true;
    }
    false
}

/// Phase-1 PA-only (`bInitialize=1, bNonmapped=1`) buffer IDs for golden GR context capture.
/// GSP-RM accepts `bInitialize=1` only for `0, 1, 2, 8, 9, 10, 11` (never `3, 4, 5, 6`).
pub const GOLDEN_INIT_ORDER: [usize; 6] = [0, 1, 2, 9, 10, 11];

/// Phase-2 VA-only (`bInitialize=0, bNonmapped=0`) promote order sent AFTER GR object
/// allocation (`0xc6c0`/`0xce97`) binds the channel runlist (`bid=0` MAIN last; `bid=10`
/// omitted because privileged `GOLD_CHAN` uses `bid=11` `UNRESTRICTED_PRIV_ACCESS_MAP`
/// per stock `kgrctxGetRegisterAccessMapId`).
pub const GOLDEN_PROMOTE_VA_ORDER: [usize; 9] = [1, 2, 3, 4, 5, 6, 9, 11, 0];

/// Golden context VAS mapping order covering the 9 VA-promoted buffers (`bid=10` is
/// PA-init-only and never VA-mapped on `GOLD_CHAN`).
pub const GOLDEN_VAS_MAP_ORDER: [usize; 9] = [9, 0, 1, 2, 3, 4, 6, 11, 5];

/// Bitmask of global GR context buffer IDs initialized in Phase 1 (`9, 10, 11`).
pub const GOLDEN_GLOBAL_INIT_MASK: u16 = (1u16 << 9) | (1u16 << 10) | (1u16 << 11);

/// Summary returned by [`build_golden_init_ctx_batch`] and [`build_golden_promote_va_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenPromoteBatchPlan {
    pub entry_count: u32,
    pub included_mask: u16,
    pub initialized_global_mask: u16,
}

/// PTE kind for golden context VAS mappings matching `gsp_retain_client_gr_ctx_bufs`:
/// `GENERIC_MEMORY` (`0x06`) for vidmem buffers and `PITCH` (`0x00`) for sysmem (`FECS_EVENT`).
#[inline]
pub const fn golden_vas_pte_kind(is_vid: bool) -> u8 {
    if is_vid {
        crate::gpu::gsp_cuda_mem_580::ga100_pte_kind::GENERIC_MEMORY
    } else {
        crate::gpu::gsp_cuda_mem_580::ga100_pte_kind::PITCH
    }
}

/// Builds Phase-1 PA-only `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080_012b`) batch
/// (`bInitialize=1, bNonmapped=1, gpuVirtAddr=0`) for allowed init bids `[0, 1, 2, 9, 10, 11]`.
///
/// Sent BEFORE GR object alloc (`Step 9`) so physical context backing is initialized without
/// triggering VA-based golden image capture before GA100 binds the channel runlist.
/// `MAIN` (`bid=0`) is required; global bids (`9, 10, 11`) already set in `global_init_mask`
/// and optional buffers with `phys == 0 || raw_size == 0` are skipped. Never emits `3..=6`.
pub fn build_golden_init_ctx_batch(
    h_client: u32,
    h_chan: u32,
    main_phys: u64,
    pm_phys: u64,
    patch_phys: u64,
    fecs_phys: u64,
    fb_phys: &[u64; 12],
    raw_sizes: &[u64; 12],
    global_init_mask: u16,
    out: &mut [u8],
) -> Option<GoldenPromoteBatchPlan> {
    use crate::gpu::gsp_cuda_mem_580::GPU_PROMOTE_CTX_BYTES;
    if out.len() < GPU_PROMOTE_CTX_BYTES {
        return None;
    }
    if main_phys == 0 || raw_sizes[0] == 0 {
        return None;
    }
    let mut z = 0usize;
    while z < GPU_PROMOTE_CTX_BYTES {
        out[z] = core::hint::black_box(0u8);
        z += 1;
    }
    out[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // NV2080_ENGINE_TYPE_GR0
    out[0x0c..0x10].copy_from_slice(&h_client.to_le_bytes());
    out[0x10..0x14].copy_from_slice(&h_chan.to_le_bytes());

    let mut entry_count = 0u32;
    let mut included_mask = 0u16;
    let mut initialized_global_mask = 0u16;
    let mut idx = 0usize;
    while idx < GOLDEN_INIT_ORDER.len() {
        let bid = GOLDEN_INIT_ORDER[idx];
        let bit = 1u16 << bid;
        let is_global = (GOLDEN_GLOBAL_INIT_MASK & bit) != 0;
        let phys = match bid {
            0 => main_phys,
            1 => pm_phys,
            2 => patch_phys,
            9 => fecs_phys,
            _ => fb_phys[bid],
        };
        let raw_sz = raw_sizes[bid];
        let skip_global = is_global && (global_init_mask & bit) != 0;
        if !skip_global && phys != 0 && raw_sz != 0 {
            let attr = if bid == 9 { 0x5u32 } else { 0x4u32 };
            let off = 0x30usize + (entry_count as usize) * 0x20usize;
            out[off..off + 8].copy_from_slice(&phys.to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&0u64.to_le_bytes()); // gpuVirtAddr = 0
            out[off + 16..off + 24].copy_from_slice(&raw_sz.to_le_bytes());
            out[off + 24..off + 28].copy_from_slice(&attr.to_le_bytes());
            out[off + 28..off + 30].copy_from_slice(&(bid as u16).to_le_bytes());
            out[off + 30] = 1; // bInitialize = NV_TRUE
            out[off + 31] = 1; // bNonmapped = NV_TRUE
            entry_count += 1;
            included_mask |= bit;
            if is_global {
                initialized_global_mask |= bit;
            }
        }
        idx += 1;
    }
    out[0x28..0x2c].copy_from_slice(&entry_count.to_le_bytes());
    Some(GoldenPromoteBatchPlan {
        entry_count,
        included_mask,
        initialized_global_mask,
    })
}

/// Builds Phase-2 VA-only `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080_012b`) batch
/// (`bInitialize=0, bNonmapped=0, phys=0, sz=0, attr=0`) in [`GOLDEN_PROMOTE_VA_ORDER`]
/// (`[1, 2, 3, 4, 5, 6, 9, 11, 0]`, `MAIN` last).
///
/// Sent AFTER GR object alloc (`Step 9`) so the channel runlist is bound on both GA100 and
/// GB202 before the final `MAIN` VA promote triggers golden context capture in GSP-RM.
/// `vas[0]` (`MAIN`) is required; optional entries with `vas[bid] == 0` are skipped.
pub fn build_golden_promote_va_batch(
    h_client: u32,
    h_chan: u32,
    vas: &[u64; 12],
    out: &mut [u8],
) -> Option<GoldenPromoteBatchPlan> {
    use crate::gpu::gsp_cuda_mem_580::GPU_PROMOTE_CTX_BYTES;
    if out.len() < GPU_PROMOTE_CTX_BYTES {
        return None;
    }
    if vas[0] == 0 {
        return None;
    }
    let mut z = 0usize;
    while z < GPU_PROMOTE_CTX_BYTES {
        out[z] = core::hint::black_box(0u8);
        z += 1;
    }
    out[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // NV2080_ENGINE_TYPE_GR0
    out[0x0c..0x10].copy_from_slice(&h_client.to_le_bytes());
    out[0x10..0x14].copy_from_slice(&h_chan.to_le_bytes());

    let mut entry_count = 0u32;
    let mut included_mask = 0u16;
    let mut idx = 0usize;
    while idx < GOLDEN_PROMOTE_VA_ORDER.len() {
        let bid = GOLDEN_PROMOTE_VA_ORDER[idx];
        let va = vas[bid];
        if va != 0 {
            let off = 0x30usize + (entry_count as usize) * 0x20usize;
            out[off..off + 8].copy_from_slice(&0u64.to_le_bytes());
            out[off + 8..off + 16].copy_from_slice(&va.to_le_bytes());
            out[off + 16..off + 24].copy_from_slice(&0u64.to_le_bytes());
            out[off + 24..off + 28].copy_from_slice(&0u32.to_le_bytes());
            out[off + 28..off + 30].copy_from_slice(&(bid as u16).to_le_bytes());
            out[off + 30] = 0; // bInitialize = NV_FALSE
            out[off + 31] = 0; // bNonmapped = NV_FALSE
            entry_count += 1;
            included_mask |= 1u16 << bid;
        }
        idx += 1;
    }
    out[0x28..0x2c].copy_from_slice(&entry_count.to_le_bytes());
    Some(GoldenPromoteBatchPlan {
        entry_count,
        included_mask,
        initialized_global_mask: 0,
    })
}

/// Applies the result of Phase-1 golden PA-init to `global_init_mask`:
/// global bits (`9, 10, 11`) are marked ONLY when Phase 1 returned `NV_OK`.
#[inline]
pub const fn apply_golden_init_result(
    global_init_mask: u16,
    initialized_global_mask: u16,
    ok: bool,
) -> u16 {
    if ok {
        global_init_mask | (initialized_global_mask & GOLDEN_GLOBAL_INIT_MASK)
    } else {
        global_init_mask
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    /// Heap-allocates `GspFbAllocator` for unit tests so scaled static arrays never crowd the
    /// default 2 MiB `libtest` debug thread stack (`#![forbid(unsafe_code)]`-safe).
    #[inline(never)]
    fn new_fb() -> std::boxed::Box<GspFbAllocator> {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| std::boxed::Box::new(GspFbAllocator::new()))
            .unwrap()
            .join()
            .unwrap()
    }

    /// Heap-allocates `GspRouteTable` for unit tests (see `new_fb`).
    #[inline(never)]
    fn new_rt() -> std::boxed::Box<GspRouteTable> {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| std::boxed::Box::new(GspRouteTable::new()))
            .unwrap()
            .join()
            .unwrap()
    }
    use crate::inventory;
    use crate::rmapi::gpu::{GpuFacts, PciBars};
    use crate::rmapi::memory;
    use crate::rmapi::node::{Call, ControlNode};
    use crate::rmapi::server::Caller;
    use crate::rmapi::system::{Gpu, ESC_CARD_INFO};
    use nv_rs_abi::{CardInfo, PciInfo, Wire, DRIVER_VERSION};

    /// `object_at` and `lookup_object_slot` answer as `lookup_object` does, and `object_adds`
    /// moves on every live write and on nothing else.
    #[test]
    fn object_slot_lookups_agree_with_lookup_object() {
        let mut rt = new_rt();
        let (gpu, other) = (0x0200, 0x0300);
        let client = 0xc1d0_0001;
        assert_eq!(rt.object_adds(), 0);
        assert_eq!(rt.lookup_object_slot(client, 0x10), None);
        assert_eq!(rt.object_at(0, client, 0x10), None);
        for i in 0..6u32 {
            assert!(rt.track_object(client, 0x10 + i, gpu, CLASS_DEVICE));
        }
        assert_eq!(rt.object_adds(), 6);
        for i in 0..6u32 {
            let (slot, g, class) = rt.lookup_object_slot(client, 0x10 + i).unwrap();
            assert_eq!(slot, i as usize);
            assert_eq!(Some((g, class)), rt.lookup_object(client, 0x10 + i));
            assert_eq!(rt.object_at(slot, client, 0x10 + i), Some((gpu, CLASS_DEVICE)));
            // Another key, a zero key and a slot past the mark never match.
            assert_eq!(rt.object_at(slot, client, 0x99), None);
            assert_eq!(rt.object_at(slot, 0, 0x10 + i), None);
            assert_eq!(rt.object_at(slot, client, 0), None);
        }
        assert_eq!(rt.object_at(6, client, 0x15), None);
        assert_eq!(rt.object_at(usize::MAX, client, 0x15), None);

        // A removal clears the slot and does not count as an add.
        rt.remove_object(client, 0x12);
        assert_eq!(rt.object_adds(), 6);
        assert_eq!(rt.object_at(2, client, 0x12), None);
        assert_eq!(rt.lookup_object_slot(client, 0x12), None);
        // The freed slot goes to the next new key; the old key no longer matches there.
        assert!(rt.track_object(client, 0x77, other, CLASS_SUBDEVICE));
        assert_eq!(rt.object_adds(), 7);
        assert_eq!(rt.lookup_object_slot(client, 0x77), Some((2, other, CLASS_SUBDEVICE)));
        assert_eq!(rt.object_at(2, client, 0x12), None);
        // A key tracked again in place keeps its slot and answers with the new GPU.
        assert!(rt.track_object(client, 0x13, other, CLASS_DEVICE));
        assert_eq!(rt.object_adds(), 8);
        assert_eq!(rt.object_at(3, client, 0x13), Some((other, CLASS_DEVICE)));
        assert_eq!(rt.lookup_object_slot(client, 0x13), Some((3, other, CLASS_DEVICE)));
        // A refused track (class mismatch) writes nothing.
        assert!(!rt.track_object(client, 0x13, other, CLASS_SUBDEVICE));
        assert_eq!(rt.object_adds(), 8);
        // Purges and clear_all only clear.
        rt.purge_gpu(other);
        assert_eq!(rt.object_at(2, client, 0x77), None);
        assert_eq!(rt.object_at(3, client, 0x13), None);
        rt.clear_all();
        assert_eq!(rt.object_adds(), 8);
        assert_eq!(rt.lookup_object_slot(client, 0x10), None);
        assert_eq!(rt.object_at(0, client, 0x10), None);
    }

    #[test]
    fn route_table_tracks_clients_objects_and_purges() {
        let mut rt = new_rt();
        let gpu_ga100 = 0x0000_0200;
        let client_a = 0xc1d0_0001;
        let client_b = 0xc1d0_0002;
        assert!(!rt.is_client_mirrored(gpu_ga100, client_a));
        assert!(rt.mark_client_mirrored(gpu_ga100, client_a));
        assert!(rt.is_client_mirrored(gpu_ga100, client_a));
        assert!(rt.mark_client_mirrored(gpu_ga100, client_b));

        assert!(rt.track_object(client_a, 0x0001_0001, gpu_ga100, CLASS_DEVICE));
        assert!(rt.track_object(client_a, 0x0002_0001, gpu_ga100, CLASS_SUBDEVICE));
        assert!(rt.track_object(client_b, 0x0001_0001, gpu_ga100, CLASS_DEVICE));
        assert_eq!(
            rt.lookup_object(client_a, 0x0002_0001),
            Some((gpu_ga100, CLASS_SUBDEVICE))
        );

        let mut gpus = [0u32; MAX_CLIENT_GPUS];
        assert_eq!(rt.gpus_for_client(client_a, &mut gpus), 1);
        assert_eq!(gpus[0], gpu_ga100);

        rt.purge_client(client_a);
        assert!(!rt.is_client_mirrored(gpu_ga100, client_a));
        assert_eq!(rt.lookup_object(client_a, 0x0001_0001), None);
        assert_eq!(rt.lookup_object(client_a, 0x0002_0001), None);
        // client_b untouched
        assert!(rt.is_client_mirrored(gpu_ga100, client_b));
        assert_eq!(
            rt.lookup_object(client_b, 0x0001_0001),
            Some((gpu_ga100, CLASS_DEVICE))
        );

        rt.purge_gpu(gpu_ga100);
        assert!(!rt.is_client_mirrored(gpu_ga100, client_b));
        assert_eq!(rt.lookup_object(client_b, 0x0001_0001), None);
    }

    #[test]
    fn cpu_rm_vs_gsp_rm_control_classification() {
        let client = 0xc1d0_0001;
        let device = 0x0001_0001;
        let subdev = 0x0002_0001;
        // Host/client-level controls stay in CPU-RM.
        assert!(is_cpu_rm_control(client, client, 0x0000_0214));
        assert!(is_cpu_rm_control(client, client, 0x0000_0201));
        assert!(is_cpu_rm_control(client, client, 0x0000_0205));
        assert!(is_cpu_rm_control(client, client, 0x0000_013e));
        assert!(is_cpu_rm_control(client, device, 0x0000_0101));
        // Device / subdevice controls route to GSP-RM.
        assert!(!is_cpu_rm_control(client, device, 0x0080_0280));
        assert!(!is_cpu_rm_control(client, subdev, 0x2080_0110));
        assert!(!is_cpu_rm_control(client, subdev, 0x2080_0102));
        assert!(!is_cpu_rm_control(client, subdev, 0x2080_0501));
    }

    #[test]
    fn nvos64_params_and_gid_uuid_extraction() {
        let mut top = [0u8; NVOS64_LEN];
        top[16..24].copy_from_slice(&0x7fff_0000_1000u64.to_le_bytes());
        top[32..36].copy_from_slice(&128u32.to_le_bytes());
        assert_eq!(nvos64_params_copy(&top), Some((0x7fff_0000_1000, 128)));
        // Zero size or NVOS21 length returns None.
        top[32..36].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(nvos64_params_copy(&top), None);
        assert_eq!(nvos64_params_copy(&top[..0x20]), None);

        let mut gid = [0u8; 32];
        gid[4..8].copy_from_slice(&0u32.to_le_bytes()); // BINARY
        gid[8..12].copy_from_slice(&16u32.to_le_bytes());
        let expected = [
            0xaa, 0xbb, 0xcc, 0xdd, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        ];
        gid[12..28].copy_from_slice(&expected);
        assert_eq!(extract_binary_gid_uuid(&gid), Some(expected));
        // ASCII format is ignored.
        gid[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(extract_binary_gid_uuid(&gid), None);
    }

    #[test]
    fn ga100_card_info_driver_version_and_ampere_usermode_window() {
        assert_eq!(DRIVER_VERSION, b"580.178.04");
        let mut node: ControlNode<8, 32> = ControlNode::new();
        // GA100 PMC_BOOT_0: arch 0x17 (Ampere) -> arch() = [0x170, 0, 0xa1]
        let boot0_ga100 = 0x1700_00a1u32;
        let gpu_id = 0x0000_0200u32;
        let mut facts = GpuFacts::new(boot0_ga100, (0x2082 << 16) | 0x10de, 0x1493_10de, 0xa1);
        assert!(!facts.is_gv100());
        assert!(facts.is_gsp_rm());
        facts.bars = Some(PciBars {
            bar0: 0x9000_0000,
            bar0_size: 0x0100_0000,
            bar1: 0x60_0000_0000,
            bar1_size: 0x10_0000_0000,
            bar2: 0x70_0000_0000,
            bar2_size: 0x0200_0000,
        });
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 2,
                        slot: 0,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2082,
                    },
                    gpu_id,
                    interrupt_line: 16,
                    reg_address: 0x9000_0000,
                    reg_size: 0x0100_0000,
                    fb_address: 0x60_0000_0000,
                    fb_size: 0x10_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        // 1. NV_ESC_CARD_INFO exposes GA100 0x2082, valid=1, minor=0, bus=2.
        let mut ci_buf = [0u8; CardInfo::SIZE * 2];
        let mut writes = crate::rmapi::client::UserWrites::default();
        let call = Call {
            caller: Caller {
                owner: 1,
                pid: 100,
                admin: true,
                nice: false,
                gpu_access: 1,
                pinned: false,
            },
            escape: ESC_CARD_INFO,
            control_node: true,
        };
        assert_eq!(node.execute(&call, &mut ci_buf, &mut [], &mut writes), 0);
        let decoded = CardInfo::decode(&ci_buf[..CardInfo::SIZE]).unwrap();
        assert_eq!(decoded.valid, 1);
        assert_eq!(decoded.pci_info.vendor_id, 0x10de);
        assert_eq!(decoded.pci_info.device_id, 0x2082);
        assert_eq!(decoded.pci_info.bus, 2);
        assert_eq!(decoded.minor_number, 0);
        assert_eq!(decoded.gpu_id, gpu_id);
        let _ = inventory::card_info(&mut ci_buf, &node.gpus);

        // 2. Open GPU 0, alloc root + device + subdevice + AMPERE_USERMODE_A (0xc561).
        node.gpu_open(0).unwrap();
        let mut root_top = [0u8; 0x30];
        root_top[12..16].copy_from_slice(&0x41u32.to_le_bytes());
        root_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut root_params = [0u8; 4];
        let alloc_call = Call {
            escape: 0x2b,
            ..call
        };
        assert_eq!(
            node.execute(&alloc_call, &mut root_top, &mut root_params, &mut writes),
            0
        );
        assert_eq!(u32::from_le_bytes(root_top[40..44].try_into().unwrap()), 0);
        let h_client = u32::from_le_bytes(root_top[8..12].try_into().unwrap());
        assert_ne!(h_client, 0);

        let mut dev_top = [0u8; 0x30];
        dev_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        dev_top[4..8].copy_from_slice(&h_client.to_le_bytes());
        dev_top[8..12].copy_from_slice(&0x8001u32.to_le_bytes());
        dev_top[12..16].copy_from_slice(&0x80u32.to_le_bytes());
        dev_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut dev_params = [0u8; 56];
        assert_eq!(
            node.execute(&alloc_call, &mut dev_top, &mut dev_params, &mut writes),
            0
        );
        assert_eq!(u32::from_le_bytes(dev_top[40..44].try_into().unwrap()), 0);

        let mut sub_top = [0u8; 0x30];
        sub_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        sub_top[4..8].copy_from_slice(&0x8001u32.to_le_bytes());
        sub_top[8..12].copy_from_slice(&0x2081u32.to_le_bytes());
        sub_top[12..16].copy_from_slice(&0x2080u32.to_le_bytes());
        sub_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut sub_params = [0u8; 4];
        assert_eq!(
            node.execute(&alloc_call, &mut sub_top, &mut sub_params, &mut writes),
            0
        );
        assert_eq!(u32::from_le_bytes(sub_top[40..44].try_into().unwrap()), 0);

        // Allocate AMPERE_USERMODE_A (0xc561): must succeed on GA100 with BAR0+0xbb0000!
        let mut um_top = [0u8; 0x20];
        um_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        um_top[4..8].copy_from_slice(&0x2081u32.to_le_bytes());
        um_top[8..12].copy_from_slice(&0xc561u32.to_le_bytes());
        um_top[12..16].copy_from_slice(&memory::CLASS_USERMODE_AMPERE.to_le_bytes());
        assert_eq!(
            node.execute(&alloc_call, &mut um_top, &mut [], &mut writes),
            0
        );
        assert_eq!(u32::from_le_bytes(um_top[28..32].try_into().unwrap()), 0);
        let mem = node.classes.memory.find(h_client, 0xc561).unwrap();
        assert_eq!(
            mem.backing,
            memory::Backing::Register {
                offset: 0x00bb_0000,
                bytes: 0x1_0000,
                write_only: true,
            }
        );
    }

    #[test]
    fn gb202_blackwell_usermode_c761_allocates_bar0_0xbb0000_window() {
        let mut node: ControlNode<8, 32> = ControlNode::new();
        let boot0_gb202 = 0x1b20_00a1u32;
        let gpu_id = 0x0000_0401u32;
        let mut facts = GpuFacts::new(boot0_gb202, (0x2bb1 << 16) | 0x10de, 0x204b_10de, 0xa1);
        assert!(!facts.is_gv100());
        assert!(facts.is_gsp_rm());
        facts.bars = Some(PciBars {
            bar0: 0xe800_0000,
            bar0_size: 0x0400_0000,
            bar1: 0x1f80_0000_0000,
            bar1_size: 0x20_0000_0000,
            bar2: 0x1fa8_0000_0000,
            bar2_size: 0x0200_0000,
        });
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 4,
                        slot: 1,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2bb1,
                    },
                    gpu_id,
                    interrupt_line: 55,
                    reg_address: 0xe800_0000,
                    reg_size: 0x0400_0000,
                    fb_address: 0x1f80_0000_0000,
                    fb_size: 0x20_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        let mut writes = crate::rmapi::client::UserWrites::default();
        let alloc_call = Call {
            caller: Caller {
                owner: 1,
                pid: 100,
                admin: true,
                nice: false,
                gpu_access: 1,
                pinned: false,
            },
            escape: 0x2b,
            control_node: true,
        };

        let mut root_top = [0u8; 0x30];
        root_top[12..16].copy_from_slice(&0x41u32.to_le_bytes());
        root_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut root_params = [0u8; 4];
        assert_eq!(
            node.execute(&alloc_call, &mut root_top, &mut root_params, &mut writes),
            0
        );
        let h_client = u32::from_le_bytes(root_top[8..12].try_into().unwrap());
        assert_ne!(h_client, 0);

        let mut dev_top = [0u8; 0x30];
        dev_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        dev_top[4..8].copy_from_slice(&h_client.to_le_bytes());
        dev_top[8..12].copy_from_slice(&0x8001u32.to_le_bytes());
        dev_top[12..16].copy_from_slice(&0x80u32.to_le_bytes());
        dev_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut dev_params = [0u8; 56];
        assert_eq!(
            node.execute(&alloc_call, &mut dev_top, &mut dev_params, &mut writes),
            0
        );

        let mut sub_top = [0u8; 0x30];
        sub_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        sub_top[4..8].copy_from_slice(&0x8001u32.to_le_bytes());
        sub_top[8..12].copy_from_slice(&0x2081u32.to_le_bytes());
        sub_top[12..16].copy_from_slice(&0x2080u32.to_le_bytes());
        sub_top[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut sub_params = [0u8; 4];
        assert_eq!(
            node.execute(&alloc_call, &mut sub_top, &mut sub_params, &mut writes),
            0
        );

        // Allocate BLACKWELL_USERMODE_A (0xc761): must succeed on GB202 with BAR0+0xbb0000!
        let mut um_top = [0u8; 0x20];
        um_top[0..4].copy_from_slice(&h_client.to_le_bytes());
        um_top[4..8].copy_from_slice(&0x2081u32.to_le_bytes());
        um_top[8..12].copy_from_slice(&0xc761u32.to_le_bytes());
        um_top[12..16].copy_from_slice(&memory::CLASS_USERMODE_BLACKWELL.to_le_bytes());
        assert_eq!(
            node.execute(&alloc_call, &mut um_top, &mut [], &mut writes),
            0
        );
        assert_eq!(u32::from_le_bytes(um_top[28..32].try_into().unwrap()), 0);
        let mem = node.classes.memory.find(h_client, 0xc761).unwrap();
        assert_eq!(
            mem.backing,
            memory::Backing::Register {
                offset: 0x00bb_0000,
                bytes: 0x1_0000,
                write_only: true,
            }
        );

        // NV2080_CTRL_CMD_GPU_GET_ENGINE_CLASSLIST (0x2080_0124) on GB202 returns 0xCEC0/0xCE97.
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&1u32.to_le_bytes());
        p[4..8].copy_from_slice(&4u32.to_le_bytes());
        p[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut out = [0u8; 16];
        assert_eq!(
            engine_classlist_ctrl_for_boot0(boot0_gb202, &mut p, &mut out),
            nv_rs_abi::NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0xcec0);
        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 0xce97);
    }

    #[test]
    fn route_table_tracks_ga100_memory_bar1_channels_and_vaspaces() {
        let mut rt = new_rt();
        let gpu = 0x0000_0200;
        let client = 0xc1d0_0001;
        let dev = 0x0001_0001;
        let vas = 0x0009_0001;
        let tsg = 0x000a_0001;
        let ch = 0x000c_0001;
        let vram = 0x0004_0001;

        assert!(is_host_sysmem_class(0x003e));
        assert!(is_host_sysmem_class(0x0071));
        assert!(!is_host_sysmem_class(0x0040));
        assert!(is_gsp_vidmem_class(0x0040));
        for cls in [0xc6c0u32, 0xc6b5, 0xc56f, 0xc561, 0xa06c, 0x90f1, 0x9067] {
            assert!(is_ga100_cuda_class(cls));
        }

        // Track 0x40 VIDMEM + BAR1 CPU map + update + unmap
        assert!(rt.track_object(client, vram, gpu, 0x0040));
        assert!(rt.track_memory(GspMemoryMeta {
            client,
            object: vram,
            gpu_id: gpu,
            class: 0x0040,
            is_video: true,
            gpu_cacheable: true,
            gsp_registered: true,
            pte_kind: 0x06,
            phys_or_token: 0x0020_0000,
            bar1_offset: 0x0020_0000,
            size: 0x10_0000,
            p2p_owner: 0,
            h_device: 0,
            os02_flags: 0,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        }));
        let mem = rt.lookup_memory(client, vram).unwrap();
        assert!(mem.is_video);
        assert_eq!(mem.bar1_offset, 0x0020_0000);
        assert_eq!(mem.pte_kind, 0x06);

        assert!(rt.track_bar1_mapping(GspBar1Mapping {
            client,
            memory: vram,
            gpu_id: gpu,
            address: 0x60_0020_0000,
        }));
        assert!(rt.update_bar1_mapping(client, vram, 0x60_0020_0000, 0x7f00_1000_0000));
        let taken = rt.take_bar1_mapping(client, vram, 0x7f00_1000_0000).unwrap();
        assert_eq!(taken.gpu_id, gpu);
        assert!(rt.take_bar1_mapping(client, vram, 0x7f00_1000_0000).is_none());

        // Track 0x90f1 VASpace + 0xc56f GA100 channel
        assert!(rt.track_vaspace(GspVaSpaceMeta {
            client,
            object: vas,
            device_handle: dev,
            gpu_id: gpu,
            root_phys: 0,
        }));
        assert!(rt.set_vaspace_root_phys(client, vas, 0x1_2345_0000));
        assert_eq!(rt.lookup_vaspace(client, vas).unwrap().root_phys, 0x1_2345_0000);

        assert!(rt.track_channel(GspChannelMeta {
            client,
            object: ch,
            gpu_id: gpu,
            class: 0xc56f,
            tsg_handle: tsg,
            vaspace_handle: vas,
            engine_type: 1,
            runlist_id: 0,
            chid: 7,
            ..GspChannelMeta::EMPTY
        }));
        assert_eq!(rt.lookup_channel(client, ch).unwrap().chid, 7);

        // Extract VIDMEM & channel params from exact 580 layouts
        let mut mem_params = [0u8; 0x80];
        mem_params[0x20..0x24].copy_from_slice(&6u32.to_le_bytes());
        mem_params[0x40..0x48].copy_from_slice(&0x40_0000u64.to_le_bytes());
        mem_params[0x50..0x58].copy_from_slice(&0x1000_0000u64.to_le_bytes());
        assert_eq!(
            extract_vidmem_alloc_meta(&mem_params),
            Some((0x40_0000, 0x1000_0000, 6))
        );

        let mut ch_params = [0u8; 0x170];
        ch_params[0x1c..0x20].copy_from_slice(&vas.to_le_bytes());
        ch_params[0x80..0x84].copy_from_slice(&1u32.to_le_bytes());
        ch_params[0x84..0x88].copy_from_slice(&11u32.to_le_bytes());
        assert_eq!(extract_channel_alloc_meta(&ch_params), Some((vas, 1, 11)));

        rt.remove_object(client, vram);
        assert!(rt.lookup_memory(client, vram).is_none());
        rt.purge_client(client);
        assert!(rt.lookup_channel(client, ch).is_none());
        assert!(rt.lookup_vaspace(client, vas).is_none());
    }

    /// BAR1 mapping table at capacity. Filled to MAX_GSP_BAR1_MAPS, it has no
    /// free slot and refuses one more record; the full records stay findable. An unmap frees
    /// a slot, the next record reuses it, and the table is full again.
    #[test]
    fn bar1_mapping_table_refuses_at_capacity_and_reuses_a_freed_slot() {
        let mut rt = new_rt();
        let (client, gpu) = (0xc1d0_7b01u32, 0x7b00u32);
        let map = |i: usize| GspBar1Mapping {
            client,
            memory: 0x0004_0000 + i as u32,
            gpu_id: gpu,
            address: 0x7f00_0000_0000 + (i as u64) * 0x1000,
        };
        assert!(rt.bar1_mapping_slot_free());
        for i in 0..MAX_GSP_BAR1_MAPS {
            assert!(rt.track_bar1_mapping(map(i)), "{i}");
        }
        assert!(!rt.bar1_mapping_slot_free());
        let extra = map(MAX_GSP_BAR1_MAPS);
        assert!(!rt.track_bar1_mapping(extra));
        assert!(rt.take_bar1_mapping(client, extra.memory, extra.address).is_none());
        let hole = MAX_GSP_BAR1_MAPS / 2;
        assert_eq!(rt.take_bar1_mapping(client, map(hole).memory, map(hole).address), Some(map(hole)));
        assert!(rt.bar1_mapping_slot_free());
        assert!(rt.track_bar1_mapping(extra));
        assert!(!rt.bar1_mapping_slot_free());
        for i in (0..=MAX_GSP_BAR1_MAPS).filter(|&i| i != hole) {
            let m = map(i);
            assert!(rt.update_bar1_mapping(client, m.memory, m.address, m.address), "{i}");
        }
        assert!(!rt.update_bar1_mapping(client, map(hole).memory, map(hole).address, 0));
    }

    #[test]
    fn route_table_collects_everything_on_one_gpu() {
        // The GSP session teardown of one GPU frees every client mirrored there and releases
        // what they hold on that GPU only; a client spanning two GPUs keeps the other one.
        let mut rt = new_rt();
        let (g1, g2) = (0x0000_0100u32, 0x0000_0200u32);
        let (c1, c2, c3) = (0xc1d0_0001u32, 0xc1d0_0002u32, 0xc1d0_0003u32);
        assert!(rt.mark_client_mirrored(g1, c1));
        assert!(rt.mark_client_mirrored(g1, c2));
        assert!(rt.mark_client_mirrored(g2, c2));
        assert!(rt.mark_client_mirrored(g2, c3));
        let mem = |client: u32, object: u32, gpu_id: u32, is_video: bool, at: u64| GspMemoryMeta {
            client,
            object,
            gpu_id,
            class: if is_video { 0x0040 } else { 0x003e },
            is_video,
            gsp_registered: true,
            pte_kind: 0,
            phys_or_token: at,
            bar1_offset: 0,
            size: 0x20_0000,
            p2p_owner: 0,
            h_device: 0,
            os02_flags: 0,
            owns_os_ref: !is_video,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
            gpu_cacheable: false,
        };
        assert!(rt.track_memory(mem(c1, 0x40_0001, g1, true, 0x20_0000)));
        assert!(rt.track_memory(mem(c2, 0x40_0002, g1, true, 0x40_0000)));
        assert!(rt.track_memory(mem(c2, 0x40_0003, g2, true, 0x20_0000)));
        assert!(rt.track_memory(mem(c2, 0x3e_0001, g1, false, 0xabc0_0000)));
        assert!(rt.track_memory(mem(c3, 0x3e_0002, g2, false, 0xdef0_0000)));
        for (client, object, gpu_id) in [(c1, 0xc_0001u32, g1), (c2, 0xc_0002, g1), (c2, 0xc_0003, g2)] {
            assert!(rt.track_channel(GspChannelMeta {
                client,
                object,
                gpu_id,
                class: 0xc56f,
                ..GspChannelMeta::EMPTY
            }));
            assert!(rt.track_tsg(GspTsgMeta {
                client,
                object: object | 0xa_0000,
                gpu_id,
                ..GspTsgMeta::EMPTY
            }));
        }

        let mut clients = [0u32; MAX_GSP_CLIENTS];
        let n = rt.clients_on_gpu(g1, &mut clients);
        assert_eq!(&clients[..n], &[c1, c2]);
        let n = rt.clients_on_gpu(g2, &mut clients);
        assert_eq!(&clients[..n], &[c2, c3]);
        assert_eq!(rt.clients_on_gpu(0, &mut clients), 0);
        let mut chans = [GspChannelMeta::EMPTY; 4];
        let n = rt.collect_gpu_channels(g1, &mut chans);
        assert_eq!(n, 2);
        assert!(chans[..n].iter().all(|c| c.gpu_id == g1));
        let mut tsgs = [GspTsgMeta::EMPTY; 4];
        assert_eq!(rt.collect_gpu_tsgs(g2, &mut tsgs), 1);
        assert_eq!((tsgs[0].client, tsgs[0].gpu_id), (c2, g2));
        let mut vid = [(0u32, 0u64, 0u64); 4];
        let n = rt.collect_gpu_vidmem(g1, &mut vid);
        assert_eq!(&vid[..n], &[(c1, 0x20_0000, 0x20_0000), (c2, 0x40_0000, 0x20_0000)]);
        let mut sys = [(0u32, 0u64, false); 4];
        let n = rt.collect_gpu_dup_sysmem(g1, &mut sys);
        assert_eq!(&sys[..n], &[(c2, 0xabc0_0000, false)]);
        // Output bounded by the buffer.
        let mut one = [(0u32, 0u64, 0u64); 1];
        assert_eq!(rt.collect_gpu_vidmem(g1, &mut one), 1);

        // After the GPU is purged, c2 lives on through g2 only.
        rt.purge_gpu(g1);
        assert_eq!(rt.clients_on_gpu(g1, &mut clients), 0);
        assert_eq!(rt.collect_gpu_vidmem(g1, &mut vid), 0);
        assert!(!rt.has_vidmem_at(g1, 0x20_0000));
        assert!(rt.has_vidmem_at(g2, 0x20_0000));
        let mut gpus = [0u32; MAX_CLIENT_GPUS];
        assert_eq!(rt.gpus_for_client(c2, &mut gpus), 1);
        assert_eq!(gpus[0], g2);
    }

    #[test]
    fn timer_correlation_cpu_vs_gsp_routing() {
        let client = 0xc1d0_0001;
        let subdev = 0x0002_0001;
        for clk_id in [0x00u8, 0x01, 0x02, 0x03, 0x04] {
            let mut p = [0u8; 264];
            p[0] = clk_id;
            assert!(is_cpu_rm_control_with_params(
                client,
                subdev,
                CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO,
                &p
            ));
        }
        let mut gsp_p = [0u8; 264];
        gsp_p[0] = 0x14;
        assert!(!is_cpu_rm_control_with_params(
            client,
            subdev,
            CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO,
            &gsp_p
        ));
    }

    #[test]
    fn v1_to_v2_info_list_controls_roundtrip() {
        let mut v2 = [0xa5u8; V2_CTRL_MAX_BYTES];

        // 1. NV2080_CTRL_CMD_GR_GET_INFO (0x2080_1201 -> 0x2080_1228, 488B, grRouteInfo@16 -> @472)
        let mut gr_params = [0u8; 32];
        wr_u32(&mut gr_params, 0, 2);
        gr_params[8..16].copy_from_slice(&0x7fff_1000u64.to_le_bytes());
        gr_params[16..24].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        gr_params[24..32].copy_from_slice(&0x99aa_bbcc_ddee_ff00u64.to_le_bytes());
        let mut gr_nested = [0u8; 16];
        wr_u32(&mut gr_nested, 0, 0x05);
        wr_u32(&mut gr_nested, 8, 0x07);
        assert_eq!(
            v1_ctrl_encode_to_v2(0x2080_1201, &gr_params, &gr_nested, &mut v2),
            Some(Ok(V2Encoded::Call {
                v2_cmd: 0x2080_1228,
                v2_len: 488,
            }))
        );
        assert_eq!(rd_u32(&v2, 0), 2);
        assert_eq!(rd_u32(&v2, 4), 0x05);
        assert_eq!(rd_u32(&v2, 12), 0x07);
        assert_eq!(&v2[472..488], &gr_params[16..32]);
        wr_u32(&mut v2, 8, 0xdead_beef);
        wr_u32(&mut v2, 16, 0xcafe_babe);
        assert_eq!(
            v1_ctrl_decode_from_v2(0x2080_1201, &v2[..488], &mut gr_params, &mut gr_nested),
            Ok(())
        );
        assert_eq!(rd_u32(&gr_nested, 4), 0xdead_beef);
        assert_eq!(rd_u32(&gr_nested, 12), 0xcafe_babe);

        // 2-6: BUS, BIOS, GPU, FB, and 0080 GR_GET_INFO
        let cases: [(u32, u32, usize); 5] = [
            (0x2080_1802, 0x2080_1823, 420),
            (0x2080_0802, 0x2080_0810, 124),
            (0x2080_0101, 0x2080_0102, 564),
            (0x2080_1301, 0x2080_1303, 1028),
            (0x0080_1104, 0x0080_1110, 488),
        ];
        for (v1_cmd, v2_cmd, v2_len) in cases {
            let mut p = [0u8; 16];
            wr_u32(&mut p, 0, 1);
            p[8..16].copy_from_slice(&0x7fff_2000u64.to_le_bytes());
            let mut n = [0u8; 8];
            wr_u32(&mut n, 0, 0x03);
            assert_eq!(
                v1_ctrl_encode_to_v2(v1_cmd, &p, &n, &mut v2),
                Some(Ok(V2Encoded::Call { v2_cmd, v2_len }))
            );
            assert_eq!(rd_u32(&v2, 0), 1);
            assert_eq!(rd_u32(&v2, 4), 0x03);
            wr_u32(&mut v2, 8, 0x1234_5678);
            assert_eq!(
                v1_ctrl_decode_from_v2(v1_cmd, &v2[..v2_len], &mut p, &mut n),
                Ok(())
            );
            assert_eq!(rd_u32(&n, 4), 0x1234_5678);
        }

        let p_zero = [0u8; 16];
        assert_eq!(
            v1_ctrl_encode_to_v2(0x2080_1802, &p_zero, &[], &mut v2),
            Some(Ok(V2Encoded::ShortCircuitOk))
        );
    }

    #[test]
    fn v1_to_v2_u32_list_and_caps_controls_roundtrip() {
        let mut v2 = [0xa5u8; V2_CTRL_MAX_BYTES];

        for (v1_cmd, v2_cmd, v2_len) in [
            (0x2080_0123u32, 0x2080_0170u32, 340usize),
            (0x0080_0201u32, 0x0080_0292u32, 804usize),
        ] {
            let mut p = [0u8; 16];
            assert_eq!(
                v1_ctrl_encode_to_v2(v1_cmd, &p, &[], &mut v2),
                Some(Ok(V2Encoded::Call { v2_cmd, v2_len }))
            );
            wr_u32(&mut v2, 0, 3);
            wr_u32(&mut v2, 4, 0xc6c0);
            wr_u32(&mut v2, 8, 0xc6b5);
            wr_u32(&mut v2, 12, 0xc56f);
            assert_eq!(
                v1_ctrl_decode_from_v2(v1_cmd, &v2[..v2_len], &mut p, &mut []),
                Ok(())
            );
            assert_eq!(rd_u32(&p, 0), 3);

            wr_u32(&mut p, 0, 2);
            p[8..16].copy_from_slice(&0x7fff_3000u64.to_le_bytes());
            let mut small = [0u8; 8];
            assert_eq!(
                v1_ctrl_decode_from_v2(v1_cmd, &v2[..v2_len], &mut p, &mut small),
                Err(STATUS_BUFFER_TOO_SMALL)
            );

            wr_u32(&mut p, 0, 4);
            let mut full = [0u8; 16];
            assert_eq!(
                v1_ctrl_decode_from_v2(v1_cmd, &v2[..v2_len], &mut p, &mut full),
                Ok(())
            );
            assert_eq!(rd_u32(&p, 0), 3);
            assert_eq!(rd_u32(&full, 0), 0xc6c0);
            assert_eq!(rd_u32(&full, 4), 0xc6b5);
            assert_eq!(rd_u32(&full, 8), 0xc56f);
        }

        for (v1_cmd, v2_cmd, v2_len, tbl_size) in [
            (0x0080_1102u32, 0x0080_1109u32, 48usize, 23usize),
            (0x0080_1301u32, 0x0080_1307u32, 3usize, 3usize),
            (0x0080_1401u32, 0x0080_1402u32, 3usize, 3usize),
            (0x0080_1701u32, 0x0080_1713u32, 2usize, 2usize),
        ] {
            let mut p = [0u8; 16];
            wr_u32(&mut p, 0, tbl_size as u32);
            p[8..16].copy_from_slice(&0x7fff_4000u64.to_le_bytes());
            let mut n = [0u8; 23];
            assert_eq!(
                v1_ctrl_encode_to_v2(v1_cmd, &p, &n[..tbl_size], &mut v2),
                Some(Ok(V2Encoded::Call { v2_cmd, v2_len }))
            );
            for i in 0..tbl_size {
                v2[i] = (0x40 + i) as u8;
            }
            assert_eq!(
                v1_ctrl_decode_from_v2(v1_cmd, &v2[..v2_len], &mut p, &mut n[..tbl_size]),
                Ok(())
            );
            for i in 0..tbl_size {
                assert_eq!(n[i], (0x40 + i) as u8);
            }
        }

        let mut ce_p = [0u8; 16];
        wr_u32(&mut ce_p, 0, 0x11);
        wr_u32(&mut ce_p, 4, 2);
        ce_p[8..16].copy_from_slice(&0x7fff_5000u64.to_le_bytes());
        let mut ce_n = [0u8; 2];
        assert_eq!(
            v1_ctrl_encode_to_v2(0x2080_2a01, &ce_p, &ce_n, &mut v2),
            Some(Ok(V2Encoded::Call {
                v2_cmd: 0x2080_2a03,
                v2_len: 8,
            }))
        );
        assert_eq!(rd_u32(&v2, 0), 0x11);
        v2[4] = 0x5a;
        v2[5] = 0xa5;
        assert_eq!(
            v1_ctrl_decode_from_v2(0x2080_2a01, &v2[..8], &mut ce_p, &mut ce_n),
            Ok(())
        );
        assert_eq!(ce_n, [0x5a, 0xa5]);

        assert!(!is_untranslated_pointer_control(0x2080_0124));
        assert!(is_untranslated_pointer_control(0x2080_0122));
        assert!(is_untranslated_pointer_control(0x2080_1310));
        assert!(is_untranslated_pointer_control(0x90f1_0101));
        assert!(!is_untranslated_pointer_control(0x0080_170d));
        assert!(is_untranslated_pointer_control(0x0041_0110));
        assert!(!is_untranslated_pointer_control(0x2080_0110));
        assert!(!is_untranslated_pointer_control(0x2080_1228));
    }

    /// `NV2080_CTRL_FIFO_DISABLE_CHANNELS_PARAMS` disabling `num` channels, `entries` as
    /// `(hClient, hChannel)`.
    fn disable_channels_params(
        num: u32,
        entries: &[(u32, u32)],
    ) -> [u8; FIFO_DISABLE_CHANNELS_PARAMS_BYTES] {
        let mut params = [0u8; FIFO_DISABLE_CHANNELS_PARAMS_BYTES];
        params[0] = 1; // bDisable
        wr_u32(&mut params, 4, num);
        for (i, &(client, channel)) in entries.iter().enumerate() {
            wr_u32(&mut params, 24 + 4 * i, client);
            wr_u32(&mut params, 280 + 4 * i, channel);
        }
        params
    }

    #[test]
    fn fifo_disable_channels_goes_to_gsp_only_for_the_callers_own_channels() {
        const MINE: u32 = 0xc1d0_0001;
        const MINE_TOO: u32 = 0xc1d0_0002;
        const OTHER: u32 = 0xc1d0_0003;
        // Still on the denylist: gsp_exec_control forwards it only past this check.
        assert!(is_untranslated_pointer_control(CMD_FIFO_DISABLE_CHANNELS));
        let owns = |client: u32| client == MINE || client == MINE_TOO;
        let channel_routes = [
            (MINE, 0x5c00_0010),
            (MINE, 0x5c00_0011),
            (MINE_TOO, 0x5c00_0020),
            (OTHER, 0x5c00_0030),
        ];
        let is_channel = |client: u32, channel: u32| channel_routes.contains(&(client, channel));
        let check = |params: &[u8]| fifo_disable_channels_check(params, &owns, &is_channel);
        let denied = Err(status::INSUFFICIENT_PERMISSIONS);

        // Forwarded: the caller's own channels, over two of its clients.
        let ok = disable_channels_params(
            3,
            &[(MINE, 0x5c00_0010), (MINE, 0x5c00_0011), (MINE_TOO, 0x5c00_0020)],
        );
        assert_eq!(check(&ok), Ok(()));
        // No channel at all (GSP-RM answers that one), and all 64.
        assert_eq!(check(&disable_channels_params(0, &[])), Ok(()));
        let all = [(MINE, 0x5c00_0010); 64];
        assert_eq!(check(&disable_channels_params(64, &all)), Ok(()));
        // Entries past numChannels are not looked at.
        let tail = disable_channels_params(1, &[(MINE, 0x5c00_0010), (OTHER, 0x5c00_0030)]);
        assert_eq!(check(&tail), Ok(()));
        // bDisable, bOnlyDisableScheduling and bRewindGpPut are GSP-RM's to judge.
        let mut flags = ok;
        flags[0] = 0;
        flags[8] = 1;
        flags[9] = 1;
        assert_eq!(check(&flags), Ok(()));

        // Refused: any size but the struct's.
        assert_eq!(check(&ok[..FIFO_DISABLE_CHANNELS_PARAMS_BYTES - 1]), denied);
        let mut long = [0u8; FIFO_DISABLE_CHANNELS_PARAMS_BYTES + 8];
        long[..FIFO_DISABLE_CHANNELS_PARAMS_BYTES].copy_from_slice(&ok);
        assert_eq!(check(&long), denied);
        assert_eq!(check(&[]), denied);
        // A pRunlistPreemptEvent: stock takes one from kernel clients only.
        let mut event = ok;
        wr_u64(&mut event, 16, 0xffff_8880_1234_5678);
        assert_eq!(check(&event), denied);
        wr_u64(&mut event, 16, 1 << 63);
        assert_eq!(check(&event), denied);
        // More than NV2080_CTRL_FIFO_DISABLE_CHANNELS_MAX_ENTRIES channels.
        let mut many = disable_channels_params(64, &all);
        wr_u32(&mut many, 4, 65);
        assert_eq!(check(&many), denied);
        wr_u32(&mut many, 4, u32::MAX);
        assert_eq!(check(&many), denied);
        // A client the caller does not own, even with that client's own channel.
        let foreign = disable_channels_params(2, &[(MINE, 0x5c00_0010), (OTHER, 0x5c00_0030)]);
        assert_eq!(check(&foreign), denied);
        // A handle that is not a channel route of the listed client: another client's channel,
        // the caller's channel under its other client, no handle at all.
        assert_eq!(check(&disable_channels_params(1, &[(MINE, 0x5c00_0030)])), denied);
        assert_eq!(check(&disable_channels_params(1, &[(MINE_TOO, 0x5c00_0010)])), denied);
        assert_eq!(check(&disable_channels_params(1, &[(MINE, 0)])), denied);
        assert_eq!(check(&disable_channels_params(1, &[(0, 0)])), denied);
    }

    /// `compute_policy_local` changes one routing answer and no other. Every command
    /// of the 580 and 615 tables, with the client-object form, an empty block and both timer
    /// clock ids: off, the route is `is_cpu_rm_control_with_params`' own; on, only `0x2080_0194`
    /// moves (GSP-RM to CPU-RM), in the kernel route and in ControlNode's GSP-RM list alike.
    #[test]
    fn compute_policy_local_moves_only_set_compute_policy() {
        use crate::rmapi::gpu::is_gsp_cpu_rm_local_control_with_policy as control_node_local;
        use crate::rmapi::{control_table, control_table_615};
        const SET: u32 = CMD_GPU_SET_COMPUTE_POLICY;
        let mut cmds = std::vec::Vec::new();
        cmds.extend(control_table::METHODS.iter().map(|m| m.id));
        cmds.extend(control_table_615::CONTROLS_615.iter().map(|e| e.id));
        cmds.extend([SET, CMD_GPU_COMPUTE_POLICY, 0x2080_3d55, 0]);
        let mut moved = 0;
        for &cmd in &cmds {
            for params in [&[][..], &[0x14u8; 8][..], &[0x02u8; 264][..]] {
                for (client, object) in [(1u32, 2u32), (5, 5)] {
                    let base = is_cpu_rm_control_with_params(client, object, cmd, params);
                    let off = is_cpu_rm_control_with_policy(client, object, cmd, params, false);
                    let on = is_cpu_rm_control_with_policy(client, object, cmd, params, true);
                    assert_eq!(off, base, "cmd 0x{cmd:x}");
                    assert_eq!(on, base || cmd == SET, "cmd 0x{cmd:x}");
                    moved += usize::from(on != base);
                }
            }
            let off = control_node_local(cmd, false);
            let on = control_node_local(cmd, true);
            assert_eq!(on, off || cmd == SET, "cmd 0x{cmd:x}");
        }
        // SET is in the 580 table, the 615 table and the extra list: 3 x 3 blocks x 1 object
        // form (the client-object form is CPU-RM local anyway).
        assert_eq!(moved, 9);
        assert!(!control_node_local(SET, false));
    }

    #[test]
    fn stage_a_p0_routing_v2_translators_classlist_and_fb_allocator() {
        // P0-10: 0xc561 register window is never mirrored to GSP-RM.
        assert!(!is_mirror_local_alloc_class(0xc561));
        assert!(is_mirror_local_alloc_class(CLASS_DEVICE));
        assert!(is_mirror_local_alloc_class(CLASS_SUBDEVICE));

        // Run 5 + P0-6 CPU-RM local controls.
        for &cmd in &[
            CMD_GPU_COMPUTE_POLICY,
            CMD_GPU_GET_ENGINE_CLASSLIST,
            0x2080_3d01,
            0x2080_3d08,
            0x2080_1801,
            0x2080_1803,
            0x0080_1806,
            0x0080_180d,
            0x003e_0102,
            0x003e_0103,
        ] {
            assert!(
                is_cpu_rm_control_with_params(1, 2, cmd, &[]),
                "cmd 0x{cmd:x} must stay in CPU-RM"
            );
        }

        // compute_policy_local=1: SET_COMPUTE_POLICY_CONFIG joins GET in both
        // CPU-local lists, the kernel route and ControlNode's GSP-RM list. Off (the default),
        // neither list holds SET, which goes to GSP-RM as before; GET is local either way.
        use crate::rmapi::gpu::is_gsp_cpu_rm_local_control_with_policy as control_node_local;
        const SET: u32 = CMD_GPU_SET_COMPUTE_POLICY;
        const GET: u32 = CMD_GPU_COMPUTE_POLICY;
        assert!(!is_cpu_rm_control_with_params(1, 2, SET, &[0; 8]));
        for local in [false, true] {
            let routed_local = is_cpu_rm_control_with_policy(1, 2, SET, &[0; 8], local);
            assert_eq!(routed_local, local);
            assert_eq!(control_node_local(SET, local), local);
            assert!(is_cpu_rm_control_with_policy(1, 2, GET, &[0; 260], local));
            assert!(control_node_local(GET, local));
        }

        // P0-6(a): 0x2080_0124 engine classlist (count query + list fill).
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&1u32.to_le_bytes()); // GR0
        assert_eq!(ga100_engine_classlist_ctrl(&mut p, &mut []), nv_rs_abi::NvStatus::OK);
        assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), 3);
        p[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut out = [0u8; 12];
        assert_eq!(ga100_engine_classlist_ctrl(&mut p, &mut out), nv_rs_abi::NvStatus::OK);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0xc6c0);
        // COPY0 (0x09) -> [0xc6b5]
        let mut pc = [0u8; 16];
        pc[0..4].copy_from_slice(&9u32.to_le_bytes());
        pc[4..8].copy_from_slice(&1u32.to_le_bytes());
        pc[8..16].copy_from_slice(&0x2000u64.to_le_bytes());
        let mut outc = [0u8; 4];
        assert_eq!(ga100_engine_classlist_ctrl(&mut pc, &mut outc), nv_rs_abi::NvStatus::OK);
        assert_eq!(u32::from_le_bytes(outc), 0xc6b5);

        // P0-6(b): 0x0080_1c01 -> 0x0080_1c02 BSP_GET_CAPS_V2 (24 B -> 12 B).
        let mut v2 = [0u8; V2_CTRL_MAX_BYTES];
        let mut bp = [0u8; 24];
        bp[0..4].copy_from_slice(&4u32.to_le_bytes());
        bp[8..16].copy_from_slice(&0x3000u64.to_le_bytes()); // capsTbl non-null
        bp[16..20].copy_from_slice(&2u32.to_le_bytes()); // instanceId = 2
        let mut bn = [0u8; 4];
        assert_eq!(
            v1_ctrl_encode_to_v2(0x0080_1c01, &bp, &bn, &mut v2),
            Some(Ok(V2Encoded::Call { v2_cmd: 0x0080_1c02, v2_len: 12 }))
        );
        assert_eq!(u32::from_le_bytes(v2[8..12].try_into().unwrap()), 2);
        v2[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(v1_ctrl_decode_from_v2(0x0080_1c01, &v2[..12], &mut bp, &mut bn), Ok(()));
        assert_eq!(bn, [0x11, 0x22, 0x33, 0x44]);

        // P0-7: GspFbAllocator contiguous allocation, alignment, non-overlap, free & reuse.
        let mut fb = new_fb();
        assert!(fb.seed_gpu(7, 0x0100_0000, (10u64 << 30) - 1));
        let (a1, s1, _) = fb.alloc(7, 4096, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(s1, 0x1000);
        assert_eq!(a1 & 0xffff, 0);
        let (a2, s2, _) = fb.alloc(7, 4 << 20, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(s2, 4 << 20);
        assert_eq!(a2 & 0x1f_ffff, 0); // 2 MiB aligned
        assert!(a2 >= a1 + s1);
        assert!(fb.free(7, a1));
        let (a3, _, _) = fb.alloc(7, 4096, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(a3, a1); // reused freed slot
    }

    #[test]
    fn rusd_fb_heap_patch_and_cmp170hx_name_polish() {
        // 1) 0x00de controls stay CPU-RM local.
        assert!(is_cpu_rm_control_with_params(1, 2, 0x00de_0001, &[]));
        assert!(is_cpu_rm_control_with_params(1, 2, 0x00de_00ff, &[]));

        // 2) GspFbAllocator::allocated_bytes + patch_fb_info_v2_heap.
        let mut fb = new_fb();
        assert!(fb.seed_gpu(3, 0x0100_0000, (12u64 << 30) - 1));
        assert_eq!(fb.allocated_bytes(3), 0);
        let (a1, _, _) = fb.alloc(3, 4 << 20, 0, FB_TAG_FOREIGN).unwrap();
        let (a2, _, _) = fb.alloc(3, 8 << 20, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(fb.allocated_bytes(3), 12 << 20);
        assert!(fb.free(3, a1));
        assert_eq!(fb.allocated_bytes(3), 8 << 20);
        assert!(fb.free(3, a2));
        assert_eq!(fb.allocated_bytes(3), 0);

        let mut fbi = [0u8; 4 + 4 * 8];
        wr_u32(&mut fbi, 0, 4);
        wr_u32(&mut fbi, 4, 0x08); // RAM_SIZE
        wr_u32(&mut fbi, 8, 12 * 1024 * 1024);
        wr_u32(&mut fbi, 12, 0x09); // HEAP_SIZE
        wr_u32(&mut fbi, 16, 260 * 1024);
        wr_u32(&mut fbi, 20, 0x16); // HEAP_FREE
        wr_u32(&mut fbi, 24, 100 * 1024);
        wr_u32(&mut fbi, 28, 0x05); // BAR1_SIZE (untouched)
        wr_u32(&mut fbi, 32, 16 * 1024 * 1024);
        let usable = 11_900_000u32;
        let free = 11_800_000u32;
        assert!(patch_fb_info_v2_heap(&mut fbi, usable, free));
        assert_eq!(rd_u32(&fbi, 8), 12 * 1024 * 1024);
        assert_eq!(rd_u32(&fbi, 16), usable);
        assert_eq!(rd_u32(&fbi, 24), free);
        assert_eq!(rd_u32(&fbi, 32), 16 * 1024 * 1024);

        // Clamps usable <= ram_size and free <= total.
        assert!(patch_fb_info_v2_heap(&mut fbi, 20 * 1024 * 1024, 25 * 1024 * 1024));
        assert_eq!(rd_u32(&fbi, 16), 12 * 1024 * 1024);
        assert_eq!(rd_u32(&fbi, 24), 12 * 1024 * 1024);

        // 3) CMP 170HX name polish (ASCII flags=0 and UTF-16LE flags=1).
        let cmp_pci = (0x2082u32 << 16) | 0x10de;
        let a100_pci = (0x20b0u32 << 16) | 0x10de;
        let mut ascii = [0u8; 260];
        let generic = b"NVIDIA Graphics Device";
        ascii[4..4 + generic.len()].copy_from_slice(generic);
        assert!(!polish_cmp170hx_name_string(a100_pci, &mut ascii));
        assert!(polish_cmp170hx_name_string(cmp_pci, &mut ascii));
        assert_eq!(&ascii[4..4 + 16], b"NVIDIA CMP 170HX");
        assert_eq!(ascii[4 + 16], 0);
        assert_eq!(ascii[4 + 21], 0);

        let mut uni = [0u8; 260];
        wr_u32(&mut uni, 0, 1); // UNICODE UTF-16LE
        for (idx, &b) in generic.iter().enumerate() {
            uni[4 + idx * 2] = b;
        }
        assert!(polish_cmp170hx_name_string(cmp_pci, &mut uni));
        let expected = b"NVIDIA CMP 170HX";
        for (idx, &b) in expected.iter().enumerate() {
            assert_eq!(uni[4 + idx * 2], b);
            assert_eq!(uni[4 + idx * 2 + 1], 0);
        }
        assert_eq!(uni[4 + expected.len() * 2], 0);
        assert_eq!(uni[4 + expected.len() * 2 + 1], 0);
        assert_eq!(uni[4 + generic.len() * 2 - 2], 0);
    }

    #[test]
    fn third_party_p2p_and_mirrored_vaspace_routing() {
        assert!(is_mirror_local_alloc_class(CLASS_FERMI_VASPACE_A));
        assert!(!is_mirror_local_alloc_class(CLASS_THIRD_PARTY_P2P));
        assert!(!is_mirror_local_alloc_class(CLASS_P2P));
        for &cmd in &[0x503c_0102u32, 0x503c_0103, 0x503c_0104, 0x503c_0105, 0x503b_0101] {
            assert!(
                is_cpu_rm_control_with_params(1, 2, cmd, &[]),
                "cmd 0x{cmd:x} must stay CPU-RM local"
            );
        }
        let mut tbl = new_rt();
        assert!(tbl.track_memory(GspMemoryMeta {
            client: 1,
            object: 0x4001,
            gpu_id: 9,
            class: 0x40,
            is_video: true,
            gpu_cacheable: true,
            gsp_registered: true,
            pte_kind: 0x06,
            phys_or_token: 0x20_0000,
            bar1_offset: 0x20_0000,
            size: 0x10_0000,
            p2p_owner: 0,
            h_device: 0,
            os02_flags: 0,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        }));
        tbl.lookup_memory_mut(1, 0x4001).unwrap().p2p_owner = 0x503c_0001;
        assert_eq!(tbl.lookup_memory(1, 0x4001).unwrap().p2p_owner, 0x503c_0001);
        tbl.clear_p2p_owner(1, 0x503c_0001);
        assert_eq!(tbl.lookup_memory(1, 0x4001).unwrap().p2p_owner, 0);
    }

    #[test]
    fn gsp_addr_space_type_and_surface_info_for_tracked_vidmem() {
        let mut tbl = new_rt();
        let cli = 0xc1d0_0001;
        let vid = 0x5c00_0015;
        let sys = 0x5c00_0016;
        let virt = 0x5c00_0017;
        assert!(tbl.track_memory(GspMemoryMeta {
            client: cli,
            object: vid,
            gpu_id: 9,
            class: 0x40,
            is_video: true,
            gpu_cacheable: true,
            gsp_registered: true,
            pte_kind: 0x06,
            phys_or_token: 0x0100_0000,
            bar1_offset: 0x0100_0000,
            size: 0x0040_0000, // 4 MiB = 1024 4K pages
            p2p_owner: 0,
            h_device: 0,
            os02_flags: 0,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        }));
        assert!(tbl.track_memory(GspMemoryMeta {
            client: cli,
            object: sys,
            gpu_id: 9,
            class: 0x3e,
            is_video: false,
            gpu_cacheable: false,
            gsp_registered: true,
            pte_kind: 0,
            phys_or_token: 42,
            bar1_offset: 0,
            size: 0x2000,
            p2p_owner: 0,
            h_device: 0,
            os02_flags: 0,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        }));
        assert!(tbl.track_object(cli, virt, 9, CLASS_NV50_MEMORY_VIRTUAL));

        // 0x0000_0d01 on GSP vidmem -> ADDR_SPACE_FBMEM (2)
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&vid.to_le_bytes());
        assert_eq!(gsp_addr_space_type_ctrl(&tbl, cli, &mut p), Some(NvStatus::OK));
        assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 2);

        // 0x0000_0d01 on GSP sysmem -> ADDR_SPACE_SYSMEM (1)
        p[0..4].copy_from_slice(&sys.to_le_bytes());
        p[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(gsp_addr_space_type_ctrl(&tbl, cli, &mut p), Some(NvStatus::OK));
        assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 1);

        // 0x0000_0d01 on GSP virtual 0x50a0 -> INVALID_ARGUMENT
        p[0..4].copy_from_slice(&virt.to_le_bytes());
        assert_eq!(
            gsp_addr_space_type_ctrl(&tbl, cli, &mut p),
            Some(crate::rmapi::status::INVALID_ARGUMENT)
        );

        // 0x0000_0d01 on untracked local object (e.g. 0xc461 / 0xde) -> None (fall through to CPU-RM)
        p[0..4].copy_from_slice(&0x5c00_9999u32.to_le_bytes());
        assert_eq!(gsp_addr_space_type_ctrl(&tbl, cli, &mut p), None);

        // 0x0041_0110 on GSP vidmem -> populates indices 1, 2, 3, 5, 7, 8, 9
        let meta = tbl.lookup_memory(cli, vid).unwrap();
        let mut sp = [0u8; 16];
        sp[0..4].copy_from_slice(&7u32.to_le_bytes());
        sp[8..16].copy_from_slice(&0x7fff_0000u64.to_le_bytes());
        let mut nested = [0u8; 7 * 8];
        for (i, idx) in [1u32, 2, 3, 5, 7, 8, 9].iter().enumerate() {
            nested[i * 8..i * 8 + 4].copy_from_slice(&idx.to_le_bytes());
        }
        assert_eq!(gsp_mem_surface_info_ctrl(&meta, &sp, &mut nested), NvStatus::OK);
        let vals: [u32; 7] = core::array::from_fn(|i| {
            u32::from_le_bytes(nested[i * 8 + 4..i * 8 + 8].try_into().unwrap())
        });
        assert_eq!(vals, [0, 0x0040_0000, 0, 0, 1024, 0, 2]);
    }

    #[test]
    fn gsp_fifo_channellist_resolves_tracked_channels() {
        let mut tbl = new_rt();
        let cli = 0xc1d0_0001;
        let ch1 = 0x5c00_001a;
        let ch2 = 0x5c00_002b;
        assert!(tbl.track_channel(GspChannelMeta {
            client: cli,
            object: ch1,
            gpu_id: 9,
            class: 0xc56f,
            tsg_handle: 0x5c00_0010,
            vaspace_handle: 0x5c00_0008,
            engine_type: 1,
            runlist_id: 0,
            chid: 7,
            inst_phys: 0x100_0000,
            h_object_error: 0,
            work_submit_notif_index: 0,
            ..GspChannelMeta::EMPTY
        }));
        assert!(tbl.track_channel(GspChannelMeta {
            client: cli,
            object: ch2,
            gpu_id: 9,
            class: 0xc56f,
            tsg_handle: 0x5c00_0010,
            vaspace_handle: 0x5c00_0008,
            engine_type: 1,
            runlist_id: 0,
            chid: 19,
            inst_phys: 0x100_2000,
            h_object_error: 0,
            work_submit_notif_index: 0,
            ..GspChannelMeta::EMPTY
        }));

        // Fault-packet instance pointers resolve to the channel on that GPU only.
        assert_eq!(tbl.channel_by_instance(9, 0x100_2000).map(|c| c.chid), Some(19));
        assert_eq!(tbl.channel_by_instance(9, 0x100_0000).map(|c| c.object), Some(ch1));
        assert!(tbl.channel_by_instance(8, 0x100_2000).is_none());
        assert!(tbl.channel_by_instance(9, 0x100_4000).is_none());
        assert!(tbl.channel_by_instance(9, 0).is_none());
        // Same number in the other aperture (VRAM-slab offset versus session-DMA address): the
        // caller's aperture check picks the right one, not merely the first numeric match.
        let ch3 = 0x5c00_003c;
        assert!(tbl.track_channel(GspChannelMeta {
            client: cli,
            object: ch3,
            gpu_id: 9,
            class: 0xc56f,
            chid: 23,
            inst_phys: 0x100_0000,
            dma_inst: 0x77,
            ..GspChannelMeta::EMPTY
        }));
        assert_eq!(
            tbl.channel_by_instance_matching(9, 0x100_0000, |c| c.dma_inst == 0x77)
                .map(|c| c.object),
            Some(ch3)
        );
        assert_eq!(
            tbl.channel_by_instance_matching(9, 0x100_0000, |c| c.dma_inst != 0x77)
                .map(|c| c.object),
            Some(ch1)
        );
        assert!(tbl
            .channel_by_instance_matching(9, 0x100_0000, |_| false)
            .is_none());
        tbl.remove_object(cli, ch3);

        // 1 tracked channel
        let mut p1 = [0u8; 24];
        p1[0..4].copy_from_slice(&1u32.to_le_bytes());
        let mut n1 = ch1.to_le_bytes();
        assert_eq!(gsp_fifo_channellist_ctrl(&tbl, cli, &p1, &mut n1), NvStatus::OK);
        assert_eq!(u32::from_le_bytes(n1), 7);

        // 2 tracked channels
        let mut p2 = [0u8; 24];
        p2[0..4].copy_from_slice(&2u32.to_le_bytes());
        let mut n2 = [0u8; 8];
        n2[0..4].copy_from_slice(&ch1.to_le_bytes());
        n2[4..8].copy_from_slice(&ch2.to_le_bytes());
        assert_eq!(gsp_fifo_channellist_ctrl(&tbl, cli, &p2, &mut n2), NvStatus::OK);
        assert_eq!(u32::from_le_bytes(n2[0..4].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(n2[4..8].try_into().unwrap()), 19);

        // num == 0 -> OK
        let p0 = [0u8; 24];
        assert_eq!(gsp_fifo_channellist_ctrl(&tbl, cli, &p0, &mut []), NvStatus::OK);

        // No nested buffer (null pChannelHandleList / pChannelList: no adapter plan).
        assert_eq!(
            gsp_fifo_channellist_ctrl(&tbl, cli, &p1, &mut []),
            crate::rmapi::status::INVALID_ARGUMENT
        );

        // Unknown handle -> INVALID_OBJECT_HANDLE
        let mut nu = 0x5c00_dead_u32.to_le_bytes();
        assert_eq!(
            gsp_fifo_channellist_ctrl(&tbl, cli, &p1, &mut nu),
            crate::rmapi::status::INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn run11_ce_all_caps_gr_ctx_size_83de_and_cuda_limit() {
        // Fix 1: patch_ce_all_caps_present populates bitmask for non-zero capsTbl entries when present == 0
        let mut ce = [0u8; 136];
        ce[0] = 0xe1;
        ce[1] = 0x03; // CE 0
        ce[2] = 0xe1;
        ce[3] = 0x03; // CE 1
        ce[4] = 0xe0;
        ce[5] = 0x03; // CE 2
        ce[18] = 0xe0;
        ce[19] = 0x03; // CE 9
        patch_ce_all_caps_present(&mut ce);
        assert_eq!(rd_u64(&ce, 128), (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << 9));

        // Existing non-zero present mask is left untouched
        wr_u64(&mut ce, 128, 0x0000_0005);
        patch_ce_all_caps_present(&mut ce);
        assert_eq!(rd_u64(&ce, 128), 0x0000_0005);

        // Fix 2: sum_gr_ctx_buffer_size matches kernel_graphics.c:4170-4186
        let mut gr = [0u8; 0x10 + 3 * 0x50];
        assert_eq!(sum_gr_ctx_buffer_size(&gr), None); // count == 0
        wr_u32(&mut gr, 0x08, 3);
        // Entry 0: align 0x10000, size 0x12000 -> +0x10000 (new align) + 0x20000 = 0x30000
        wr_u64(&mut gr, 0x10, 0x1_0000);
        wr_u64(&mut gr, 0x18, 0x1_2000);
        // Entry 1: align 0x10000 (same), size 0x10000 -> +0x10000 = 0x40000
        wr_u64(&mut gr, 0x60, 0x1_0000);
        wr_u64(&mut gr, 0x68, 0x1_0000);
        // Entry 2: align 0x1000 (changed), size 0x500 -> +0x1000 + 0x1000 = 0x42000
        wr_u64(&mut gr, 0xb0, 0x1000);
        wr_u64(&mut gr, 0xb8, 0x0500);
        assert_eq!(sum_gr_ctx_buffer_size(&gr), Some(0x4_2000));

        // Non-power-of-two alignment check
        let mut gr2 = [0u8; 0x10 + 0x50];
        wr_u32(&mut gr2, 0x08, 1);
        wr_u64(&mut gr2, 0x10, 0x3000);
        wr_u64(&mut gr2, 0x18, 0x4000);
        assert_eq!(sum_gr_ctx_buffer_size(&gr2), Some(0x3000 + 0x6000));

        // Fix 3: flat 0x83de_0309 allowed, only the 4 pointer-bearing 0x83de commands blocked
        assert!(!is_untranslated_pointer_control(0x83de_0309));
        assert!(!is_untranslated_pointer_control(0x83de_030c));
        for &blocked in &[0x83de_0315u32, 0x83de_0316, 0x83de_0326, 0x83de_0327] {
            assert!(
                is_untranslated_pointer_control(blocked),
                "0x{blocked:x} must stay blocked"
            );
        }

        // Fix 4: 0x0080_1909 routed to CPU-RM
        assert!(is_cpu_rm_control_with_params(1, 2, CMD_PERF_SET_CUDA_LIMIT, &[1]));
    }

    #[test]
    fn route_table_tracks_lazy_memory_registration_metadata() {
        let mut rt = new_rt();
        assert!(rt.track_object(0xc1d0_0001, 0x40_0001, 0x200, 0x40));
        assert!(rt.track_memory(GspMemoryMeta {
            client: 0xc1d0_0001,
            object: 0x40_0001,
            gpu_id: 0x200,
            class: 0x40,
            is_video: true,
            gpu_cacheable: true,
            gsp_registered: false,
            pte_kind: 6,
            phys_or_token: 0x20_0000,
            bar1_offset: 0x20_0000,
            size: 0x10_0000,
            p2p_owner: 0,
            h_device: 0xde00_0001,
            os02_flags: 0x4000_0200,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        }));
        let meta = rt.lookup_memory(0xc1d0_0001, 0x40_0001).unwrap();
        assert!(!meta.gsp_registered);
        assert_eq!(meta.h_device, 0xde00_0001);
        assert_eq!(meta.os02_flags, 0x4000_0200);
        rt.lookup_memory_mut(0xc1d0_0001, 0x40_0001)
            .unwrap()
            .gsp_registered = true;
        assert!(rt.lookup_memory(0xc1d0_0001, 0x40_0001).unwrap().gsp_registered);
    }

    #[test]
    fn fb_allocator_pin_defers_reclamation_until_last_unpin() {
        let mut fb = new_fb();
        assert!(fb.seed_gpu(0x200, 0x0, 0x00ff_ffff));
        let (base, size, _) = fb
            .alloc(0x200, 0x10_0000, 0, FB_TAG_FOREIGN)
            .expect("first alloc");
        assert_eq!(fb.allocated_bytes(0x200), size);

        // Pin twice (e.g. channel USERD + UVM external map).
        assert!(fb.pin(0x200, base));
        assert!(fb.pin(0x200, base));
        assert!(fb.is_pinned(0x200, base));

        // RM handle free defers reclamation while pins > 0.
        assert_eq!(fb.release_or_defer(0x200, base), FbRelease::Deferred);
        // Repeated release_or_defer is idempotent.
        assert_eq!(fb.release_or_defer(0x200, base), FbRelease::Deferred);
        // Range remains reserved: a new allocation cannot overlap `base`.
        let (base2, _size2, _) = fb
            .alloc(0x200, 0x10_0000, 0, FB_TAG_FOREIGN)
            .expect("second alloc");
        assert!(base2 >= base + size);

        // First unpin keeps it reserved.
        assert_eq!(fb.unpin(0x200, base), FbUnpin::Held);
        assert!(fb.is_pinned(0x200, base));

        // Second unpin drops the last pin and releases the deferred extent.
        assert_eq!(fb.unpin(0x200, base), FbUnpin::Release(size));
        assert!(!fb.is_pinned(0x200, base));
        assert_eq!(fb.unpin(0x200, base), FbUnpin::NotFound);

        // Now `base` is reusable.
        let (base3, _, _) = fb
            .alloc(0x200, 0x10_0000, 0, FB_TAG_FOREIGN)
            .expect("reused alloc");
        assert_eq!(base3, base);

        // Normal order: pin, unpin while RM handle still alive, then release_or_defer frees immediately.
        assert!(fb.pin(0x200, base3));
        assert_eq!(fb.unpin(0x200, base3), FbUnpin::Held);
        assert_eq!(fb.release_or_defer(0x200, base3), FbRelease::Free(size));
    }

    #[test]
    fn fifo_device_info_table_and_work_submit_token_encoding() {
        assert_eq!(DEFAULT_WORK_SUBMIT_NOTIF_INDEX, 1);
        assert_eq!(encode_ga100_work_submit_token(0, 7), 0x0000_0007);
        assert_eq!(encode_ga100_work_submit_token(1, 0x2a), 0x0001_002a);
        assert_eq!(encode_ga100_work_submit_token(0xff, 0xffff), 0x007f_0fff);
        assert_eq!(decode_ga100_work_submit_token(0x0001_002a), (1, 0x2a));
        assert_eq!(decode_ga100_work_submit_token(0x0000_0007), (0, 7));

        let mut buf = [0u8; 3212];
        wr_u32(&mut buf, 0, 0); // baseIndex
        wr_u32(&mut buf, 4, 4); // numEntries
        buf[8] = 1; // bMore = true

        // Entry 0: GR0 (rm_eng=1) -> runlist 0 (host-driven)
        let e0 = 12;
        wr_u32(&mut buf, e0 + 2 * 4, 1);
        wr_u32(&mut buf, e0 + 3 * 4, 0);
        wr_u32(&mut buf, e0 + 12 * 4, 1);

        // Entry 1: COPY0 (rm_eng=9) -> runlist 1 (host-driven)
        let e1 = 12 + 100;
        wr_u32(&mut buf, e1 + 2 * 4, 9);
        wr_u32(&mut buf, e1 + 3 * 4, 1);
        wr_u32(&mut buf, e1 + 12 * 4, 1);

        // Entry 2: non-host-driven engine (engineData[12] == 0) -> skipped
        let e2 = 12 + 200;
        wr_u32(&mut buf, e2 + 2 * 4, 15);
        wr_u32(&mut buf, e2 + 3 * 4, 5);
        wr_u32(&mut buf, e2 + 12 * 4, 0);

        // Entry 3: out-of-range rm_eng (64) -> skipped
        let e3 = 12 + 300;
        wr_u32(&mut buf, e3 + 2 * 4, 64);
        wr_u32(&mut buf, e3 + 3 * 4, 2);
        wr_u32(&mut buf, e3 + 12 * 4, 1);

        let mut map = [0xffu8; 64];
        let (mapped, more) = parse_fifo_device_info_table(&buf, &mut map);
        assert_eq!(mapped, 2);
        assert!(more);
        assert_eq!(map[1], 0);
        assert_eq!(map[9], 1);
        assert_eq!(map[15], 0xff);
    }

    #[test]
    fn fb_allocator_spans_100pct_usable_vram_and_exceeds_95pct() {
        // 10 GiB CMP 170HX usable region (excluding top 256 MiB GSP/WPR2 carveout)
        let usable_10g = (10u64 << 30) - (256u64 << 20);
        let mut fb = new_fb();
        assert!(fb.seed_gpu(1, 0, usable_10g - 1));
        let (start, end) = fb.region(1).unwrap();
        assert_eq!(start, 2u64 << 20);
        assert_eq!(end, usable_10g);
        let total = fb.total_bytes(1);
        assert_eq!(total, usable_10g - (2u64 << 20));
        assert_eq!(fb.free_bytes(1), total);
        assert_eq!(fb.free_extent_count(1), 1);

        // Allocate >95% of usable VRAM in a single contiguous 9.5 GiB allocation
        // (tests 512 MiB -> 2 MiB fallback so a single huge model buffer fits).
        let big_req = 9728u64 << 20; // 9.5 GiB (~97.4% of 9.75 GiB usable)
        let (base, sz, _) = fb
            .alloc(1, big_req, 0, FB_TAG_FOREIGN)
            .expect("9.5 GiB allocation must succeed");
        assert_eq!(base, 2u64 << 20);
        assert_eq!(sz, big_req);
        assert_eq!(fb.allocated_bytes(1), big_req);
        assert_eq!(fb.free_bytes(1), total - big_req);
        assert!(fb.free(1, base));
        assert_eq!(fb.allocated_bytes(1), 0);
        assert_eq!(fb.free_bytes(1), total);
        assert_eq!(fb.free_extent_count(1), 1);

        // 80 GiB CMP 170HX usable region: allocate 78 GiB (>97.5% of usable VRAM) in 512 MiB slabs.
        let usable_80g = (80u64 << 30) - (320u64 << 20);
        assert!(fb.seed_gpu(2, 0, usable_80g - 1));
        let mut bases = [0u64; 156];
        let mut i = 0usize;
        while i < 156 {
            let (b, s, _) = fb
                .alloc(2, 512u64 << 20, 0, FB_TAG_FOREIGN)
                .expect("512 MiB slab");
            assert_eq!(s, 512u64 << 20);
            assert_eq!(b & ((512u64 << 20) - 1), 0, "512 MiB alignment expected");
            bases[i] = b;
            i += 1;
        }
        assert_eq!(fb.allocated_bytes(2), 78u64 << 30);
        // Bottom [2 MiB, 512 MiB) hole is still usable for < 512 MiB allocations!
        let (lo_b, lo_s, _) = fb
            .alloc(2, 500u64 << 20, 0, FB_TAG_FOREIGN)
            .expect("bottom 500 MiB fits");
        assert_eq!(lo_b, 2u64 << 20);
        assert_eq!(lo_s, 500u64 << 20);
        let pct_x1000 = fb.allocated_bytes(2) * 1000 / fb.total_bytes(2);
        assert!(pct_x1000 > 980, "expected >98% VRAM utilization, got {pct_x1000}/1000");

        assert!(fb.free(2, lo_b));
        for b in bases {
            assert!(fb.free(2, b));
        }
        assert_eq!(fb.allocated_bytes(2), 0);
        assert_eq!(fb.free_bytes(2), fb.total_bytes(2));
        assert_eq!(fb.free_extent_count(2), 1);
    }

    #[test]
    fn fb_allocator_alignment_contiguous_placement_and_coalescing() {
        let mut fb = new_fb();
        assert!(fb.seed_gpu(10, 0, (4u64 << 30) - 1));

        // Consecutive 256 MiB buffers must land back-to-back, 2 MiB-aligned (HBM2e copy_v4_256m win).
        let (d_src, s_src, _) = fb.alloc(10, 256u64 << 20, 0, FB_TAG_FOREIGN).unwrap();
        let (d_dst, s_dst, _) = fb.alloc(10, 256u64 << 20, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(d_src, 2u64 << 20);
        assert_eq!(d_dst, d_src + s_src);
        assert_eq!(d_src & ((2u64 << 20) - 1), 0);
        assert_eq!(d_dst & ((2u64 << 20) - 1), 0);
        assert_eq!(s_dst, 256u64 << 20);

        // Next 512 MiB allocation aligns up to 512 MiB boundary, splitting a prefix free extent.
        let (h512, _, _) = fb.alloc(10, 512u64 << 20, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(h512 & ((512u64 << 20) - 1), 0);
        assert_eq!(h512, 1u64 << 30); // [514M, 1024M) left free in middle, [1536M, 4096M) at top
        assert_eq!(fb.free_extent_count(10), 2);

        // Small (< 2 MiB) alloc uses 64 KiB alignment in the lowest free extent.
        let (small1, sz1, _) = fb.alloc(10, 4096, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!(sz1, 4096);
        assert_eq!(small1 & 0xffff, 0);
        assert_eq!(small1, d_dst + s_dst);

        // Freeing adjacent blocks merges left, right, and both sides back to 1 extent.
        assert!(fb.free(10, d_src)); // left of d_dst
        assert!(fb.free(10, small1)); // right of d_dst (merges into [514M, 1024M))
        assert!(fb.free(10, d_dst)); // bridges left and right -> [2M, 1024M)
        assert_eq!(fb.free_extent_count(10), 2);
        assert!(fb.free(10, h512)); // merges everything back to 1 extent!
        assert_eq!(fb.free_extent_count(10), 1);
        assert_eq!(fb.free_bytes(10), fb.total_bytes(10));
    }

    #[test]
    fn fb_allocator_fragmentation_recovery_2048_allocs_and_multigpu_purge() {
        let mut fb = new_fb();
        // Seed GPU 1 (8 GiB) and GPU 2 (2 GiB)
        assert!(fb.seed_gpu(1, 0, (8u64 << 30) - 1));
        assert!(fb.seed_gpu(2, 0, (2u64 << 30) - 1));

        // Put 32 allocs on GPU 2 to verify purge_gpu(1) leaves GPU 2 untouched across hash shifts.
        let mut g2_bases = [0u64; 32];
        for slot in &mut g2_bases {
            let (b, _, _) = fb.alloc(2, 2u64 << 20, 0, FB_TAG_FOREIGN).unwrap();
            *slot = b;
        }

        // Fill remaining capacity up to MAX_GSP_FB_ALLOCS (2048 total live allocs).
        const TARGET_G1: usize = MAX_GSP_FB_ALLOCS - 32;
        let mut g1_bases = [0u64; TARGET_G1];
        for slot in &mut g1_bases {
            let (b, _, _) = fb
                .alloc(1, 64u64 << 10, 0, FB_TAG_FOREIGN)
                .expect("must support 2048 live allocs");
            *slot = b;
        }
        assert_eq!(fb.alloc_count(1), TARGET_G1);
        assert_eq!(fb.alloc_count(2), 32);
        // 2049th allocation hits table cap cleanly without panicking.
        assert!(fb.alloc(1, 64u64 << 10, 0, FB_TAG_FOREIGN).is_none());

        // Checkerboard free every even entry on GPU 1 -> creates ~1008 disjoint free extents.
        let mut i = 0usize;
        while i < g1_bases.len() {
            assert!(fb.free(1, g1_bases[i]));
            i += 2;
        }
        assert!(fb.free_extent_count(1) >= 1000);

        // Free remaining odd entries -> coalesces 100% back into 1 contiguous extent.
        let mut j = 1usize;
        while j < g1_bases.len() {
            assert!(fb.free(1, g1_bases[j]));
            j += 2;
        }
        assert_eq!(fb.alloc_count(1), 0);
        assert_eq!(fb.free_extent_count(1), 1);
        assert_eq!(fb.free_bytes(1), fb.total_bytes(1));

        // Full 7.5 GiB allocation now succeeds after complete defragmentation.
        let (big, _, _) = fb
            .alloc(1, 7680u64 << 20, 0, FB_TAG_FOREIGN)
            .expect("post-coalesce 7.5 GiB");
        assert!(fb.pin(1, big));
        assert_eq!(fb.release_or_defer(1, big), FbRelease::Deferred);
        assert_eq!(fb.allocated_bytes(1), 7680u64 << 20);
        assert_eq!(fb.unpin(1, big), FbUnpin::Release(7680u64 << 20));
        assert_eq!(fb.allocated_bytes(1), 0);
        assert_eq!(fb.free_extent_count(1), 1);

        // Re-populate GPU 1, then purge_gpu(1) and verify GPU 2 entries remain 100% intact.
        for _ in 0..64 {
            assert!(fb.alloc(1, 1u64 << 20, 0, FB_TAG_FOREIGN).is_some());
        }
        fb.purge_gpu(1);
        assert!(fb.region(1).is_none());
        assert_eq!(fb.alloc_count(1), 0);
        assert_eq!(fb.alloc_count(2), 32);
        for b in g2_bases {
            assert!(fb.pin(2, b));
            assert!(fb.is_pinned(2, b));
            assert_eq!(fb.unpin(2, b), FbUnpin::Held);
            assert!(fb.free(2, b));
        }
        assert_eq!(fb.alloc_count(2), 0);
        assert_eq!(fb.free_extent_count(2), 1);
        fb.clear_all();
        assert!(fb.region(2).is_none());
    }

    // Owner tokens as nv_rs_rmapi_file context addresses look (any value but 0 / u64::MAX).
    // The `fb_owner_tags_*` tests check the v1 owner rule, so they run with the opt-in
    // (`set_owner_reuse(true)`, module parameter `vram_scrub_unsafe_owner_reuse`); the
    // `fb_v2_*` tests check the default.
    const OWNER_A: u64 = 0xffff_8881_0000_1000;
    const OWNER_B: u64 = 0xffff_8881_0000_2000;
    const OWNER_C: u64 = 0xffff_8881_0000_3000;
    const OWNER_D: u64 = 0xffff_8881_0000_4000;

    fn fb_bytes_balance(fb: &GspFbAllocator, gpu: u32) -> bool {
        fb.free_bytes(gpu) + fb.allocated_bytes(gpu) == fb.total_bytes(gpu)
    }

    #[test]
    fn fb_owner_tags_seed_is_foreign_and_tag_rules() {
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        // (f) A new seed never trusts old FB.
        assert_eq!(fb.free_tag_at(5, 2u64 << 20), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(5, (1u64 << 30) - 4096), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.touched_end(5), 2u64 << 20);
        let (a, s, src) = fb.alloc(5, 4 << 20, 0, OWNER_A).unwrap();
        assert_eq!((a, src), (2u64 << 20, FB_TAG_FOREIGN));
        assert!(fb_needs_scrub(OWNER_A, src));
        assert_eq!(fb.alloc_tag(5, a), Some(OWNER_A));
        assert_eq!(fb.touched_end(5), a + s);
        // Reseeding an empty region forgets the owner's bytes: FOREIGN again, nothing touched.
        assert!(fb.free(5, a));
        assert_eq!(fb.free_tag_at(5, a), Some(OWNER_A));
        assert_eq!(fb.free_extent_count(5), 2);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        assert_eq!(fb.free_extent_count(5), 1);
        assert_eq!(fb.free_tag_at(5, a), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.touched_end(5), 2u64 << 20);
        // Growing a live region adds FOREIGN space.
        let (k, _, _) = fb.alloc(5, 4096, 0, FB_TAG_FOREIGN).unwrap();
        assert!(fb.seed_gpu(5, 0, (2u64 << 30) - 1));
        assert_eq!(fb.free_tag_at(5, (2u64 << 30) - 4096), Some(FB_TAG_FOREIGN));
        assert!(fb.free(5, k));
        // An owner value of 0 can never mint CLEAN memory.
        let (z, _, _) = fb.alloc(5, 4096, 0, FB_TAG_CLEAN).unwrap();
        assert_eq!(fb.alloc_tag(5, z), Some(FB_TAG_FOREIGN));
        assert!(fb_bytes_balance(&fb, 5));

        assert!(!fb_needs_scrub(OWNER_A, OWNER_A));
        assert!(!fb_needs_scrub(OWNER_A, FB_TAG_CLEAN));
        assert!(fb_needs_scrub(OWNER_A, OWNER_B));
        assert!(fb_needs_scrub(OWNER_A, FB_TAG_FOREIGN));
        assert!(fb_needs_scrub(FB_TAG_FOREIGN, FB_TAG_FOREIGN));
        assert!(fb_needs_scrub(FB_TAG_CLEAN, OWNER_B));
        assert_eq!(tag_join(OWNER_A, OWNER_A), OWNER_A);
        assert_eq!(tag_join(FB_TAG_CLEAN, OWNER_A), OWNER_A);
        assert_eq!(tag_join(OWNER_B, FB_TAG_CLEAN), OWNER_B);
        assert_eq!(tag_join(OWNER_A, OWNER_B), FB_TAG_FOREIGN);
        assert_eq!(tag_join(OWNER_A, FB_TAG_FOREIGN), FB_TAG_FOREIGN);
        assert_eq!(tag_join(FB_TAG_CLEAN, FB_TAG_CLEAN), FB_TAG_CLEAN);
    }

    #[test]
    fn fb_owner_tags_same_owner_reuse_skips_scrub_other_owner_scrubs() {
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        let (a, sa, src_a) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap();
        let (b, _, src_b) = fb.alloc(5, 8 << 20, 0, OWNER_B).unwrap();
        assert_eq!((src_a, src_b), (FB_TAG_FOREIGN, FB_TAG_FOREIGN));
        assert_eq!(b, a + sa);
        // (a) The same owner gets its own freed range back, same base, no scrub.
        assert!(fb.free(5, a));
        assert_eq!(fb.free_tag_at(5, a), Some(OWNER_A));
        let (a2, _, src2) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap();
        assert_eq!((a2, src2), (a, OWNER_A));
        assert!(!fb_needs_scrub(OWNER_A, src2));
        // (b) Another owner reaching it gets src_tag != owner and must scrub.
        assert!(fb.free(5, a2));
        let (c, _, src_c) = fb.alloc(5, 8 << 20, 0, OWNER_C).unwrap();
        assert_eq!((c, src_c), (a, OWNER_A));
        assert!(fb_needs_scrub(OWNER_C, src_c));
        assert_eq!(fb.alloc_tag(5, c), Some(OWNER_C));
        // Rollback/scrub-failure path: retag FOREIGN before the free so nobody inherits it.
        assert!(fb.set_tag(5, c, FB_TAG_FOREIGN));
        assert!(fb.free(5, c));
        assert_eq!(fb.free_tag_at(5, c), Some(FB_TAG_FOREIGN));
        let (c2, _, src_c2) = fb.alloc(5, 8 << 20, 0, OWNER_C).unwrap();
        assert_eq!((c2, src_c2), (c, FB_TAG_FOREIGN));
        assert!(!fb.set_tag(5, c2 + 4096, OWNER_C));
        assert!(fb_bytes_balance(&fb, 5));
    }

    #[test]
    fn fb_owner_tags_preference_order_inside_alignment_tiers() {
        // Region [2M, 2M + 128K): small enough that every candidate is visible.
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(9, 0, (2u64 << 20) + (128u64 << 10) - 1));
        let base = 2u64 << 20;
        let k1 = fb.alloc(9, 4096, 0, FB_TAG_FOREIGN).unwrap().0;
        let k2 = fb.alloc(9, 4096, 0, FB_TAG_FOREIGN).unwrap().0;
        assert_eq!((k1, k2), (base, base + 0x1_0000));
        // No 64K-aligned 60K slot is left, so A lands in the 4K tier at base + 4K.
        let (a, _, src) = fb.alloc(9, 60 << 10, 0, OWNER_A).unwrap();
        assert_eq!((a, src), (base + 0x1000, FB_TAG_FOREIGN));
        assert!(fb.free(9, a));
        // FOREIGN memory now sits right below A's own extent [base + 4K, base + 64K).
        assert!(fb.free(9, k1));
        assert_eq!(fb.free_tag_at(9, base), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(9, base + 0x1000), Some(OWNER_A));
        // A 4K request tries the 64K tier first: `base` (FOREIGN) fits at 64K alignment and
        // A's extent does not, so the tier outranks the owner preference.
        let (a2, _, src2) = fb.alloc(9, 4096, 0x1000, OWNER_A).unwrap();
        assert_eq!((a2, src2), (base, FB_TAG_FOREIGN));
        // Freed as A's, [base, base + 4K) merges with A's extent next to it.
        assert!(fb.free(9, a2));
        assert_eq!(fb.free_tag_at(9, base), Some(OWNER_A));
        assert_eq!(fb.free_extent_count(9), 2);
        // Take it back and return it FOREIGN (as a failed scrub does) to restore the layout.
        let (a2, _, src2) = fb.alloc(9, 4096, 0x1000, OWNER_A).unwrap();
        assert_eq!((a2, src2), (base, OWNER_A));
        assert!(fb.set_tag(9, a2, FB_TAG_FOREIGN));
        assert!(fb.free(9, a2));
        assert_eq!(fb.free_tag_at(9, base), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(9, base + 0x1000), Some(OWNER_A));
        // Free k2 too: [base + 64K, base + 128K) is FOREIGN and 64K-aligned.
        assert!(fb.free(9, k2));
        // A 60K request fits A's own extent only in the 4K tier, and FOREIGN memory in the
        // 64K tier: the 64K tier wins, alignment never gets worse to avoid a scrub.
        let (a3, _, src3) = fb.alloc(9, 60 << 10, 0, OWNER_A).unwrap();
        assert_eq!(src3, FB_TAG_FOREIGN);
        assert_eq!(a3 & 0xffff, 0);
        assert!(fb.free(9, a3));
        assert!(fb_bytes_balance(&fb, 9));

        // Within one tier: own memory first, then clean, then other (lowest address each).
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(6, 0, (1u64 << 30) - 1));
        let (x, _, _) = fb.alloc(6, 4 << 20, 0, OWNER_B).unwrap(); // [2M, 6M)
        let (y, _, _) = fb.alloc(6, 4 << 20, 0, OWNER_A).unwrap(); // [6M, 10M)
        let (z, _, _) = fb.alloc(6, 4 << 20, 0, FB_TAG_FOREIGN).unwrap(); // [10M, 14M)
        assert!(fb.set_tag(6, z, FB_TAG_CLEAN));
        assert!(fb.free(6, x));
        assert!(fb.free(6, y));
        assert!(fb.free(6, z));
        assert_eq!(fb.free_tag_at(6, x), Some(OWNER_B));
        assert_eq!(fb.free_tag_at(6, y), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(6, z), Some(FB_TAG_CLEAN));
        let (pa, _, sa) = fb.alloc(6, 4 << 20, 0, OWNER_A).unwrap();
        assert_eq!((pa, sa), (y, OWNER_A));
        let (pc, _, sc) = fb.alloc(6, 4 << 20, 0, OWNER_C).unwrap();
        assert_eq!((pc, sc), (z, FB_TAG_CLEAN));
        assert!(!fb_needs_scrub(OWNER_C, sc));
        let (pd, _, sd) = fb.alloc(6, 4 << 20, 0, OWNER_D).unwrap();
        assert_eq!((pd, sd), (x, OWNER_B));
        // Kernel-internal callers (owner FOREIGN) take FOREIGN memory first.
        assert!(fb.free(6, pd));
        let (pk, _, sk) = fb.alloc(6, 4 << 20, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!((pk, sk), (14u64 << 20, FB_TAG_FOREIGN));
        assert!(fb_bytes_balance(&fb, 6));
    }

    #[test]
    fn fb_owner_tags_retire_flips_free_and_deferred_entries() {
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        let (x, _, _) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap(); // [2M, 10M)
        let (y, ys, _) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap(); // [10M, 18M)
        let (z, _, _) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap(); // [18M, 26M)
        let (w, _, _) = fb.alloc(5, 8 << 20, 0, OWNER_B).unwrap(); // [26M, 34M)

        // y is pinned (UVM map / USERD) when its handle goes: deferred free.
        assert!(fb.pin(5, y));
        assert_eq!(fb.release_or_defer(5, y), FbRelease::Deferred);
        assert!(fb.free(5, x));
        assert!(fb.free(5, z));
        assert_eq!(fb.free_tag_at(5, x), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(5, z), Some(OWNER_A));
        assert_eq!(fb.alloc_tag(5, y), Some(OWNER_A));
        // (c) A's file closes: free extents and the deferred entry become FOREIGN.
        assert_eq!(fb.retire_owner(OWNER_A), 3);
        assert_eq!(fb.free_tag_at(5, x), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(5, z), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.alloc_tag(5, y), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.alloc_tag(5, w), Some(OWNER_B));
        assert_eq!(fb.retire_owner(FB_TAG_FOREIGN), 0);
        assert_eq!(fb.retire_owner(FB_TAG_CLEAN), 0);
        // The last unpin releases y as FOREIGN, and it coalesces with its FOREIGN neighbours.
        assert_eq!(fb.unpin(5, y), FbUnpin::Release(ys));
        assert_eq!(fb.free_tag_at(5, y), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_extent_count(5), 2); // [2M, 26M) and [34M, 1G), both FOREIGN

        // A later open that gets the same context address inherits nothing.
        let (x2, _, src) = fb.alloc(5, 8 << 20, 0, OWNER_A).unwrap();
        assert_eq!((x2, src), (x, FB_TAG_FOREIGN));
        assert!(fb_needs_scrub(OWNER_A, src));
        assert!(fb.free(5, x2));
        assert!(fb.free(5, w));
        assert_eq!(fb.retire_owner(OWNER_A), 1);
        assert_eq!(fb.retire_owner(OWNER_B), 1);
        assert_eq!(fb.free_extent_count(5), 1);
        assert_eq!(fb.free_bytes(5), fb.total_bytes(5));
    }

    #[test]
    fn fb_owner_tags_taint_on_cross_owner_share() {
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        let (m, _, _) = fb.alloc(5, 2 << 20, 0, OWNER_A).unwrap();
        // (e) A dup into another of A's own clients keeps the tag.
        assert!(fb.taint(5, m, OWNER_A));
        assert_eq!(fb.alloc_tag(5, m), Some(OWNER_A));
        // A dup by B (or a P2P / UVM consumer) makes it FOREIGN for good.
        assert!(fb.taint(5, m, OWNER_B));
        assert_eq!(fb.alloc_tag(5, m), Some(FB_TAG_FOREIGN));
        assert!(fb.taint(5, m, OWNER_A));
        assert_eq!(fb.alloc_tag(5, m), Some(FB_TAG_FOREIGN));
        assert!(!fb.taint(5, m + 4096, OWNER_B));
        assert!(!fb.taint(6, m, OWNER_B));
        // Even A must scrub the range after it was shared.
        assert!(fb.free(5, m));
        let (m2, _, src) = fb.alloc(5, 2 << 20, 0, OWNER_A).unwrap();
        assert_eq!((m2, src), (m, FB_TAG_FOREIGN));
        assert!(fb_needs_scrub(OWNER_A, src));
        // A device consumer taints with FOREIGN.
        assert!(fb.taint(5, m2, FB_TAG_FOREIGN));
        assert_eq!(fb.alloc_tag(5, m2), Some(FB_TAG_FOREIGN));
    }

    #[test]
    fn fb_owner_tags_alternating_owners_compact_join_never_loses_bytes() {
        const G: u32 = 1;
        const BLK: u64 = 64 << 10;
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(G, 0, (8u64 << 30) - 1));
        let start = 2u64 << 20;
        // 2048 contiguous 64K allocations by alternating owners A, B.
        let mut bases = [0u64; MAX_GSP_FB_ALLOCS];
        for (i, slot) in bases.iter_mut().enumerate() {
            let owner = if i % 2 == 0 { OWNER_A } else { OWNER_B };
            let (b, s, src) = fb.alloc(G, BLK, 0, owner).expect("2048 live allocations");
            assert_eq!((b, s, src), (start + i as u64 * BLK, BLK, FB_TAG_FOREIGN));
            *slot = b;
        }
        assert!(fb_bytes_balance(&fb, G));
        // Free A's blocks: 1024 A-tagged holes between live B blocks.
        for b in bases.iter().step_by(2) {
            assert!(fb.free(G, *b));
        }
        assert_eq!(fb.free_extent_count(G), MAX_GSP_FB_ALLOCS / 2 + 1);
        // C takes the first half of every hole (a 32K prefix at 64K alignment), leaving A's
        // 32K tail, so the table is full again.
        let mut c_bases = [0u64; MAX_GSP_FB_ALLOCS / 2];
        for (k, slot) in c_bases.iter_mut().enumerate() {
            let (b, _, src) = fb
                .alloc(G, 32 << 10, 0, OWNER_C)
                .expect("C fills A's holes");
            assert_eq!((b, src), (bases[2 * k], OWNER_A));
            *slot = b;
        }
        assert_eq!(fb.alloc_count(G), MAX_GSP_FB_ALLOCS);
        // Freeing C then B gives 3073 pairwise-different neighbours (C|A|B|C|A|B...). The
        // 4096-node pool holds them all without compacting (the 2560-node pool had to compact
        // here; `fb_v2_node_bound_with_specials_on_8_gpus` exhausts the larger pool), and no
        // insert fails or loses bytes.
        for b in c_bases {
            assert!(fb.free(G, b));
            assert!(fb_bytes_balance(&fb, G));
        }
        assert_eq!(fb.free_extent_count(G), MAX_GSP_FB_ALLOCS + 1);
        for b in bases.iter().skip(1).step_by(2) {
            assert!(fb.free(G, *b));
            assert!(fb_bytes_balance(&fb, G));
            assert!(fb.free_extent_count(G) <= GSP_FB_MAX_FREE_EXTENTS);
        }
        assert_eq!(fb.alloc_count(G), 0);
        assert_eq!(fb.free_bytes(G), fb.total_bytes(G));
        assert_eq!(fb.free_extent_count(G), MAX_GSP_FB_ALLOCS + MAX_GSP_FB_ALLOCS / 2 + 1);
        // A request that needs all of it spans different tags: alloc merges the run that holds
        // it and retries, and the merged memory is FOREIGN (must be scrubbed).
        let total = fb.total_bytes(G);
        let (all, sz, src) = fb.alloc(G, total, 0, OWNER_D).expect("compacted full span");
        assert_eq!((all, sz, src), (start, total, FB_TAG_FOREIGN));
        assert!(fb.free(G, all));
        assert_eq!(fb.free_extent_count(G), 1);
        assert_eq!(fb.free_tag_at(G, start), Some(OWNER_D));
        assert_eq!(fb.retire_owner(OWNER_D), 1);
        assert_eq!(fb.free_tag_at(G, start), Some(FB_TAG_FOREIGN));
        // More than the free bytes is refused without compaction.
        assert!(fb.alloc(G, total + 4096, 0, OWNER_A).is_none());
    }

    /// Every `(next bucket, base, size)` the user-allocation cursor yields for `gpu`.
    fn user_allocs(fb: &GspFbAllocator, gpu: u32, out: &mut [(u64, u64); 8]) -> usize {
        let mut n = 0usize;
        let mut from = 0usize;
        while let Some((next, base, size)) = fb.next_user_alloc(gpu, from) {
            out[n] = (base, size);
            n += 1;
            from = next;
        }
        n
    }

    /// Every unclean free range the cursor yields for `gpu` inside `[lo, hi)`.
    fn unclean_ranges(
        fb: &GspFbAllocator,
        gpu: u32,
        lo: u64,
        hi: u64,
        out: &mut [(u64, u64); 8],
    ) -> usize {
        let mut n = 0usize;
        let mut cur = lo;
        while let Some((s, e)) = fb.next_unclean_free(gpu, cur, hi) {
            assert!(s >= cur && e <= hi && s < e);
            out[n] = (s, e);
            n += 1;
            cur = e;
        }
        n
    }

    #[test]
    fn fb_owner_tags_unload_cursors_and_touched_end() {
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(6, 0, (1u64 << 30) - 1));
        let mb = 1u64 << 20;
        let (a1, _, _) = fb.alloc(6, 16 * mb, 0, OWNER_A).unwrap(); // [2M, 18M)
        let (k1, _, _) = fb.alloc(6, 8 * mb, 0, FB_TAG_FOREIGN).unwrap(); // [18M, 26M)
        let (b1, _, _) = fb.alloc(6, 4 * mb, 0, OWNER_B).unwrap(); // [26M, 30M)
        let (k2, _, _) = fb.alloc(6, 4 * mb, 0, FB_TAG_FOREIGN).unwrap(); // [30M, 34M)
        assert_eq!((a1, k1, b1, k2), (2 * mb, 18 * mb, 26 * mb, 30 * mb));
        assert!(fb.set_tag(6, k2, FB_TAG_CLEAN));
        assert!(fb.free(6, k2));
        assert!(fb.free(6, a1));
        assert_eq!(fb.touched_end(6), 34 * mb);
        // Live user allocations only (kernel-internal k1 is skipped, a1 is free now).
        let mut seen = [(0u64, 0u64); 8];
        let n = user_allocs(&fb, 6, &mut seen);
        assert_eq!(&seen[..n], &[(26 * mb, 4 * mb)]);
        assert!(fb.next_user_alloc(7, 0).is_none());
        // Unclean free memory below the touched end, then above it; CLEAN is skipped.
        let mut r = [(0u64, 0u64); 8];
        let m = unclean_ranges(&fb, 6, 0, fb.touched_end(6), &mut r);
        assert_eq!(&r[..m], &[(2 * mb, 18 * mb)]);
        let m = unclean_ranges(&fb, 6, fb.touched_end(6), u64::MAX, &mut r);
        assert_eq!(&r[..m], &[(34 * mb, 1u64 << 30)]);
        // Clipping inside an extent on both sides, and a wrapped (resume) walk.
        let m = unclean_ranges(&fb, 6, 4 * mb, 40 * mb, &mut r);
        assert_eq!(&r[..m], &[(4 * mb, 18 * mb), (34 * mb, 40 * mb)]);
        let m = unclean_ranges(&fb, 6, 0, 4 * mb, &mut r);
        assert_eq!(&r[..m], &[(2 * mb, 4 * mb)]);
        assert!(fb.next_unclean_free(9, 0, u64::MAX).is_none());
        // A user allocation keeps its user mark through pins, retagging and deferral.
        assert!(fb.pin(6, b1));
        assert!(fb.taint(6, b1, OWNER_A));
        assert_eq!(fb.release_or_defer(6, b1), FbRelease::Deferred);
        let n = user_allocs(&fb, 6, &mut seen);
        assert_eq!(&seen[..n], &[(26 * mb, 4 * mb)]);
        assert!(fb.is_pinned(6, b1));
        // The region list for the shutdown path.
        assert!(fb.seed_gpu(8, 0, (1u64 << 30) - 1));
        let mut ids = [0u32; MAX_CLIENT_GPUS];
        let k = fb.region_gpu_ids(&mut ids);
        assert_eq!(&ids[..k], &[6, 8]);
        // Reseeding an empty region restarts the touched end.
        fb.purge_gpu(6);
        assert_eq!(fb.touched_end(6), 0);
        assert!(fb.seed_gpu(6, 0, (1u64 << 30) - 1));
        assert_eq!(fb.touched_end(6), 2 * mb);
    }

    #[test]
    fn fb_owner_tags_fitting_run_merge_is_targeted() {
        // A request no single extent holds merges only the touching run that holds it; other
        // runs and other GPUs keep their tags.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(3, 0, (2u64 << 30) - 1));
        assert!(fb.seed_gpu(4, 0, (2u64 << 30) - 1));
        // GPU 4: two touching extents of different owners stay apart.
        let (p, _, _) = fb.alloc(4, 4 * mb, 0, OWNER_A).unwrap();
        let (q, _, _) = fb.alloc(4, 4 * mb, 0, OWNER_B).unwrap();
        let (_pin4, _, _) = fb.alloc(4, 4 * mb, 0, OWNER_C).unwrap();
        assert!(fb.free(4, p));
        assert!(fb.free(4, q));
        assert_eq!(fb.free_extent_count(4), 3);
        // GPU 3: [A 4M][B 4M][live 2M][A 2M][B 2M][live rest].
        let (a, _, _) = fb.alloc(3, 4 * mb, 0, OWNER_A).unwrap();
        let (b, _, _) = fb.alloc(3, 4 * mb, 0, OWNER_B).unwrap();
        let (l1, _, _) = fb.alloc(3, 2 * mb, 0, OWNER_C).unwrap();
        let (a2, _, _) = fb.alloc(3, 2 * mb, 0, OWNER_A).unwrap();
        let (b2, _, _) = fb.alloc(3, 2 * mb, 0, OWNER_B).unwrap();
        let rest = fb.free_bytes(3);
        let (l2, _, _) = fb.alloc(3, rest, 0, OWNER_C).unwrap();
        assert_eq!(fb.free_bytes(3), 0);
        for x in [a, b, a2, b2] {
            assert!(fb.free(3, x));
        }
        assert_eq!(fb.free_extent_count(3), 4);
        // 8 MiB fits only the [a, b) run: it merges (FOREIGN), the [a2, b2) run stays apart.
        let (big, sz, src) = fb.alloc(3, 8 * mb, 0, OWNER_D).unwrap();
        assert_eq!((big, sz, src), (a, 8 * mb, FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(3, a2), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(3, b2), Some(OWNER_B));
        assert_eq!(fb.free_extent_count(3), 2);
        assert_eq!(fb.free_extent_count(4), 3);
        assert_eq!(fb.free_tag_at(4, p), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(4, q), Some(OWNER_B));
        // Enough free bytes, but the only run cannot hold 4 MiB at 8 MiB alignment: refused
        // without merging anything.
        assert_eq!(fb.free_bytes(3), 4 * mb);
        assert!(fb.alloc(3, 4 * mb, 8 * mb, OWNER_D).is_none());
        assert_eq!(fb.free_extent_count(3), 2);
        assert_eq!(fb.free_tag_at(3, a2), Some(OWNER_A));
        assert!(fb.free(3, l1));
        assert!(fb.free(3, l2));
        assert!(fb.free(3, big));
        assert!(fb_bytes_balance(&fb, 3));
        assert!(fb_bytes_balance(&fb, 4));
        // The tiers stay outermost: the weakest tier decides whether a run can hold a request.
        assert_eq!(
            GspFbAllocator::tier_aligns(4096, 0x1000),
            ([0x1_0000, 0x1000, 0], 2)
        );
        assert_eq!(
            GspFbAllocator::tier_aligns(4096, 0x2_0000),
            ([0x2_0000, 0, 0], 1)
        );
        assert_eq!(
            GspFbAllocator::tier_aligns(4 * mb, 0x1000),
            ([2 * mb, 0x1_0000, 0], 2)
        );
        assert_eq!(
            GspFbAllocator::tier_aligns(4 * mb, 4 * mb),
            ([4 * mb, 0, 0], 1)
        );
        assert_eq!(
            GspFbAllocator::tier_aligns(512 * mb, 0x1000),
            ([512 * mb, 2 * mb, 0x1_0000], 3)
        );
        assert_eq!(
            GspFbAllocator::tier_aligns(512 * mb, mb),
            ([512 * mb, 2 * mb, 0], 2)
        );
    }

    #[test]
    fn fb_owner_tags_prescrub_handback_and_forget_clean() {
        // The kernel's prescrub (rmapi_node.rs nv_rs_fb_prescrub_*): a large hand-out that
        // needs a scrub is carved ahead of the allocation, held FOREIGN while it is zeroed
        // without the RM lock, and handed back CLEAN; the allocation then takes that very
        // range and needs no scrub.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        let (b, _, _) = fb.alloc(5, 64 * mb, 0, OWNER_B).unwrap(); // [2M, 66M)
        assert!(fb.free(5, b));
        let (p, ps, src) = fb.alloc(5, 64 * mb, 0, OWNER_A).unwrap();
        assert_eq!((p, src), (b, OWNER_B));
        assert!(fb_needs_scrub(OWNER_A, src));
        assert!(fb.set_tag(5, p, FB_TAG_FOREIGN));
        // While it is held, retiring its owner leaves it alone and nobody else gets it.
        assert_eq!(fb.retire_owner(OWNER_A), 0);
        assert_eq!(fb.alloc_tag(5, p), Some(FB_TAG_FOREIGN));
        let (q, _, _) = fb.alloc(5, 64 * mb, 0, OWNER_C).unwrap();
        assert_eq!(q, 66 * mb);
        assert!(fb.free(5, q));
        // Handed back CLEAN, the same request takes the same range with nothing to scrub.
        assert!(fb.set_tag(5, p, FB_TAG_CLEAN));
        assert!(fb.free(5, p));
        assert_eq!(fb.free_tag_at(5, p), Some(FB_TAG_CLEAN));
        let (r, rs, rsrc) = fb.alloc(5, 64 * mb, 0, OWNER_A).unwrap();
        assert_eq!((r, rs, rsrc), (p, ps, FB_TAG_CLEAN));
        assert!(!fb_needs_scrub(OWNER_A, rsrc));
        assert_eq!(fb.alloc_tag(5, r), Some(OWNER_A));
        // A CLEAN extent of a region that lives on into a new session is not trusted.
        assert!(fb.set_tag(5, r, FB_TAG_CLEAN));
        assert!(fb.free(5, r));
        assert_eq!(fb.free_tag_at(5, r), Some(FB_TAG_CLEAN));
        assert_eq!(fb.forget_session_tags(5), 1);
        assert_eq!(fb.free_tag_at(5, r), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(5, q), Some(OWNER_C));
        assert_eq!(fb.forget_session_tags(5), 0);
        assert_eq!(fb.forget_session_tags(6), 0);
        // Two CLEAN extents around a FOREIGN one merge into one FOREIGN extent.
        let (x, _, _) = fb.alloc(5, 4 * mb, 0, FB_TAG_FOREIGN).unwrap();
        let (y, _, _) = fb.alloc(5, 4 * mb, 0, FB_TAG_FOREIGN).unwrap();
        let (z, _, _) = fb.alloc(5, 4 * mb, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!((y, z), (x + 4 * mb, x + 8 * mb));
        assert!(fb.set_tag(5, x, FB_TAG_CLEAN));
        assert!(fb.set_tag(5, z, FB_TAG_CLEAN));
        let before = fb.free_extent_count(5);
        for v in [x, y, z] {
            assert!(fb.free(5, v));
        }
        assert_eq!(fb.free_tag_at(5, y), Some(FB_TAG_FOREIGN));
        let split = fb.free_extent_count(5);
        assert!(split > before);
        assert_eq!(fb.forget_session_tags(5), 2);
        assert_eq!(fb.free_extent_count(5), before);
        assert!(fb_bytes_balance(&fb, 5));
    }

    #[test]
    fn fb_owner_tags_run_merge_keeps_the_strongest_tier() {
        // Two separate runs of touching free extents of different owners; only the higher
        // run holds the request at the strongest alignment. The merge must pick the run the
        // untagged allocator would have carved (strongest tier first), not the lowest run
        // that fits at the weakest tier.
        const K: u64 = 1 << 10;
        let mb = 1u64 << 20;
        const OWNER_E: u64 = 0xffff_8881_0000_5000;
        const OWNER_X: u64 = 0xffff_8881_0000_6000;

        // Region [2M, 66M): R1 = [A 0x210000..0x400000)[B 0x400000..0x610000) and
        // R2 = [C 8M..10M)[D 10M..12M), separated by live memory.
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(1, 0, 66 * mb - 1));
        let (k0, _, _) = fb.alloc(1, 64 * K, 0, OWNER_X).unwrap();
        let (a1, _, _) = fb.alloc(1, 2 * mb - 64 * K, 0, OWNER_A).unwrap();
        let (b1, b1s, _) = fb.alloc(1, 2 * mb + 64 * K, 0, OWNER_B).unwrap();
        let (sep, _, _) = fb.alloc(1, 64 * K, 0, OWNER_X).unwrap();
        let (gap, _, _) = fb.alloc(1, 8 * mb - (6 * mb + 128 * K), 0, OWNER_X).unwrap();
        let (c2, _, _) = fb.alloc(1, 2 * mb, 0, OWNER_C).unwrap();
        let (d2, _, _) = fb.alloc(1, 2 * mb, 0, OWNER_D).unwrap();
        let rest = fb.free_bytes(1);
        let (r, _, _) = fb.alloc(1, rest, 0, OWNER_X).unwrap();
        assert_eq!(
            (k0, a1, b1, b1 + b1s, sep, gap, c2, d2),
            (2 * mb, 0x21_0000, 4 * mb, 0x61_0000, 0x61_0000, 0x62_0000, 8 * mb, 10 * mb)
        );
        assert_eq!(fb.free_bytes(1), 0);
        for x in [a1, b1, c2, d2] {
            assert!(fb.free(1, x));
        }
        assert_eq!(fb.free_extent_count(1), 4);
        // R1 holds 4 MiB only at 64 KiB alignment (0x210000), R2 at 2 MiB (8M): R2 is merged.
        let (p, ps, src) = fb.alloc(1, 4 * mb, 0, OWNER_E).unwrap();
        assert_eq!((p, ps, src), (8 * mb, 4 * mb, FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(1, a1), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(1, b1), Some(OWNER_B));
        assert_eq!(fb.free_extent_count(1), 2);
        // With R2 gone, R1 is the only run left: it serves the request at 64 KiB.
        let (q, _, qsrc) = fb.alloc(1, 4 * mb, 0, OWNER_E).unwrap();
        assert_eq!((q, qsrc), (a1, FB_TAG_FOREIGN));
        for x in [k0, sep, gap, r, p, q] {
            assert!(fb.free(1, x));
        }
        assert!(fb_bytes_balance(&fb, 1));

        // Region [2M, 4G): R1 = [a 2M..512M)[b 512M..1280M) and R2 = [e 1536M..2048M)
        // [f 2048M..2560M). 1 GiB fits R1 at 2 MiB (2M) but R2 at 512 MiB (1536M): R2 wins,
        // keeping the PDE1 huge-page placement the untagged allocator gives.
        let g = 1u64 << 30;
        let owners = [OWNER_A, OWNER_B, OWNER_X, OWNER_X, OWNER_C, OWNER_D];
        let sizes = [510 * mb, 768 * mb, 2 * mb, 254 * mb, 512 * mb, 512 * mb];
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(2, 0, 4 * g - 1));
        let mut b = [0u64; 7];
        for i in 0..6 {
            b[i] = fb.alloc(2, sizes[i], 0, owners[i]).unwrap().0;
        }
        let rest = fb.free_bytes(2);
        b[6] = fb.alloc(2, rest, 0, OWNER_X).unwrap().0;
        assert_eq!(
            b,
            [2 * mb, 512 * mb, 1280 * mb, 1282 * mb, 1536 * mb, 2048 * mb, 2560 * mb]
        );
        for i in [0usize, 1, 4, 5] {
            assert!(fb.free(2, b[i]));
        }
        let (h, hs, hsrc) = fb.alloc(2, g, 0, OWNER_E).unwrap();
        assert_eq!((h, hs, hsrc), (1536 * mb, g, FB_TAG_FOREIGN));
        assert_eq!(h % (512 * mb), 0);
        assert_eq!(fb.free_tag_at(2, b[0]), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(2, b[1]), Some(OWNER_B));
        assert!(fb_bytes_balance(&fb, 2));
    }

    // Scrub allocator state machine transitions (clean, dirty, scrub, quarantine).

    /// Walks `gpu`'s free list and checks it against its region's counters (I5): links,
    /// address order, 4 KiB alignment, inside the region, no two touching extents of one tag,
    /// the bytes of every class, the special counts, and free + allocated == total.
    fn fb_v2_check(fb: &GspFbAllocator, gpu: u32) {
        let slot = fb.find_region_slot(gpu).expect("region");
        let r = fb.regions[slot];
        let (mut free, mut dirty, mut scrub, mut quar) = (0u64, 0u64, 0u64, 0u64);
        let (mut specials, mut scrubs, mut n) = (0u32, 0u32, 0u32);
        let mut prev = EXTENT_NONE;
        let mut prev_end = r.start;
        let mut prev_tag = None;
        let mut cur = r.free_head;
        while cur != EXTENT_NONE {
            let e = fb.extents[usize::from(cur - 1)];
            assert!(e.in_use && usize::from(e.gpu_slot) == slot);
            assert_eq!(e.prev, prev);
            assert!(
                e.start >= prev_end && e.start < e.end && e.end <= r.end,
                "extent [0x{:x}, 0x{:x}) out of order",
                e.start,
                e.end
            );
            assert_eq!((e.start | e.end) & 0xfff, 0);
            assert!(
                !(e.start == prev_end && prev_tag == Some(e.tag)),
                "touching extents of tag 0x{:x} at 0x{:x}",
                e.tag,
                e.start
            );
            let len = e.end - e.start;
            free += len;
            if fb_tag_is_scrub(e.tag) {
                scrub += len;
                scrubs += 1;
                specials += 1;
            } else if fb_tag_is_quarantine(e.tag) {
                quar += len;
                specials += 1;
            } else if e.tag != FB_TAG_CLEAN {
                dirty += len;
            }
            n += 1;
            prev = cur;
            prev_end = e.end;
            prev_tag = Some(e.tag);
            cur = e.next;
        }
        assert_eq!(r.free_tail, prev);
        assert_eq!(r.free_extent_count, n);
        assert_eq!(
            (r.free_bytes, r.dirty_bytes, r.scrub_bytes, r.quar_bytes),
            (free, dirty, scrub, quar)
        );
        assert_eq!((r.specials, r.scrub_extents), (specials, scrubs));
        assert!(fb_bytes_balance(fb, gpu));
        let c = fb.class_bytes(gpu);
        assert_eq!(
            (c.clean + c.dirty + c.scrub + c.quar, c.dirty, c.scrub, c.quar),
            (free, dirty, scrub, quar)
        );
    }

    /// `(base, src)` of a `Ready` pick.
    fn fb_v2_ready(p: FbPick) -> (u64, u64) {
        match p {
            FbPick::Ready { base, src, .. } => (base, src),
            p => panic!("expected Ready, got {p:?}"),
        }
    }

    const FB_V2_CLASSES: [FbAllocClass; 3] = [
        FbAllocClass::User,
        FbAllocClass::KernelZeroed,
        FbAllocClass::KernelSelfZeroing,
    ];

    #[test]
    fn fb_v2_tag_encoding_and_handout_rule() {
        // Item 8: no special tag equals an owner, CLEAN, FOREIGN or a canonical kernel address.
        let specials = [
            fb_tag_scrub(0, 0),
            fb_tag_scrub(7, 1),
            fb_tag_scrub(255, u64::MAX),
            fb_tag_quarantine(0),
            fb_tag_quarantine(1),
            fb_tag_quarantine(u64::MAX),
        ];
        let others = [
            FB_TAG_CLEAN,
            FB_TAG_FOREIGN,
            OWNER_A,
            OWNER_B,
            OWNER_C,
            OWNER_D,
            crate::rmapi::server::KERNEL_MODESET_OWNER,
            0xffff_8000_0000_0000,
            0xffff_ffff_ffff_f000,
        ];
        for s in specials {
            assert!(fb_tag_is_special(s));
            for o in others {
                assert_ne!(s, o);
            }
        }
        for o in others {
            assert!(!fb_tag_is_special(o));
        }
        let mut x = 0x0123_4567_89ab_cdefu64;
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            assert!(!fb_tag_is_special(0xffff_0000_0000_0000 | (x & 0x0000_ffff_ffff_ffff)));
        }
        assert!(fb_tag_is_scrub(fb_tag_scrub(3, 9)) && !fb_tag_is_quarantine(fb_tag_scrub(3, 9)));
        assert!(fb_tag_is_quarantine(fb_tag_quarantine(9)) && !fb_tag_is_scrub(fb_tag_quarantine(9)));
        assert_eq!(fb_tag_scrub_parts(fb_tag_scrub(5, 0x12_3456_789a)), Some((5, 0x12_3456_789a)));
        assert_eq!(fb_tag_scrub_parts(fb_tag_scrub(3, (1u64 << 40) + 7)), Some((3, 7)));
        assert_eq!(fb_tag_scrub_parts(fb_tag_quarantine(9)), None);
        assert_eq!(fb_tag_scrub_parts(FB_TAG_FOREIGN), None);
        assert_ne!(fb_tag_scrub(1, 2), fb_tag_scrub(2, 2));
        assert_ne!(fb_tag_quarantine(1), fb_tag_quarantine(2));
        // Identical specials join to themselves.
        assert_eq!(tag_join(fb_tag_scrub(1, 2), fb_tag_scrub(1, 2)), fb_tag_scrub(1, 2));
        assert_eq!(tag_join(fb_tag_quarantine(4), fb_tag_quarantine(4)), fb_tag_quarantine(4));

        // An owner that looks special (or CLEAN) allocates as FOREIGN.
        let mut fb = new_fb();
        assert!(fb.seed_gpu(5, 0, (64u64 << 20) - 1));
        for owner in [fb_tag_scrub(1, 5), fb_tag_quarantine(3), FB_TAG_CLEAN] {
            let (base, _) = fb_v2_ready(fb.alloc_v2(5, 4096, 0, owner, FbAllocClass::User));
            assert_eq!(fb.alloc_tag(5, base), Some(FB_TAG_FOREIGN));
            let (b1, _, _) = fb.alloc(5, 4096, 0, owner).unwrap();
            assert_eq!(fb.alloc_tag(5, b1), Some(FB_TAG_FOREIGN));
        }
        fb_v2_check(&fb, 5);

        // Item 9: the hand-out rule.
        for reuse in [false, true] {
            assert!(!fb_handout_needs_scrub(OWNER_A, FB_TAG_CLEAN, reuse));
            assert!(!fb_handout_needs_scrub(FB_TAG_FOREIGN, FB_TAG_CLEAN, reuse));
            assert!(fb_handout_needs_scrub(OWNER_A, FB_TAG_FOREIGN, reuse));
            assert!(fb_handout_needs_scrub(OWNER_A, OWNER_B, reuse));
            assert!(fb_handout_needs_scrub(FB_TAG_FOREIGN, FB_TAG_FOREIGN, reuse));
            assert!(fb_handout_needs_scrub(OWNER_A, fb_tag_scrub(0, 1), reuse));
            assert!(fb_handout_needs_scrub(OWNER_A, fb_tag_quarantine(1), reuse));
            assert_eq!(fb_handout_needs_scrub(OWNER_A, OWNER_A, reuse), !reuse);
        }
        // `fb_needs_scrub` is the opt-in rule.
        assert!(!fb_needs_scrub(OWNER_A, OWNER_A));
        assert!(fb_needs_scrub(OWNER_A, OWNER_B));
        assert!(fb_needs_scrub(FB_TAG_FOREIGN, FB_TAG_FOREIGN));
    }

    #[test]
    fn fb_v2_specials_are_never_carved_and_quarantine_counts_as_used() {
        // Item 1.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(5, 0, 34 * mb - 1)); // [2M, 34M)
        let x = fb.alloc(5, 8 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        let y = fb.alloc(5, 8 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        let z = fb.alloc(5, 16 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        assert_eq!((x, y, z), (2 * mb, 10 * mb, 18 * mb));
        assert!(fb.free(5, x));
        assert!(fb.quarantine_alloc(5, y, 7));
        let free_before = fb.free_bytes(5);
        let mut out = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(5, 1, 1, 64 * mb, 8, &mut out), 1);
        assert_eq!(out[0], (x, 8 * mb));
        // A claim leaves the free bytes; SCRUB is free, QUARANTINE counts as used.
        assert_eq!(fb.free_bytes(5), free_before);
        assert_eq!(
            fb.class_bytes(5),
            FbClassBytes {
                clean: 0,
                dirty: 0,
                scrub: 8 * mb,
                quar: 8 * mb
            }
        );
        fb_v2_check(&fb, 5);
        let reqs = [(4096u64, 0u64), (60 << 10, 0), (2 * mb, 0), (2 * mb, 2 * mb), (8 * mb, 0)];
        for class in FB_V2_CLASSES {
            for (size, align) in reqs {
                assert_eq!(
                    fb.alloc_v2(5, size, align, OWNER_A, class),
                    FbPick::NoFit {
                        scrub_inflight: true
                    }
                );
            }
            // More than the free bytes minus QUARANTINE: no drain can help.
            assert_eq!(
                fb.alloc_v2(5, 9 * mb, 0, OWNER_A, class),
                FbPick::NoFit {
                    scrub_inflight: false
                }
            );
        }
        assert!(fb.alloc(5, 4096, 0, OWNER_A).is_none());
        assert!(fb.alloc(5, 4096, 0, FB_TAG_FOREIGN).is_none());
        fb_v2_check(&fb, 5);
        // With FOREIGN memory above them, every tier of every class carves only that.
        assert!(fb.free(5, z));
        for class in FB_V2_CLASSES {
            for (size, align) in reqs {
                let FbPick::Ready { base, size: got, src } =
                    fb.alloc_v2(5, size, align, OWNER_A, class)
                else {
                    panic!("no fit for {size:#x}");
                };
                assert!(base >= z && base + got <= 34 * mb);
                assert_eq!(src, FB_TAG_FOREIGN);
                assert!(fb.free(5, base));
            }
            let (b1, got, src) = fb.alloc(5, 2 * mb, 0, OWNER_A).unwrap();
            assert!(b1 >= z && b1 + got <= 34 * mb && src == FB_TAG_FOREIGN);
            assert!(fb.free(5, b1));
        }
        assert_eq!(fb.free_tag_at(5, x), Some(fb_tag_scrub(1, 1)));
        assert_eq!(fb.free_tag_at(5, y), Some(fb_tag_quarantine(7)));
        fb_v2_check(&fb, 5);
        // Completed, the scrub is CLEAN, and hand-outs take it first.
        let done = fb.complete_scrubs(5, |lane, ticket| {
            assert_eq!((lane, ticket), (1, 1));
            FbScrubFate::Clean
        });
        assert_eq!(done, 1);
        assert_eq!(
            fb.alloc_v2(5, 4096, 0, OWNER_A, FbAllocClass::User),
            FbPick::Ready {
                base: x,
                size: 4096,
                src: FB_TAG_CLEAN
            }
        );
        fb_v2_check(&fb, 5);
    }

    #[test]
    fn fb_v2_specials_merge_only_with_identical_tags() {
        // Item 2.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(3, 0, 18 * mb - 1)); // [2M, 18M): eight 2 MiB blocks
        let mut b = [0u64; 8];
        for (i, s) in b.iter_mut().enumerate() {
            *s = fb.alloc(3, 2 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
            assert_eq!(*s, (2 + 2 * i as u64) * mb);
        }
        // Identical QUARANTINE tags merge; another generation stays apart.
        assert!(fb.quarantine_alloc(3, b[0], 4));
        assert!(fb.quarantine_alloc(3, b[1], 4));
        assert!(fb.quarantine_alloc(3, b[2], 5));
        assert_eq!(fb.free_extent_count(3), 2);
        assert_eq!(fb.free_tag_at(3, b[1]), Some(fb_tag_quarantine(4)));
        fb_v2_check(&fb, 3);
        // [Q4 b0 b1][Q5 b2][CLEAN b3][SCRUB b4][FOREIGN b5][live b6][live b7]
        assert!(fb.free_with_tag(3, b[3], FB_TAG_CLEAN));
        assert!(fb.free(3, b[4]));
        assert!(fb.free(3, b[5]));
        assert_eq!(fb.free_tag_at(3, b[5]), Some(FB_TAG_FOREIGN));
        let mut out = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(3, 2, 9, 2 * mb, 8, &mut out), 1);
        assert_eq!(out[0], (b[4], 2 * mb));
        assert_eq!(fb.free_extent_count(3), 5);
        fb_v2_check(&fb, 3);
        // Every touching pair has a special on one side: no lossy merge path takes any.
        assert_eq!(fb.compact_join(), 0);
        assert_eq!(fb.merge_adjacent(0, false), 0);
        assert_eq!(fb.merge_adjacent(0, true), 0);
        let (tiers, n) = GspFbAllocator::tier_aligns(4 * mb, 0x1000);
        assert_eq!(fb.merge_fitting_run(0, 4 * mb, &tiers[..n]), 0);
        assert_eq!(
            fb.alloc_v2(3, 4 * mb, 0, OWNER_A, FbAllocClass::User),
            FbPick::NoFit {
                scrub_inflight: true
            }
        );
        assert_eq!(fb.free_extent_count(3), 5);
        assert_eq!(fb.free_tag_at(3, b[3]), Some(FB_TAG_CLEAN));
        assert_eq!(fb.free_tag_at(3, b[4]), Some(fb_tag_scrub(2, 9)));
        assert_eq!(fb.free_tag_at(3, b[5]), Some(FB_TAG_FOREIGN));
        fb_v2_check(&fb, 3);
        // A completed scrub joins its CLEAN neighbour, not the FOREIGN one.
        assert_eq!(fb.complete_scrubs(3, |_, _| FbScrubFate::Clean), 1);
        assert_eq!(fb.free_extent_count(3), 4);
        assert_eq!(fb.free_tag_at(3, b[4]), Some(FB_TAG_CLEAN));
        assert_eq!(fb.free_tag_at(3, b[5]), Some(FB_TAG_FOREIGN));
        fb_v2_check(&fb, 3);
        assert_eq!(
            fb.alloc_v2(3, 4 * mb, 0, OWNER_A, FbAllocClass::User),
            FbPick::Ready {
                base: b[3],
                size: 4 * mb,
                src: FB_TAG_CLEAN
            }
        );
        assert!(fb.free_with_tag(3, b[3], FB_TAG_CLEAN));
        // A scrub that comes back FOREIGN stays apart from CLEAN.
        assert_eq!(fb.claim_for_scrub(3, 3, 10, 2 * mb, 8, &mut out), 1);
        assert_eq!(out[0], (b[5], 2 * mb));
        assert_eq!(fb.complete_scrubs(3, |_, _| FbScrubFate::Foreign), 1);
        assert_eq!(fb.free_tag_at(3, b[5]), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_extent_count(3), 4);
        fb_v2_check(&fb, 3);
        // A lossy merge takes the run of non-special extents up to the special and no further.
        assert!(fb.free_with_tag(3, b[6], FB_TAG_CLEAN));
        assert_eq!(
            fb.alloc_v2(3, 6 * mb, 0, OWNER_A, FbAllocClass::User),
            FbPick::Ready {
                base: b[3],
                size: 6 * mb,
                src: FB_TAG_FOREIGN
            }
        );
        assert_eq!(fb.free_tag_at(3, b[0]), Some(fb_tag_quarantine(4)));
        assert_eq!(fb.free_tag_at(3, b[2]), Some(fb_tag_quarantine(5)));
        assert_eq!(fb.free_tag_at(3, b[6]), Some(FB_TAG_FOREIGN));
        fb_v2_check(&fb, 3);
    }

    #[test]
    fn fb_v2_node_bound_with_specials_on_8_gpus() {
        // Item 3: 2048 live allocations, and on each of 8 GPUs 64 SCRUB and 34 QUARANTINE
        // extents, each between two non-special free extents. Freeing everything then needs
        // more nodes than the pool has, so the inserts compact: none fails, no byte is lost,
        // and no special is merged.
        const K64: u64 = 64 << 10;
        const GROUPS: usize = (FB_MAX_SCRUB_EXTENTS + FB_MAX_QUARANTINE_EXTENTS) as usize;
        const PER_GPU: usize = MAX_GSP_FB_ALLOCS / MAX_CLIENT_GPUS;
        const LS: usize = PER_GPU - GROUPS;
        let gpu_of = |g: usize| 0x100 + g as u32;
        let mut fb = new_fb();
        let mut z = [[0u64; GROUPS]; MAX_CLIENT_GPUS];
        let mut s_at = [[0u64; GROUPS]; MAX_CLIENT_GPUS];
        let mut l = [[0u64; LS]; MAX_CLIENT_GPUS];
        for g in 0..MAX_CLIENT_GPUS {
            let gpu = gpu_of(g);
            assert!(fb.seed_gpu(gpu, 0, (1u64 << 30) - 1));
            // GROUPS groups [X][S][Y][Z] of 64 KiB, bottom up (kernel carves take FOREIGN
            // first, so each group comes from the seed above the last): X and Y CLEAN, S a
            // SCRUB (the first 64, claimed while they are the lowest FOREIGN extent) or a
            // QUARANTINE extent, Z stays live.
            let mut out = [(0u64, 0u64); 8];
            for k in 0..GROUPS {
                let x = fb.alloc(gpu, K64, 0, FB_TAG_FOREIGN).unwrap().0;
                let s = fb.alloc(gpu, K64, 0, FB_TAG_FOREIGN).unwrap().0;
                let y = fb.alloc(gpu, K64, 0, FB_TAG_FOREIGN).unwrap().0;
                z[g][k] = fb.alloc(gpu, K64, 0, FB_TAG_FOREIGN).unwrap().0;
                assert_eq!((s, y, z[g][k]), (x + K64, x + 2 * K64, x + 3 * K64));
                assert!(fb.free_with_tag(gpu, x, FB_TAG_CLEAN));
                assert!(fb.free_with_tag(gpu, y, FB_TAG_CLEAN));
                if k < FB_MAX_SCRUB_EXTENTS as usize {
                    assert!(fb.free(gpu, s));
                    let n = fb.claim_for_scrub(gpu, (k / 8) as u8, (k / 8) as u64 + 1, K64, 8, &mut out);
                    assert_eq!((n, out[0]), (1, (s, K64)));
                } else {
                    assert!(fb.quarantine_alloc(gpu, s, 9));
                }
                s_at[g][k] = s;
            }
            // The cap stops any further claim.
            assert_eq!(fb.claim_for_scrub(gpu, 0, 99, 1 << 30, 8, &mut out), 0);
            // LS live 64 KiB allocations at 128 KiB alignment, each leaving a FOREIGN hole.
            for slot in l[g].iter_mut() {
                let (base, src) = fb_v2_ready(fb.alloc_v2(
                    gpu,
                    K64,
                    2 * K64,
                    FB_TAG_FOREIGN,
                    FbAllocClass::KernelSelfZeroing,
                ));
                assert_eq!(src, FB_TAG_FOREIGN);
                *slot = base;
            }
            let r = fb.regions[fb.find_region_slot(gpu).unwrap()];
            assert_eq!((r.specials, r.scrub_extents), (GROUPS as u32, FB_MAX_SCRUB_EXTENTS));
            fb_v2_check(&fb, gpu);
        }
        assert_eq!(fb.total_allocs as usize, MAX_GSP_FB_ALLOCS);
        let nodes = |fb: &GspFbAllocator| -> usize {
            (0..MAX_CLIENT_GPUS).map(|g| fb.free_extent_count(gpu_of(g))).sum()
        };
        assert_eq!(nodes(&fb), MAX_CLIENT_GPUS * (3 * GROUPS + LS));
        let specials_intact = |fb: &GspFbAllocator, s_at: &[[u64; GROUPS]; MAX_CLIENT_GPUS]| {
            for g in 0..MAX_CLIENT_GPUS {
                let gpu = gpu_of(g);
                for k in 0..GROUPS {
                    let want = if k < FB_MAX_SCRUB_EXTENTS as usize {
                        fb_tag_scrub((k / 8) as u8, (k / 8) as u64 + 1)
                    } else {
                        fb_tag_quarantine(9)
                    };
                    assert_eq!(fb.free_tag_at(gpu, s_at[g][k]), Some(want));
                    assert_eq!(fb.free_tag_at(gpu, s_at[g][k] + K64 - 4096), Some(want));
                }
                let r = fb.regions[fb.find_region_slot(gpu).unwrap()];
                assert_eq!((r.specials, r.scrub_extents), (GROUPS as u32, FB_MAX_SCRUB_EXTENTS));
            }
        };
        // Freeing the live allocations CLEAN between FOREIGN holes needs a node each.
        let mut most = 0usize;
        for g in 0..MAX_CLIENT_GPUS {
            for i in 0..LS {
                assert!(fb.free_with_tag(gpu_of(g), l[g][i], FB_TAG_CLEAN));
                fb_v2_check(&fb, gpu_of(g));
                most = most.max(nodes(&fb));
            }
        }
        assert_eq!(most, GSP_FB_MAX_FREE_EXTENTS, "the pool must have run out");
        specials_intact(&fb, &s_at);
        for g in 0..MAX_CLIENT_GPUS {
            for k in 0..GROUPS {
                assert!(fb.free(gpu_of(g), z[g][k]));
                fb_v2_check(&fb, gpu_of(g));
            }
        }
        assert_eq!(fb.total_allocs, 0);
        specials_intact(&fb, &s_at);
        // The session ends: every special becomes FOREIGN and the regions coalesce.
        for g in 0..MAX_CLIENT_GPUS {
            let gpu = gpu_of(g);
            assert_eq!(fb.complete_scrubs(gpu, |_, _| FbScrubFate::Clean), 64);
            assert!(fb.forget_session_tags(gpu) > 0);
            assert_eq!(fb.free_extent_count(gpu), 1);
            assert_eq!(fb.free_bytes(gpu), fb.total_bytes(gpu));
            fb_v2_check(&fb, gpu);
        }
    }

    #[test]
    fn fb_v2_alloc_order_per_class_and_tier() {
        // Item 4.
        use FbAllocClass::{KernelSelfZeroing, KernelZeroed, User};
        let mb = 1u64 << 20;
        // [2M, 18M): b0 FOREIGN, b2 CLEAN, b4 FOREIGN, b6 CLEAN; odd blocks live.
        let mut fb = new_fb();
        assert!(fb.seed_gpu(4, 0, 18 * mb - 1));
        let mut b = [0u64; 8];
        for s in b.iter_mut() {
            *s = fb.alloc(4, 2 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        }
        assert!(fb.free(4, b[0]));
        assert!(fb.free_with_tag(4, b[2], FB_TAG_CLEAN));
        assert!(fb.free(4, b[4]));
        assert!(fb.free_with_tag(4, b[6], FB_TAG_CLEAN));
        fb_v2_check(&fb, 4);
        let cases = [
            (User, b[2], FB_TAG_CLEAN),
            (KernelZeroed, b[2], FB_TAG_CLEAN),
            (KernelSelfZeroing, b[0], FB_TAG_FOREIGN),
        ];
        for (class, want, tag) in cases {
            for size in [4096u64, 64 << 10, 2 * mb] {
                for owner in [OWNER_A, FB_TAG_FOREIGN] {
                    let (base, src) = fb_v2_ready(fb.alloc_v2(4, size, 0, owner, class));
                    assert_eq!((base, src), (want, tag));
                    assert!(fb.free_with_tag(4, base, tag));
                    fb_v2_check(&fb, 4);
                }
            }
        }
        // Bottom-up inside a class: all CLEAN goes before any DIRTY for hand-outs, and the
        // other way round for self-zeroing pools.
        let h: [(u64, u64); 4] = core::array::from_fn(|_| {
            fb_v2_ready(fb.alloc_v2(4, 2 * mb, 0, OWNER_A, User))
        });
        assert_eq!(
            h,
            [
                (b[2], FB_TAG_CLEAN),
                (b[6], FB_TAG_CLEAN),
                (b[0], FB_TAG_FOREIGN),
                (b[4], FB_TAG_FOREIGN)
            ]
        );
        for (base, tag) in h {
            assert!(fb.free_with_tag(4, base, tag));
        }
        let k: [(u64, u64); 4] = core::array::from_fn(|_| {
            fb_v2_ready(fb.alloc_v2(4, 2 * mb, 0, FB_TAG_FOREIGN, KernelSelfZeroing))
        });
        assert_eq!(
            k,
            [
                (b[0], FB_TAG_FOREIGN),
                (b[4], FB_TAG_FOREIGN),
                (b[2], FB_TAG_CLEAN),
                (b[6], FB_TAG_CLEAN)
            ]
        );
        for (base, tag) in k {
            assert!(fb.free_with_tag(4, base, tag));
        }
        fb_v2_check(&fb, 4);

        // The tiers stay outermost. Region [2M, 2M + 128K): 4K at 2M (64K tier) is the only
        // 64K-aligned fit; the 60K beside it fits only the 4K tier.
        for (gpu, low, high) in [(9u32, FB_TAG_FOREIGN, FB_TAG_CLEAN), (10, FB_TAG_CLEAN, FB_TAG_FOREIGN)] {
            let base = 2 * mb;
            let mut fb = new_fb();
            assert!(fb.seed_gpu(gpu, 0, base + (128 << 10) - 1));
            let k1 = fb.alloc(gpu, 4096, 0, FB_TAG_FOREIGN).unwrap().0;
            let k2 = fb.alloc(gpu, 4096, 0, FB_TAG_FOREIGN).unwrap().0;
            let x = fb.alloc(gpu, 60 << 10, 0, FB_TAG_FOREIGN).unwrap().0;
            assert_eq!((k1, k2, x), (base, base + 0x1_0000, base + 0x1000));
            assert!(fb.free_with_tag(gpu, x, high));
            assert!(fb.free_with_tag(gpu, k1, low));
            assert_eq!(fb.free_tag_at(gpu, base), Some(low));
            assert_eq!(fb.free_tag_at(gpu, base + 0x1000), Some(high));
            // The 64K tier has only `low` at 2M: every class takes it, whatever it prefers.
            for class in FB_V2_CLASSES {
                let (got, src) = fb_v2_ready(fb.alloc_v2(gpu, 4096, 0, OWNER_A, class));
                assert_eq!((got, src), (base, low));
                assert!(fb.free_with_tag(gpu, got, low));
            }
            fb_v2_check(&fb, gpu);
        }

        // NoFit.scrub_inflight only while SCRUB extents exist.
        let mut fb = new_fb();
        assert!(fb.seed_gpu(11, 0, 6 * mb - 1)); // [2M, 6M)
        let a = fb.alloc(11, 2 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        let _c = fb.alloc(11, 2 * mb, 0, FB_TAG_FOREIGN).unwrap().0;
        let none = FbPick::NoFit {
            scrub_inflight: false,
        };
        assert_eq!(fb.alloc_v2(11, 4096, 0, OWNER_A, User), none);
        assert!(fb.free(11, a));
        let mut out = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(11, 0, 1, 2 * mb, 8, &mut out), 1);
        for class in FB_V2_CLASSES {
            assert_eq!(
                fb.alloc_v2(11, 4096, 0, OWNER_A, class),
                FbPick::NoFit {
                    scrub_inflight: true
                }
            );
        }
        assert_eq!(fb.complete_scrubs(11, |_, _| FbScrubFate::Quarantine(3)), 1);
        for class in FB_V2_CLASSES {
            assert_eq!(fb.alloc_v2(11, 4096, 0, OWNER_A, class), none);
        }
        assert_eq!(fb.alloc_v2(12, 4096, 0, OWNER_A, User), none);
        assert_eq!(fb.alloc_v2(11, 0, 0, OWNER_A, User), none);
        fb_v2_check(&fb, 11);

        // The opt-in: a hand-out takes its owner's own bytes first; nothing else changes.
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(12, 0, 18 * mb - 1));
        let mut b = [0u64; 8];
        for s in b.iter_mut() {
            *s = fb.alloc(12, 2 * mb, 0, OWNER_A).unwrap().0;
        }
        assert!(fb.free(12, b[0])); // A's bytes
        assert!(fb.free_with_tag(12, b[2], FB_TAG_CLEAN));
        assert!(fb.set_tag(12, b[4], OWNER_B));
        assert!(fb.free(12, b[4])); // B's bytes
        assert_eq!(fb.free_tag_at(12, b[0]), Some(OWNER_A));
        assert_eq!(fb.free_tag_at(12, b[4]), Some(OWNER_B));
        let cases = [
            (User, OWNER_A, b[0], OWNER_A),
            (User, OWNER_B, b[4], OWNER_B),
            (User, OWNER_C, b[2], FB_TAG_CLEAN),
            (KernelZeroed, FB_TAG_FOREIGN, b[2], FB_TAG_CLEAN),
            (KernelSelfZeroing, FB_TAG_FOREIGN, b[0], OWNER_A),
        ];
        for (class, owner, want, src_want) in cases {
            let (base, src) = fb_v2_ready(fb.alloc_v2(12, 2 * mb, 0, owner, class));
            assert_eq!((base, src), (want, src_want));
            assert!(fb.free_with_tag(12, base, src));
            assert_eq!(fb.free_tag_at(12, base), Some(src));
        }
        assert!(!fb_handout_needs_scrub(OWNER_A, OWNER_A, fb.owner_reuse()));
        // Without it, the owner's own bytes are DIRTY like any other.
        fb.set_owner_reuse(false);
        let (base, src) = fb_v2_ready(fb.alloc_v2(12, 2 * mb, 0, OWNER_A, User));
        assert_eq!((base, src), (b[2], FB_TAG_CLEAN));
        fb_v2_check(&fb, 12);
    }

    #[test]
    fn fb_v2_default_fold_coalesces_owner_frees() {
        // Item 5 (the v1 owner rule under the opt-in: the `fb_owner_tags_*` tests).
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(!fb.owner_reuse());
        assert!(fb.seed_gpu(5, 0, (1u64 << 30) - 1));
        assert_eq!(fb.take_kick_mask(), 1);
        assert_eq!((fb.region_gpu_at(0), fb.region_gpu_at(1), fb.region_gpu_at(64)), (5, 0, 0));
        assert_eq!(fb.take_kick_mask(), 0);
        let (a, _, _) = fb.alloc(5, 8 * mb, 0, OWNER_A).unwrap(); // [2M, 10M)
        let (b, bs, _) = fb.alloc(5, 8 * mb, 0, OWNER_B).unwrap(); // [10M, 18M)
        assert_eq!(fb.take_kick_mask(), 0, "a carve adds no DIRTY bytes");
        assert!(fb.free(5, a));
        assert_eq!(fb.free_tag_at(5, a), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.take_kick_mask(), 1);
        assert!(fb.pin(5, b));
        assert_eq!(fb.release_or_defer(5, b), FbRelease::Deferred);
        assert_eq!(fb.unpin(5, b), FbUnpin::Release(bs));
        assert_eq!(fb.free_tag_at(5, b), Some(FB_TAG_FOREIGN));
        // Both owners' frees and the seed coalesce into one FOREIGN extent.
        assert_eq!(fb.free_extent_count(5), 1);
        fb_v2_check(&fb, 5);
        // The owner gets FOREIGN memory back and must zero it, even its own last bytes.
        let (a2, src) = fb_v2_ready(fb.alloc_v2(5, 8 * mb, 0, OWNER_A, FbAllocClass::User));
        assert_eq!((a2, src), (a, FB_TAG_FOREIGN));
        assert!(fb_handout_needs_scrub(OWNER_A, src, false));
        assert_eq!(fb.alloc_tag(5, a2), Some(OWNER_A));
        assert!(fb.free_with_tag(5, a2, OWNER_A));
        assert_eq!(fb.free_tag_at(5, a), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_extent_count(5), 1);
        // CLEAN survives a free, and neither a CLEAN free nor a quarantine is scrub work.
        let (c, _, _) = fb.alloc(5, 4 * mb, 0, OWNER_C).unwrap();
        let (d, _, _) = fb.alloc(5, 4 * mb, 0, OWNER_C).unwrap();
        assert_eq!(fb.take_kick_mask(), 1);
        assert!(fb.set_tag(5, c, FB_TAG_CLEAN));
        assert!(fb.free(5, c));
        assert_eq!(fb.free_tag_at(5, c), Some(FB_TAG_CLEAN));
        assert!(fb.quarantine_alloc(5, d, 2));
        assert_eq!(fb.take_kick_mask(), 0);
        fb_v2_check(&fb, 5);
        // The opt-in brings the v1 rule back, and `clear_all` keeps the setting.
        fb.set_owner_reuse(true);
        let (e, _, _) = fb.alloc(5, 4 * mb, 0, OWNER_D).unwrap();
        assert!(fb.free(5, e));
        assert_eq!(fb.free_tag_at(5, e), Some(OWNER_D));
        fb.clear_all();
        assert!(fb.owner_reuse());
        assert_eq!(fb.take_kick_mask(), 0);
    }

    #[test]
    fn fb_v2_forget_session_tags_and_owner_paths_skip_specials() {
        // Item 6.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        fb.set_owner_reuse(true);
        assert!(fb.seed_gpu(6, 0, 18 * mb - 1));
        let mut b = [0u64; 8];
        for (i, s) in b.iter_mut().enumerate() {
            let owner = if i == 7 { OWNER_B } else { OWNER_A };
            *s = fb.alloc(6, 2 * mb, 0, owner).unwrap().0;
        }
        // b0 CLEAN, b2 SCRUB, b4 QUARANTINE, b5 A's bytes; b1, b3, b6 (A) and b7 (B) live.
        assert!(fb.free_with_tag(6, b[0], FB_TAG_CLEAN));
        assert!(fb.free_with_tag(6, b[2], FB_TAG_FOREIGN));
        assert!(fb.quarantine_alloc(6, b[4], 3));
        assert!(fb.free(6, b[5]));
        let mut out = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(6, 0, 1, 8 * mb, 8, &mut out), 1);
        assert_eq!(out[0], (b[2], 2 * mb), "owner-tagged extents are not claimed");
        fb_v2_check(&fb, 6);
        // retire_owner and taint never touch a special tag.
        assert_eq!(fb.retire_owner(fb_tag_scrub(0, 1)), 0);
        assert_eq!(fb.retire_owner(fb_tag_quarantine(3)), 0);
        assert_eq!(fb.free_tag_at(6, b[2]), Some(fb_tag_scrub(0, 1)));
        assert_eq!(fb.free_tag_at(6, b[4]), Some(fb_tag_quarantine(3)));
        assert!(fb.set_tag(6, b[3], fb_tag_quarantine(3)));
        assert!(fb.taint(6, b[3], OWNER_B));
        assert_eq!(fb.alloc_tag(6, b[3]), Some(fb_tag_quarantine(3)));
        assert!(fb.set_tag(6, b[3], OWNER_A));
        fb.take_kick_mask();
        // A's file closes: its live entries and its free extent turn FOREIGN, nothing else.
        assert_eq!(fb.retire_owner(OWNER_A), 4);
        assert_eq!(fb.take_kick_mask(), 1);
        assert_eq!(fb.free_tag_at(6, b[5]), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.alloc_tag(6, b[6]), Some(FB_TAG_FOREIGN));
        assert_eq!(fb.free_tag_at(6, b[2]), Some(fb_tag_scrub(0, 1)));
        assert_eq!(fb.free_tag_at(6, b[4]), Some(fb_tag_quarantine(3)));
        assert!(fb.free(6, b[7])); // B's bytes stay B's (opt-in)
        fb_v2_check(&fb, 6);
        // A new session over the live region: CLEAN, SCRUB and QUARANTINE become FOREIGN.
        assert_eq!(fb.forget_session_tags(6), 3);
        for i in [0usize, 2, 4, 5] {
            assert_eq!(fb.free_tag_at(6, b[i]), Some(FB_TAG_FOREIGN));
        }
        assert_eq!(fb.free_tag_at(6, b[7]), Some(OWNER_B));
        let c = fb.class_bytes(6);
        assert_eq!((c.clean, c.scrub, c.quar, c.dirty), (0, 0, 0, fb.free_bytes(6)));
        assert_eq!(fb.free_extent_count(6), 4); // b0, b2, b4+b5, b7
        assert_eq!(fb.forget_session_tags(6), 0);
        assert_eq!(fb.forget_session_tags(7), 0);
        fb_v2_check(&fb, 6);
    }

    struct FbV2Rng(u64);

    impl FbV2Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn fb_v2_counter_fuzz_keeps_every_class_exact() {
        // Item 7: random alloc, free, claim, complete and quarantine; after every step each
        // region's free list matches free = clean + dirty + scrub + quar.
        const LIVE_MAX: usize = 192;
        let mb = 1u64 << 20;
        let gpus = [0x21u32, 0x22];
        let owners = [OWNER_A, OWNER_B, FB_TAG_FOREIGN, FB_TAG_CLEAN, fb_tag_scrub(1, 1)];
        let sizes = [4096u64, 12 << 10, 64 << 10, 192 << 10, 2 * mb, 3 * mb, 6 * mb];
        let aligns = [0u64, 0, 64 << 10, 2 * mb];
        for owner_reuse in [false, true] {
            let mut rng = FbV2Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(owner_reuse));
            let mut fb = new_fb();
            fb.set_owner_reuse(owner_reuse);
            assert!(fb.seed_gpu(gpus[0], 0, 64 * mb - 1));
            assert!(fb.seed_gpu(gpus[1], 0, 34 * mb - 1));
            let mut live = [(0u32, 0u64, 0u64); LIVE_MAX];
            let mut n_live = 0usize;
            let mut gen = 1u64;
            // Operations that changed something: allocs, quarantines, claims, completions.
            let mut seen = [0u32; 4];
            for step in 0..6000u32 {
                let gpu = gpus[rng.below(2) as usize];
                let op = rng.below(100);
                if op < 34 && n_live < LIVE_MAX {
                    let size = sizes[rng.below(sizes.len() as u64) as usize];
                    let align = aligns[rng.below(aligns.len() as u64) as usize];
                    let owner = owners[rng.below(owners.len() as u64) as usize];
                    let pick = match rng.below(4) {
                        0 => fb
                            .alloc(gpu, size, align, owner)
                            .map_or(FbPick::NoFit { scrub_inflight: false }, |(base, size, src)| {
                                FbPick::Ready { base, size, src }
                            }),
                        c => fb.alloc_v2(gpu, size, align, owner, FB_V2_CLASSES[c as usize - 1]),
                    };
                    match pick {
                        FbPick::Ready { base, size: got, src } => {
                            assert!(!fb_tag_is_special(src));
                            assert!(got >= size && base % align.max(4096) == 0);
                            let (lo, hi) = fb.region(gpu).unwrap();
                            assert!(base >= lo && base + got <= hi);
                            for &(g, b, s) in &live[..n_live] {
                                assert!(g != gpu || base + got <= b || b + s <= base, "overlap");
                            }
                            live[n_live] = (gpu, base, got);
                            seen[0] += 1;
                            n_live += 1;
                        }
                        FbPick::NoFit { scrub_inflight } => {
                            if scrub_inflight {
                                assert!(fb.class_bytes(gpu).scrub != 0);
                            }
                        }
                    }
                } else if op < 56 && n_live != 0 {
                    let i = rng.below(n_live as u64) as usize;
                    let (g, base, size) = live[i];
                    match rng.below(4) {
                        0 => assert!(fb.free(g, base)),
                        1 => {
                            let tag = [FB_TAG_CLEAN, FB_TAG_FOREIGN, OWNER_A][rng.below(3) as usize];
                            assert!(fb.free_with_tag(g, base, tag));
                        }
                        2 => {
                            assert!(fb.quarantine_alloc(g, base, gen));
                            seen[1] += 1;
                        }
                        _ => {
                            assert!(fb.pin(g, base));
                            assert_eq!(fb.release_or_defer(g, base), FbRelease::Deferred);
                            assert_eq!(fb.unpin(g, base), FbUnpin::Release(size));
                        }
                    }
                    n_live -= 1;
                    live[i] = live[n_live];
                } else if op < 74 {
                    let before = fb.free_bytes(gpu);
                    let lane = rng.below(8) as u8;
                    let ticket = rng.next();
                    let budget = rng.below(48 * mb);
                    let max = rng.below(9) as usize;
                    let mut out = [(0u64, 0u64); 8];
                    let n = fb.claim_for_scrub(gpu, lane, ticket, budget, max, &mut out);
                    seen[2] += u32::from(n != 0);
                    assert!(n <= max);
                    let mut total = 0u64;
                    let mut prev_end = 0u64;
                    for &(base, len) in &out[..n] {
                        assert!(len != 0 && (base | len) & 0xfff == 0 && base >= prev_end);
                        assert_eq!(fb.free_tag_at(gpu, base), Some(fb_tag_scrub(lane, ticket)));
                        assert_eq!(
                            fb.free_tag_at(gpu, base + len - 4096),
                            Some(fb_tag_scrub(lane, ticket))
                        );
                        assert!(fb.touched_end(gpu) >= base + len);
                        total += len;
                        prev_end = base + len;
                    }
                    assert!(total <= budget);
                    assert_eq!(fb.free_bytes(gpu), before);
                    let r = fb.regions[fb.find_region_slot(gpu).unwrap()];
                    assert!(r.scrub_extents <= FB_MAX_SCRUB_EXTENTS);
                } else if op < 92 {
                    let q = gen;
                    let mut fate_rng = FbV2Rng(rng.next() | 1);
                    seen[3] += fb.complete_scrubs(gpu, |_, _| match fate_rng.below(4) {
                        0 => FbScrubFate::Pending,
                        1 => FbScrubFate::Clean,
                        2 => FbScrubFate::Foreign,
                        _ => FbScrubFate::Quarantine(q),
                    });
                } else if op < 95 {
                    // A session ends and the next one starts over the live region.
                    gen += 1;
                    fb.forget_session_tags(gpu);
                }
                // A session end bounds the specials, as the kernel's breaker does.
                let r = fb.regions[fb.find_region_slot(gpu).unwrap()];
                if r.specials > FB_MAX_SCRUB_EXTENTS + FB_MAX_QUARANTINE_EXTENTS {
                    gen += 1;
                    fb.forget_session_tags(gpu);
                }
                for g in gpus {
                    fb_v2_check(&fb, g);
                }
                let nodes = fb.free_extent_count(gpus[0]) + fb.free_extent_count(gpus[1]);
                assert!(nodes <= GSP_FB_MAX_FREE_EXTENTS, "step {step}");
            }
            assert!(seen.iter().all(|&k| k > 200), "fuzz did too little: {seen:?}");
            for &(g, base, _) in &live[..n_live] {
                assert!(fb.free(g, base));
            }
            // With the opt-in, freed bytes keep their owner until the owner's file closes.
            fb.retire_owner(OWNER_A);
            fb.retire_owner(OWNER_B);
            for g in gpus {
                fb.complete_scrubs(g, |_, _| FbScrubFate::Clean);
                fb.forget_session_tags(g);
                assert_eq!(fb.free_extent_count(g), 1);
                assert_eq!(fb.free_bytes(g), fb.total_bytes(g));
                fb_v2_check(&fb, g);
            }
        }
    }

    /// The carve `alloc_v2` must make when no merge is needed, found by a full scan of `gpu`'s
    /// free list: inside each alignment tier (strongest first) the lowest fitting extent of the
    /// best rank (own bytes with the opt-in, then CLEAN, then DIRTY for hand-outs; DIRTY, then
    /// CLEAN for self-zeroing pools; never a special). `(base, source tag)`.
    fn fb_v2_full_scan_pick(
        fb: &GspFbAllocator,
        gpu: u32,
        size: u64,
        owner: u64,
        class: FbAllocClass,
    ) -> Option<(u64, u64)> {
        let slot = fb.find_region_slot(gpu)?;
        let size = GspFbAllocator::align_up(size, FB_ALIGN_4K)?;
        let (tiers, n) = GspFbAllocator::tier_aligns(size, FB_ALIGN_4K);
        for &align in &tiers[..n] {
            let mut best: [Option<(u64, u64)>; 3] = [None; 3];
            let mut cur = fb.regions[slot].free_head;
            while cur != EXTENT_NONE {
                let e = fb.extents[usize::from(cur - 1)];
                cur = e.next;
                if fb_tag_is_special(e.tag) {
                    continue;
                }
                let rank = match class {
                    FbAllocClass::KernelSelfZeroing => usize::from(e.tag == FB_TAG_CLEAN),
                    _ if fb.owner_reuse() && owner != FB_TAG_FOREIGN && e.tag == owner => 0,
                    _ if e.tag == FB_TAG_CLEAN => 1,
                    _ => 2,
                };
                if best[rank].is_none() {
                    if let Some(at) = GspFbAllocator::carve_fit(e.start, e.end, size, align) {
                        best[rank] = Some((at, e.tag));
                    }
                }
            }
            if let Some(&pick) = best.iter().flatten().next() {
                return Some(pick);
            }
        }
        None
    }

    #[test]
    fn fb_v2_carve_stops_early_but_picks_what_a_full_scan_picks() {
        // A carve ends its pass at the first fit of the best rank its preference can give
        // (rank 1, CLEAN, for a default hand-out). On fragmented lists of every tag mix the
        // pick must stay the lowest fit of the best rank inside the strongest tier.
        let mb = 1u64 << 20;
        let sizes = [4096u64, 24 << 10, 64 << 10, 2 * mb, 5 * mb];
        let mut compared = 0u32;
        for owner_reuse in [false, true] {
            let mut rng = FbV2Rng(0x5c5c_0bad_cafe_f00d ^ u64::from(owner_reuse));
            let mut fb = new_fb();
            fb.set_owner_reuse(owner_reuse);
            assert!(fb.seed_gpu(0x31, 0, 384 * mb - 1));
            // Fragment: blocks of mixed sizes, every other one freed with a random tag, a few
            // claimed for a background round or quarantined.
            let mut live = [0u64; 160];
            let mut n_live = 0usize;
            while n_live < live.len() {
                let size = sizes[rng.below(sizes.len() as u64) as usize];
                let Some((base, _, _)) = fb.alloc(0x31, size, 0, OWNER_A) else {
                    break;
                };
                live[n_live] = base;
                n_live += 1;
            }
            assert!(n_live > 100, "{n_live} blocks");
            for (i, &base) in live[..n_live].iter().enumerate() {
                if i % 2 == 0 {
                    let tag =
                        [FB_TAG_CLEAN, FB_TAG_FOREIGN, OWNER_A, OWNER_B][rng.below(4) as usize];
                    assert!(fb.free_with_tag(0x31, base, tag));
                } else if i % 7 == 3 {
                    assert!(fb.quarantine_alloc(0x31, base, 5));
                }
            }
            let mut out = [(0u64, 0u64); 8];
            let _ = fb.claim_for_scrub(0x31, 2, 9, 3 * mb, 3, &mut out);
            fb_v2_check(&fb, 0x31);
            for _ in 0..600 {
                let size = sizes[rng.below(sizes.len() as u64) as usize];
                let class = FB_V2_CLASSES[rng.below(3) as usize];
                let owner = [OWNER_A, OWNER_B, OWNER_C, FB_TAG_FOREIGN][rng.below(4) as usize];
                let want = fb_v2_full_scan_pick(&fb, 0x31, size, owner, class);
                match fb.alloc_v2(0x31, size, 0, owner, class) {
                    FbPick::Ready { base, src, .. } => {
                        if let Some(w) = want {
                            assert_eq!((base, src), w, "size {size} class {class:?}");
                            compared += 1;
                        }
                        // Put it back where it was found, then reshape the list a little.
                        assert!(fb.free_with_tag(0x31, base, src));
                    }
                    FbPick::NoFit { .. } => assert_eq!(want, None),
                }
                if rng.below(4) == 0 {
                    if let Some((base, _, _)) = fb.alloc(0x31, 4096u64 << rng.below(6), 0, OWNER_B)
                    {
                        let tag = [FB_TAG_CLEAN, FB_TAG_FOREIGN, OWNER_B][rng.below(3) as usize];
                        assert!(fb.free_with_tag(0x31, base, tag));
                    }
                }
                fb_v2_check(&fb, 0x31);
            }
        }
        assert!(compared > 800, "too few picks compared: {compared}");
    }

    /// The top-down carve by a full scan: inside the strongest tier with any fit, the highest
    /// aligned position over every non-special extent. `(base, source tag)`.
    fn fb_top_down_full_scan_pick(fb: &GspFbAllocator, gpu: u32, size: u64, align: u64) -> Option<(u64, u64)> {
        let slot = fb.find_region_slot(gpu)?;
        let size = GspFbAllocator::align_up(size, FB_ALIGN_4K)?;
        let min_req = if align.is_power_of_two() && align > FB_ALIGN_4K { align } else { FB_ALIGN_4K };
        let (tiers, n) = GspFbAllocator::tier_aligns(size, min_req);
        for &a in &tiers[..n] {
            let mut best: Option<(u64, u64)> = None;
            let mut cur = fb.regions[slot].free_head;
            while cur != EXTENT_NONE {
                let e = fb.extents[usize::from(cur - 1)];
                cur = e.next;
                if fb_tag_is_special(e.tag) || e.end - e.start < size {
                    continue;
                }
                let at = (e.end - size) & !(a - 1);
                if at >= e.start && best.is_none_or(|(b, _)| at > b) {
                    best = Some((at, e.tag));
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    }

    #[test]
    fn fb_top_down_carve_takes_the_highest_fit_of_any_tag_and_never_a_special_extent() {
        let mb = 1u64 << 20;
        let sizes = [4096u64, 24 << 10, 64 << 10, 2 * mb, 5 * mb, 16 * mb];
        let mut rng = FbV2Rng(0x70d0_d0e5_eed5_a11e);
        let mut fb = new_fb();
        assert!(fb.seed_gpu(0x32, 0, 384 * mb - 1));
        // A QUARANTINE extent at the very top of the region and a SCRUB extent right below it,
        // where every top-down carve looks first: each carve must pass over both (I1).
        let top = 384 * mb;
        let td = FbAllocClass::KernelSelfZeroingTopDown;
        let (q, _) = fb_v2_ready(fb.alloc_v2(0x32, 8 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        let (sc, _) = fb_v2_ready(fb.alloc_v2(0x32, 8 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        assert_eq!((q, sc), (top - 8 * mb, top - 16 * mb));
        // The rest is held while the scrub claim runs, so the claim takes the range freed at sc.
        let (rest, _) = fb_v2_ready(fb.alloc_v2(
            0x32,
            sc - 2 * mb,
            2 * mb,
            FB_TAG_FOREIGN,
            FbAllocClass::KernelSelfZeroing,
        ));
        assert_eq!(rest, 2 * mb);
        assert!(fb.free(0x32, sc));
        let mut claimed = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(0x32, 3, 11, 8 * mb, 1, &mut claimed), 1);
        assert_eq!(claimed[0], (sc, 8 * mb));
        assert!(fb.quarantine_alloc(0x32, q, 4));
        assert!(fb.free(0x32, rest));
        fb_v2_check(&fb, 0x32);
        let mut live = [0u64; 160];
        let mut n_live = 0usize;
        while n_live < live.len() {
            let size = sizes[rng.below(4) as usize];
            let Some((base, _, _)) = fb.alloc(0x32, size, 0, OWNER_A) else {
                break;
            };
            live[n_live] = base;
            n_live += 1;
        }
        for (i, &base) in live[..n_live].iter().enumerate() {
            if i % 2 == 0 {
                let tag = [FB_TAG_CLEAN, FB_TAG_FOREIGN, OWNER_A, OWNER_B][rng.below(4) as usize];
                assert!(fb.free_with_tag(0x32, base, tag));
            } else if i % 7 == 3 {
                assert!(fb.quarantine_alloc(0x32, base, 5));
            }
        }
        let mut out = [(0u64, 0u64); 8];
        let _ = fb.claim_for_scrub(0x32, 2, 9, 3 * mb, 3, &mut out);
        fb_v2_check(&fb, 0x32);
        let mut compared = 0u32;
        for _ in 0..600 {
            let size = sizes[rng.below(sizes.len() as u64) as usize];
            let align = [0u64, 64 << 10, 2 * mb][rng.below(3) as usize];
            let want = fb_top_down_full_scan_pick(&fb, 0x32, size, align);
            match fb.alloc_v2(0x32, size, align, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown) {
                FbPick::Ready { base, src, .. } => {
                    if let Some(w) = want {
                        assert_eq!((base, src), w, "size {size} align {align}");
                        compared += 1;
                    }
                    assert!(!fb_tag_is_special(src));
                    assert!(base + GspFbAllocator::align_up(size, FB_ALIGN_4K).unwrap() <= sc);
                    assert!(fb.free_with_tag(0x32, base, src));
                }
                FbPick::NoFit { .. } => assert_eq!(want, None),
            }
            fb_v2_check(&fb, 0x32);
        }
        assert!(compared > 400, "too few picks compared: {compared}");
    }

    /// The top-down carve facing a SCRUB and a QUARANTINE extent at the region top, the highest
    /// fits there are: it takes the next carvable extent down, never a special one (I1).
    #[test]
    fn fb_top_down_carve_passes_over_scrub_and_quarantine_extents_at_the_region_top() {
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(9, 0, (1u64 << 30) - 1));
        let top = 1u64 << 30;
        let td = FbAllocClass::KernelSelfZeroingTopDown;
        let (a, _) = fb_v2_ready(fb.alloc_v2(9, 16 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        let (b, _) = fb_v2_ready(fb.alloc_v2(9, 16 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        let (c, _) = fb_v2_ready(fb.alloc_v2(9, 16 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        assert_eq!((a, b, c), (top - 16 * mb, top - 32 * mb, top - 48 * mb));
        // Everything below is CLEAN, so the scrub claim finds only the range freed at a.
        let (low, _) = fb_v2_ready(fb.alloc_v2(9, c - 2 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing));
        assert_eq!(low, 2 * mb);
        assert!(fb.free_with_tag(9, low, FB_TAG_CLEAN));
        assert!(fb.free(9, a));
        let mut out = [(0u64, 0u64); 8];
        assert_eq!(fb.claim_for_scrub(9, 3, 11, 16 * mb, 1, &mut out), 1);
        assert_eq!(out[0], (a, 16 * mb));
        assert!(fb.quarantine_alloc(9, b, 4));
        assert!(fb.free(9, c));
        fb_v2_check(&fb, 9);
        // SCRUB [a, top) and QUARANTINE [b, a) hold the highest fits; the carve takes [c, b).
        let (got, src) = fb_v2_ready(fb.alloc_v2(9, 16 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        assert_eq!((got, src), (c, FB_TAG_FOREIGN));
        // Then the top of the CLEAN memory below, the 64 KiB tier first for a 4 KiB page.
        let (slab, src) = fb_v2_ready(fb.alloc_v2(9, 2 * mb, 2 * mb, FB_TAG_FOREIGN, td));
        assert_eq!((slab, src), (c - 2 * mb, FB_TAG_CLEAN));
        let (page, src) = fb_v2_ready(fb.alloc_v2(9, 4096, 0, FB_TAG_FOREIGN, td));
        assert_eq!((page, src), (c - 2 * mb - (64 << 10), FB_TAG_CLEAN));
        fb_v2_check(&fb, 9);
        for x in [got, slab, page] {
            assert!(fb.free(9, x));
        }
        fb_v2_check(&fb, 9);
    }

    #[test]
    fn fb_top_down_carve_lands_at_the_region_top_and_returns_there() {
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(7, 0, (1u64 << 30) - 1));
        let top = 1u64 << 30;
        // Bottom-up classes start at the region start (2 MiB), as before.
        let (low, _) = fb_v2_ready(fb.alloc_v2(7, 16 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing));
        assert_eq!(low, 2 * mb);
        assert_eq!(fb.touched_end(7), 18 * mb);
        // Top down: the last 16 MiB of the region, whatever the free memory below holds.
        let (hi, src) = fb_v2_ready(fb.alloc_v2(7, 16 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
        assert_eq!((hi, src), (top - 16 * mb, FB_TAG_FOREIGN));
        // The touched end follows the carve, so the unload walk covers everything below it.
        assert_eq!(fb.touched_end(7), top);
        // A 2 MiB slab chunk goes right below it; freed and carved again, the same place.
        let (slab, _) = fb_v2_ready(fb.alloc_v2(7, 2 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
        assert_eq!(slab, top - 18 * mb);
        assert!(fb.free(7, hi));
        let (again, _) = fb_v2_ready(fb.alloc_v2(7, 16 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
        assert_eq!(again, hi);
        // A CLEAN extent above a DIRTY one is taken: placement, not content, decides.
        assert!(fb.free_with_tag(7, again, FB_TAG_CLEAN));
        let (clean, src) = fb_v2_ready(fb.alloc_v2(7, 4 * mb, 2 * mb, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
        assert_eq!((clean, src), (top - 4 * mb, FB_TAG_CLEAN));
        // A 4 KiB request: the 64 KiB tier comes first, so the highest 64 KiB-aligned page.
        let (page, _) = fb_v2_ready(fb.alloc_v2(7, 4096, 0, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
        assert_eq!(page, top - 4 * mb - (64 << 10));
        fb_v2_check(&fb, 7);
        for b in [low, slab, clean, page] {
            assert!(fb.free(7, b));
        }
        fb_v2_check(&fb, 7);
    }

    #[test]
    fn fb_v2_claim_raises_touched_end_and_unload_cursor_sees_specials() {
        // Item 10.
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(6, 0, (1u64 << 30) - 1));
        let (a, _, _) = fb.alloc(6, 2 * mb, 0, FB_TAG_FOREIGN).unwrap();
        assert_eq!((a, fb.touched_end(6)), (2 * mb, 4 * mb));
        assert!(fb.free(6, a));
        let mut out = [(0u64, 0u64); 8];
        // A prefix of the bottom extent.
        assert_eq!(fb.claim_for_scrub(6, 2, 5, 8 * mb, 8, &mut out), 1);
        assert_eq!(out[0], (2 * mb, 8 * mb));
        assert_eq!(fb.touched_end(6), 10 * mb);
        assert_eq!(fb.free_tag_at(6, 10 * mb - 4096), Some(fb_tag_scrub(2, 5)));
        assert_eq!(fb.free_tag_at(6, 10 * mb), Some(FB_TAG_FOREIGN));
        // The budget is whole pages; no budget, no range or no region claims nothing.
        assert_eq!(fb.claim_for_scrub(6, 2, 6, 0x1fff, 8, &mut out), 1);
        assert_eq!(out[0], (10 * mb, 0x1000));
        assert_eq!(fb.touched_end(6), 10 * mb + 0x1000);
        assert_eq!(fb.claim_for_scrub(6, 2, 7, 0xfff, 8, &mut out), 0);
        assert_eq!(fb.claim_for_scrub(6, 2, 7, mb, 0, &mut out), 0);
        assert_eq!(fb.claim_for_scrub(9, 2, 7, mb, 8, &mut out), 0);
        fb_v2_check(&fb, 6);
        // [2M, 10M) CLEAN, [10M, +4K) QUARANTINE, then SCRUB [+4K, +1M), then FOREIGN.
        let done = fb.complete_scrubs(6, |_, ticket| {
            if ticket == 5 {
                FbScrubFate::Clean
            } else {
                FbScrubFate::Quarantine(4)
            }
        });
        assert_eq!(done, 2);
        assert_eq!(fb.claim_for_scrub(6, 1, 8, mb, 8, &mut out), 1);
        let q = 10 * mb;
        assert_eq!(out[0], (q + 0x1000, mb));
        let mut r = [(0u64, 0u64); 8];
        let m = unclean_ranges(&fb, 6, 0, 12 * mb, &mut r);
        assert_eq!(
            &r[..m],
            &[
                (q, q + 0x1000),
                (q + 0x1000, q + 0x1000 + mb),
                (q + 0x1000 + mb, 12 * mb)
            ]
        );
        let m = unclean_ranges(&fb, 6, 0, 10 * mb, &mut r);
        assert_eq!(m, 0, "CLEAN is skipped");
        fb_v2_check(&fb, 6);
    }

    #[test]
    fn fb_v2_quarantine_alloc_frees_its_slot_and_free_with_tag() {
        // Item 11.
        const K64: u64 = 64 << 10;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(1, 0, (8u64 << 30) - 1));
        let mut bases = [0u64; MAX_GSP_FB_ALLOCS];
        for slot in &mut bases {
            *slot = fb.alloc(1, K64, 0, OWNER_A).unwrap().0;
        }
        assert!(fb.alloc(1, K64, 0, OWNER_A).is_none());
        assert_eq!(
            fb.alloc_v2(1, K64, 0, OWNER_A, FbAllocClass::User),
            FbPick::NoFit {
                scrub_inflight: false
            }
        );
        let allocated = fb.allocated_bytes(1);
        // Pinned: refused, nothing changes.
        assert!(fb.pin(1, bases[5]));
        assert!(!fb.quarantine_alloc(1, bases[5], 2));
        assert_eq!(fb.alloc_tag(1, bases[5]), Some(OWNER_A));
        // Unpinned: a QUARANTINE free extent, its hash slot freed, still counted as used.
        assert!(fb.quarantine_alloc(1, bases[6], 2));
        assert_eq!(fb.alloc_tag(1, bases[6]), None);
        assert_eq!(fb.free_tag_at(1, bases[6]), Some(fb_tag_quarantine(2)));
        assert_eq!(fb.alloc_count(1), MAX_GSP_FB_ALLOCS - 1);
        assert_eq!(fb.allocated_bytes(1), allocated - K64);
        assert_eq!(fb.class_bytes(1).quar, K64);
        // The freed slot serves a new allocation, which never lands in the quarantined range.
        let (base, src) = fb_v2_ready(fb.alloc_v2(1, K64, 0, OWNER_B, FbAllocClass::User));
        assert_eq!(src, FB_TAG_FOREIGN);
        assert!(base >= bases[MAX_GSP_FB_ALLOCS - 1] + K64);
        assert!(!fb.quarantine_alloc(1, base + 4096, 2));
        assert!(!fb.quarantine_alloc(2, base, 2));
        // free_with_tag(CLEAN): CLEAN, and a hand-out takes it first, unscrubbed.
        assert!(fb.free_with_tag(1, bases[7], FB_TAG_CLEAN));
        assert_eq!(fb.free_tag_at(1, bases[7]), Some(FB_TAG_CLEAN));
        assert_eq!(fb.class_bytes(1).clean, K64);
        assert_eq!(
            fb.alloc_v2(1, K64, 0, OWNER_C, FbAllocClass::User),
            FbPick::Ready {
                base: bases[7],
                size: K64,
                src: FB_TAG_CLEAN
            }
        );
        assert!(!fb.free_with_tag(1, bases[6], FB_TAG_CLEAN));
        assert!(!fb.free_with_tag(3, bases[8], FB_TAG_CLEAN));
        fb_v2_check(&fb, 1);
    }

    /// One fill of the background scrubber (kernel/vram_scrub_bg.rs) over `lanes`: up to
    /// `per_lane` rounds of `round` bytes outstanding per lane, each claimed under the lane's
    /// next ticket. Returns the rounds claimed.
    fn fb_v2_bg_fill(
        fb: &mut GspFbAllocator,
        gpu: u32,
        lanes: u8,
        (round, per_lane): (u64, usize),
        last: &mut [u64; 4],
        done: &[u64; 4],
    ) -> usize {
        let mut out = [(0u64, 0u64); 8];
        let mut rounds = 0usize;
        for k in 0..4usize {
            if lanes & (1 << k) == 0 {
                continue;
            }
            while ((last[k] - done[k]) as usize) < per_lane && fb.class_bytes(gpu).dirty != 0 {
                let ticket = last[k] + 1;
                let n = fb.claim_for_scrub(
                    gpu,
                    k as u8,
                    ticket,
                    round,
                    crate::gpu::ce_scrub_channel::SCRUB_BG_ROUND_RANGES,
                    &mut out,
                );
                if n == 0 {
                    return rounds;
                }
                assert!(out[..n].iter().map(|r| r.1).sum::<u64>() <= round);
                last[k] = ticket;
                rounds += 1;
            }
        }
        rounds
    }

    /// The background reap: every SCRUB extent resolved by its lane's state.
    fn fb_v2_bg_reap(
        fb: &mut GspFbAllocator,
        gpu: u32,
        lanes: &[crate::gpu::ce_scrub_channel::BgLane; 4],
        gen: u64,
    ) -> u32 {
        use crate::gpu::ce_scrub_channel::bg_round_fate;
        fb.complete_scrubs(gpu, |lane, ticket| {
            bg_round_fate(
                ticket,
                lanes.get(usize::from(lane)).copied().unwrap_or_default(),
                gen,
            )
        })
    }

    #[test]
    fn fb_v2_background_rounds_sweep_bottom_up_and_feed_hand_outs() {
        // Commit 5 flow at the allocator: the seed sweep claims FOREIGN bottom up, hand-outs
        // take CLEAN first and never SCRUB, a failed lane's rounds resolve by its semaphore and
        // its free, and a request that only SCRUB memory could serve waits (NoFit with
        // scrub_inflight) until a drain turns it CLEAN.
        use crate::gpu::ce_scrub_channel::{bg_lane_mask, bg_round_plan, BgLane};
        let mb = 1u64 << 20;
        let (gpu, gen) = (4u32, 7u64);
        let mut fb = new_fb();
        assert!(fb.seed_gpu(gpu, 0, (1u64 << 30) - 1));
        // The region starts above the first 2 MiB.
        let b0 = 2 * mb;
        assert_eq!(fb.region(gpu), Some((b0, 1 << 30)));
        assert_eq!(fb.take_kick_mask(), 1, "a seed asks for a sweep");
        assert_eq!(fb.class_bytes(gpu).dirty, 1022 * mb);
        // Four ready lanes: the background uses the two highest, two 128 MiB rounds each.
        let mut last = [0u64; 4];
        let mut done = [0u64; 4];
        let mut lanes = [BgLane {
            known: true,
            ..BgLane::default()
        }; 4];
        let plan = bg_round_plan(0x0f);
        let bg = bg_lane_mask(0x0f, 2, false);
        assert_eq!(bg, 0x0c);
        assert_eq!(fb_v2_bg_fill(&mut fb, gpu, bg, plan, &mut last, &done), 4);
        assert_eq!(last, [0, 0, 2, 2]);
        let c = fb.class_bytes(gpu);
        assert_eq!((c.clean, c.scrub, c.dirty), (0, 512 * mb, 510 * mb));
        assert_eq!(fb.free_bytes(gpu), 1022 * mb, "SCRUB is free");
        assert_eq!(fb.free_tag_at(gpu, b0), Some(fb_tag_scrub(2, 1)));
        assert_eq!(fb.free_tag_at(gpu, b0 + 128 * mb), Some(fb_tag_scrub(2, 2)));
        assert_eq!(fb.free_tag_at(gpu, b0 + 256 * mb), Some(fb_tag_scrub(3, 1)));
        assert_eq!(fb.free_tag_at(gpu, b0 + 511 * mb), Some(fb_tag_scrub(3, 2)));
        fb_v2_check(&fb, gpu);
        // Nothing CLEAN yet: a hand-out takes DIRTY memory above the rounds (and scrubs it).
        let (a, src) = fb_v2_ready(fb.alloc_v2(gpu, 64 * mb, 0, OWNER_A, FbAllocClass::User));
        assert_eq!((a, src), (b0 + 512 * mb, FB_TAG_FOREIGN));
        // Lane 2 completes both rounds: the bottom 256 MiB is CLEAN, one extent.
        done[2] = 2;
        lanes[2].done = 2;
        assert_eq!(fb_v2_bg_reap(&mut fb, gpu, &lanes, gen), 2);
        assert_eq!(fb.class_bytes(gpu).clean, 256 * mb);
        assert_eq!(fb.free_tag_at(gpu, b0 + 255 * mb), Some(FB_TAG_CLEAN));
        // The next hand-out takes it, unscrubbed.
        let (b, src) = fb_v2_ready(fb.alloc_v2(gpu, 64 * mb, 0, OWNER_B, FbAllocClass::User));
        assert_eq!((b, src), (b0, FB_TAG_CLEAN));
        // Lane 3 fails after its first round and GSP-RM does not confirm its free: round 1 is
        // CLEAN, round 2 QUARANTINE, counted as used and never handed out.
        lanes[3] = BgLane {
            known: true,
            failed: true,
            confirmed: false,
            done: 1,
        };
        assert_eq!(fb_v2_bg_reap(&mut fb, gpu, &lanes, gen), 2);
        assert_eq!(fb.free_tag_at(gpu, b0 + 300 * mb), Some(FB_TAG_CLEAN));
        assert_eq!(fb.free_tag_at(gpu, b0 + 400 * mb), Some(fb_tag_quarantine(gen)));
        let c = fb.class_bytes(gpu);
        assert_eq!((c.clean, c.quar, c.scrub, c.dirty), (320 * mb, 128 * mb, 0, 446 * mb));
        fb_v2_check(&fb, gpu);
        // Lanes 0..2 stay ready: the background now fills lanes 1 and 2 and claims the rest.
        let bg = bg_lane_mask(0x07, 2, false);
        assert_eq!(bg, 0x06);
        assert_eq!(fb_v2_bg_fill(&mut fb, gpu, bg, plan, &mut last, &done), 4);
        assert_eq!(last, [0, 2, 4, 2]);
        let c = fb.class_bytes(gpu);
        assert_eq!((c.dirty, c.scrub), (0, 446 * mb));
        // 446 MiB fits only over SCRUB memory: no carve, no merge across it, so the hand-out
        // waits for the rounds instead of failing.
        assert_eq!(
            fb.alloc_v2(gpu, 446 * mb, 0, OWNER_A, FbAllocClass::User),
            FbPick::NoFit {
                scrub_inflight: true
            }
        );
        fb_v2_check(&fb, gpu);
        // The drain: lanes 1 and 2 complete; the top 446 MiB is one CLEAN extent.
        done[1] = 2;
        done[2] = 4;
        lanes[1].done = 2;
        lanes[2].done = 4;
        assert_eq!(fb_v2_bg_reap(&mut fb, gpu, &lanes, gen), 4);
        assert_eq!(
            fb.alloc_v2(gpu, 446 * mb, 0, OWNER_A, FbAllocClass::User),
            FbPick::Ready {
                base: b0 + 576 * mb,
                size: 446 * mb,
                src: FB_TAG_CLEAN
            }
        );
        assert_eq!(fb.class_bytes(gpu).quar, 128 * mb, "QUARANTINE stays out");
        fb_v2_check(&fb, gpu);
        assert_eq!(done, [0, 2, 4, 0]);
    }

    #[test]
    fn rc_notify_targets_select_channel_then_its_tsg() {
        let mut tbl = new_rt();
        let (cli, other_cli) = (0xc1d0_0001u32, 0xc1d0_0002u32);
        let (gpu, other_gpu) = (0x0200u32, 0x0300u32);
        let (gr_tsg, ce_tsg) = (0x5c00_0010u32, 0x5c00_0030u32);
        let ch = |client: u32, object: u32, gpu_id: u32, tsg: u32, chid: u32, hw: bool| {
            GspChannelMeta {
                client,
                object,
                gpu_id,
                class: 0xc56f,
                tsg_handle: tsg,
                chid,
                flags: GspChannelMeta::pack_flags(hw, false, false, false),
                ..GspChannelMeta::EMPTY
            }
        };
        let tsg = |client: u32, object: u32, gpu_id: u32| GspTsgMeta {
            client,
            object,
            gpu_id,
            ..GspTsgMeta::EMPTY
        };
        assert!(tbl.track_tsg(tsg(cli, gr_tsg, gpu)));
        assert!(tbl.track_tsg(tsg(cli, ce_tsg, gpu)));
        assert!(tbl.track_tsg(tsg(other_cli, gr_tsg, other_gpu)));
        assert!(tbl.track_tsg(tsg(other_cli, 0x5c00_0040, gpu)));
        // GR TSG: three channels with CPU-owned ChIDs 1..3; a CE channel with ChID 9.
        assert!(tbl.track_channel(ch(cli, 0x5c00_001a, gpu, gr_tsg, 1, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_001b, gpu, gr_tsg, 2, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_001c, gpu, gr_tsg, 3, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_0031, gpu, ce_tsg, 9, true)));
        // Same ChID on another GPU, and a channel whose chid is still the session cid 4.
        assert!(tbl.track_channel(ch(other_cli, 0x5c00_0050, other_gpu, gr_tsg, 1, true)));
        assert!(tbl.track_channel(ch(other_cli, 0x5c00_0051, gpu, 0x5c00_0040, 4, false)));
        // Two channels allocated straight under the client's Device: each has an internal TSG
        // of its own in stock, so the shared parent handle is no TSG.
        let device = 0x5c00_0001u32;
        assert!(tbl.track_channel(ch(cli, 0x5c00_0060, gpu, device, 20, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_0061, gpu, device, 21, true)));

        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        let objects = |tbl: &GspRouteTable, out: &[u16], n: usize| -> [u32; 4] {
            let mut o = [0u32; 4];
            for k in 0..n {
                o[k] = tbl.channel_slot(usize::from(out[k])).unwrap().object;
            }
            o
        };

        // TSG scope: the RC'd channel first, then the rest of its TSG, nothing else.
        let n = tbl.rc_notify_targets(gpu, 2, RC_TSG, &mut out);
        assert_eq!(n, 3);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_001b, 0x5c00_001a, 0x5c00_001c, 0]);
        // Channel scope: only the RC'd channel.
        let n = tbl.rc_notify_targets(gpu, 2, 0, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_001b, 0, 0, 0]);
        // The CE TSG holds one channel.
        let n = tbl.rc_notify_targets(gpu, 9, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0031, 0, 0, 0]);
        // The GPU is part of the key.
        let n = tbl.rc_notify_targets(other_gpu, 1, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0050, 0, 0, 0]);
        // TSG scope on a channel whose parent is a Device: that channel only.
        let n = tbl.rc_notify_targets(gpu, 20, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0060, 0, 0, 0]);
        let n = tbl.rc_notify_targets(gpu, 21, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0061, 0, 0, 0]);
        // Once its TSG is gone, a channel is notified alone as well.
        tbl.remove_object(cli, ce_tsg);
        let n = tbl.rc_notify_targets(gpu, 9, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0031, 0, 0, 0]);
        // A session cid never matches; an unknown ChID matches nothing.
        assert_eq!(tbl.rc_notify_targets(gpu, 4, RC_TSG, &mut out), 0);
        assert_eq!(tbl.rc_notify_targets(gpu, 77, RC_TSG, &mut out), 0);
        // A short output keeps the RC'd channel and stops there.
        let mut one = [0u16; 1];
        assert_eq!(tbl.rc_notify_targets(gpu, 3, RC_TSG, &mut one), 1);
        assert_eq!(tbl.channel_slot(usize::from(one[0])).unwrap().object, 0x5c00_001c);
        assert_eq!(tbl.rc_notify_targets(gpu, 3, RC_TSG, &mut []), 0);
        // A freed channel is no longer a target.
        tbl.remove_object(cli, 0x5c00_001b);
        let n = tbl.rc_notify_targets(gpu, 1, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_001a, 0x5c00_001c, 0, 0]);
        assert_eq!(tbl.rc_notify_targets(gpu, 2, RC_TSG, &mut out), 0);
        assert!(tbl.channel_slot(MAX_GSP_CHANNELS).is_none());
    }

    #[test]
    fn a_freed_tsg_takes_its_channels_out_of_the_rc_targets_before_their_chids_are_reused() {
        let mut tbl = new_rt();
        let (a, b) = (0xc1d0_0001u32, 0xc1d0_0002u32);
        let gpu = 0x0200u32;
        let (dev_a, tsg_t) = (0x5c00_0001u32, 0x5c00_0010u32);
        let (dev_b, tsg_b) = (0x5c00_0002u32, 0x5c00_0011u32);
        let ch = |client: u32, object: u32, tsg: u32, chid: u32| GspChannelMeta {
            client,
            object,
            gpu_id: gpu,
            class: 0xc56f,
            tsg_handle: tsg,
            chid,
            flags: GspChannelMeta::FLAG_CHID_HW,
            notif_backing: 0x100 + u64::from(chid),
            ..GspChannelMeta::EMPTY
        };
        let tsg = |client: u32, object: u32, parent: u32| GspTsgMeta {
            client,
            object,
            gpu_id: gpu,
            parent,
            dma_rq: [0x7000 + u64::from(object & 0xff), 0],
            ..GspTsgMeta::EMPTY
        };
        // Client A: TSG T under its Device with channel X (CPU ChID 1, route slot 0) and a
        // sibling X2 (ChID 2).
        assert!(tbl.track_tsg(tsg(a, tsg_t, dev_a)));
        assert!(tbl.track_object(a, 0x5c00_001a, gpu, 0xc56f));
        assert!(tbl.track_channel(ch(a, 0x5c00_001a, tsg_t, 1)));
        assert!(tbl.track_channel(ch(a, 0x5c00_001b, tsg_t, 2)));

        // A frees T while X and X2 are still allocated: GSP-RM frees them with it, and their
        // ChIDs go back to the pool, so their routes must go too.
        tbl.remove_object(a, tsg_t);
        let mut chans = [GspChannelMeta::EMPTY; MAX_GSP_CHANNELS];
        let mut tsgs = [GspTsgMeta::EMPTY; MAX_GSP_TSGS];
        assert_eq!(tbl.remove_children_of(a, tsg_t, &mut chans, &mut tsgs), (2, 0));
        assert_eq!((chans[0].object, chans[0].notif_backing), (0x5c00_001a, 0x101));
        assert_eq!((chans[1].object, chans[1].notif_backing), (0x5c00_001b, 0x102));
        assert!(tbl.lookup_channel(a, 0x5c00_001a).is_none());
        // The handle entry stays: GSP-RM answers a later free of the stale handle.
        assert_eq!(tbl.lookup_object(a, 0x5c00_001a), Some((gpu, 0xc56f)));

        // Client B's next channel Y gets ChID 1 back; an RC on ChID 1 now names Y alone, and
        // with TSG scope Y's own TSG peer, never A's stale channel.
        assert!(tbl.track_tsg(tsg(b, tsg_b, dev_b)));
        assert!(tbl.track_channel(ch(b, 0x5c00_00b1, tsg_b, 1)));
        assert!(tbl.track_channel(ch(b, 0x5c00_00b2, tsg_b, 3)));
        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        let n = tbl.rc_notify_targets(gpu, 1, RC_TSG, &mut out);
        assert_eq!(n, 2);
        assert_eq!(tbl.channel_slot(usize::from(out[0])).unwrap().object, 0x5c00_00b1);
        assert_eq!(tbl.channel_slot(usize::from(out[1])).unwrap().object, 0x5c00_00b2);
        assert_eq!(tbl.rc_notify_targets(gpu, 2, RC_TSG, &mut out), 0);
        // Nothing of B is a child of A's handles, even where the handle values coincide.
        assert_eq!(tbl.remove_children_of(a, tsg_b, &mut chans, &mut tsgs), (0, 0));
        assert_eq!(tbl.rc_notify_targets(gpu, 1, 0, &mut out), 1);
    }

    #[test]
    fn a_freed_device_takes_its_tsgs_and_all_their_channels_and_nothing_else() {
        let mut tbl = new_rt();
        let (a, b) = (0xc1d0_0001u32, 0xc1d0_0002u32);
        let gpu = 0x0200u32;
        let (dev, dev2) = (0x5c00_0001u32, 0x5c00_0002u32);
        let (gr, ce, other) = (0x5c00_0010u32, 0x5c00_0030u32, 0x5c00_0050u32);
        let ch = |client: u32, object: u32, parent: u32, chid: u32| GspChannelMeta {
            client,
            object,
            gpu_id: gpu,
            class: 0xc56f,
            tsg_handle: parent,
            chid,
            flags: GspChannelMeta::FLAG_CHID_HW,
            ..GspChannelMeta::EMPTY
        };
        let tsg = |client: u32, object: u32, parent: u32| GspTsgMeta {
            client,
            object,
            gpu_id: gpu,
            parent,
            ..GspTsgMeta::EMPTY
        };
        // Device `dev`: GR TSG with two channels, CE TSG with one, a channel straight under the
        // Device. Device `dev2` of the same client: one TSG with one channel. Client B uses the
        // same handle values.
        assert!(tbl.track_tsg(tsg(a, gr, dev)));
        assert!(tbl.track_tsg(tsg(a, ce, dev)));
        assert!(tbl.track_tsg(tsg(a, other, dev2)));
        assert!(tbl.track_tsg(tsg(b, gr, dev)));
        assert!(tbl.track_channel(ch(a, 0x5c00_001a, gr, 1)));
        assert!(tbl.track_channel(ch(a, 0x5c00_001b, gr, 2)));
        assert!(tbl.track_channel(ch(a, 0x5c00_0031, ce, 3)));
        assert!(tbl.track_channel(ch(a, 0x5c00_0060, dev, 4)));
        assert!(tbl.track_channel(ch(a, 0x5c00_0051, other, 5)));
        assert!(tbl.track_channel(ch(b, 0x5c00_001a, gr, 6)));

        tbl.remove_object(a, dev);
        let mut chans = [GspChannelMeta::EMPTY; MAX_GSP_CHANNELS];
        let mut tsgs = [GspTsgMeta::EMPTY; MAX_GSP_TSGS];
        assert_eq!(tbl.remove_children_of(a, dev, &mut chans, &mut tsgs), (4, 2));
        let mut objs: [u32; 4] = core::array::from_fn(|k| chans[k].object);
        objs.sort_unstable();
        assert_eq!(objs, [0x5c00_001a, 0x5c00_001b, 0x5c00_0031, 0x5c00_0060]);
        assert!(chans[..4].iter().all(|c| c.client == a));
        assert_eq!([tsgs[0].object, tsgs[1].object], [gr, ce]);
        assert!(tbl.lookup_tsg(a, gr).is_none() && tbl.lookup_tsg(a, ce).is_none());
        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        for chid in 1..=4 {
            assert_eq!(tbl.rc_notify_targets(gpu, chid, RC_TSG, &mut out), 0);
        }
        // The other Device's TSG and channel, and client B's, stay.
        assert!(tbl.lookup_tsg(a, other).is_some());
        assert!(tbl.lookup_tsg(b, gr).is_some());
        assert_eq!(tbl.rc_notify_targets(gpu, 5, RC_TSG, &mut out), 1);
        assert_eq!(tbl.rc_notify_targets(gpu, 6, RC_TSG, &mut out), 1);
        // A short output still drops every child; only what fits is reported.
        let mut one = [GspChannelMeta::EMPTY; 1];
        assert_eq!(tbl.remove_children_of(a, dev2, &mut one, &mut []), (1, 0));
        assert_eq!(one[0].object, 0x5c00_0051);
        assert!(tbl.lookup_tsg(a, other).is_none());
        assert_eq!(tbl.rc_notify_targets(gpu, 5, RC_TSG, &mut out), 0);
        // A null parent or client drops nothing.
        assert_eq!(tbl.remove_children_of(b, 0, &mut chans, &mut tsgs), (0, 0));
        assert_eq!(tbl.remove_children_of(0, dev, &mut chans, &mut tsgs), (0, 0));
        assert_eq!(tbl.rc_notify_targets(gpu, 6, RC_TSG, &mut out), 1);
    }

    #[test]
    fn rc_records_on_a_per_runlist_chid_gpu_name_their_channel_by_runlist_and_chid() {
        let mut tbl = new_rt();
        let (cli, other_cli) = (0xc1d0_0001u32, 0xc1d0_0002u32);
        let (gpu, other_gpu) = (0x0200u32, 0x0300u32);
        let (gr_tsg, ce_tsg, device) = (0x5c00_0010u32, 0x5c00_0030u32, 0x5c00_0001u32);
        let ch = |client: u32, object: u32, gpu_id: u32, tsg: u32, runlist_id: u32, chid: u32, hw| {
            GspChannelMeta {
                client,
                object,
                gpu_id,
                class: 0xca6f,
                tsg_handle: tsg,
                runlist_id,
                chid,
                flags: GspChannelMeta::pack_flags(hw, false, false, false),
                ..GspChannelMeta::EMPTY
            }
        };
        let tsg = |client: u32, object: u32, gpu_id: u32| GspTsgMeta {
            client,
            object,
            gpu_id,
            ..GspTsgMeta::EMPTY
        };
        assert!(tbl.track_tsg(tsg(cli, gr_tsg, gpu)));
        assert!(tbl.track_tsg(tsg(cli, ce_tsg, gpu)));
        assert!(tbl.track_tsg(tsg(other_cli, gr_tsg, other_gpu)));
        // GR TSG on runlist 1: ChIDs 3 and 4. CE TSG on runlist 4: ChID 3 as well, which a
        // per-runlist ChID space allows. A channel whose ChID is no hardware ChID (runlist 9,
        // ChID 3), the other GPU's runlist-1 ChID 3, and a channel straight under the Device.
        assert!(tbl.track_channel(ch(cli, 0x5c00_001a, gpu, gr_tsg, 1, 3, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_001b, gpu, gr_tsg, 1, 4, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_0031, gpu, ce_tsg, 4, 3, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_0041, gpu, device, 9, 3, false)));
        assert!(tbl.track_channel(ch(other_cli, 0x5c00_0050, other_gpu, gr_tsg, 1, 3, true)));
        assert!(tbl.track_channel(ch(cli, 0x5c00_0060, gpu, device, 4, 7, true)));

        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        let objects = |tbl: &GspRouteTable, out: &[u16], n: usize| -> [u32; 4] {
            let mut o = [0u32; 4];
            for k in 0..n {
                o[k] = tbl.channel_slot(usize::from(out[k])).unwrap().object;
            }
            o
        };
        let rl = |tbl: &GspRouteTable, out: &mut [u16], r: Option<u32>, chid: u32, scope: u32| {
            let n = tbl.rc_notify_targets_per_runlist(gpu, r, chid, scope, out);
            objects(tbl, out, n)
        };

        // The record's runlist picks the channel: the GR RC names the GR channel and, with TSG
        // scope, its TSG peer; the CE RC names the CE channel alone.
        assert_eq!(rl(&tbl, &mut out, Some(1), 3, RC_TSG), [0x5c00_001a, 0x5c00_001b, 0, 0]);
        assert_eq!(rl(&tbl, &mut out, Some(1), 3, 0), [0x5c00_001a, 0, 0, 0]);
        assert_eq!(rl(&tbl, &mut out, Some(4), 3, RC_TSG), [0x5c00_0031, 0, 0, 0]);
        assert_eq!(rl(&tbl, &mut out, Some(1), 4, RC_TSG), [0x5c00_001b, 0x5c00_001a, 0, 0]);
        // A channel under its Device is notified alone, whatever the scope.
        assert_eq!(rl(&tbl, &mut out, Some(4), 7, RC_TSG), [0x5c00_0060, 0, 0, 0]);
        // Only a hardware ChID matches; a runlist without that ChID matches nothing; an
        // unresolved runlist matches nothing at all, never a guess.
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(9), 3, RC_TSG, &mut out), 0);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(2), 3, RC_TSG, &mut out), 0);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, None, 3, RC_TSG, &mut out), 0);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, None, 7, 0, &mut out), 0);
        // The GPU is part of the key.
        let n = tbl.rc_notify_targets_per_runlist(other_gpu, Some(1), 3, RC_TSG, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0050, 0, 0, 0]);
        // The one-ChID-space match of GA100 takes the first ChID 3 of the GPU whatever the
        // record's engine, so a CE RC would land on the GR channel: the dispatch keeps it for
        // RcChidSpace::PerGpu only.
        let n = tbl.rc_notify_targets_in(gpu, RcChidSpace::PerGpu, 3, 0, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_001a, 0, 0, 0]);
        let n = tbl.rc_notify_targets_in(gpu, RcChidSpace::PerRunlist(Some(4)), 3, 0, &mut out);
        assert_eq!(objects(&tbl, &out, n), [0x5c00_0031, 0, 0, 0]);
        assert_eq!(tbl.rc_notify_targets_in(gpu, RcChidSpace::PerRunlist(None), 3, 0, &mut out), 0);
        // A short output keeps the RC'd channel and stops there.
        let mut one = [0u16; 1];
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(1), 3, RC_TSG, &mut one), 1);
        assert_eq!(tbl.channel_slot(usize::from(one[0])).unwrap().object, 0x5c00_001a);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(1), 3, RC_TSG, &mut []), 0);
        // Once its TSG is gone, a channel is notified alone; a freed channel is no target.
        tbl.remove_object(cli, gr_tsg);
        assert_eq!(rl(&tbl, &mut out, Some(1), 3, RC_TSG), [0x5c00_001a, 0, 0, 0]);
        tbl.remove_object(cli, 0x5c00_001a);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(1), 3, RC_TSG, &mut out), 0);
        assert_eq!(rl(&tbl, &mut out, Some(4), 3, RC_TSG), [0x5c00_0031, 0, 0, 0]);
    }

    /// `rc_notify_targets_in` with `RcChidSpace::PerGpu` matches single-ChID-space GA100 lookup: a pinned
    /// table, then random tables against a verbatim copy of that `rc_notify_targets`.
    #[test]
    fn rc_notify_targets_in_per_gpu_keeps_the_ga100_targets() {
        /// Reference single-ChID-space `rc_notify_targets` over the table's channel slots.
        fn reference(tbl: &GspRouteTable, gpu_id: u32, chid: u32, scope: u32, out: &mut [u16]) -> usize {
            if out.is_empty() {
                return 0;
            }
            let mut hit: Option<usize> = None;
            let mut i = 0;
            while i < MAX_GSP_CHANNELS {
                let c = tbl.channel_slot(i).unwrap();
                if c.client != 0 && c.gpu_id == gpu_id && c.chid_hw() && c.chid == chid {
                    hit = Some(i);
                    break;
                }
                i += 1;
            }
            let Some(first) = hit else {
                return 0;
            };
            out[0] = first as u16;
            let mut n = 1usize;
            let first_ch = tbl.channel_slot(first).unwrap();
            let (client, tsg) = (first_ch.client, first_ch.tsg_handle);
            if scope != crate::gpu::gsp_cuda_mem_580::RC_NOTIFIER_SCOPE_TSG
                || tsg == 0
                || tbl.lookup_tsg(client, tsg).is_none()
            {
                return n;
            }
            let mut j = 0;
            while j < MAX_GSP_CHANNELS && n < out.len() {
                let c = tbl.channel_slot(j).unwrap();
                if j != first && c.client == client && c.gpu_id == gpu_id && c.tsg_handle == tsg {
                    out[n] = j as u16;
                    n += 1;
                }
                j += 1;
            }
            n
        }

        // Pinned: GA100 channels keep their ChIDs in one space whatever their runlist.
        let mut tbl = new_rt();
        let (cli, gpu) = (0xc1d0_0001u32, 0x0200u32);
        let (gr, ce) = (0x5c00_0010u32, 0x5c00_0030u32);
        let ch = |object: u32, tsg: u32, runlist_id: u32, chid: u32, hw: bool| GspChannelMeta {
            client: cli,
            object,
            gpu_id: gpu,
            class: 0xc56f,
            tsg_handle: tsg,
            runlist_id,
            chid,
            flags: GspChannelMeta::pack_flags(hw, hw, false, false)
                | if hw { GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP } else { 0 },
            ..GspChannelMeta::EMPTY
        };
        assert!(tbl.track_tsg(GspTsgMeta { client: cli, object: gr, gpu_id: gpu, ..GspTsgMeta::EMPTY }));
        assert!(tbl.track_tsg(GspTsgMeta { client: cli, object: ce, gpu_id: gpu, ..GspTsgMeta::EMPTY }));
        assert!(tbl.track_channel(ch(0x5c00_001a, gr, 0, 1, true)));
        assert!(tbl.track_channel(ch(0x5c00_001b, gr, 0, 2, true)));
        assert!(tbl.track_channel(ch(0x5c00_0031, ce, 3, 9, true)));
        assert!(tbl.track_channel(ch(0x5c00_0032, ce, 3, 10, false)));
        assert!(tbl.track_channel(ch(0x5c00_0060, 0x5c00_0001, 0, 20, true)));
        // (chid, scope) -> slots.
        let pinned: [(u32, u32, &[u16]); 8] = [
            (1, RC_TSG, &[0, 1]),
            (2, RC_TSG, &[1, 0]),
            (1, 0, &[0]),
            (9, RC_TSG, &[2, 3]),
            (10, RC_TSG, &[]),
            (20, RC_TSG, &[4]),
            (77, RC_TSG, &[]),
            (9, 0, &[2]),
        ];
        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        let mut want = [0u16; MAX_RC_NOTIFY_TARGETS];
        for (chid, scope, slots) in pinned {
            let n = tbl.rc_notify_targets_in(gpu, RcChidSpace::PerGpu, chid, scope, &mut out);
            assert_eq!(&out[..n], slots, "chid {chid} scope {scope}");
            let m = reference(&tbl, gpu, chid, scope, &mut want);
            assert_eq!(&want[..m], slots, "reference, chid {chid} scope {scope}");
        }

        // Random tables: same slots as the reference for every record, short outputs included.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(bound)) as u32
        };
        for round in 0..200 {
            let mut tbl = new_rt();
            let gpus = [0x0200u32, 0x0300];
            let clients = [0xc1d0_0001u32, 0xc1d0_0002];
            for t in 0..4u32 {
                let client = clients[(t % 2) as usize];
                let gpu_id = gpus[next(2) as usize];
                assert!(tbl.track_tsg(GspTsgMeta {
                    client,
                    object: 0x5c00_0100 + t,
                    gpu_id,
                    ..GspTsgMeta::EMPTY
                }));
            }
            let channels = 4 + next(40);
            for k in 0..channels {
                let parent = match next(6) {
                    0 => 0x5c00_0001,
                    p => 0x5c00_0100 + (p - 1) % 5,
                };
                let hw = next(5) != 0;
                assert!(tbl.track_channel(GspChannelMeta {
                    client: clients[next(2) as usize],
                    object: 0x5c00_1000 + k,
                    gpu_id: gpus[next(2) as usize],
                    class: 0xc56f,
                    tsg_handle: parent,
                    runlist_id: next(4),
                    chid: next(12),
                    flags: GspChannelMeta::pack_flags(hw, next(2) == 0, false, false)
                        | if next(2) == 0 { GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP } else { 0 },
                    ..GspChannelMeta::EMPTY
                }));
            }
            for _ in 0..24 {
                let (gpu_id, chid) = (gpus[next(2) as usize], next(13));
                let scope = if next(2) == 0 { RC_TSG } else { 0 };
                let len = if next(8) == 0 { next(3) as usize } else { MAX_RC_NOTIFY_TARGETS };
                let n = tbl.rc_notify_targets_in(gpu_id, RcChidSpace::PerGpu, chid, scope, &mut out[..len]);
                let m = reference(&tbl, gpu_id, chid, scope, &mut want[..len]);
                assert_eq!(&out[..n], &want[..m], "round {round} gpu {gpu_id:#x} chid {chid} scope {scope} len {len}");
                let k = tbl.rc_notify_targets(gpu_id, chid, scope, &mut out[..len]);
                assert_eq!(&out[..k], &want[..m]);
            }
        }
    }

    #[test]
    fn rc_notifier_modes_pick_queueing_and_cpu_writes() {
        // Which records the GSP event paths queue: mode 1 all, mode 2 those of an armed GPU,
        // mode 0 and anything else none.
        for (mode, armed, queued) in [
            (RC_CPU_WRITE_OFF, false, false),
            (RC_CPU_WRITE_OFF, true, false),
            (RC_CPU_WRITE_ALL, false, true),
            (RC_CPU_WRITE_ALL, true, true),
            (RC_CPU_WRITE_AUTO, false, false),
            (RC_CPU_WRITE_AUTO, true, true),
            (3, true, false),
            (u32::MAX, true, false),
        ] {
            assert_eq!(rc_notifier_queues(mode, armed), queued, "mode {mode} armed {armed}");
        }
        // Which RC'd channels CPU-RM writes: mode 1 every one (as before), mode 2 only one whose
        // error notifier GSP-RM does not hold, mode 0 and anything else none.
        let on_gsp = GspChannelMeta {
            client: 0xc1d0_0001,
            object: 0x5c00_001a,
            flags: GspChannelMeta::FLAG_CHID_HW | GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP,
            ..GspChannelMeta::EMPTY
        };
        let off_gsp = GspChannelMeta {
            flags: GspChannelMeta::FLAG_CHID_HW,
            ..on_gsp
        };
        assert!(on_gsp.err_notif_on_gsp() && !off_gsp.err_notif_on_gsp());
        for (mode, want_on, want_off) in [
            (RC_CPU_WRITE_OFF, false, false),
            (RC_CPU_WRITE_ALL, true, true),
            (RC_CPU_WRITE_AUTO, false, true),
            (3, false, false),
        ] {
            assert_eq!(on_gsp.rc_cpu_write_wanted(mode), want_on, "mode {mode}, on GSP");
            assert_eq!(off_gsp.rc_cpu_write_wanted(mode), want_off, "mode {mode}, off GSP");
        }
        // The flag is a bit of its own: the other flags keep their bits.
        let all = GspChannelMeta::pack_flags(true, true, true, true) | GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP;
        let ch = GspChannelMeta { flags: all, ..GspChannelMeta::EMPTY };
        assert!(ch.chid_hw() && ch.notif_sysmem_on_gsp() && ch.notif_is_video() && ch.ecc_notif_is_video());
        assert!(ch.err_notif_on_gsp());
        let ch = GspChannelMeta { flags: GspChannelMeta::pack_flags(true, true, true, true), ..ch };
        assert!(!ch.err_notif_on_gsp());
    }

    /// CE scrubber lanes (kernel scrubber clients) never get a CPU notifier write, and an RC of
    /// a lane's ChID names no user channel on a GA100: the lane is not tracked, and its ChID is
    /// pinned out of the CPU-RM pool (`ce_scrub_reserve_chid`), so no user channel holds it.
    #[test]
    fn scrubber_lanes_never_get_a_cpu_notifier_write() {
        use crate::rmapi::server::{KERNEL_SCRUB_CLIENT_FIRST, KERNEL_SCRUB_CLIENT_LAST};
        for client in [KERNEL_SCRUB_CLIENT_FIRST, KERNEL_SCRUB_CLIENT_FIRST + 9, KERNEL_SCRUB_CLIENT_LAST] {
            let lane = GspChannelMeta {
                client,
                object: 0x5c00_0c00,
                gpu_id: 0x0200,
                chid: 5,
                h_object_error: 0x5c00_0e00,
                flags: GspChannelMeta::FLAG_CHID_HW,
                ..GspChannelMeta::EMPTY
            };
            for mode in [RC_CPU_WRITE_OFF, RC_CPU_WRITE_ALL, RC_CPU_WRITE_AUTO] {
                assert!(!lane.rc_cpu_write_wanted(mode), "client {client:#x} mode {mode}");
            }
        }
        // The handles around the range are ordinary clients.
        for client in [KERNEL_SCRUB_CLIENT_FIRST - 1, KERNEL_SCRUB_CLIENT_LAST + 1] {
            let ch = GspChannelMeta {
                client,
                flags: GspChannelMeta::FLAG_CHID_HW,
                ..GspChannelMeta::EMPTY
            };
            assert!(ch.rc_cpu_write_wanted(RC_CPU_WRITE_ALL) && ch.rc_cpu_write_wanted(RC_CPU_WRITE_AUTO));
        }
        // GA100: user channels on CPU-owned ChIDs 1 and 2; a lane runs on GSP-picked ChID 5,
        // untracked. An RC of ChID 5, either scope, names no tracked channel.
        let mut tbl = new_rt();
        let tsg = 0x5c00_0010u32;
        assert!(tbl.track_tsg(GspTsgMeta {
            client: 0xc1d0_0001,
            object: tsg,
            gpu_id: 0x0200,
            ..GspTsgMeta::EMPTY
        }));
        for (object, chid) in [(0x5c00_001au32, 1u32), (0x5c00_001b, 2)] {
            assert!(tbl.track_channel(GspChannelMeta {
                client: 0xc1d0_0001,
                object,
                gpu_id: 0x0200,
                tsg_handle: tsg,
                chid,
                flags: GspChannelMeta::FLAG_CHID_HW | GspChannelMeta::FLAG_ERR_NOTIF_ON_GSP,
                ..GspChannelMeta::EMPTY
            }));
        }
        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        for scope in [0, RC_TSG] {
            assert_eq!(tbl.rc_notify_targets_in(0x0200, RcChidSpace::PerGpu, 5, scope, &mut out), 0);
        }
        // Were a lane ever tracked (a per-runlist GPU here), it could be a target, but the
        // writer still leaves it alone.
        assert!(tbl.track_channel(GspChannelMeta {
            client: KERNEL_SCRUB_CLIENT_FIRST,
            object: 0x5c00_0c00,
            gpu_id: 0x0300,
            runlist_id: 4,
            chid: 5,
            h_object_error: 0x5c00_0e00,
            flags: GspChannelMeta::FLAG_CHID_HW,
            ..GspChannelMeta::EMPTY
        }));
        let n = tbl.rc_notify_targets_in(0x0300, RcChidSpace::PerRunlist(Some(4)), 5, RC_TSG, &mut out);
        assert_eq!(n, 1);
        let lane = tbl.channel_slot(usize::from(out[0])).unwrap();
        assert!(!lane.rc_cpu_write_wanted(RC_CPU_WRITE_ALL) && !lane.rc_cpu_write_wanted(RC_CPU_WRITE_AUTO));
    }

    #[test]
    fn rc_auto_gpus_arm_disarm_and_overflow() {
        let gpus = RcAutoGpus::new();
        assert!(!gpus.armed(0x0200));
        // GPU id 0 is no GPU.
        gpus.arm(0);
        assert!(!gpus.armed(0));
        gpus.arm(0x0200);
        gpus.arm(0x0200);
        assert!(gpus.armed(0x0200) && !gpus.armed(0x0300));
        gpus.disarm(0x0300);
        gpus.disarm(0);
        assert!(gpus.armed(0x0200));
        gpus.disarm(0x0200);
        assert!(!gpus.armed(0x0200));
        // A slot is taken once per GPU and reused after a disarm: 16 GPUs fit.
        for k in 1..=RC_AUTO_GPU_SLOTS as u32 {
            gpus.arm(k << 8);
            gpus.arm(k << 8);
        }
        assert!((1..=RC_AUTO_GPU_SLOTS as u32).all(|k| gpus.armed(k << 8)));
        assert!(!gpus.armed(0x7700));
        gpus.disarm(0x0100);
        gpus.arm(0x7700);
        assert!(gpus.armed(0x7700) && !gpus.armed(0x0100) && !gpus.armed(0x7800));
        // A GPU that finds no free slot arms every GPU (never a record left out of the queue).
        gpus.arm(0x7800);
        assert!(gpus.armed(0x7800) && gpus.armed(0x0100) && gpus.armed(0x9900));
        assert!(!gpus.armed(0));
    }

    /// One channel allocation as `gsp_exec_channel_alloc` (kernel `rmapi_node.rs`) runs its
    /// `GSP_RM_ALLOC` attempts, with the crate's own `NotifierSlots`, `ChannelAllocAttempt` and
    /// `RcAutoArm`: the error notifier in `err_ap` (no ECC notifier); `first_chid`: a CPU ChID
    /// was picked; `registered`: GSP-RM took the SYSMEM notifier's registration; `fresh_left`: a
    /// fresh CPU ChID is left for `FreshChid`; `results`: the status of each attempt sent, all of
    /// which must be used; `untracked_freed`: CPU-RM could not track the channel and its free
    /// freed it (`Some(true)`) or not (`Some(false)`). Returns whether GSP-RM holds the error
    /// notifier of the channel it allocated, `None` when it allocated none.
    #[allow(clippy::too_many_arguments)]
    fn replay_channel_alloc(
        gpus: &RcAutoGpus,
        gpu: u32,
        err_ap: crate::gpu::gsp_cuda_mem_580::NotifierAperture,
        first_chid: bool,
        registered: bool,
        fresh_left: bool,
        results: &[u32],
        untracked_freed: Option<bool>,
    ) -> Option<bool> {
        use crate::gpu::gsp_cuda_mem_580::{NotifierAperture, NotifierSlots};
        use crate::rmapi::cpu_rm_fast_ctrl::ChannelAllocAttempt;
        let ecc_ap = NotifierAperture::Absent;
        let sysmem_err = first_chid && err_ap == NotifierAperture::Sysmem && registered;
        let with_sysmem = NotifierSlots::plan(err_ap, ecc_ap, sysmem_err, false);
        let without_sysmem = NotifierSlots::plan(err_ap, ecc_ap, false, false);
        let sysmem_planned = with_sysmem.sysmem_on_gsp(err_ap, ecc_ap);
        let mut rc_arm = RcAutoArm::new(gpus.armed(gpu));
        let mut attempt = ChannelAllocAttempt::First;
        let mut sent = 0usize;
        let st = loop {
            let slots = NotifierSlots::sent(attempt.sysmem_notifier(), with_sysmem, without_sysmem);
            if rc_arm.arm_before_attempt(slots, err_ap) {
                gpus.arm(gpu);
            }
            let st = results[sent];
            sent += 1;
            if st == 0 || !first_chid {
                break st;
            }
            let Some(mut next) = attempt.next(st, sysmem_planned) else {
                break st;
            };
            if next == ChannelAllocAttempt::FreshChid && !fresh_left {
                next = ChannelAllocAttempt::GspPicked;
            }
            attempt = next;
        };
        assert_eq!(sent, results.len(), "attempts sent");
        if st != 0 {
            if rc_arm.disarm_after_alloc(st, false) {
                gpus.disarm(gpu);
            }
            return None;
        }
        let err_on_gsp =
            NotifierSlots::sent(attempt.sysmem_notifier(), with_sysmem, without_sysmem).err;
        if rc_arm.disarm_after_alloc(st, err_on_gsp) {
            gpus.disarm(gpu);
        }
        if let Some(freed) = untracked_freed {
            if rc_arm.disarm_after_untracked_free(freed) {
                gpus.disarm(gpu);
            }
        }
        Some(err_on_gsp)
    }

    /// A channel allocation leaves its GPU armed for `rc_notifier_cpu_write=2` only when it
    /// leaves a channel whose SYSMEM error notifier only CPU-RM can write (or a timed-out attempt
    /// after it armed, or the GPU was armed before): every attempt sequence of the send loop.
    #[test]
    fn a_channel_allocation_keeps_its_arm_only_for_a_channel_that_needs_the_cpu_write() {
        use crate::gpu::gsp_cuda_mem_580::NotifierAperture::{Absent, Fbmem, Sysmem};
        use crate::rmapi::cpu_rm_fast_ctrl::NV_ERR_TIMEOUT as TIMEOUT;
        const FAIL: u32 = 0x1f; // any status but OK and a timeout
        const GPU: u32 = 0x0200;
        // (case, error notifier, CPU ChID picked, registered, fresh ChID left, statuses,
        //  untracked and freed, channel with its error notifier on GSP, armed after)
        let cases: &[(&str, _, bool, bool, bool, &[u32], Option<bool>, Option<bool>, bool)] = &[
            ("GA100 defaults", Sysmem, true, true, true, &[0], None, Some(true), false),
            ("first attempt timed out", Sysmem, true, true, true, &[TIMEOUT], None, None, false),
            ("descriptor refused", Sysmem, true, true, true, &[FAIL, 0], None, Some(false), true),
            ("ChID collision", Sysmem, true, true, true, &[FAIL, FAIL, 0], None, Some(true), false),
            ("collision, no fresh ChID", Sysmem, true, true, false, &[FAIL, FAIL, 0], None, Some(false), true),
            ("every attempt failed", Sysmem, true, true, true, &[FAIL, FAIL, FAIL, FAIL], None, None, false),
            ("second attempt timed out", Sysmem, true, true, true, &[FAIL, TIMEOUT], None, None, true),
            ("GSP-picked after a timeout", Sysmem, true, true, true, &[FAIL, FAIL, FAIL, TIMEOUT], None, None, true),
            ("no CPU ChID (GB20x, fixed flags, table full)", Sysmem, false, false, true, &[0], None, Some(false), true),
            ("no CPU ChID, failed", Sysmem, false, false, true, &[FAIL], None, None, false),
            ("no CPU ChID, timed out", Sysmem, false, false, true, &[TIMEOUT], None, None, true),
            ("registration refused", Sysmem, true, false, true, &[0], None, Some(false), true),
            ("registration refused, failed", Sysmem, true, false, true, &[FAIL, FAIL], None, None, false),
            ("untracked, freed", Sysmem, false, false, true, &[0], Some(true), Some(false), false),
            ("untracked, free failed", Sysmem, false, false, true, &[0], Some(false), Some(false), true),
            ("untracked GA100 defaults", Sysmem, true, true, true, &[0], Some(true), Some(true), false),
            ("FBMEM notifier", Fbmem, true, true, true, &[FAIL, 0], None, Some(true), false),
            ("FBMEM notifier, no CPU ChID", Fbmem, false, false, true, &[0], None, Some(true), false),
            ("no error notifier", Absent, true, true, true, &[FAIL, 0], None, Some(false), false),
        ];
        for &(case, err_ap, first_chid, registered, fresh_left, results, untracked, channel, armed) in
            cases
        {
            let gpus = RcAutoGpus::new();
            let got =
                replay_channel_alloc(&gpus, GPU, err_ap, first_chid, registered, fresh_left, results, untracked);
            assert_eq!(got, channel, "{case}: channel");
            assert_eq!(gpus.armed(GPU), armed, "{case}: armed");
            // Armed before (an earlier channel needs the CPU write): never disarmed here.
            gpus.arm(GPU);
            replay_channel_alloc(&gpus, GPU, err_ap, first_chid, registered, fresh_left, results, untracked);
            assert!(gpus.armed(GPU), "{case}: armed before");
            // Another GPU's arm is never touched.
            let gpus = RcAutoGpus::new();
            gpus.arm(0x0300);
            replay_channel_alloc(&gpus, GPU, err_ap, first_chid, registered, fresh_left, results, untracked);
            assert!(gpus.armed(0x0300), "{case}: other GPU");
        }
        // The decisions on their own: only an allocation that armed gives the arm back, and a
        // timeout keeps it.
        let fresh = RcAutoArm::new(false);
        assert!(!fresh.disarm_after_alloc(FAIL, false) && !fresh.disarm_after_untracked_free(true));
        let mut armed_here = RcAutoArm::new(false);
        assert!(armed_here.arm_before_attempt(
            crate::gpu::gsp_cuda_mem_580::NotifierSlots { err: false, ecc: false },
            Sysmem
        ));
        assert!(armed_here.disarm_after_alloc(FAIL, false));
        assert!(!armed_here.disarm_after_alloc(TIMEOUT, false));
        assert!(armed_here.disarm_after_alloc(0, true));
        assert!(!armed_here.disarm_after_alloc(0, false));
        assert!(armed_here.disarm_after_untracked_free(true));
        assert!(!armed_here.disarm_after_untracked_free(false));
        let mut was_armed = RcAutoArm::new(true);
        assert!(was_armed.arm_before_attempt(
            crate::gpu::gsp_cuda_mem_580::NotifierSlots { err: false, ecc: false },
            Sysmem
        ));
        assert!(!was_armed.disarm_after_alloc(FAIL, false) && !was_armed.disarm_after_untracked_free(true));
    }

    /// A late engine binding keeps the runlist of a GB20x channel's GSP work submit token, so
    /// that channel's RC records still find it, and moves every other channel's runlist as
    /// before (GA100, and a per-runlist channel whose runlist is not known).
    #[test]
    fn a_late_engine_binding_keeps_the_token_runlist_of_a_per_runlist_channel() {
        let gpu = 0x0400u32;
        let no_token = GspChannelMeta::NO_WORK_SUBMIT_TOKEN;
        // A GB202 CE channel: hardware ChID 2 on runlist 13, both from GSP-RM's token.
        let token = (1u32 << 30) | (13 << 16) | 2;
        assert_eq!(decode_ga100_work_submit_token(token), (13, 2));
        let gb202 = GspChannelMeta {
            client: 0xc1d0_0001,
            object: 0x5c00_0202,
            gpu_id: gpu,
            runlist_id: 13,
            chid: 2,
            work_submit_token: token,
            flags: GspChannelMeta::FLAG_CHID_HW,
            ..GspChannelMeta::EMPTY
        };
        assert!(gb202.late_bind_keeps_runlist(true));
        // GET_CLASS_ENGINEID reports NVDEC0 (NV2080 0x13); the late lookup indexes the RM-keyed
        // table with 0x13 (RM COPY10) and finds runlist 7. The engine binds, the runlist stays.
        let mut ch = gb202;
        ch.bind_engine_late(0x13, 7, true);
        assert_eq!((ch.engine_type, ch.runlist_id), (0x13, 13));
        let mut tbl = new_rt();
        assert!(tbl.track_channel(ch));
        let mut out = [0u16; MAX_RC_NOTIFY_TARGETS];
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(13), 2, 0, &mut out), 1);
        assert_eq!(tbl.rc_notify_targets_per_runlist(gpu, Some(7), 2, 0, &mut out), 0);
        // GA100 (one ChID space): the late binding sets the runlist, token or not, as before.
        for flags in [0, GspChannelMeta::FLAG_CHID_HW] {
            for tok in [no_token, token] {
                let mut ch = GspChannelMeta { flags, work_submit_token: tok, ..gb202 };
                assert!(!ch.late_bind_keeps_runlist(false));
                ch.bind_engine_late(0x13, 7, false);
                assert_eq!((ch.engine_type, ch.runlist_id), (0x13, 7));
            }
        }
        // A per-runlist channel without a hardware ChID or without a token: its runlist is not
        // known, so the late binding sets it as before.
        for (flags, tok) in [(0, token), (GspChannelMeta::FLAG_CHID_HW, no_token), (0, no_token)] {
            let mut ch = GspChannelMeta { flags, work_submit_token: tok, ..gb202 };
            assert!(!ch.late_bind_keeps_runlist(true));
            ch.bind_engine_late(0x13, 7, true);
            assert_eq!((ch.engine_type, ch.runlist_id), (0x13, 7));
        }
    }

    /// The `b` word of diag 0x0f36: the old fields where they were, the error notifier on GSP in
    /// bit 1 and the GPU's arm in bit 2.
    #[test]
    fn channel_alloc_diag_b_keeps_its_fields_and_adds_the_notifier_and_arm_bits() {
        use crate::rmapi::cpu_rm_fast_ctrl::ChannelAllocAttempt::{
            First, FreshChid, GspPicked, SameChidWithoutSysmemNotifier,
        };
        let flags = 0x0000_0123u32;
        // GA100 at defaults: SYSMEM notifier and error notifier on GSP, GPU not armed.
        assert_eq!(channel_alloc_diag_b(flags, First.code(), true, true, false), 0x123_0000_0103);
        // GB20x user channel: nothing on GSP, GPU armed.
        assert_eq!(channel_alloc_diag_b(flags, First.code(), false, false, true), 0x123_0000_0104);
        // GA100 after a refused descriptor: notifier withdrawn, GPU armed.
        assert_eq!(
            channel_alloc_diag_b(flags, SameChidWithoutSysmemNotifier.code(), false, false, true),
            0x123_0000_0204
        );
        // GA100 after a ChID collision: notifier on GSP again, arm given back.
        assert_eq!(channel_alloc_diag_b(flags, FreshChid.code(), true, true, false), 0x123_0000_0303);
        // FBMEM error notifier with a GSP-picked ChID: on GSP without a SYSMEM notifier.
        assert_eq!(channel_alloc_diag_b(flags, GspPicked.code(), false, true, false), 0x123_0000_0402);
        // Each input has a bit of its own, and the old encoding is the new one with bits 1-2 clear.
        for (attempt, sysmem, err, armed) in [(1u32, true, false, false), (4, false, false, false), (2, true, true, true)] {
            let old = (u64::from(u32::MAX) << 32) | (u64::from(attempt) << 8) | u64::from(sysmem);
            let new = channel_alloc_diag_b(u32::MAX, attempt, sysmem, err, armed);
            assert_eq!(new & !0b110, old);
            assert_eq!((new >> 1) & 1 == 1, err);
            assert_eq!((new >> 2) & 1 == 1, armed);
        }
    }

    /// `rm_engine_type_of_nv2080` against `gpuGetRmEngineType_IMPL` (`gpu_engine_type.c:61-142`)
    /// pair by pair, values from `cl2080_notification.h:281-371` and `gpu_engine_type.h:34-118`.
    #[test]
    fn rm_engine_type_of_nv2080_is_stock_gpu_get_rm_engine_type() {
        let pairs: &[(&str, &[(u32, u32)])] = &[
            ("GR0..GR7", &[(0x01, 0x01), (0x02, 0x02), (0x03, 0x03), (0x04, 0x04), (0x05, 0x05), (0x06, 0x06), (0x07, 0x07), (0x08, 0x08)]),
            ("COPY0..COPY9", &[(0x09, 0x09), (0x0a, 0x0a), (0x0b, 0x0b), (0x0c, 0x0c), (0x0d, 0x0d), (0x0e, 0x0e), (0x0f, 0x0f), (0x10, 0x10), (0x11, 0x11), (0x12, 0x12)]),
            ("NVDEC0..NVDEC7", &[(0x13, 0x1d), (0x14, 0x1e), (0x15, 0x1f), (0x16, 0x20), (0x17, 0x21), (0x18, 0x22), (0x19, 0x23), (0x1a, 0x24)]),
            ("NVENC0..NVENC2", &[(0x1b, 0x25), (0x1c, 0x26), (0x1d, 0x27)]),
            ("VP ME PPP MPEG SW TSEC VIC MP SEC2 HOST DPU PMU FBFLCN", &[(0x1e, 0x29), (0x1f, 0x2a), (0x20, 0x2b), (0x21, 0x2c), (0x22, 0x2d), (0x23, 0x2e), (0x24, 0x2f), (0x25, 0x30), (0x26, 0x31), (0x27, 0x32), (0x28, 0x33), (0x29, 0x34), (0x2a, 0x35)]),
            ("NVJPEG0..NVJPEG7", &[(0x2b, 0x36), (0x2c, 0x37), (0x2d, 0x38), (0x2e, 0x39), (0x2f, 0x3a), (0x30, 0x3b), (0x31, 0x3c), (0x32, 0x3d)]),
            ("OFA0", &[(0x33, 0x3e)]),
            ("COPY10..COPY19", &[(0x34, 0x13), (0x35, 0x14), (0x36, 0x15), (0x37, 0x16), (0x38, 0x17), (0x39, 0x18), (0x3a, 0x19), (0x3b, 0x1a), (0x3c, 0x1b), (0x3d, 0x1c)]),
            ("OFA1", &[(0x3e, 0x3f)]),
            ("NVENC3", &[(0x3f, 0x28)]),
            ("COMP_DECOMP_COPY0..19", &[(0x40, 0x09), (0x41, 0x0a), (0x42, 0x0b), (0x43, 0x0c), (0x44, 0x0d), (0x45, 0x0e), (0x46, 0x0f), (0x47, 0x10), (0x48, 0x11), (0x49, 0x12), (0x4a, 0x13), (0x4b, 0x14), (0x4c, 0x15), (0x4d, 0x16), (0x4e, 0x17), (0x4f, 0x18), (0x50, 0x19), (0x51, 0x1a), (0x52, 0x1b), (0x53, 0x1c)]),
        ];
        let mut seen = [false; 0x54];
        let mut count = 0;
        for (group, list) in pairs {
            for &(nv2080, rm) in *list {
                assert_eq!(rm_engine_type_of_nv2080(nv2080), Some(rm), "{group} {nv2080:#x}");
                assert!(rm < 0x40, "{group}: RM engine types fit the 64-entry runlist map");
                assert!(!seen[nv2080 as usize]);
                seen[nv2080 as usize] = true;
                count += 1;
            }
        }
        // Every NV2080 engine type up to NV2080_ENGINE_TYPE_LAST (0x54) but NULL is listed.
        assert_eq!(count, 0x53);
        assert!(!seen[0]);
        // NULL, NV2080_ENGINE_TYPE_LAST and beyond, ALLENGINES: no RM engine.
        assert_eq!(rm_engine_type_of_nv2080(0x00), None);
        for nv2080 in 0x54..0x200 {
            assert_eq!(rm_engine_type_of_nv2080(nv2080), None, "{nv2080:#x}");
        }
        assert_eq!(rm_engine_type_of_nv2080(u32::MAX), None);
    }

    #[test]
    fn engine_runlist_reads_the_device_info_map_only() {
        let mut map = [0xffu8; 64];
        map[0x01] = 0; // GR0 on runlist 0
        map[0x13] = 7; // RM COPY10
        map[0x1d] = 9; // RM NVDEC0
        map[0x3f] = 0x7f;
        map[0x20] = 0x80; // never stored by the parser, never a runlist
        assert_eq!(engine_runlist(&map, 0x01), Some(0));
        assert_eq!(engine_runlist(&map, 0x13), Some(7));
        assert_eq!(engine_runlist(&map, 0x1d), Some(9));
        assert_eq!(engine_runlist(&map, 0x3f), Some(0x7f));
        assert_eq!(engine_runlist(&map, 0x20), None);
        assert_eq!(engine_runlist(&map, 0x25), None);
        assert_eq!(engine_runlist(&map, 64), None);
        assert_eq!(engine_runlist(&map, u32::MAX), None);
        // An NVDEC0 record resolves through its RM engine type, not through the NV2080 number
        // (0x13, which is RM COPY10).
        let rm = rm_engine_type_of_nv2080(0x13).unwrap();
        assert_eq!(engine_runlist(&map, rm), Some(9));
    }

    #[test]
    fn collect_gpu_sysmem_pins_lists_userd_and_notifier_sysmem_pins_of_one_gpu() {
        let mut tbl = new_rt();
        let (gpu, other_gpu) = (0x0200u32, 0x0300u32);
        // Sysmem USERD + SYSMEM error notifier + a separate SYSMEM ECC notifier.
        assert!(tbl.track_channel(GspChannelMeta {
            client: 0xc1d0_0001,
            object: 0x5c00_001a,
            gpu_id: gpu,
            userd_backing: 0x11,
            notif_backing: 0x12,
            ecc_notif_backing: 0x13,
            ..GspChannelMeta::EMPTY
        }));
        // VRAM USERD and a VRAM notifier stay with GSP_FB_ALLOC; a channel without pins.
        assert!(tbl.track_channel(GspChannelMeta {
            client: 0xc1d0_0001,
            object: 0x5c00_001b,
            gpu_id: gpu,
            userd_is_video: true,
            userd_backing: 0x8000_0000,
            flags: GspChannelMeta::FLAG_NOTIF_IS_VIDEO,
            notif_backing: 0x8000_1000,
            ..GspChannelMeta::EMPTY
        }));
        assert!(tbl.track_channel(GspChannelMeta {
            client: 0xc1d0_0001,
            object: 0x5c00_001c,
            gpu_id: gpu,
            ..GspChannelMeta::EMPTY
        }));
        // Another GPU's channel is not collected.
        assert!(tbl.track_channel(GspChannelMeta {
            client: 0xc1d0_0002,
            object: 0x5c00_001a,
            gpu_id: other_gpu,
            notif_backing: 0x21,
            ..GspChannelMeta::EMPTY
        }));
        let mut out = [0u64; 8];
        assert_eq!(tbl.collect_gpu_sysmem_pins(gpu, &mut out), 3);
        assert_eq!(out[..3], [0x11, 0x12, 0x13]);
        assert_eq!(tbl.collect_gpu_sysmem_pins(other_gpu, &mut out), 1);
        assert_eq!(out[0], 0x21);
        // A short output stops at its length.
        let mut two = [0u64; 2];
        assert_eq!(tbl.collect_gpu_sysmem_pins(gpu, &mut two), 2);
        assert_eq!(two, [0x11, 0x12]);
        assert_eq!(tbl.collect_gpu_sysmem_pins(0x0400, &mut out), 0);
    }

    const RC_TSG: u32 = crate::gpu::gsp_cuda_mem_580::RC_NOTIFIER_SCOPE_TSG;

    #[test]
    fn gb202_register_window_classlist_token_and_per_runlist_chram_userd() {
        assert!(is_register_window_class(0xc761));
        assert!(!is_mirror_local_alloc_class(0xc761));

        // GB202 engine classlists report 0xCEC0/0xCE97, 0xCAB5, 0xCA6F/0xC761.
        let gr = engine_classlist_for_boot0(0x1b20_00a1, 0x01);
        assert!(gr.contains(&0xcec0) && gr.contains(&0xce97));
        let ce = engine_classlist_for_boot0(0x1b20_00a1, 0x09);
        assert_eq!(ce, &[0xcab5]);
        let host = engine_classlist_for_boot0(0x1b20_00a1, 0x27);
        assert!(host.contains(&0xca6f) && host.contains(&0xc761));
        // GA100 remains unchanged.
        assert_eq!(engine_classlist_for_boot0(0x1700_00a1, 0x01), &[0xc6c0, 0xc697, 0x902d]);
        assert_eq!(engine_classlist_for_boot0(0x1700_00a1, 0x09), &[0xc6b5]);

        // GB202 bit-30 doorbell encoding and decoding.
        let tok_bw = encode_work_submit_token_for_boot0(0x1b20_00a1, 0x02, 0x000);
        assert_eq!(tok_bw, 0x4002_0000);
        assert_eq!(decode_ga100_work_submit_token(tok_bw), (0x02, 0x000));
        let tok_ga = encode_work_submit_token_for_boot0(0x1700_00a1, 0x02, 0x000);
        assert_eq!(tok_ga, 0x0002_0000);

        // Per-runlist CHRAM USERD keying: two channels on different runlists both using chid = 0
        // MUST NOT collide in host USERD/channel lookup.
        assert_eq!(userd_slot_within_page(0), (0, 0));
        assert_eq!(userd_slot_within_page(7), (0, 7 * 512));
        assert_eq!(userd_slot_within_page(8), (1, 0));
        assert_eq!(userd_slot_within_page(11), (1, 3 * 512));

        let mut rt = new_rt();
        let cli = 0xc1d0_0001;
        let gpu = 0x0401;
        let ch_gr = 0x5c00_0001;
        let ch_ce = 0x5c00_0002;
        assert!(rt.track_channel(GspChannelMeta {
            client: cli,
            object: ch_gr,
            gpu_id: gpu,
            class: 0xca6f,
            runlist_id: 0,
            chid: 0,
            userd_phys: 0x1_0000_0000,
            work_submit_token: encode_gb202_work_submit_token(0, 0),
            ..GspChannelMeta::EMPTY
        }));
        assert!(rt.track_channel(GspChannelMeta {
            client: cli,
            object: ch_ce,
            gpu_id: gpu,
            class: 0xca6f,
            runlist_id: 1,
            chid: 0,
            userd_phys: 0x1_0000_2000,
            work_submit_token: encode_gb202_work_submit_token(1, 0),
            ..GspChannelMeta::EMPTY
        }));
        assert_eq!(rt.lookup_userd_phys(gpu, 0, 0), Some(0x1_0000_0000));
        assert_eq!(rt.lookup_userd_phys(gpu, 1, 0), Some(0x1_0000_2000));
        assert_eq!(rt.lookup_userd_phys(gpu, 2, 0), None);
        let gr_meta = rt.lookup_channel_by_chram(gpu, 0, 0).unwrap();
        let ce_meta = rt.lookup_channel_by_chram(gpu, 1, 0).unwrap();
        assert_eq!(gr_meta.object, ch_gr);
        assert_eq!(ce_meta.object, ch_ce);
        assert_eq!(gr_meta.work_submit_token, 0x4000_0000);
        assert_eq!(ce_meta.work_submit_token, 0x4001_0000);
    }

    #[test]
    fn gb202_boot0_zero_falls_back_to_boot42_across_rm_and_va_caps() {
        use crate::gpu::chip_arch::{golden_ctx_classes_for_boot, ArchFamily, BootId};
        use crate::gpu::gsp_boot::GspFirmwareChipFamily;
        use crate::rmapi::cpu_rm_fast_ctrl::supports_ga100_doorbell_fast_path_for_boot;
        use crate::rmapi::gpu::{GpuFacts, PciBars};
        use crate::rmapi::node::{Call, ControlNode};
        use crate::rmapi::server::Caller;
        use crate::rmapi::system::Gpu;
        use crate::rmapi::vaspace;
        use nv_rs_abi::{CardInfo, PciInfo};

        // Real GB202 A1: PMC_BOOT_0 == 0, PMC_BOOT_42 == 0x1b2a_1000 (arch 0x1b, impl 0x2, rev A1).
        const GB202_BOOT42: u32 = 0x1b2a_1000;
        let boot_id = BootId::from_pmc_boot(0, GB202_BOOT42);
        assert_eq!(boot_id.arch_family(), Some(ArchFamily::Blackwell2));
        assert_eq!(
            GspFirmwareChipFamily::from_boot_id(&boot_id),
            GspFirmwareChipFamily::Gb20x
        );

        let mut facts = GpuFacts::new(0, (0x2bb1 << 16) | 0x10de, 0x204b_10de, 0xa1)
            .with_boot42(GB202_BOOT42);
        assert_eq!(facts.arch(), [0x1b0, 0x2, 0xa1]);
        assert!(facts.is_gsp_rm());
        assert!(!facts.is_gv100());

        assert_eq!(
            golden_ctx_classes_for_boot(0, GB202_BOOT42),
            (0xca6f, 0xce97, 0xcec0)
        );
        assert_eq!(
            encode_work_submit_token_for_boot(0, GB202_BOOT42, 0x02, 0x005),
            0x4002_0005
        );
        assert!(!supports_ga100_doorbell_fast_path_for_boot(0, GB202_BOOT42));
        assert!(supports_ga100_doorbell_fast_path_for_boot(0, 0x180a_1000));
        assert!(engine_classlist_for_boot(0, GB202_BOOT42, 0x01).contains(&0xcec0));
        assert!(engine_classlist_for_boot(0, GB202_BOOT42, 0x09).contains(&0xcab5));
        assert!(engine_classlist_for_boot(0, GB202_BOOT42, 0x27).contains(&0xca6f));
        assert!(engine_classlist_for_boot(0, GB202_BOOT42, 0x27).contains(&0xc761));

        // End-to-end ControlNode VA caps with boot0 == 0, boot42 == GB202.
        let mut node: ControlNode<8, 32> = ControlNode::new();
        facts.bars = Some(PciBars {
            bar0: 0xe800_0000,
            bar0_size: 0x0400_0000,
            bar1: 0x1f80_0000_0000,
            bar1_size: 0x20_0000_0000,
            bar2: 0x1fa8_0000_0000,
            bar2_size: 0x0200_0000,
        });
        node.gpus
            .add(Gpu {
                card: CardInfo {
                    valid: 0,
                    pci_info: PciInfo {
                        domain: 0,
                        bus: 4,
                        slot: 1,
                        function: 0,
                        vendor_id: 0x10de,
                        device_id: 0x2bb1,
                    },
                    gpu_id: 0x0401,
                    interrupt_line: 55,
                    reg_address: 0xe800_0000,
                    reg_size: 0x0400_0000,
                    fb_address: 0x1f80_0000_0000,
                    fb_size: 0x20_0000_0000,
                    minor_number: 0,
                    dev_name: [0; 10],
                },
                extra: 0,
                excluded: false,
                attached: None,
                facts: Some(facts),
                opens: 0,
            })
            .unwrap();
        node.gpu_open(0).unwrap();

        let mut writes = crate::rmapi::client::UserWrites::default();
        let caller = Caller {
            owner: 1,
            pid: 100,
            admin: true,
            nice: false,
            gpu_access: 1,
            pinned: false,
        };
        let alloc_call = Call {
            caller,
            escape: 0x2b,
            control_node: true,
        };
        let mut root_top = [0u8; 0x30];
        wr_u32(&mut root_top, 12, 0x41);
        wr_u64(&mut root_top, 16, 0x1000);
        let mut root_params = [0u8; 4];
        assert_eq!(
            node.execute(&alloc_call, &mut root_top, &mut root_params, &mut writes),
            0
        );
        let h_client = rd_u32(&root_top, 8);
        assert_ne!(h_client, 0);

        let mut dev_top = [0u8; 0x30];
        wr_u32(&mut dev_top, 0, h_client);
        wr_u32(&mut dev_top, 4, h_client);
        wr_u32(&mut dev_top, 8, 0x8001);
        wr_u32(&mut dev_top, 12, 0x80);
        wr_u64(&mut dev_top, 16, 0x1000);
        let mut dev_params = [0u8; 56];
        assert_eq!(
            node.execute(&alloc_call, &mut dev_top, &mut dev_params, &mut writes),
            0
        );

        let ctrl_call = Call {
            caller,
            escape: 0x2a,
            control_node: true,
        };
        let mut va_top = [0u8; 0x20];
        wr_u32(&mut va_top, 0, h_client);
        wr_u32(&mut va_top, 4, 0x8001);
        wr_u32(&mut va_top, 8, vaspace::CMD_VA_CAPS);
        wr_u64(&mut va_top, 16, 0x1000);
        wr_u32(&mut va_top, 24, 192);
        let mut va_params = [0u8; 192];
        assert_eq!(
            node.execute(&ctrl_call, &mut va_top, &mut va_params, &mut writes),
            0
        );
        assert_eq!(rd_u32(&va_top, 28), status::OK.0);
        // GB202 MMU V3: 57-bit VA and 256 GiB + 512 MiB + 2 MiB + 64 KiB + 4 KiB page sizes.
        assert_eq!(rd_u32(&va_params, 0), 57);
        let mask = rd_u64(&va_params, 184);
        assert_ne!(mask & (256u64 << 30), 0);
        assert_ne!(mask & (512u64 << 20), 0);
    }

    #[test]
    fn gb202_gr_main_ctx_size_includes_per_subctx_headers() {
        // Zero stays zero.
        assert_eq!(compute_gr_main_ctx_size(0, 64), 0);
        // GA100-like engine[0].size (~0x18_f100) + 64 * 4 KiB VEID headers.
        assert_eq!(compute_gr_main_ctx_size(0x18_f100, 64), 0x19_0000 + 0x4_0000);
        // GB202 188-SM raw size > 0x1d_0000 MUST still receive full +256 KiB VEID header space.
        assert_eq!(compute_gr_main_ctx_size(0x32_1200, 64), 0x32_2000 + 0x4_0000);
        // Zero max_subctx falls back to 64.
        assert_eq!(compute_gr_main_ctx_size(0x32_0000, 0), 0x36_0000);
        // FECS_EVENT clamp preserves sizes > 128 KiB up to 4 MiB.
        assert_eq!(clamp_fecs_event_ctx_size(0), 0x1000);
        assert_eq!(clamp_fecs_event_ctx_size(0x4_0000), 0x4_0000);
        assert_eq!(clamp_fecs_event_ctx_size(0x80_0000), 0x40_0000);
    }

    #[test]
    fn blackwell_ce_caps_single_source_drops_sysmem_or_and_gates_fallback() {
        // Derived fallback from physical caps does NOT OR CE_SYSMEM (0x20) when absent,
        // and derives consistent masks shared by ALL_CAPS and CAPS_V2.
        let mut all = [0u8; 136];
        all[0] = 0x21; // LCE 0 GRCE
        all[2] = 0x21; // LCE 1 GRCE
        all[8] = 0x40; // LCE 4: P2P only (no CE_SYSMEM bit)
        all[10] = 0x40; // LCE 5: P2P only (no CE_SYSMEM bit)
        patch_ce_all_caps_present(&mut all);

        // With allow_fallback = false and zero masks, nothing is fabricated.
        assert_eq!(apply_blackwell_ce_all_caps(&mut all, 0, 0, 0, false), None);
        assert_eq!(all[8], 0x40);
        assert_eq!(all[10], 0x40);

        // With allow_fallback = true, derives READ=LCE4, WRITE=LCE5 without inventing CE_SYSMEM (0x20).
        let derived = apply_blackwell_ce_all_caps(&mut all, 0, 0, 0, true);
        assert_eq!(derived, Some((1u32 << 4, 1u32 << 5)));
        assert_eq!(all[0] & 0x0c, 0); // GRCE untouched
        assert_eq!(all[2] & 0x0c, 0); // GRCE untouched
        assert_eq!(all[8], 0x44); // P2P | SYSMEM_READ (no 0x20 OR)
        assert_eq!(all[10], 0x48); // P2P | SYSMEM_WRITE (no 0x20 OR)

        // Idempotent when called again with the derived masks.
        assert_eq!(
            apply_blackwell_ce_all_caps(&mut all, 0, 1u32 << 4, 1u32 << 5, false),
            None
        );
        assert_eq!(all[8], 0x44);
        assert_eq!(all[10], 0x48);

        // CAPS_V2 uses the exact same per-GPU masks and never invents CE_SYSMEM or COPY4/5 fallback.
        let mut v2_c4 = [0u8; 8];
        wr_u32(&mut v2_c4, 0, 0x0d);
        v2_c4[4] = 0x40;
        assert!(apply_blackwell_ce_caps_v2(&mut v2_c4, 0, 0, 0));
        assert_eq!(v2_c4[4], 0x40); // zero masks -> no silent COPY4 guessing
        assert!(apply_blackwell_ce_caps_v2(&mut v2_c4, 0, 1u32 << 4, 1u32 << 5));
        assert_eq!(v2_c4[4], 0x44); // exact match with ALL_CAPS (no 0x20 OR)

        let mut v2_c5 = [0u8; 8];
        wr_u32(&mut v2_c5, 0, 0x0e);
        v2_c5[4] = 0x40;
        assert!(apply_blackwell_ce_caps_v2(&mut v2_c5, 0, 1u32 << 4, 1u32 << 5));
        assert_eq!(v2_c5[4], 0x48);

        // Partial existing READ bit still derives WRITE on second async LCE.
        let mut partial = [0u8; 136];
        partial[8] = 0x24; // LCE 4 already has SYSMEM_READ | SYSMEM
        partial[10] = 0x20; // LCE 5 missing SYSMEM_WRITE
        patch_ce_all_caps_present(&mut partial);
        assert_eq!(
            apply_blackwell_ce_all_caps(&mut partial, 0, 0, 0, true),
            Some((1u32 << 4, 1u32 << 5))
        );
        assert_eq!(partial[8], 0x24);
        assert_eq!(partial[10], 0x28);
    }

    #[test]
    fn gb202_pce_lce_mapping_fail_closed_impl_gate_and_grce_zeros() {
        // Gate strictly on discrete GB202/203/205/206/207 impls; exclude GB20B (0xb) & GB20C (0xc).
        assert!(is_blackwell2_boot(0, 0x1b2a_1000)); // GB202
        assert!(is_blackwell2_boot(0, 0x1b3a_1000)); // GB203
        assert!(is_blackwell2_boot(0, 0x1b5a_1000)); // GB205
        assert!(is_blackwell2_boot(0, 0x1b6a_1000)); // GB206
        assert!(is_blackwell2_boot(0, 0x1b7a_1000)); // GB207
        assert!(!is_blackwell2_boot(0, 0x1bba_1000)); // GB20B excluded
        assert!(!is_blackwell2_boot(0, 0x1bca_1000)); // GB20C excluded
        assert!(is_unsupported_blackwell2_boot(0, 0x1bba_1000));
        assert!(is_unsupported_blackwell2_boot(0, 0x1bca_1000));
        assert!(!is_unsupported_blackwell2_boot(0, 0x1b2a_1000));
        // PCE index >= 4 rejected (Low #14).
        let mut bad_pce = [0u8; CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES];
        assert!(build_gb202_pce_lce_mapping_v2(2, 2, 0x10, 0xff, &mut bad_pce).is_none());
        // No odd async LCE mapped (grceConfig[0] == 0) rejected (Low #14).
        let mut no_odd = [0u8; CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES];
        assert!(build_gb202_pce_lce_mapping_v2(1, 2, 0x0f, 0x10, &mut no_odd).is_none());
        assert_eq!(rd_u32(&no_odd, 128), 0);
        assert!(!is_blackwell2_boot(0, 0x1b0a_1000)); // unknown GB20x impl excluded
        assert!(!is_blackwell2_boot(0, 0x1a00_00a1)); // GB100 excluded
        assert!(!is_blackwell2_boot(0x1700_00a1, 0)); // GA100 excluded

        // resolve_uvm_gpu_arch: single helper, no silent Ampere/0x170 fallback on arch == 0.
        assert_eq!(
            resolve_uvm_gpu_arch([0x1b0, 0x2, 0xa1]),
            Some((crate::gpu::chip_arch::ArchFamily::Blackwell2, 0x1b0, 0x2))
        );
        assert_eq!(
            resolve_uvm_gpu_arch([0x170, 0x0, 0xa1]),
            Some((crate::gpu::chip_arch::ArchFamily::Ampere, 0x170, 0x0))
        );
        assert_eq!(resolve_uvm_gpu_arch([0, 0, 0]), None);
        assert_eq!(resolve_uvm_gpu_arch([0x3f0, 0, 0]), None);

        // GB202 queried SCRUB config: 2 LCEs x 2 PCEs, PCEs 0..3, LCEs 0..9 -> PCE 0,1->4, 2,3->5.
        let mut map_buf = [0u8; CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES];
        let plan = build_gb202_pce_lce_mapping_v2(2, 2, 0x0000_000f, 0x0000_03ff, &mut map_buf)
            .expect("valid GB202 SCRUB config");
        assert_eq!(plan.sysmem_read_mask, 1u32 << 4);
        assert_eq!(plan.sysmem_write_mask, 1u32 << 5);
        assert_eq!(plan.expose_ce_mask, (1u32 << 4) | (1u32 << 5));
        assert_eq!(plan.shared_grce0_lce, Some(5));
        assert_eq!(plan.pce_masks[0], 0x0c); // GRCE 0 shared with LCE 5
        assert_eq!(plan.pce_masks[4], 0x03); // PCE 0,1
        assert_eq!(plan.pce_masks[5], 0x0c); // PCE 2,3
        assert_eq!(rd_u32(&map_buf, 0), 4);
        assert_eq!(rd_u32(&map_buf, 4), 4);
        assert_eq!(rd_u32(&map_buf, 8), 5);
        assert_eq!(rd_u32(&map_buf, 12), 5);
        assert_eq!(rd_u32(&map_buf, 16), CE_INVALID_LCE);
        assert_eq!(rd_u32(&map_buf, 124), CE_INVALID_LCE);
        // Stock kernel_ce_ga100.c:296-312: GRCE 0 = (1<<30)|5, GRCE 1..3 = 0 (never 0xf).
        assert_eq!(rd_u32(&map_buf, 128), 0x4000_0005);
        assert_eq!(rd_u32(&map_buf, 132), 0);
        assert_eq!(rd_u32(&map_buf, 136), 0);
        assert_eq!(rd_u32(&map_buf, 140), 0);
        assert_eq!(rd_u32(&map_buf, 144), 0x30);
        assert_eq!(map_buf[148], 1);
        assert_eq!(rd_u32(&map_buf, 152), 0);

        // Fail closed (None) on zero or out-of-range 0x2080_2a0f responses (no hardcoded fallback).
        let mut fb_buf = [0xffu8; CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES];
        assert!(build_gb202_pce_lce_mapping_v2(0, 0, 0, 0, &mut fb_buf).is_none());
        assert_eq!(fb_buf, [0u8; CE_UPDATE_PCE_LCE_MAPPINGS_V2_BYTES]);
        assert!(build_gb202_pce_lce_mapping_v2(3, 2, 0xf, 0x30, &mut fb_buf).is_none());
        assert!(build_gb202_pce_lce_mapping_v2(2, 0, 0xf, 0x30, &mut fb_buf).is_none());
        assert!(build_gb202_pce_lce_mapping_v2(2, 2, 0, 0x30, &mut fb_buf).is_none());
        assert!(build_gb202_pce_lce_mapping_v2(2, 2, 0xf, 0x0f, &mut fb_buf).is_none());

        // Stubbed mask for GB202: LCE 1,2,3,6,7 stubbed (LCE 0 GRCE, 4,5 active).
        let stubbed: u32 = 0x0000_00ce;
        assert!(!is_ce_engine_stubbed(0x01, stubbed)); // GR0
        assert!(!is_ce_engine_stubbed(0x09, stubbed)); // COPY0 (GRCE)
        assert!(is_ce_engine_stubbed(0x0a, stubbed)); // COPY1
        assert!(!is_ce_engine_stubbed(0x0d, stubbed)); // COPY4
        assert!(!is_ce_engine_stubbed(0x0e, stubbed)); // COPY5
        assert!(is_ce_engine_stubbed(0x10, stubbed)); // COPY7 (caused Xid 76)

        // Filter GPU_GET_ENGINES_V2 (0x2080_0170): removes COPY1,2,3,6,7; keeps GR0,COPY0,4,5,SW.
        let mut eng_v2 = [0u8; 340];
        let raw_engs = [0x01u32, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x27];
        wr_u32(&mut eng_v2, 0, raw_engs.len() as u32);
        for (idx, &e) in raw_engs.iter().enumerate() {
            wr_u32(&mut eng_v2, 4 + idx * 4, e);
        }
        filter_engines_v2_stubbed_ces(&mut eng_v2, stubbed);
        assert_eq!(rd_u32(&eng_v2, 0), 5);
        let kept: [u32; 5] = [
            rd_u32(&eng_v2, 4),
            rd_u32(&eng_v2, 8),
            rd_u32(&eng_v2, 12),
            rd_u32(&eng_v2, 16),
            rd_u32(&eng_v2, 20),
        ];
        assert_eq!(kept, [0x01, 0x09, 0x0d, 0x0e, 0x27]);
        assert_eq!(rd_u32(&eng_v2, 24), 0);

        // apply_blackwell_ce_all_caps clears stubbed LCE 7 and sets READ on 4, WRITE on 5 (preserving 0x20 only if GSP set it).
        let mut all = [0u8; 136];
        all[0] = 0x21; // LCE 0 GRCE
        all[8] = 0x20; // LCE 4
        all[10] = 0x20; // LCE 5
        all[14] = 0x20; // LCE 7 (stubbed!)
        wr_u64(&mut all, 128, 0xff);
        assert_eq!(
            apply_blackwell_ce_all_caps(&mut all, stubbed, plan.sysmem_read_mask, plan.sysmem_write_mask, false),
            None
        );
        assert_eq!(rd_u64(&all, 128), 0x31); // LCE 0, 4, 5 only
        assert_eq!(all[0], 0x21);
        assert_eq!(all[8], 0x24); // SYSMEM_READ | existing SYSMEM
        assert_eq!(all[10], 0x28); // SYSMEM_WRITE | existing SYSMEM
        assert_eq!(all[14], 0x00); // LCE 7 cleared

        // apply_blackwell_ce_caps_v2 rejects COPY7 and tags COPY4/COPY5 identically (no 0x20 OR).
        let mut c7 = [0u8; 8];
        wr_u32(&mut c7, 0, 0x10);
        assert!(!apply_blackwell_ce_caps_v2(&mut c7, stubbed, plan.sysmem_read_mask, plan.sysmem_write_mask));

        let mut c4 = [0u8; 8];
        wr_u32(&mut c4, 0, 0x0d);
        c4[4] = 0x20;
        assert!(apply_blackwell_ce_caps_v2(&mut c4, stubbed, plan.sysmem_read_mask, plan.sysmem_write_mask));
        assert_eq!(c4[4], 0x24);

        let mut c5 = [0u8; 8];
        wr_u32(&mut c5, 0, 0x0e);
        c5[4] = 0x20;
        assert!(apply_blackwell_ce_caps_v2(&mut c5, stubbed, plan.sysmem_read_mask, plan.sysmem_write_mask));
        assert_eq!(c5[4], 0x28);
    }

    #[test]
    fn golden_failed_capture_latches_closed_without_retry() {
        let mut tbl = GoldenCtxTable::new();
        let gpu = 0x0401;

        assert_eq!(tbl.begin_capture(gpu), GoldenCaptureAction::RunCapture);
        // Step 9 failed, but GOLD_CLIENT freed cleanly: latch Failed and destroy temporary tree.
        assert_eq!(
            tbl.finish_capture(gpu, false, true, true, true),
            (false, GoldenTreeDisposition::DestroyTree)
        );
        assert!(tbl.is_failed(gpu));
        assert!(!tbl.is_ready(gpu));
        assert!(!tbl.is_tree_leaked(gpu));

        // Subsequent GR object allocs and GET_CTX_BUFFER_SIZE fail closed without re-entering capture.
        for _ in 0..8 {
            assert_eq!(tbl.begin_capture(gpu), GoldenCaptureAction::FailClosed);
            assert!(!tbl.is_ready(gpu));
        }

        // Pre-capture allocation failure also latches closed.
        let gpu2 = 0x0402;
        assert_eq!(tbl.begin_capture(gpu2), GoldenCaptureAction::RunCapture);
        tbl.fail_early(gpu2);
        assert_eq!(tbl.begin_capture(gpu2), GoldenCaptureAction::FailClosed);
        assert!(tbl.is_failed(gpu2));
    }

    #[test]
    fn golden_leaked_tree_is_never_destroyed_or_rebuilt() {
        let mut tbl = GoldenCtxTable::new();
        let mut reg = GoldenTreeRegistry::new();
        let gpu = 0x0401;

        // First attempt builds golden page tree, then GOLD_CLIENT free fails.
        assert_eq!(tbl.begin_capture(gpu), GoldenCaptureAction::RunCapture);
        let slot = match reg.plan_build(gpu) {
            GoldenTreeBuildPlan::UseSlot { slot, destroy_existing } => {
                assert!(!destroy_existing);
                slot
            }
            GoldenTreeBuildPlan::Refused => panic!("initial build should succeed"),
        };
        reg.commit_build(slot, gpu);

        let (ready, disp) = tbl.finish_capture(gpu, false, true, false, true);
        assert!(!ready);
        assert_eq!(disp, GoldenTreeDisposition::LeakTree);
        reg.mark_leaked(gpu);

        assert!(tbl.is_failed(gpu));
        assert!(tbl.is_tree_leaked(gpu));
        assert!(!tbl.is_ready(gpu));

        // Re-entry is refused at the state machine level.
        assert_eq!(tbl.begin_capture(gpu), GoldenCaptureAction::FailClosed);
        // Even if Step 1 had failed with client_created=false and freed=true, never return DestroyTree.
        assert_eq!(
            tbl.finish_capture(gpu, false, false, true, false),
            (false, GoldenTreeDisposition::NoTree)
        );
        // Even after clear_gpu, a leaked tree record stays latched Failed + tree_leaked.
        tbl.clear_gpu(gpu);
        assert!(tbl.is_failed(gpu));
        assert!(tbl.is_tree_leaked(gpu));
        assert_eq!(tbl.begin_capture(gpu), GoldenCaptureAction::FailClosed);

        // Tree registry hard-refuses both rebuild and destroy and module cleanup on the leaked slot.
        assert_eq!(reg.plan_build(gpu), GoldenTreeBuildPlan::Refused);
        assert_eq!(reg.plan_destroy(gpu), None);
        assert!(!reg.can_cleanup_slot(slot));
        assert_eq!(
            reg.slot_meta(slot),
            Some(GoldenTreeSlotMeta {
                gpu_id: gpu,
                active: true,
                leaked: true,
            })
        );

        // Even if capture itself had succeeded (ok=true) before GOLD_CLIENT free failed, fail closed and leak.
        let gpu_b = 0x0402;
        assert_eq!(tbl.begin_capture(gpu_b), GoldenCaptureAction::RunCapture);
        assert_eq!(
            tbl.finish_capture(gpu_b, true, true, false, true),
            (false, GoldenTreeDisposition::LeakTree)
        );
        assert!(tbl.is_failed(gpu_b));
        assert!(tbl.is_tree_leaked(gpu_b));
    }

    #[test]
    fn golden_state_and_page_trees_are_independent_per_gpu() {
        let mut tbl = GoldenCtxTable::new();
        let mut reg = GoldenTreeRegistry::new();
        let gpu_a = 0x0100;
        let gpu_b = 0x0200;

        // GPU A fails and leaks its golden tree.
        assert_eq!(tbl.begin_capture(gpu_a), GoldenCaptureAction::RunCapture);
        let slot_a = match reg.plan_build(gpu_a) {
            GoldenTreeBuildPlan::UseSlot { slot, destroy_existing } => {
                assert!(!destroy_existing);
                slot
            }
            GoldenTreeBuildPlan::Refused => panic!("gpu_a build should succeed"),
        };
        reg.commit_build(slot_a, gpu_a);
        assert_eq!(
            tbl.finish_capture(gpu_a, false, true, false, true),
            (false, GoldenTreeDisposition::LeakTree)
        );
        reg.mark_leaked(gpu_a);

        // GPU B captures cleanly in its own slot without touching GPU A.
        assert_eq!(tbl.begin_capture(gpu_b), GoldenCaptureAction::RunCapture);
        let slot_b = match reg.plan_build(gpu_b) {
            GoldenTreeBuildPlan::UseSlot { slot, destroy_existing } => {
                assert!(!destroy_existing);
                slot
            }
            GoldenTreeBuildPlan::Refused => panic!("gpu_b build should succeed"),
        };
        assert_ne!(slot_a, slot_b);
        reg.commit_build(slot_b, gpu_b);

        assert_eq!(
            tbl.finish_capture(gpu_b, true, true, true, true),
            (true, GoldenTreeDisposition::DestroyTree)
        );
        assert_eq!(reg.plan_destroy(gpu_b), Some(slot_b));
        reg.commit_destroy(slot_b);

        // GPU B is ready and clean; GPU A remains failed and leaked in its own slot.
        assert_eq!(tbl.begin_capture(gpu_b), GoldenCaptureAction::AlreadyReady);
        assert!(tbl.is_ready(gpu_b));
        assert!(reg.can_cleanup_slot(slot_b));

        assert_eq!(tbl.begin_capture(gpu_a), GoldenCaptureAction::FailClosed);
        assert!(tbl.is_failed(gpu_a));
        assert!(tbl.is_tree_leaked(gpu_a));
        assert_eq!(reg.plan_destroy(gpu_a), None);
        assert_eq!(reg.plan_build(gpu_a), GoldenTreeBuildPlan::Refused);
        assert!(!reg.can_cleanup_slot(slot_a));

        // Healthy GPU B resets cleanly on teardown while GPU A stays latched leaked.
        tbl.clear_gpu(0);
        assert_eq!(tbl.begin_capture(gpu_b), GoldenCaptureAction::RunCapture);
        assert_eq!(tbl.begin_capture(gpu_a), GoldenCaptureAction::FailClosed);
    }

    #[test]
    fn gr_ctx_buf_sizes_fail_closed_off_ga100() {
        // Off GA100 (e.g. GB202), any missing prerequisite must fail closed.
        assert!(!gr_ctx_buf_sizes_ok(false, false, false, false, 0));
        assert!(!gr_ctx_buf_sizes_ok(false, false, true, true, 0x336f00));
        assert!(!gr_ctx_buf_sizes_ok(false, true, false, true, 0x336f00));
        assert!(!gr_ctx_buf_sizes_ok(false, true, true, false, 0x336f00));
        assert!(!gr_ctx_buf_sizes_ok(false, true, true, true, 0));
        assert!(gr_ctx_buf_sizes_ok(false, true, true, true, 0x336f00));

        // GA100 keeps its measured fallback defaults when queries fail.
        assert!(gr_ctx_buf_sizes_ok(true, false, false, false, 0));
        assert!(gr_ctx_buf_sizes_ok(true, true, true, true, 0x1d0000));
    }

    #[test]
    fn all_arch_gr_classes_are_gated_by_is_gsp_gr_engine_class() {
        use crate::gpu::chip_arch::is_gsp_gr_engine_class;
        for list in [
            &GA100_GR_CLASSES[..],
            &ADA_GR_CLASSES[..],
            &GH100_GR_CLASSES[..],
            &GB100_GR_CLASSES[..],
            &GB202_GR_CLASSES[..],
        ] {
            for &cls in list {
                assert!(
                    is_gsp_gr_engine_class(cls),
                    "GR class 0x{cls:x} must be gated when golden_failed is latched"
                );
            }
        }
        // KEPLER_INLINE_TO_MEMORY_B (0xA140) is a stock GR I2M class.
        assert!(is_gsp_gr_engine_class(0xa140));
        // Copy, host, AMPERE_SMC_MONITOR_SESSION (0xC640), and non-existent IDs are NOT GR classes.
        assert!(!is_gsp_gr_engine_class(0xcab5));
        assert!(!is_gsp_gr_engine_class(0xc96f));
        for non_gr in [0xc640u32, 0xc540, 0xc740, 0xc940, 0xcb40, 0xce40, 0xcf40] {
            assert!(
                !is_gsp_gr_engine_class(non_gr),
                "non-GR class 0x{non_gr:x} must not match is_gsp_gr_engine_class"
            );
        }
    }

    #[test]
    fn golden_init_phase1_and_va_promote_phase2_match_gsp_contract() {
        use crate::gpu::gsp_cuda_mem_580::{ga100_pte_kind, GPU_PROMOTE_CTX_BYTES};

        assert_eq!(golden_vas_pte_kind(true), ga100_pte_kind::GENERIC_MEMORY);
        assert_eq!(golden_vas_pte_kind(false), ga100_pte_kind::PITCH);
        assert_eq!(golden_vas_pte_kind(false), 0x00);
        // bid=10 (PRIV_ACCESS_MAP) is PA-init-only and excluded from GOLD_VAS map order.
        assert!(!GOLDEN_VAS_MAP_ORDER.contains(&10));
        assert!(GOLDEN_VAS_MAP_ORDER.contains(&1));
        assert!(GOLDEN_VAS_MAP_ORDER.contains(&11));

        let mut fb_phys = [0u64; 12];
        let mut vas = [0u64; 12];
        let mut raw_sizes = [0u64; 12];
        let main_phys = 0x5dd0_0000u64;
        let pm_phys = 0x5df0_0000u64;
        let patch_phys = 0x5df3_0000u64;
        let fecs_phys = 0x1_0000_0000u64;
        for bid in 0usize..12 {
            raw_sizes[bid] = 0x1_0000u64 + (bid as u64) * 0x1000;
            if bid != 7 && bid != 8 && bid != 10 {
                vas[bid] = 0x1_2000_0000u64 + (bid as u64) * 0x10_0000;
            }
            if matches!(bid, 3 | 4 | 5 | 6 | 10 | 11) {
                fb_phys[bid] = 0x5e00_0000u64 + (bid as u64) * 0x10_0000;
            }
        }

        // Phase 1: PA-only init batch (bInitialize=1, bNonmapped=1, va=0), bids [0,1,2,9,10,11].
        let mut buf = [0xa5u8; GPU_PROMOTE_CTX_BYTES];
        let p1 = build_golden_init_ctx_batch(
            0xc1d0_f001,
            0xbaba_0045,
            main_phys,
            pm_phys,
            patch_phys,
            fecs_phys,
            &fb_phys,
            &raw_sizes,
            0,
            &mut buf,
        )
        .expect("phase 1 batch must build");
        assert_eq!(p1.entry_count, 6);
        assert_eq!(p1.initialized_global_mask, GOLDEN_GLOBAL_INIT_MASK);
        // Never emit bids 3, 4, 5, 6 in Phase 1.
        assert_eq!(p1.included_mask & ((1u16 << 3) | (1u16 << 4) | (1u16 << 5) | (1u16 << 6)), 0);
        assert_eq!(u32::from_le_bytes(buf[0x00..0x04].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(buf[0x0c..0x10].try_into().unwrap()), 0xc1d0_f001);
        assert_eq!(u32::from_le_bytes(buf[0x10..0x14].try_into().unwrap()), 0xbaba_0045);
        assert_eq!(u32::from_le_bytes(buf[0x28..0x2c].try_into().unwrap()), 6);

        for (slot, &bid) in GOLDEN_INIT_ORDER.iter().enumerate() {
            let off = 0x30 + slot * 0x20;
            let got_phys = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            let got_va = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
            let got_sz = u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap());
            let got_attr = u32::from_le_bytes(buf[off + 24..off + 28].try_into().unwrap());
            let got_bid = u16::from_le_bytes(buf[off + 28..off + 30].try_into().unwrap());
            let got_init = buf[off + 30];
            let got_nonmap = buf[off + 31];
            let expected_phys = match bid {
                0 => main_phys,
                1 => pm_phys,
                2 => patch_phys,
                9 => fecs_phys,
                _ => fb_phys[bid],
            };
            assert_eq!(got_bid, bid as u16);
            assert_eq!(got_phys, expected_phys);
            assert_eq!(got_va, 0);
            assert_eq!(got_sz, raw_sizes[bid]);
            assert_eq!(got_attr, if bid == 9 { 0x5 } else { 0x4 });
            assert_eq!(got_init, 1);
            assert_eq!(got_nonmap, 1);
        }

        // Failure leaves global_init_mask unchanged; success sets 9, 10, 11.
        assert_eq!(apply_golden_init_result(0, p1.initialized_global_mask, false), 0);
        let mask_ok = apply_golden_init_result(0, p1.initialized_global_mask, true);
        assert_eq!(mask_ok, GOLDEN_GLOBAL_INIT_MASK);

        // Second Phase-1 call skips already-initialized global bids (9, 10, 11) and emits only 0, 1, 2.
        let p1_second = build_golden_init_ctx_batch(
            0xc1d0_f001,
            0xbaba_0045,
            main_phys,
            pm_phys,
            patch_phys,
            fecs_phys,
            &fb_phys,
            &raw_sizes,
            mask_ok,
            &mut buf,
        )
        .expect("second phase 1 must build");
        assert_eq!(p1_second.entry_count, 3);
        assert_eq!(p1_second.included_mask, (1u16 << 0) | (1u16 << 1) | (1u16 << 2));
        assert_eq!(p1_second.initialized_global_mask, 0);

        // Missing MAIN fails closed.
        assert!(build_golden_init_ctx_batch(
            0xc1d0_f001,
            0xbaba_0045,
            0,
            pm_phys,
            patch_phys,
            fecs_phys,
            &fb_phys,
            &raw_sizes,
            0,
            &mut buf,
        )
        .is_none());

        // Phase 2: VA-only promote batch (bInitialize=0, bNonmapped=0, phys=0, sz=0, attr=0),
        // bids [1,2,3,4,5,6,9,11,0] with bid=0 LAST and bid=10 omitted even if vas[10] were non-zero.
        vas[10] = 0x1_20a0_0000;
        let p2 = build_golden_promote_va_batch(0xc1d0_f001, 0xbaba_0045, &vas, &mut buf)
            .expect("phase 2 VA batch must build");
        assert_eq!(p2.entry_count, 9);
        assert_eq!(p2.included_mask & (1u16 << 10), 0);
        assert_eq!(p2.initialized_global_mask, 0);
        assert_eq!(u32::from_le_bytes(buf[0x28..0x2c].try_into().unwrap()), 9);

        for (slot, &bid) in GOLDEN_PROMOTE_VA_ORDER.iter().enumerate() {
            let off = 0x30 + slot * 0x20;
            let got_phys = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            let got_va = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
            let got_sz = u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap());
            let got_attr = u32::from_le_bytes(buf[off + 24..off + 28].try_into().unwrap());
            let got_bid = u16::from_le_bytes(buf[off + 28..off + 30].try_into().unwrap());
            let got_init = buf[off + 30];
            let got_nonmap = buf[off + 31];
            assert_eq!(got_bid, bid as u16);
            assert_eq!(got_phys, 0);
            assert_eq!(got_va, vas[bid]);
            assert_eq!(got_sz, 0);
            assert_eq!(got_attr, 0);
            assert_eq!(got_init, 0);
            assert_eq!(got_nonmap, 0);
        }
        // Last entry must be bid=0 (MAIN).
        let last_off = 0x30 + 8 * 0x20;
        assert_eq!(u16::from_le_bytes(buf[last_off + 28..last_off + 30].try_into().unwrap()), 0);

        // Zero-VA optional buffer skipped cleanly; missing MAIN VA fails closed.
        vas[1] = 0;
        let p2_no_pm = build_golden_promote_va_batch(0xc1d0_f001, 0xbaba_0045, &vas, &mut buf)
            .expect("phase 2 without PM VA should build");
        assert_eq!(p2_no_pm.entry_count, 8);
        assert_eq!(p2_no_pm.included_mask & (1u16 << 1), 0);

        vas[0] = 0;
        assert!(build_golden_promote_va_batch(0xc1d0_f001, 0xbaba_0045, &vas, &mut buf).is_none());
    }

    #[test]
    fn abi_615_version_handshake_and_build_version_switching() {
        // 580 query returns "580.178.04", 615 query returns "615.71.09".
        let mut q580 = [0x5au8; 72];
        wr_u32(&mut q580, 0, u32::from(b'2'));
        assert_eq!(version_check_for_abi(&mut q580, false), 0);
        assert_eq!(rd_u32(&q580, 4), 1);
        assert_eq!(&q580[8..19], b"580.178.04\0");
        assert_eq!(q580[71], 0x5a);

        let mut q615 = [0x5au8; 72];
        wr_u32(&mut q615, 0, u32::from(b'2'));
        assert_eq!(version_check_for_abi(&mut q615, true), 0);
        assert_eq!(rd_u32(&q615, 4), 1);
        assert_eq!(&q615[8..18], b"615.71.09\0");
        assert_eq!(q615[71], 0x5a);

        // Exact match succeeds for 615, rejects 580 string when 615 is active.
        let mut ok615 = [0u8; 72];
        ok615[8..18].copy_from_slice(b"615.71.09\0");
        assert_eq!(version_check_for_abi(&mut ok615, true), 0);

        let mut bad615 = [0u8; 72];
        bad615[8..19].copy_from_slice(b"580.178.04\0");
        assert_eq!(version_check_for_abi(&mut bad615, true), -22);
        assert_eq!(&bad615[8..18], b"615.71.09\0");

        // Relaxed major-only check ('1') matches "615.00.00" under 615.
        let mut rel615 = [0u8; 72];
        wr_u32(&mut rel615, 0, u32::from(b'1'));
        rel615[8..18].copy_from_slice(b"615.00.00\0");
        assert_eq!(version_check_for_abi(&mut rel615, true), 0);

        // 0x0000_013e V2 build version for 615.71.09.
        let mut v2 = [0xaau8; 1032];
        assert_eq!(build_version_v2_615(&mut v2), status::OK);
        assert_eq!(&v2[0..10], b"615.71.09\0");
        assert_eq!(&v2[256..256 + VERSION_615.len()], VERSION_615);
        assert_eq!(&v2[512..512 + DRIVER_BRANCH_615.len()], DRIVER_BRANCH_615);
        assert_eq!(&v2[768..768 + TITLE_615.len()], TITLE_615);
        assert_eq!(rd_u32(&v2, 1024), CHANGELIST_615);
        assert_eq!(rd_u32(&v2, 1028), CHANGELIST_615);

        // 0x0000_0101 V1 build version size query + write plan for 615.71.09.
        let mut v1 = [0u8; 40];
        let mut writes = UserWrites::default();
        assert_eq!(build_version_615(&mut v1, &mut writes), status::OK);
        let req_len = rd_u32(&v1, 0);
        assert_eq!(req_len as usize, TITLE_615_Z.len());
        assert_eq!(writes.count, 0);
        wr_u64(&mut v1, 8, 0x1000);
        wr_u64(&mut v1, 16, 0x2000);
        wr_u64(&mut v1, 24, 0x3000);
        assert_eq!(build_version_615(&mut v1, &mut writes), status::OK);
        assert_eq!(writes.count, 3);
        assert_eq!(writes.writes[0].text, DRIVER_VERSION_615_Z);
        assert_eq!(rd_u32(&v1, 32), CHANGELIST_615);
        assert_eq!(rd_u32(&v1, 36), CHANGELIST_615);
    }

    /// `NV_CHANNEL_ALLOC_PARAMS` field offsets read off `alloc_channel.h` (580.178.04 and
    /// 615.71.09, `NV_MAX_SUBDEVICES` = 8), written out apart from `ChannelAllocLayout` so a
    /// wrong table entry fails the encoder tests too.
    struct ChanOffsets {
        size: usize,
        h_userd: usize,
        userd_offset: usize,
        engine_type: usize,
        cid: usize,
        subdevice_id: usize,
        h_ecc: usize,
        instance: usize,
        userd: usize,
        ramfc: usize,
        mthdbuf: usize,
        phys_group: usize,
        iflags: usize,
        err_mem: usize,
        ecc_mem: usize,
        pid: usize,
        sub_pid: usize,
    }

    const CHAN_580: ChanOffsets = ChanOffsets {
        size: 0x170,
        h_userd: 0x20,
        userd_offset: 0x40,
        engine_type: 0x80,
        cid: 0x84,
        subdevice_id: 0x88,
        h_ecc: 0x8c,
        instance: 0x90,
        userd: 0xa8,
        ramfc: 0xc0,
        mthdbuf: 0xd8,
        phys_group: 0xf0,
        iflags: 0xf4,
        err_mem: 0xf8,
        ecc_mem: 0x110,
        pid: 0x128,
        sub_pid: 0x12c,
    };

    const CHAN_615: ChanOffsets = ChanOffsets {
        size: 0x178,
        h_userd: 0x24,
        userd_offset: 0x48,
        engine_type: 0x88,
        cid: 0x8c,
        subdevice_id: 0x90,
        h_ecc: 0x94,
        instance: 0x98,
        userd: 0xb0,
        ramfc: 0xc8,
        mthdbuf: 0xe0,
        phys_group: 0xf8,
        iflags: 0xfc,
        err_mem: 0x100,
        ecc_mem: 0x118,
        pid: 0x130,
        sub_pid: 0x134,
    };

    fn put_desc(buf: &mut [u8], off: usize, d: ChannelMemDesc) {
        wr_u64(buf, off, d.0);
        wr_u64(buf, off + 0x08, d.1);
        wr_u32(buf, off + 0x10, d.2);
        wr_u32(buf, off + 0x14, d.3);
    }

    /// Byte-for-byte comparison that names the first differing offset.
    fn assert_same_bytes(got: &[u8], want: &[u8], what: &str, case: usize) {
        assert_eq!(got.len(), want.len(), "{what} case {case}: length");
        for i in 0..got.len() {
            assert_eq!(got[i], want[i], "{what} case {case}: byte {i:#x}");
        }
    }

    #[test]
    fn channel_alloc_layout_matches_alloc_channel_h_for_both_abis() {
        for (layout, o) in [
            (ChannelAllocLayout::R580, &CHAN_580),
            (ChannelAllocLayout::R615, &CHAN_615),
        ] {
            assert_eq!(
                [
                    layout.size,
                    layout.h_userd_memory,
                    layout.userd_offset,
                    layout.engine_type,
                    layout.cid,
                    layout.subdevice_id,
                    layout.h_object_ecc_error,
                    layout.instance_mem,
                    layout.userd_mem,
                    layout.ramfc_mem,
                    layout.mthdbuf_mem,
                    layout.h_phys_channel_group,
                    layout.internal_flags,
                    layout.error_notifier_mem,
                    layout.ecc_error_notifier_mem,
                    layout.process_id,
                    layout.sub_process_id,
                ],
                [
                    o.size,
                    o.h_userd,
                    o.userd_offset,
                    o.engine_type,
                    o.cid,
                    o.subdevice_id,
                    o.h_ecc,
                    o.instance,
                    o.userd,
                    o.ramfc,
                    o.mthdbuf,
                    o.phys_group,
                    o.iflags,
                    o.err_mem,
                    o.ecc_mem,
                    o.pid,
                    o.sub_pid,
                ]
            );
        }
        assert_eq!(ChannelAllocLayout::for_abi(false), ChannelAllocLayout::R580);
        assert_eq!(ChannelAllocLayout::for_abi(true), ChannelAllocLayout::R615);
        assert_eq!(*ChannelAllocLayout::for_abi_ref(false), ChannelAllocLayout::R580);
        assert_eq!(*ChannelAllocLayout::for_abi_ref(true), ChannelAllocLayout::R615);
    }

    #[test]
    fn golden_channel_alloc_encodes_every_field_at_the_abi_offset() {
        use crate::gpu::gsp_cuda_mem_580::{ADDR_SYSMEM, CACHE_CACHED};
        const INST: u64 = 0x1_0000_1000;
        const USERD: u64 = 0x1_0000_2000;
        const MTHD: u64 = 0x1_0000_4000;
        for (is_615, o) in [(false, &CHAN_580), (true, &CHAN_615)] {
            let layout = ChannelAllocLayout::for_abi(is_615);
            let what = if is_615 { "GOLD_CHAN 615" } else { "GOLD_CHAN 580" };
            // GSP_GOLDEN_BUF is 512 B and still holds what the previous golden step wrote.
            let mut buf = [0xeeu8; 512];
            let n = encode_golden_channel_alloc(&mut buf, &layout, 0xbaba_0049, INST, USERD, MTHD, 0x2000);
            assert_eq!(n, o.size, "{what}: size");
            let mut want = [0xeeu8; 512];
            want[..o.size].fill(0);
            wr_u32(&mut want, 0x10, 32); // gpFifoEntries
            wr_u32(&mut want, 0x14, 0x20); // NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE
            wr_u32(&mut want, o.h_userd, 0xbaba_0049);
            wr_u32(&mut want, o.engine_type, 1);
            put_desc(&mut want, o.instance, (INST, 0x1000, ADDR_SYSMEM, CACHE_CACHED));
            put_desc(&mut want, o.userd, (USERD, 0x200, ADDR_SYSMEM, CACHE_CACHED));
            put_desc(&mut want, o.ramfc, (INST, 0x200, ADDR_SYSMEM, CACHE_CACHED));
            put_desc(&mut want, o.mthdbuf, (MTHD, 0x2000, ADDR_SYSMEM, CACHE_CACHED));
            wr_u32(&mut want, o.iflags, 0x16);
            assert_same_bytes(&buf, &want, what, 0);
        }
        assert_eq!(GOLDEN_CHANNEL_INTERNAL_FLAGS, 0x16);
        // Under 615.71.09 the 580 internalFlags offset (0xf4) is mthdbufMem.cacheAttrib:
        // PRIVILEGE_KERNEL belongs at 0xfc, and hHandleVASpace (0x20) stays 0.
        let mut b615 = [0u8; 512];
        encode_golden_channel_alloc(&mut b615, &ChannelAllocLayout::R615, 1, INST, USERD, MTHD, 0x2000);
        assert_eq!(rd_u32(&b615, 0xf4), CACHE_CACHED);
        assert_eq!(rd_u32(&b615, 0xfc), 0x16);
        assert_eq!(rd_u32(&b615, 0x20), 0);
    }

    #[test]
    fn golden_tsg_alloc_is_20_or_28_bytes_with_vaspace_and_engine() {
        assert_eq!((TSG_ALLOC_PARAMS_BYTES_580, TSG_ALLOC_PARAMS_BYTES_615), (20, 28));
        for (is_615, size) in [(false, 20usize), (true, 28usize)] {
            let mut buf = [0xeeu8; 64];
            let n = encode_tsg_alloc_for_abi(&mut buf, is_615, 0xbaba_0042, 1);
            assert_eq!(n, size);
            let mut want = [0xeeu8; 64];
            want[..size].fill(0);
            wr_u32(&mut want, 0x08, 0xbaba_0042); // hVASpace
            wr_u32(&mut want, 0x0c, 1); // engineType
            // 615.71.09's reserved@0x14 and internalFlags@0x18 are 0, like hObjectError,
            // hObjectEccError and bIsCallingContextVgpuPlugin.
            assert_same_bytes(&buf, &want, if is_615 { "GOLD_TSG 615" } else { "GOLD_TSG 580" }, 0);
        }
    }

    #[test]
    fn client_channel_alloc_block_encodes_every_field_at_the_abi_offset() {
        use crate::gpu::gsp_cuda_mem_580::{
            channel_internal_flags, ChannelNotifiers, NotifierAperture, NotifierSlots,
            SentChannelNotifiers, ADDR_FBMEM, ADDR_SYSMEM, CACHE_CACHED, CACHE_UNCACHED,
            CACHE_WRITECOMBINED, ERROR_NOTIFIER_TYPE_MEMORY, ERROR_NOTIFIER_TYPE_NONE,
            INTERNALFLAGS_PRIVILEGE_ADMIN,
        };
        let vram = (0x8000_0000u64, 0x1000u64, ADDR_FBMEM, CACHE_WRITECOMBINED);
        let sysmem = (0x1_2345_6000u64, 0x1000u64, ADDR_SYSMEM, CACHE_CACHED);
        let inst = (0x1_0000_1000u64, 0x1000u64, ADDR_FBMEM, CACHE_UNCACHED);
        let userd = (0x1_0000_2200u64, 0x200u64, ADDR_FBMEM, CACHE_WRITECOMBINED);
        let ramfc = (0x1_0000_1000u64, 0x200u64, ADDR_FBMEM, CACHE_UNCACHED);
        let mthdbuf = (0x1_0000_4000u64, 0x2000u64, ADDR_SYSMEM, CACHE_CACHED);
        let none = (0u64, 0u64, 0u32, 0u32);
        let ty = |d: Option<ChannelMemDesc>| {
            if d.is_some() {
                ERROR_NOTIFIER_TYPE_MEMORY
            } else {
                ERROR_NOTIFIER_TYPE_NONE
            }
        };
        // (error notifier, ECC notifier, the attempt carries a CPU-owned ChID, slots sent)
        let cases = [
            // VRAM: always forwarded.
            (Some(vram), None, false, NotifierSlots { err: true, ecc: false }),
            // SYSMEM with a CPU-owned ChID: forwarded.
            (Some(sysmem), None, true, NotifierSlots { err: true, ecc: false }),
            // SYSMEM where GSP-RM picks the ChID: withdrawn.
            (Some(sysmem), None, false, NotifierSlots { err: false, ecc: false }),
            // Absent: never forwarded.
            (None, None, true, NotifierSlots { err: false, ecc: false }),
            // Both slots: SYSMEM error notifier, VRAM ECC notifier.
            (Some(sysmem), Some(vram), true, NotifierSlots { err: true, ecc: true }),
        ];
        for (is_615, o) in [(false, &CHAN_580), (true, &CHAN_615)] {
            let layout = ChannelAllocLayout::for_abi(is_615);
            for (k, &(err, ecc, cpu_chid, slots)) in cases.iter().enumerate() {
                let what = if is_615 { "client channel 615" } else { "client channel 580" };
                // The caller's block: every byte 0xa5, so a kernel-owned byte that survives the
                // scrub or a stray write shows, plus the head fields a client sets.
                let mut user = [0xa5u8; NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX];
                wr_u32(&mut user, 0x00, 0x5c00_0010); // hObjectError
                wr_u32(&mut user, o.h_ecc, 0x5c00_0011); // hObjectEccError
                wr_u32(&mut user, o.h_userd, 0x5c00_0020); // hUserdMemory[0]
                wr_u64(&mut user, o.userd_offset, 0x200); // userdOffset[0]
                wr_u32(&mut user, o.engine_type, 1);
                let mut buf = [0u8; NV_CHANNEL_ALLOC_PARAMS_BYTES_MAX];
                assert!(scrub_channel_alloc_params_for_abi(
                    &mut buf[..o.size],
                    &user[..o.size],
                    is_615
                ));
                let scrubbed = buf;

                // What gsp_exec_channel_alloc sends: the kernel-owned fields, then the slots
                // of the attempt.
                let planned = channel_internal_flags(INTERNALFLAGS_PRIVILEGE_ADMIN, ty(err), ty(ecc));
                let fields = ChannelAllocKernelFields {
                    instance_mem: inst,
                    userd_mem: userd,
                    ramfc_mem: ramfc,
                    mthdbuf_mem: mthdbuf,
                    internal_flags: planned,
                    process_id: 4242,
                };
                encode_channel_alloc_kernel_fields(&mut buf[..o.size], &layout, &fields);
                let plan = NotifierSlots::plan(
                    NotifierAperture::of(err),
                    NotifierAperture::of(ecc),
                    cpu_chid,
                    cpu_chid,
                );
                assert_eq!(plan, slots, "{what} case {k}: slots");
                let notifiers = ChannelNotifiers { h_err: 0x5c00_0010, err, h_ecc: 0x5c00_0011, ecc };
                notifiers.apply(&mut buf[..o.size], &layout, plan);
                let sent = SentChannelNotifiers::read(&buf[..o.size], &layout);

                // The same block from literal offsets.
                let mut want = scrubbed;
                wr_u32(&mut want, 0x04, 0); // hObjectBuffer
                put_desc(&mut want, o.instance, inst);
                put_desc(&mut want, o.userd, userd);
                put_desc(&mut want, o.ramfc, ramfc);
                put_desc(&mut want, o.mthdbuf, mthdbuf);
                wr_u32(&mut want, o.pid, 4242);
                let (h_err, err_desc, err_ty) = match (slots.err, err) {
                    (true, Some(d)) => (0x5c00_0010, d, ERROR_NOTIFIER_TYPE_MEMORY),
                    _ => (0, none, ERROR_NOTIFIER_TYPE_NONE),
                };
                let (h_ecc, ecc_desc, ecc_ty) = match (slots.ecc, ecc) {
                    (true, Some(d)) => (0x5c00_0011, d, ERROR_NOTIFIER_TYPE_MEMORY),
                    _ => (0, none, ERROR_NOTIFIER_TYPE_NONE),
                };
                wr_u32(&mut want, 0x00, h_err);
                wr_u32(&mut want, o.h_ecc, h_ecc);
                put_desc(&mut want, o.err_mem, err_desc);
                put_desc(&mut want, o.ecc_mem, ecc_desc);
                let iflags = INTERNALFLAGS_PRIVILEGE_ADMIN | (err_ty << 2) | (ecc_ty << 4);
                wr_u32(&mut want, o.iflags, iflags);
                assert_same_bytes(&buf[..o.size], &want[..o.size], what, k);
                // The caller-owned head survives; cid, hPhysChannelGroup, SubProcessID stay 0.
                assert_eq!(rd_u32(&buf, o.h_userd), 0x5c00_0020, "{what} case {k}");
                assert_eq!(rd_u64(&buf, o.userd_offset), 0x200, "{what} case {k}");
                assert_eq!(rd_u32(&buf, o.engine_type), 1, "{what} case {k}");
                assert_eq!(rd_u32(&buf, o.cid), 0, "{what} case {k}");
                assert_eq!(rd_u32(&buf, o.phys_group), 0, "{what} case {k}");
                assert_eq!(rd_u32(&buf, o.sub_pid), 0, "{what} case {k}");
                // S12: the creator PID sits at ProcessID only.
                assert_eq!(rd_u32(&buf, o.pid), 4242, "{what} case {k}");
                // The snapshot diag 0x0f36/0x0f37 and the notifier pins read.
                assert_eq!(
                    sent,
                    SentChannelNotifiers {
                        internal_flags: iflags,
                        err_base: err_desc.0,
                        err_size: err_desc.1,
                        err_aspace: err_desc.2,
                    },
                    "{what} case {k}"
                );
            }
        }
    }

    #[test]
    fn abi_615_channel_tsg_devinfo_v1v2_and_name_polish() {
        // 1. NV_CHANNEL_ALLOC_PARAMS 615 (376B, hHandleVASpace@0x20) vs 580 (368B).
        assert_eq!(ChannelAllocLayout::R580.size, 368);
        assert_eq!(ChannelAllocLayout::R615.size, 376);
        assert_eq!(ChannelAllocLayout::R615.h_userd_memory, 0x24);
        assert_eq!(ChannelAllocLayout::R615.userd_offset, 0x48);
        assert_eq!(ChannelAllocLayout::R615.engine_type, 0x88);
        assert_eq!(ChannelAllocLayout::R615.cid, 0x8c);
        assert_eq!(ChannelAllocLayout::R615.instance_mem, 0x98);
        assert_eq!(ChannelAllocLayout::R615.internal_flags, 0xfc);
        assert_eq!(ChannelAllocLayout::R615.process_id, 0x130);

        let mut src615 = [0u8; NV_CHANNEL_ALLOC_PARAMS_BYTES_615];
        wr_u32(&mut src615, 0x04, 0xdead_beef); // hObjectBuffer (must be scrubbed)
        wr_u32(&mut src615, 0x1c, 0xaa00_0001); // hVASpace (preserved)
        wr_u32(&mut src615, 0x20, 0xaa00_0002); // hHandleVASpace (must be scrubbed to 0)
        wr_u32(&mut src615, 0x24, 0xbb00_0001); // hUserdMemory[0]
        wr_u64(&mut src615, 0x48, 0x200);       // userdOffset[0]
        wr_u32(&mut src615, 0x88, 9);           // engineType
        wr_u32(&mut src615, 0x8c, 0xdead_beef); // cid (must be scrubbed)
        wr_u32(&mut src615, 0x94, 0xcc00_0001); // hObjectEccError (caller-owned)
        wr_u32(&mut src615, 0xfc, 0x0000_00ff); // internalFlags (must be scrubbed)
        assert_eq!(
            extract_channel_alloc_meta_for_abi(&src615, true),
            Some((0xaa00_0001, 9, 0xdead_beef))
        );
        let mut dst615 = [0xffu8; NV_CHANNEL_ALLOC_PARAMS_BYTES_615];
        assert!(scrub_channel_alloc_params_for_abi(&mut dst615, &src615, true));
        assert_eq!(rd_u32(&dst615, 0x04), 0); // scrubbed hObjectBuffer
        assert_eq!(rd_u32(&dst615, 0x1c), 0xaa00_0001); // preserved hVASpace
        assert_eq!(rd_u32(&dst615, 0x20), 0); // scrubbed hHandleVASpace
        assert_eq!(rd_u32(&dst615, 0x24), 0xbb00_0001);
        assert_eq!(rd_u64(&dst615, 0x48), 0x200);
        assert_eq!(rd_u32(&dst615, 0x88), 9);
        assert_eq!(rd_u32(&dst615, 0x8c), 0); // scrubbed cid
        assert_eq!(rd_u32(&dst615, 0x94), 0xcc00_0001);
        assert_eq!(rd_u32(&dst615, 0x98), 0); // scrubbed instanceMem
        assert_eq!(rd_u32(&dst615, 0xfc), 0); // scrubbed internalFlags

        // 2. NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS 615 (28B) scrubs internalFlags@0x18.
        let mut tsg_in = [0u8; TSG_ALLOC_PARAMS_BYTES_615];
        wr_u32(&mut tsg_in, 0x08, 0xaa00_0001);
        wr_u32(&mut tsg_in, 0x0c, 1);
        tsg_in[0x10] = 1;
        wr_u32(&mut tsg_in, 0x18, 0x1234_5678);
        let mut tsg_out = [0xffu8; TSG_ALLOC_PARAMS_BYTES_615];
        assert!(scrub_tsg_alloc_params_615(&mut tsg_out, &tsg_in));
        assert_eq!(rd_u32(&tsg_out, 0x08), 0xaa00_0001);
        assert_eq!(rd_u32(&tsg_out, 0x0c), 1);
        assert_eq!(tsg_out[0x10], 0);
        assert_eq!(rd_u32(&tsg_out, 0x18), 0);
        assert_eq!(alloc_param_size_override_for_abi(0x503b, true, true), Some(88));
        assert_eq!(alloc_param_size_override_for_abi(0x503b, true, false), None);
        assert_eq!(alloc_param_size_override_for_abi(0xa06c, true, true), Some(28));
        assert_eq!(alloc_param_size_override_for_abi(0xc56f, true, true), Some(376));
        assert_eq!(alloc_param_size_override_for_abi(0xca6f, true, true), Some(376));
        assert_eq!(alloc_param_size_override_for_abi(0xc56f, true, false), None);

        // 615 V1 nested-plan widened bounds (63 for GR, 72 for GPU).
        let mut top32 = [0u8; 0x20];
        top32[8..12].copy_from_slice(&0x2080_0101u32.to_le_bytes());
        let mut p16 = [0u8; 16];
        p16[0..4].copy_from_slice(&72u32.to_le_bytes());
        p16[8..16].copy_from_slice(&0x7fff_0000u64.to_le_bytes());
        assert_eq!(v1_nested_plan_for_abi_615(&top32, &p16), Some((0x7fff_0000, 0x7fff_0000, 576)));
        p16[0..4].copy_from_slice(&73u32.to_le_bytes());
        assert_eq!(v1_nested_plan_for_abi_615(&top32, &p16), None);
        top32[8..12].copy_from_slice(&0x2080_1201u32.to_le_bytes());
        let mut p32 = [0u8; 32];
        p32[0..4].copy_from_slice(&63u32.to_le_bytes());
        p32[8..16].copy_from_slice(&0x7fff_1000u64.to_le_bytes());
        assert_eq!(v1_nested_plan_for_abi_615(&top32, &p32), Some((0x7fff_1000, 0x7fff_1000, 504)));

        // 3. FIFO_GET_DEVICE_INFO_TABLE 615 (3340B, stride 104B) vs 580 (3212B, stride 100B).
        let mut tbl615 = [0u8; FIFO_DEVICE_INFO_TABLE_BYTES_615];
        wr_u32(&mut tbl615, 4, 2); // numEntries = 2
        tbl615[8] = 0;
        // Entry 0 at 12: RM_ENGINE_TYPE=1 (GR0), RUNLIST=0, IS_HOST_DRIVEN=1
        wr_u32(&mut tbl615, 12 + 2 * 4, 1);
        wr_u32(&mut tbl615, 12 + 3 * 4, 0);
        wr_u32(&mut tbl615, 12 + 12 * 4, 1);
        // Entry 1 at 12 + 104: RM_ENGINE_TYPE=9 (COPY0), RUNLIST=3, IS_HOST_DRIVEN=1
        wr_u32(&mut tbl615, 12 + 104 + 2 * 4, 9);
        wr_u32(&mut tbl615, 12 + 104 + 3 * 4, 3);
        wr_u32(&mut tbl615, 12 + 104 + 12 * 4, 1);
        let mut map = [0xffu8; 64];
        let (mapped, more) = parse_fifo_device_info_table(&tbl615, &mut map);
        assert_eq!((mapped, more), (2, false));
        assert_eq!(map[1], 0);
        assert_eq!(map[9], 3);

        // 4. V1 -> V2 translation on 615: GR_GET_INFO (528B, grRouteInfo@512), GPU_GET_INFO (580B), MSENC_GET_CAPS (tbl=6).
        let mut v2_buf = [0u8; V2_CTRL_MAX_BYTES];
        let mut gr_v1 = [0u8; 32];
        wr_u32(&mut gr_v1, 0, 1);
        wr_u64(&mut gr_v1, 8, 0x7000);
        wr_u64(&mut gr_v1, 16, 0x1122_3344_5566_7788);
        let mut gr_nested = [0u8; 8];
        wr_u32(&mut gr_nested, 0, 0x3a); // 615 index
        assert_eq!(
            v1_ctrl_encode_to_v2_for_abi(0x2080_1201, &gr_v1, &gr_nested, &mut v2_buf, true),
            Some(Ok(V2Encoded::Call { v2_cmd: 0x2080_1228, v2_len: 528 }))
        );
        assert_eq!(rd_u64(&v2_buf, 512), 0x1122_3344_5566_7788);
        wr_u32(&mut v2_buf, 8, 0x4242);
        wr_u64(&mut v2_buf, 512, 0x99aa_bbcc_ddee_ff00);
        assert_eq!(
            v1_ctrl_decode_from_v2_for_abi(0x2080_1201, &v2_buf[..528], &mut gr_v1, &mut gr_nested, true),
            Ok(())
        );
        assert_eq!(rd_u32(&gr_nested, 4), 0x4242);
        assert_eq!(rd_u64(&gr_v1, 16), 0x99aa_bbcc_ddee_ff00);

        let mut gpu_v1 = [0u8; 16];
        wr_u32(&mut gpu_v1, 0, 1);
        wr_u64(&mut gpu_v1, 8, 0x8000);
        let gpu_nested = [0u8; 8];
        assert_eq!(
            v1_ctrl_encode_to_v2_for_abi(0x2080_0101, &gpu_v1, &gpu_nested, &mut v2_buf, true),
            Some(Ok(V2Encoded::Call { v2_cmd: 0x2080_0102, v2_len: 580 }))
        );

        let mut msenc_v1 = [0u8; 16];
        wr_u32(&mut msenc_v1, 0, 6); // 6 bytes valid on 615, rejected on 580
        wr_u64(&mut msenc_v1, 8, 0x9000);
        let msenc_nested = [0u8; 6];
        assert_eq!(
            v1_ctrl_encode_to_v2_for_abi(0x0080_1b01, &msenc_v1, &msenc_nested, &mut v2_buf, false),
            Some(Err(status::INVALID_ARGUMENT))
        );
        assert_eq!(
            v1_ctrl_encode_to_v2_for_abi(0x0080_1b01, &msenc_v1, &msenc_nested, &mut v2_buf, true),
            Some(Ok(V2Encoded::Call { v2_cmd: 0x0080_1b02, v2_len: 12 }))
        );

        // 5. 615 68-byte NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS polishes CMP 170HX.
        let mut name615 = [0u8; 68];
        let generic = b"NVIDIA Graphics Device";
        name615[4..4 + generic.len()].copy_from_slice(generic);
        assert!(polish_cmp170hx_name_string((0x2082u32 << 16) | 0x10de, &mut name615));
        assert_eq!(&name615[4..20], b"NVIDIA CMP 170HX");
        assert_eq!(name615[20], 0);

        // 6. New 615 pointer-bearing controls blocked from raw GSP forwarding.
        assert!(is_untranslated_pointer_control(0x2080_01f2));
        assert!(is_untranslated_pointer_control(0xa083_0103));
    }

    /// The golden sizing query sends GR_GET_INFO_V2 at the active ABI's struct size, the same
    /// size the V1-to-V2 translation of GR_GET_INFO uses (580.178.04 0x1e8, 615.71.09
    /// 0x210 by GCC sizeof).
    #[test]
    fn gr_get_info_v2_size_follows_the_abi() {
        assert_eq!(gr_get_info_v2_bytes(false), 0x1e8);
        assert_eq!(gr_get_info_v2_bytes(true), 0x210);
        for is_615 in [false, true] {
            match v2_spec_for_cmd(0x2080_1201, is_615) {
                Some(V2CtrlKind::InfoList { v2_cmd, v2_params_len, .. }) => {
                    assert_eq!(v2_cmd, 0x2080_1228);
                    assert_eq!(v2_params_len, gr_get_info_v2_bytes(is_615));
                }
                _ => panic!("GR_GET_INFO has no V2 form"),
            }
        }
    }

    #[test]
    fn bus_info_v2_pcie_link_width_backfill_and_pci_info_v2() {
        let mut bus = [0u8; 420];
        wr_u32(&mut bus, 0, 2);
        wr_u32(&mut bus, 4, 0x03); // PCIE_GPU_LINK_CAPS
        wr_u32(&mut bus, 12, 0x07); // PCIE_GPU_LINK_CTRL_STATUS
        assert!(bus_info_v2_all_pcie_link_local(&bus));

        // Gen4 x16 cap (0x104), negotiated Gen2 x4 (speed=2@19:16, width=4@25:20).
        let caps = (16u32 << 4) | 4;
        let lcs = (4u32 << 20) | (2u32 << 16);
        assert!(patch_bus_info_v2_pcie_link(&mut bus, Some(caps), Some(lcs)));
        assert_eq!(rd_u32(&bus, 8), caps);
        assert_eq!(rd_u32(&bus, 16), lcs);
        assert_eq!((rd_u32(&bus, 16) >> 20) & 0x3f, 4); // x4 link width

        // Non-zero values returned by GSP-RM must not be overwritten.
        wr_u32(&mut bus, 16, (16u32 << 20) | (4u32 << 16));
        assert!(!patch_bus_info_v2_pcie_link(&mut bus, Some(caps), Some(lcs)));
        assert_eq!((rd_u32(&bus, 16) >> 20) & 0x3f, 16);

        // Problem #7: strict NOT_SUPPORTED -> OK writer refuses partial register availability
        // and overwrites stale caller data only when EVERY requested entry can be populated.
        let mut bus_ns = [0u8; 420];
        wr_u32(&mut bus_ns, 0, 2);
        wr_u32(&mut bus_ns, 4, 0x03);
        wr_u32(&mut bus_ns, 8, 0xdead_beef);
        wr_u32(&mut bus_ns, 12, 0x07);
        wr_u32(&mut bus_ns, 16, 0xbaad_f00d);
        assert!(!fill_bus_info_v2_pcie_link_all(&mut bus_ns, Some(caps), None));
        assert_eq!(rd_u32(&bus_ns, 8), 0xdead_beef);
        assert_eq!(rd_u32(&bus_ns, 16), 0xbaad_f00d);
        assert!(!fill_bus_info_v2_pcie_link_all(&mut bus_ns, Some(caps), Some(0xffff_ffff)));
        assert!(fill_bus_info_v2_pcie_link_all(&mut bus_ns, Some(caps), Some(lcs)));
        assert_eq!(rd_u32(&bus_ns, 8), caps);
        assert_eq!(rd_u32(&bus_ns, 16), lcs);

        // Mixed list (includes non-link index 0x2d GEN_INFO) is not purely local.
        wr_u32(&mut bus, 0, 2);
        wr_u32(&mut bus, 4, 0x2d);
        wr_u32(&mut bus, 12, 0x07);
        assert!(!bus_info_v2_all_pcie_link_local(&bus));
        assert!(!fill_bus_info_v2_pcie_link_all(&mut bus, Some(caps), Some(lcs)));

        // Problem #2: nvos64_params_copy_for_abi enforces 128 KiB on 580, 2 MiB on 615.
        let mut nvos64 = [0u8; NVOS64_LEN];
        nvos64[16..24].copy_from_slice(&0x7fff_1000u64.to_le_bytes());
        wr_u32(&mut nvos64, 32, 0x3_0000); // 192 KiB: >128 KiB (580 cap), <2 MiB (615 cap)
        assert_eq!(nvos64_params_copy(&nvos64), None);
        assert_eq!(nvos64_params_copy_for_abi(&nvos64, false), None);
        assert_eq!(nvos64_params_copy_for_abi(&nvos64, true), Some((0x7fff_1000, 0x3_0000)));
        wr_u32(&mut nvos64, 32, 0x2_0000); // 128 KiB: allowed on both ABIs
        assert_eq!(nvos64_params_copy(&nvos64), Some((0x7fff_1000, 0x2_0000)));

        // 0x2080_183c NV2080_CTRL_CMD_BUS_GET_PCI_INFO_V2 (28 B).
        let mut p2 = [0u8; 28];
        assert!(fill_pci_info_v2(&mut p2, 0x20f2_10de, 0x146e_10de, 0xa1, Some(0x0302_00a1)));
        assert_eq!(rd_u32(&p2, 0x00), 0x20f2_10de);
        assert_eq!(rd_u32(&p2, 0x04), 0x146e_10de);
        assert_eq!(rd_u32(&p2, 0x08), 0xa1);
        assert_eq!(rd_u32(&p2, 0x0c), 0x20f2);
        assert_eq!(rd_u32(&p2, 0x10), 0x00); // progIf
        assert_eq!(rd_u32(&p2, 0x14), 0x02); // subClass (3D controller)
        assert_eq!(rd_u32(&p2, 0x18), 0x03); // baseClass (Display controller)
    }
    fn fill_mem(client: u32, object: u32) -> GspMemoryMeta {
        GspMemoryMeta { client, object, gpu_id: 1, class: 0x0040, size: 0x20_0000, ..GspMemoryMeta::EMPTY }
    }

    /// `gsp_route_hwm`: each table's fill reads its mark now, the most in
    /// use at once since load and its capacity. The peak follows growth only: a free, a trim
    /// and `clear_all` leave it, and a re-insert into a hole below the mark does not move it.
    #[test]
    fn route_fill_peaks_follow_growth_and_survive_frees_trims_and_clear_all() {
        let mut rt = new_rt();
        let caps = [
            MAX_GSP_CLIENTS,
            MAX_GSP_OBJECTS,
            MAX_GSP_MEMORIES,
            MAX_GSP_CHANNELS,
            MAX_GSP_TSGS,
            MAX_GSP_VASPACES,
            MAX_GSP_BAR1_MAPS,
        ];
        assert_eq!(rt.fill(), caps.map(|c| TableFill::of(0, 0, c)));
        let client = 0xc1d0_0009u32;
        assert!(rt.mark_client_mirrored(1, client));
        for k in 1..=10u32 {
            assert!(rt.track_object(client, k, 1, 0x0040));
            assert!(rt.track_memory(fill_mem(client, k)));
        }
        assert!(rt.track_tsg(GspTsgMeta { client, object: 0x4001, gpu_id: 1, ..GspTsgMeta::EMPTY }));
        assert!(rt.track_channel(GspChannelMeta {
            client,
            object: 0x8001,
            gpu_id: 1,
            class: 0xc56f,
            tsg_handle: 0x4001,
            ..GspChannelMeta::EMPTY
        }));
        assert!(rt.track_vaspace(GspVaSpaceMeta {
            client,
            object: 0x90f1,
            gpu_id: 1,
            root_phys: 1 << 20,
            device_handle: 0x5c00_0001,
        }));
        assert!(rt.track_bar1_mapping(GspBar1Mapping { client, memory: 1, gpu_id: 1, address: 1 << 32 }));
        let f = rt.fill();
        assert_eq!(f.map(|t| (t.now, t.peak)), [(1, 1), (10, 10), (10, 10), (1, 1), (1, 1), (1, 1), (1, 1)]);
        assert_eq!(f.map(|t| t.cap as usize), caps);
        // A hole below the mark is reused: neither the mark nor the peak moves.
        rt.remove_object(client, 3);
        assert!(rt.track_object(client, 33, 1, 0x0040));
        assert!(rt.track_memory(fill_mem(client, 33)));
        assert_eq!((rt.fill()[1], rt.fill()[2]), (TableFill::of(10, 10, MAX_GSP_OBJECTS), TableFill::of(10, 10, MAX_GSP_MEMORIES)));
        // The top half freed: the marks trim to 5, the peaks stay at 10.
        for k in 6..=10u32 {
            rt.remove_object(client, k);
        }
        let f = rt.fill();
        assert!(f[1].now < 10 && f[2].now < 10, "{f:?}");
        assert_eq!((f[1].peak, f[2].peak), (10, 10));
        // Growing back past the old peak raises it.
        for k in 100..=110u32 {
            assert!(rt.track_object(client, k, 1, 0x0040));
        }
        assert_eq!(rt.fill()[1].peak, rt.fill()[1].now);
        assert!(rt.fill()[1].peak > 10);
        let peaks = rt.fill().map(|t| t.peak);
        // clear_all empties every table and keeps the since-load peaks.
        rt.clear_all();
        assert_eq!(rt.fill().map(|t| t.now), [0; GSP_ROUTE_FILL_TABLES]);
        assert_eq!(rt.fill().map(|t| t.peak), peaks);
        assert!(!rt.is_client_mirrored(1, client));
    }

    /// The peak of a full table is its capacity, and a refused insert past it changes nothing.
    #[test]
    fn route_fill_peak_reaches_capacity_and_a_refused_insert_leaves_it() {
        let mut rt = new_rt();
        for k in 0..MAX_GSP_CLIENTS as u32 {
            assert!(rt.mark_client_mirrored(1, 0x100 + k));
        }
        assert!(!rt.mark_client_mirrored(1, 0x9999));
        assert_eq!(rt.fill()[0], TableFill::of(MAX_GSP_CLIENTS, MAX_GSP_CLIENTS, MAX_GSP_CLIENTS));
    }

    /// The FB allocation table's fill: entries now, the most since load, `MAX_GSP_FB_ALLOCS`;
    /// frees and `clear_all` keep the peak.
    #[test]
    fn fb_alloc_fill_peak_follows_live_allocations() {
        let mb = 1u64 << 20;
        let mut fb = new_fb();
        assert_eq!(fb.alloc_fill(), TableFill::of(0, 0, MAX_GSP_FB_ALLOCS));
        assert!(fb.seed_gpu(7, 0, (1u64 << 30) - 1));
        let mut bases = std::vec::Vec::new();
        for _ in 0..6 {
            bases.push(fb.alloc(7, 2 * mb, 0, FB_TAG_FOREIGN).unwrap().0);
        }
        let seeded = fb.alloc_fill();
        assert_eq!((seeded.now, seeded.peak), (seeded.peak, seeded.now));
        assert!(seeded.now >= 6);
        for b in &bases[..4] {
            assert!(fb.free(7, *b));
        }
        let f = fb.alloc_fill();
        assert_eq!((f.now, f.peak), (seeded.now - 4, seeded.peak));
        fb.clear_all();
        assert_eq!(fb.alloc_fill(), TableFill::of(0, seeded.peak as usize, MAX_GSP_FB_ALLOCS));
    }

    #[test]
    fn route_table_eight_gpu_headroom_hwm_trim_and_capacity_reuse() {
        let mut rt = new_rt();
        let client = 0xc1d0_0001u32;
        for gpu in 1u32..=8 {
            assert!(rt.mark_client_mirrored(gpu, client));
            assert!(rt.track_vaspace(GspVaSpaceMeta {
                client,
                object: (gpu << 16) | 0x90f1,
                gpu_id: gpu,
                root_phys: u64::from(gpu) << 20,
                device_handle: 0x5c00_0000 | gpu,
            }));
            for k in 0u32..160 {
                let obj = (gpu << 16) | (k + 1);
                assert!(rt.track_object(client, obj, gpu, 0x0040));
                assert!(rt.track_memory(GspMemoryMeta {
                    client,
                    object: obj,
                    gpu_id: gpu,
                    class: 0x0040,
                    is_video: k % 2 == 0,
                    gpu_cacheable: false,
                    gsp_registered: true,
                    pte_kind: 0,
                    phys_or_token: u64::from(obj) << 12,
                    bar1_offset: 0,
                    size: 0x200000,
                    p2p_owner: 0,
                    h_device: 0x5c00_0000 | gpu,
                    os02_flags: 0,
                    owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
                }));
            }
            for t in 0u32..32 {
                let tsg = (gpu << 16) | 0x4000 | (t + 1);
                assert!(rt.track_tsg(GspTsgMeta {
                    client,
                    object: tsg,
                    gpu_id: gpu,
                    parent: 0x5c00_0000 | gpu,
                    ..GspTsgMeta::EMPTY
                }));
                for c in 0u32..2 {
                    let ch = (gpu << 16) | 0x8000 | (t * 2 + c + 1);
                    assert!(rt.track_channel(GspChannelMeta {
                        client,
                        object: ch,
                        gpu_id: gpu,
                        class: 0xc56f,
                        tsg_handle: tsg,
                        vaspace_handle: (gpu << 16) | 0x90f1,
                        engine_type: 1,
                        runlist_id: 2,
                        chid: t * 2 + c,
                        flags: GspChannelMeta::FLAG_CHID_HW,
                        ..GspChannelMeta::EMPTY
                    }));
                }
            }
            for b in 0u32..64 {
                let mem = (gpu << 16) | (b + 1);
                assert!(rt.track_bar1_mapping(GspBar1Mapping {
                    client,
                    memory: mem,
                    gpu_id: gpu,
                    address: (u64::from(gpu) << 32) | (u64::from(b) << 20),
                }));
            }
        }
        assert_eq!(rt.clients_hwm, 8);
        assert_eq!(rt.vaspaces_hwm, 8);
        assert_eq!(rt.objects_hwm, 8 * 160);
        assert_eq!(rt.memories_hwm, 8 * 160);
        assert_eq!(rt.tsgs_hwm, 8 * 32);
        assert_eq!(rt.channels_hwm, 8 * 64);
        assert_eq!(rt.bar1_maps_hwm, 8 * 64);

        // T4: per-runlist RC notify finds channel + TSG peer within channels_hwm.
        let mut slots = [0u16; MAX_RC_NOTIFY_TARGETS];
        let n = rt.rc_notify_targets_per_runlist(
            8,
            Some(2),
            62,
            gsp_cuda_mem_580::RC_NOTIFIER_SCOPE_TSG,
            &mut slots,
        );
        assert_eq!(n, 2);

        // Hole reuse keeps HWM stable; GPU 8 purge trims all 7 HWMs; client purge trims to 0.
        let mid = (4u32 << 16) | 80;
        rt.remove_object(client, mid);
        assert_eq!(rt.objects_hwm, 8 * 160);
        assert!(rt.track_object(client, 0x7777_0001, 4, 0x0040));
        assert_eq!(rt.objects_hwm, 8 * 160);

        rt.purge_gpu(8);
        assert_eq!(rt.clients_hwm, 7);
        assert_eq!(rt.vaspaces_hwm, 7);
        assert_eq!(rt.objects_hwm, 7 * 160);
        assert_eq!(rt.memories_hwm, 7 * 160);
        assert_eq!(rt.tsgs_hwm, 7 * 32);
        assert_eq!(rt.channels_hwm, 7 * 64);
        assert_eq!(rt.bar1_maps_hwm, 7 * 64);

        rt.purge_client(client);
        assert_eq!(
            (
                rt.clients_hwm,
                rt.vaspaces_hwm,
                rt.objects_hwm,
                rt.memories_hwm,
                rt.tsgs_hwm,
                rt.channels_hwm,
                rt.bar1_maps_hwm,
            ),
            (0, 0, 0, 0, 0, 0, 0)
        );

        // Capacity bound: filling clients to MAX fails closed on MAX+1 and reuses freed hole.
        for i in 0..MAX_GSP_CLIENTS {
            assert!(rt.mark_client_mirrored(1, 0x1000 + i as u32));
        }
        assert!(!rt.mark_client_mirrored(1, 0x9999));
        rt.remove_client_from_gpu(1, 0x1005);
        assert!(rt.mark_client_mirrored(1, 0x9999));
        rt.clear_all();
        assert_eq!(rt.clients_hwm, 0);
    }

    /// `GspRouteTable::track_tsg` at capacity (backs warn code 3).
    /// 0 handles are refused; with MAX_GSP_TSGS TSGs tracked a new one is refused and not
    /// tracked, while a tracked one is still updated in place; a freed slot below the mark is
    /// reused by the next TSG with the mark unchanged; a freed top slot lowers the mark, and the
    /// next TSG appends there again.
    #[test]
    fn route_table_track_tsg_refuses_when_full_and_reuses_a_freed_slot() {
        let mut rt = new_rt();
        let (gpu, client, dev) = (3u32, 0xc1d0_0041u32, 0x5c00_0093u32);
        let tsg = |i: usize| 0x5c00_4000u32 + i as u32;
        let meta = |object: u32, engine_type: u32| GspTsgMeta {
            client,
            object,
            gpu_id: gpu,
            parent: dev,
            engine_type,
            ..GspTsgMeta::EMPTY
        };
        assert!(!rt.track_tsg(GspTsgMeta { client: 0, ..meta(tsg(0), 1) }));
        assert!(!rt.track_tsg(meta(0, 1)));
        assert_eq!(rt.tsgs_hwm, 0);
        for i in 0..MAX_GSP_TSGS {
            assert!(rt.track_tsg(meta(tsg(i), 1)), "{i}");
        }
        assert_eq!(rt.tsgs_hwm, MAX_GSP_TSGS);
        let extra = tsg(MAX_GSP_TSGS);
        assert!(!rt.track_tsg(meta(extra, 1)), "full");
        assert_eq!(rt.lookup_tsg(client, extra), None);
        assert!(rt.track_tsg(meta(tsg(7), 2)), "an update needs no free slot");
        assert_eq!(rt.lookup_tsg(client, tsg(7)).map(|t| t.engine_type), Some(2));

        rt.remove_object(client, tsg(5));
        assert_eq!(rt.lookup_tsg(client, tsg(5)), None);
        assert_eq!(rt.tsgs_hwm, MAX_GSP_TSGS);
        assert!(rt.track_tsg(meta(extra, 1)));
        assert_eq!(rt.tsgs[5].object, extra, "the freed slot is reused");
        assert_eq!(rt.tsgs_hwm, MAX_GSP_TSGS);
        assert_eq!(rt.lookup_tsg(client, extra), Some(meta(extra, 1)));
        assert!(!rt.track_tsg(meta(tsg(5), 1)), "full again");

        rt.remove_object(client, tsg(MAX_GSP_TSGS - 1));
        assert_eq!(rt.tsgs_hwm, MAX_GSP_TSGS - 1);
        assert!(rt.track_tsg(meta(tsg(5), 1)));
        assert_eq!(rt.tsgs_hwm, MAX_GSP_TSGS);
        assert_eq!(rt.tsgs[MAX_GSP_TSGS - 1].object, tsg(5));
        assert!(!rt.track_tsg(meta(tsg(MAX_GSP_TSGS - 1), 1)), "full at the top too");
    }

    #[test]
    fn fb_tier_aligns_for_gates_scrub_tiers_and_covers_t5_t6_grid() {
        const KIB: u64 = 1u64 << 10;
        const MIB: u64 = 1u64 << 20;

        // T2/T7: scrub_tiers == false is byte-identical to standard 3-tier tier_aligns.
        for &sz in &[4 * KIB, 2 * MIB, 256 * MIB, 384 * MIB, 512 * MIB, 600 * MIB, 640 * MIB] {
            for &align in &[4 * KIB, 64 * KIB, 2 * MIB, 4 * MIB, 128 * MIB, 256 * MIB, 512 * MIB] {
                let (b, bn) = GspFbAllocator::tier_aligns(sz, align);
                let (f, fn_) = GspFbAllocator::tier_aligns_for(sz, align, false);
                assert_eq!((&f[..fn_], fn_), (&b[..bn], bn));
            }
        }

        // T5 + T6 exact assertions for scrub_tiers == true (>BAR1 regions).
        assert_eq!(GspFbAllocator::tier_aligns_for(512 * MIB, 256 * MIB, true), ([512 * MIB, 256 * MIB, 0, 0, 0], 2));
        assert_eq!(GspFbAllocator::tier_aligns_for(512 * MIB, 4 * MIB, true), ([512 * MIB, 256 * MIB, 128 * MIB, 4 * MIB, 0], 4));
        assert_eq!(GspFbAllocator::tier_aligns_for(600 * MIB, 4 * MIB, true), ([512 * MIB, 4 * MIB, 0, 0, 0], 2));
        assert_eq!(GspFbAllocator::tier_aligns_for(640 * MIB, 2 * MIB, true), ([512 * MIB, 128 * MIB, 2 * MIB, 0, 0], 3));
        assert_eq!(GspFbAllocator::tier_aligns_for(384 * MIB, 2 * MIB, true), ([128 * MIB, 2 * MIB, 0, 0, 0], 2));
        assert_eq!(GspFbAllocator::tier_aligns_for(256 * MIB, 4 * MIB, true), ([256 * MIB, 128 * MIB, 4 * MIB, 0, 0], 3));
        assert_eq!(GspFbAllocator::tier_aligns_for(256 * MIB, 2 * MIB, true), ([256 * MIB, 128 * MIB, 2 * MIB, 0, 0], 3));
        assert_eq!(GspFbAllocator::tier_aligns_for(256 * MIB, 64 * KIB, true), ([256 * MIB, 128 * MIB, 2 * MIB, 64 * KIB, 0], 4));
        assert_eq!(GspFbAllocator::tier_aligns_for(512 * MIB, 4 * KIB, true), ([512 * MIB, 256 * MIB, 128 * MIB, 2 * MIB, 64 * KIB], 5));

        // T5 grid property: every tier is a power of two, >= min_req, strictly decreasing,
        // and the weakest tier <= min_req.max(64 KiB) (or min_req.max(4 KiB) for < 2 MiB).
        let sizes = [
            4 * KIB, 64 * KIB, 2 * MIB, 16 * MIB, 128 * MIB, 256 * MIB, 300 * MIB,
            384 * MIB, 512 * MIB, 600 * MIB, 640 * MIB, 768 * MIB, 1024 * MIB,
        ];
        let aligns = [
            4 * KIB, 64 * KIB, 128 * KIB, 2 * MIB, 4 * MIB, 64 * MIB, 128 * MIB, 256 * MIB, 512 * MIB, 1024 * MIB,
        ];
        for &sz in &sizes {
            for &min_req in &aligns {
                for scrub_tiers in [false, true] {
                    let (tiers, n) = GspFbAllocator::tier_aligns_for(sz, min_req, scrub_tiers);
                    assert!(n >= 1 && n <= 5, "sz={sz} min_req={min_req} scrub={scrub_tiers}");
                    for i in 0..n {
                        assert!(tiers[i].is_power_of_two(), "not pow2: {:?}", &tiers[..n]);
                        assert!(tiers[i] >= min_req, "below min_req={min_req}: {:?}", &tiers[..n]);
                        if i > 0 {
                            assert!(tiers[i - 1] > tiers[i], "not strictly decreasing: {:?}", &tiers[..n]);
                        }
                    }
                    if scrub_tiers && sz >= 256 * MIB {
                        let expected_floor = if min_req <= 64 * KIB {
                            64 * KIB
                        } else {
                            min_req.max(2 * MIB)
                        };
                        assert!(tiers[n - 1] <= expected_floor, "missing fallback sz={sz} min_req={min_req}: {:?}", &tiers[..n]);
                    }
                }
            }
        }
    }

    #[test]
    fn fb_full_bar1_placement_is_byte_identical_with_bar1_limit_and_ow1_top_down() {
        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;
        const OWNER: u64 = 0x1810;

        // Test both 12 GiB FB (< 64 GiB BAR1) and 95 GiB FB (< 128 GiB BAR1):
        // setting bar1_limit >= region.end MUST produce 100% byte-identical placements and
        // touched_end across 256M/384M/512M/640M user allocs AND ow1 KernelSelfZeroingTopDown.
        for (gpu, region_end, bar1_lim) in [
            (0x0000_0181u32, 0x2_ef80_0000u64, 64 * GIB),
            (0x0000_0054u32, 0x17_d080_0000u64, 128 * GIB),
        ] {
            let mut fb_rc = new_fb();
            let mut fb_new = new_fb();
            assert!(fb_rc.seed_gpu(gpu, 0x1000_0000, region_end - 1));
            assert!(fb_new.seed_gpu(gpu, 0x1000_0000, region_end - 1));
            assert!(fb_new.set_bar1_limit(gpu, bar1_lim));

            // 1. KernelSelfZeroingTopDown lands at exact region top in both.
            let (k_rc, _) = fb_v2_ready(fb_rc.alloc_v2(gpu, 16 * MIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
            let (k_new, _) = fb_v2_ready(fb_new.alloc_v2(gpu, 16 * MIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroingTopDown));
            assert_eq!(k_rc, k_new);
            assert!(k_new + 16 * MIB == (region_end & !(2 * MIB - 1)));

            // 2. Context pools + 256M/384M/512M/640M CUDA 2 MiB-aligned + default-aligned allocs.
            let seq = [
                (16 * MIB, 2 * MIB, UserBar1Placement::PreferBar1),
                (256 * MIB, 2 * MIB, UserBar1Placement::GpuOnly),
                (384 * MIB, 2 * MIB, UserBar1Placement::GpuOnly),
                (512 * MIB, 2 * MIB, UserBar1Placement::GpuOnly),
                (640 * MIB, 2 * MIB, UserBar1Placement::GpuOnly),
                (256 * MIB, 0, UserBar1Placement::GpuOnly),
                (64 * 1024, 0, UserBar1Placement::HardBar1),
            ];
            for &(sz, align, pl) in &seq {
                let (b_rc, _) = fb_v2_ready(fb_rc.alloc_v2(gpu, sz, align, OWNER, FbAllocClass::User));
                let (b_new, _) = fb_v2_ready(fb_new.alloc_v2_user(gpu, sz, align, OWNER, pl));
                assert_eq!(b_rc, b_new, "full-BAR1 placement drifted for gpu={gpu:#x} sz={sz} align={align}");
            }
            assert_eq!(fb_rc.touched_end(gpu), fb_new.touched_end(gpu));
            fb_v2_check(&fb_new, gpu);
        }
    }

    #[test]
    fn fb_classify_0x2b_and_0x40_bar1_placement_agree_on_mapping_rules() {
        const KIB: u64 = 1u64 << 10;
        const MIB: u64 = 1u64 << 20;
        const NO_MAP_0X40: u32 = 1u32 << 30;
        const NEVER_MAP_0X40: u32 = 2u32 << 30;

        // T3: 0x2b keeps MAP_NOT_REQUIRED rule (default 0 -> PreferBar1, MAP_NOT_REQUIRED -> GpuOnly).
        assert_eq!(classify_0x2b_bar1_placement(4 * KIB, NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::HardBar1);
        assert_eq!(classify_0x2b_bar1_placement(64 * KIB, NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::HardBar1);
        assert_eq!(classify_0x2b_bar1_placement(32 * MIB, NVOS32_ALLOC_FLAGS_KERNEL_MAPPING_MAP | NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::HardBar1);
        assert_eq!(classify_0x2b_bar1_placement(2 * MIB, NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::PreferBar1);
        assert_eq!(classify_0x2b_bar1_placement(16 * MIB, NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::PreferBar1);
        assert_eq!(classify_0x2b_bar1_placement(64 * MIB, 0), UserBar1Placement::PreferBar1);
        assert_eq!(classify_0x2b_bar1_placement(64 * MIB, NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED), UserBar1Placement::GpuOnly);

        // 0x40 agrees: DEFAULT (0) -> PreferBar1, NO_MAP (1) / NEVER_MAP (2) > 16 MiB -> GpuOnly.
        assert_eq!(classify_0x40_bar1_placement(64 * KIB, NEVER_MAP_0X40), UserBar1Placement::HardBar1);
        assert_eq!(classify_0x40_bar1_placement(16 * MIB, NO_MAP_0X40), UserBar1Placement::PreferBar1);
        assert_eq!(classify_0x40_bar1_placement(64 * MIB, 0), UserBar1Placement::PreferBar1);
        assert_eq!(classify_0x40_bar1_placement(64 * MIB, NO_MAP_0X40), UserBar1Placement::GpuOnly);
        assert_eq!(classify_0x40_bar1_placement(64 * MIB, NEVER_MAP_0X40), UserBar1Placement::GpuOnly);
    }

    #[test]
    fn fb_80g_over_bar1_saturation_and_318_of_318_residue_self_with_2m_align() {
        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;
        const KIB: u64 = 1u64 << 10;
        const GPU: u32 = 0x0000_c100;
        const BAR1_64G: u64 = 64 * GIB;
        const OWNER: u64 = 0x5802;
        const FLAGS_0X2B_NO_MAP_ALIGN_FORCE: u32 = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | 0x100;

        let mut fb = new_fb();
        assert!(fb.seed_gpu(GPU, 0x1420_0000, 0x13_f160_0000 - 1));
        assert!(fb.set_bar1_limit(GPU, BAR1_64G));

        // Kernel BAR1-bounded pools land strictly < 64 GiB (T4 >BAR1 path).
        let (pt, _) = fb_v2_ready(fb.alloc_v2_below(GPU, 16 * MIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing, BAR1_64G));
        let (chan, _) = fb_v2_ready(fb.alloc_v2_below(GPU, 8 * MIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing, BAR1_64G));
        assert!(pt + 16 * MIB <= BAR1_64G && chan + 8 * MIB <= BAR1_64G);

        // ~436 MiB context/driver PreferBar1 pools land < 64 GiB.
        let mut ctx_total = 0u64;
        while ctx_total < 436 * MIB {
            let take = (436 * MIB - ctx_total).min(16 * MIB);
            let (b, _) = fb_v2_ready(fb.alloc_v2_user(
                GPU,
                take,
                2 * MIB,
                OWNER,
                classify_0x2b_bar1_placement(take, FLAGS_0X2B_NO_MAP_ALIGN_FORCE),
            ));
            assert!(b + take <= BAR1_64G);
            ctx_total += take;
        }

        // Fill 314 x 256 MiB (0x2b MAP_NOT_REQUIRED + ALIGNMENT_FORCE 2 MiB -> GpuOnly top-down)
        // plus 4 x 2 MiB tail.
        let p_big = classify_0x2b_bar1_placement(256 * MIB, FLAGS_0X2B_NO_MAP_ALIGN_FORCE);
        let p_tail = classify_0x2b_bar1_placement(2 * MIB, FLAGS_0X2B_NO_MAP_ALIGN_FORCE);
        assert_eq!(p_big, UserBar1Placement::GpuOnly);
        assert_eq!(p_tail, UserBar1Placement::PreferBar1);

        let mut big_bases = [0u64; 314];
        for (i, slot) in big_bases.iter_mut().enumerate() {
            let (base, _) = fb_v2_ready(fb.alloc_v2_user(GPU, 256 * MIB, 2 * MIB, OWNER, p_big));
            assert_eq!(base % (256 * MIB), 0, "fill piece {i} must snap to 256 MiB on >BAR1");
            *slot = base;
        }
        assert!(big_bases[0] >= BAR1_64G, "first GpuOnly alloc must pack top-down >= 64 GiB");
        let mut tail_bases = [0u64; 4];
        for slot in &mut tail_bases {
            let (base, _) = fb_v2_ready(fb.alloc_v2_user(GPU, 2 * MIB, 2 * MIB, OWNER, p_tail));
            assert!(base + 2 * MIB <= BAR1_64G);
            *slot = base;
        }

        // HardBar1 USERD still succeeds strictly < 64 GiB even near full saturation.
        let (userd, _) = fb_v2_ready(fb.alloc_v2_user(GPU, 4 * KIB, 0, OWNER, UserBar1Placement::HardBar1));
        assert!(userd + 4 * KIB <= BAR1_64G);
        assert!(fb.free(GPU, userd));

        for &b in &big_bases {
            assert!(fb.free(GPU, b));
        }
        for &b in &tail_bases {
            assert!(fb.free(GPU, b));
        }
        fb_v2_check(&fb, GPU);

        // Realloc all 314 x 256 MiB while 8 heterogeneous 128 MiB CE lanes complete out of order.
        let mut ticket = 1u64;
        let mut out = [(0u64, 0u64); 8];
        for idx in 0..314usize {
            if idx % 2 == 0 {
                let _ = fb.complete_scrubs(GPU, |_, _| FbScrubFate::Clean);
                let wave = ticket;
                ticket += 1;
                for lane in 0u8..8 {
                    let _ = fb.claim_for_scrub(GPU, lane, wave, 128 * MIB, 8, &mut out);
                }
                let _ = fb.complete_scrubs(GPU, |l, t| {
                    if t == wave && matches!(l, 1 | 2 | 6 | 7) {
                        FbScrubFate::Clean
                    } else {
                        FbScrubFate::Pending
                    }
                });
            }
            match fb.alloc_v2_user(GPU, 256 * MIB, 2 * MIB, OWNER, p_big) {
                FbPick::Ready { .. } => {}
                FbPick::NoFit { scrub_inflight: true } => {
                    let _ = fb.complete_scrubs(GPU, |_, _| FbScrubFate::Clean);
                    let _ = fb_v2_ready(fb.alloc_v2_user(GPU, 256 * MIB, 2 * MIB, OWNER, p_big));
                }
                FbPick::NoFit { scrub_inflight: false } => {
                    panic!("80G >BAR1 residue-self realloc short at piece {idx} of 314");
                }
            }
        }
        let _ = fb.complete_scrubs(GPU, |_, _| FbScrubFate::Clean);
        for _ in 0..4 {
            let (b, _) = fb_v2_ready(fb.alloc_v2_user(GPU, 2 * MIB, 2 * MIB, OWNER, p_tail));
            assert!(b + 2 * MIB <= BAR1_64G);
        }
        fb_v2_check(&fb, GPU);
    }

    #[test]
    fn fb_alloc_v2_below_never_spills_above_max_end() {
        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;
        const GPU: u32 = 0x0000_2201;
        const BAR1_64G: u64 = 64 * GIB;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(GPU, 0, 80 * GIB - 1));
        assert!(fb.set_bar1_limit(GPU, BAR1_64G));

        let mut taken = 0u64;
        loop {
            match fb.alloc_v2_below(GPU, 1 * GIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing, BAR1_64G) {
                FbPick::Ready { base, size, .. } => {
                    assert!(base + size <= BAR1_64G);
                    taken += size;
                }
                FbPick::NoFit { .. } => break,
            }
        }
        assert_eq!(taken, 63 * GIB);
        assert_eq!(
            fb.alloc_v2_below(GPU, 1 * GIB, 2 * MIB, FB_TAG_FOREIGN, FbAllocClass::KernelSelfZeroing, BAR1_64G),
            FbPick::NoFit { scrub_inflight: false }
        );
        let (hi, _) = fb_v2_ready(fb.alloc_v2(GPU, 8 * GIB, 0, 0x2002, FbAllocClass::User));
        assert!(hi >= BAR1_64G);
        fb_v2_check(&fb, GPU);
    }


    #[test]
    fn bar1_p2p_placement_caps_promotion_at_64m_and_keeps_1g_reserve_on_80g_card() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const FLAGS_0X2B_NO_MAP: u32 = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED;
        const FLAGS_0X40_NO_MAP: u32 = 1u32 << 30;
        assert_eq!(
            classify_0x2b_bar1_placement_for_p2p(32 * MIB, FLAGS_0X2B_NO_MAP, false),
            UserBar1Placement::GpuOnly
        );
        assert_eq!(
            classify_0x40_bar1_placement_for_p2p(32 * MIB, FLAGS_0X40_NO_MAP, false),
            UserBar1Placement::GpuOnly
        );
        assert_eq!(
            classify_0x2b_bar1_placement_for_p2p(32 * MIB, FLAGS_0X2B_NO_MAP, true),
            UserBar1Placement::PreferBar1Reserve
        );
        assert_eq!(
            classify_0x2b_bar1_placement_for_p2p(64 * MIB, FLAGS_0X2B_NO_MAP, true),
            UserBar1Placement::PreferBar1Reserve
        );
        assert_eq!(
            classify_0x2b_bar1_placement_for_p2p(128 * MIB, FLAGS_0X2B_NO_MAP, true),
            UserBar1Placement::GpuOnly
        );
        assert_eq!(
            classify_0x40_bar1_placement_for_p2p(32 * MIB, FLAGS_0X40_NO_MAP, true),
            UserBar1Placement::PreferBar1Reserve
        );
        assert_eq!(
            classify_0x40_bar1_placement_for_p2p(256 * MIB, FLAGS_0X40_NO_MAP, true),
            UserBar1Placement::GpuOnly
        );

        // Scenario (a): 45 GiB weights + 30 GiB KV (>64 MiB chunks) + late 4 MiB FlashInfer
        // workspace on an 80 GiB GPU with 64 GiB BAR1 -> late 4 MiB lands < 64 GiB!
        let mut fb = new_fb();
        assert!(fb.seed_gpu(1, 0, (80 * GIB) - 1));
        assert!(fb.set_bar1_limit(1, 64 * GIB));
        for _ in 0..75 {
            let p = classify_0x2b_bar1_placement_for_p2p(GIB, FLAGS_0X2B_NO_MAP, true);
            assert_eq!(p, UserBar1Placement::GpuOnly);
            let FbPick::Ready { .. } = fb.alloc_v2_user(1, GIB, 2 * MIB, 0x100, p) else {
                panic!("1 GiB slab should fit");
            };
        }
        let p_ws = classify_0x2b_bar1_placement_for_p2p(4 * MIB, FLAGS_0X2B_NO_MAP, true);
        assert_eq!(p_ws, UserBar1Placement::PreferBar1);
        let FbPick::Ready { base: ws_base, size: ws_sz, .. } =
            fb.alloc_v2_user(1, 4 * MIB, 2 * MIB, 0x100, p_ws)
        else {
            panic!("late 4 MiB IPC workspace should fit");
        };
        assert!(ws_base + ws_sz <= 64 * GIB, "late 4 MiB workspace must land < 64 GiB");

        // Scenario (b): 75 GiB fill (using 64 MiB promoted chunks + spill) preserves >= 1 GiB
        // reserve below 64 GiB; a late 128 MiB IPC buffer (>64 MiB cap) lands >= 64 GiB top-down!
        let mut fb2 = new_fb();
        assert!(fb2.seed_gpu(1, 0, (80 * GIB) - 1));
        assert!(fb2.set_bar1_limit(1, 64 * GIB));
        let mut spilled_above = 0usize;
        for _ in 0..(63 * 16 + 32) {
            // 63 GiB + 2 GiB in 64 MiB chunks -> first ~63 GiB land below BAR1 leaving 1 GiB reserve,
            // remaining chunks spill >= 64 GiB!
            let p = classify_0x2b_bar1_placement_for_p2p(64 * MIB, FLAGS_0X2B_NO_MAP, true);
            assert_eq!(p, UserBar1Placement::PreferBar1Reserve);
            let FbPick::Ready { base, .. } = fb2.alloc_v2_user(1, 64 * MIB, 2 * MIB, 0x100, p) else {
                panic!("64 MiB chunk should fit");
            };
            if base >= 64 * GIB {
                spilled_above += 1;
            }
        }
        assert!(spilled_above >= 32, "promoted chunks must spill once 1 GiB BAR1 reserve is hit");
        let slot = fb2.find_region_slot(1).unwrap();
        assert!(
            fb2.free_bytes_below(slot, 64 * GIB) >= GIB,
            "1 GiB BAR1 reserve floor must stay free below 64 GiB"
        );
        // Late 128 MiB buffer (>64 MiB cap) packs top-down >= 64 GiB even while 1 GiB reserve is free!
        let p_128 = classify_0x2b_bar1_placement_for_p2p(128 * MIB, FLAGS_0X2B_NO_MAP, true);
        assert_eq!(p_128, UserBar1Placement::GpuOnly);
        let FbPick::Ready { base: b128, .. } =
            fb2.alloc_v2_user(1, 128 * MIB, 2 * MIB, 0x100, p_128)
        else {
            panic!("128 MiB buffer should fit >= 64 GiB");
        };
        assert!(b128 >= 64 * GIB, "128 MiB buffer should pack top-down >= 64 GiB");
        // Late 4 MiB FlashInfer workspace still consumes the 1 GiB BAR1 reserve < 64 GiB!
        let FbPick::Ready { base: b4, size: s4, .. } =
            fb2.alloc_v2_user(1, 4 * MIB, 2 * MIB, 0x100, UserBar1Placement::PreferBar1)
        else {
            panic!("late 4 MiB workspace should fit inside 1 GiB BAR1 reserve");
        };
        assert!(b4 + s4 <= 64 * GIB);
    }

    #[test]
    fn f9_peer_quarantine_survives_purge_and_reseed_until_accessor_all_pdb_flush() {
        const MIB: u64 = 1 << 20;
        let mut fb = new_fb();
        assert!(fb.seed_gpu(1, 0, (64 * MIB) - 1));
        let (off, sz, _) = fb.alloc(1, 2 * MIB, 2 * MIB, 0x100).unwrap();
        assert_eq!(off, 2 * MIB);
        fb.record_peer_quarantine(2, 1, off, sz);
        // Owner GPU ends session and reseeds from scratch.
        fb.purge_gpu(1);
        assert!(fb.seed_gpu(1, 0, (64 * MIB) - 1));
        assert_eq!(fb.free_tag_at(1, off), Some(FB_TAG_PEER_QUARANTINE));
        // forget_session_tags must NOT drop FB_TAG_PEER_QUARANTINE.
        let _ = fb.forget_session_tags(1);
        assert_eq!(fb.free_tag_at(1, off), Some(FB_TAG_PEER_QUARANTINE));
        // Exhaustive allocations on the new owner session must NEVER hand out [off, off + sz).
        let mut bases = std::vec::Vec::new();
        while let Some((b, s, _)) = fb.alloc(1, 2 * MIB, 2 * MIB, 0x200) {
            assert!(b + s <= off || b >= off + sz, "quarantined range {off:#x} handed out!");
            bases.push(b);
        }
        assert!(!bases.is_empty());
        // Accessor GPU 2 completes ALL_PDB invalidate -> quarantine clears to FB_TAG_FOREIGN.
        assert_eq!(fb.clear_peer_quarantine_for_accessor(2), 1);
        assert_eq!(fb.free_tag_at(1, off), Some(FB_TAG_FOREIGN));
        let (reclaimed, _, _) = fb.alloc(1, 2 * MIB, 2 * MIB, 0x200).unwrap();
        assert_eq!(reclaimed, off);
    }

    #[test]
    fn f2_track_object_refuses_different_class_overwrite() {
        let mut routes = new_rt();
        assert!(routes.track_object(0x100, 0x200, 1, 0x40));
        assert!(routes.track_object(0x100, 0x200, 1, 0x40)); // same class idempotent
        assert!(!routes.track_object(0x100, 0x200, 1, 0xc56f)); // different class refused!
        assert_eq!(routes.lookup_object(0x100, 0x200), Some((1, 0x40)));
    }

    #[test]
    fn vidmem_pin_entries_stay_separate_from_primary_vidmem_lifecycle() {
        let mut rt = new_rt();
        let gpu = 0x8100;
        let fb = 0x4000_0000;
        let primary = GspMemoryMeta {
            client: 0xc1,
            object: 0x10,
            gpu_id: gpu,
            class: 0x0040,
            is_video: true,
            gpu_cacheable: true,
            gsp_registered: true,
            pte_kind: 6,
            phys_or_token: fb,
            bar1_offset: fb,
            size: 2 << 20,
            p2p_owner: 0,
            h_device: 0xd1,
            os02_flags: 0,
            owns_os_ref: false,
            owns_vram_pin: false,
            read_only: false,
            is_vmm_import: false,
        };
        let mut imported = primary;
        imported.client = 0xc2;
        imported.object = 0x20;
        imported.gsp_registered = false;
        imported.owns_vram_pin = true;

        assert!(rt.track_memory(primary));
        assert!(rt.track_memory(imported));
        assert!(rt.has_vidmem_at(gpu, fb));
        assert!(rt.has_non_pin_vidmem_at(gpu, fb));

        let mut fb_out = [(0u32, 0u64, 0u64); 8];
        let mut pin_out = [(0u32, 0u64); 8];
        assert_eq!(rt.collect_client_vidmem(0xc1, &mut fb_out), 1);
        assert_eq!(rt.collect_client_vram_pins(0xc1, &mut pin_out), 0);
        assert_eq!(rt.collect_client_vidmem(0xc2, &mut fb_out), 0);
        assert_eq!(rt.collect_client_vram_pins(0xc2, &mut pin_out), 1);
        assert_eq!(pin_out[0], (gpu, fb));

        rt.remove_object(0xc1, 0x10);
        assert!(rt.has_vidmem_at(gpu, fb));
        assert!(!rt.has_non_pin_vidmem_at(gpu, fb));
    }
}
