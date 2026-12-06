//! CPU-RM fast-path state and MIT stock-580 encoders for per-channel RM controls:
//! - `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` (`0xc36f_0108`) via CPU-assigned
//!   hardware `ChID` (`NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED`, `kernel_channel.c:2837-2846`)
//!   and bare-metal GA100/GH100/AD10x doorbell encoding (`kernel_fifo_ga100.c:178-236`).
//! - `NV906F_CTRL_GET_CLASS_ENGINEID` (`0x906f_0101`) via tracked channel descendant
//!   `(hClient, hChannel, hObject) -> (classID, engineID)` (`kernel_channel.c:2967-3040`,
//!   `kernel_channel_gm107.c:51-90`, `kernel_ce_context.c:100-182`).
//!
//! Designed for heap allocation via `nv_rs_clock_store_alloc` (`kvzalloc`): zero `.bss`
//! or `.rodata` footprint, all-zero valid initial state, and strict ownership validation
//! with automatic fallback to GSP-RM for any unrecognized class, engine, or architecture.

use crate::rmapi::gsp_route::{raise_peak, TableFill};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN` (`ctrlc36f.h:79`).
pub const CMD_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;
/// `NVC36F_CTRL_CMD_INTERNAL_GPFIFO_GET_WORK_SUBMIT_TOKEN` (`ctrlc36f.h:152`).
pub const CMD_INTERNAL_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0301;
/// `NV906F_CTRL_GET_CLASS_ENGINEID` (`ctrl906f.h:94`).
pub const CMD_GET_CLASS_ENGINEID: u32 = 0x906f_0101;

/// `NVOS04_FLAGS_CHANNEL_USERD_INDEX_*` bitmask (`alloc_channel.h:184-205`, bits 21:8).
pub const NVOS04_FLAGS_USERD_INDEX_MASK: u32 = 0x003f_ff00;
/// `NVOS04_FLAGS_CHANNEL_USERD_INDEX_FIXED` (bit 11).
pub const NVOS04_FLAGS_CHANNEL_USERD_INDEX_FIXED_BIT: u32 = 1 << 11;
/// `NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED` (bit 21).
pub const NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_BIT: u32 = 1 << 21;

/// `NV2080_ENGINE_TYPE_GR0` (`cl2080_notification.h:282-283`).
pub const NV2080_ENGINE_TYPE_GR0: u32 = 0x0000_0001;
/// `NV2080_ENGINE_TYPE_COPY0..COPY9` (`cl2080_notification.h:291-300`).
pub const NV2080_ENGINE_TYPE_COPY0: u32 = 0x0000_0009;
pub const NV2080_ENGINE_TYPE_COPY9: u32 = 0x0000_0012;
/// `NV2080_ENGINE_TYPE_COPY10..COPY19` (`cl2080_notification.h:340-349`).
pub const NV2080_ENGINE_TYPE_COPY10: u32 = 0x0000_0034;
pub const NV2080_ENGINE_TYPE_COPY19: u32 = 0x0000_003d;

/// Maximum concurrent GPUs tracked in `CpuRmFastCtrlState`.
pub const MAX_FAST_GPUS: usize = 8;
/// Maximum CPU-assigned hardware `ChID`s per GPU (2048 fits all GA10x/AD10x/GH100 GPUs;
/// `ChID 0` is permanently skipped because GSP-RM reserves channel 0 internally).
pub const MAX_CPU_CHIDS: usize = 2048;
const CHID_BITMAP_WORDS: usize = MAX_CPU_CHIDS / 64;
/// Maximum concurrent GSP channels tracked for fast-path workSubmitToken resolution.
pub const MAX_FAST_CHANNELS: usize = 2048;
/// Maximum concurrent dynamically-bound TSG engine bindings.
pub const MAX_FAST_TSGS: usize = 1024;
/// Maximum concurrent channel descendant engine objects (`0xc6c0`, `0xc6b5`, `0xc697`, etc.).
pub const MAX_FAST_DESCENDANTS: usize = 4096;

const CH_FLAG_CHID_AUTH: u8 = 1 << 0;
const CH_FLAG_CHID_CPU_OWNED: u8 = 1 << 1;
const CH_FLAG_RUNLIST_AUTH: u8 = 1 << 2;
const CH_FLAG_CHID_MIRRORED: u8 = 1 << 3;

/// Returns `true` when `boot0` (`NV_PMC_BOOT_0`) belongs to an architecture where bare-metal
/// stock 580 uses a single global CHID space (`bUsePerRunlistChram == NV_FALSE`,
/// `g_kernel_fifo_nvoc.c:226-236`) and `kfifoGenerateWorkSubmitTokenHal_GA100`
/// (`g_kernel_fifo_nvoc.c:649-652`): Ampere (`0x17`), Hopper (`0x18`), and Ada (`0x19`).
///
/// Turing (`0x16`) and Blackwell (`0x1a`/`0x1b`, per-runlist CHRAM + `RUNLIST_DOORBELL_ENABLE`)
/// return `false` and fall back to GSP-RM.
/// `NV_VIRTUAL_FUNCTION_DOORBELL_RUNLIST_DOORBELL_ENABLE` (bit 30, stock 580
/// `published/blackwell/gb202/dev_vm.h:30-32`, `kernel_fifo_gb202.c:76`).
pub const GB202_WORK_SUBMIT_TOKEN_RUNLIST_DOORBELL_ENABLE: u32 = 1 << 30;

#[inline]
const fn decode_arch_6bit(boot0: u32, boot42: u32) -> u32 {
    if boot42 != 0 && boot42 != u32::MAX {
        (boot42 >> 24) & 0x3f
    } else {
        ((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)
    }
}

/// Returns `true` when `(boot0, boot42)` belongs to an architecture with a global CHID space
/// (Ampere `0x17`, Hopper `0x18`, Ada `0x19`). Prefers `PMC_BOOT_42` when valid.
#[inline]
pub const fn supports_ga100_doorbell_fast_path_for_boot(boot0: u32, boot42: u32) -> bool {
    matches!(decode_arch_6bit(boot0, boot42), 0x17 | 0x18 | 0x19)
}

#[inline]
pub const fn supports_ga100_doorbell_fast_path(boot0: u32) -> bool {
    supports_ga100_doorbell_fast_path_for_boot(boot0, 0)
}

/// Returns `true` when `(boot0, boot42)` uses GB202 bit-30 `RUNLIST_DOORBELL_ENABLE`
/// in `workSubmitToken` (`Blackwell2` `0x1b` and `Rubin` `0x1c`).
#[inline]
pub const fn uses_gb202_work_submit_token_for_boot(boot0: u32, boot42: u32) -> bool {
    matches!(decode_arch_6bit(boot0, boot42), 0x1b | 0x1c)
}

/// Returns `true` when `boot0` (`NV_PMC_BOOT_0`) uses GB202 bit-30 `RUNLIST_DOORBELL_ENABLE`
/// in `workSubmitToken` (`Blackwell2` `0x1b` and `Rubin` `0x1c`).
#[inline]
pub const fn uses_gb202_work_submit_token(boot0: u32) -> bool {
    uses_gb202_work_submit_token_for_boot(boot0, 0)
}

/// Returns `true` if caller `NV_CHANNEL_ALLOC_PARAMS::flags` already requests a fixed
/// USERD index or fixed USERD page (`alloc_channel.h:186, 203`).
#[inline]
pub const fn has_caller_fixed_chid_flags(flags: u32) -> bool {
    (flags & (NVOS04_FLAGS_CHANNEL_USERD_INDEX_FIXED_BIT
        | NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_BIT))
        != 0
}

/// Stamps CPU-chosen hardware `ChID` into `NV_CHANNEL_ALLOC_PARAMS::flags`, matching
/// stock 580 `_kchannelSendChannelAllocRpc` (`kernel_channel.c:2837-2846`):
/// - `CHANNEL_USERD_INDEX_FIXED = FALSE` (bit 11 = 0)
/// - `CHANNEL_USERD_INDEX_PAGE_FIXED = TRUE` (bit 21 = 1)
/// - `CHANNEL_USERD_INDEX_VALUE = chid % 8` (bits 10:8)
/// - `CHANNEL_USERD_INDEX_PAGE_VALUE = chid / 8` (bits 20:12)
#[inline]
pub const fn stamp_fixed_chid_flags(orig_flags: u32, chid: u32) -> u32 {
    let idx = chid & 0x7;
    let page = (chid >> 3) & 0x1ff;
    (orig_flags & !NVOS04_FLAGS_USERD_INDEX_MASK)
        | NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_BIT
        | (page << 12)
        | (idx << 8)
}

/// Encodes bare-metal GA100/AD10x/GH100 `workSubmitToken` (`kernel_fifo_ga100.c:226-227`,
/// `ampere/ga100/dev_ctrl.h:26-27`: `RUNLIST_ID` 22:16, `VECTOR` 11:0).
#[inline]
pub const fn encode_ga100_work_submit_token(runlist_id: u32, chid: u32) -> u32 {
    ((runlist_id & 0x7f) << 16) | (chid & 0xfff)
}

/// Encodes bare-metal GB202 `workSubmitToken` (`kernel_fifo_gb202.c:50-85`,
/// `published/blackwell/gb202/dev_vm.h:27-32`): sets bit 30 (`RUNLIST_DOORBELL_ENABLE`),
/// `RUNLIST_ID` 22:16, and `VECTOR` (`chid`) 11:0.
#[inline]
pub const fn encode_gb202_work_submit_token(runlist_id: u32, chid: u32) -> u32 {
    GB202_WORK_SUBMIT_TOKEN_RUNLIST_DOORBELL_ENABLE | ((runlist_id & 0x7f) << 16) | (chid & 0xfff)
}

/// Encodes `workSubmitToken` matching `(boot0, boot42)` (prefers `boot42` when valid).
#[inline]
pub const fn encode_work_submit_token_for_boot(
    boot0: u32,
    boot42: u32,
    runlist_id: u32,
    chid: u32,
) -> u32 {
    if uses_gb202_work_submit_token_for_boot(boot0, boot42) {
        encode_gb202_work_submit_token(runlist_id, chid)
    } else {
        encode_ga100_work_submit_token(runlist_id, chid)
    }
}

/// Encodes `workSubmitToken` matching `boot0` (bit 30 set on GB202 `0x1b`, clear on GA100/GB100).
#[inline]
pub const fn encode_work_submit_token_for_boot0(boot0: u32, runlist_id: u32, chid: u32) -> u32 {
    encode_work_submit_token_for_boot(boot0, 0, runlist_id, chid)
}

/// Decodes bare-metal GA100/AD10x/GH100/GB202 `workSubmitToken` into `(runlist_id, chid)`.
/// Preserves compatibility when bit 30 (`RUNLIST_DOORBELL_ENABLE`) is set on GB202.
#[inline]
pub const fn decode_ga100_work_submit_token(token: u32) -> (u32, u32) {
    ((token >> 16) & 0x7f, token & 0xfff)
}

/// `NV_ERR_TIMEOUT` (`nvstatuscodes.h`): also what an RPC to GSP-RM returns when its reply
/// never came, in which case GSP-RM may still execute the request.
pub const NV_ERR_TIMEOUT: u32 = 0x65;

/// One `GSP_RM_ALLOC` attempt of a GPFIFO channel for which CPU-RM picked a ChID
/// (`USERD_INDEX_PAGE_FIXED`, stock `_kchannelSendChannelAllocRpc`, `kernel_channel.c:2830-2846`).
/// A failed attempt is retried in this order, which tells the causes apart so that a refused
/// SYSMEM notifier descriptor does not cost a ChID and a ChID collision does not cost the
/// notifier: `First`, then (only for a channel that forwards a SYSMEM notifier)
/// `SameChidWithoutSysmemNotifier` and `FreshChid`, then `GspPicked`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelAllocAttempt {
    /// The first CPU ChID, with every notifier planned for the channel.
    First,
    /// The same ChID with the SYSMEM notifiers withdrawn. Success means GSP-RM refused the
    /// notifier descriptor, not the ChID: the ChID stays CPU-owned and is not reserved.
    SameChidWithoutSysmemNotifier,
    /// A fresh CPU ChID with every planned notifier. Success means the first ChID collided with
    /// one GSP-RM already holds: the caller settles that one with
    /// [`CpuRmFastCtrlState::handle_chid_collision`], and the channel keeps its notifier.
    FreshChid,
    /// GSP-RM picks the ChID (the caller's own flags) and every SYSMEM notifier is withdrawn,
    /// because the work submit token then has to come from GSP-RM, whose `0xc36f_0108` asserts
    /// FBMEM (`kernel_channel.c:1914-1915`). Success settles the first ChID as for
    /// [`FreshChid`](Self::FreshChid). The picked ChID is mirrored in the pool, not CPU-owned.
    GspPicked,
}

impl ChannelAllocAttempt {
    /// The attempt after `self` failed with GSP-RM status `status`, or `None` to give up.
    /// `sysmem_notifier`: the channel forwards a SYSMEM notifier along with its CPU ChID. A
    /// timeout ([`NV_ERR_TIMEOUT`]) is never retried: GSP-RM may still execute the lost request,
    /// and a second alloc of the same handle can only fail or duplicate it. When no fresh ChID
    /// is left for [`FreshChid`](Self::FreshChid), the caller goes on with
    /// [`GspPicked`](Self::GspPicked).
    pub const fn next(self, status: u32, sysmem_notifier: bool) -> Option<Self> {
        if status == NV_ERR_TIMEOUT {
            return None;
        }
        match self {
            Self::First if sysmem_notifier => Some(Self::SameChidWithoutSysmemNotifier),
            Self::First => Some(Self::GspPicked),
            Self::SameChidWithoutSysmemNotifier => Some(Self::FreshChid),
            Self::FreshChid => Some(Self::GspPicked),
            Self::GspPicked => None,
        }
    }

    /// The attempt stamps a CPU-picked ChID (`USERD_INDEX_PAGE_FIXED`).
    pub const fn cpu_chid(self) -> bool {
        !matches!(self, Self::GspPicked)
    }

    /// The attempt forwards the channel's SYSMEM notifiers.
    pub const fn sysmem_notifier(self) -> bool {
        matches!(self, Self::First | Self::FreshChid)
    }

    /// Success of this attempt shows that the first ChID collided; the caller settles it with
    /// [`CpuRmFastCtrlState::handle_chid_collision`] (pinned unless a tracked channel holds it).
    pub const fn first_chid_collided(self) -> bool {
        matches!(self, Self::FreshChid | Self::GspPicked)
    }

    /// Code of the attempt in the `gsp_debug` diags 0x0f36 and 0x0f37.
    pub const fn code(self) -> u32 {
        match self {
            Self::First => 1,
            Self::SameChidWithoutSysmemNotifier => 2,
            Self::FreshChid => 3,
            Self::GspPicked => 4,
        }
    }
}

/// Where `0xc36f_0108` takes a channel's work submit token from on a GSP-RM GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkSubmitTokenSource {
    /// The CPU-RM fast path: a CPU-owned ChID whose runlist is known.
    FastPath,
    /// GSP-RM holds the channel's SYSMEM notifier, so the ChID is CPU-owned: CPU-RM encodes
    /// the token itself (`kfifoGenerateWorkSubmitTokenHal_GA100`, `kernel_fifo_ga100.c:178-236`).
    /// GSP-RM is never asked, because its `0xc36f_0108` asserts FBMEM (`kernel_channel.c:1914`).
    CpuEncoded,
    /// As `CpuEncoded`, but the runlist is not known yet: `INVALID_STATE`, as stock
    /// (`kernel_fifo_ga100.c:215-221`).
    Refused,
    /// Ask GSP-RM (`0xc36f_0108`, then `0xc36f_0301`), and guess from the tracked runlist and
    /// chid when both fail.
    GspRpc,
}

impl WorkSubmitTokenSource {
    /// `fast_path`: the CPU-RM fast path produced a token; `notif_sysmem_on_gsp`: GSP-RM holds a
    /// SYSMEM notifier of the channel; `runlist_known`: its runlist resolves.
    pub const fn pick(fast_path: bool, notif_sysmem_on_gsp: bool, runlist_known: bool) -> Self {
        if fast_path {
            Self::FastPath
        } else if notif_sysmem_on_gsp {
            if runlist_known {
                Self::CpuEncoded
            } else {
                Self::Refused
            }
        } else {
            Self::GspRpc
        }
    }
}

/// Encodes `NV906F_CTRL_GET_CLASS_ENGINEID_PARAMS::classEngineID` (`kernel_channel_gm107.c:82`,
/// `cl906f.h:71`: `DRF_NUM(906F, _SET_OBJECT, _NVCLASS, classID)`, bits 15:0).
#[inline]
pub const fn encode_class_engine_id(class_id: u32) -> u32 {
    class_id & 0xffff
}

/// Resolves the bare-metal `NV2080_ENGINE_TYPE_*` for a channel descendant object class and
/// its `NV_ESC_RM_ALLOC` parameter block, following stock 580 `kernel_ce_context.c:100-182`
/// and `channel_descendant.c:159-195` (non-MIG, bare-metal).
///
/// Returns `None` for any unrecognized class or allocation parameter version so the caller
/// falls back cleanly to GSP-RM for `0x906f_0101`.
#[inline]
pub fn resolve_descendant_engine_id(h_class: u32, alloc_params: &[u8]) -> Option<u32> {
    match h_class {
        // Compute / 3D / 2D / Inline-to-Memory classes bound to GR0 on non-MIG GPUs.
        0x902d // FERMI_TWOD_A
        | 0xa140 // KEPLER_INLINE_TO_MEMORY_B
        | 0xc397 // VOLTA_A
        | 0xc3c0 // VOLTA_COMPUTE_A
        | 0xc597 // TURING_A
        | 0xc5c0 // TURING_COMPUTE_A
        | 0xc697 // AMPERE_A
        | 0xc6c0 // AMPERE_COMPUTE_A
        | 0xc797 // AMPERE_B
        | 0xc7c0 // AMPERE_COMPUTE_B
        | 0xc997 // ADA_A
        | 0xc9c0 // ADA_COMPUTE_A
        | 0xcac0 // legacy alias
        | 0xcb97 // HOPPER_A
        | 0xcbc0 // HOPPER_COMPUTE_A
        | 0xcd40 // BLACKWELL_INLINE_TO_MEMORY_A
        | 0xcd97 // BLACKWELL_A
        | 0xcdc0 // BLACKWELL_COMPUTE_A
        | 0xce97 // BLACKWELL_B
        | 0xcec0 => Some(NV2080_ENGINE_TYPE_GR0), // BLACKWELL_COMPUTE_B

        // DMA Copy Engine classes using NVB0B5_ALLOCATION_PARAMETERS (version@0, engineType@4).
        0xb0b5 // MAXWELL_DMA_COPY_A
        | 0xc0b5 // PASCAL_DMA_COPY_A
        | 0xc1b5 // PASCAL_DMA_COPY_B
        | 0xc3b5 // VOLTA_DMA_COPY_A
        | 0xc5b5 // TURING_DMA_COPY_A
        | 0xc6b5 // AMPERE_DMA_COPY_A
        | 0xc7b5 // AMPERE_DMA_COPY_B
        | 0xc8b5 // HOPPER_DMA_COPY_A
        | 0xc9b5 // BLACKWELL_DMA_COPY_A
        | 0xcab5 => {
            if alloc_params.len() < 8 {
                return None;
            }
            let version = rd_u32(alloc_params, 0);
            let raw = rd_u32(alloc_params, 4);
            match version {
                // NVB0B5_ALLOCATION_PARAMETERS_VERSION_0: raw is CE instance index 0..=19.
                0 => {
                    if raw < 10 {
                        Some(NV2080_ENGINE_TYPE_COPY0 + raw)
                    } else if raw < 20 {
                        Some(NV2080_ENGINE_TYPE_COPY10 + (raw - 10))
                    } else {
                        None
                    }
                }
                // NVB0B5_ALLOCATION_PARAMETERS_VERSION_1: raw is NV2080_ENGINE_TYPE_COPY*.
                1 => {
                    if (NV2080_ENGINE_TYPE_COPY0..=NV2080_ENGINE_TYPE_COPY9).contains(&raw)
                        || (NV2080_ENGINE_TYPE_COPY10..=NV2080_ENGINE_TYPE_COPY19).contains(&raw)
                    {
                        Some(raw)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline]
fn rd_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn wr_u32(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[derive(Clone, Copy)]
struct GpuChidPool {
    gpu_id: u32,
    in_use: [u64; CHID_BITMAP_WORDS],
    reserved: [u64; CHID_BITMAP_WORDS],
}

impl GpuChidPool {
    const EMPTY: Self = Self {
        gpu_id: 0,
        in_use: [0u64; CHID_BITMAP_WORDS],
        reserved: [0u64; CHID_BITMAP_WORDS],
    };

    fn clear(&mut self) {
        self.gpu_id = 0;
        let mut i = 0usize;
        while i < CHID_BITMAP_WORDS {
            self.in_use[i] = core::hint::black_box(0u64);
            self.reserved[i] = core::hint::black_box(0u64);
            i += 1;
        }
    }

    fn alloc(&mut self) -> Option<u32> {
        let mut w = 0usize;
        while w < CHID_BITMAP_WORDS {
            // Bit 0 in word 0 (ChID 0) is always reserved for GSP-RM internal use.
            let skip = if w == 0 { 1u64 } else { 0u64 };
            let occupied = self.in_use[w] | self.reserved[w] | skip;
            if occupied != u64::MAX {
                let bit = (!occupied).trailing_zeros();
                self.in_use[w] |= 1u64 << bit;
                return Some((w as u32) * 64 + bit);
            }
            w += 1;
        }
        None
    }

    fn free(&mut self, chid: u32) {
        let idx = chid as usize;
        if idx == 0 || idx >= MAX_CPU_CHIDS {
            return;
        }
        self.in_use[idx / 64] &= !(1u64 << (idx % 64));
    }

    fn reserve(&mut self, chid: u32) {
        let idx = chid as usize;
        if idx >= MAX_CPU_CHIDS {
            return;
        }
        self.in_use[idx / 64] &= !(1u64 << (idx % 64));
        self.reserved[idx / 64] |= 1u64 << (idx % 64);
    }

    fn claim_mirrored(&mut self, chid: u32) {
        let idx = chid as usize;
        if idx == 0 || idx >= MAX_CPU_CHIDS {
            return;
        }
        let bit = 1u64 << (idx % 64);
        self.reserved[idx / 64] &= !bit;
        self.in_use[idx / 64] |= bit;
    }
}

#[derive(Clone, Copy)]
pub struct FastChannelMeta {
    pub client: u32,
    pub object: u32,
    pub gpu_id: u32,
    pub tsg_handle: u32,
    pub device_handle: u32,
    pub chid: u32,
    pub runlist_id: u32,
    pub flags: u8,
}

impl FastChannelMeta {
    const EMPTY: Self = Self {
        client: 0,
        object: 0,
        gpu_id: 0,
        tsg_handle: 0,
        device_handle: 0,
        chid: 0,
        runlist_id: 0,
        flags: 0,
    };

    #[inline]
    pub const fn chid_authoritative(self) -> bool {
        (self.flags & CH_FLAG_CHID_AUTH) != 0
    }

    #[inline]
    pub const fn chid_cpu_owned(self) -> bool {
        (self.flags & CH_FLAG_CHID_CPU_OWNED) != 0
    }

    #[inline]
    pub const fn chid_mirrored(self) -> bool {
        (self.flags & CH_FLAG_CHID_MIRRORED) != 0
    }

    #[inline]
    pub const fn chid_tracked_in_pool(self) -> bool {
        (self.flags & (CH_FLAG_CHID_CPU_OWNED | CH_FLAG_CHID_MIRRORED)) != 0
    }

    #[inline]
    pub const fn runlist_authoritative(self) -> bool {
        (self.flags & CH_FLAG_RUNLIST_AUTH) != 0
    }
}

#[derive(Clone, Copy)]
struct FastTsgMeta {
    client: u32,
    object: u32,
    gpu_id: u32,
    device_handle: u32,
    engine_type: u32,
}

impl FastTsgMeta {
    const EMPTY: Self = Self {
        client: 0,
        object: 0,
        gpu_id: 0,
        device_handle: 0,
        engine_type: 0,
    };
}

#[derive(Clone, Copy)]
struct FastDescendant {
    client: u32,
    parent_channel: u32,
    object: u32,
    gpu_id: u32,
    class_id: u32,
    engine_id: u32,
}

impl FastDescendant {
    const EMPTY: Self = Self {
        client: 0,
        parent_channel: 0,
        object: 0,
        gpu_id: 0,
        class_id: 0,
        engine_id: 0,
    };
}

/// Heap-allocated (`kvzalloc`) state for CPU-RM fast controls (`0xc36f_0108` & `0x906f_0101`).
/// All-zeros is a valid empty initial state.
pub struct CpuRmFastCtrlState {
    chid_pools: [GpuChidPool; MAX_FAST_GPUS],
    channels: [FastChannelMeta; MAX_FAST_CHANNELS],
    channels_hwm: usize,
    tsgs: [FastTsgMeta; MAX_FAST_TSGS],
    tsgs_hwm: usize,
    descendants: [FastDescendant; MAX_FAST_DESCENDANTS],
    descendants_hwm: usize,
    /// Since-load peaks of the three `*_hwm` marks (channels, TSGs, descendants) for the
    /// `gsp_route_hwm` status; written only where a mark grows, kept by [`Self::clear`].
    peaks: [usize; FAST_FILL_TABLES],
}

/// Tables in [`CpuRmFastCtrlState::fill`], in its order.
pub const FAST_FILL_TABLES: usize = 3;

impl CpuRmFastCtrlState {
    pub const fn new() -> Self {
        Self {
            chid_pools: [GpuChidPool::EMPTY; MAX_FAST_GPUS],
            channels: [FastChannelMeta::EMPTY; MAX_FAST_CHANNELS],
            channels_hwm: 0,
            tsgs: [FastTsgMeta::EMPTY; MAX_FAST_TSGS],
            tsgs_hwm: 0,
            descendants: [FastDescendant::EMPTY; MAX_FAST_DESCENDANTS],
            descendants_hwm: 0,
            peaks: [0; FAST_FILL_TABLES],
        }
    }

    /// The `gsp_route_hwm` fill of the channel, TSG and descendant tables.
    pub fn fill(&self) -> [TableFill; FAST_FILL_TABLES] {
        Self::fill_of(Some(self))
    }

    /// [`Self::fill`] of `state`, or of an empty state (capacities only) before one exists.
    pub fn fill_of(state: Option<&Self>) -> [TableFill; FAST_FILL_TABLES] {
        let (now, peaks) = match state {
            Some(s) => ([s.channels_hwm, s.tsgs_hwm, s.descendants_hwm], s.peaks),
            None => ([0; FAST_FILL_TABLES], [0; FAST_FILL_TABLES]),
        };
        [
            TableFill::of(now[0], peaks[0], MAX_FAST_CHANNELS),
            TableFill::of(now[1], peaks[1], MAX_FAST_TSGS),
            TableFill::of(now[2], peaks[2], MAX_FAST_DESCENDANTS),
        ]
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
    fn trim_descendants_hwm(&mut self) {
        while self.descendants_hwm > 0 && self.descendants[self.descendants_hwm - 1].client == 0 {
            self.descendants_hwm -= 1;
        }
    }

    fn pool_mut(&mut self, gpu_id: u32, create: bool) -> Option<&mut GpuChidPool> {
        if gpu_id == 0 {
            return None;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < MAX_FAST_GPUS {
            if self.chid_pools[i].gpu_id == gpu_id {
                return Some(&mut self.chid_pools[i]);
            }
            if self.chid_pools[i].gpu_id == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if create {
            if let Some(slot) = free_slot {
                self.chid_pools[slot].clear();
                self.chid_pools[slot].gpu_id = gpu_id;
                return Some(&mut self.chid_pools[slot]);
            }
        }
        None
    }

    /// Returns `true` when `channels` has a free slot (or an existing slot for `(client, object)`)
    /// so pre-assigning a CPU `ChID` will never be orphaned when `MAX_FAST_CHANNELS` is full.
    pub fn has_free_channel_slot(&self, client: u32, object: u32) -> bool {
        if client == 0 || object == 0 {
            return false;
        }
        if self.channels_hwm < MAX_FAST_CHANNELS {
            return true;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == 0 || (cur.client == client && cur.object == object) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Allocates a free hardware `ChID >= 1` for `gpu_id`.
    pub fn alloc_chid(&mut self, gpu_id: u32) -> Option<u32> {
        self.pool_mut(gpu_id, true)?.alloc()
    }

    /// Allocates a free hardware `ChID >= 1` for `gpu_id` ONLY when `channels` has capacity to
    /// track `(client, object)`, preventing orphaned ChID leaks when `MAX_FAST_CHANNELS` is full.
    pub fn alloc_chid_for_channel(&mut self, gpu_id: u32, client: u32, object: u32) -> Option<u32> {
        if !self.has_free_channel_slot(client, object) {
            return None;
        }
        self.alloc_chid(gpu_id)
    }

    /// Releases a CPU-assigned `ChID` back to `gpu_id`'s pool (call ONLY after GSP confirmed free).
    pub fn free_chid(&mut self, gpu_id: u32, chid: u32) {
        if let Some(pool) = self.pool_mut(gpu_id, false) {
            pool.free(chid);
        }
    }

    /// Permanently marks `chid` reserved for the rest of this GPU session (e.g. when GSP-RM
    /// rejected a `PAGE_FIXED` alloc because firmware already held that `ChID` internally).
    pub fn reserve_chid(&mut self, gpu_id: u32, chid: u32) {
        if let Some(pool) = self.pool_mut(gpu_id, true) {
            pool.reserve(chid);
        }
    }

    /// Mirrors a GSP-picked hardware `ChID` into `gpu_id`'s pool as in-use (clearing any earlier
    /// collision pin if this live tracked channel proved ownership via `0xc36f_0108`).
    pub fn mirror_gsp_chid(&mut self, gpu_id: u32, chid: u32) {
        if let Some(pool) = self.pool_mut(gpu_id, true) {
            pool.claim_mirrored(chid);
        }
    }

    /// Handles a failed `PAGE_FIXED` channel alloc retry for `collided_chid`:
    /// - If `retry_ok`: pin `collided_chid` permanently ONLY when no tracked channel holds it;
    ///   if a tracked channel already holds `(gpu_id, collided_chid)`, keep it marked in-use
    ///   (mirrored on the holder) so freeing that holder returns the ChID cleanly.
    /// - If `!retry_ok`: release `collided_chid` unless a tracked channel already holds it.
    pub fn handle_chid_collision(&mut self, gpu_id: u32, collided_chid: u32, retry_ok: bool) {
        if gpu_id == 0 || collided_chid == 0 {
            return;
        }
        let mut tracked_holder = false;
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client != 0
                && cur.gpu_id == gpu_id
                && cur.chid == collided_chid
                && (cur.chid_tracked_in_pool() || cur.chid_authoritative())
            {
                tracked_holder = true;
                if !cur.chid_tracked_in_pool() {
                    self.channels[i].flags |= CH_FLAG_CHID_MIRRORED;
                }
            }
            i += 1;
        }
        if tracked_holder {
            self.mirror_gsp_chid(gpu_id, collided_chid);
        } else if retry_ok {
            self.reserve_chid(gpu_id, collided_chid);
        } else {
            self.free_chid(gpu_id, collided_chid);
        }
    }

    /// Returns `true` if any remaining live tracked channel still holds pool-tracked `(gpu_id, chid)`.
    fn has_pool_tracked_chid(&self, gpu_id: u32, chid: u32) -> bool {
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client != 0
                && cur.gpu_id == gpu_id
                && cur.chid == chid
                && cur.chid_tracked_in_pool()
            {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Releases `(gpu_id, chid)` once no remaining tracked channel references it and GSP confirmed
    /// teardown; pins it via `reserve_chid` when GSP teardown failed.
    fn release_or_pin_chid(&mut self, gpu_id: u32, chid: u32, gsp_freed_ok: bool) {
        if !gsp_freed_ok {
            self.reserve_chid(gpu_id, chid);
        } else if !self.has_pool_tracked_chid(gpu_id, chid) {
            self.free_chid(gpu_id, chid);
        }
    }

    /// Removes all tracked descendant entries belonging to `(client, parent_channel)`.
    fn remove_descendants_of(&mut self, client: u32, parent_channel: u32) {
        let mut d = 0usize;
        while d < self.descendants_hwm {
            let cur = self.descendants[d];
            if cur.client == client && cur.parent_channel == parent_channel {
                self.descendants[d] = FastDescendant::EMPTY;
            }
            d += 1;
        }
        self.trim_descendants_hwm();
    }

    /// Records fast-ctrl channel metadata (`device_handle`, `chid`, `runlist_id`, authority bits).
    /// When `chid_mirrored` is `true` (GSP-picked ChID), automatically mirrors `chid` into
    /// `gpu_id`'s pool so CPU pre-assignment skips it until GSP confirms free.
    #[allow(clippy::too_many_arguments)]
    pub fn track_channel(
        &mut self,
        client: u32,
        object: u32,
        gpu_id: u32,
        tsg_handle: u32,
        device_handle: u32,
        chid: u32,
        runlist_id: u32,
        chid_auth: bool,
        chid_cpu_owned: bool,
        chid_mirrored: bool,
        runlist_auth: bool,
    ) -> bool {
        if client == 0 || object == 0 {
            return false;
        }
        let eff_mirrored = chid_mirrored && !chid_cpu_owned && chid != 0;
        let flags = (if chid_auth { CH_FLAG_CHID_AUTH } else { 0 })
            | (if chid_cpu_owned {
                CH_FLAG_CHID_CPU_OWNED
            } else {
                0
            })
            | (if eff_mirrored {
                CH_FLAG_CHID_MIRRORED
            } else {
                0
            })
            | (if runlist_auth {
                CH_FLAG_RUNLIST_AUTH
            } else {
                0
            });
        let meta = FastChannelMeta {
            client,
            object,
            gpu_id,
            tsg_handle,
            device_handle,
            chid,
            runlist_id,
            flags,
        };
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client && cur.object == object {
                self.channels[i] = meta;
                if eff_mirrored {
                    self.mirror_gsp_chid(gpu_id, chid);
                }
                if cur.chid_tracked_in_pool() && (cur.gpu_id != gpu_id || cur.chid != chid) {
                    self.release_or_pin_chid(cur.gpu_id, cur.chid, true);
                }
                return true;
            }
            if cur.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.channels[slot] = meta;
            if eff_mirrored {
                self.mirror_gsp_chid(gpu_id, chid);
            }
            true
        } else if self.channels_hwm < MAX_FAST_CHANNELS {
            self.channels[self.channels_hwm] = meta;
            self.channels_hwm += 1;
            raise_peak(&mut self.peaks[0], self.channels_hwm);
            if eff_mirrored {
                self.mirror_gsp_chid(gpu_id, chid);
            }
            true
        } else {
            false
        }
    }

    pub fn lookup_channel(&self, client: u32, object: u32) -> Option<FastChannelMeta> {
        if client == 0 || object == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client && cur.object == object {
                return Some(cur);
            }
            i += 1;
        }
        None
    }

    /// Marks channel's `runlist_id` as authoritative once bound via engine descendant or TSG.
    pub fn set_channel_runlist(&mut self, client: u32, object: u32, runlist_id: u32) {
        if client == 0 || object == 0 {
            return;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            if self.channels[i].client == client && self.channels[i].object == object {
                self.channels[i].runlist_id = runlist_id;
                self.channels[i].flags |= CH_FLAG_RUNLIST_AUTH;
                return;
            }
            i += 1;
        }
    }

    /// Updates `(runlist_id, chid)` from an authoritative GSP `0xc36f_0108`/`0xc36f_0301` reply.
    /// Mirrors any newly learned GSP-picked `chid` into `gpu_id`'s pool so CPU pre-assignment
    /// avoids it and frees it when GSP confirms channel teardown.
    pub fn cache_channel_token(&mut self, client: u32, object: u32, runlist_id: u32, chid: u32) {
        if client == 0 || object == 0 {
            return;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client && cur.object == object {
                self.channels[i].runlist_id = runlist_id;
                self.channels[i].chid = chid;
                if cur.chid_cpu_owned() && cur.chid == chid {
                    self.channels[i].flags |= CH_FLAG_CHID_AUTH | CH_FLAG_RUNLIST_AUTH;
                } else {
                    let mirror_bit = if chid != 0 { CH_FLAG_CHID_MIRRORED } else { 0 };
                    self.channels[i].flags = (cur.flags & !CH_FLAG_CHID_CPU_OWNED)
                        | CH_FLAG_CHID_AUTH
                        | CH_FLAG_RUNLIST_AUTH
                        | mirror_bit;
                    if chid != 0 {
                        self.mirror_gsp_chid(cur.gpu_id, chid);
                    }
                    if cur.chid_tracked_in_pool() && cur.chid != chid {
                        self.release_or_pin_chid(cur.gpu_id, cur.chid, true);
                    }
                }
                return;
            }
            i += 1;
        }
    }

    /// Tracks a newly allocated TSG with its owning `device_handle` (`NV01_DEVICE_0`) and optional
    /// initial `engine_type` so device frees cascade all child TSGs and channels by device handle.
    /// `false` when the TSG is not tracked (the table is full, or a handle is 0): the caller
    /// must not keep the TSG, whose channels a Device free could then not find.
    #[must_use]
    pub fn track_tsg(
        &mut self,
        client: u32,
        tsg_handle: u32,
        gpu_id: u32,
        device_handle: u32,
        engine_type: u32,
    ) -> bool {
        if client == 0 || tsg_handle == 0 {
            return false;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < self.tsgs_hwm {
            let cur = self.tsgs[i];
            if cur.client == client && cur.object == tsg_handle {
                self.tsgs[i].gpu_id = gpu_id;
                if device_handle != 0 {
                    self.tsgs[i].device_handle = device_handle;
                }
                if engine_type != 0 {
                    self.tsgs[i].engine_type = engine_type;
                }
                return true;
            }
            if cur.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        let meta = FastTsgMeta {
            client,
            object: tsg_handle,
            gpu_id,
            device_handle,
            engine_type,
        };
        if let Some(slot) = free_slot {
            self.tsgs[slot] = meta;
            return true;
        } else if self.tsgs_hwm < MAX_FAST_TSGS {
            self.tsgs[self.tsgs_hwm] = meta;
            self.tsgs_hwm += 1;
            raise_peak(&mut self.peaks[1], self.tsgs_hwm);
            return true;
        }
        false
    }

    /// Returns the owning `NV01_DEVICE_0` handle for `(client, tsg_handle)` if tracked.
    pub fn lookup_tsg_device(&self, client: u32, tsg_handle: u32) -> Option<u32> {
        if client == 0 || tsg_handle == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < self.tsgs_hwm {
            let cur = self.tsgs[i];
            if cur.client == client && cur.object == tsg_handle && cur.device_handle != 0 {
                return Some(cur.device_handle);
            }
            i += 1;
        }
        None
    }

    /// Records the engine type bound to a TSG (used when TSG was allocated with `engineType=0`),
    /// preserving any already-recorded `device_handle`.
    pub fn bind_tsg_engine(&mut self, client: u32, tsg_handle: u32, gpu_id: u32, engine_type: u32) {
        if client == 0 || tsg_handle == 0 || engine_type == 0 {
            return;
        }
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < self.tsgs_hwm {
            let cur = self.tsgs[i];
            if cur.client == client && cur.object == tsg_handle {
                if cur.engine_type == 0 {
                    self.tsgs[i].engine_type = engine_type;
                }
                return;
            }
            if cur.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        let meta = FastTsgMeta {
            client,
            object: tsg_handle,
            gpu_id,
            device_handle: 0,
            engine_type,
        };
        if let Some(slot) = free_slot {
            self.tsgs[slot] = meta;
        } else if self.tsgs_hwm < MAX_FAST_TSGS {
            self.tsgs[self.tsgs_hwm] = meta;
            self.tsgs_hwm += 1;
            raise_peak(&mut self.peaks[1], self.tsgs_hwm);
        }
    }

    pub fn lookup_tsg_engine(&self, client: u32, tsg_handle: u32) -> u32 {
        if client == 0 || tsg_handle == 0 {
            return 0;
        }
        let mut i = 0usize;
        while i < self.tsgs_hwm {
            let cur = self.tsgs[i];
            if cur.client == client && cur.object == tsg_handle {
                return cur.engine_type;
            }
            i += 1;
        }
        0
    }

    /// Records a channel descendant engine object (`0xc6c0`, `0xc6b5`, `0xc697`, etc.).
    pub fn track_descendant(
        &mut self,
        client: u32,
        parent_channel: u32,
        object: u32,
        gpu_id: u32,
        class_id: u32,
        engine_id: u32,
    ) -> bool {
        if client == 0 || parent_channel == 0 || object == 0 || class_id == 0 || engine_id == 0 {
            return false;
        }
        let entry = FastDescendant {
            client,
            parent_channel,
            object,
            gpu_id,
            class_id,
            engine_id,
        };
        let mut free_slot: Option<usize> = None;
        let mut i = 0usize;
        while i < self.descendants_hwm {
            let cur = self.descendants[i];
            if cur.client == client && cur.object == object {
                self.descendants[i] = entry;
                return true;
            }
            if cur.client == 0 && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.descendants[slot] = entry;
            true
        } else if self.descendants_hwm < MAX_FAST_DESCENDANTS {
            self.descendants[self.descendants_hwm] = entry;
            self.descendants_hwm += 1;
            raise_peak(&mut self.peaks[2], self.descendants_hwm);
            true
        } else {
            false
        }
    }

    /// Executes `NV906F_CTRL_GET_CLASS_ENGINEID` (`0x906f_0101`, 16 bytes) locally when
    /// `hObject` is a tracked descendant of `(h_client, h_channel)` on `gpu_id`, or returns
    /// stock error codes for `hObject == 0` (`OBJECT_NOT_FOUND`) / `hObject == h_client`
    /// (`INVALID_ARGUMENT`). Returns `None` for any untracked object so caller falls back
    /// cleanly to GSP-RM.
    pub fn exec_get_class_engineid(
        &self,
        h_client: u32,
        h_channel: u32,
        gpu_id: u32,
        params: &mut [u8],
    ) -> Option<(NvStatus, u32)> {
        if params.len() < 16 || h_client == 0 || h_channel == 0 || gpu_id == 0 {
            return None;
        }
        let h_target = rd_u32(params, 0);
        // kernel_channel.c:2984-2991
        if h_target == 0 {
            return Some((status::OBJECT_NOT_FOUND, 0));
        }
        if h_target == h_client {
            return Some((status::INVALID_ARGUMENT, 0));
        }
        let mut i = 0usize;
        while i < self.descendants_hwm {
            let d = self.descendants[i];
            if d.client == h_client
                && d.parent_channel == h_channel
                && d.object == h_target
                && d.gpu_id == gpu_id
            {
                wr_u32(params, 4, encode_class_engine_id(d.class_id));
                wr_u32(params, 8, d.class_id);
                wr_u32(params, 12, d.engine_id);
                return Some((status::OK, d.engine_id));
            }
            i += 1;
        }
        None
    }

    /// Removes a single freed object (descendant, channel + its children, parent TSG + child
    /// channels, OR parent `NV01_DEVICE_0` + all TSGs/channels/descendants under that device).
    /// Releases CPU-owned and GSP-mirrored `ChID`s ONLY when `gsp_freed_ok` is `true` and no
    /// other live tracked channel references that `(gpu_id, chid)`.
    pub fn remove_object(&mut self, client: u32, object: u32, gsp_freed_ok: bool) {
        if client == 0 || object == 0 {
            return;
        }
        // Match direct channel free, parent TSG cascade free, OR parent device cascade free.
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client
                && (cur.object == object
                    || cur.tsg_handle == object
                    || cur.device_handle == object)
            {
                self.channels[i] = FastChannelMeta::EMPTY;
                self.remove_descendants_of(client, cur.object);
                if cur.chid_tracked_in_pool() {
                    self.release_or_pin_chid(cur.gpu_id, cur.chid, gsp_freed_ok);
                }
            }
            i += 1;
        }

        // Remove any TSG entry matching `object` OR cascading under device `object`.
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            let cur = self.tsgs[t];
            if cur.client == client && (cur.object == object || cur.device_handle == object) {
                self.tsgs[t] = FastTsgMeta::EMPTY;
            }
            t += 1;
        }

        // Remove descendant matching `object` OR any descendant whose parent channel was `object`.
        let mut d = 0usize;
        while d < self.descendants_hwm {
            let cur = self.descendants[d];
            if cur.client == client && (cur.object == object || cur.parent_channel == object) {
                self.descendants[d] = FastDescendant::EMPTY;
            }
            d += 1;
        }
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_descendants_hwm();
    }

    /// Sweeps any remaining channels, TSGs, and descendants of `(client, gpu_id)` when a client
    /// frees its last `NV01_DEVICE_0` handle on `gpu_id` (safety net if `MAX_FAST_TSGS` overflowed).
    pub fn remove_client_gpu(&mut self, client: u32, gpu_id: u32, gsp_freed_ok: bool) {
        if client == 0 || gpu_id == 0 {
            return;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client && cur.gpu_id == gpu_id {
                self.channels[i] = FastChannelMeta::EMPTY;
                if cur.chid_tracked_in_pool() {
                    self.release_or_pin_chid(cur.gpu_id, cur.chid, gsp_freed_ok);
                }
            }
            i += 1;
        }
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            if self.tsgs[t].client == client && self.tsgs[t].gpu_id == gpu_id {
                self.tsgs[t] = FastTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut d = 0usize;
        while d < self.descendants_hwm {
            if self.descendants[d].client == client && self.descendants[d].gpu_id == gpu_id {
                self.descendants[d] = FastDescendant::EMPTY;
            }
            d += 1;
        }
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_descendants_hwm();
    }

    /// Removes all state for `client`, releasing CPU-owned and GSP-mirrored `ChID`s ONLY on GPUs
    /// NOT in `failed_gpus` and ONLY when no other live tracked channel references `(gpu_id, chid)`.
    pub fn remove_client(&mut self, client: u32, failed_gpus: &[u32]) {
        if client == 0 {
            return;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            let cur = self.channels[i];
            if cur.client == client {
                self.channels[i] = FastChannelMeta::EMPTY;
                if cur.chid_tracked_in_pool() {
                    self.release_or_pin_chid(
                        cur.gpu_id,
                        cur.chid,
                        !failed_gpus.contains(&cur.gpu_id),
                    );
                }
            }
            i += 1;
        }
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            if self.tsgs[t].client == client {
                self.tsgs[t] = FastTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut d = 0usize;
        while d < self.descendants_hwm {
            if self.descendants[d].client == client {
                self.descendants[d] = FastDescendant::EMPTY;
            }
            d += 1;
        }
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_descendants_hwm();
    }

    /// Purges all state for `gpu_id` (on GPU reset/remove/teardown).
    pub fn purge_gpu(&mut self, gpu_id: u32) {
        if gpu_id == 0 {
            return;
        }
        let mut p = 0usize;
        while p < MAX_FAST_GPUS {
            if self.chid_pools[p].gpu_id == gpu_id {
                self.chid_pools[p].clear();
            }
            p += 1;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            if self.channels[i].gpu_id == gpu_id {
                self.channels[i] = FastChannelMeta::EMPTY;
            }
            i += 1;
        }
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            if self.tsgs[t].gpu_id == gpu_id {
                self.tsgs[t] = FastTsgMeta::EMPTY;
            }
            t += 1;
        }
        let mut d = 0usize;
        while d < self.descendants_hwm {
            if self.descendants[d].gpu_id == gpu_id {
                self.descendants[d] = FastDescendant::EMPTY;
            }
            d += 1;
        }
        self.trim_channels_hwm();
        self.trim_tsgs_hwm();
        self.trim_descendants_hwm();
    }

    /// Clears all state across all GPUs (on module shutdown).
    pub fn clear(&mut self) {
        let mut p = 0usize;
        while p < MAX_FAST_GPUS {
            self.chid_pools[p].clear();
            p += 1;
        }
        let mut i = 0usize;
        while i < self.channels_hwm {
            self.channels[i] = FastChannelMeta::EMPTY;
            i += 1;
        }
        let mut t = 0usize;
        while t < self.tsgs_hwm {
            self.tsgs[t] = FastTsgMeta::EMPTY;
            t += 1;
        }
        let mut d = 0usize;
        while d < self.descendants_hwm {
            self.descendants[d] = FastDescendant::EMPTY;
            d += 1;
        }
        self.channels_hwm = 0;
        self.tsgs_hwm = 0;
        self.descendants_hwm = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ga100_work_submit_token_encoding_matches_r580() {
        // Verified against open-gpu-kernel-modules 580.178.04
        // src/nvidia/src/kernel/gpu/fifo/arch/ampere/kernel_fifo_ga100.c:226-227 on GA100.
        assert_eq!(encode_ga100_work_submit_token(0x00, 0x001), 0x0000_0001);
        assert_eq!(encode_ga100_work_submit_token(0x01, 0x009), 0x0001_0009);
        assert_eq!(encode_ga100_work_submit_token(0x0c, 0x011), 0x000c_0011);
        assert_eq!(encode_ga100_work_submit_token(0x10, 0x021), 0x0010_0021);
        assert_eq!(encode_ga100_work_submit_token(0x11, 0x028), 0x0011_0028);
        assert_eq!(encode_ga100_work_submit_token(0x7f, 0xfff), 0x007f_0fff);
        // Mask out-of-range bits cleanly.
        assert_eq!(encode_ga100_work_submit_token(0xff, 0x1fff), 0x007f_0fff);
        assert_eq!(decode_ga100_work_submit_token(0x0010_0021), (0x10, 0x021));
        assert_eq!(decode_ga100_work_submit_token(0x007f_0fff), (0x7f, 0xfff));
    }

    #[test]
    fn stamp_fixed_chid_flags_matches_r580_wire_bytes() {
        // Verified bit-for-bit against 580.178.04 0xc56f channel alloc wire traces:
        // chid 1..3 with flags 0x0080_0020 / 0x20, chid 20..27 with flags 0x20 / 0x30 (runqueue 0/1).
        assert_eq!(stamp_fixed_chid_flags(0x0080_0020, 1), 0x00a0_0120);
        assert_eq!(stamp_fixed_chid_flags(0x0080_0020, 2), 0x00a0_0220);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0020, 20), 0x0020_2420);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0030, 21), 0x0020_2530);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0020, 22), 0x0020_2620);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0030, 23), 0x0020_2730);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0020, 24), 0x0020_3020);
        assert_eq!(stamp_fixed_chid_flags(0x0000_0030, 27), 0x0020_3330);
        assert!(!has_caller_fixed_chid_flags(0x0000_0030));
        assert!(has_caller_fixed_chid_flags(0x0020_2420));
        assert!(has_caller_fixed_chid_flags(0x0000_0800));
    }

    #[test]
    fn doorbell_arch_gating_selects_ampere_hopper_ada_only() {
        assert!(supports_ga100_doorbell_fast_path(0x1700_00a1)); // GA100
        assert!(supports_ga100_doorbell_fast_path(0x1720_00a1)); // GA102
        assert!(supports_ga100_doorbell_fast_path(0x1800_00a1)); // GH100
        assert!(supports_ga100_doorbell_fast_path(0x1920_00a1)); // AD102
        assert!(!supports_ga100_doorbell_fast_path(0x1620_00a1)); // TU102
        assert!(!supports_ga100_doorbell_fast_path(0x1a00_00a1)); // GB100
        assert!(!supports_ga100_doorbell_fast_path(0x1b20_00a1)); // GB202
        assert!(!supports_ga100_doorbell_fast_path(0x0000_0000));
    }

    #[test]
    fn descendant_engine_resolution_matches_r580_ce_and_gr() {
        assert_eq!(resolve_descendant_engine_id(0xc6c0, &[]), Some(0x1));
        assert_eq!(resolve_descendant_engine_id(0xc697, &[]), Some(0x1));
        assert_eq!(resolve_descendant_engine_id(0x902d, &[]), Some(0x1));
        assert_eq!(resolve_descendant_engine_id(0xa140, &[]), Some(0x1));

        // NVB0B5 version 0: CE instance index 0..=19
        let mut p = [0u8; 8];
        wr_u32(&mut p, 0, 0);
        wr_u32(&mut p, 4, 0);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x09)); // COPY0
        wr_u32(&mut p, 4, 1);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x0a)); // COPY1
        wr_u32(&mut p, 4, 9);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x12)); // COPY9
        wr_u32(&mut p, 4, 10);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x34)); // COPY10
        wr_u32(&mut p, 4, 19);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x3d)); // COPY19
        wr_u32(&mut p, 4, 20);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), None); // out of range -> GSP fallback

        // NVB0B5 version 1: NV2080_ENGINE_TYPE_COPY* ordinal directly
        wr_u32(&mut p, 0, 1);
        wr_u32(&mut p, 4, 0x0b); // COPY2
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x0b));
        wr_u32(&mut p, 4, 0x12); // COPY9
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x12));
        wr_u32(&mut p, 4, 0x35); // COPY11
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), Some(0x35));
        wr_u32(&mut p, 4, 0x01); // GR0 invalid for CE v1 -> GSP fallback
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), None);

        // Unknown version, short params, or unknown class (e.g. NVDEC 0xc6b0) -> GSP fallback.
        wr_u32(&mut p, 0, 2);
        wr_u32(&mut p, 4, 0x09);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &p), None);
        assert_eq!(resolve_descendant_engine_id(0xc6b5, &[0u8; 4]), None);
        assert_eq!(resolve_descendant_engine_id(0xc6b0, &p), None);
    }

    /// `gsp_route_hwm`: the fast-control fill reads each mark now, the
    /// most in use since load and the capacity; frees, trims and `clear` keep the peaks. Before
    /// the state exists only the capacities read.
    #[test]
    fn fast_fill_peaks_follow_growth_and_survive_clear() {
        let caps = [MAX_FAST_CHANNELS, MAX_FAST_TSGS, MAX_FAST_DESCENDANTS];
        assert_eq!(CpuRmFastCtrlState::fill_of(None), caps.map(|c| TableFill::of(0, 0, c)));
        let mut st = CpuRmFastCtrlState::new();
        assert_eq!(st.fill(), caps.map(|c| TableFill::of(0, 0, c)));
        let cli = 0xc1d0_0007;
        let ch = 0x5c00_001a;
        for k in 0..5u32 {
            assert!(st.track_descendant(cli, ch, 0x5c00_0100 + k, 0x0200, 0xc6c0, 0x1));
        }
        assert_eq!(st.fill()[2], TableFill::of(5, 5, MAX_FAST_DESCENDANTS));
        st.clear();
        assert_eq!(st.fill()[2], TableFill::of(0, 5, MAX_FAST_DESCENDANTS));
        assert_eq!(st.fill()[0].peak, 0);
    }

    #[test]
    fn class_engineid_lookup_enforces_channel_ownership_and_fallback() {
        let mut st = CpuRmFastCtrlState::new();
        let cli_a = 0xc1d0_0003;
        let cli_b = 0xc1d0_0004;
        let ch_1 = 0x5c00_001a;
        let ch_2 = 0x5c00_0020;
        let obj_gr = 0x5c00_001b;
        let obj_ce = 0x5c00_001c;
        let gpu_0 = 0x0200;

        assert!(st.track_descendant(cli_a, ch_1, obj_gr, gpu_0, 0xc6c0, 0x1));
        assert!(st.track_descendant(cli_a, ch_1, obj_ce, gpu_0, 0xc6b5, 0xa));

        // 1. Valid GR child on ch_1 -> exact stock 580 layout [hObj, 0xc6c0, 0xc6c0, 0x1].
        let mut params = [0u8; 16];
        wr_u32(&mut params, 0, obj_gr);
        assert_eq!(
            st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params),
            Some((status::OK, 0x1))
        );
        assert_eq!(rd_u32(&params, 4), 0xc6c0);
        assert_eq!(rd_u32(&params, 8), 0xc6c0);
        assert_eq!(rd_u32(&params, 12), 0x1);

        // 2. Valid CE child on ch_1 -> [hObj, 0xc6b5, 0xc6b5, 0xa].
        let mut params = [0u8; 16];
        wr_u32(&mut params, 0, obj_ce);
        assert_eq!(
            st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params),
            Some((status::OK, 0xa))
        );
        assert_eq!(rd_u32(&params, 4), 0xc6b5);
        assert_eq!(rd_u32(&params, 8), 0xc6b5);
        assert_eq!(rd_u32(&params, 12), 0xa);

        // 3. Wrong channel (ch_2), wrong client (cli_b), or wrong GPU -> None (GSP fallback).
        let mut params = [0u8; 16];
        wr_u32(&mut params, 0, obj_gr);
        assert_eq!(st.exec_get_class_engineid(cli_a, ch_2, gpu_0, &mut params), None);
        assert_eq!(st.exec_get_class_engineid(cli_b, ch_1, gpu_0, &mut params), None);
        assert_eq!(st.exec_get_class_engineid(cli_a, ch_1, 0x0300, &mut params), None);

        // 4. Stock error codes: hObject == 0 -> OBJECT_NOT_FOUND, hObject == hClient -> INVALID_ARGUMENT.
        wr_u32(&mut params, 0, 0);
        assert_eq!(
            st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params),
            Some((status::OBJECT_NOT_FOUND, 0))
        );
        wr_u32(&mut params, 0, cli_a);
        assert_eq!(
            st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params),
            Some((status::INVALID_ARGUMENT, 0))
        );

        // 5. Freeing channel cascades removal of its descendants.
        st.remove_object(cli_a, ch_1, true);
        wr_u32(&mut params, 0, obj_gr);
        assert_eq!(st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params), None);
        wr_u32(&mut params, 0, obj_ce);
        assert_eq!(st.exec_get_class_engineid(cli_a, ch_1, gpu_0, &mut params), None);
    }

    #[test]
    fn chid_pool_skips_zero_handles_collisions_and_teardown_failures() {
        let mut st = CpuRmFastCtrlState::new();
        let gpu = 0x0200;
        let cli = 0xc1d0_0001;

        // First ChID is 1 (0 is permanently reserved for GSP-RM).
        let c1 = st.alloc_chid(gpu).unwrap();
        let c2 = st.alloc_chid(gpu).unwrap();
        let c3 = st.alloc_chid(gpu).unwrap();
        assert_eq!((c1, c2, c3), (1, 2, 3));

        // Collision on c2: reserve permanently so it is never re-issued during this session.
        st.reserve_chid(gpu, c2);
        st.free_chid(gpu, c1);
        assert_eq!(st.alloc_chid(gpu), Some(1));
        assert_eq!(st.alloc_chid(gpu), Some(4)); // skips reserved 2 and in-use 3

        // Channel teardown failure keeps ChID pinned; successful free returns it.
        assert!(st.track_channel(cli, 0x10, gpu, 0x05, 0x80, 1, 0, true, true, false, true));
        assert!(st.track_channel(cli, 0x11, gpu, 0x05, 0x80, 3, 0, true, true, false, true));
        st.remove_object(cli, 0x10, false); // GSP free failed -> chid 1 stays pinned
        st.remove_object(cli, 0x11, true);  // GSP free ok -> chid 3 freed
        assert_eq!(st.alloc_chid(gpu), Some(3));

        // Client removal with failed_gpus pins chid on failed GPU; purge_gpu resets everything.
        assert!(st.track_channel(cli, 0x12, gpu, 0x05, 0x80, 4, 1, true, true, false, true));
        st.remove_client(cli, &[gpu]); // failed -> chid 4 pinned
        assert_eq!(st.alloc_chid(gpu), Some(5));
        st.purge_gpu(gpu);
        assert_eq!(st.alloc_chid(gpu), Some(1));
    }

    #[test]
    fn repeated_create_destroy_tsg_device_and_gsp_mirror_reclaim_chids_without_exhaustion() {
        let mut st = CpuRmFastCtrlState::new();
        let gpu = 0x0200;

        // 1) 2500 (> MAX_CPU_CHIDS = 2048) create/destroy cycles across direct free, TSG cascade
        //    free, device-handle cascade free, GSP-picked mirrored channel free, and client close
        //    must reuse ChID 1 cleanly without exhausting the 2048-ChID pool.
        for iter in 0u32..2500 {
            let cli_a = 0xc1d0_0001 + (iter % 16);
            let h_dev = 0x5c00_0080;
            let h_tsg = 0x5c00_1000;
            let h_ch1 = 0x5c00_2001;
            let h_ch2 = 0x5c00_2002;
            let h_desc = 0x5c00_4001;

            match iter % 5 {
                0 => {
                    // Direct channel free (CPU-owned ChID).
                    let c = st.alloc_chid_for_channel(gpu, cli_a, h_ch1).expect("chid");
                    assert_eq!(c, 1);
                    assert!(st.track_channel(cli_a, h_ch1, gpu, h_tsg, h_dev, c, 0, true, true, false, true));
                    st.remove_object(cli_a, h_ch1, true);
                }
                1 => {
                    // Parent TSG free cascades child channels AND their descendants and frees ChIDs.
                    assert!(st.track_tsg(cli_a, h_tsg, gpu, h_dev, 1));
                    let c1 = st.alloc_chid_for_channel(gpu, cli_a, h_ch1).expect("c1");
                    let c2 = st.alloc_chid_for_channel(gpu, cli_a, h_ch2).expect("c2");
                    assert_eq!((c1, c2), (1, 2));
                    assert!(st.track_channel(cli_a, h_ch1, gpu, h_tsg, h_dev, c1, 0, true, true, false, true));
                    assert!(st.track_channel(cli_a, h_ch2, gpu, h_tsg, h_dev, c2, 0, true, true, false, true));
                    assert!(st.track_descendant(cli_a, h_ch1, h_desc, gpu, 0xc6c0, 1));
                    st.remove_object(cli_a, h_tsg, true);
                    assert!(st.lookup_channel(cli_a, h_ch1).is_none());
                    assert!(st.lookup_channel(cli_a, h_ch2).is_none());
                    let mut p = [0u8; 16];
                    wr_u32(&mut p, 0, h_desc);
                    assert!(st.exec_get_class_engineid(cli_a, h_ch1, gpu, &mut p).is_none());
                }
                2 => {
                    // Device-handle free cascades TSGs, channels, descendants, and ChIDs.
                    assert!(st.track_tsg(cli_a, h_tsg, gpu, h_dev, 1));
                    let c1 = st.alloc_chid_for_channel(gpu, cli_a, h_ch1).expect("c1");
                    assert_eq!(c1, 1);
                    assert!(st.track_channel(cli_a, h_ch1, gpu, h_tsg, h_dev, c1, 0, true, true, false, true));
                    st.remove_object(cli_a, h_dev, true);
                    assert!(st.lookup_channel(cli_a, h_ch1).is_none());
                    assert_eq!(st.lookup_tsg_device(cli_a, h_tsg), None);
                }
                3 => {
                    // GSP-picked channel mirrors ChID 1 while live and releases it on NV_OK free.
                    assert!(st.track_channel(cli_a, h_ch1, gpu, h_tsg, h_dev, 1, 0, true, false, true, true));
                    let c2 = st.alloc_chid_for_channel(gpu, cli_a, h_ch2).expect("c2");
                    assert_eq!(c2, 2, "mirrored GSP-picked ChID 1 must be skipped");
                    st.free_chid(gpu, c2);
                    st.remove_object(cli_a, h_ch1, true);
                }
                _ => {
                    // Client destroy releases ChID cleanly.
                    let c1 = st.alloc_chid_for_channel(gpu, cli_a, h_ch1).expect("c1");
                    assert_eq!(c1, 1);
                    assert!(st.track_channel(cli_a, h_ch1, gpu, h_tsg, h_dev, c1, 0, true, true, false, true));
                    st.remove_client(cli_a, &[]);
                }
            }
        }
        assert_eq!(st.alloc_chid(gpu), Some(1));
        st.free_chid(gpu, 1);

        // 2) Full MAX_FAST_CHANNELS table refuses alloc_chid_for_channel instead of leaking a ChID.
        let cli = 0xc1d0_9999;
        for k in 0..MAX_FAST_CHANNELS {
            let g = gpu + ((k / (MAX_CPU_CHIDS - 1)) as u32) * 0x100;
            let h = 0x7000_0000 + (k as u32) + 1;
            let c = st
                .alloc_chid_for_channel(g, cli, h)
                .expect("slot available");
            assert!(st.track_channel(cli, h, g, 0, 0x80, c, 0, true, true, false, true));
        }
        assert_eq!(st.alloc_chid_for_channel(gpu, cli, 0x7000_ffff), None);
        st.remove_client(cli, &[]);
        assert_eq!(st.alloc_chid(gpu), Some(1));
        st.free_chid(gpu, 1);
    }

    #[test]
    fn collision_retry_recovers_chid_when_tracked_holder_frees_and_mirrors_late_tokens() {
        let mut st = CpuRmFastCtrlState::new();
        let gpu = 0x0200;
        let cli = 0xc1d0_0010;
        let h_dev = 0x5c00_0080;

        // Case A: Tracked holder already owns ChID 1 (e.g. GSP-picked before pool bit was set);
        // another alloc collides on 1 and retries with GSP-picked ChID 2. Freeing holder returns 1!
        assert!(st.track_channel(cli, 0x1001, gpu, 0, h_dev, 1, 0, true, false, false, true));
        let collided = st.alloc_chid_for_channel(gpu, cli, 0x1002).unwrap();
        assert_eq!(collided, 1);
        // PAGE_FIXED(1) fails -> retry without PAGE_FIXED succeeds and GSP picks ChID 2.
        st.handle_chid_collision(gpu, collided, true);
        assert!(st.track_channel(cli, 0x1002, gpu, 0, h_dev, 2, 0, true, false, true, true));
        // While both channels are live, ChIDs 1 and 2 are both marked in-use -> next alloc is 3.
        assert_eq!(st.alloc_chid(gpu), Some(3));
        st.free_chid(gpu, 3);
        // Free holder 0x1001 -> colliding ChID 1 becomes allocatable again!
        st.remove_object(cli, 0x1001, true);
        assert_eq!(st.alloc_chid(gpu), Some(1));
        st.free_chid(gpu, 1);
        // Free retried channel 0x1002 -> mirrored ChID 2 becomes allocatable again!
        st.remove_object(cli, 0x1002, true);
        let a = st.alloc_chid(gpu).unwrap();
        let b = st.alloc_chid(gpu).unwrap();
        assert_eq!((a, b), (1, 2));
        st.free_chid(gpu, a);
        st.free_chid(gpu, b);

        // Case B: Holder's alloc-time token RPC FAILED (chid_auth=false), so collision happens
        // before CPU-RM knows holder owns ChID 1. First good token reply mirrors ChID 1, and
        // freeing holder makes ChID 1 allocatable again!
        assert!(st.track_channel(cli, 0x2001, gpu, 0, h_dev, 0, 0, false, false, false, false));
        let c_try = st.alloc_chid_for_channel(gpu, cli, 0x2002).unwrap();
        assert_eq!(c_try, 1);
        st.handle_chid_collision(gpu, c_try, true); // temporarily pins 1 because holder unknown yet
        assert!(st.track_channel(cli, 0x2002, gpu, 0, h_dev, 2, 0, true, false, true, true));
        // Userspace queries 0xc36f_0108 on holder 0x2001 -> GSP reports (rl=0, chid=1).
        st.cache_channel_token(cli, 0x2001, 0, 1);
        assert!(st.lookup_channel(cli, 0x2001).unwrap().chid_mirrored());
        // Still occupied while 0x2001 and 0x2002 live -> next alloc is 3.
        assert_eq!(st.alloc_chid(gpu), Some(3));
        st.free_chid(gpu, 3);
        // Free holder 0x2001 -> ChID 1 is unpinned and allocatable again!
        st.remove_object(cli, 0x2001, true);
        assert_eq!(st.alloc_chid(gpu), Some(1));
        st.free_chid(gpu, 1);
        st.remove_object(cli, 0x2002, true);

        // Case C: Firmware-internal ChID (NO tracked channel ever holds it) stays pinned on retry_ok,
        // while a failed retry (!retry_ok) releases the ChID cleanly.
        let c_fw = st.alloc_chid_for_channel(gpu, cli, 0x3001).unwrap();
        assert_eq!(c_fw, 1);
        st.handle_chid_collision(gpu, c_fw, true); // firmware holds 1 -> permanently reserved
        let c_err = st.alloc_chid_for_channel(gpu, cli, 0x3002).unwrap();
        assert_eq!(c_err, 2);
        st.handle_chid_collision(gpu, c_err, false); // retry also failed -> 2 returned cleanly
        assert_eq!(st.alloc_chid(gpu), Some(2));
        st.free_chid(gpu, 2);
    }

    #[test]
    fn device_free_cascades_strictly_by_device_handle_preserving_sibling_device() {
        let mut st = CpuRmFastCtrlState::new();
        let gpu = 0x0200;
        let cli = 0xc1d0_0020;
        let dev_a = 0x5c00_0081;
        let dev_b = 0x5c00_0082;
        let tsg_a = 0x5c00_1001;
        let tsg_b = 0x5c00_1002;

        // Track two separate NV01_DEVICE_0 handles for the SAME client and GPU.
        assert!(st.track_tsg(cli, tsg_a, gpu, dev_a, 0));
        assert!(st.track_tsg(cli, tsg_b, gpu, dev_b, 0));
        // Late engine binding must preserve each TSG's device_handle.
        st.bind_tsg_engine(cli, tsg_a, gpu, 1);
        st.bind_tsg_engine(cli, tsg_b, gpu, 1);
        assert_eq!(st.lookup_tsg_device(cli, tsg_a), Some(dev_a));
        assert_eq!(st.lookup_tsg_device(cli, tsg_b), Some(dev_b));

        // dev_a gets CPU-owned ChID 1 and GSP-mirrored ChID 2; dev_b gets CPU-owned ChID 3.
        let c1 = st.alloc_chid_for_channel(gpu, cli, 0x6001).unwrap();
        assert_eq!(c1, 1);
        assert!(st.track_channel(cli, 0x6001, gpu, tsg_a, dev_a, c1, 0, true, true, false, true));
        assert!(st.track_channel(cli, 0x6002, gpu, tsg_a, dev_a, 2, 0, true, false, true, true));
        assert!(st.track_descendant(cli, 0x6001, 0x7001, gpu, 0xc6c0, 1));

        let c3 = st.alloc_chid_for_channel(gpu, cli, 0x6003).unwrap();
        assert_eq!(c3, 3);
        assert!(st.track_channel(cli, 0x6003, gpu, tsg_b, dev_b, c3, 0, true, true, false, true));
        assert!(st.track_descendant(cli, 0x6003, 0x7003, gpu, 0xc6c0, 1));

        // Free dev_a (NOT the last device on gpu!): cascades ONLY dev_a's TSG, channels,
        // descendants, and both ChIDs (1 and 2); dev_b's TSG, channel, descendant, and ChID 3 survive!
        st.remove_object(cli, dev_a, true);
        assert!(st.lookup_channel(cli, 0x6001).is_none());
        assert!(st.lookup_channel(cli, 0x6002).is_none());
        assert_eq!(st.lookup_tsg_device(cli, tsg_a), None);
        let mut p = [0u8; 16];
        wr_u32(&mut p, 0, 0x7001);
        assert!(st.exec_get_class_engineid(cli, 0x6001, gpu, &mut p).is_none());

        assert!(st.lookup_channel(cli, 0x6003).is_some());
        assert_eq!(st.lookup_tsg_device(cli, tsg_b), Some(dev_b));
        wr_u32(&mut p, 0, 0x7003);
        assert_eq!(
            st.exec_get_class_engineid(cli, 0x6003, gpu, &mut p),
            Some((status::OK, 1))
        );

        // ChIDs 1 and 2 are reclaimed; ChID 3 stays occupied -> next allocs return 1, 2, 4!
        assert_eq!(st.alloc_chid(gpu), Some(1));
        assert_eq!(st.alloc_chid(gpu), Some(2));
        assert_eq!(st.alloc_chid(gpu), Some(4));
        st.free_chid(gpu, 1);
        st.free_chid(gpu, 2);
        st.free_chid(gpu, 4);

        // Free dev_b -> ChID 3 is reclaimed too!
        st.remove_object(cli, dev_b, true);
        assert!(st.lookup_channel(cli, 0x6003).is_none());
        assert_eq!(st.lookup_tsg_device(cli, tsg_b), None);
        assert_eq!(st.alloc_chid(gpu), Some(1));
        assert_eq!(st.alloc_chid(gpu), Some(2));
        assert_eq!(st.alloc_chid(gpu), Some(3));
    }

    /// Fast TSG table at capacity. `track_tsg` says whether it tracked the TSG:
    /// with MAX_FAST_TSGS TSGs tracked a new one is refused (an existing one is still updated
    /// in place), 0 handles are refused, and a freed slot is reused by the next TSG with its
    /// device handle, so a Device free still cascades to it.
    #[test]
    fn track_tsg_reports_a_full_table_and_reuses_a_freed_slot() {
        let mut st = CpuRmFastCtrlState::new();
        let (gpu, cli, dev) = (0x0200u32, 0xc1d0_0031u32, 0x5c00_0091u32);
        let tsg = |i: usize| 0x5c00_2000 + i as u32;
        assert!(!st.track_tsg(0, tsg(0), gpu, dev, 1));
        assert!(!st.track_tsg(cli, 0, gpu, dev, 1));
        for i in 0..MAX_FAST_TSGS {
            assert!(st.track_tsg(cli, tsg(i), gpu, dev, 0), "{i}");
        }
        let extra = tsg(MAX_FAST_TSGS);
        assert!(!st.track_tsg(cli, extra, gpu, dev, 1));
        assert_eq!(st.lookup_tsg_device(cli, extra), None);
        assert!(st.track_tsg(cli, tsg(3), gpu, 0, 1), "an update needs no free slot");
        assert_eq!((st.lookup_tsg_device(cli, tsg(3)), st.lookup_tsg_engine(cli, tsg(3))), (Some(dev), 1));
        st.remove_object(cli, tsg(5), true);
        assert_eq!(st.lookup_tsg_device(cli, tsg(5)), None);
        assert!(st.track_tsg(cli, extra, gpu, dev, 1));
        assert_eq!(st.lookup_tsg_device(cli, extra), Some(dev));
        assert!(!st.track_tsg(cli, tsg(5), gpu, dev, 1), "full again");
        st.remove_object(cli, dev, true);
        assert_eq!(st.lookup_tsg_device(cli, extra), None);
        assert_eq!(st.lookup_tsg_device(cli, tsg(0)), None);
    }

    /// Every attempt sequence the channel alloc can run, for an RM status that keeps failing.
    fn attempt_chain(sysmem_notifier: bool, status: u32) -> ([u32; 5], usize) {
        let mut seq = [0u32; 5];
        let mut n = 0usize;
        let mut at = Some(ChannelAllocAttempt::First);
        while let Some(a) = at {
            seq[n] = a.code();
            n += 1;
            at = a.next(status, sysmem_notifier);
        }
        (seq, n)
    }

    #[test]
    fn channel_alloc_retry_tells_notifier_refusal_from_chid_collision() {
        use ChannelAllocAttempt::*;
        const NO_MEMORY: u32 = 0x51;
        // A channel with a SYSMEM notifier on GSP-RM: descriptor probe on the same ChID, then a
        // fresh ChID that keeps the notifier, then the old GSP-picked fallback.
        assert_eq!(attempt_chain(true, NO_MEMORY), ([1, 2, 3, 4, 0], 4));
        // Without one, the retry is unchanged: straight to a GSP-picked ChID.
        assert_eq!(attempt_chain(false, NO_MEMORY), ([1, 4, 0, 0, 0], 2));
        // A lost reply is never retried, at any step.
        assert_eq!(attempt_chain(true, NV_ERR_TIMEOUT), ([1, 0, 0, 0, 0], 1));
        assert_eq!(SameChidWithoutSysmemNotifier.next(NV_ERR_TIMEOUT, true), None);
        assert_eq!(FreshChid.next(NV_ERR_TIMEOUT, true), None);

        // What each successful attempt means for the ChIDs and the notifier.
        assert!(First.cpu_chid() && First.sysmem_notifier() && !First.first_chid_collided());
        // Same ChID without the notifier: GSP-RM refused the descriptor; keep the ChID.
        assert!(SameChidWithoutSysmemNotifier.cpu_chid());
        assert!(!SameChidWithoutSysmemNotifier.sysmem_notifier());
        assert!(!SameChidWithoutSysmemNotifier.first_chid_collided());
        // Fresh ChID with the notifier: the first ChID collided; settle it, keep the notifier.
        assert!(FreshChid.cpu_chid() && FreshChid.sysmem_notifier() && FreshChid.first_chid_collided());
        // GSP-picked: no CPU ChID, so no SYSMEM notifier; the first ChID is settled as well.
        assert!(!GspPicked.cpu_chid() && !GspPicked.sysmem_notifier() && GspPicked.first_chid_collided());
    }

    #[test]
    fn work_submit_token_never_comes_from_gsp_with_a_sysmem_notifier_there() {
        use WorkSubmitTokenSource::*;
        for sysmem in [false, true] {
            for runlist in [false, true] {
                assert_eq!(WorkSubmitTokenSource::pick(true, sysmem, runlist), FastPath);
            }
        }
        assert_eq!(WorkSubmitTokenSource::pick(false, true, true), CpuEncoded);
        assert_eq!(WorkSubmitTokenSource::pick(false, true, false), Refused);
        assert_eq!(WorkSubmitTokenSource::pick(false, false, true), GspRpc);
        assert_eq!(WorkSubmitTokenSource::pick(false, false, false), GspRpc);
    }

    /// The rc-notifier rule under ChID mirroring: GSP-RM gets a SYSMEM notifier only
    /// with a CPU-owned ChID, and a mirrored GSP-picked ChID is never CPU-owned.
    #[test]
    fn sysmem_notifier_stays_with_cpu_owned_chids_under_gsp_chid_mirroring() {
        use ChannelAllocAttempt::*;
        // Only an attempt that stamps a CPU ChID forwards SYSMEM notifiers.
        for a in [First, SameChidWithoutSysmemNotifier, FreshChid, GspPicked] {
            assert!(!a.sysmem_notifier() || a.cpu_chid());
        }

        let mut st = CpuRmFastCtrlState::new();
        let (cli, gpu) = (0xc1d0_0001, 0x0200);
        // A GSP-picked ChID is mirrored, so CPU-RM never pre-assigns it, but the channel is not
        // CPU-owned.
        assert!(st.track_channel(cli, 0x5c00_0001, gpu, 0x05, 0x80, 1, 1, true, false, true, true));
        let gsp_picked = st.lookup_channel(cli, 0x5c00_0001).unwrap();
        assert!(gsp_picked.chid_authoritative() && gsp_picked.chid_tracked_in_pool());
        assert!(!gsp_picked.chid_cpu_owned());
        assert_eq!(st.alloc_chid(gpu), Some(2));

        // A GSP token naming another ChID turns a CPU-owned channel into a mirrored one, so the
        // token of a channel whose SYSMEM notifier GSP-RM holds must never come from GSP-RM.
        assert!(st.track_channel(cli, 0x5c00_0002, gpu, 0x05, 0x80, 2, 1, true, true, false, true));
        assert!(st.lookup_channel(cli, 0x5c00_0002).unwrap().chid_cpu_owned());
        st.cache_channel_token(cli, 0x5c00_0002, 1, 9);
        assert!(!st.lookup_channel(cli, 0x5c00_0002).unwrap().chid_cpu_owned());
        for runlist_known in [false, true] {
            assert_ne!(
                WorkSubmitTokenSource::pick(false, true, runlist_known),
                WorkSubmitTokenSource::GspRpc
            );
        }
    }

    #[test]
    fn gb202_doorbell_bit30_fast_ctrl_fallback_and_class_engineid() {
        // Blackwell GB100 (0x1a) and GB202 (0x1b) disable GA100 global-CHID doorbell fast path
        // so workSubmitToken comes from GSP-RM under bUsePerRunlistChram = NV_TRUE.
        assert!(!supports_ga100_doorbell_fast_path(0x1a00_00a1));
        assert!(!supports_ga100_doorbell_fast_path(0x1b20_00a1));
        assert!(supports_ga100_doorbell_fast_path(0x1700_00a1));
        assert!(supports_ga100_doorbell_fast_path(0x1800_00a1));
        assert!(supports_ga100_doorbell_fast_path(0x1940_00a1));
        assert!(!supports_ga100_doorbell_fast_path(0x1700_01a1)); // arch bit8 set -> 0x37

        // GB202 workSubmitToken encodes bit 30 RUNLIST_DOORBELL_ENABLE = 1 << 30.
        assert!(uses_gb202_work_submit_token(0x1b20_00a1));
        assert!(!uses_gb202_work_submit_token(0x1a00_00a1));
        assert!(!uses_gb202_work_submit_token(0x1700_00a1));
        let tok = encode_gb202_work_submit_token(0x0c, 0x005);
        assert_eq!(tok, 0x400c_0005);
        assert_ne!(tok & GB202_WORK_SUBMIT_TOKEN_RUNLIST_DOORBELL_ENABLE, 0);
        assert_eq!(decode_ga100_work_submit_token(tok), (0x0c, 0x005));
        assert_eq!(
            encode_work_submit_token_for_boot0(0x1b20_00a1, 0x01, 0x000),
            0x4001_0000
        );
        assert_eq!(
            encode_work_submit_token_for_boot0(0x1700_00a1, 0x01, 0x000),
            0x0001_0000
        );

        // 0x906f_0101 descendant resolution for GB202 0xCEC0, 0xCE97, 0xCD40, 0xCAB5.
        assert_eq!(resolve_descendant_engine_id(0xcec0, &[]), Some(NV2080_ENGINE_TYPE_GR0));
        assert_eq!(resolve_descendant_engine_id(0xce97, &[]), Some(NV2080_ENGINE_TYPE_GR0));
        assert_eq!(resolve_descendant_engine_id(0xcd40, &[]), Some(NV2080_ENGINE_TYPE_GR0));
        assert_eq!(resolve_descendant_engine_id(0xcd97, &[]), Some(NV2080_ENGINE_TYPE_GR0));
        let mut ce_params = [0u8; 8];
        wr_u32(&mut ce_params, 0, 1); // VERSION_1
        wr_u32(&mut ce_params, 4, NV2080_ENGINE_TYPE_COPY0 + 3);
        assert_eq!(
            resolve_descendant_engine_id(0xcab5, &ce_params),
            Some(NV2080_ENGINE_TYPE_COPY0 + 3)
        );

        // Exec 0x906f_0101 locally for tracked GB202 compute + CE descendants.
        let mut st = CpuRmFastCtrlState::new();
        assert!(st.track_descendant(0xc1d0_0001, 0x5c00_0010, 0x5c00_0011, 0x0401, 0xcec0, 1));
        assert!(st.track_descendant(0xc1d0_0001, 0x5c00_0010, 0x5c00_0012, 0x0401, 0xcab5, 0x0c));
        let mut p = [0u8; 16];
        wr_u32(&mut p, 0, 0x5c00_0011);
        assert_eq!(
            st.exec_get_class_engineid(0xc1d0_0001, 0x5c00_0010, 0x0401, &mut p),
            Some((status::OK, 1))
        );
        assert_eq!((rd_u32(&p, 4), rd_u32(&p, 8), rd_u32(&p, 12)), (0xcec0, 0xcec0, 1));
        wr_u32(&mut p, 0, 0x5c00_0012);
        assert_eq!(
            st.exec_get_class_engineid(0xc1d0_0001, 0x5c00_0010, 0x0401, &mut p),
            Some((status::OK, 0x0c))
        );
        assert_eq!((rd_u32(&p, 4), rd_u32(&p, 8), rd_u32(&p, 12)), (0xcab5, 0xcab5, 0x0c));
    }

    #[test]
    fn gb202_leg2_work_submit_token_vectors_and_doorbell_gating() {
        use crate::rmapi::gsp_route::{
            decode_ga100_work_submit_token, encode_work_submit_token_for_boot,
        };

        let gb202_boot0 = 0u32;
        let gb202_boot42 = 0x1b2a_1000u32;
        let ga100_boot0 = 0x1700_00a1u32;

        // GB202 leg-2 doorbell vectors: bit 30 (RUNLIST_DOORBELL_ENABLE) must be set.
        for &(rl, chid, expected_gb202, expected_ga100) in &[
            (0u32, 0u32, 0x4000_0000u32, 0x0000_0000u32),
            (0u32, 5u32, 0x4000_0005u32, 0x0000_0005u32),
            (1u32, 0x2fu32, 0x4001_002fu32, 0x0001_002fu32),
            (2u32, 0x49u32, 0x4002_0049u32, 0x0002_0049u32),
        ] {
            let tok_bw = encode_work_submit_token_for_boot(gb202_boot0, gb202_boot42, rl, chid);
            let tok_ga = encode_work_submit_token_for_boot(ga100_boot0, 0, rl, chid);
            assert_eq!(tok_bw, expected_gb202);
            assert_eq!(tok_ga, expected_ga100);
            assert_eq!(decode_ga100_work_submit_token(tok_bw), (rl, chid));
            assert_eq!(decode_ga100_work_submit_token(tok_ga), (rl, chid));
        }

        // Doorbell fast path (and perf ChID reservation / token caching) is enabled on GA100
        // and disabled on GB202 (per-runlist CHRAM).
        assert!(!supports_ga100_doorbell_fast_path_for_boot(gb202_boot0, gb202_boot42));
        assert!(supports_ga100_doorbell_fast_path_for_boot(ga100_boot0, 0));
        assert_eq!(
            WorkSubmitTokenSource::pick(false, false, false),
            WorkSubmitTokenSource::GspRpc
        );
    }
    #[test]
    fn fast_ctrl_hwm_grows_reuses_holes_and_trims_to_zero() {
        let mut st = CpuRmFastCtrlState::new();
        let client = 0xc1d0_0001u32;
        for gpu in 1u32..=8 {
            let dev = 0x5c00_0000 | gpu;
            for t in 0u32..40 {
                let tsg = (gpu << 16) | 0x4000 | (t + 1);
                assert!(st.track_tsg(client, tsg, gpu, dev, 1));
                for c in 0u32..2 {
                    let ch = (gpu << 16) | 0x8000 | (t * 2 + c + 1);
                    assert!(st.track_channel(client, ch, gpu, tsg, dev, t * 2 + c + 1, 0, true, false, false, true));
                    let desc = (gpu << 16) | 0xa000 | (t * 2 + c + 1);
                    assert!(st.track_descendant(client, ch, desc, gpu, 0xc6c0, 1));
                }
            }
        }
        assert_eq!(st.tsgs_hwm, 8 * 40);
        assert_eq!(st.channels_hwm, 8 * 80);
        assert_eq!(st.descendants_hwm, 8 * 80);

        // Remove middle channel + descendant, verify hole reuse keeps HWM stable.
        let mid_ch = (4u32 << 16) | 0x8000 | 10;
        st.remove_object(client, mid_ch, true);
        assert_eq!(st.channels_hwm, 8 * 80);
        assert!(st.track_channel(client, 0x7777_0001, 4, 0, 0x5c00_0004, 99, 0, true, false, false, true));
        assert_eq!(st.channels_hwm, 8 * 80);

        // Purge GPU 8 trims tail HWMs.
        st.purge_gpu(8);
        assert_eq!(st.tsgs_hwm, 7 * 40);
        assert_eq!(st.channels_hwm, 7 * 80);
        assert_eq!(st.descendants_hwm, 7 * 80);

        // Remove client trims all HWMs back to 0.
        st.remove_client(client, &[]);
        assert_eq!(st.tsgs_hwm, 0);
        assert_eq!(st.channels_hwm, 0);
        assert_eq!(st.descendants_hwm, 0);
    }

}
