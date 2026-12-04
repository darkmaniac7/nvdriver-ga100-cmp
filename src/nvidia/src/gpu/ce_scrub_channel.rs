//! Host-testable layout, RM parameter encoders and memset planning for the kernel-owned
//! physical-mode copy-engine VRAM scrubber (`kernel/ce_scrub.rs`) and its background rounds
//! (`kernel/vram_scrub_bg.rs`).
//!
//! Stock 580.178.04 scrubs freed VRAM of a GSP-RM GPU from CPU-side kernel RM with a
//! physical-mode CeUtils channel (`mem_scrub.c`, `ce_utils.c:163-306`); on GA100 that is
//! `AMPERE_CHANNEL_GPFIFO_A` + `AMPERE_DMA_COPY_A` with kernel privilege on the first async
//! copy engine (COPY2 on the CMP 170HX). nvidia_rs builds the same kind of channel as one
//! persistent kernel GSP-RM client per GPU, reusing the golden-context client sequence that
//! already runs on this firmware (`rmapi_node.rs` `gsp_ensure_golden_ctx`): `NV01_ROOT`,
//! `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, an externally owned `FERMI_VASPACE_A` whose page tree
//! the CPU builds in sysmem, and then one lane per eligible async copy engine: a
//! `KEPLER_CHANNEL_GROUP_A` with promoted fault method buffers, a sysmem USERD page and the
//! channel with `internalFlags` `PRIVILEGE_KERNEL`, plus what stock UVM kernel CE channels add
//! (`nv_gpu_ops.c:6171-6258`): the copy object, `GPFIFO_SCHEDULE`, the work-submit token and
//! the usermode doorbell. Lanes sit on logical copy engines whose physical copy engines
//! (`NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK`) are disjoint, never on a GRCE
//! ([`select_scrub_lanes`]); stock UVM puts kernel channels on all of COPY2..9 of this board.
//!
//! Each lane's pushbuffer, GPFIFO and both semaphores share one [`SCRUB_RING_BYTES`] ring of
//! one coherent sysmem buffer mapped at [`SCRUB_VA_BASE`] in the scrubber's VA space (the PB
//! VA stock CeUtils used on this board, above the server-managed `[4 GiB, 4.5 GiB)` range),
//! lane `k` at [`lane_ring_va`]. Each launch is one 128-byte pushbuffer block and one GPFIFO
//! entry, as in stock `ceutilsMemset`; a round is split into launches of at most
//! [`SCRUB_MAX_LAUNCH_BYTES`] (synchronous) or [`SCRUB_BG_LAUNCH_BYTES`] (background), the
//! first one `NON_PIPELINED`, the rest `PIPELINED`, and only the last one carries
//! `FLUSH_ENABLE` and the one-word CE semaphore release. Because every round starts
//! `NON_PIPELINED`, a lane's rounds complete in order and its semaphore payload gives
//! monotonic tickets ([`ScrubRing`]). Launches use 16-byte remap elements
//! ([`crate::uvm::pushbuffer::encode_ce_phys_memset_v16`]) instead of stock's 1-byte ones.
//!
//! The lane's TSG ([`encode_tsg_alloc`]) and channel ([`encode_channel_alloc`]) take the layout
//! of the GSP-RM ABI (`gsp_abi`), since `forward_escape` hands both to 615.71.09 GSP-RM
//! unchanged. Every other block the scrubber sends (device, subdevice, VA space, page
//! directory, fault method buffers, interleave level, CE caps and PCE mask, USERD
//! registration, copy object, schedule, work-submit token, stop) has the same command, size
//! and field offsets in the stock 580.178.04 and 615.71.09 headers (GCC layout check of S13).

use crate::channels::{GpEntry, HostFormat};
use crate::gpu::gsp_cuda_mem_580::{
    write_mem_desc, ADDR_SYSMEM, CACHE_CACHED, NV_RAMIN_ALLOC_SIZE, NV_RAMIN_RAMFC_SIZE,
    NV_RAMUSERD_SIZE, NV_VASPACE_ALLOC_PARAMS_BYTES,
};
use crate::rmapi::gsp_route::{
    ChannelAllocLayout, FbScrubFate, TSG_ALLOC_PARAMS_BYTES_580, TSG_ALLOC_PARAMS_BYTES_615,
};
use crate::rmapi::server::{KERNEL_SCRUB_CLIENT_FIRST, KERNEL_SCRUB_CLIENT_LAST};
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gsp_boot::GspFirmwareChipFamily;
use crate::uvm::pushbuffer::{
    encode_ce_phys_memset_v16, encode_ce_phys_memset_v16_sem5c, sema_reached, CePhysMemsetV16,
    CE_MEMSET_V16_ELEMENT_BYTES, CE_PHYS_MEMSET_V16_MAX_WORDS, CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS,
};

/// Classes of the scrubber client (`cl0000.h`, `cl0080.h`, `cl2080.h`, `cl90f1.h`,
/// `cla06c.h`, `clc56f.h`, `clc6b5.h`).
pub const NV01_ROOT: u32 = 0x0000;
pub const NV01_DEVICE_0: u32 = 0x0080;
pub const NV20_SUBDEVICE_0: u32 = 0x2080;
pub const FERMI_VASPACE_A: u32 = 0x90f1;
pub const KEPLER_CHANNEL_GROUP_A: u32 = 0xa06c;
pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xc56f;
pub const AMPERE_DMA_COPY_A: u32 = 0xc6b5;
pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xca6f;
pub const BLACKWELL_DMA_COPY_B: u32 = 0xcab5;
/// `NV01_MEMORY_LIST_SYSTEM`, the class sysmem USERD is registered with (`ALLOC_MEMORY`).
pub const NV01_MEMORY_LIST_SYSTEM: u32 = 0x0081;

/// `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` (`ctrl2080ce.h`): `capsTbl[64][2]` + `u64 present`.
pub const CMD_CE_GET_ALL_CAPS: u32 = 0x2080_2a0a;
/// `NV2080_CTRL_CMD_CE_GET_ALL_PHYSICAL_CAPS` (`ctrl2080ce.h`): same 136-byte layout, used on
/// Blackwell before stripping stubbed LCEs.
pub const CMD_CE_GET_ALL_PHYSICAL_CAPS: u32 = 0x2080_2a0b;
pub const CE_GET_ALL_CAPS_BYTES: usize = 136;
/// Bit 30 (`RUNLIST_DOORBELL_ENABLE`) required in GB202 work-submit tokens (`0x400d_xxxx`).
pub const GB202_DOORBELL_TOKEN_BIT30: u32 = 1 << 30;
/// `NV2080_CTRL_CE_CAPS_CE_GRCE` (`0:0x01`): the CE is synchronous with GR.
pub const CE_CAPS_GRCE: u8 = 0x01;
/// `NVA06F_CTRL_CMD_GPFIFO_SCHEDULE` (`ctrla06f.h`): `{bEnable, bSkipSubmit, bSkipEnable}`.
pub const CMD_GPFIFO_SCHEDULE: u32 = 0xa06f_0103;
pub const GPFIFO_SCHEDULE_BYTES: usize = 3;
/// `NVA06F_CTRL_CMD_STOP_CHANNEL` (`ctrla06fgpfifo.h:237`): `{bImmediate}`.
pub const CMD_STOP_CHANNEL: u32 = 0xa06f_0112;
/// `NVB0B5_ALLOCATION_PARAMETERS` (`clb0b5sw.h`): `{version, engineType}`.
pub const COPY_ALLOC_PARAMS_BYTES: usize = 8;
pub const COPY_ALLOC_VERSION_1: u32 = 1;

/// `NV2080_ENGINE_TYPE_COPY0` (`cl2080_notification.h`); `COPY(n) = COPY0 + n` for `n < 10`,
/// where `RM_ENGINE_TYPE_COPYn` has the same value (`gpu_engine_type.h:43-45`).
pub const NV2080_ENGINE_TYPE_COPY0: u32 = 0x9;
/// Logical copy engines considered (GA100 has COPY0..COPY9).
pub const SCRUB_MAX_LCE: u32 = 10;
/// The copy engine stock's physical CeUtils used on this board (`eng=11`), used when the caps
/// query fails.
pub const SCRUB_FALLBACK_CE: u32 = 2;

/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` (`ctrl2080ce.h:146-170`): `{ceEngineType, pceMask}`,
/// the physical copy engines behind one logical copy engine. Not privileged, routed to GSP-RM
/// (stock 580 answered `1 << k` for COPYk on the CMP 170HX).
pub const CMD_CE_GET_CE_PCE_MASK: u32 = 0x2080_2a02;
pub const CE_GET_CE_PCE_MASK_BYTES: usize = 8;
/// `NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL` (`ctrla06c.h:238-278`): `{tsgInterleaveLevel}`.
pub const CMD_TSG_SET_INTERLEAVE_LEVEL: u32 = 0xa06c_0107;
pub const TSG_SET_INTERLEAVE_LEVEL_BYTES: usize = 4;
/// `NVA06C_CTRL_INTERLEAVE_LEVEL_LOW`: a scrubber TSG gets the smallest share of its runlist.
pub const TSG_INTERLEAVE_LEVEL_LOW: u32 = 0;
/// Copy-engine lanes (one kernel channel each) the scrubber of one GPU builds at most.
pub const SCRUB_MAX_LANES: usize = 8;
/// Logical copy engines a lane may use by default (module parameter `vram_scrub_ce_mask`):
/// COPY2..COPY9. A GRCE is never used, whatever the mask says.
pub const SCRUB_DEFAULT_CE_MASK: u32 = 0x3fc;

/// `NV2080_ENGINE_TYPE_COPY(ce)`.
#[inline]
pub const fn copy_engine_type(ce: u32) -> u32 {
    NV2080_ENGINE_TYPE_COPY0 + ce
}

/// Client handles of the scrubber clients: `slot * 8 + attempt` above
/// [`KERNEL_SCRUB_CLIENT_FIRST`] (an attempt moves on when GSP-RM already has that handle).
pub const SCRUB_CLIENT_SLOTS: u32 = 8;
pub const SCRUB_CLIENT_ATTEMPTS: u32 = 8;

/// GSP-RM client handle of scrubber `slot`, `attempt`.
#[inline]
pub const fn scrub_client_handle(slot: u32, attempt: u32) -> u32 {
    KERNEL_SCRUB_CLIENT_FIRST
        + (slot % SCRUB_CLIENT_SLOTS) * SCRUB_CLIENT_ATTEMPTS
        + (attempt % SCRUB_CLIENT_ATTEMPTS)
}

const _: () = assert!(
    scrub_client_handle(SCRUB_CLIENT_SLOTS - 1, SCRUB_CLIENT_ATTEMPTS - 1)
        == KERNEL_SCRUB_CLIENT_LAST
);

/// Object handles inside a scrubber client (the namespace is the client's own): the device,
/// subdevice and VA space all lanes share, and per lane ([`h_tsg`], [`h_userd`],
/// [`h_channel`], [`h_copy`]).
pub const H_DEVICE: u32 = 0x5c5c_0001;
pub const H_SUBDEVICE: u32 = 0x5c5c_0002;
pub const H_VASPACE: u32 = 0x5c5c_0003;

/// Handle `n` of lane `lane`: `0x5c5c_1000 + (lane << 4) + n`.
#[inline]
const fn lane_handle(lane: usize, n: u32) -> u32 {
    0x5c5c_1000 + (((lane % SCRUB_MAX_LANES) as u32) << 4) + n
}

/// TSG of lane `lane` (on its copy engine, in the shared VA space).
#[inline]
pub const fn h_tsg(lane: usize) -> u32 {
    lane_handle(lane, 4)
}

/// `NV01_MEMORY_LIST_SYSTEM` object of lane `lane`'s USERD page.
#[inline]
pub const fn h_userd(lane: usize) -> u32 {
    lane_handle(lane, 5)
}

/// `AMPERE_CHANNEL_GPFIFO_A` channel of lane `lane`.
#[inline]
pub const fn h_channel(lane: usize) -> u32 {
    lane_handle(lane, 6)
}

/// `AMPERE_DMA_COPY_A` object of lane `lane`.
#[inline]
pub const fn h_copy(lane: usize) -> u32 {
    lane_handle(lane, 7)
}

/// `NV_VASPACE_ALLOCATION_PARAMETERS.flags` the golden VA space starts from:
/// `IS_EXTERNALLY_OWNED | ENABLE_PAGE_FAULTING`. Like every space sent to GSP-RM it goes there
/// without `ENABLE_PAGE_FAULTING` unless `gsp_vas_replay` ([`encode_vaspace_alloc`]), so a fault
/// of the scrubber channel is non-replayable and GSP-RM RCs it, as for stock CeUtils, whose
/// channels use RM's internal (not fault-capable) VA space. The internal VA space runs on GA100 with
/// `IS_EXTERNALLY_OWNED` alone and `SET_PAGE_DIRECTORY`.
pub const SCRUB_VASPACE_FLAGS: u32 = 0x48;
/// `NV_VASPACE_ALLOCATION_PARAMETERS.vaSize` of the golden VA space.
pub const SCRUB_VASPACE_SIZE: u64 = 0x0001_ffff_ffff_f000;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY.numEntries` of the golden VA space on MMU V2 (PDE3).
pub const SCRUB_PDB_ENTRIES: u32 = 4;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY.numEntries` on MMU V3 (57-bit 6-level PDE4 root).
pub const SCRUB_PDB_ENTRIES_MMU_V3: u32 = crate::uvm::mmu_v3::ROOT_PDE4_ENTRIES;
/// Largest pushbuffer block on GA100 (`AMPERE_CHANNEL_GPFIFO_A`, 24 words = 96 bytes).
pub const SCRUB_PB_BLOCK_MAX_WORDS_GA100: usize = CE_PHYS_MEMSET_V16_MAX_WORDS;
/// Largest pushbuffer block across GA100 (24 words) and GB202 (25 words = 100 bytes <= 128 bytes).
pub const SCRUB_PB_BLOCK_MAX_WORDS: usize = CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS;
/// `NV_PMC_BOOT_42` implementation ID of GB202 (`0x1b2` -> implementation `0x2`).
pub const GB202_CHIP_IMPLEMENTATION: u32 = 0x2;

/// Classification of a `NV_VIRTUAL_FUNCTION_TIME_0` (`0x00bb_0080`) BAR0 read before posting a
/// GB202 usermode doorbell write.
///
/// `TIME_0` (`NV_VIRTUAL_FUNCTION_TIME_0_NSEC 31:5`, `gb100/dev_vm.h:616-617`) is a free-running
/// 32-bit nanosecond counter (32 ns granularity, bits `[4:0] == 0`, wrapping every 4.295 s). It
/// can never legally read `0xffff_ffff` (link down / PCIe fault) or any `0xbad0_0000..=0xbadf_ffff`
/// value with low bits `[4:0]` non-zero (PRI fault signature), whereas it legally sweeps
/// `0xbad0_0000..=0xbadf_ffe0` (step `0x20`) for 1.05 ms every 4.295 s. Those aligned values
/// collide with NVIDIA's `0xbad0_0000..=0xbadf_ffff` PRI-fault band and must be disambiguated
/// against static `NV_PMC_BOOT_42` (`0x0000_0a00`) before refusing the doorbell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellTime0Verdict {
    /// Normal live `TIME_0` value; doorbell write may proceed with no extra BAR0 reads.
    Live,
    /// PCI read error, `0xffff_ffff` (link down), or a `0xbad0_0000..=0xbadf_ffff` PRI fault
    /// value whose low bits `[4:0]` are non-zero; refuse immediately.
    Dead,
    /// `TIME_0` landed on a 32 ns aligned value in `0xbad0_0000..=0xbadf_ffe0`; read
    /// `NV_PMC_BOOT_42` and pass it to [`doorbell_boot42_confirms_live`] to tell a live
    /// timestamp wrap from a real PRI fault.
    VerifyBoot42,
}

/// Non-zero refusal reason codes returned by `gsp_bringup::ring_usermode_doorbell_checked`
/// and logged as the detail word of event 17 (`LOG_LANE_FAILED`, `why::DOORBELL`).
pub mod doorbell_refuse {
    pub const INVALID_ARGS: u32 = 1;
    pub const NO_SESSION: u32 = 2;
    pub const INACTIVE_OR_SHUTDOWN: u32 = 3;
    pub const GENERATION_MISMATCH: u32 = 4;
    pub const FATAL_SESSION: u32 = 5;
    pub const UNSUPPORTED_FAMILY: u32 = 6;
    pub const GB202_OPT_IN_OFF: u32 = 7;
    pub const CHIP_IMPL_MISMATCH: u32 = 8;
    pub const BOOT_DEAD: u32 = 9;
    pub const TIME0_READ_ERR: u32 = 10;
    pub const TIME0_ALL_ONES: u32 = 11;
    pub const BOOT42_READ_ERR: u32 = 12;
    pub const BOOT42_MISMATCH: u32 = 13;
    pub const WRITE_ERR: u32 = 14;
    /// `TIME_0` landed in `0xbad0_0000..=0xbadf_ffff` with low bits `[4:0]` non-zero (cannot be
    /// a live `NV_VIRTUAL_FUNCTION_TIME_0_NSEC` 31:5 counter value).
    pub const TIME0_BAD_PRI: u32 = 15;
}

/// Classifies a BAR0 read `(rc, time0)` of `NV_VIRTUAL_FUNCTION_TIME_0` (`0x00bb_0080`).
#[inline]
pub const fn classify_doorbell_time0(rc: i32, time0: u32) -> DoorbellTime0Verdict {
    if rc != 0 || time0 == u32::MAX {
        DoorbellTime0Verdict::Dead
    } else if crate::gpu::chip_arch::is_bad_bar0_val(time0) {
        if (time0 & 0x1f) != 0 {
            DoorbellTime0Verdict::Dead
        } else {
            DoorbellTime0Verdict::VerifyBoot42
        }
    } else {
        DoorbellTime0Verdict::Live
    }
}

/// Disambiguates [`DoorbellTime0Verdict::VerifyBoot42`] using a BAR0 read `(rc, boot42)` of
/// static `NV_PMC_BOOT_42` (`0x0000_0a00`) compared against the session's `expected_boot42`.
/// Returns `true` only when the read succeeded, `expected_boot42 != 0`, `boot42` is not a bad
/// BAR0 value, and `boot42 == expected_boot42`.
#[inline]
pub const fn doorbell_boot42_confirms_live(rc: i32, boot42: u32, expected_boot42: u32) -> bool {
    rc == 0
        && expected_boot42 != 0
        && !crate::gpu::chip_arch::is_bad_bar0_val(boot42)
        && boot42 == expected_boot42
}

/// Chip-specific parameters for the kernel CE scrubber (`GA100` vs opt-in `GB202`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubChipProfile {
    pub channel_class: u32,
    pub ce_class: u32,
    pub mmu_v3: bool,
    pub per_runlist_chram: bool,
    pub require_doorbell_bit30: bool,
    pub allow_copy2_fallback: bool,
    pub allow_unknown_pce_fallback: bool,
    pub use_blackwell_ce_caps: bool,
    pub use_host_sem_5c: bool,
    pub userd_has_gp_get: bool,
    pub readback_gp_put: bool,
    pub evict_l2_on_sysmem_free: bool,
}

impl ScrubChipProfile {
    /// GA100 (`Ampere`) scrubber profile: 49-bit MMU V2, `0xc56f` / `0xc6b5`, global ChID pool,
    /// legacy `0x10..0x1c` host semaphore.
    pub const fn ga100() -> Self {
        Self {
            channel_class: AMPERE_CHANNEL_GPFIFO_A,
            ce_class: AMPERE_DMA_COPY_A,
            mmu_v3: false,
            per_runlist_chram: false,
            require_doorbell_bit30: false,
            allow_copy2_fallback: true,
            allow_unknown_pce_fallback: true,
            use_blackwell_ce_caps: false,
            use_host_sem_5c: false,
            userd_has_gp_get: true,
            readback_gp_put: false,
            evict_l2_on_sysmem_free: false,
        }
    }

    /// GB202 (`Blackwell2`, impl `0x2`) scrubber profile: 57-bit MMU V3 (`vaSize=0`,
    /// `numEntries=2`), `0xca6f` / `0xcab5`, per-runlist CHRAM, bit-30 doorbell token,
    /// `0x2080_2a0b` caps with stub stripping (no `COPY2` or unknown-PCE fallback), Hopper+
    /// `NVCA6F_SEM_ADDR_LO..SEM_EXECUTE` (`0x5c..0x6c`), no `USERD_GP_GET` dependency, and
    /// GPU L2 sysmem evict before freeing lane sysmem.
    pub const fn gb202() -> Self {
        Self {
            channel_class: BLACKWELL_CHANNEL_GPFIFO_B,
            ce_class: BLACKWELL_DMA_COPY_B,
            mmu_v3: true,
            per_runlist_chram: true,
            require_doorbell_bit30: true,
            allow_copy2_fallback: false,
            allow_unknown_pce_fallback: false,
            use_blackwell_ce_caps: true,
            use_host_sem_5c: true,
            userd_has_gp_get: false,
            readback_gp_put: true,
            evict_l2_on_sysmem_free: true,
        }
    }

    /// True only when `(gsp_family, arch_family, chip_impl)` identifies a discrete GB202 GPU
    /// (`GspFirmwareChipFamily::Gb20x`, `ArchFamily::Blackwell2`, `PMC_BOOT_42` impl `0x2`).
    #[inline]
    pub const fn is_gb202(
        gsp_family: GspFirmwareChipFamily,
        arch_family: Option<ArchFamily>,
        chip_impl: Option<u32>,
    ) -> bool {
        matches!(
            (gsp_family, arch_family, chip_impl),
            (
                GspFirmwareChipFamily::Gb20x,
                Some(ArchFamily::Blackwell2),
                Some(GB202_CHIP_IMPLEMENTATION)
            )
        )
    }

    /// Resolves the scrubber profile for `(gsp_family, arch_family, chip_impl)` when
    /// `gb202_enabled` reflects the `vram_scrub_ce_gb202` module parameter. Returns `None` for
    /// unsupported chips (including non-GB202 Blackwell2 dies such as GB203/GB205/GB206/GB207/
    /// GB20B, Rubin which shares `GspFirmwareChipFamily::Gb20x`, and GB202 while
    /// `vram_scrub_ce_gb202` is false).
    pub const fn for_chip(
        gsp_family: GspFirmwareChipFamily,
        arch_family: Option<ArchFamily>,
        chip_impl: Option<u32>,
        gb202_enabled: bool,
    ) -> Option<Self> {
        match gsp_family {
            GspFirmwareChipFamily::Ga100
                if matches!(arch_family, Some(ArchFamily::Ampere) | None) =>
            {
                Some(Self::ga100())
            }
            _ if gb202_enabled && Self::is_gb202(gsp_family, arch_family, chip_impl) => {
                Some(Self::gb202())
            }
            _ => None,
        }
    }

    /// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY.numEntries` for this profile's MMU format.
    #[inline]
    pub const fn pdb_entries(self) -> u32 {
        if self.mmu_v3 {
            SCRUB_PDB_ENTRIES_MMU_V3
        } else {
            SCRUB_PDB_ENTRIES
        }
    }

    /// Maximum pushbuffer block length in 32-bit words for this profile (24 on GA100, 25 on GB202).
    #[inline]
    pub const fn max_pb_block_words(self) -> usize {
        if self.use_host_sem_5c {
            SCRUB_PB_BLOCK_MAX_WORDS
        } else {
            SCRUB_PB_BLOCK_MAX_WORDS_GA100
        }
    }
}

/// `NV_CHANNEL_ALLOC_PARAMS.flags`: `NVOS04_FLAGS_PRIVILEGED_CHANNEL_TRUE` (5:5), as the golden
/// channel and stock CeUtils send; `CHANNEL_DENY_PHYSICAL_MODE_CE` (7:7) stays clear.
pub const SCRUB_CHANNEL_FLAGS: u32 = 1 << 5;
/// `NV_CHANNEL_ALLOC_PARAMS.internalFlags`: `PRIVILEGE_KERNEL` (1:0 = 2),
/// `ERROR_NOTIFIER_TYPE_NONE` (3:2 = 1), `ECC_ERROR_NOTIFIER_TYPE_NONE` (5:4 = 1)
/// (`g_kernel_channel_nvoc.h:181-194`). GSP-RM takes the physical-mode CE privilege from here.
pub const SCRUB_CHANNEL_INTERNAL_FLAGS: u32 = 0x16;

/// Coherent sysmem ring of one lane: pushbuffer blocks, GPFIFO, CE and host semaphore words.
/// Lane `k`'s ring is the `k`-th [`SCRUB_RING_BYTES`] of the scrubber's ring buffer, mapped at
/// [`lane_ring_va`]; the offsets below are inside one ring.
pub const SCRUB_VA_BASE: u64 = 0x1_2000_0000;
pub const SCRUB_PB_BLOCK_BYTES: u64 = 128;
pub const SCRUB_GPFIFO_ENTRIES: u32 = 128;
pub const SCRUB_PB_OFFSET: u64 = 0;
pub const SCRUB_GPFIFO_OFFSET: u64 = SCRUB_PB_BLOCK_BYTES * SCRUB_GPFIFO_ENTRIES as u64;
pub const SCRUB_CE_SEMA_OFFSET: u64 = SCRUB_GPFIFO_OFFSET + 8 * SCRUB_GPFIFO_ENTRIES as u64;
pub const SCRUB_HOST_SEMA_OFFSET: u64 = SCRUB_CE_SEMA_OFFSET + 0x10;
pub const SCRUB_RING_BYTES: u64 = 0x5000;
/// Lane 0's GPFIFO and semaphores ([`lane_gpfifo_va`], [`lane_ce_sema_va`],
/// [`lane_host_sema_va`] for any lane).
pub const SCRUB_GPFIFO_VA: u64 = SCRUB_VA_BASE + SCRUB_GPFIFO_OFFSET;
pub const SCRUB_CE_SEMA_VA: u64 = SCRUB_VA_BASE + SCRUB_CE_SEMA_OFFSET;
pub const SCRUB_HOST_SEMA_VA: u64 = SCRUB_VA_BASE + SCRUB_HOST_SEMA_OFFSET;

const _: () = assert!(SCRUB_GPFIFO_ENTRIES.is_power_of_two());
const _: () = assert!(SCRUB_PB_BLOCK_BYTES >= 4 * CE_PHYS_MEMSET_V16_MAX_WORDS as u64);
const _: () = assert!(SCRUB_PB_BLOCK_BYTES >= 4 * SCRUB_PB_BLOCK_MAX_WORDS as u64);
const _: () = assert!(SCRUB_PDB_ENTRIES_MMU_V3 == 2);
const _: () = assert!(SCRUB_HOST_SEMA_OFFSET + 4 <= SCRUB_RING_BYTES);
const _: () = assert!(SCRUB_RING_BYTES % 0x1000 == 0);
// All rings of a scrubber lie in one 2 MiB page-directory span, below the 40-bit limit of the
// GPFIFO and host semaphore address fields.
const _: () = assert!(SCRUB_VA_BASE % (2 << 20) == 0);
const _: () = assert!(SCRUB_MAX_LANES as u64 * SCRUB_RING_BYTES <= 2 << 20);
const _: () = assert!(SCRUB_VA_BASE + SCRUB_MAX_LANES as u64 * SCRUB_RING_BYTES < 1 << 40);

/// Byte offset of lane `lane`'s ring in the scrubber's ring buffer.
#[inline]
pub const fn lane_ring_offset(lane: usize) -> u64 {
    (lane % SCRUB_MAX_LANES) as u64 * SCRUB_RING_BYTES
}

/// GPU VA of lane `lane`'s ring.
#[inline]
pub const fn lane_ring_va(lane: usize) -> u64 {
    SCRUB_VA_BASE + lane_ring_offset(lane)
}

/// Bytes of the ring buffer of a scrubber with `lanes` lanes (one page-tree mapping).
#[inline]
pub const fn rings_bytes(lanes: usize) -> u64 {
    let n = if lanes > SCRUB_MAX_LANES {
        SCRUB_MAX_LANES
    } else {
        lanes
    };
    n as u64 * SCRUB_RING_BYTES
}

/// GPU VA of lane `lane`'s GPFIFO.
#[inline]
pub const fn lane_gpfifo_va(lane: usize) -> u64 {
    lane_ring_va(lane) + SCRUB_GPFIFO_OFFSET
}

/// GPU VA of lane `lane`'s CE semaphore word (the round payload, released after a flush).
#[inline]
pub const fn lane_ce_sema_va(lane: usize) -> u64 {
    lane_ring_va(lane) + SCRUB_CE_SEMA_OFFSET
}

/// GPU VA of lane `lane`'s host semaphore word (released once a block was fetched).
#[inline]
pub const fn lane_host_sema_va(lane: usize) -> u64 {
    lane_ring_va(lane) + SCRUB_HOST_SEMA_OFFSET
}

/// USERD (`Nvc56fControl`, `clc56f.h`): `GPGet` (read only) and `GPPut`.
pub const USERD_GP_GET: u64 = 0x88;
pub const USERD_GP_PUT: u64 = 0x8c;
/// Bytes of the sysmem page registered as USERD.
pub const SCRUB_USERD_BYTES: u64 = 0x1000;

/// Largest launch, used by synchronous scrubs: bounds the time one launch holds a copy engine
/// that user work also uses (about 6.7 ms at 38 GB/s).
pub const SCRUB_MAX_LAUNCH_BYTES: u64 = 256 << 20;
/// Launches of one round (one GPFIFO kick, one semaphore wait).
pub const SCRUB_MAX_LAUNCHES_PER_ROUND: u64 = 64;
/// Largest memset submitted as one round with full-size launches.
pub const SCRUB_MAX_ROUND_BYTES: u64 = SCRUB_MAX_LAUNCHES_PER_ROUND * SCRUB_MAX_LAUNCH_BYTES;
const _: () = assert!(SCRUB_MAX_LAUNCHES_PER_ROUND < SCRUB_GPFIFO_ENTRIES as u64);

/// Launch size of background rounds (about 1.7 ms at 38 GB/s).
pub const SCRUB_BG_LAUNCH_BYTES: u64 = 64 << 20;
/// Largest background round: at most this many bytes in at most [`SCRUB_BG_ROUND_RANGES`]
/// ranges (`GspFbAllocator::claim_for_scrub`).
pub const SCRUB_BG_ROUND_BYTES: u64 = 128 << 20;
pub const SCRUB_BG_ROUND_RANGES: usize = 8;
/// GPFIFO entries one background round takes at most: every range starts a launch, and the
/// bytes add one per [`SCRUB_BG_LAUNCH_BYTES`].
pub const SCRUB_BG_ROUND_ENTRIES: u64 =
    SCRUB_BG_ROUND_BYTES / SCRUB_BG_LAUNCH_BYTES + SCRUB_BG_ROUND_RANGES as u64;
/// Background rounds a lane holds outstanding at most (one round of
/// [`SCRUB_BG_LAUNCH_BYTES`] when it is the only ready lane).
pub const SCRUB_BG_ROUNDS_PER_LANE: usize = 2;
/// Smallest part of a synchronous scrub split over several lanes ([`plan_parts`]).
pub const SCRUB_SYNC_MIN_PART_BYTES: u64 = 2 << 20;
// Two background rounds and a full synchronous round fit the GPFIFO together (127 usable).
const _: () = assert!(
    SCRUB_BG_ROUNDS_PER_LANE as u64 * SCRUB_BG_ROUND_ENTRIES + SCRUB_MAX_LAUNCHES_PER_ROUND
        < SCRUB_GPFIFO_ENTRIES as u64
);
const _: () = assert!(SCRUB_BG_LAUNCH_BYTES <= SCRUB_MAX_LAUNCH_BYTES);

/// Load-time self-test (phase A, every lane, every session): a 2 MiB chunk whose middle 1 MiB
/// is zeroed by the CE between two 512 KiB guard bands. The self-test memsets of the chunk use
/// [`SELFTEST_LAUNCH_BYTES`] launches, so the guard-band check also covers a multi-launch
/// round (pipelined launches, flush and semaphore on the last one only).
pub const SELFTEST_CHUNK_BYTES: u64 = 2 << 20;
pub const SELFTEST_GUARD_BYTES: u64 = 512 << 10;
pub const SELFTEST_BODY_BYTES: u64 = SELFTEST_CHUNK_BYTES - 2 * SELFTEST_GUARD_BYTES;
pub const SELFTEST_LAUNCH_BYTES: u64 = 256 << 10;
pub const SELFTEST_ALIGN: u64 = 2 << 20;
/// Bytes a sampled phase A readback checks on each side of each body edge
/// ([`selftest_sample_window`]).
pub const SELFTEST_EDGE_SAMPLE_BYTES: u64 = 64 << 10;
/// A sampled phase A readback also checks one 4 KiB window in every block of this size.
pub const SELFTEST_SAMPLE_BLOCK_BYTES: u64 = 64 << 10;
pub const SELFTEST_SAMPLE_WINDOW_BYTES: u64 = 0x1000;
/// Windows of a sampled phase A readback: the four edge samples, then one per block.
pub const SELFTEST_SAMPLE_WINDOWS: usize =
    4 + (SELFTEST_CHUNK_BYTES / SELFTEST_SAMPLE_BLOCK_BYTES) as usize;

/// Load-time self-test of the production launch size (phase B, once per module load and copy
/// engine): one chunk holds one body of [`SELFTEST_LARGE_BODY_BYTES`] per lane, each between
/// [`SELFTEST_LARGE_GUARD_BYTES`] guards ([`selftest_large_chunk_bytes`]), and every lane
/// zeroes its body with ONE launch, all lanes at once and then one lane alone, timed. BAR1
/// windows straddling both edges and the middle of each body ([`selftest_large_window_for`])
/// check it. Until it passed, a lane uses launches of at most [`SELFTEST_LAUNCH_BYTES`], the
/// size phase A verified; when the 256 MiB bodies do not fit, the test runs with
/// [`SELFTEST_LARGE_FALLBACK_BODY_BYTES`] and launches stay at that size.
pub const SELFTEST_LARGE_GUARD_BYTES: u64 = 1 << 20;
pub const SELFTEST_LARGE_BODY_BYTES: u64 = SCRUB_MAX_LAUNCH_BYTES;
pub const SELFTEST_LARGE_FALLBACK_BODY_BYTES: u64 = SCRUB_BG_LAUNCH_BYTES;
/// Phase B chunk of a single lane.
pub const SELFTEST_LARGE_CHUNK_BYTES: u64 = selftest_large_chunk_bytes(1, SELFTEST_LARGE_BODY_BYTES);
/// Half of a large-test BAR1 window: each window covers this much on both sides of a boundary.
pub const SELFTEST_WINDOW_BYTES: u64 = 0x1000;
/// Number of large-test BAR1 windows per body.
pub const SELFTEST_LARGE_WINDOWS: usize = 3;

/// Alignment of a range a caller asks the scrubber to zero (`ce_scrub::memset_zero`): the
/// CPU-RM VRAM allocator's page, the granularity of every extent it hands out
/// (`GspFbAllocator::alloc` rounds sizes and bases to 4 KiB).
pub const SCRUB_EXTENT_ALIGN: u64 = 0x1000;

/// Byte offset of pushbuffer block `slot` in the ring.
#[inline]
pub const fn pb_block_offset(slot: u32) -> u64 {
    SCRUB_PB_OFFSET + (slot % SCRUB_GPFIFO_ENTRIES) as u64 * SCRUB_PB_BLOCK_BYTES
}

/// GPU VA of lane 0's pushbuffer block `slot`.
#[inline]
pub const fn pb_block_va(slot: u32) -> u64 {
    lane_pb_block_va(0, slot)
}

/// GPU VA of lane `lane`'s pushbuffer block `slot`.
#[inline]
pub const fn lane_pb_block_va(lane: usize, slot: u32) -> u64 {
    lane_ring_va(lane) + pb_block_offset(slot)
}

/// Byte offset of GPFIFO entry `slot` in the ring.
#[inline]
pub const fn gpfifo_entry_offset(slot: u32) -> u64 {
    SCRUB_GPFIFO_OFFSET + (slot % SCRUB_GPFIFO_ENTRIES) as u64 * 8
}

#[inline]
fn wr_u32(out: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    let mut i = 0usize;
    while i < 4 {
        out[off + i] = b[i];
        i += 1;
    }
}

#[inline]
fn wr_u64(out: &mut [u8], off: usize, v: u64) {
    wr_u32(out, off, v as u32);
    wr_u32(out, off + 4, (v >> 32) as u32);
}

#[inline]
fn rd_u64(buf: &[u8], off: usize) -> u64 {
    let mut v = 0u64;
    let mut i = 0usize;
    while i < 8 {
        v |= u64::from(buf[off + i]) << (8 * i);
        i += 1;
    }
    v
}

/// Zeroes `buf` with byte stores the compiler keeps as a loop (no `memset` call in the
/// kernel object).
#[inline(never)]
pub fn zero_params(buf: &mut [u8]) {
    let mut i = 0usize;
    while i < buf.len() {
        buf[i] = core::hint::black_box(0u8);
        i += 1;
    }
}

/// `NV0080_ALLOC_PARAMETERS` (0x38 bytes) with `hClientShare = client`, as the golden client.
pub fn encode_device_alloc(out: &mut [u8], client: u32) -> bool {
    if out.len() < 0x38 {
        return false;
    }
    zero_params(&mut out[..0x38]);
    wr_u32(out, 0x04, client);
    true
}

/// `NV_VASPACE_ALLOCATION_PARAMETERS` (0x38 bytes) of the scrubber VA space, with the flags
/// GSP-RM gets for [`SCRUB_VASPACE_FLAGS`] (`vaspace::gsp_forward_flags`; `replay` is the module
/// parameter `gsp_vas_replay`).
pub fn encode_vaspace_alloc(out: &mut [u8], replay: bool, mmu_v3: bool) -> bool {
    if out.len() < NV_VASPACE_ALLOC_PARAMS_BYTES {
        return false;
    }
    zero_params(&mut out[..NV_VASPACE_ALLOC_PARAMS_BYTES]);
    wr_u32(
        out,
        0x04,
        crate::rmapi::vaspace::gsp_forward_flags(SCRUB_VASPACE_FLAGS, replay),
    );
    // On MMU V3 (57-bit 6-level PDE4 root), pass vaSize=0 so GSP-RM allows the full 57-bit
    // vaLimitMax required by SET_PAGE_DIRECTORY(numEntries=2), matching gsp_ensure_golden_ctx.
    wr_u64(out, 0x08, if mmu_v3 { 0 } else { SCRUB_VASPACE_SIZE });
    true
}

/// Bytes of `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` in the GSP-RM ABI (`nvos.h`, GCC): 0x14
/// on 580.178.04; 0x1c on 615.71.09 (`is_615`), which appends `reserved@0x14` and
/// `internalFlags@0x18`. The fields ahead of them keep their offsets.
#[inline]
pub const fn tsg_alloc_bytes(is_615: bool) -> usize {
    if is_615 {
        TSG_ALLOC_PARAMS_BYTES_615
    } else {
        TSG_ALLOC_PARAMS_BYTES_580
    }
}

/// `NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS` of a lane's TSG in the GSP-RM ABI (`is_615`:
/// 615.71.09, else 580.178.04): `hVASpace@0x08`, `engineType@0x0c`, everything else 0. On
/// 615 that leaves `internalFlags@0x18` 0 (`TSG_ID_VALID` clear), so GSP-RM picks the TSG ID
/// itself (`kernel_channel_group_api.c:273-281`), as it does for the golden TSG. Returns the
/// bytes to send ([`tsg_alloc_bytes`]), or `None` when `out` is shorter.
pub fn encode_tsg_alloc(
    out: &mut [u8],
    h_vaspace: u32,
    engine_type: u32,
    is_615: bool,
) -> Option<usize> {
    let n = tsg_alloc_bytes(is_615);
    if out.len() < n {
        return None;
    }
    zero_params(&mut out[..n]);
    wr_u32(out, 0x08, h_vaspace);
    wr_u32(out, 0x0c, engine_type);
    Some(n)
}

/// `NV2080_CTRL_CE_GET_CE_PCE_MASK_PARAMS` asking for the PCE mask of copy engine `ce`.
pub fn encode_ce_pce_mask_query(out: &mut [u8], ce: u32) -> bool {
    if out.len() < CE_GET_CE_PCE_MASK_BYTES || ce >= SCRUB_MAX_LCE {
        return false;
    }
    zero_params(&mut out[..CE_GET_CE_PCE_MASK_BYTES]);
    wr_u32(out, 0, copy_engine_type(ce));
    true
}

/// `pceMask` of a `NV2080_CTRL_CE_GET_CE_PCE_MASK_PARAMS` reply.
pub fn decode_ce_pce_mask(buf: &[u8]) -> Option<u32> {
    if buf.len() < CE_GET_CE_PCE_MASK_BYTES {
        return None;
    }
    Some(u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]))
}

/// `NVA06C_CTRL_INTERLEAVE_LEVEL_PARAMS` `{tsgInterleaveLevel = level}`.
pub fn encode_tsg_interleave_level(out: &mut [u8], level: u32) -> bool {
    if out.len() < TSG_SET_INTERLEAVE_LEVEL_BYTES {
        return false;
    }
    wr_u32(out, 0, level);
    true
}

/// Physical addresses and handles of one scrubber lane's channel memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubChannelAlloc {
    pub h_userd: u32,
    pub engine_type: u32,
    /// GPU VA of the lane's GPFIFO ([`lane_gpfifo_va`]).
    pub gpfifo_va: u64,
    /// Instance block (`instanceMem`, RAMFC at its start), sysmem.
    pub inst_phys: u64,
    /// USERD page, sysmem.
    pub userd_phys: u64,
    /// Fault method buffer (`mthdbufMem`), sysmem.
    pub mthd_phys: u64,
    pub mthd_bytes: u64,
}

/// `NV_CHANNEL_ALLOC_PARAMS` of a scrubber lane's channel in the GSP-RM ABI's layout
/// ([`ChannelAllocLayout`]: 0x170 bytes on 580.178.04; 0x178 on 615.71.09 (`is_615`), whose
/// `hHandleVASpace@0x20` moves `hUserdMemory` 4 bytes and every field from `userdOffset` on 8
/// bytes): the golden channel's fields (`gsp_ensure_golden_ctx` step 8) with a mapped GPFIFO,
/// the copy engine type and no error notifier. `hVASpace` stays 0, since a channel in a TSG
/// uses the TSG's VA space, and so does 615's `hHandleVASpace`, which stock 615 never forwards
/// to GSP-RM (`_kchannelSendChannelAllocRpc`). Returns the bytes to send, or `None` when
/// `out` is shorter or the lane has no method buffer.
pub fn encode_channel_alloc(out: &mut [u8], p: &ScrubChannelAlloc, is_615: bool) -> Option<usize> {
    let l: &ChannelAllocLayout = if is_615 {
        &ChannelAllocLayout::R615
    } else {
        &ChannelAllocLayout::R580
    };
    if out.len() < l.size || p.mthd_bytes == 0 {
        return None;
    }
    zero_params(&mut out[..l.size]);
    // gpFifoOffset, gpFifoEntries and flags lie ahead of 615's hHandleVASpace.
    wr_u64(out, 0x08, p.gpfifo_va);
    wr_u32(out, 0x10, SCRUB_GPFIFO_ENTRIES);
    wr_u32(out, 0x14, SCRUB_CHANNEL_FLAGS);
    wr_u32(out, l.h_userd_memory, p.h_userd);
    wr_u32(out, l.engine_type, p.engine_type);
    write_mem_desc(
        out,
        l.instance_mem,
        p.inst_phys,
        NV_RAMIN_ALLOC_SIZE,
        ADDR_SYSMEM,
        CACHE_CACHED,
    );
    write_mem_desc(
        out,
        l.userd_mem,
        p.userd_phys,
        NV_RAMUSERD_SIZE,
        ADDR_SYSMEM,
        CACHE_CACHED,
    );
    write_mem_desc(
        out,
        l.ramfc_mem,
        p.inst_phys,
        NV_RAMIN_RAMFC_SIZE,
        ADDR_SYSMEM,
        CACHE_CACHED,
    );
    write_mem_desc(
        out,
        l.mthdbuf_mem,
        p.mthd_phys,
        p.mthd_bytes,
        ADDR_SYSMEM,
        CACHE_CACHED,
    );
    wr_u32(out, l.internal_flags, SCRUB_CHANNEL_INTERNAL_FLAGS);
    Some(l.size)
}

/// `NVB0B5_ALLOCATION_PARAMETERS` `{version 1, engineType}`.
pub fn encode_copy_alloc(out: &mut [u8], engine_type: u32) -> bool {
    if out.len() < COPY_ALLOC_PARAMS_BYTES {
        return false;
    }
    wr_u32(out, 0, COPY_ALLOC_VERSION_1);
    wr_u32(out, 4, engine_type);
    true
}

/// `NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS` `{bEnable = 1, bSkipSubmit = 0, bSkipEnable = 0}`.
pub fn encode_gpfifo_schedule(out: &mut [u8]) -> bool {
    if out.len() < GPFIFO_SCHEDULE_BYTES {
        return false;
    }
    out[0] = 1;
    out[1] = 0;
    out[2] = 0;
    true
}

/// The `present` mask of a `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` reply; a zero mask (GSP-RM leaves
/// it to CPU-RM, `kernel_ce_shared.c:317-335`) is rebuilt from the populated caps rows.
fn caps_present(caps: &[u8]) -> u64 {
    let mut present = rd_u64(caps, 128);
    if present == 0 {
        let mut i = 0usize;
        while i < 64 {
            if caps[2 * i] != 0 || caps[2 * i + 1] != 0 {
                present |= 1u64 << i;
            }
            i += 1;
        }
    }
    present
}

/// Picks the scrubber copy engine like stock `ceutilsGetFirstAsyncCe` (`ce_utils.c:46-84`):
/// the first CE that `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` reports present, is not a GRCE and has
/// a runlist (`has_runlist(engine_type)`). A zero `present` mask (GSP-RM leaves it to CPU-RM,
/// `kernel_ce_shared.c:317-335`) is rebuilt from the populated caps rows. Returns the CE index.
pub fn select_scrub_ce(caps: &[u8], mut has_runlist: impl FnMut(u32) -> bool) -> Option<u32> {
    if caps.len() < CE_GET_ALL_CAPS_BYTES {
        return None;
    }
    let present = caps_present(caps);
    let mut ce = 0u32;
    while ce < SCRUB_MAX_LCE {
        let row = 2 * ce as usize;
        if present & (1u64 << ce) != 0
            && caps[row] & CE_CAPS_GRCE == 0
            && has_runlist(copy_engine_type(ce))
        {
            return Some(ce);
        }
        ce += 1;
    }
    None
}

/// Picks the copy engines of the scrubber lanes, lowest CE first. A candidate is a CE that
/// `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` reports present (a zero `present` mask is rebuilt), that
/// is not a GRCE and that has a runlist (`has_runlist(engine_type)`); `pce_mask(ce)` (the
/// `NV2080_CTRL_CMD_CE_GET_CE_PCE_MASK` answer, `None` when the query failed) is asked once for
/// every candidate, in CE order, so the caller can log the whole LCE-to-PCE map. A candidate
/// becomes a lane when it is in `ce_mask`, its PCE mask is non-zero (a stubbed LCE has no PCE)
/// and shares no PCE with a lane picked before it, until `max_lanes` (at most
/// [`SCRUB_MAX_LANES`]) lanes are picked: two channels on one PCE would only share it. When
/// every query of a candidate in `ce_mask` failed, the PCE layout is unknown and exactly one
/// lane is built, on the first such candidate (stock's `ceutilsGetFirstAsyncCe` pick). Writes
/// `(ce, pce_mask)` of each lane into `out` (mask 0 when unknown) and returns how many.
pub fn select_scrub_lanes(
    caps: &[u8],
    ce_mask: u32,
    max_lanes: usize,
    has_runlist: impl FnMut(u32) -> bool,
    pce_mask: impl FnMut(u32) -> Option<u32>,
    out: &mut [(u32, u32); SCRUB_MAX_LANES],
) -> usize {
    select_scrub_lanes_inner(caps, ce_mask, max_lanes, true, has_runlist, pce_mask, out)
}

/// Profile-aware lane selection: identical to [`select_scrub_lanes`] except that profiles with
/// `allow_unknown_pce_fallback == false` (GB202) return 0 lanes instead of building a fallback
/// lane with PCE mask 0 when every in-mask PCE query returns `None`.
pub fn select_scrub_lanes_for_profile(
    profile: &ScrubChipProfile,
    caps: &[u8],
    ce_mask: u32,
    max_lanes: usize,
    has_runlist: impl FnMut(u32) -> bool,
    pce_mask: impl FnMut(u32) -> Option<u32>,
    out: &mut [(u32, u32); SCRUB_MAX_LANES],
) -> usize {
    select_scrub_lanes_inner(
        caps,
        ce_mask,
        max_lanes,
        profile.allow_unknown_pce_fallback,
        has_runlist,
        pce_mask,
        out,
    )
}

fn select_scrub_lanes_inner(
    caps: &[u8],
    ce_mask: u32,
    max_lanes: usize,
    allow_unknown_pce_fallback: bool,
    mut has_runlist: impl FnMut(u32) -> bool,
    mut pce_mask: impl FnMut(u32) -> Option<u32>,
    out: &mut [(u32, u32); SCRUB_MAX_LANES],
) -> usize {
    if caps.len() < CE_GET_ALL_CAPS_BYTES {
        return 0;
    }
    let max = if max_lanes < SCRUB_MAX_LANES {
        max_lanes
    } else {
        SCRUB_MAX_LANES
    };
    let present = caps_present(caps);
    let mut n = 0usize;
    let mut taken = 0u32;
    let mut first = None;
    let mut known = false;
    let mut ce = 0u32;
    while ce < SCRUB_MAX_LCE {
        let row = 2 * ce as usize;
        if present & (1u64 << ce) != 0
            && caps[row] & CE_CAPS_GRCE == 0
            && has_runlist(copy_engine_type(ce))
        {
            let mask = pce_mask(ce);
            if ce_mask & (1u32 << ce) != 0 {
                if first.is_none() {
                    first = Some(ce);
                }
                if let Some(m) = mask {
                    known = true;
                    if m != 0 && m & taken == 0 && n < max {
                        out[n] = (ce, m);
                        n += 1;
                        taken |= m;
                    }
                }
            }
        }
        ce += 1;
    }
    if n == 0 && !known && allow_unknown_pce_fallback && max != 0 {
        if let Some(ce) = first {
            out[0] = (ce, 0);
            n = 1;
        }
    }
    n
}

/// `true` when `[base, base + len)` is a non-empty, 16-byte aligned range inside
/// `[region_start, region_end)` (no overflow).
#[inline]
pub fn scrub_range_ok(base: u64, len: u64, region_start: u64, region_end: u64) -> bool {
    if len == 0 || region_end <= region_start {
        return false;
    }
    if (base | len) & (CE_MEMSET_V16_ELEMENT_BYTES - 1) != 0 {
        return false;
    }
    match base.checked_add(len) {
        Some(end) => base >= region_start && end <= region_end,
        None => false,
    }
}

/// [`scrub_range_ok`] for a range a caller asks to zero: also 4 KiB aligned at both ends
/// ([`SCRUB_EXTENT_ALIGN`]).
#[inline]
pub fn scrub_extent_ok(base: u64, len: u64, region_start: u64, region_end: u64) -> bool {
    (base | len) & (SCRUB_EXTENT_ALIGN - 1) == 0
        && scrub_range_ok(base, len, region_start, region_end)
}

/// One launch of a planned memset round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubLaunch {
    pub dst_pa: u64,
    pub bytes: u64,
    /// Index in its round: launch 0 is `NON_PIPELINED`, later ones `PIPELINED`.
    pub index: u32,
    /// Last launch of the round: flush and release the CE semaphore.
    pub last: bool,
}

/// `true` for a usable launch size: a non-zero multiple of 16 bytes up to 1 GiB.
#[inline]
pub const fn scrub_launch_size_ok(max_launch: u64) -> bool {
    max_launch != 0
        && max_launch <= SCRUB_MAX_LAUNCH_BYTES
        && max_launch % CE_MEMSET_V16_ELEMENT_BYTES == 0
}

/// Largest round with launches of at most `max_launch` bytes (0 for an unusable size).
#[inline]
pub const fn scrub_round_bytes(max_launch: u64) -> u64 {
    if scrub_launch_size_ok(max_launch) {
        SCRUB_MAX_LAUNCHES_PER_ROUND * max_launch
    } else {
        0
    }
}

/// Number of launches of a round of `len` bytes split at `max_launch` (0 for an unusable size).
#[inline]
pub const fn scrub_launch_count_split(len: u64, max_launch: u64) -> u64 {
    if scrub_launch_size_ok(max_launch) {
        len.div_ceil(max_launch)
    } else {
        0
    }
}

/// Number of launches of a round of `len` bytes with full-size launches.
#[inline]
pub const fn scrub_launch_count(len: u64) -> u64 {
    scrub_launch_count_split(len, SCRUB_MAX_LAUNCH_BYTES)
}

/// Launch `index` of the round `[base, base + len)` split at `max_launch` bytes (16-byte aligned
/// range of at most [`scrub_round_bytes`]), or `None` past the end, for an unusable launch size
/// or for an empty, unaligned, oversized or overflowing range.
pub fn scrub_launch_split(base: u64, len: u64, index: u32, max_launch: u64) -> Option<ScrubLaunch> {
    if len == 0
        || len > scrub_round_bytes(max_launch)
        || (base | len) & (CE_MEMSET_V16_ELEMENT_BYTES - 1) != 0
    {
        return None;
    }
    base.checked_add(len)?;
    let off = u64::from(index).checked_mul(max_launch)?;
    if off >= len {
        return None;
    }
    let bytes = (len - off).min(max_launch);
    Some(ScrubLaunch {
        dst_pa: base + off,
        bytes,
        index,
        last: off + bytes == len,
    })
}

/// [`scrub_launch_split`] with full-size ([`SCRUB_MAX_LAUNCH_BYTES`]) launches.
pub fn scrub_launch(base: u64, len: u64, index: u32) -> Option<ScrubLaunch> {
    scrub_launch_split(base, len, index, SCRUB_MAX_LAUNCH_BYTES)
}

/// Launches of a round over the 16-byte aligned `ranges` (a background round claims up to
/// [`SCRUB_BG_ROUND_RANGES`] separate free extents), each range split at `max_launch` bytes.
/// 0 for an unusable launch size, no range, an empty, misaligned or overflowing range.
pub fn round_launch_count(ranges: &[(u64, u64)], max_launch: u64) -> u64 {
    if !scrub_launch_size_ok(max_launch) || ranges.is_empty() {
        return 0;
    }
    let mut n = 0u64;
    let mut i = 0usize;
    while i < ranges.len() {
        let (base, len) = ranges[i];
        if len == 0
            || (base | len) & (CE_MEMSET_V16_ELEMENT_BYTES - 1) != 0
            || base.checked_add(len).is_none()
        {
            return 0;
        }
        n = n.saturating_add(len.div_ceil(max_launch));
        i += 1;
    }
    n
}

/// Launch `index` of the round over `ranges` ([`round_launch_count`]): the ranges in order,
/// each split at `max_launch` bytes. Only launch 0 of the round is `NON_PIPELINED`, and only the
/// round's very last launch flushes and releases the CE semaphore. `None` past the end or for
/// a round [`round_launch_count`] refuses.
pub fn round_launch(ranges: &[(u64, u64)], max_launch: u64, index: u32) -> Option<ScrubLaunch> {
    let total = round_launch_count(ranges, max_launch);
    if u64::from(index) >= total {
        return None;
    }
    let mut first = 0u64;
    let mut i = 0usize;
    while i < ranges.len() {
        let (base, len) = ranges[i];
        let n = len.div_ceil(max_launch);
        if u64::from(index) < first.saturating_add(n) {
            let off = (u64::from(index) - first) * max_launch;
            let bytes = (len - off).min(max_launch);
            return Some(ScrubLaunch {
                dst_pa: base + off,
                bytes,
                index,
                last: u64::from(index) + 1 == total,
            });
        }
        first = first.saturating_add(n);
        i += 1;
    }
    None
}

/// Splits `[base, base + len)` (4 KiB aligned) into at most `n` contiguous parts of whole
/// 4 KiB pages for that many lanes of a synchronous scrub: `min(n, len / min_part)` parts (at
/// least one, at most [`SCRUB_MAX_LANES`]) whose sizes differ by at most one page, so none is
/// smaller than `min_part` (rounded down to whole pages) unless the whole range is. Writes
/// `(base, len)` of each part into `out`, lowest first, and returns how many; 0 for an empty,
/// misaligned or overflowing range.
pub fn plan_parts(
    base: u64,
    len: u64,
    n: usize,
    min_part: u64,
    out: &mut [(u64, u64); SCRUB_MAX_LANES],
) -> usize {
    const PAGE: u64 = SCRUB_EXTENT_ALIGN;
    if len == 0 || (base | len) & (PAGE - 1) != 0 || base.checked_add(len).is_none() {
        return 0;
    }
    let min_part = min_part.max(PAGE);
    let mut k = (len / min_part).max(1);
    let lanes = if n == 0 { 1 } else { n.min(SCRUB_MAX_LANES) } as u64;
    if k > lanes {
        k = lanes;
    }
    let pages = len / PAGE;
    let per = pages / k;
    let extra = pages % k;
    let mut cur = base;
    let mut i = 0u64;
    while i < k {
        let part = (per + u64::from(i < extra)) * PAGE;
        out[i as usize] = (cur, part);
        cur += part;
        i += 1;
    }
    k as usize
}

/// Lanes a synchronous scrub of `len` bytes uses, in the order its parts go to them
/// ([`plan_parts`]): the `ready` lanes (bit mask) by the bytes each still has queued
/// (`queued[k]`), idle ones first, then the fewest queued bytes, then the lowest lane. A lane
/// joins only while its queue is no longer than the part it would get (`len / count`) and that
/// part is at least `min_part`, so a short scrub never waits behind long background rounds
/// when a lane with less work is ready. Writes the lanes into `order` and returns how many to
/// use (at least one when any lane is ready).
pub fn sync_lane_order(
    ready: u8,
    queued: &[u64; SCRUB_MAX_LANES],
    len: u64,
    min_part: u64,
    order: &mut [u8; SCRUB_MAX_LANES],
) -> usize {
    let mut count = 0usize;
    let mut k = 0usize;
    while k < SCRUB_MAX_LANES {
        if ready & (1u8 << k) != 0 {
            // Insertion by (queued, lane): later lanes go behind equal queues.
            let mut j = count;
            while j > 0 && queued[usize::from(order[j - 1])] > queued[k] {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = k as u8;
            count += 1;
        }
        k += 1;
    }
    if count == 0 {
        return 0;
    }
    let mut n = 1usize;
    while n < count {
        let part = len / (n as u64 + 1);
        if part < min_part.max(SCRUB_EXTENT_ALIGN) || queued[usize::from(order[n])] > part {
            break;
        }
        n += 1;
    }
    n
}

/// Splits of a synchronous scrub over the ready lanes (module parameter `vram_scrub_sync_split`).
pub const SCRUB_SYNC_SPLIT_EQUAL: u32 = 0;
pub const SCRUB_SYNC_SPLIT_WATER_FILL: u32 = 1;

/// Plans a synchronous scrub of `[base, base + len)` over the `ready` lanes (bit mask) with
/// `queued[k]` bytes still queued on lane `k`: writes the lanes in the order their parts go to
/// them into `order` and `(base, len)` of each part into `out`, lowest first, and returns how
/// many parts; 0 for an empty, misaligned or overflowing range, or (water fill only) no ready
/// lane. `split` is [`SCRUB_SYNC_SPLIT_EQUAL`] (any value but [`SCRUB_SYNC_SPLIT_WATER_FILL`]):
/// exactly [`sync_lane_order`] then [`plan_parts`], the split of every build before this switch;
/// or [`SCRUB_SYNC_SPLIT_WATER_FILL`]: [`plan_water_fill`].
pub fn plan_sync_scrub(
    split: u32,
    ready: u8,
    queued: &[u64; SCRUB_MAX_LANES],
    base: u64,
    len: u64,
    min_part: u64,
    order: &mut [u8; SCRUB_MAX_LANES],
    out: &mut [(u64, u64); SCRUB_MAX_LANES],
) -> usize {
    if split == SCRUB_SYNC_SPLIT_WATER_FILL {
        return plan_water_fill(base, len, ready, queued, min_part, order, out);
    }
    let lanes = sync_lane_order(ready, queued, len, min_part, order);
    plan_parts(base, len, lanes, min_part, out)
}

/// The `ready` lanes (bit mask) sorted as [`sync_lane_order`] sorts them: by the bytes each still
/// has queued (`queued[k]`), then the lowest lane. Writes them into `order` and returns how many.
fn lanes_by_queue(
    ready: u8,
    queued: &[u64; SCRUB_MAX_LANES],
    order: &mut [u8; SCRUB_MAX_LANES],
) -> usize {
    let mut count = 0usize;
    let mut k = 0usize;
    while k < SCRUB_MAX_LANES {
        if ready & (1u8 << k) != 0 {
            // Insertion by (queued, lane): later lanes go behind equal queues.
            let mut j = count;
            while j > 0 && queued[usize::from(order[j - 1])] > queued[k] {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = k as u8;
            count += 1;
        }
        k += 1;
    }
    count
}

/// Sum over the first `m` lanes of `q` (pages queued, idlest first) of `max(floor, level - q)`:
/// the pages a split at water level `level` gives them when no part may be below `floor`.
fn water_fill_pages(q: &[u64; SCRUB_MAX_LANES], m: usize, level: u64, floor: u64) -> u64 {
    let mut sum = 0u64;
    let mut k = 0usize;
    while k < m {
        sum = sum.saturating_add(level.saturating_sub(q[k]).max(floor));
        k += 1;
    }
    sum
}

/// Water-filled split of a synchronous scrub (`vram_scrub_sync_split=1`, plan item 4.1): the
/// range goes to the lanes that can finish it first, given the bytes each still has queued, so a
/// scrub never waits behind long background rounds when another lane is idle, and an idle lane
/// takes more than a busy one.
///
/// The `ready` lanes are sorted as [`sync_lane_order`] sorts them (fewest queued bytes first, then
/// the lowest lane). With `q` the queued pages in that order (a partial page counts as a whole
/// one; the rounds lanes queue are whole pages), a split over the first `m` lanes gives lane `k` a
/// part of `p_k` pages and finishes, in queued pages, at `max(q_k + p_k)`. The floor rules are the
/// equal split's: `m` lanes only while `m * min_part <= len` (`min_part` at least one page), and
/// then every part at least `floor = min_part / 4 KiB` pages, rounded down (`min_part` itself when
/// it is a whole number of pages, as the kernel's 2 MiB is). The earliest finish over the first
/// `m` lanes is then `F_m = max(ceil((len + q_1 + .. + q_m) / m), q_m + floor)` (`F_1 = q_1 + len`,
/// one lane takes the whole range); the plan takes the `m` with the smallest `F_m`, on a tie the
/// fewer lanes, unless the extra lanes are idle (then the more, as the equal split takes them).
/// The parts fill to a common water level `G`, `p_k = max(floor, G - q_k)` with `G` the highest
/// level whose parts fit the range, and the pages left over go one each to the idlest lanes. Each
/// lane gets one contiguous 4 KiB-aligned part, the idlest lane the lowest addresses, as with the
/// equal split.
///
/// For every `min_part` (and queues of whole pages) the finish is never later than
/// [`sync_lane_order`] plus [`plan_parts`] give for the same queues: their split puts parts of at
/// least `floor` pages on a prefix of the same order whose `n` lanes meet `n * min_part <= len`,
/// so `F_n` bounds its finish from below. With every lane idle the plan is that split exactly:
/// the same lanes, order and parts. Rounds, launch sizes, deadlines and the lanes that may take
/// part are the caller's, as before.
///
/// Writes the lanes into `order` and `(base, len)` of each part into `out`, lowest first, and
/// returns how many parts; 0 for an empty, misaligned or overflowing range, or no ready lane.
#[inline(never)]
pub fn plan_water_fill(
    base: u64,
    len: u64,
    ready: u8,
    queued: &[u64; SCRUB_MAX_LANES],
    min_part: u64,
    order: &mut [u8; SCRUB_MAX_LANES],
    out: &mut [(u64, u64); SCRUB_MAX_LANES],
) -> usize {
    const PAGE: u64 = SCRUB_EXTENT_ALIGN;
    if len == 0 || (base | len) & (PAGE - 1) != 0 || base.checked_add(len).is_none() {
        return 0;
    }
    let count = lanes_by_queue(ready, queued, order);
    if count == 0 {
        return 0;
    }
    let total = len / PAGE;
    // The equal split's floor rules (sync_lane_order, plan_parts): m lanes while
    // m * min_part <= len, so every part can have floor whole pages.
    let min_part = min_part.max(PAGE);
    let floor = min_part / PAGE;
    let mut q = [0u64; SCRUB_MAX_LANES];
    let mut k = 0usize;
    while k < count {
        q[k] = queued[usize::from(order[k])].div_ceil(PAGE);
        k += 1;
    }
    // The lane count with the earliest finish.
    let mut best_m = 1usize;
    let mut best_f = q[0].saturating_add(total);
    let mut sum_q = q[0];
    let mut m = 2usize;
    while m <= count {
        if (m as u64).saturating_mul(min_part) > len {
            break;
        }
        sum_q = sum_q.saturating_add(q[m - 1]);
        let f = total
            .saturating_add(sum_q)
            .div_ceil(m as u64)
            .max(q[m - 1].saturating_add(floor));
        // Fewer lanes on a tie, unless the lane that would join is idle (then so are the lanes
        // before it): the equal split takes as many idle lanes as the floor allows.
        if f < best_f || (f == best_f && q[m - 1] == 0) {
            best_f = f;
            best_m = m;
        }
        m += 1;
    }
    let mut pages = [0u64; SCRUB_MAX_LANES];
    if best_m == 1 {
        pages[0] = total;
    } else {
        // The highest water level whose parts fit: at q_1 + floor every part is the floor
        // (m * floor <= total, as m * min_part <= len), at best_f they cover the range.
        let (mut lo, mut hi) = (q[0].saturating_add(floor), best_f);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if water_fill_pages(&q, best_m, mid, floor) <= total {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let mut left = total - water_fill_pages(&q, best_m, lo, floor);
        let mut k = 0usize;
        while k < best_m {
            pages[k] = lo.saturating_sub(q[k]).max(floor);
            // One page more raises the lane to lo + 1 only where it is above the floor (the
            // idlest lanes, a prefix); fewer pages are left than such lanes.
            if left != 0 && lo.saturating_sub(q[k]) >= floor {
                pages[k] += 1;
                left -= 1;
            }
            k += 1;
        }
    }
    let mut cur = base;
    let mut k = 0usize;
    while k < best_m {
        let bytes = pages[k] * PAGE;
        out[k] = (cur, bytes);
        cur += bytes;
        k += 1;
    }
    best_m
}

/// Encodes the pushbuffer block of `launch` (16-byte zero/pattern elements, host semaphore
/// payload = CE payload = `payload`) for lane 0 into `out` ([`encode_lane_scrub_block`]).
pub fn encode_scrub_block(
    class: u32,
    launch: &ScrubLaunch,
    pattern: u64,
    payload: u32,
    out: &mut [u32; CE_PHYS_MEMSET_V16_MAX_WORDS],
) -> Option<usize> {
    encode_lane_scrub_block(class, 0, launch, pattern, payload, out)
}

/// Encodes the pushbuffer block of `launch` for lane `lane` (its CE and host semaphores) into
/// `out`. Returns the word count, or `None` for a launch larger than
/// [`SCRUB_MAX_LAUNCH_BYTES`], empty or not a multiple of 16 bytes.
pub fn encode_lane_scrub_block(
    class: u32,
    lane: usize,
    launch: &ScrubLaunch,
    pattern: u64,
    payload: u32,
    out: &mut [u32; CE_PHYS_MEMSET_V16_MAX_WORDS],
) -> Option<usize> {
    encode_lane_scrub_block_inner(class, false, lane, launch, pattern, payload, out)
}

/// Encodes the pushbuffer block of `launch` for `lane` using `profile`'s CE class and host
/// semaphore encoding (`0x10..0x1c` on GA100, `0x5c..0x6c` on GB202).
pub fn encode_lane_scrub_block_for_profile(
    profile: &ScrubChipProfile,
    lane: usize,
    launch: &ScrubLaunch,
    pattern: u64,
    payload: u32,
    out: &mut [u32; SCRUB_PB_BLOCK_MAX_WORDS],
) -> Option<usize> {
    encode_lane_scrub_block_inner(
        profile.ce_class,
        profile.use_host_sem_5c,
        lane,
        launch,
        pattern,
        payload,
        out,
    )
}

fn encode_lane_scrub_block_inner(
    class: u32,
    use_host_sem_5c: bool,
    lane: usize,
    launch: &ScrubLaunch,
    pattern: u64,
    payload: u32,
    out: &mut [u32],
) -> Option<usize> {
    if launch.bytes == 0
        || launch.bytes > SCRUB_MAX_LAUNCH_BYTES
        || launch.bytes % CE_MEMSET_V16_ELEMENT_BYTES != 0
        || lane >= SCRUB_MAX_LANES
    {
        return None;
    }
    let m = CePhysMemsetV16 {
        class_engine_id: class,
        dst_pa: launch.dst_pa,
        elements: (launch.bytes / CE_MEMSET_V16_ELEMENT_BYTES) as u32,
        pattern,
        pipelined: launch.index != 0,
        finish: if launch.last {
            Some((lane_ce_sema_va(lane), payload))
        } else {
            None
        },
        host_sema_va: lane_host_sema_va(lane),
        host_payload: payload,
    };
    if use_host_sem_5c {
        encode_ce_phys_memset_v16_sem5c(&m, out)
    } else {
        encode_ce_phys_memset_v16(&m, out)
    }
}

/// GPFIFO entry (`clc56f.h` `GP_ENTRY*`) for a GA100 block of `words` words (1..=24) in lane
/// 0's `slot`.
pub fn scrub_gp_entry(slot: u32, words: usize) -> Option<u64> {
    lane_scrub_gp_entry(0, slot, words)
}

/// GPFIFO entry for a GA100 block of `words` words (1..=24) in lane `lane`'s `slot`.
pub fn lane_scrub_gp_entry(lane: usize, slot: u32, words: usize) -> Option<u64> {
    lane_scrub_gp_entry_for_profile(&ScrubChipProfile::ga100(), lane, slot, words)
}

/// Profile-aware GPFIFO entry for a block of `words` words in lane `lane`'s `slot` (at most 24
/// words on GA100, 25 words on GB202). `HostFormat::Hopper { segment_base: 0 }` is bit-identical
/// to `HostFormat::Turing` for all ring VAs below 2^40 (`SCRUB_VA_BASE = 0x1_2000_0000`).
pub fn lane_scrub_gp_entry_for_profile(
    profile: &ScrubChipProfile,
    lane: usize,
    slot: u32,
    words: usize,
) -> Option<u64> {
    if words == 0 || words > profile.max_pb_block_words() || lane >= SCRUB_MAX_LANES {
        return None;
    }
    GpEntry::encode(
        HostFormat::Turing,
        lane_pb_block_va(lane, slot),
        (words * 4) as u32,
        false,
    )
    .ok()
    .map(|e| e.0)
}

/// Rounds one lane may have outstanding at once (two background rounds, a synchronous one, and
/// room to spare).
pub const SCRUB_RING_MAX_ROUNDS: usize = 8;

/// One outstanding round of a lane ([`ScrubRing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubRound {
    /// The round's ticket; its CE semaphore payload is the low 32 bits.
    pub ticket: u64,
    /// GPFIFO entries (launches) it occupies.
    pub entries: u32,
    pub bytes: u64,
    /// Time (`ktime` ns) by which it must have completed, or the lane is declared hung.
    pub deadline_ns: u64,
}

impl ScrubRound {
    const EMPTY: Self = Self {
        ticket: 0,
        entries: 0,
        bytes: 0,
        deadline_ns: 0,
    };
}

/// GPFIFO put index and the outstanding rounds of one lane, oldest first. A round's ticket is
/// the previous one plus one (the first round of a session is ticket 1, the CE semaphore word
/// starts at 0), and its first launch is `NON_PIPELINED`, so the lane completes rounds in order:
/// a semaphore that reached round `t`'s payload means every round up to `t` is done
/// ([`Self::retire`]). The payload is the ticket's low 32 bits, compared wrap-safe
/// ([`sema_reached`]), which is exact while fewer than 2^31 rounds are outstanding. The GPFIFO
/// has [`SCRUB_GPFIFO_ENTRIES`] - 1 usable entries; a round is refused unless all of its
/// entries are free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScrubRing {
    /// Next GPFIFO entry to write; the value written to USERD `GPPut` after a round.
    pub put: u32,
    /// Ticket of the newest round submitted (0 before the first one).
    pub last: u64,
    /// Ticket of the newest round known complete (0 before the first one).
    pub done: u64,
    rounds: [ScrubRound; SCRUB_RING_MAX_ROUNDS],
    head: u8,
    count: u8,
    used: u32,
    queued: u64,
}

impl ScrubRing {
    pub const fn new() -> Self {
        Self {
            put: 0,
            last: 0,
            done: 0,
            rounds: [ScrubRound::EMPTY; SCRUB_RING_MAX_ROUNDS],
            head: 0,
            count: 0,
            used: 0,
            queued: 0,
        }
    }

    /// GPFIFO entries free for new rounds.
    #[inline]
    pub const fn free_entries(&self) -> u32 {
        SCRUB_GPFIFO_ENTRIES - 1 - self.used
    }

    /// Rounds outstanding.
    #[inline]
    pub const fn outstanding(&self) -> usize {
        self.count as usize
    }

    /// Bytes of the outstanding rounds.
    #[inline]
    pub const fn queued_bytes(&self) -> u64 {
        self.queued
    }

    /// Outstanding round `i` (0 the oldest).
    pub fn round(&self, i: usize) -> Option<ScrubRound> {
        if i >= self.count as usize {
            return None;
        }
        Some(self.rounds[(self.head as usize + i) % SCRUB_RING_MAX_ROUNDS])
    }

    /// First GPFIFO entry and ticket of the next round of `entries` launches when the GPFIFO
    /// and the round list have room for it; `None` (nothing changes) otherwise.
    pub fn reserve(&self, entries: u32) -> Option<(u32, u64)> {
        if entries == 0
            || entries > self.free_entries()
            || self.count as usize >= SCRUB_RING_MAX_ROUNDS
        {
            return None;
        }
        Some((self.put, self.last + 1))
    }

    /// Records the round [`Self::reserve`] just granted (its blocks and GPFIFO entries are
    /// written) and returns its ticket. `None` when it no longer fits.
    pub fn commit(&mut self, entries: u32, bytes: u64, deadline_ns: u64) -> Option<u64> {
        let (_, ticket) = self.reserve(entries)?;
        let tail = (self.head as usize + self.count as usize) % SCRUB_RING_MAX_ROUNDS;
        self.rounds[tail] = ScrubRound {
            ticket,
            entries,
            bytes,
            deadline_ns,
        };
        self.count += 1;
        self.used += entries;
        self.queued = self.queued.saturating_add(bytes);
        self.put = (self.put + entries) % SCRUB_GPFIFO_ENTRIES;
        self.last = ticket;
        Some(ticket)
    }

    /// Retires, oldest first, every outstanding round whose payload the CE semaphore value
    /// `sema` has reached, releasing its GPFIFO entries. Returns how many.
    pub fn retire(&mut self, sema: u32) -> usize {
        let mut n = 0usize;
        while self.count != 0 {
            let r = self.rounds[self.head as usize];
            if !sema_reached(sema, r.ticket as u32) {
                break;
            }
            self.head = ((self.head as usize + 1) % SCRUB_RING_MAX_ROUNDS) as u8;
            self.count -= 1;
            self.used -= r.entries;
            self.queued = self.queued.saturating_sub(r.bytes);
            self.done = r.ticket;
            n += 1;
        }
        n
    }

    /// Forgets the outstanding rounds (the channel is gone; [`Self::done`] stays what it was).
    pub fn abandon(&mut self) {
        self.head = 0;
        self.count = 0;
        self.used = 0;
        self.queued = 0;
    }

    /// [`Self::new`] in place, for a new channel: only the bookkeeping is reset (rounds past
    /// the outstanding ones are never read), so no large store is emitted.
    pub fn reset(&mut self) {
        self.abandon();
        self.put = 0;
        self.last = 0;
        self.done = 0;
    }
}

impl Default for ScrubRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Lanes the background scrubber fills (bit mask) out of the `ready` lanes: all of them after a
/// hand-out missed CLEAN memory (`missed_clean`), and the only one when just one is ready;
/// otherwise the `bg_lanes` highest-numbered ones (at least one), always leaving the lowest
/// ready lane to synchronous hand-outs.
pub fn bg_lane_mask(ready: u8, bg_lanes: u32, missed_clean: bool) -> u8 {
    let n = ready.count_ones();
    if n <= 1 || missed_clean {
        return ready;
    }
    let want = bg_lanes.clamp(1, n - 1);
    let mut mask = 0u8;
    let mut taken = 0u32;
    let mut k = SCRUB_MAX_LANES;
    while k > 0 && taken < want {
        k -= 1;
        if ready & (1u8 << k) != 0 {
            mask |= 1u8 << k;
            taken += 1;
        }
    }
    mask
}

/// Size of a background round and the rounds a lane may hold outstanding, for `ready` lanes:
/// one round of [`SCRUB_BG_LAUNCH_BYTES`] at a time when only one lane is ready (it also serves
/// every synchronous hand-out), else [`SCRUB_BG_ROUNDS_PER_LANE`] rounds of
/// [`SCRUB_BG_ROUND_BYTES`].
pub fn bg_round_plan(ready: u8) -> (u64, usize) {
    if ready.count_ones() <= 1 {
        (SCRUB_BG_LAUNCH_BYTES, 1)
    } else {
        (SCRUB_BG_ROUND_BYTES, SCRUB_BG_ROUNDS_PER_LANE)
    }
}

/// Sleep of the background worker between two passes: half the time until its earliest round
/// should finish (`eta_ns`), between 200 us and 2 ms.
pub fn bg_sleep_us(eta_ns: u64) -> u32 {
    (eta_ns / 2_000).clamp(200, 2_000) as u32
}

/// CLEAN bytes below which a hand-out that missed CLEAN memory keeps every lane on background
/// work: max(1 GiB, region / 8).
pub fn clean_low_watermark(region_bytes: u64) -> u64 {
    (region_bytes / 8).max(1 << 30)
}

/// Longest hold of an all-lane window the module parameter `vram_scrub_bg_hold_ms` asks for.
pub const SCRUB_BG_HOLD_MAX_MS: u32 = 10_000;

/// Hold of an all-lane window in nanoseconds for `vram_scrub_bg_hold_ms` = `hold_ms` (0: none,
/// at most [`SCRUB_BG_HOLD_MAX_MS`]).
pub fn bg_hold_ns(hold_ms: u32) -> u64 {
    u64::from(hold_ms.min(SCRUB_BG_HOLD_MAX_MS)) * 1_000_000
}

/// Whether the all-lane window that a hand-out's CLEAN miss opened ends now (plan item 4.1 (2)),
/// given the region's CLEAN and DIRTY free bytes and its size, the time now and of the latest
/// miss (`ktime` ns), and the hold ([`bg_hold_ns`]). A hold of 0 keeps the rule of every build
/// before the hold: the window ends once CLEAN memory is back at the low watermark
/// ([`clean_low_watermark`]). With a hold it ends once no DIRTY memory is left, or once no
/// hand-out has missed for the hold and CLEAN memory is at the low watermark. The DIRTY exit also
/// ends a window that the watermark alone would keep open (CLEAN never reaches the watermark
/// while most of VRAM is allocated), which would send every later free to every lane.
pub fn bg_window_ends(
    clean: u64,
    dirty: u64,
    region_bytes: u64,
    now_ns: u64,
    last_miss_ns: u64,
    hold_ns: u64,
) -> bool {
    let low = clean >= clean_low_watermark(region_bytes);
    if hold_ns == 0 {
        return low;
    }
    dirty == 0 || (now_ns.saturating_sub(last_miss_ns) >= hold_ns && low)
}

/// Time `bytes` take at `rate` bytes per microsecond (at least 1 byte/us).
pub fn scrub_eta_ns(bytes: u64, rate: u64) -> u64 {
    bytes.saturating_mul(1000) / rate.max(1)
}

/// A lane as the background scrubber sees it when it resolves its rounds
/// ([`bg_round_fate`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BgLane {
    /// The lane was built in the session the rounds belong to (ready, or failed since).
    pub known: bool,
    pub failed: bool,
    /// With `failed`: GSP-RM confirmed that the lane's channel is gone.
    pub confirmed: bool,
    /// Ticket of the newest round known complete (rounds complete in order).
    pub done: u64,
}

/// Tickets as SCRUB tags carry them (`gsp_route::fb_tag_scrub`): the low 40 bits.
const BG_TICKET_MASK: u64 = (1 << 40) - 1;

/// What became of background round `ticket` (the low 40 bits of a SCRUB tag) of `lane` in
/// session generation `gen`: CLEAN once the lane's semaphore reached it; still SCRUB while the
/// lane runs; after a lane failure FOREIGN when GSP-RM confirmed that the channel is gone and
/// QUARANTINE when it did not (the copy engine may still write the range); FOREIGN for a lane
/// the session does not know (a tag no round of this session made: nothing writes it).
pub fn bg_round_fate(ticket: u64, lane: BgLane, gen: u64) -> FbScrubFate {
    if !lane.known {
        return FbScrubFate::Foreign;
    }
    let behind = lane.done.wrapping_sub(ticket) & BG_TICKET_MASK;
    if behind < 1 << 39 {
        FbScrubFate::Clean
    } else if !lane.failed {
        FbScrubFate::Pending
    } else if lane.confirmed {
        FbScrubFate::Foreign
    } else {
        FbScrubFate::Quarantine(gen)
    }
}

/// Where one lane's time goes in a session, for the `vram_scrub_stats` counters (plan item
/// 4.2): busy while it has rounds outstanding (from the round that found its ring empty to
/// the retire that empties it again, as the driver sees them, so the busy time includes the
/// lag of the poll that saw the last round complete), and idle while DIRTY memory waits for
/// zeroing (as the background scrubber last noted it). Times are `ktime` ns; a lane in neither
/// state counts nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneUse {
    /// Rounds outstanding since this time, 0 when the ring is empty.
    busy_since: u64,
    /// Idle while DIRTY memory waits since this time, 0 when not.
    idle_dirty_since: u64,
    /// Closed busy and idle-while-DIRTY time.
    busy_ns: u64,
    idle_dirty_ns: u64,
}

impl LaneUse {
    pub const EMPTY: Self = Self {
        busy_since: 0,
        idle_dirty_since: 0,
        busy_ns: 0,
        idle_dirty_ns: 0,
    };

    /// [`Self::EMPTY`] in place, field by field through `black_box`, so the zero stores never
    /// merge with their neighbours into a `memset` call in the kernel object.
    pub fn reset(&mut self) {
        self.busy_since = core::hint::black_box(0);
        self.idle_dirty_since = core::hint::black_box(0);
        self.busy_ns = core::hint::black_box(0);
        self.idle_dirty_ns = core::hint::black_box(0);
    }

    /// A round was queued at `now`: the lane is busy (from now, unless it already was).
    pub fn start(&mut self, now: u64) {
        if self.busy_since != 0 {
            return;
        }
        self.end_idle(now);
        self.busy_since = now.max(1);
    }

    /// The lane's last outstanding round was retired at `now`: it is idle, and idle while
    /// DIRTY memory waits when `dirty`.
    pub fn stop(&mut self, now: u64, dirty: bool) {
        if self.busy_since != 0 {
            self.busy_ns = self
                .busy_ns
                .saturating_add(now.saturating_sub(self.busy_since));
            self.busy_since = 0;
        }
        if dirty && self.idle_dirty_since == 0 {
            self.idle_dirty_since = now.max(1);
        }
    }

    /// DIRTY memory started (`dirty`) or stopped waiting at `now`; it counts only while the
    /// lane is idle.
    pub fn set_dirty(&mut self, now: u64, dirty: bool) {
        if self.busy_since != 0 {
            return;
        }
        if !dirty {
            self.end_idle(now);
        } else if self.idle_dirty_since == 0 {
            self.idle_dirty_since = now.max(1);
        }
    }

    /// The lane left service at `now` (it failed, or its channel went away): whatever is open
    /// closes.
    pub fn end(&mut self, now: u64) {
        self.stop(now, false);
        self.end_idle(now);
    }

    fn end_idle(&mut self, now: u64) {
        if self.idle_dirty_since != 0 {
            self.idle_dirty_ns = self
                .idle_dirty_ns
                .saturating_add(now.saturating_sub(self.idle_dirty_since));
            self.idle_dirty_since = 0;
        }
    }

    /// [`Self::totals`] at `now`, then the count starts over at `now`: the closed time goes to 0
    /// (stores through `black_box`, as in [`Self::reset`]) and an open span stays open from
    /// `now`. Each session report takes the time since the previous one.
    pub fn take(&mut self, now: u64) -> (u64, u64) {
        let t = self.totals(now);
        self.busy_ns = core::hint::black_box(0);
        self.idle_dirty_ns = core::hint::black_box(0);
        if self.busy_since != 0 {
            self.busy_since = now.max(1);
        }
        if self.idle_dirty_since != 0 {
            self.idle_dirty_since = now.max(1);
        }
        t
    }

    /// Busy and idle-while-DIRTY nanoseconds, the open spans counted up to `now`; changes
    /// nothing.
    pub fn totals(&self, now: u64) -> (u64, u64) {
        let open = |since: u64| {
            if since == 0 {
                0
            } else {
                now.saturating_sub(since)
            }
        };
        (
            self.busy_ns.saturating_add(open(self.busy_since)),
            self.idle_dirty_ns.saturating_add(open(self.idle_dirty_since)),
        )
    }
}

/// Time a lane that serves scrubs may show no sign of progress at all (no GPFIFO entry fetched,
/// no semaphore released) before its oldest round is declared hung: stock's
/// `GPU_TIMEOUT_DEFAULT` (4 s in graphics mode, `os.c:2005-2048`), which bounds every wait of
/// stock's own scrubber channel (`channelWaitForFinishPayload` and `channelWaitForFreeEntry`,
/// `channel_utils.c:356, 408`; `mem_scrub.c:873, 930`). A lane shares its copy engine with user
/// channels and runs at interleave LOW, so it can wait about that long behind a long user launch
/// without anything being wrong.
pub const SCRUB_STALL_NS: u64 = 4_000_000_000;

/// Base budget of a self-test round ([`scrub_wait_budget_ns`]): the self-tests run at session
/// start, before any user channel exists, so nothing else holds the copy engines then.
pub const SCRUB_SELFTEST_BASE_NS: u64 = 250_000_000;

/// Time a round of `len` bytes may take before the channel is declared hung: a base plus
/// `len` at 4 GiB/s (far below what the CE reaches), capped at 8 s. The base is
/// [`SCRUB_STALL_NS`] for a lane that serves scrubs (`serving`), which may first wait behind
/// user work on its copy engine, and [`SCRUB_SELFTEST_BASE_NS`] for the session-start
/// self-tests. A serving lane that still shows progress gets more time ([`round_hung`]).
pub fn scrub_wait_budget_ns(len: u64, serving: bool) -> u64 {
    const MAX_NS: u64 = 8_000_000_000;
    let base = if serving {
        SCRUB_STALL_NS
    } else {
        SCRUB_SELFTEST_BASE_NS
    };
    // 4 GiB/s = 4.294967296 bytes per ns.
    let at_rate = len.saturating_mul(1000) / 4294;
    base.saturating_add(at_rate).min(MAX_NS)
}

/// Whether the oldest round of a lane that serves scrubs, due at `deadline_ns`, is hung at
/// `now`: past its deadline while the lane showed no progress for [`SCRUB_STALL_NS`]
/// (`progress_ns`: the last time its GPFIFO get pointer, host semaphore or CE semaphore was
/// seen to move, 0 for never), or more than [`SCRUB_STALL_NS`] past its deadline whatever the
/// progress, which bounds every wait.
pub fn round_hung(now: u64, deadline_ns: u64, progress_ns: u64) -> bool {
    now > deadline_ns
        && (now.saturating_sub(progress_ns) > SCRUB_STALL_NS
            || now.saturating_sub(deadline_ns) > SCRUB_STALL_NS)
}

/// Throughput of `bytes` in `ns` in units of 0.01 GB/s (10^9 bytes per second).
pub fn throughput_gbps_x100(bytes: u64, ns: u64) -> u64 {
    if ns == 0 {
        return 0;
    }
    bytes.saturating_mul(100) / ns
}

/// Body range `[base, base + len)` of a self-test chunk at `chunk`.
#[inline]
pub const fn selftest_body(chunk: u64) -> (u64, u64) {
    (chunk + SELFTEST_GUARD_BYTES, SELFTEST_BODY_BYTES)
}

/// A sampled phase A readback window of a 2 MiB self-test chunk: `len` bytes at byte `offset`
/// of the chunk, which must read zero (`zero`, inside the body) or still hold the pattern
/// (guard band).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleWindow {
    pub offset: u64,
    pub len: u64,
    pub zero: bool,
}

/// Window `index` (`0..SELFTEST_SAMPLE_WINDOWS`) of a sampled phase A readback (lanes other
/// than the first, and every lane after the first session of a module load): 64 KiB on each
/// side of both body edges, then one 4 KiB window in the middle of every 64 KiB block of the
/// chunk.
pub const fn selftest_sample_window(index: usize) -> Option<SampleWindow> {
    let body = SELFTEST_GUARD_BYTES;
    let end = SELFTEST_GUARD_BYTES + SELFTEST_BODY_BYTES;
    let e = SELFTEST_EDGE_SAMPLE_BYTES;
    let (offset, len, zero) = match index {
        0 => (body - e, e, false),
        1 => (body, e, true),
        2 => (end - e, e, true),
        3 => (end, e, false),
        _ if index < SELFTEST_SAMPLE_WINDOWS => {
            let off = (index as u64 - 4) * SELFTEST_SAMPLE_BLOCK_BYTES
                + SELFTEST_SAMPLE_BLOCK_BYTES / 2;
            (
                off,
                SELFTEST_SAMPLE_WINDOW_BYTES,
                off >= body && off < end,
            )
        }
        _ => return None,
    };
    Some(SampleWindow { offset, len, zero })
}

/// Bytes of a phase B chunk with one body of `body` bytes for each of `lanes` lanes, every
/// body between [`SELFTEST_LARGE_GUARD_BYTES`] guards: `lanes * (body + G) + G`.
#[inline]
pub const fn selftest_large_chunk_bytes(lanes: usize, body: u64) -> u64 {
    lanes as u64 * (body + SELFTEST_LARGE_GUARD_BYTES) + SELFTEST_LARGE_GUARD_BYTES
}

/// Start of body `index` of a phase B chunk at `chunk` with bodies of `body` bytes.
#[inline]
pub const fn selftest_large_body_at(chunk: u64, index: usize, body: u64) -> u64 {
    chunk + SELFTEST_LARGE_GUARD_BYTES + index as u64 * (body + SELFTEST_LARGE_GUARD_BYTES)
}

/// Body range `[base, base + len)` of a single-lane large-launch self-test chunk at `chunk`:
/// one launch.
#[inline]
pub const fn selftest_large_body(chunk: u64) -> (u64, u64) {
    (
        selftest_large_body_at(chunk, 0, SELFTEST_LARGE_BODY_BYTES),
        SELFTEST_LARGE_BODY_BYTES,
    )
}

/// A BAR1 check window of the large-launch self-test: `2 * SELFTEST_WINDOW_BYTES` at byte
/// `offset` from the start of the guard below a body, straddling a boundary; whether the copy
/// engine must have zeroed its low and its high half (the other halves lie in a guard and must
/// keep the pattern).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfTestWindow {
    pub offset: u64,
    pub low_zero: bool,
    pub high_zero: bool,
}

/// Large-launch self-test window `index` (`0..SELFTEST_LARGE_WINDOWS`) of a body of `body`
/// bytes, its offset counted from the guard below the body: the body start (guard below, body
/// above), the body middle (both zero) and the body end (body below, guard above).
#[inline]
pub const fn selftest_large_window_for(index: usize, body: u64) -> Option<SelfTestWindow> {
    let start = SELFTEST_LARGE_GUARD_BYTES;
    let end = start + body;
    let (boundary, low_zero, high_zero) = match index {
        0 => (start, false, true),
        1 => (start + body / 2, true, true),
        2 => (end, true, false),
        _ => return None,
    };
    Some(SelfTestWindow {
        offset: boundary - SELFTEST_WINDOW_BYTES,
        low_zero,
        high_zero,
    })
}

/// [`selftest_large_window_for`] of a [`SELFTEST_LARGE_BODY_BYTES`] body (single-lane chunk:
/// offsets from the chunk start).
#[inline]
pub const fn selftest_large_window(index: usize) -> Option<SelfTestWindow> {
    selftest_large_window_for(index, SELFTEST_LARGE_BODY_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gsp_cuda_mem_580::{
        ERROR_NOTIFIER_TYPE_NONE, NV_CHANNEL_ALLOC_PARAMS_BYTES,
        NV_CHANNEL_GROUP_ALLOC_PARAMS_615_BYTES, NV_CHANNEL_GROUP_ALLOC_PARAMS_BYTES,
    };
    use crate::rmapi::server::{CLIENT_HANDLE_BASE, CLIENT_INDEX_MASK};
    use crate::uvm::pushbuffer::sema_reached;

    fn rd_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }

    #[test]
    fn ring_layout_is_page_backed_and_disjoint() {
        assert_eq!(SCRUB_GPFIFO_OFFSET, 0x4000);
        assert_eq!(SCRUB_CE_SEMA_OFFSET, 0x4400);
        assert_eq!(SCRUB_HOST_SEMA_OFFSET, 0x4410);
        assert_eq!(SCRUB_RING_BYTES, 0x5000);
        assert_eq!(SCRUB_GPFIFO_VA, 0x1_2000_4000);
        assert_eq!(SCRUB_CE_SEMA_VA, 0x1_2000_4400);
        assert_eq!(SCRUB_HOST_SEMA_VA, 0x1_2000_4410);
        assert_eq!(pb_block_offset(0), 0);
        assert_eq!(pb_block_offset(127), 127 * 128);
        assert_eq!(pb_block_offset(128), 0);
        assert_eq!(pb_block_va(5), 0x1_2000_0280);
        assert_eq!(gpfifo_entry_offset(0), 0x4000);
        assert_eq!(gpfifo_entry_offset(127), 0x43f8);
        // Blocks end before the GPFIFO, the GPFIFO before the semaphores.
        assert!(
            pb_block_offset(SCRUB_GPFIFO_ENTRIES - 1) + SCRUB_PB_BLOCK_BYTES <= SCRUB_GPFIFO_OFFSET
        );
        assert!(gpfifo_entry_offset(SCRUB_GPFIFO_ENTRIES - 1) + 8 <= SCRUB_CE_SEMA_OFFSET);
        // 40-bit host semaphore and GPFIFO address fields.
        assert!(SCRUB_VA_BASE + SCRUB_RING_BYTES < 1 << 40);
    }

    #[test]
    fn scrub_client_handles_are_reserved_and_never_generated() {
        assert_eq!(scrub_client_handle(0, 0), 0xc1e0_5c00);
        assert_eq!(scrub_client_handle(1, 0), 0xc1e0_5c08);
        assert_eq!(scrub_client_handle(7, 7), 0xc1e0_5c3f);
        let mut slot = 0;
        while slot < SCRUB_CLIENT_SLOTS {
            let mut attempt = 0;
            while attempt < SCRUB_CLIENT_ATTEMPTS {
                let h = scrub_client_handle(slot, attempt);
                assert!(crate::rmapi::server::is_kernel_scrub_client(h));
                // Generated user client handles are CLIENT_HANDLE_BASE | index.
                assert_ne!(h & !CLIENT_INDEX_MASK, CLIENT_HANDLE_BASE);
                attempt += 1;
            }
            slot += 1;
        }
    }

    #[test]
    fn vaspace_tsg_copy_and_schedule_params_match_golden_and_stock_trace() {
        // Default (gsp_vas_replay off): IS_EXTERNALLY_OWNED only, as the golden space goes to
        // GSP-RM; with gsp_vas_replay the space stays fault-capable.
        let mut b = [0xeeu8; 0x40];
        assert!(encode_vaspace_alloc(&mut b, false, false));
        assert_eq!(rd_u32(&b, 0), 0);
        assert_eq!(rd_u32(&b, 4), 0x08);
        assert_eq!(rd_u64(&b, 8), 0x0001_ffff_ffff_f000);
        assert!(b[0x10..0x38].iter().all(|&x| x == 0));
        assert_eq!(b[0x38], 0xee);
        let mut r = [0xeeu8; 0x38];
        assert!(encode_vaspace_alloc(&mut r, true, false));
        assert_eq!(rd_u32(&r, 4), 0x48);

        let mut t = [0xeeu8; 0x14];
        assert_eq!(encode_tsg_alloc(&mut t, H_VASPACE, copy_engine_type(2), false), Some(0x14));
        // Reference UVM CE TSG (580.178.04): [0, 0, hVASpace, 0xb, 0].
        assert_eq!(rd_u32(&t, 0), 0);
        assert_eq!(rd_u32(&t, 4), 0);
        assert_eq!(rd_u32(&t, 8), H_VASPACE);
        assert_eq!(rd_u32(&t, 12), 0xb);
        assert_eq!(rd_u32(&t, 16), 0);

        let mut c = [0u8; 8];
        assert!(encode_copy_alloc(&mut c, copy_engine_type(2)));
        // Reference 0xc6b5 alloc (580.178.04): w=[1, 0xb].
        assert_eq!(c, [1, 0, 0, 0, 0xb, 0, 0, 0]);

        let mut s = [0xeeu8; 3];
        assert!(encode_gpfifo_schedule(&mut s));
        assert_eq!(s, [1, 0, 0]);

        let mut d = [0xeeu8; 0x38];
        assert!(encode_device_alloc(&mut d, 0xc1e0_5c00));
        assert_eq!(rd_u32(&d, 4), 0xc1e0_5c00);
        assert_eq!(rd_u32(&d, 0), 0);
        assert!(d[8..].iter().all(|&x| x == 0));

        assert!(!encode_vaspace_alloc(&mut [0u8; 0x37], false, false));
        assert_eq!(encode_tsg_alloc(&mut [0u8; 0x13], 1, 1, false), None);
        assert!(!encode_copy_alloc(&mut [0u8; 7], 1));
        assert!(!encode_gpfifo_schedule(&mut [0u8; 2]));
    }

    #[test]
    fn channel_alloc_params_have_kernel_privilege_and_mapped_gpfifo() {
        let p = ScrubChannelAlloc {
            h_userd: h_userd(0),
            engine_type: copy_engine_type(2),
            gpfifo_va: lane_gpfifo_va(0),
            inst_phys: 0x1_0000_1000,
            userd_phys: 0x1_0000_2000,
            mthd_phys: 0x1_0000_4000,
            mthd_bytes: 0x2000,
        };
        let mut b = [0xeeu8; NV_CHANNEL_ALLOC_PARAMS_BYTES + 4];
        assert_eq!(encode_channel_alloc(&mut b, &p, false), Some(NV_CHANNEL_ALLOC_PARAMS_BYTES));
        assert_eq!(rd_u32(&b, 0x00), 0); // hObjectError
        assert_eq!(rd_u32(&b, 0x04), 0); // hObjectBuffer
        assert_eq!(rd_u64(&b, 0x08), 0x1_2000_4000); // gpFifoOffset
        assert_eq!(rd_u32(&b, 0x10), 128); // gpFifoEntries
        assert_eq!(rd_u32(&b, 0x14), 0x20); // PRIVILEGED_CHANNEL only
        assert_eq!(rd_u32(&b, 0x14) & (1 << 7), 0); // never DENY_PHYSICAL_MODE_CE
        assert_eq!(rd_u32(&b, 0x18), 0); // hContextShare
        assert_eq!(rd_u32(&b, 0x1c), 0); // hVASpace: the TSG's
        assert_eq!(rd_u32(&b, 0x20), h_userd(0));
        // Lane 3's channel names its own GPFIFO.
        let mut b3 = [0u8; NV_CHANNEL_ALLOC_PARAMS_BYTES];
        let p3 = ScrubChannelAlloc {
            h_userd: h_userd(3),
            gpfifo_va: lane_gpfifo_va(3),
            ..p
        };
        assert_eq!(encode_channel_alloc(&mut b3, &p3, false), Some(NV_CHANNEL_ALLOC_PARAMS_BYTES));
        assert_eq!(rd_u64(&b3, 0x08), 0x1_2000_4000 + 3 * 0x5000);
        assert_eq!(rd_u32(&b3, 0x20), 0x5c5c_1035);
        assert!(b[0x24..0x80].iter().all(|&x| x == 0)); // other subdevices, userdOffset
        assert_eq!(rd_u32(&b, 0x80), 0xb); // COPY2
        assert_eq!(rd_u32(&b, 0x84), 0); // cid (output)
                                         // instanceMem, userdMem, ramfcMem, mthdbufMem: (base, size, SYSMEM, CACHED).
        let descs = [
            (0x90, 0x1_0000_1000u64, 0x1000u64),
            (0xa8, 0x1_0000_2000, 0x200),
            (0xc0, 0x1_0000_1000, 0x200),
            (0xd8, 0x1_0000_4000, 0x2000),
        ];
        for (off, base, size) in descs {
            assert_eq!(rd_u64(&b, off), base);
            assert_eq!(rd_u64(&b, off + 8), size);
            assert_eq!(rd_u32(&b, off + 16), 1);
            assert_eq!(rd_u32(&b, off + 20), 0);
        }
        assert_eq!(rd_u32(&b, 0xf0), 0); // hPhysChannelGroup
        let iflags = rd_u32(&b, 0xf4);
        assert_eq!(iflags, 0x16);
        assert_eq!(iflags & 3, 2); // PRIVILEGE_KERNEL
        assert_eq!((iflags >> 2) & 3, ERROR_NOTIFIER_TYPE_NONE);
        assert_eq!((iflags >> 4) & 3, ERROR_NOTIFIER_TYPE_NONE);
        assert!(b[0xf8..NV_CHANNEL_ALLOC_PARAMS_BYTES]
            .iter()
            .all(|&x| x == 0));
        assert_eq!(&b[NV_CHANNEL_ALLOC_PARAMS_BYTES..], &[0xee; 4]);

        assert_eq!(
            encode_channel_alloc(&mut [0u8; NV_CHANNEL_ALLOC_PARAMS_BYTES - 1], &p, false),
            None
        );
        assert_eq!(
            encode_channel_alloc(&mut b, &ScrubChannelAlloc { mthd_bytes: 0, ..p }, false),
            None
        );
    }

    fn put32(b: &mut [u8], off: usize, v: u32) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put64(b: &mut [u8], off: usize, v: u64) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// S13 (B): the lane TSG in both GSP-RM ABIs, every field at the offset GCC gives for the
    /// stock `nvos.h`: `hObjectError@0x00`,
    /// `hObjectEccError@0x04`, `hVASpace@0x08`, `engineType@0x0c`,
    /// `bIsCallingContextVgpuPlugin@0x10`, and on 615.71.09 `reserved@0x14` and
    /// `internalFlags@0x18` (0x14 bytes on 580.178.04, 0x1c on 615.71.09).
    #[test]
    fn tsg_alloc_takes_the_layout_of_the_gsp_abi() {
        assert_eq!(tsg_alloc_bytes(false), 0x14);
        assert_eq!(tsg_alloc_bytes(true), 0x1c);
        assert_eq!(tsg_alloc_bytes(false), NV_CHANNEL_GROUP_ALLOC_PARAMS_BYTES);
        assert_eq!(tsg_alloc_bytes(true), NV_CHANNEL_GROUP_ALLOC_PARAMS_615_BYTES);
        for is_615 in [false, true] {
            let n = if is_615 { 0x1c } else { 0x14 };
            let mut t = [0xeeu8; 0x40];
            assert_eq!(
                encode_tsg_alloc(&mut t, H_VASPACE, copy_engine_type(7), is_615),
                Some(n)
            );
            let mut want = [0u8; 0x1c];
            put32(&mut want, 0x08, H_VASPACE); // hVASpace
            put32(&mut want, 0x0c, 0x10); // engineType = COPY7
            // hObjectError, hObjectEccError, bIsCallingContextVgpuPlugin (and its padding),
            // and on 615 reserved and internalFlags (TSG_ID_VALID clear): 0.
            assert_eq!(&t[..n], &want[..n], "615={is_615}");
            assert!(t[n..].iter().all(|&x| x == 0xee), "615={is_615}: past the block");
            if is_615 {
                assert_eq!(rd_u32(&t, 0x14), 0); // reserved
                assert_eq!(rd_u32(&t, 0x18), 0); // internalFlags
            }
            assert_eq!(encode_tsg_alloc(&mut t[..n - 1], 1, 1, is_615), None);
        }
        // A 580-sized buffer cannot take the 615 block.
        assert_eq!(encode_tsg_alloc(&mut [0u8; 0x14], 1, 1, true), None);
    }

    /// S13 (B): the lane channel in both GSP-RM ABIs, byte for byte at the offsets GCC gives
    /// for the stock `alloc_channel.h`. 615.71.09 inserts
    /// `hHandleVASpace@0x20`: `hUserdMemory` moves 4 bytes, every field from `userdOffset` on
    /// moves 8, and the block grows from 0x170 to 0x178 bytes. The literal offsets are also
    /// checked against `ChannelAllocLayout`, which the RM paths share.
    #[test]
    fn channel_alloc_takes_the_layout_of_the_gsp_abi() {
        let p = ScrubChannelAlloc {
            h_userd: h_userd(6),
            engine_type: copy_engine_type(9),
            gpfifo_va: lane_gpfifo_va(6),
            inst_phys: 0x2_0000_6000,
            userd_phys: 0x2_0001_6000,
            mthd_phys: 0x2_0002_c000,
            mthd_bytes: 0x3000,
        };
        // (ABI, size, hUserdMemory[0], engineType, instanceMem, userdMem, ramfcMem,
        //  mthdbufMem, internalFlags)
        let abis = [
            (false, 0x170, 0x20, 0x80, 0x90, 0xa8, 0xc0, 0xd8, 0xf4),
            (true, 0x178, 0x24, 0x88, 0x98, 0xb0, 0xc8, 0xe0, 0xfc),
        ];
        for (is_615, size, h_userd_off, engine, inst, userd, ramfc, mthd, iflags) in abis {
            let l = ChannelAllocLayout::for_abi(is_615);
            assert_eq!(
                (
                    l.size,
                    l.h_userd_memory,
                    l.engine_type,
                    l.instance_mem,
                    l.userd_mem,
                    l.ramfc_mem,
                    l.mthdbuf_mem,
                    l.internal_flags
                ),
                (size, h_userd_off, engine, inst, userd, ramfc, mthd, iflags),
                "615={is_615}"
            );
            let mut b = [0xeeu8; 0x180];
            assert_eq!(encode_channel_alloc(&mut b, &p, is_615), Some(size));
            let mut want = [0u8; 0x178];
            put64(&mut want, 0x08, 0x1_2000_4000 + 6 * 0x5000); // gpFifoOffset
            put32(&mut want, 0x10, 128); // gpFifoEntries
            put32(&mut want, 0x14, 0x20); // flags: PRIVILEGED_CHANNEL
            put32(&mut want, h_userd_off, h_userd(6)); // hUserdMemory[0]
            put32(&mut want, engine, 0x12); // engineType = COPY9
            let descs = [
                (inst, 0x2_0000_6000u64, 0x1000u64),
                (userd, 0x2_0001_6000, 0x200),
                (ramfc, 0x2_0000_6000, 0x200),
                (mthd, 0x2_0002_c000, 0x3000),
            ];
            for (off, base, bytes) in descs {
                put64(&mut want, off, base);
                put64(&mut want, off + 0x08, bytes);
                put32(&mut want, off + 0x10, 1); // ADDR_SYSMEM
                put32(&mut want, off + 0x14, 0); // CACHED
            }
            put32(&mut want, iflags, 0x16); // PRIVILEGE_KERNEL, no notifiers
            assert_eq!(&b[..size], &want[..size], "615={is_615}");
            assert!(b[size..].iter().all(|&x| x == 0xee), "615={is_615}: past the block");
            if is_615 {
                // Covered by the comparison above, named for the reader: 615's hHandleVASpace,
                // where 580 has hUserdMemory[0], stays 0 as stock 615 sends it.
                assert_eq!(rd_u32(&b, 0x20), 0);
            }
            assert_eq!(encode_channel_alloc(&mut b[..size - 1], &p, is_615), None);
            let no_mthd = ScrubChannelAlloc { mthd_bytes: 0, ..p };
            assert_eq!(encode_channel_alloc(&mut b, &no_mthd, is_615), None);
        }
        // A 580-sized buffer cannot take the 615 block.
        assert_eq!(encode_channel_alloc(&mut [0u8; 0x170], &p, true), None);
    }

    #[test]
    fn ce_choice_skips_grce_absent_and_runlistless_engines() {
        // capsTbl as GA100 CMP 170HX reports it: COPY0/1 GRCE (0xe1), COPY2..9 async (0xe0).
        let mut caps = [0u8; CE_GET_ALL_CAPS_BYTES];
        for ce in 0..10 {
            caps[2 * ce] = if ce < 2 { 0xe1 } else { 0xe0 };
            caps[2 * ce + 1] = 0x03;
        }
        // present == 0: rebuilt from the populated rows.
        assert_eq!(select_scrub_ce(&caps, |_| true), Some(2));
        // COPY2 without a runlist: next async CE.
        assert_eq!(
            select_scrub_ce(&caps, |e| e != copy_engine_type(2)),
            Some(3)
        );
        // An explicit present mask is honoured.
        caps[128] = 0b1111_0011;
        caps[129] = 0;
        assert_eq!(select_scrub_ce(&caps, |_| true), Some(4));
        caps[128] = 0b0000_0011;
        assert_eq!(select_scrub_ce(&caps, |_| true), None);
        assert_eq!(select_scrub_ce(&caps[..135], |_| true), None);
        assert_eq!(
            select_scrub_ce(&[0u8; CE_GET_ALL_CAPS_BYTES], |_| true),
            None
        );
    }

    #[test]
    fn extent_checks_also_want_4k_alignment() {
        let (s, e) = (0x20_0000u64, 0x3_0000_0000u64);
        assert!(scrub_extent_ok(s, 0x1000, s, e));
        assert!(scrub_extent_ok(e - 0x1000, 0x1000, s, e));
        assert!(scrub_extent_ok(s, e - s, s, e));
        // 16-byte aligned is enough for the encoder, not for a caller's extent.
        assert!(scrub_range_ok(s + 0x10, 0x1000, s, e));
        assert!(!scrub_extent_ok(s + 0x10, 0x1000, s, e));
        assert!(!scrub_extent_ok(s, 0x1010, s, e));
        assert!(!scrub_extent_ok(s + 0x800, 0x800, s, e));
        // Everything scrub_range_ok refuses stays refused.
        assert!(!scrub_extent_ok(s - 0x1000, 0x2000, s, e));
        assert!(!scrub_extent_ok(e, 0x1000, s, e));
        assert!(!scrub_extent_ok(s, 0, s, e));
        assert!(!scrub_extent_ok(u64::MAX - 0xfff, 0x2000, s, u64::MAX));
        assert!(!scrub_extent_ok(s, 0x1000, e, s));
        // Every self-test range is a valid extent of a 2 MiB aligned chunk.
        let chunk = 0x4020_0000u64;
        let (b, l) = selftest_body(chunk);
        assert!(scrub_extent_ok(b, l, chunk, chunk + SELFTEST_CHUNK_BYTES));
        assert!(scrub_extent_ok(
            chunk,
            SELFTEST_CHUNK_BYTES,
            chunk,
            chunk + SELFTEST_CHUNK_BYTES
        ));
        let (b, l) = selftest_large_body(chunk);
        assert!(scrub_extent_ok(
            b,
            l,
            chunk,
            chunk + SELFTEST_LARGE_CHUNK_BYTES
        ));
    }

    #[test]
    fn large_selftest_is_one_full_launch_with_windows_on_its_edges() {
        const MIB: u64 = 1 << 20;
        assert_eq!(SCRUB_MAX_LAUNCH_BYTES, 256 * MIB);
        assert_eq!(SELFTEST_LARGE_CHUNK_BYTES, 258 * MIB);
        assert_eq!(SELFTEST_LARGE_CHUNK_BYTES % SELFTEST_ALIGN, 0);
        let chunk = 0x2000_0000u64;
        let (body, len) = selftest_large_body(chunk);
        assert_eq!((body, len), (chunk + MIB, 256 * MIB));
        assert_eq!(
            body + len + SELFTEST_LARGE_GUARD_BYTES,
            chunk + SELFTEST_LARGE_CHUNK_BYTES
        );
        // The production launch size, as one launch that flushes and releases the semaphore.
        assert_eq!(scrub_launch_count(len), 1);
        let l = scrub_launch(body, len, 0).unwrap();
        assert_eq!((l.dst_pa, l.bytes, l.last), (body, 256 * MIB, true));
        let mut w = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &l, 0, 5, &mut w),
            Some(24)
        );
        assert_eq!(w[12], 0x0100_0000); // LINE_LENGTH_IN: 256 MiB in 16-byte elements
        assert_eq!(w[18], 0x0400_258e); // NON_PIPELINED, flush, one-word semaphore

        // Phase B with 4 lanes: 4 x (256 MiB + 1 MiB) + 1 MiB, bodies between guards, each
        // one launch; the 64 MiB fallback has the same shape.
        for (lanes, b) in [(4usize, 256 * MIB), (8, 256 * MIB), (3, 64 * MIB)] {
            let bytes = selftest_large_chunk_bytes(lanes, b);
            assert_eq!(bytes, lanes as u64 * (b + MIB) + MIB);
            let mut prev_end = chunk;
            for k in 0..lanes {
                let s = selftest_large_body_at(chunk, k, b);
                assert_eq!(s - prev_end, MIB, "guard below body {k}");
                assert_eq!(s % 0x1000, 0);
                assert_eq!(scrub_launch_count_split(b, b), 1);
                prev_end = s + b;
            }
            assert_eq!(chunk + bytes - prev_end, MIB, "guard above the last body");
            for i in 0..SELFTEST_LARGE_WINDOWS {
                let win = selftest_large_window_for(i, b).unwrap();
                assert!(win.offset + 2 * SELFTEST_WINDOW_BYTES <= b + 2 * MIB);
            }
        }
        assert_eq!(selftest_large_chunk_bytes(4, 256 * MIB), 1029 * MIB);
        assert_eq!(
            selftest_large_window_for(2, 64 * MIB).unwrap().offset,
            MIB + 64 * MIB - SELFTEST_WINDOW_BYTES
        );
        assert_eq!(SELFTEST_LARGE_FALLBACK_BODY_BYTES, 64 * MIB);

        let w0 = selftest_large_window(0).unwrap();
        let w1 = selftest_large_window(1).unwrap();
        let w2 = selftest_large_window(2).unwrap();
        assert_eq!(selftest_large_window(SELFTEST_LARGE_WINDOWS), None);
        let start = body - chunk;
        let end = start + len;
        // Each window straddles its boundary by one 4 KiB half on each side.
        assert_eq!(w0.offset + SELFTEST_WINDOW_BYTES, start);
        assert_eq!(w1.offset + SELFTEST_WINDOW_BYTES, start + len / 2);
        assert_eq!(w2.offset + SELFTEST_WINDOW_BYTES, end);
        assert_eq!((w0.low_zero, w0.high_zero), (false, true));
        assert_eq!((w1.low_zero, w1.high_zero), (true, true));
        assert_eq!((w2.low_zero, w2.high_zero), (true, false));
        for i in 0..SELFTEST_LARGE_WINDOWS {
            let win = selftest_large_window(i).unwrap();
            let (lo, hi) = (win.offset, win.offset + 2 * SELFTEST_WINDOW_BYTES);
            assert_eq!(lo % SELFTEST_WINDOW_BYTES, 0);
            assert!(hi <= SELFTEST_LARGE_CHUNK_BYTES);
            // A half expected zero lies in the body, a half expected to keep the pattern
            // lies in a guard.
            let mid = lo + SELFTEST_WINDOW_BYTES;
            let in_body = |a: u64, b: u64| a >= start && b <= end;
            let in_guard = |a: u64, b: u64| b <= start || a >= end;
            assert!(if win.low_zero {
                in_body(lo, mid)
            } else {
                in_guard(lo, mid)
            });
            assert!(if win.high_zero {
                in_body(mid, hi)
            } else {
                in_guard(mid, hi)
            });
        }
        assert!(w0.offset + 2 * SELFTEST_WINDOW_BYTES <= w1.offset);
        assert!(w1.offset + 2 * SELFTEST_WINDOW_BYTES <= w2.offset);
    }

    #[test]
    fn range_checks_refuse_everything_outside_the_region() {
        let (s, e) = (0x20_0000u64, 0x3_0000_0000u64);
        assert!(scrub_range_ok(s, 0x1000, s, e));
        assert!(scrub_range_ok(e - 0x10, 0x10, s, e));
        assert!(scrub_range_ok(s, e - s, s, e));
        assert!(!scrub_range_ok(s - 0x10, 0x20, s, e));
        assert!(!scrub_range_ok(e - 0x10, 0x20, s, e));
        assert!(!scrub_range_ok(e, 0x10, s, e));
        assert!(!scrub_range_ok(s, 0, s, e));
        assert!(!scrub_range_ok(s + 8, 0x10, s, e));
        assert!(!scrub_range_ok(s, 0x18, s, e));
        assert!(!scrub_range_ok(u64::MAX - 0xf, 0x20, s, u64::MAX));
        assert!(!scrub_range_ok(s, 0x10, e, s));
        assert!(!scrub_range_ok(s, 0x10, s, s));
    }

    #[test]
    fn launches_split_at_256_mib_and_only_the_last_finishes() {
        const L: u64 = SCRUB_MAX_LAUNCH_BYTES;
        let one = scrub_launch(0x20_0000, 0x10_0000, 0).unwrap();
        assert_eq!(
            one,
            ScrubLaunch {
                dst_pa: 0x20_0000,
                bytes: 0x10_0000,
                index: 0,
                last: true
            }
        );
        assert_eq!(scrub_launch(0x20_0000, 0x10_0000, 1), None);
        let len = 2 * L + 0x1000;
        assert_eq!(scrub_launch_count(len), 3);
        let l0 = scrub_launch(0x40_0000, len, 0).unwrap();
        let l1 = scrub_launch(0x40_0000, len, 1).unwrap();
        let l2 = scrub_launch(0x40_0000, len, 2).unwrap();
        assert_eq!((l0.dst_pa, l0.bytes, l0.last), (0x40_0000, L, false));
        assert_eq!((l1.dst_pa, l1.bytes, l1.last), (0x40_0000 + L, L, false));
        assert_eq!(
            (l2.dst_pa, l2.bytes, l2.last),
            (0x40_0000 + 2 * L, 0x1000, true)
        );
        // A whole 1 GiB launch is no longer a launch size.
        assert!(!scrub_launch_size_ok(1 << 30));
        assert_eq!(scrub_launch(0x40_0000, len, 3), None);
        assert_eq!(scrub_launch_count(SCRUB_MAX_ROUND_BYTES), 64);
        assert!(scrub_launch(0, SCRUB_MAX_ROUND_BYTES, 63).unwrap().last);
        assert_eq!(scrub_launch(0, SCRUB_MAX_ROUND_BYTES + 16, 0), None);
        assert_eq!(scrub_launch(0, 0, 0), None);
        assert_eq!(scrub_launch(8, 0x10, 0), None);
        assert_eq!(scrub_launch(0, 0x18, 0), None);
        assert_eq!(scrub_launch(u64::MAX - 0xf, 0x20, 0), None);
    }

    #[test]
    fn selftest_rounds_use_several_launches_and_finish_once() {
        let (body, len) = selftest_body(0x4020_0000);
        assert_eq!(scrub_launch_count_split(len, SELFTEST_LAUNCH_BYTES), 4);
        assert_eq!(
            scrub_launch_count_split(SELFTEST_CHUNK_BYTES, SELFTEST_LAUNCH_BYTES),
            8
        );
        let mut words = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        let mut covered = 0u64;
        for i in 0..4u32 {
            let l = scrub_launch_split(body, len, i, SELFTEST_LAUNCH_BYTES).unwrap();
            assert_eq!(l.dst_pa, body + covered);
            assert_eq!(l.bytes, SELFTEST_LAUNCH_BYTES);
            assert_eq!(l.last, i == 3);
            let n = encode_scrub_block(AMPERE_DMA_COPY_A, &l, 0, 7, &mut words).unwrap();
            assert_eq!(n, if i == 3 { 24 } else { 20 });
            let launch_dma = words[n - 6];
            let want = match i {
                0 => 0x0400_2582,
                3 => 0x0400_258d,
                _ => 0x0400_2581,
            };
            assert_eq!(launch_dma, want, "launch {i}");
            assert_eq!(words[12], (SELFTEST_LAUNCH_BYTES / 16) as u32);
            covered += l.bytes;
        }
        assert_eq!(covered, SELFTEST_BODY_BYTES);
        assert_eq!(
            scrub_launch_split(body, len, 4, SELFTEST_LAUNCH_BYTES),
            None
        );
        // Round size follows the launch size; unusable launch sizes plan nothing.
        assert_eq!(
            scrub_round_bytes(SELFTEST_LAUNCH_BYTES),
            64 * SELFTEST_LAUNCH_BYTES
        );
        assert_eq!(
            scrub_round_bytes(SCRUB_MAX_LAUNCH_BYTES),
            SCRUB_MAX_ROUND_BYTES
        );
        for bad in [0, 8, 24, 2 * SCRUB_MAX_LAUNCH_BYTES] {
            assert!(!scrub_launch_size_ok(bad));
            assert_eq!(scrub_round_bytes(bad), 0);
            assert_eq!(scrub_launch_count_split(0x1000, bad), 0);
            assert_eq!(scrub_launch_split(0, 0x1000, 0, bad), None);
        }
        assert_eq!(
            scrub_launch_split(0, 65 * SELFTEST_LAUNCH_BYTES, 0, SELFTEST_LAUNCH_BYTES),
            None
        );
    }

    #[test]
    fn scrub_blocks_carry_pipelining_flush_and_semaphores() {
        const GIB: u64 = 1 << 30;
        const L: u64 = SCRUB_MAX_LAUNCH_BYTES;
        let len = L + 0x1000;
        let mut w = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        let first = scrub_launch(0x40_0000, len, 0).unwrap();
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &first, 0, 9, &mut w),
            Some(20)
        );
        assert_eq!(w[12], (L / 16) as u32); // LINE_LENGTH_IN in 16-byte elements
        assert_eq!(w[14], 0x0400_2582); // NON_PIPELINED, no flush, no semaphore
        assert_eq!(&w[15..20], &[0x2004_0004, 0x1, 0x2000_4410, 9, 0x0110_0002]);
        let last = scrub_launch(0x40_0000, len, 1).unwrap();
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &last, 0, 9, &mut w),
            Some(24)
        );
        assert_eq!((w[9], w[10]), (0, 0x1040_0000)); // OFFSET_OUT
        assert_eq!(w[12], 0x100); // 4 KiB / 16
        assert_eq!(&w[13..17], &[0x2003_0090, 0x1, 0x2000_4400, 9]); // CE semaphore
        assert_eq!(w[18], 0x0400_258d); // PIPELINED, flush, one-word semaphore
        let single = scrub_launch(0x40_0000, 0x1000, 0).unwrap();
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &single, 0, 1, &mut w),
            Some(24)
        );
        assert_eq!(w[18], 0x0400_258e); // NON_PIPELINED, flush, one-word semaphore

        let bad = ScrubLaunch {
            dst_pa: 0x40_0000,
            bytes: 0x18,
            index: 0,
            last: true,
        };
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &bad, 0, 1, &mut w),
            None
        );
        let big = ScrubLaunch {
            bytes: 2 * GIB,
            ..single
        };
        assert_eq!(
            encode_scrub_block(AMPERE_DMA_COPY_A, &big, 0, 1, &mut w),
            None
        );

        // GPFIFO entry: GET = PB VA >> 2, GET_HI = VA[39:32], LENGTH = words (30:10).
        assert_eq!(scrub_gp_entry(0, 24), Some(0x0000_6001_2000_0000));
        assert_eq!(scrub_gp_entry(127, 20), Some(0x0000_5001_2000_3f80));
        assert_eq!(scrub_gp_entry(0, 0), None);
        assert_eq!(scrub_gp_entry(0, 25), None);
    }

    #[test]
    fn ring_fifo_retires_in_order_and_refuses_when_short() {
        // Plan item 15.
        let mut r = ScrubRing::new();
        assert_eq!(r.free_entries(), 127);
        assert_eq!(r.reserve(0), None);
        assert_eq!(r.reserve(128), None);
        assert_eq!(r.reserve(1), Some((0, 1)));
        assert_eq!(r.commit(1, 0x1000, 10), Some(1));
        assert_eq!(r.reserve(3), Some((1, 2)));
        assert_eq!(r.commit(3, 0x3000, 20), Some(2));
        assert_eq!((r.put, r.last, r.done), (4, 2, 0));
        assert_eq!((r.outstanding(), r.free_entries(), r.queued_bytes()), (2, 123, 0x4000));
        assert_eq!(
            r.round(1),
            Some(ScrubRound {
                ticket: 2,
                entries: 3,
                bytes: 0x3000,
                deadline_ns: 20
            })
        );
        assert_eq!(r.round(2), None);
        // A semaphore below the oldest payload retires nothing; one at round 1 retires it.
        assert_eq!(r.retire(0), 0);
        assert_eq!(r.retire(1), 1);
        assert_eq!((r.done, r.outstanding(), r.free_entries()), (1, 1, 124));
        // A later payload retires everything up to it, in order.
        assert_eq!(r.retire(7), 1);
        assert_eq!((r.done, r.outstanding(), r.free_entries(), r.queued_bytes()), (2, 0, 127, 0));

        // Refusal when short: 2 background rounds of 10 plus a 64-launch synchronous round fit,
        // and then nothing larger than what is left.
        let mut r = ScrubRing::new();
        assert!(r.commit(10, 1, 0).is_some());
        assert!(r.commit(10, 1, 0).is_some());
        assert!(r.commit(SCRUB_MAX_LAUNCHES_PER_ROUND as u32, 1, 0).is_some());
        assert_eq!(r.free_entries(), 127 - 84);
        assert_eq!(r.reserve(44), None);
        let before = r;
        assert_eq!(r.commit(44, 1, 0), None);
        assert_eq!(r, before, "a refused round changes nothing");
        assert!(r.commit(43, 1, 0).is_some());
        assert_eq!(r.free_entries(), 0);
        assert_eq!(r.reserve(1), None);
        // The round list itself is bounded too.
        let mut r = ScrubRing::new();
        for t in 1..=SCRUB_RING_MAX_ROUNDS as u64 {
            assert_eq!(r.commit(1, 1, 0), Some(t));
        }
        assert_eq!(r.reserve(1), None);
        assert_eq!(r.retire(1), 1);
        assert_eq!(r.reserve(1), Some((8, 9)));

        // GPFIFO put wraps; so does the 32-bit payload, the ticket does not.
        let mut r = ScrubRing::new();
        r.put = 126;
        r.last = u64::from(u32::MAX) - 1;
        r.done = r.last;
        assert_eq!(r.commit(4, 1, 0), Some(0xffff_fffe + 1));
        assert_eq!(r.put, 2);
        assert_eq!(r.commit(1, 1, 0), Some(0x1_0000_0000));
        // The semaphore still holding the first payload has not reached the second (0).
        assert_eq!(r.retire(u32::MAX), 1);
        assert_eq!(r.done, 0xffff_ffff);
        assert!(!sema_reached(u32::MAX, 0));
        assert_eq!(r.retire(0), 1);
        assert_eq!(r.done, 0x1_0000_0000);
        // abandon() drops the rounds of a channel that is gone; `done` stays.
        assert!(r.commit(5, 1, 0).is_some());
        r.abandon();
        assert_eq!((r.outstanding(), r.free_entries(), r.done), (0, 127, 0x1_0000_0000));
        // reset() starts a new channel: first round ticket 1 at GPFIFO entry 0.
        assert!(r.commit(3, 1, 0).is_some());
        r.reset();
        assert_eq!((r.put, r.last, r.done, r.outstanding(), r.queued_bytes()), (0, 0, 0, 0, 0));
        assert_eq!(r.reserve(1), Some((0, 1)));
    }

    #[test]
    fn plan_parts_cover_the_range_evenly() {
        // Plan item 12.
        const MIB: u64 = 1 << 20;
        let mut out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let cases = [
            (0x20_0000u64, 64 * MIB, 4usize),
            (0x20_1000, 3 * MIB + 0x5000, 4),
            (0x3200_0000, 12 * MIB, 8),
            (0x1000, 0x1000, 4),
            (0x1000, MIB, 8),
            (0x40_0000, 4 * MIB + 0x1000, 2),
            (0x40_0000, 6 * MIB + 0x1000, 3),
            (0x40_0000, 1 << 34, 8),
            (0x40_0000, 1 << 34, 1),
            (0x40_0000, 9 * MIB, 16),
            // Page counts that leave 3 and 7 pages over: spread one per part, not lumped.
            (0x40_0000, 8 * MIB + 0x3000, 4),
            (0x3200_0000, 16 * MIB + 0x7000, 8),
        ];
        for (base, len, n) in cases {
            let k = plan_parts(base, len, n, SCRUB_SYNC_MIN_PART_BYTES, &mut out);
            assert!(k >= 1 && k <= n.min(SCRUB_MAX_LANES), "{base:#x}+{len:#x}/{n}: {k}");
            assert_eq!(k as u64, (len / SCRUB_SYNC_MIN_PART_BYTES).clamp(1, n.min(8) as u64));
            let mut cur = base;
            let (mut lo, mut hi) = (u64::MAX, 0u64);
            for &(b, l) in &out[..k] {
                assert_eq!(b, cur, "contiguous and disjoint");
                assert_eq!((b | l) & 0xfff, 0, "4 KiB aligned");
                assert!(l != 0);
                if len >= SCRUB_SYNC_MIN_PART_BYTES {
                    assert!(l >= SCRUB_SYNC_MIN_PART_BYTES, "part {l:#x} of {len:#x}");
                }
                lo = lo.min(l);
                hi = hi.max(l);
                cur += l;
            }
            assert_eq!(cur, base + len, "the parts cover the range exactly");
            assert!(hi - lo <= 0x1000, "even split");
        }
        // Refused: empty, misaligned, overflowing.
        assert_eq!(plan_parts(0x1000, 0, 4, SCRUB_SYNC_MIN_PART_BYTES, &mut out), 0);
        assert_eq!(plan_parts(0x1800, MIB, 4, SCRUB_SYNC_MIN_PART_BYTES, &mut out), 0);
        assert_eq!(plan_parts(0x1000, MIB + 8, 4, SCRUB_SYNC_MIN_PART_BYTES, &mut out), 0);
        assert_eq!(
            plan_parts(u64::MAX - 0xfff, 0x2000, 4, SCRUB_SYNC_MIN_PART_BYTES, &mut out),
            0
        );
        // n = 0 still gives one part.
        assert_eq!(plan_parts(0, 8 * MIB, 0, SCRUB_SYNC_MIN_PART_BYTES, &mut out), 1);
        assert_eq!(out[0], (0, 8 * MIB));
    }

    #[test]
    fn sync_lanes_prefer_idle_then_short_queues() {
        const MIB: u64 = 1 << 20;
        let mut order = [0u8; SCRUB_MAX_LANES];
        let mut q = [0u64; SCRUB_MAX_LANES];
        // Four idle lanes: a 64 MiB scrub uses all of them, lowest first; 2 MiB uses one.
        assert_eq!(sync_lane_order(0x0f, &q, 64 * MIB, 2 * MIB, &mut order), 4);
        assert_eq!(&order[..4], &[0, 1, 2, 3]);
        assert_eq!(sync_lane_order(0x0f, &q, 2 * MIB, 2 * MIB, &mut order), 1);
        assert_eq!(sync_lane_order(0x0f, &q, 5 * MIB, 2 * MIB, &mut order), 2);
        // Background rounds on lanes 2 and 3 (256 MiB queued each): idle lanes first, and the
        // busy ones join only for a scrub whose parts are longer than their queues.
        q[2] = 256 * MIB;
        q[3] = 128 * MIB;
        assert_eq!(sync_lane_order(0x0f, &q, 64 * MIB, 2 * MIB, &mut order), 2);
        assert_eq!(&order[..4], &[0, 1, 3, 2]);
        assert_eq!(sync_lane_order(0x0f, &q, 1 << 30, 2 * MIB, &mut order), 4);
        assert_eq!(sync_lane_order(0x0f, &q, 512 * MIB, 2 * MIB, &mut order), 3);
        // No idle lane: the shortest queue still takes it.
        q = [5 * MIB, 3 * MIB, 3 * MIB, 9 * MIB, 0, 0, 0, 0];
        assert_eq!(sync_lane_order(0x0f, &q, 2 * MIB, 2 * MIB, &mut order), 1);
        assert_eq!(&order[..4], &[1, 2, 0, 3]);
        // Only ready lanes are used; none ready, none used.
        assert_eq!(sync_lane_order(0x0a, &q, 1 << 30, 2 * MIB, &mut order), 2);
        assert_eq!(&order[..2], &[1, 3]);
        assert_eq!(sync_lane_order(0, &q, 1 << 30, 2 * MIB, &mut order), 0);
    }

    /// splitmix64: a fixed-seed generator for the randomized planner tests.
    struct Mix(u64);

    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The equal split of every build before `vram_scrub_sync_split`.
    fn equal_split(
        ready: u8,
        q: &[u64; SCRUB_MAX_LANES],
        base: u64,
        len: u64,
        min_part: u64,
        order: &mut [u8; SCRUB_MAX_LANES],
        out: &mut [(u64, u64); SCRUB_MAX_LANES],
    ) -> usize {
        let lanes = sync_lane_order(ready, q, len, min_part, order);
        plan_parts(base, len, lanes, min_part, out)
    }

    /// When the last part of a split finishes, in bytes: the most each lane used has queued plus
    /// its part (all lanes zero at the same rate).
    fn finish(
        n: usize,
        q: &[u64; SCRUB_MAX_LANES],
        order: &[u8; SCRUB_MAX_LANES],
        out: &[(u64, u64); SCRUB_MAX_LANES],
    ) -> u64 {
        let mut f = 0u64;
        for i in 0..n {
            f = f.max(q[usize::from(order[i])] + out[i].1);
        }
        f
    }

    /// The properties every split must have: one contiguous, 4 KiB-aligned, non-empty part per
    /// lane, lowest first, covering exactly `[base, base + len)` with nothing outside it; each
    /// lane used once and ready; no part below `min_part` (rounded down to whole pages, at least
    /// one) unless one part is the whole range.
    fn check_tiling(
        what: &str,
        n: usize,
        ready: u8,
        base: u64,
        len: u64,
        min_part: u64,
        order: &[u8; SCRUB_MAX_LANES],
        out: &[(u64, u64); SCRUB_MAX_LANES],
    ) {
        assert!(n >= 1 && n <= ready.count_ones() as usize, "{what}: {n} parts, ready {ready:#x}");
        let mut cur = base;
        let mut used = 0u8;
        for i in 0..n {
            let (b, l) = out[i];
            let lane = order[i];
            assert!(usize::from(lane) < SCRUB_MAX_LANES, "{what}: lane {lane}");
            assert!(ready & (1 << lane) != 0, "{what}: lane {lane} is not ready ({ready:#x})");
            assert!(used & (1 << lane) == 0, "{what}: lane {lane} twice");
            used |= 1 << lane;
            assert_eq!(b, cur, "{what}: part {i} at {b:#x}, not {cur:#x}");
            assert!(l != 0 && (b | l) & 0xfff == 0, "{what}: part {i} {b:#x}+{l:#x}");
            assert!(b >= base && b + l <= base + len, "{what}: part {i} outside the range");
            if n > 1 {
                let floor = min_part.max(0x1000) & !0xfff;
                assert!(l >= floor, "{what}: part {i} {l:#x} below the minimum {min_part:#x}");
            }
            cur += l;
        }
        assert_eq!(cur, base + len, "{what}: the parts cover {:#x} of {len:#x}", cur - base);
    }

    #[test]
    fn water_fill_tiles_exactly_and_never_finishes_after_the_equal_split() {
        // Plan item 4.1 host test: exact tiling, no overlap, 4 KiB alignment, parts of at least
        // the minimum unless one part is the whole range, and a finish never later than today's
        // rule, over random queues, sizes and ready masks; the minimum is the kernel's 2 MiB in
        // most cases, else any size, whole pages or not.
        const MIB: u64 = 1 << 20;
        let mut rng = Mix(0x5c5c_4d31_0000_0001);
        let mut order = [0u8; SCRUB_MAX_LANES];
        let mut out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let mut eq_order = [0u8; SCRUB_MAX_LANES];
        let mut eq_out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let (mut better, mut cases) = (0u32, 0u32);
        for _ in 0..200_000 {
            let ready = (rng.below(255) + 1) as u8;
            let mut q = [0u64; SCRUB_MAX_LANES];
            for v in q.iter_mut() {
                *v = match rng.below(6) {
                    0 | 1 => 0,
                    2 => 128 * MIB * rng.below(3),
                    3 => 64 * MIB * rng.below(5),
                    4 => rng.below(1 << 19) << 12,
                    _ => rng.below(1 << 10) << 12,
                };
            }
            let len = match rng.below(5) {
                0 => 512 * MIB,
                1 => (rng.below(64) + 1) * 2 * MIB,
                2 => (rng.below(1 << 18) + 1) << 12,
                3 => (rng.below(1 << 10) + 1) << 12,
                _ => (rng.below(1 << 22) + 1) << 12,
            };
            let base = rng.below(1 << 28) << 12;
            let min_part = match rng.below(8) {
                0 => rng.below(4 * MIB),
                1 => (rng.below(16) + 1) << 12,
                _ => SCRUB_SYNC_MIN_PART_BYTES,
            };
            let n = plan_water_fill(base, len, ready, &q, min_part, &mut order, &mut out);
            check_tiling("water fill", n, ready, base, len, min_part, &order, &out);
            let k = equal_split(ready, &q, base, len, min_part, &mut eq_order, &mut eq_out);
            check_tiling("equal split", k, ready, base, len, min_part, &eq_order, &eq_out);
            let (fw, fe) = (finish(n, &q, &order, &out), finish(k, &q, &eq_order, &eq_out));
            assert!(
                fw <= fe,
                "finish {fw:#x} after the equal split's {fe:#x}: ready {ready:#x} q {q:x?} \
                 len {len:#x} min {min_part:#x}"
            );
            better += u32::from(fw < fe);
            cases += 1;
        }
        // The busy-lane cases this is for do occur in the sample.
        assert!(better > cases / 20, "{better} of {cases} cases finish earlier");
    }

    #[test]
    fn water_fill_is_the_earliest_finish_by_brute_force() {
        // Every split of a few pages over up to 4 lanes (any subset of lanes, any part sizes of
        // at least the minimum unless one lane takes all): the plan's finish is the earliest.
        const PAGE: u64 = 0x1000;
        /// Earliest finish of `left` pages over lanes `lane..` of `q` (pages queued) in `ready`,
        /// each lane used taking at least `min` pages; `used` lanes so far, finishing by `cur`.
        /// Two or more lanes must be used.
        fn best_multi(
            q: &[u64],
            ready: u8,
            left: u64,
            lane: usize,
            used: u32,
            min: u64,
            cur: u64,
        ) -> u64 {
            if lane == q.len() {
                return if left == 0 && used >= 2 { cur } else { u64::MAX };
            }
            let mut b = best_multi(q, ready, left, lane + 1, used, min, cur);
            if ready & (1 << lane) != 0 {
                for p in min..=left {
                    let f = cur.max(q[lane] + p);
                    b = b.min(best_multi(q, ready, left - p, lane + 1, used + 1, min, f));
                }
            }
            b
        }
        /// One lane alone takes the whole range whatever its size; two or more lanes take parts
        /// of at least `min` pages each.
        fn best_split(q: &[u64], ready: u8, total: u64, min: u64) -> u64 {
            let mut b = u64::MAX;
            for (k, &v) in q.iter().enumerate() {
                if ready & (1 << k) != 0 {
                    b = b.min(v + total);
                }
            }
            b.min(best_multi(q, ready, total, 0, 0, min, 0))
        }
        let mut order = [0u8; SCRUB_MAX_LANES];
        let mut out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let mut rng = Mix(0x5c5c_4d31_0000_0002);
        for _ in 0..4_000 {
            let lanes = rng.below(4) as usize + 1;
            let ready = (rng.below((1 << lanes) - 1) + 1) as u8;
            let mut q = [0u64; SCRUB_MAX_LANES];
            for v in q.iter_mut().take(lanes) {
                *v = rng.below(7);
            }
            let total = rng.below(12) + 1;
            let min = rng.below(3) + 1;
            let mut qb = [0u64; SCRUB_MAX_LANES];
            for k in 0..SCRUB_MAX_LANES {
                qb[k] = q[k] * PAGE;
            }
            let (base, len, min_part) = (0x10_0000, total * PAGE, min * PAGE);
            let n = plan_water_fill(base, len, ready, &qb, min_part, &mut order, &mut out);
            check_tiling("brute", n, ready, base, len, min_part, &order, &out);
            let want = best_split(&q[..lanes], ready, total, min) * PAGE;
            assert_eq!(
                finish(n, &qb, &order, &out),
                want,
                "q {:?} ready {ready:#x} pages {total} min {min}",
                &q[..lanes]
            );
        }
    }

    #[test]
    fn water_fill_is_the_equal_split_when_every_lane_is_idle() {
        // Plan item 4.1: identical to today's split (lanes, order and parts) when every lane is
        // idle, for every ready mask and every minimum part (whole pages or not), tiny ranges
        // included: there the finish ties over several lane counts, and the plan takes as many
        // idle lanes as the equal split does.
        const MIB: u64 = 1 << 20;
        let q = [0u64; SCRUB_MAX_LANES];
        let big = [
            MIB,
            2 * MIB - 0x1000,
            2 * MIB,
            4 * MIB + 0x1000,
            6 * MIB + 0x1000,
            8 * MIB + 0x3000,
            16 * MIB + 0x7000,
            64 * MIB,
            512 * MIB,
            512 * MIB + 0x5000,
            1 << 30,
            1 << 34,
        ];
        let lens = big.iter().copied().chain((1..=64u64).map(|pages| pages << 12));
        let mins = [
            SCRUB_SYNC_MIN_PART_BYTES,
            0x1000,
            0,
            3 * MIB,
            0x800,
            0x1800,
            0x2000,
            0x3000,
            0x5800,
            0x7000,
            1 << 40,
        ];
        for ready in 1..=255u8 {
            for len in lens.clone() {
                for min_part in mins {
                    let mut wo = [0xffu8; SCRUB_MAX_LANES];
                    let mut wp = [(1u64, 1u64); SCRUB_MAX_LANES];
                    let mut eo = [0xffu8; SCRUB_MAX_LANES];
                    let mut ep = [(1u64, 1u64); SCRUB_MAX_LANES];
                    let n = plan_water_fill(0x40_0000, len, ready, &q, min_part, &mut wo, &mut wp);
                    let k = equal_split(ready, &q, 0x40_0000, len, min_part, &mut eo, &mut ep);
                    assert_eq!(n, k, "ready {ready:#x} len {len:#x} min {min_part:#x}");
                    assert_eq!(&wo[..n], &eo[..k], "ready {ready:#x} len {len:#x}");
                    assert_eq!(&wp[..n], &ep[..k], "ready {ready:#x} len {len:#x}");
                }
            }
        }
    }

    #[test]
    fn water_fill_goes_around_queued_background_rounds() {
        const MIB: u64 = 1 << 20;
        let mut order = [0u8; SCRUB_MAX_LANES];
        let mut out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let min = SCRUB_SYNC_MIN_PART_BYTES;
        // All 8 lanes hold two 128 MiB background rounds (an all-lane window): the equal split
        // puts a 512 MiB scrub on 2 lanes behind 256 MiB each; water fill spreads it over all 8,
        // 64 MiB each, and finishes at 320 MiB of queued work instead of 512.
        let q = [256 * MIB; SCRUB_MAX_LANES];
        let n = plan_water_fill(0x2000_0000, 512 * MIB, 0xff, &q, min, &mut order, &mut out);
        assert_eq!(n, 8);
        assert_eq!(&order, &[0, 1, 2, 3, 4, 5, 6, 7]);
        for i in 0..8 {
            assert_eq!(out[i], (0x2000_0000 + i as u64 * 64 * MIB, 64 * MIB));
        }
        assert_eq!(finish(n, &q, &order, &out), 320 * MIB);
        let mut eo = [0u8; SCRUB_MAX_LANES];
        let mut ep = [(0u64, 0u64); SCRUB_MAX_LANES];
        let k = equal_split(0xff, &q, 0x2000_0000, 512 * MIB, min, &mut eo, &mut ep);
        assert_eq!((k, finish(k, &q, &eo, &ep)), (2, 512 * MIB));
        // Lanes partly drained: the idlest lanes take more, every lane finishes by the level.
        let q = [0, 64 * MIB, 128 * MIB, 192 * MIB, 256 * MIB, 256 * MIB, 0, 0];
        let n = plan_water_fill(0, 512 * MIB, 0x3f, &q, min, &mut order, &mut out);
        // Lanes 0..5: level (512 + 640) / 5 = 230.4 MiB is below lane 4's queue, so 4 lanes at
        // (512 + 384) / 4 = 224 MiB.
        assert_eq!(n, 4);
        assert_eq!(&order[..4], &[0, 1, 2, 3]);
        let parts: [u64; 4] = [out[0].1, out[1].1, out[2].1, out[3].1];
        assert_eq!(parts, [224 * MIB, 160 * MIB, 96 * MIB, 32 * MIB]);
        assert_eq!(finish(n, &q, &order, &out), 224 * MIB);
        // A lane whose fair share would be below 2 MiB takes exactly 2 MiB when that still
        // beats leaving it out: 6 MiB over an idle lane and one with 2.5 MiB queued finishes at
        // 4.5 MiB (4 + 2 MiB parts) where the equal split finishes at 5.5 MiB and one lane at 6.
        let q = [0, 2 * MIB + MIB / 2, 0, 0, 0, 0, 0, 0];
        let n = plan_water_fill(0, 6 * MIB, 0x03, &q, min, &mut order, &mut out);
        assert_eq!((n, out[0], out[1]), (2, (0, 4 * MIB), (4 * MIB, 2 * MIB)));
        assert_eq!(finish(n, &q, &order, &out), 4 * MIB + MIB / 2);
        let k = equal_split(0x03, &q, 0, 6 * MIB, min, &mut eo, &mut ep);
        assert_eq!((k, finish(k, &q, &eo, &ep)), (2, 5 * MIB + MIB / 2));
        // A short scrub stays on the idlest lane; remainder pages go one each to the idlest.
        let q = [9 * MIB, 3 * MIB, 3 * MIB, 5 * MIB, 0, 0, 0, 0];
        assert_eq!(plan_water_fill(0, 2 * MIB, 0x0f, &q, min, &mut order, &mut out), 1);
        assert_eq!((order[0], out[0]), (1, (0, 2 * MIB)));
        let q = [0u64; SCRUB_MAX_LANES];
        assert_eq!(plan_water_fill(0, 4 * MIB + 0x3000, 0x03, &q, min, &mut order, &mut out), 2);
        assert_eq!((out[0].1, out[1].1), (2 * MIB + 0x2000, 2 * MIB + 0x1000));
        // Refused: empty, misaligned, overflowing, no ready lane.
        assert_eq!(plan_water_fill(0x1000, 0, 0x0f, &q, min, &mut order, &mut out), 0);
        assert_eq!(plan_water_fill(0x1800, MIB, 0x0f, &q, min, &mut order, &mut out), 0);
        assert_eq!(plan_water_fill(0x1000, MIB + 8, 0x0f, &q, min, &mut order, &mut out), 0);
        let top = u64::MAX - 0xfff;
        assert_eq!(plan_water_fill(top, 0x2000, 0x0f, &q, min, &mut order, &mut out), 0);
        assert_eq!(plan_water_fill(0x1000, MIB, 0, &q, min, &mut order, &mut out), 0);
        // Queues near the top of u64 do not overflow the plan.
        let q = [u64::MAX, u64::MAX - 0xfff, 0, 0, 0, 0, 0, 0];
        let n = plan_water_fill(0x1000, 64 * MIB, 0x07, &q, min, &mut order, &mut out);
        check_tiling("huge queues", n, 0x07, 0x1000, 64 * MIB, min, &order, &out);
        assert_eq!((n, order[0]), (1, 2));
    }

    #[test]
    fn water_fill_ties_and_floors_follow_the_equal_split_rules() {
        // On a tie the fewer lanes win, unless the lane that would join is idle; a minimum part
        // that is not whole pages rounds down for the parts while the lane count still keeps
        // m * min_part <= len, as in the equal split.
        const PAGE: u64 = 0x1000;
        let mut order = [0u8; SCRUB_MAX_LANES];
        let mut out = [(0u64, 0u64); SCRUB_MAX_LANES];
        let mut eo = [0u8; SCRUB_MAX_LANES];
        let mut ep = [(0u64, 0u64); SCRUB_MAX_LANES];
        // 4 pages, 1-page floor, lanes 0 and 1 idle and lane 2 one page behind: 2 lanes (2 + 2)
        // and 3 lanes (2 + 1 + 1 behind 1) both finish at 2 pages; the busy lane stays out.
        let q = [0, 0, PAGE, 0, 0, 0, 0, 0];
        let n = plan_water_fill(0, 4 * PAGE, 0x07, &q, PAGE, &mut order, &mut out);
        assert_eq!((n, &order[..2]), (2, &[0u8, 1][..]));
        assert_eq!((out[0], out[1]), ((0, 2 * PAGE), (2 * PAGE, 2 * PAGE)));
        assert_eq!(finish(n, &q, &order, &out), 2 * PAGE);
        // 5 pages over 4 idle lanes: 3 or 4 lanes finish at 2 pages; as the equal split does,
        // the plan takes all 4 (2 + 1 + 1 + 1).
        let q = [0u64; SCRUB_MAX_LANES];
        let n = plan_water_fill(0, 5 * PAGE, 0x0f, &q, PAGE, &mut order, &mut out);
        let parts = [out[0].1, out[1].1, out[2].1, out[3].1].map(|b| b / PAGE);
        assert_eq!((n, parts), (4, [2, 1, 1, 1]));
        let k = equal_split(0x0f, &q, 0, 5 * PAGE, PAGE, &mut eo, &mut ep);
        assert_eq!((&order[..n], &out[..n]), (&eo[..k], &ep[..k]));
        // A minimum of 1.5 pages: 3 pages go to 2 lanes (2 + 1 pages, the floor rounded down to
        // 1 page), finishing at 2 pages, as in the equal split; not to 3 lanes, as 3 * 1.5 pages
        // is more than the range.
        let n = plan_water_fill(0, 3 * PAGE, 0x03, &q, 0x1800, &mut order, &mut out);
        assert_eq!((n, out[0].1, out[1].1), (2, 2 * PAGE, PAGE));
        let k = equal_split(0x03, &q, 0, 3 * PAGE, 0x1800, &mut eo, &mut ep);
        assert_eq!((&order[..n], &out[..n]), (&eo[..k], &ep[..k]));
        assert_eq!(plan_water_fill(0, 3 * PAGE, 0x07, &q, 0x1800, &mut order, &mut out), 2);
        // The same minimum with lane 1 one page behind: 2 + 1 pages, both lanes done at 2.
        let q = [0, PAGE, 0, 0, 0, 0, 0, 0];
        let n = plan_water_fill(0, 3 * PAGE, 0x03, &q, 0x1800, &mut order, &mut out);
        assert_eq!((n, out[0].1, out[1].1), (2, 2 * PAGE, PAGE));
        assert_eq!(finish(n, &q, &order, &out), 2 * PAGE);
        let k = equal_split(0x03, &q, 0, 3 * PAGE, 0x1800, &mut eo, &mut ep);
        assert_eq!(finish(k, &q, &eo, &ep), 2 * PAGE);
    }

    #[test]
    fn the_equal_split_switch_is_todays_split() {
        // vram_scrub_sync_split=0 (and any value but 1) runs exactly sync_lane_order then
        // plan_parts, the split of every build before the switch.
        const MIB: u64 = 1 << 20;
        let mut rng = Mix(0x5c5c_4d31_0000_0003);
        for _ in 0..50_000 {
            let ready = rng.below(256) as u8;
            let mut q = [0u64; SCRUB_MAX_LANES];
            for v in q.iter_mut() {
                *v = if rng.below(2) == 0 { 0 } else { rng.below(1 << 17) << 12 };
            }
            let len = match rng.below(3) {
                0 => rng.below(1 << 20) << 12,
                1 => (rng.below(1 << 20) << 12) | (rng.below(2) << 11),
                _ => (rng.below(64) + 1) * 2 * MIB,
            };
            let base = rng.below(1 << 30) << 12;
            let min_part = [SCRUB_SYNC_MIN_PART_BYTES, 0, 0x1000][rng.below(3) as usize];
            let mut eo = [0xffu8; SCRUB_MAX_LANES];
            let mut ep = [(1u64, 1u64); SCRUB_MAX_LANES];
            let k = equal_split(ready, &q, base, len, min_part, &mut eo, &mut ep);
            for split in [SCRUB_SYNC_SPLIT_EQUAL, 2, 7, u32::MAX] {
                let mut o = [0xffu8; SCRUB_MAX_LANES];
                let mut p = [(1u64, 1u64); SCRUB_MAX_LANES];
                let n = plan_sync_scrub(split, ready, &q, base, len, min_part, &mut o, &mut p);
                assert_eq!((n, o, p), (k, eo, ep), "split {split}");
            }
            let mut o = [0xffu8; SCRUB_MAX_LANES];
            let mut p = [(1u64, 1u64); SCRUB_MAX_LANES];
            let wf = SCRUB_SYNC_SPLIT_WATER_FILL;
            let n = plan_sync_scrub(wf, ready, &q, base, len, min_part, &mut o, &mut p);
            let mut wo = [0xffu8; SCRUB_MAX_LANES];
            let mut wp = [(1u64, 1u64); SCRUB_MAX_LANES];
            assert_eq!(n, plan_water_fill(base, len, ready, &q, min_part, &mut wo, &mut wp));
            assert_eq!((&o[..n], &p[..n]), (&wo[..n], &wp[..n]));
        }
    }

    #[test]
    fn the_all_lane_window_holds_while_hand_outs_miss() {
        // Plan item 4.1 (2): with no hold the window ends exactly when today's rule ends it
        // (CLEAN back at the low watermark), whatever DIRTY and the times say.
        const GIB: u64 = 1 << 30;
        let region = 12 * GIB;
        let low = clean_low_watermark(region);
        let mut rng = Mix(0x5c5c_4d31_0000_0004);
        for _ in 0..100_000 {
            let clean = rng.below(4 * low);
            let dirty = if rng.below(4) == 0 { 0 } else { rng.next() >> rng.below(64) };
            let now = rng.next() >> 1;
            let miss = rng.next() >> 1;
            let region = [region, rng.next() >> 20, 0][rng.below(3) as usize];
            assert_eq!(
                bg_window_ends(clean, dirty, region, now, miss, 0),
                clean >= clean_low_watermark(region)
            );
        }
        assert_eq!(bg_hold_ns(0), 0);
        assert_eq!(bg_hold_ns(20), 20_000_000);
        assert_eq!(bg_hold_ns(u32::MAX), u64::from(SCRUB_BG_HOLD_MAX_MS) * 1_000_000);
        // Hold 20 ms: a miss at t = 1 s; CLEAN back above the watermark 5 ms later keeps the
        // window while DIRTY memory is left; it ends 20 ms after the miss, and at once when
        // DIRTY memory runs out.
        let hold = bg_hold_ns(20);
        let (t0, ms) = (1_000_000_000u64, 1_000_000u64);
        assert!(!bg_window_ends(low, GIB, region, t0 + 5 * ms, t0, hold));
        assert!(!bg_window_ends(low, GIB, region, t0 + 20 * ms - 1, t0, hold));
        assert!(bg_window_ends(low, GIB, region, t0 + 20 * ms, t0, hold));
        assert!(!bg_window_ends(low - 1, GIB, region, t0 + 100 * ms, t0, hold));
        assert!(bg_window_ends(0, 0, region, t0 + ms, t0, hold));
        assert!(bg_window_ends(low - 1, 0, region, t0, t0, hold));
        // A miss after the window opened restarts the hold.
        assert!(!bg_window_ends(low, GIB, region, t0 + 30 * ms, t0 + 15 * ms, hold));
        assert!(bg_window_ends(low, GIB, region, t0 + 35 * ms, t0 + 15 * ms, hold));
        // Today's rule (no hold) would have ended it at once, and kept it open with no DIRTY
        // memory below the watermark.
        assert!(bg_window_ends(low, GIB, region, t0 + 5 * ms, t0, 0));
        assert!(!bg_window_ends(low - 1, 0, region, t0 + 5 * ms, t0, 0));
    }

    #[test]
    fn lane_use_counts_busy_and_idle_while_dirty_time() {
        // Plan item 4.2: per lane, busy time and time idle while DIRTY memory waits.
        let mut u = LaneUse::EMPTY;
        assert_eq!(u.totals(1_000), (0, 0));
        // Idle and nothing DIRTY: nothing counts.
        u.set_dirty(100, false);
        assert_eq!(u.totals(1_000), (0, 0));
        // DIRTY from 100 while idle; a round at 150 ends the idle span and starts a busy one;
        // a second round changes nothing; the last retire at 400 with DIRTY memory still
        // waiting starts a new idle span.
        u.set_dirty(100, true);
        assert_eq!(u.totals(120), (0, 20));
        u.start(150);
        u.start(160);
        assert_eq!(u.totals(300), (150, 50));
        u.set_dirty(200, false); // ignored while busy
        u.set_dirty(250, true);
        u.stop(400, true);
        assert_eq!(u.totals(400), (250, 50));
        assert_eq!(u.totals(450), (250, 100));
        // DIRTY runs out at 500: the idle span closes; a retire with no round queued and no
        // DIRTY memory counts nothing.
        u.set_dirty(500, false);
        u.stop(600, false);
        assert_eq!(u.totals(10_000), (250, 150));
        // A lane that fails while busy closes its span and counts nothing afterwards.
        u.start(1_000);
        u.end(1_300);
        assert_eq!(u.totals(5_000), (550, 150));
        u.set_dirty(5_000, true);
        u.end(5_100);
        assert_eq!(u.totals(9_000), (550, 250));
        // A clock that reads 0 still opens a span, and a clock that goes back counts 0.
        let mut z = LaneUse::EMPTY;
        z.start(0);
        assert_eq!(z.totals(10), (9, 0));
        z.stop(0, true);
        assert_eq!(z.totals(0), (0, 0));
        assert_eq!(z.totals(5), (0, 4));
        // reset is EMPTY, open spans included.
        u.start(9_100);
        u.reset();
        assert_eq!(u, LaneUse::EMPTY);
        z.reset();
        assert_eq!((z, z.totals(u64::MAX)), (LaneUse::EMPTY, (0, 0)));
        // take: the totals so far, then the count starts over, open spans going on from then.
        let mut t = LaneUse::EMPTY;
        t.set_dirty(100, true);
        t.start(150);
        assert_eq!(t.take(400), (250, 50));
        assert_eq!(t.totals(400), (0, 0));
        assert_eq!(t.totals(500), (100, 0), "the busy span goes on from 400");
        t.stop(600, true);
        assert_eq!(t.take(700), (200, 100));
        assert_eq!(t.take(700), (0, 0));
        assert_eq!(t.totals(750), (0, 50), "the idle span goes on from 700");
        t.set_dirty(800, false);
        assert_eq!(t.take(900), (0, 100));
        assert_eq!(t, LaneUse::EMPTY, "nothing open, nothing left");
    }

    /// GET_ALL_CAPS reply of the CMP 170HX: COPY0/1 GRCE (0xe1), COPY2..9 async (0xe0).
    fn cmp170hx_caps() -> [u8; CE_GET_ALL_CAPS_BYTES] {
        let mut caps = [0u8; CE_GET_ALL_CAPS_BYTES];
        for ce in 0..10 {
            caps[2 * ce] = if ce < 2 { 0xe1 } else { 0xe0 };
            caps[2 * ce + 1] = 0x03;
        }
        caps
    }

    #[test]
    fn lanes_take_disjoint_pce_masks_and_never_a_grce() {
        // Plan item 13.
        let caps = cmp170hx_caps();
        let mut out = [(0u32, 0u32); SCRUB_MAX_LANES];
        let mut asked = [0u32; 16];
        let mut n_asked = 0usize;
        // Stock's 1:1 map (COPYk -> PCE k): COPY2.. in order, up to the lane count.
        let n = select_scrub_lanes(
            &caps,
            SCRUB_DEFAULT_CE_MASK,
            4,
            |_| true,
            |ce| {
                asked[n_asked] = ce;
                n_asked += 1;
                Some(1 << ce)
            },
            &mut out,
        );
        assert_eq!(n, 4);
        assert_eq!(&out[..4], &[(2, 4), (3, 8), (4, 0x10), (5, 0x20)]);
        // Every non-GRCE candidate is asked once (the whole map is logged), GRCEs never.
        assert_eq!(&asked[..n_asked], &[2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 8, |_| true, |ce| Some(1 << ce), &mut out),
            8
        );
        assert_eq!(out[7], (9, 0x200));
        // One lane reproduces v1 (COPY2).
        assert_eq!(
            select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 1, |_| true, |ce| Some(1 << ce), &mut out),
            1
        );
        assert_eq!(out[0], (2, 4));
        // Overlapping masks: only the first of a group that shares a PCE becomes a lane.
        let shared = |ce: u32| Some(if ce < 6 { 0x30 } else { 1 << ce });
        let n = select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 8, |_| true, shared, &mut out);
        assert_eq!(&out[..n], &[(2, 0x30), (6, 0x40), (7, 0x80), (8, 0x100), (9, 0x200)]);
        // Zero masks (stubbed LCEs) are skipped; a GRCE is never a lane even in the mask.
        let stubbed = |ce: u32| Some(if ce % 2 == 1 { 0 } else { 1 << ce });
        let n = select_scrub_lanes(&caps, 0x3ff, 8, |_| true, stubbed, &mut out);
        assert_eq!(&out[..n], &[(2, 4), (4, 0x10), (6, 0x40), (8, 0x100)]);
        // The mask and the runlist table both restrict the candidates.
        let n = select_scrub_lanes(
            &caps,
            0x3f0,
            8,
            |et| et != copy_engine_type(5),
            |ce| Some(1 << ce),
            &mut out,
        );
        assert_eq!(&out[..n], &[(4, 0x10), (6, 0x40), (7, 0x80), (8, 0x100), (9, 0x200)]);
        // Every query fails: the layout is unknown, so exactly one lane, on the first
        // candidate in the mask.
        assert_eq!(select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 8, |_| true, |_| None, &mut out), 1);
        assert_eq!(out[0], (2, 0));
        assert_eq!(select_scrub_lanes(&caps, 0x3e0, 8, |_| true, |_| None, &mut out), 1);
        assert_eq!(out[0], (5, 0));
        // Some queries fail: only the known, disjoint ones become lanes.
        let some = |ce: u32| if ce == 3 { None } else { Some(1 << ce) };
        let n = select_scrub_lanes(&caps, 0x3c, 8, |_| true, some, &mut out);
        assert_eq!(&out[..n], &[(2, 4), (4, 0x10), (5, 0x20)]);
        // All stubbed: no lane (known layout, nothing usable). No candidates: none either.
        assert_eq!(select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 8, |_| true, |_| Some(0), &mut out), 0);
        assert_eq!(select_scrub_lanes(&caps, 0x3, 8, |_| true, |ce| Some(1 << ce), &mut out), 0);
        assert_eq!(select_scrub_lanes(&caps, SCRUB_DEFAULT_CE_MASK, 0, |_| true, |_| None, &mut out), 0);
        assert_eq!(select_scrub_lanes(&caps[..135], SCRUB_DEFAULT_CE_MASK, 8, |_| true, |_| None, &mut out), 0);
        // The PCE mask query and the interleave level parameters.
        let mut q = [0xeeu8; CE_GET_CE_PCE_MASK_BYTES];
        assert!(encode_ce_pce_mask_query(&mut q, 4));
        assert_eq!(q, [0xd, 0, 0, 0, 0, 0, 0, 0]);
        assert!(!encode_ce_pce_mask_query(&mut q, SCRUB_MAX_LCE));
        assert!(!encode_ce_pce_mask_query(&mut [0u8; 7], 2));
        assert_eq!(decode_ce_pce_mask(&[0xd, 0, 0, 0, 0x10, 0, 0, 0]), Some(0x10));
        assert_eq!(decode_ce_pce_mask(&[0u8; 7]), None);
        let mut lvl = [0xeeu8; 4];
        assert!(encode_tsg_interleave_level(&mut lvl, TSG_INTERLEAVE_LEVEL_LOW));
        assert_eq!(lvl, [0, 0, 0, 0]);
        assert!(!encode_tsg_interleave_level(&mut [0u8; 3], 0));
    }

    #[test]
    fn lane_vas_and_handles_are_disjoint_inside_one_mapping() {
        // Plan item 14.
        let mapping = (SCRUB_VA_BASE, SCRUB_VA_BASE + rings_bytes(SCRUB_MAX_LANES));
        assert_eq!(rings_bytes(SCRUB_MAX_LANES), 0x28000);
        assert_eq!(rings_bytes(99), 0x28000);
        assert_eq!(rings_bytes(3), 0xf000);
        let mut handles = [0u32; 4 * SCRUB_MAX_LANES];
        let mut nh = 0usize;
        let mut vas = [(0u64, 0u64); 5 * SCRUB_MAX_LANES];
        let mut nv = 0usize;
        for k in 0..SCRUB_MAX_LANES {
            let ring = lane_ring_va(k);
            assert_eq!(ring, SCRUB_VA_BASE + k as u64 * 0x5000);
            assert_eq!(lane_ring_offset(k), k as u64 * 0x5000);
            // Every block, the GPFIFO and both semaphores lie in the lane's own ring.
            let items = [
                (lane_pb_block_va(k, 0), SCRUB_PB_BLOCK_BYTES),
                (lane_pb_block_va(k, 127), SCRUB_PB_BLOCK_BYTES),
                (lane_gpfifo_va(k), 8 * u64::from(SCRUB_GPFIFO_ENTRIES)),
                (lane_ce_sema_va(k), 4),
                (lane_host_sema_va(k), 4),
            ];
            for (va, len) in items {
                assert!(va >= ring && va + len <= ring + SCRUB_RING_BYTES);
                assert!(va >= mapping.0 && va + len <= mapping.1);
                vas[nv] = (va, len);
                nv += 1;
            }
            assert_eq!(lane_ce_sema_va(k) % 16, 0);
            assert_eq!(lane_host_sema_va(k) % 16, 0);
            assert!(lane_host_sema_va(k) < 1 << 40 && lane_ce_sema_va(k) < 1 << 40);
            for h in [h_tsg(k), h_userd(k), h_channel(k), h_copy(k)] {
                assert!(![H_DEVICE, H_SUBDEVICE, H_VASPACE].contains(&h));
                handles[nh] = h;
                nh += 1;
            }
            // The lane's block encodes its own semaphores; its GPFIFO entry points into its
            // own ring.
            let l = ScrubLaunch {
                dst_pa: 0x40_0000,
                bytes: 0x1000,
                index: 0,
                last: true,
            };
            let mut w = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
            assert_eq!(encode_lane_scrub_block(AMPERE_DMA_COPY_A, k, &l, 0, 3, &mut w), Some(24));
            assert_eq!(u64::from(w[14]), lane_ce_sema_va(k) >> 32);
            assert_eq!(u64::from(w[15]), lane_ce_sema_va(k) & 0xffff_ffff);
            assert_eq!(u64::from(w[20]), lane_host_sema_va(k) >> 32);
            assert_eq!(u64::from(w[21]), lane_host_sema_va(k) & 0xffff_ffff);
            let gp = lane_scrub_gp_entry(k, 5, 24).unwrap();
            assert_eq!(gp & 0xffff_fffc, lane_pb_block_va(k, 5) & 0xffff_fffc);
            assert_eq!((gp >> 32) & 0xff, lane_pb_block_va(k, 5) >> 32);
        }
        assert_eq!(h_tsg(0), 0x5c5c_1004);
        assert_eq!(h_copy(7), 0x5c5c_1077);
        assert_eq!((nh, nv), (handles.len(), vas.len()));
        handles.sort_unstable();
        for pair in handles.windows(2) {
            assert!(pair[0] < pair[1], "handles are distinct");
        }
        vas.sort_unstable();
        for pair in vas.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "VAs overlap: {pair:?}");
        }
        // Lane 0 is the v1 layout.
        assert_eq!(lane_ce_sema_va(0), SCRUB_CE_SEMA_VA);
        assert_eq!(lane_host_sema_va(0), SCRUB_HOST_SEMA_VA);
        assert_eq!(lane_gpfifo_va(0), SCRUB_GPFIFO_VA);
        assert_eq!(pb_block_va(9), lane_pb_block_va(0, 9));
        assert_eq!(scrub_gp_entry(9, 20), lane_scrub_gp_entry(0, 9, 20));
        let mut w = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        let l = scrub_launch(0x40_0000, 0x1000, 0).unwrap();
        assert_eq!(encode_lane_scrub_block(AMPERE_DMA_COPY_A, SCRUB_MAX_LANES, &l, 0, 1, &mut w), None);
        assert_eq!(lane_scrub_gp_entry(SCRUB_MAX_LANES, 0, 20), None);
    }

    #[test]
    fn background_rounds_fit_the_gpfifo_with_a_synchronous_round() {
        // Plan item 16: a background round is at most 8 ranges and 128 MiB, which is at most
        // 10 GPFIFO entries with 64 MiB launches; two of them plus a 64-launch synchronous round
        // fit the 127 usable entries.
        const MIB: u64 = 1 << 20;
        assert_eq!(SCRUB_BG_ROUND_ENTRIES, 10);
        assert!(2 * SCRUB_BG_ROUND_ENTRIES + SCRUB_MAX_LAUNCHES_PER_ROUND <= 127);
        let shapes: [&[(u64, u64)]; 6] = [
            &[(0x100_0000, 128 * MIB)],
            &[(0x100_0000, 64 * MIB + 0x1000), (0x900_0000, 64 * MIB - 0x1000)],
            &[
                (0x100_0000, 0x1000),
                (0x200_0000, 0x1000),
                (0x300_0000, 0x1000),
                (0x400_0000, 0x1000),
                (0x500_0000, 0x1000),
                (0x600_0000, 0x1000),
                (0x700_0000, 0x1000),
                (0x800_0000, 128 * MIB - 7 * 0x1000),
            ],
            &[(0x100_0000, 65 * MIB), (0x600_0000, 63 * MIB)],
            &[(0x100_0000, 3 * MIB); 8],
            &[(0x100_0000, 16 * MIB)],
        ];
        for ranges in shapes {
            let bytes: u64 = ranges.iter().map(|r| r.1).sum();
            assert!(ranges.len() <= SCRUB_BG_ROUND_RANGES && bytes <= SCRUB_BG_ROUND_BYTES);
            let n = round_launch_count(ranges, SCRUB_BG_LAUNCH_BYTES);
            assert!(n >= 1 && n <= SCRUB_BG_ROUND_ENTRIES, "{n} entries for {ranges:x?}");
            // The launches cover every range exactly, in order; only the first is
            // NON_PIPELINED and only the last finishes.
            let mut i = 0u32;
            for &(b, l) in ranges {
                let mut off = 0;
                while off < l {
                    let s = (l - off).min(SCRUB_BG_LAUNCH_BYTES);
                    let got = round_launch(ranges, SCRUB_BG_LAUNCH_BYTES, i).unwrap();
                    assert_eq!((got.dst_pa, got.bytes), (b + off, s));
                    assert_eq!(got.index, i);
                    assert_eq!(got.last, u64::from(i) + 1 == n);
                    off += s;
                    i += 1;
                }
            }
            assert_eq!(u64::from(i), n);
            assert_eq!(round_launch(ranges, SCRUB_BG_LAUNCH_BYTES, i), None);
        }
        // The largest possible round: 9 entries (one range of 64 MiB + 4 KiB, seven small).
        let worst = [
            (0x100_0000, 64 * MIB + 0x1000),
            (0x900_0000, 0x1000),
            (0xa00_0000, 0x1000),
            (0xb00_0000, 0x1000),
            (0xc00_0000, 0x1000),
            (0xd00_0000, 0x1000),
            (0xe00_0000, 0x1000),
            (0xf00_0000, 64 * MIB - 7 * 0x1000),
        ];
        assert_eq!(round_launch_count(&worst, SCRUB_BG_LAUNCH_BYTES), 9);
        // Refused rounds.
        assert_eq!(round_launch_count(&[], SCRUB_BG_LAUNCH_BYTES), 0);
        assert_eq!(round_launch_count(&[(0x1000, 0)], SCRUB_BG_LAUNCH_BYTES), 0);
        assert_eq!(round_launch_count(&[(0x1008, 0x1000)], SCRUB_BG_LAUNCH_BYTES), 0);
        assert_eq!(round_launch_count(&[(u64::MAX - 0xf, 0x20)], SCRUB_BG_LAUNCH_BYTES), 0);
        assert_eq!(round_launch_count(&[(0x1000, 0x1000)], 0), 0);
        assert_eq!(round_launch(&[(0x1000, 0x1000)], 0, 0), None);
        // A single-range round is the v1 split.
        let one = [(0x40_0000u64, 3 * SCRUB_MAX_LAUNCH_BYTES + 0x1000)];
        for i in 0..4u32 {
            assert_eq!(
                round_launch(&one, SCRUB_MAX_LAUNCH_BYTES, i),
                scrub_launch_split(one[0].0, one[0].1, i, SCRUB_MAX_LAUNCH_BYTES)
            );
        }
    }

    /// `vram_scrub_bg_lanes=1`: the
    /// background takes the one highest ready lane and leaves every other ready lane, the
    /// lowest always among them, to synchronous hand-outs; a CLEAN miss still opens every ready
    /// lane, and a lone ready lane still serves both. The round plan depends on the ready
    /// lanes only, so one lane holds at most two 128 MiB rounds outstanding where two lanes
    /// held twice that.
    #[test]
    fn background_one_lane() {
        const MIB: u64 = 1 << 20;
        // GA100's eight scrub lanes (vram_scrub_ce_lanes=8).
        assert_eq!(bg_lane_mask(0xff, 1, false), 0x80);
        assert_eq!(bg_lane_mask(0x7f, 1, false), 0x40);
        assert_eq!(bg_lane_mask(0x0f, 1, false), 0x08);
        assert_eq!(bg_lane_mask(0x03, 1, false), 0x02);
        assert_eq!(bg_lane_mask(0x81, 1, false), 0x80);
        assert_eq!(bg_lane_mask(0x04, 1, false), 0x04);
        assert_eq!(bg_lane_mask(0xff, 1, true), 0xff);
        assert_eq!(bg_lane_mask(0, 1, false), 0);
        assert_eq!(bg_round_plan(0x80), (64 * MIB, 1));
        for ready in 0u8..=255 {
            let one = bg_lane_mask(ready, 1, false);
            assert_eq!(bg_lane_mask(ready, 1, true), ready);
            if ready.count_ones() <= 1 {
                assert_eq!(one, ready);
                assert_eq!(bg_round_plan(ready), (SCRUB_BG_LAUNCH_BYTES, 1));
                continue;
            }
            let highest = 1u8 << (7 - ready.leading_zeros());
            let lowest = ready & ready.wrapping_neg();
            assert_eq!(one, highest, "ready {ready:#x}");
            assert_eq!(one & lowest, 0, "ready {ready:#x}");
            assert_eq!(bg_lane_mask(ready, 2, false) & one, one, "ready {ready:#x}");
            assert_eq!(
                bg_round_plan(ready),
                (SCRUB_BG_ROUND_BYTES, SCRUB_BG_ROUNDS_PER_LANE)
            );
            assert_eq!((SCRUB_BG_ROUND_BYTES, SCRUB_BG_ROUNDS_PER_LANE), (128 * MIB, 2));
        }
    }

    #[test]
    fn background_lanes_rounds_sleep_and_fates() {
        const MIB: u64 = 1 << 20;
        // The highest `bg_lanes` ready lanes, never the lowest ready one; every ready lane
        // after a CLEAN miss; the only ready lane on its own.
        assert_eq!(bg_lane_mask(0x0f, 2, false), 0x0c);
        assert_eq!(bg_lane_mask(0x0f, 2, true), 0x0f);
        assert_eq!(bg_lane_mask(0x0f, 8, false), 0x0e);
        assert_eq!(bg_lane_mask(0x0f, 0, false), 0x08);
        assert_eq!(bg_lane_mask(0x03, 2, false), 0x02);
        assert_eq!(bg_lane_mask(0x04, 2, false), 0x04);
        assert_eq!(bg_lane_mask(0xa5, 2, false), 0xa0);
        assert_eq!(bg_lane_mask(0xff, 2, false), 0xc0);
        assert_eq!(bg_lane_mask(0, 2, true), 0);
        // One ready lane: one 64 MiB round at a time; more: two rounds of 128 MiB.
        assert_eq!(bg_round_plan(0x01), (64 * MIB, 1));
        assert_eq!(bg_round_plan(0x20), (64 * MIB, 1));
        assert_eq!(bg_round_plan(0x0f), (128 * MIB, 2));
        assert_eq!(bg_round_plan(0), (64 * MIB, 1));
        // Half the ETA, 200 us to 2 ms.
        assert_eq!(bg_sleep_us(0), 200);
        assert_eq!(bg_sleep_us(1_000_000), 500);
        assert_eq!(bg_sleep_us(3_500_000), 1_750);
        assert_eq!(bg_sleep_us(u64::MAX), 2_000);
        assert_eq!(scrub_eta_ns(128 * MIB, 38_000), 128 * MIB * 1000 / 38_000);
        assert_eq!(scrub_eta_ns(1, 0), 1_000);
        // Low watermark: max(1 GiB, region / 8); a 12.6 GiB region gives about 1.57 GiB.
        assert_eq!(clean_low_watermark(12 << 30), 3 << 29);
        assert_eq!(clean_low_watermark(2 << 30), 1 << 30);
        assert_eq!(
            clean_low_watermark(0x2_ef80_0000 - 0x320_0000),
            (0x2_ef80_0000 - 0x320_0000) / 8
        );

        // Fates of a round by what its lane reports.
        let ready = BgLane {
            known: true,
            failed: false,
            confirmed: false,
            done: 5,
        };
        assert_eq!(bg_round_fate(5, ready, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate(1, ready, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate(6, ready, 9), FbScrubFate::Pending);
        let gone = BgLane {
            failed: true,
            confirmed: true,
            ..ready
        };
        assert_eq!(bg_round_fate(4, gone, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate(6, gone, 9), FbScrubFate::Foreign);
        let unconfirmed = BgLane {
            failed: true,
            confirmed: false,
            ..ready
        };
        assert_eq!(bg_round_fate(5, unconfirmed, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate(6, unconfirmed, 9), FbScrubFate::Quarantine(9));
        // A lane this session never built: nothing writes the range.
        assert_eq!(bg_round_fate(1, BgLane::default(), 9), FbScrubFate::Foreign);
        // Tags carry 40-bit tickets: the comparison wraps with them.
        let wrap = BgLane {
            done: (1 << 40) | 3,
            ..ready
        };
        assert_eq!(bg_round_fate(3, wrap, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate((1 << 40) - 1, wrap, 9), FbScrubFate::Clean);
        assert_eq!(bg_round_fate(4, wrap, 9), FbScrubFate::Pending);
    }

    #[test]
    fn sampled_readback_windows_cover_edges_and_every_block() {
        let mut blocks = [false; (SELFTEST_CHUNK_BYTES / SELFTEST_SAMPLE_BLOCK_BYTES) as usize];
        let body = (SELFTEST_GUARD_BYTES, SELFTEST_GUARD_BYTES + SELFTEST_BODY_BYTES);
        let mut bytes = 0u64;
        for i in 0..SELFTEST_SAMPLE_WINDOWS {
            let w = selftest_sample_window(i).unwrap();
            assert!(w.offset + w.len <= SELFTEST_CHUNK_BYTES);
            assert_eq!((w.offset | w.len) % 8, 0);
            let in_body = w.offset >= body.0 && w.offset + w.len <= body.1;
            let in_guard = w.offset + w.len <= body.0 || w.offset >= body.1;
            assert!(in_body || in_guard, "window {i} straddles an edge");
            assert_eq!(w.zero, in_body, "window {i}");
            if i >= 4 {
                assert_eq!(w.len, SELFTEST_SAMPLE_WINDOW_BYTES);
                blocks[(w.offset / SELFTEST_SAMPLE_BLOCK_BYTES) as usize] = true;
            }
            bytes += w.len;
        }
        assert!(blocks.iter().all(|&b| b), "one window per 64 KiB block");
        // The four edge samples touch both edges of the body.
        assert_eq!(selftest_sample_window(0).unwrap().offset + SELFTEST_EDGE_SAMPLE_BYTES, body.0);
        assert_eq!(selftest_sample_window(1).unwrap().offset, body.0);
        assert_eq!(selftest_sample_window(2).unwrap().offset + SELFTEST_EDGE_SAMPLE_BYTES, body.1);
        assert_eq!(selftest_sample_window(3).unwrap().offset, body.1);
        assert_eq!(selftest_sample_window(SELFTEST_SAMPLE_WINDOWS), None);
        // 384 KiB read instead of 2 MiB.
        assert_eq!(bytes, 384 << 10);
    }

    #[test]
    fn wait_budget_and_throughput() {
        // Self-test rounds (nothing else runs on the copy engines yet).
        assert_eq!(scrub_wait_budget_ns(0, false), 250_000_000);
        // 1 MiB: 250 ms + ~0.24 ms.
        assert_eq!(
            scrub_wait_budget_ns(1 << 20, false),
            250_000_000 + (1u64 << 20) * 1000 / 4294
        );
        // 12 GiB: 250 ms + ~3 s.
        let b = scrub_wait_budget_ns(12 << 30, false);
        assert!(b > 3_000_000_000 && b < 3_300_000_000);
        assert_eq!(scrub_wait_budget_ns(u64::MAX, false), 8_000_000_000);
        // Serving lanes start from stock's 4 s: a 128 MiB background round behind another one,
        // or a 256 MiB synchronous part, gets 4 s plus about 62 ms.
        assert_eq!(scrub_wait_budget_ns(0, true), SCRUB_STALL_NS);
        assert_eq!(
            scrub_wait_budget_ns(256 << 20, true),
            4_000_000_000 + (256u64 << 20) * 1000 / 4294
        );
        assert_eq!(scrub_wait_budget_ns(16 << 30, true), 8_000_000_000);
        assert_eq!(scrub_wait_budget_ns(u64::MAX, true), 8_000_000_000);
        for len in [0u64, 4096, 64 << 20, 1 << 30, 12 << 30] {
            assert!(scrub_wait_budget_ns(len, true) >= scrub_wait_budget_ns(len, false));
            assert!(scrub_wait_budget_ns(len, true) >= SCRUB_STALL_NS);
        }
        // 64 MiB in 50 us = 1342.17 GB/s.
        assert_eq!(throughput_gbps_x100(64 << 20, 50_000), 134_217);
        assert_eq!(throughput_gbps_x100(1, 0), 0);
    }

    #[test]
    fn serving_rounds_time_out_only_when_the_lane_stops_moving() {
        let s = SCRUB_STALL_NS;
        let due = 50_000_000_000u64;
        // Never before the deadline, whatever the progress.
        assert!(!round_hung(due, due, 0));
        assert!(!round_hung(due - 1, due, 0));
        // Past it: hung once the lane has not moved for the stall window...
        assert!(round_hung(due + 1, due, 0));
        assert!(round_hung(due + 1, due, due + 1 - s - 1));
        // ...and not while it moved within the window.
        assert!(!round_hung(due + 1, due, due + 1 - s));
        assert!(!round_hung(due + 2_000_000_000, due, due + 1_000_000_000));
        // A lane that keeps moving gets at most one more stall window past its deadline.
        assert!(!round_hung(due + s, due, due + s));
        assert!(round_hung(due + s + 1, due, due + s + 1));
        // A round starved from its submission (no progress since well before it) times out at
        // its deadline, the stall window plus its bytes after submission: never sooner than
        // stock's 4 s.
        let submit = 7_000_000_000u64;
        let deadline = submit + scrub_wait_budget_ns(256 << 20, true);
        assert!(!round_hung(submit + s, deadline, submit - 1));
        assert!(!round_hung(deadline, deadline, submit - 1));
        assert!(round_hung(deadline + 1, deadline, submit - 1));
        // Progress seen just before the deadline carries it up to one stall window on.
        let moved = deadline - 1_000;
        assert!(!round_hung(deadline + 1, deadline, moved));
        assert!(!round_hung(moved + s, deadline, moved));
        assert!(round_hung(moved + s + 1, deadline, moved));
        // No overflow at the ends of the clock.
        assert!(!round_hung(u64::MAX, u64::MAX, 0));
        assert!(round_hung(u64::MAX, 0, 0));
    }

    #[test]
    fn selftest_layout_guards_the_exact_middle() {
        assert_eq!(SELFTEST_BODY_BYTES, 1 << 20);
        let (b, l) = selftest_body(0x4020_0000);
        assert_eq!((b, l), (0x4028_0000, 0x10_0000));
        assert_eq!(
            b + l + SELFTEST_GUARD_BYTES,
            0x4020_0000 + SELFTEST_CHUNK_BYTES
        );
        assert_eq!(SELFTEST_CHUNK_BYTES % SELFTEST_ALIGN, 0);
        assert!(SELFTEST_LARGE_BODY_BYTES <= SCRUB_MAX_ROUND_BYTES);
    }

    #[test]
    fn scrub_chip_profile_gates_gb202_and_rejects_other_chips() {
        // GA100 is enabled regardless of vram_scrub_ce_gb202 and chip_impl.
        let ga = ScrubChipProfile::for_chip(
            GspFirmwareChipFamily::Ga100,
            Some(ArchFamily::Ampere),
            Some(0x0),
            false,
        )
        .unwrap();
        assert_eq!(ga, ScrubChipProfile::ga100());
        assert_eq!(ga.channel_class, AMPERE_CHANNEL_GPFIFO_A);
        assert_eq!(ga.ce_class, AMPERE_DMA_COPY_A);
        assert!(!ga.mmu_v3);
        assert_eq!(ga.pdb_entries(), 4);
        assert_eq!(ga.max_pb_block_words(), 24);
        assert!(!ga.per_runlist_chram);
        assert!(!ga.require_doorbell_bit30);
        assert!(ga.allow_copy2_fallback);
        assert!(ga.allow_unknown_pce_fallback);
        assert!(!ga.use_blackwell_ce_caps);
        assert!(!ga.use_host_sem_5c);
        assert!(ga.userd_has_gp_get);
        assert!(!ga.readback_gp_put);
        assert!(!ga.evict_l2_on_sysmem_free);

        // GB202 (impl 0x2) is refused by default (vram_scrub_ce_gb202=0).
        assert_eq!(
            ScrubChipProfile::for_chip(
                GspFirmwareChipFamily::Gb20x,
                Some(ArchFamily::Blackwell2),
                Some(GB202_CHIP_IMPLEMENTATION),
                false,
            ),
            None
        );

        // GB202 (impl 0x2) is admitted when vram_scrub_ce_gb202=1.
        let gb = ScrubChipProfile::for_chip(
            GspFirmwareChipFamily::Gb20x,
            Some(ArchFamily::Blackwell2),
            Some(GB202_CHIP_IMPLEMENTATION),
            true,
        )
        .unwrap();
        assert_eq!(gb, ScrubChipProfile::gb202());
        assert_eq!(gb.channel_class, BLACKWELL_CHANNEL_GPFIFO_B);
        assert_eq!(gb.ce_class, BLACKWELL_DMA_COPY_B);
        assert!(gb.mmu_v3);
        assert_eq!(gb.pdb_entries(), 2);
        assert_eq!(gb.max_pb_block_words(), 25);
        assert!(gb.per_runlist_chram);
        assert!(gb.require_doorbell_bit30);
        assert!(!gb.allow_copy2_fallback);
        assert!(!gb.allow_unknown_pce_fallback);
        assert!(gb.use_blackwell_ce_caps);
        assert!(gb.use_host_sem_5c);
        assert!(!gb.userd_has_gp_get);
        assert!(gb.readback_gp_put);
        assert!(gb.evict_l2_on_sysmem_free);

        // Other Blackwell2 dies (GB203=0x3, GB205=0x5, GB206=0x6, GB207=0x7, GB20B=0xb,
        // unknown=None) must be refused even when vram_scrub_ce_gb202=1 (Row 17).
        for bad_impl in [None, Some(0x0), Some(0x3), Some(0x5), Some(0x6), Some(0x7), Some(0xb)] {
            assert_eq!(
                ScrubChipProfile::for_chip(
                    GspFirmwareChipFamily::Gb20x,
                    Some(ArchFamily::Blackwell2),
                    bad_impl,
                    true,
                ),
                None,
                "bad_impl={bad_impl:?}"
            );
        }

        // Rubin shares GspFirmwareChipFamily::Gb20x but has ArchFamily::Rubin: must be refused.
        assert_eq!(
            ScrubChipProfile::for_chip(
                GspFirmwareChipFamily::Gb20x,
                Some(ArchFamily::Rubin),
                Some(GB202_CHIP_IMPLEMENTATION),
                true,
            ),
            None
        );
        // Other families stay refused even with vram_scrub_ce_gb202=1.
        for (gf, af) in [
            (GspFirmwareChipFamily::Tu10x, Some(ArchFamily::Turing)),
            (GspFirmwareChipFamily::Ga10x, Some(ArchFamily::Ampere)),
            (GspFirmwareChipFamily::Ad10x, Some(ArchFamily::Ada)),
            (GspFirmwareChipFamily::Gh100, Some(ArchFamily::Hopper)),
            (GspFirmwareChipFamily::Gb10x, Some(ArchFamily::Blackwell1)),
            (GspFirmwareChipFamily::Gb20y, Some(ArchFamily::Blackwell2)),
            (GspFirmwareChipFamily::Gb20x, None),
        ] {
            assert_eq!(
                ScrubChipProfile::for_chip(gf, af, Some(GB202_CHIP_IMPLEMENTATION), true),
                None,
                "{gf:?} {af:?}"
            );
        }
    }

    #[test]
    fn vaspace_alloc_mmuv3_encodes_va_size_zero() {
        let mut v2 = [0xeeu8; 0x38];
        assert!(encode_vaspace_alloc(&mut v2, false, false));
        assert_eq!(rd_u32(&v2, 0x04), 0x08);
        assert_eq!(rd_u64(&v2, 0x08), SCRUB_VASPACE_SIZE);

        let mut v3 = [0xeeu8; 0x38];
        assert!(encode_vaspace_alloc(&mut v3, false, true));
        assert_eq!(rd_u32(&v3, 0x04), 0x08);
        assert_eq!(rd_u64(&v3, 0x08), 0);
        assert!(v3[0x10..0x38].iter().all(|&x| x == 0));

        let mut v3_replay = [0xeeu8; 0x38];
        assert!(encode_vaspace_alloc(&mut v3_replay, true, true));
        assert_eq!(rd_u32(&v3_replay, 0x04), 0x48);
        assert_eq!(rd_u64(&v3_replay, 0x08), 0);
    }

    #[test]
    fn gb202_profile_block_encoder_uses_cab5_and_sem5c() {
        let profile = ScrubChipProfile::gb202();
        let launch = scrub_launch(0x10_0000_0000, 0x10_0000, 0).unwrap();
        let mut w = [0u32; SCRUB_PB_BLOCK_MAX_WORDS];
        assert_eq!(
            encode_lane_scrub_block_for_profile(&profile, 1, &launch, 0, 0x2a, &mut w),
            Some(25)
        );
        assert_eq!(w[1], BLACKWELL_DMA_COPY_B);
        // Trailing NVCA6F_SEM_ADDR_LO..SEM_EXECUTE on lane 1 host semaphore VA.
        assert_eq!(w[19], 0x2005_0017);
        assert_eq!(w[20], lane_host_sema_va(1) as u32);
        assert_eq!(w[21], (lane_host_sema_va(1) >> 32) as u32);
        assert_eq!(w[22], 0x2a);
        assert_eq!(w[23], 0);
        assert_eq!(w[24], 0x0000_0001);

        // GPFIFO entry: GA100 refuses 25 words while GB202 admits 25 words and matches
        // HostFormat::Hopper { segment_base: 0 } (Row 13).
        assert_eq!(lane_scrub_gp_entry(1, 3, 25), None);
        assert_eq!(
            lane_scrub_gp_entry_for_profile(&ScrubChipProfile::ga100(), 1, 3, 25),
            None
        );
        assert_eq!(
            lane_scrub_gp_entry_for_profile(&profile, 1, 3, 26),
            None
        );
        let gp = lane_scrub_gp_entry_for_profile(&profile, 1, 3, 25).unwrap();
        let hopper_gp = GpEntry::encode(
            HostFormat::Hopper { segment_base: 0 },
            lane_pb_block_va(1, 3),
            25 * 4,
            false,
        )
        .unwrap();
        assert_eq!(gp, hopper_gp.0);
    }

    #[test]
    fn select_scrub_lanes_discovers_gb202_copy4_and_copy5_and_skips_stubbed_copy2() {
        // Mirror RTX PRO 6000 Blackwell (04:01.0) after apply_blackwell_ce_all_caps:
        // present = 0x31 (LCE0 GRCE, LCE4 PCE=0x3, LCE5 PCE=0xc), LCE1..3/6..7 stubbed (0xce).
        let mut caps = [0u8; CE_GET_ALL_CAPS_BYTES];
        caps[0] = CE_CAPS_GRCE | 0xe2; // LCE0: GRCE0 (caps 0x03e3)
        caps[1] = 0x03;
        caps[8] = 0xe4; // LCE4: async SYSMEM_READ (caps 0x03e4)
        caps[9] = 0x03;
        caps[10] = 0xea; // LCE5: async SYSMEM_WRITE (caps 0x03ea)
        caps[11] = 0x03;
        caps[128..136].copy_from_slice(&0x31u64.to_le_bytes());

        let mut lanes = [(0u32, 0u32); SCRUB_MAX_LANES];
        let n = select_scrub_lanes(
            &caps,
            SCRUB_DEFAULT_CE_MASK,
            8,
            |eng| matches!(eng, 0x09 | 0x0d | 0x0e),
            |ce| match ce {
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => Some(0),
            },
            &mut lanes,
        );
        assert_eq!(n, 2);
        assert_eq!(lanes[0], (4, 0x03));
        assert_eq!(lanes[1], (5, 0x0c));

        // Masking to COPY4 only (0x10) selects 1 lane.
        let gb = ScrubChipProfile::gb202();
        let n1 = select_scrub_lanes_for_profile(
            &gb,
            &caps,
            0x10,
            8,
            |eng| matches!(eng, 0x09 | 0x0d | 0x0e),
            |ce| match ce {
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => Some(0),
            },
            &mut lanes,
        );
        assert_eq!(n1, 1);
        assert_eq!(lanes[0], (4, 0x03));

        // Row 14: on GB202, if every PCE query fails (None) and no cache answers, fail closed
        // with 0 lanes instead of creating a PCE-mask-0 fallback lane (unlike GA100).
        let n_gb_fail = select_scrub_lanes_for_profile(
            &gb,
            &caps,
            SCRUB_DEFAULT_CE_MASK,
            8,
            |eng| matches!(eng, 0x09 | 0x0d | 0x0e),
            |_| None,
            &mut lanes,
        );
        assert_eq!(n_gb_fail, 0);
        let n_ga_fallback = select_scrub_lanes_for_profile(
            &ScrubChipProfile::ga100(),
            &caps,
            SCRUB_DEFAULT_CE_MASK,
            8,
            |eng| matches!(eng, 0x09 | 0x0d | 0x0e),
            |_| None,
            &mut lanes,
        );
        assert_eq!(n_ga_fallback, 1);
        assert_eq!(lanes[0], (4, 0));
    }

    #[test]
    fn doorbell_time0_disambiguation_handles_counter_wrap_and_real_faults() {
        const GB202_BOOT42: u32 = 0x1b2a_1000;

        // Normal TIME_0 values (including just outside the 0xbad0_0000..=0xbadf_ffff band and
        // the maximum valid 32 ns aligned counter value 0xffff_ffe0) pass immediately as Live.
        for v in [0u32, 0x1234_56e0, 0xbacf_ffe0, 0xbae0_0000, 0xffff_ffe0] {
            assert_eq!(
                classify_doorbell_time0(0, v),
                DoorbellTime0Verdict::Live,
                "v={v:#010x}"
            );
        }

        // PCI read error or all-ones (link down) are immediately Dead.
        assert_eq!(classify_doorbell_time0(-5, 0x1000), DoorbellTime0Verdict::Dead);
        assert_eq!(classify_doorbell_time0(0, u32::MAX), DoorbellTime0Verdict::Dead);

        // 32 ns aligned counter wraps in 0xbad0_0000..=0xbadf_ffe0 request PMC_BOOT_42 check.
        for v in [0xbad0_0000u32, 0xbad0_1200, 0xbadf_1220, 0xbadf_5040, 0xbadf_ffe0] {
            assert_eq!(
                classify_doorbell_time0(0, v),
                DoorbellTime0Verdict::VerifyBoot42,
                "v={v:#010x}"
            );
        }

        // Unaligned 0xbad0_0000..=0xbadf_ffff values (bits [4:0] non-zero) cannot be a TIME_0
        // timestamp and are immediately Dead without touching PMC_BOOT_42.
        for v in [0xbad0_0001u32, 0xbad0_0010, 0xbadf_1234, 0xbadf_dead, 0xbadf_fff0, 0xbadf_ffff] {
            assert_eq!(
                classify_doorbell_time0(0, v),
                DoorbellTime0Verdict::Dead,
                "v={v:#010x}"
            );
        }

        // The doorbell refusal numbers are a log contract (event 17 detail): pin every value.
        {
            use doorbell_refuse as r;
            assert_eq!(
                [
                    r::INVALID_ARGS, r::NO_SESSION, r::INACTIVE_OR_SHUTDOWN, r::GENERATION_MISMATCH,
                    r::FATAL_SESSION, r::UNSUPPORTED_FAMILY, r::GB202_OPT_IN_OFF, r::CHIP_IMPL_MISMATCH,
                    r::BOOT_DEAD, r::TIME0_READ_ERR, r::TIME0_ALL_ONES, r::BOOT42_READ_ERR,
                    r::BOOT42_MISMATCH, r::WRITE_ERR, r::TIME0_BAD_PRI,
                ],
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            );
        }

        // Static PMC_BOOT_42 confirms liveness only on exact match with non-zero probed_boot42.
        assert!(doorbell_boot42_confirms_live(0, GB202_BOOT42, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(-5, GB202_BOOT42, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(0, GB202_BOOT42, 0));
        assert!(!doorbell_boot42_confirms_live(0, u32::MAX, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(0, 0xbadf_5678, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(0, 0xbad0_0100, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(0, 0, GB202_BOOT42));
        assert!(!doorbell_boot42_confirms_live(0, 0x1b3a_1000, GB202_BOOT42));
    }
}
