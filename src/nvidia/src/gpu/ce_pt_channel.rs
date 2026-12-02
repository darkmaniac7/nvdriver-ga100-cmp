//! Pure `#![no_std]` plan for the kernel Copy-Engine page-table writer (`uvm_pt_ce_write=1`).
//!
//! When `uvm_pt_vidmem` places 4 KiB UVM leaf page tables in VRAM, writing thousands of PTEs
//! over BAR1 from the CPU dominates `map_external` / `unmap` time (especially under a
//! hypervisor). This module defines the chip profile (GA100 `0xc56f`/`0xc6b5` and GB202
//! `0xca6f`/`0xcab5`), copy-engine selection, disjoint GSP-RM handle namespace, ring/staging
//! layout, GB202 `TIME_0`/`PMC_BOOT_42` doorbell liveness validator, and GPFIFO/pushbuffer
//! helpers shared between the kernel engine (`kernel/ce_pt.rs`) and host unit tests.

use crate::gpu::ce_scrub_channel::{
    self, copy_engine_type, CE_CAPS_GRCE, CE_GET_ALL_CAPS_BYTES, SCRUB_FALLBACK_CE,
    SCRUB_GPFIFO_ENTRIES, SCRUB_MAX_LCE, SCRUB_PDB_ENTRIES, SCRUB_VASPACE_FLAGS,
    SCRUB_VASPACE_SIZE,
};
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gsp_cuda_mem_580::NV_VASPACE_ALLOC_PARAMS_BYTES;
use crate::channels::{GpEntry, HostFormat};
use crate::gpu::gsp_boot::GspFirmwareChipFamily;
use crate::rmapi::server::{KERNEL_CE_PT_CLIENT_FIRST, KERNEL_CE_PT_CLIENT_LAST};
use crate::uvm::mmu_v3;
use crate::uvm::pushbuffer::{
    ce_phys_copy_batch_words, encode_ce_phys_copy_batch, CePhysCopyBatchSpec, CePhysCopyOp,
    CE_ADDR_LIMIT, CE_ADDR_LIMIT_57,
};

/// `BLACKWELL_CHANNEL_GPFIFO_B` (`clca6f.h`).
pub const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xca6f;
/// `BLACKWELL_DMA_COPY_B` (`clcab5.h`).
pub const BLACKWELL_DMA_COPY_B: u32 = 0xcab5;
/// Bit 30 (`RUNLIST_DOORBELL_ENABLE`) required in GB202 work-submit tokens.
pub const GB202_DOORBELL_TOKEN_BIT30: u32 = 1 << 30;
/// `NV_PMC_BOOT_42` implementation ID for GB202 (`0x2`).
pub const GB202_CHIP_IMPLEMENTATION: u32 = 0x2;
/// `NV0080_CTRL_DMA_SET_PAGE_DIRECTORY.numEntries` for 6-level 57-bit MMU V3.
pub const CE_PT_PDB_ENTRIES_MMU_V3: u32 = mmu_v3::ROOT_PDE4_ENTRIES;

/// Minimum consecutive 4 KiB PTEs required to use CE DMA instead of CPU BAR1 writes
/// (`64 * 8 = 512` bytes).
pub const CE_PT_MIN_PTES: usize = 64;
/// Minimum byte length corresponding to [`CE_PT_MIN_PTES`].
pub const CE_PT_MIN_BYTES: usize = CE_PT_MIN_PTES * 8;
/// Pre-allocated coherent sysmem staging buffer per GPU: `256 KiB` = `32,768` 8-byte PTEs =
/// `64` full 4 KiB leaf tables = one 128 MiB 4K map in a single CE batch.
pub const CE_PT_STAGING_BYTES: usize = 256 * 1024;
/// Maximum number of `CePhysCopyOp` transfers packed into a single GPFIFO submission.
pub const CE_PT_MAX_BATCH_OPS: usize = 64;

/// Number of GPFIFO entries in the CE PT ring (matches `SCRUB_GPFIFO_ENTRIES = 128`).
pub const CE_PT_GPFIFO_ENTRIES: u32 = SCRUB_GPFIFO_ENTRIES;
/// Two ping-pong 4 KiB pushbuffer blocks (`1024` u32 words each; 64 ops need at most 593 words).
pub const CE_PT_PB_SLOTS: u32 = 2;
pub const CE_PT_PB_BLOCK_BYTES: u64 = 4096;
pub const CE_PT_PB_BLOCK_WORDS: usize = (CE_PT_PB_BLOCK_BYTES as usize) / 4;
/// Offsets within the `16 KiB` coherent sysmem ring DMA allocation.
pub const CE_PT_PB_OFFSET: u64 = 0x0000;
pub const CE_PT_GPFIFO_OFFSET: u64 = 0x2000;
pub const CE_PT_CE_SEMA_OFFSET: u64 = 0x2400;
pub const CE_PT_HOST_SEMA_OFFSET: u64 = 0x2410;
/// Permanent 4 KiB all-zero coherent sysmem page (physical DMA source for bulk 4K unmaps).
pub const CE_PT_ZERO_PAGE_OFFSET: u64 = 0x3000;
/// Total size of the CE PT ring DMA allocation (`16 KiB`, 4 pages).
pub const CE_PT_RING_BYTES: u64 = 0x4000;
/// Channel GPU VA base for the ring mapping (disjoint from `SCRUB_VA_BASE = 0x1_2000_0000`).
pub const CE_PT_VA_BASE: u64 = 0x1_3000_0000;
pub const CE_PT_GPFIFO_VA: u64 = CE_PT_VA_BASE + CE_PT_GPFIFO_OFFSET;
pub const CE_PT_CE_SEMA_VA: u64 = CE_PT_VA_BASE + CE_PT_CE_SEMA_OFFSET;
pub const CE_PT_HOST_SEMA_VA: u64 = CE_PT_VA_BASE + CE_PT_HOST_SEMA_OFFSET;

const _: () = assert!(
    ce_phys_copy_batch_words(CE_PT_MAX_BATCH_OPS, true) <= CE_PT_PB_BLOCK_WORDS
);
const _: () = assert!(
    CE_PT_PB_OFFSET + (CE_PT_PB_SLOTS as u64) * CE_PT_PB_BLOCK_BYTES == CE_PT_GPFIFO_OFFSET
);
const _: () = assert!(
    CE_PT_GPFIFO_OFFSET + (CE_PT_GPFIFO_ENTRIES as u64) * 8 == CE_PT_CE_SEMA_OFFSET
);
const _: () = assert!(CE_PT_ZERO_PAGE_OFFSET + 4096 == CE_PT_RING_BYTES);

/// Disjoint GSP-RM client handle space for up to 8 GPUs x 8 retry attempts.
pub const CE_PT_CLIENT_SLOTS: u32 = 8;
pub const CE_PT_CLIENT_ATTEMPTS: u32 = 8;

#[inline]
pub const fn ce_pt_client_handle(slot: u32, attempt: u32) -> u32 {
    KERNEL_CE_PT_CLIENT_FIRST
        + (slot % CE_PT_CLIENT_SLOTS) * CE_PT_CLIENT_ATTEMPTS
        + (attempt % CE_PT_CLIENT_ATTEMPTS)
}

const _: () = assert!(
    ce_pt_client_handle(CE_PT_CLIENT_SLOTS - 1, CE_PT_CLIENT_ATTEMPTS - 1)
        == KERNEL_CE_PT_CLIENT_LAST
);

/// Object handles inside the CE PT GSP-RM client (disjoint from `ce_scrub` `0x5c5c_*`).
pub const H_PT_DEVICE: u32 = 0x705c_0001;
pub const H_PT_SUBDEVICE: u32 = 0x705c_0002;
pub const H_PT_VASPACE: u32 = 0x705c_0003;
pub const H_PT_TSG: u32 = 0x705c_0010;
pub const H_PT_USERD: u32 = 0x705c_0020;
pub const H_PT_CHANNEL: u32 = 0x705c_0030;
pub const H_PT_COPY: u32 = 0x705c_0040;

/// Exact GSP-RM RM-alloc / RM-control parameter block sizes (byte-for-byte parity with
/// `ce_scrub.rs` and `ce_scrub_channel.rs`).
pub const CLIENT_ALLOC_PARAMS_BYTES: usize = 0;
pub const DEVICE_ALLOC_PARAMS_BYTES: usize = 0x38;
pub const SUBDEVICE_ALLOC_PARAMS_BYTES: usize = 4;
pub const WORK_SUBMIT_TOKEN_BYTES: usize = 4;

/// Self-test timeout (`250 ms`), matching `ce_scrub_channel::SCRUB_SELFTEST_BASE_NS`.
/// Runs at pool creation before user channels contend on the async CE.
pub const CE_PT_SELFTEST_TIMEOUT_NS: u64 = ce_scrub_channel::SCRUB_SELFTEST_BASE_NS;
/// Runtime stall budget without GP_GET / semaphore progress (`4 s`), matching stock
/// `GPU_TIMEOUT_DEFAULT` and `ce_scrub_channel::SCRUB_STALL_NS`.
pub const CE_PT_RUNTIME_STALL_NS: u64 = ce_scrub_channel::SCRUB_STALL_NS;
/// Hard ceiling (`8 s`) for a runtime CE PT wait even when progress is observed.
pub const CE_PT_RUNTIME_MAX_NS: u64 = 8_000_000_000;
/// Bounded wait (`50 ms`) to acquire `GspRpcGuard` before posting a CE PT doorbell.
pub const CE_PT_DOORBELL_WAIT_NS: u64 = 50_000_000;
/// Spin tightly with `cpu_relax` for the first `500 us` before yielding `10 us` between polls.
pub const CE_PT_SPIN_NS: u64 = 500_000;
/// Bounded wait in PCI `.shutdown` for an already-in-flight synchronous CE PT submission.
pub const CE_PT_SHUTDOWN_QUIESCE_NS: u64 = 20_000_000;

/// Whether a runtime CE PT wait due at `deadline_ns` (`t_wait_start + stall_ns`) is hung at `now`:
/// past `deadline_ns` with no progress (GP_GET, host semaphore, or CE semaphore) for `stall_ns`,
/// or more than `stall_ns` past `deadline_ns` regardless of progress (exact `ce_scrub::round_hung`
/// semantics).
#[inline]
pub const fn pt_wait_hung(now: u64, deadline_ns: u64, progress_ns: u64, stall_ns: u64) -> bool {
    now >= deadline_ns
        && (now.saturating_sub(progress_ns) >= stall_ns
            || now.saturating_sub(deadline_ns) >= stall_ns)
}

/// Returns `true` when `pte_count` meets or exceeds the CE bulk write threshold (`>= 64` PTEs).
#[inline]
pub const fn should_use_ce_pt(pte_count: usize) -> bool {
    pte_count >= CE_PT_MIN_PTES
}

/// Pushbuffer block byte offset for GPFIFO submission index `gp_slot` (ping-pong over 2 blocks).
#[inline]
pub const fn pb_block_offset(gp_slot: u32) -> u64 {
    CE_PT_PB_OFFSET + ((gp_slot % CE_PT_PB_SLOTS) as u64) * CE_PT_PB_BLOCK_BYTES
}

/// Channel GPU VA of the pushbuffer block for `gp_slot`.
#[inline]
pub const fn pb_block_va(gp_slot: u32) -> u64 {
    CE_PT_VA_BASE + pb_block_offset(gp_slot)
}

/// Byte offset of GPFIFO entry `gp_slot` inside the ring buffer.
#[inline]
pub const fn gpfifo_entry_offset(gp_slot: u32) -> u64 {
    CE_PT_GPFIFO_OFFSET + ((gp_slot % CE_PT_GPFIFO_ENTRIES) as u64) * 8
}

/// Encodes one GPFIFO entry pointing at `pb_block_va(gp_slot)` with `words` 32-bit method words.
#[inline]
pub fn ce_pt_gp_entry(gp_slot: u32, words: usize) -> Option<u64> {
    if words == 0 || words > CE_PT_PB_BLOCK_WORDS {
        return None;
    }
    GpEntry::encode(
        HostFormat::Turing,
        pb_block_va(gp_slot),
        (words * 4) as u32,
        false,
    )
    .ok()
    .map(|e| e.0)
}

/// Verdict of a GB202 BAR0 `NV_VIRTUAL_FUNCTION_TIME_0` (`0x00bb_0080`) liveness probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellTime0Verdict {
    /// Register read returned a live, non-sentinel value: proceed with the doorbell write.
    Live,
    /// Value is a 32 ns aligned `0xbad0_0000..=0xbadf_ffe0` window that `TIME_0` legally sweeps
    /// for 1.05 ms every 4.295 s: caller must confirm `NV_PMC_BOOT_42 == expected_boot42`.
    NeedsBoot42Confirm,
    /// PCI read error, `0xffff_ffff` link-down, or unaligned `0xbad*` PRI fault: refuse.
    Dead,
}

/// Non-zero refusal codes returned by `gsp_bringup::ring_usermode_doorbell_for_ce_pt`.
pub mod doorbell_refuse {
    pub const INVALID_ARGS: u32 = 1;
    pub const NO_SESSION: u32 = 2;
    pub const INACTIVE_OR_SHUTDOWN: u32 = 3;
    pub const GENERATION_MISMATCH: u32 = 4;
    pub const FATAL_SESSION: u32 = 5;
    pub const UNSUPPORTED_FAMILY: u32 = 6;
    pub const PARAM_DISABLED: u32 = 7;
    pub const BOOT_DEAD: u32 = 8;
    pub const BAD_TIME0: u32 = 9;
    pub const BAD_BOOT42: u32 = 10;
    pub const WRITE_FAILED: u32 = 11;
    pub const RPC_LOCK_TIMEOUT: u32 = 12;
}

/// Classifies a BAR0 `NV_VIRTUAL_FUNCTION_TIME_0` (`0x00bb_0080`) read result `(rc, time0)`.
#[inline]
pub const fn classify_doorbell_time0(rc: i32, time0: u32) -> DoorbellTime0Verdict {
    if rc != 0 || time0 == 0xffff_ffff {
        return DoorbellTime0Verdict::Dead;
    }
    if (time0 & 0xfff0_0000) == 0xbad0_0000 {
        if (time0 & 0x1f) == 0 {
            return DoorbellTime0Verdict::NeedsBoot42Confirm;
        }
        return DoorbellTime0Verdict::Dead;
    }
    DoorbellTime0Verdict::Live
}

/// Confirms BAR0 liveness via static `NV_PMC_BOOT_42` (`0x0000_0a00`) during a `0xbad*`
/// `TIME_0` counter wrap.
#[inline]
pub const fn doorbell_boot42_confirms_live(rc: i32, boot42: u32, expected_boot42: u32) -> bool {
    rc == 0 && expected_boot42 != 0 && boot42 == expected_boot42
}

/// Per-architecture channel and CE parameters for the CE page-table writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CePtChipProfile {
    pub channel_class: u32,
    pub ce_class: u32,
    pub mmu_v3: bool,
    pub per_runlist_chram: bool,
    pub require_doorbell_bit30: bool,
    pub use_blackwell_ce_caps: bool,
    pub use_host_sem_5c: bool,
    pub disable_plc: bool,
    pub addr_limit_57: bool,
    pub readback_gp_put: bool,
    pub evict_l2_on_sysmem_free: bool,
}

impl CePtChipProfile {
    /// GA100 (`Ampere`): 49-bit MMU V2, `0xc56f`/`0xc6b5`, `0x2080_2a0a` caps, legacy
    /// `0x10..0x1c` host semaphore, `DISABLE_PLC = 0`.
    pub const fn ga100() -> Self {
        Self {
            channel_class: ce_scrub_channel::AMPERE_CHANNEL_GPFIFO_A,
            ce_class: ce_scrub_channel::AMPERE_DMA_COPY_A,
            mmu_v3: false,
            per_runlist_chram: false,
            require_doorbell_bit30: false,
            use_blackwell_ce_caps: false,
            use_host_sem_5c: false,
            disable_plc: false,
            addr_limit_57: false,
            readback_gp_put: false,
            evict_l2_on_sysmem_free: false,
        }
    }

    /// GB202 (`Blackwell2`, impl `0x2`): 57-bit MMU V3 (`vaSize=0`, `numEntries=2`),
    /// `0xca6f`/`0xcab5`, per-runlist CHRAM, bit-30 doorbell token, `0x2080_2a0b` caps with
    /// stub stripping, `0x5c..0x6c` host semaphore, `DISABLE_PLC_TRUE`, USERD `GP_PUT`
    /// readback, and GPU L2 sysmem evict before freeing session DMA.
    pub const fn gb202() -> Self {
        Self {
            channel_class: BLACKWELL_CHANNEL_GPFIFO_B,
            ce_class: BLACKWELL_DMA_COPY_B,
            mmu_v3: true,
            per_runlist_chram: true,
            require_doorbell_bit30: true,
            use_blackwell_ce_caps: true,
            use_host_sem_5c: true,
            disable_plc: true,
            addr_limit_57: true,
            readback_gp_put: true,
            evict_l2_on_sysmem_free: true,
        }
    }

    /// True strictly for discrete GB202 (`Gb20x`, `Blackwell2`, `PMC_BOOT_42` impl `0x2`).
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

    /// Resolves the CE PT profile for `(gsp_family, arch_family, chip_impl)`. Rejects
    /// unsupported chips (non-GB202 Blackwell2 dies, Rubin, Turing, Ada, Hopper).
    pub const fn for_chip(
        gsp_family: GspFirmwareChipFamily,
        arch_family: Option<ArchFamily>,
        chip_impl: Option<u32>,
    ) -> Option<Self> {
        match gsp_family {
            GspFirmwareChipFamily::Ga100
                if matches!(arch_family, Some(ArchFamily::Ampere) | None) =>
            {
                Some(Self::ga100())
            }
            _ if Self::is_gb202(gsp_family, arch_family, chip_impl) => Some(Self::gb202()),
            _ => None,
        }
    }

    #[inline]
    pub const fn pdb_entries(self) -> u32 {
        if self.mmu_v3 {
            CE_PT_PDB_ENTRIES_MMU_V3
        } else {
            SCRUB_PDB_ENTRIES
        }
    }

    #[inline]
    pub const fn ce_addr_limit(self) -> u64 {
        if self.addr_limit_57 {
            CE_ADDR_LIMIT_57
        } else {
            CE_ADDR_LIMIT
        }
    }
}

/// Encodes `NV_VASPACE_ALLOCATION_PARAMETERS` for the CE PT channel. On MMU V3 (GB202),
/// `vaSize = 0` so GSP-RM allows the full 57-bit `vaLimitMax` required by `numEntries = 2`.
pub fn encode_pt_vaspace_alloc(out: &mut [u8], replay: bool, mmu_v3: bool) -> bool {
    if out.len() < NV_VASPACE_ALLOC_PARAMS_BYTES {
        return false;
    }
    ce_scrub_channel::zero_params(&mut out[..NV_VASPACE_ALLOC_PARAMS_BYTES]);
    let flags = crate::rmapi::vaspace::gsp_forward_flags(SCRUB_VASPACE_FLAGS, replay);
    out[0x04..0x08].copy_from_slice(&flags.to_le_bytes());
    let va_size = if mmu_v3 { 0 } else { SCRUB_VASPACE_SIZE };
    out[0x08..0x10].copy_from_slice(&va_size.to_le_bytes());
    true
}

/// Reads the `present` bitmask from a 136-byte `NV2080_CTRL_CMD_CE_GET_ALL[_PHYSICAL]_CAPS`
/// reply (`caps[128..136]`), rebuilding it from non-zero 2-byte caps rows when GSP-RM left
/// the explicit mask 0 (same rule as `ce_scrub_channel::caps_present`).
fn caps_present_mask(caps: &[u8]) -> u64 {
    let mut present = u64::from_le_bytes([
        caps[128], caps[129], caps[130], caps[131], caps[132], caps[133], caps[134], caps[135],
    ]);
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

/// Selects one async non-GRCE Copy Engine `(ce_idx, pce_mask, overlapped)` for the CE PT channel.
///
/// - Uses the exact 136-byte `NV2080_CTRL_CE_GET_ALL_CAPS_PARAMS` layout: 2-byte caps rows at
///   `caps[2 * ce..2 * ce + 2]` and `u64 present` mask at `caps[128..136]`.
/// - Calls `has_runlist(copy_engine_type(ce))` and `pce_mask(ce)` for each present non-GRCE
///   async candidate (`COPY2..COPY9`).
/// - Prefers a non-GRCE async CE whose PCE mask and CE index are completely disjoint from
///   `(avoid_pce_mask, avoid_ce_mask)` (active CE scrubber lanes, L3) so PT batches never queue
///   behind 256 MiB scrub launches or share an engine reset domain with a scrub lane, breaking
///   ties toward the highest async CE index (note: on GB202, LCE5 may still share PCEs with GRCE0
///   per GSP mapping, so final default-on CE choice is settled by silicon A/B).
/// - Only when every valid async CE overlaps the scrubber does it fall back to the highest valid
///   async CE and return `overlapped = true` so the caller logs the overlap.
/// - On GB202 (`use_blackwell_ce_caps`), requires `pce_mask(ce) == Some(m)` with `m != 0`
///   (stripping stubbed LCEs; never falls back to `COPY2` or unknown PCE masks).
pub fn select_pt_ce(
    profile: &CePtChipProfile,
    caps: Option<&[u8]>,
    avoid_pce_mask: u32,
    avoid_ce_mask: u32,
    mut has_runlist: impl FnMut(u32) -> bool,
    mut pce_mask: impl FnMut(u32) -> Option<u32>,
) -> Option<(u32, u32, bool)> {
    let mut best_disjoint_known: Option<(u32, u32)> = None;
    let mut best_overlap_known: Option<(u32, u32)> = None;
    let mut best_disjoint_unknown: Option<u32> = None;
    let mut best_overlap_unknown: Option<u32> = None;
    let mut any_known = false;
    if let Some(buf) = caps {
        if buf.len() >= CE_GET_ALL_CAPS_BYTES {
            let present = caps_present_mask(buf);
            let mut ce = 2u32;
            while ce < SCRUB_MAX_LCE {
                let row = 2 * ce as usize;
                let is_present = (present & (1u64 << ce)) != 0;
                let is_grce = (buf[row] & CE_CAPS_GRCE) != 0;
                if is_present && !is_grce && has_runlist(copy_engine_type(ce)) {
                    let ce_bit = 1u32 << ce;
                    match pce_mask(ce) {
                        Some(m) => {
                            any_known = true;
                            if m != 0 {
                                let overlaps = (avoid_ce_mask & ce_bit) != 0
                                    || (m & avoid_pce_mask) != 0;
                                if !overlaps {
                                    best_disjoint_known = Some((ce, m));
                                } else {
                                    best_overlap_known = Some((ce, m));
                                }
                            }
                        }
                        None => {
                            let overlaps = (avoid_ce_mask & ce_bit) != 0;
                            if !overlaps {
                                best_disjoint_unknown = Some(ce);
                            } else if best_overlap_unknown.is_none() {
                                best_overlap_unknown = Some(ce);
                            }
                        }
                    }
                }
                ce += 1;
            }
        }
    }
    if let Some((ce, m)) = best_disjoint_known {
        return Some((ce, m, false));
    }
    if let Some((ce, m)) = best_overlap_known {
        return Some((ce, m, true));
    }
    if !profile.use_blackwell_ce_caps {
        if !any_known {
            if let Some(ce) = best_disjoint_unknown {
                return Some((ce, 0, false));
            }
            if let Some(ce) = best_overlap_unknown {
                return Some((ce, 0, true));
            }
        }
        if has_runlist(copy_engine_type(SCRUB_FALLBACK_CE)) {
            let mask = pce_mask(SCRUB_FALLBACK_CE).unwrap_or(0);
            if mask != 0 || !any_known {
                let overlaps = (avoid_ce_mask & (1u32 << SCRUB_FALLBACK_CE)) != 0
                    || (mask & avoid_pce_mask) != 0;
                return Some((SCRUB_FALLBACK_CE, mask, overlaps));
            }
        }
    }
    None
}

/// Encodes a CE page-table copy batch for `profile` into `out` (at `gp_slot` with `ticket`).
#[inline(never)]
pub fn encode_pt_copy_batch(
    profile: &CePtChipProfile,
    ops: &[CePhysCopyOp],
    ticket: u32,
    out: &mut [u32],
) -> Option<usize> {
    if ops.is_empty() || ops.len() > CE_PT_MAX_BATCH_OPS {
        return None;
    }
    let spec = CePhysCopyBatchSpec {
        class_engine_id: profile.ce_class,
        ce_sema_va: CE_PT_CE_SEMA_VA,
        ce_payload: ticket,
        host_sema_va: CE_PT_HOST_SEMA_VA,
        host_payload: ticket,
        use_host_sem_5c: profile.use_host_sem_5c,
        disable_plc: profile.disable_plc,
        addr_limit_57: profile.addr_limit_57,
    };
    encode_ce_phys_copy_batch(&spec, ops, out)
}

/// Returns the `NV2080_ENGINE_TYPE_COPY(ce)` engine ID for logical CE index `ce`.
#[inline]
pub const fn pt_copy_engine_type(ce: u32) -> u32 {
    copy_engine_type(ce)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmapi::server::{is_kernel_ce_pt_client, is_kernel_scrub_client};

    #[test]
    fn threshold_and_handle_namespace_invariants() {
        assert!(!should_use_ce_pt(0));
        assert!(!should_use_ce_pt(63));
        assert!(should_use_ce_pt(64));
        assert!(should_use_ce_pt(512));

        for slot in 0..CE_PT_CLIENT_SLOTS {
            for attempt in 0..CE_PT_CLIENT_ATTEMPTS {
                let h = ce_pt_client_handle(slot, attempt);
                assert!(is_kernel_ce_pt_client(h));
                assert!(!is_kernel_scrub_client(h));
            }
        }
    }

    #[test]
    fn chip_profile_selection_strict_ga100_and_gb202_only() {
        let ga = CePtChipProfile::for_chip(
            GspFirmwareChipFamily::Ga100,
            Some(ArchFamily::Ampere),
            None,
        )
        .unwrap();
        assert_eq!(ga.channel_class, 0xc56f);
        assert_eq!(ga.ce_class, 0xc6b5);
        assert!(!ga.mmu_v3);
        assert!(!ga.use_host_sem_5c);
        assert!(!ga.disable_plc);
        assert_eq!(ga.pdb_entries(), 4);

        let gb = CePtChipProfile::for_chip(
            GspFirmwareChipFamily::Gb20x,
            Some(ArchFamily::Blackwell2),
            Some(GB202_CHIP_IMPLEMENTATION),
        )
        .unwrap();
        assert_eq!(gb.channel_class, 0xca6f);
        assert_eq!(gb.ce_class, 0xcab5);
        assert!(gb.mmu_v3);
        assert!(gb.per_runlist_chram);
        assert!(gb.require_doorbell_bit30);
        assert!(gb.use_host_sem_5c);
        assert!(gb.disable_plc);
        assert!(gb.evict_l2_on_sysmem_free);
        assert_eq!(gb.pdb_entries(), 2);

        // Non-GB202 Blackwell2 dies (e.g. GB203 impl=0x3) and Rubin/Turing/Hopper are rejected.
        assert!(CePtChipProfile::for_chip(
            GspFirmwareChipFamily::Gb20x,
            Some(ArchFamily::Blackwell2),
            Some(0x3),
        )
        .is_none());
        assert!(CePtChipProfile::for_chip(
            GspFirmwareChipFamily::Gb20x,
            Some(ArchFamily::Rubin),
            Some(0x2),
        )
        .is_none());
        assert!(CePtChipProfile::for_chip(
            GspFirmwareChipFamily::Ad10x,
            Some(ArchFamily::Ada),
            Some(0x2),
        )
        .is_none());
    }

    #[test]
    fn doorbell_time0_classification_handles_wrap_and_faults() {
        assert_eq!(classify_doorbell_time0(0, 0x1234_5680), DoorbellTime0Verdict::Live);
        assert_eq!(
            classify_doorbell_time0(0, 0xbad0_0000),
            DoorbellTime0Verdict::NeedsBoot42Confirm
        );
        assert_eq!(
            classify_doorbell_time0(0, 0xbadf_ffe0),
            DoorbellTime0Verdict::NeedsBoot42Confirm
        );
        assert_eq!(
            classify_doorbell_time0(0, 0xbadf_5620),
            DoorbellTime0Verdict::NeedsBoot42Confirm
        );
        // Unaligned PRI fault (low 5 bits non-zero) refuses immediately
        assert_eq!(classify_doorbell_time0(0, 0xbadf_5601), DoorbellTime0Verdict::Dead);
        assert_eq!(classify_doorbell_time0(0, 0xffff_ffff), DoorbellTime0Verdict::Dead);
        assert_eq!(classify_doorbell_time0(-5, 0x1000), DoorbellTime0Verdict::Dead);

        assert!(doorbell_boot42_confirms_live(0, 0x1b2a_1000, 0x1b2a_1000));
        assert!(!doorbell_boot42_confirms_live(0, 0xffff_ffff, 0x1b2a_1000));
        assert!(!doorbell_boot42_confirms_live(0, 0x1b2a_1000, 0));
        assert!(!doorbell_boot42_confirms_live(-5, 0x1b2a_1000, 0x1b2a_1000));
    }

    #[test]
    fn select_pt_ce_strips_gb202_stubs_and_prefers_async_ce() {
        let mut caps = [0u8; CE_GET_ALL_CAPS_BYTES];
        // Present: COPY0 (GRCE), COPY1 (GRCE), COPY2 (stub pce=0), COPY4 (real), COPY5 (real)
        let present: u64 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5);
        caps[128..136].copy_from_slice(&present.to_le_bytes());
        caps[2 * 0] = CE_CAPS_GRCE;
        caps[2 * 1] = CE_CAPS_GRCE;
        // Mark COPY4 and COPY5 non-GRCE populated rows as well (matches real 0x2080_2a0b reply)
        caps[2 * 4] = 0x04;
        caps[2 * 5] = 0x04;

        let gb = CePtChipProfile::gb202();
        let chosen = select_pt_ce(
            &gb,
            Some(&caps),
            0,
            0,
            |eng| matches!(eng, 11 | 13 | 14), // COPY2, COPY4, COPY5
            |ce| match ce {
                2 => Some(0), // stub LCE
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => None,
            },
        );
        assert_eq!(chosen, Some((5, 0x0c, false)));

        // L3: if the scrubber holds COPY5 (pce_mask 0x0c), PT writer picks disjoint COPY4
        let disjoint = select_pt_ce(
            &gb,
            Some(&caps),
            0x0c,
            1 << 5,
            |eng| matches!(eng, 11 | 13 | 14),
            |ce| match ce {
                2 => Some(0),
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => None,
            },
        );
        assert_eq!(disjoint, Some((4, 0x03, false)));

        // L3: if the scrubber holds COPY4 (pce_mask 0x03), PT writer picks disjoint COPY5
        let disjoint5 = select_pt_ce(
            &gb,
            Some(&caps),
            0x03,
            1 << 4,
            |eng| matches!(eng, 11 | 13 | 14),
            |ce| match ce {
                2 => Some(0),
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => None,
            },
        );
        assert_eq!(disjoint5, Some((5, 0x0c, false)));

        // L3: if every valid async CE overlaps the scrubber, return overlapped=true so caller logs it
        let forced_overlap = select_pt_ce(
            &gb,
            Some(&caps),
            0x0f,
            (1 << 4) | (1 << 5),
            |eng| matches!(eng, 11 | 13 | 14),
            |ce| match ce {
                2 => Some(0),
                4 => Some(0x03),
                5 => Some(0x0c),
                _ => None,
            },
        );
        assert_eq!(forced_overlap, Some((5, 0x0c, true)));

        // Rebuilt present mask when GSP-RM leaves caps[128..136] zero
        caps[128..136].fill(0);
        assert_eq!(
            select_pt_ce(
                &gb,
                Some(&caps),
                0,
                0,
                |eng| matches!(eng, 13 | 14),
                |ce| if ce == 4 { Some(0x10) } else if ce == 5 { Some(0x20) } else { Some(0) },
            ),
            Some((5, 0x20, false))
        );

        // If all GB202 async LCEs are stubs (pce=0) or unknown, fail closed (no COPY2 fallback)
        assert_eq!(select_pt_ce(&gb, Some(&caps), 0, 0, |_| true, |_| Some(0)), None);
        assert_eq!(select_pt_ce(&gb, Some(&caps), 0, 0, |_| true, |_| None), None);

        // GA100 falls back to COPY2 when caps query fails and COPY2 has a runlist
        let ga = CePtChipProfile::ga100();
        assert_eq!(
            select_pt_ce(&ga, None, 0, 0, |eng| eng == copy_engine_type(2), |_| Some(0x4)),
            Some((2, 0x4, false))
        );
        assert_eq!(
            select_pt_ce(&ga, None, 0x4, 1 << 2, |eng| eng == copy_engine_type(2), |_| Some(0x4)),
            Some((2, 0x4, true))
        );
    }

    #[test]
    fn runtime_watchdog_progress_and_hard_cap() {
        let t0 = 1_000_000_000u64;
        let stall = CE_PT_RUNTIME_STALL_NS;
        let deadline = t0 + stall;
        // Before deadline: never hung even with no progress
        assert!(!pt_wait_hung(deadline - 1, deadline, t0, stall));
        // At deadline with no progress since t0: hung
        assert!(pt_wait_hung(deadline, deadline, t0, stall));
        // Past deadline but recent progress: NOT hung yet
        assert!(!pt_wait_hung(deadline + 1_000_000, deadline, deadline - 100_000, stall));
        // Still showing progress past 2x stall (8s hard ceiling): hung
        assert!(pt_wait_hung(deadline + stall, deadline, deadline + stall - 1, stall));
        // Self-test stays 250 ms while runtime stall is 4 s and hard cap is 8 s
        assert_eq!(CE_PT_SELFTEST_TIMEOUT_NS, 250_000_000);
        assert_eq!(CE_PT_RUNTIME_STALL_NS, 4_000_000_000);
        assert_eq!(CE_PT_RUNTIME_MAX_NS, 8_000_000_000);
    }

    #[test]
    fn encode_pt_vaspace_and_batch_gp_entry() {
        let mut buf = [0u8; NV_VASPACE_ALLOC_PARAMS_BYTES];
        assert!(encode_pt_vaspace_alloc(&mut buf, false, false));
        assert_eq!(
            u64::from_le_bytes(buf[0x08..0x10].try_into().unwrap()),
            SCRUB_VASPACE_SIZE
        );
        assert!(encode_pt_vaspace_alloc(&mut buf, false, true));
        assert_eq!(u64::from_le_bytes(buf[0x08..0x10].try_into().unwrap()), 0);

        let ops = [CePhysCopyOp {
            src_pa: 0x2_0000_0000,
            dst_pa: 0x4_0000_0000,
            bytes: 4096,
        }; CE_PT_MAX_BATCH_OPS];
        let mut pb = [0u32; CE_PT_PB_BLOCK_WORDS];
        let words = encode_pt_copy_batch(&CePtChipProfile::gb202(), &ops, 9, &mut pb).unwrap();
        assert_eq!(words, 593);
        assert!(ce_pt_gp_entry(0, words).is_some());
        assert!(ce_pt_gp_entry(1, words).is_some());
        assert_ne!(pb_block_va(0), pb_block_va(1));
        assert_eq!(pb_block_va(2), pb_block_va(0));
    }

    #[test]
    fn rm_rpc_param_sizes_match_ce_scrub_and_gsp_abi() {
        use crate::gpu::gsp_cuda_mem_580::{SET_PAGE_DIR_CTRL_BYTES, TSG_PROMOTE_FAULT_BUF_BYTES};
        use crate::rmapi::gsp_route::{
            ChannelAllocLayout, TSG_ALLOC_PARAMS_BYTES_580, TSG_ALLOC_PARAMS_BYTES_615,
        };

        assert_eq!(CLIENT_ALLOC_PARAMS_BYTES, 0);
        assert_eq!(DEVICE_ALLOC_PARAMS_BYTES, 0x38);
        assert_eq!(SUBDEVICE_ALLOC_PARAMS_BYTES, 4);
        assert_eq!(CE_GET_ALL_CAPS_BYTES, 136);
        assert_eq!(ce_scrub_channel::CE_GET_CE_PCE_MASK_BYTES, 8);
        assert_eq!(NV_VASPACE_ALLOC_PARAMS_BYTES, 0x38);
        assert_eq!(SET_PAGE_DIR_CTRL_BYTES, 0x20);
        assert_eq!(TSG_ALLOC_PARAMS_BYTES_580, 0x14);
        assert_eq!(TSG_ALLOC_PARAMS_BYTES_615, 0x1c);
        assert_eq!(TSG_PROMOTE_FAULT_BUF_BYTES, 0x58);
        assert_eq!(ChannelAllocLayout::R580.size, 0x170);
        assert_eq!(ChannelAllocLayout::R615.size, 0x178);
        assert_eq!(ce_scrub_channel::COPY_ALLOC_PARAMS_BYTES, 8);
        assert_eq!(ce_scrub_channel::GPFIFO_SCHEDULE_BYTES, 3);
        assert_eq!(WORK_SUBMIT_TOKEN_BYTES, 4);

        // encode_device_alloc MUST reject 0x28 and accept 0x38 (regression for .54 0x3b bug)
        let mut short = [0u8; 0x28];
        assert!(!ce_scrub_channel::encode_device_alloc(&mut short, 0xc1e0_7000));
        let mut full = [0u8; DEVICE_ALLOC_PARAMS_BYTES];
        assert!(ce_scrub_channel::encode_device_alloc(&mut full, 0xc1e0_7000));
        assert_eq!(
            u32::from_le_bytes(full[0x04..0x08].try_into().unwrap()),
            0xc1e0_7000
        );
    }
}
