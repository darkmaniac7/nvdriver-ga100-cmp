//! M3 GA100 Platform Features Module for `QuixiAI/nvdriver` (`#![no_std]`).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-allocation Rust implementation of
//! four GA100 open Linux GPU driver platform subsystems:
//!
//! 1. **Feature A (`Ga100MemoryGeometry`, `Ga100MmuLock`, `Ga100Wpr2Bounds`,
//!    `Ga100ExtendedFbPlan`):**
//!    Decodes `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`0x0010_0ce0`) with 12-bit `LOWER_MAG`
//!    (`bits [15:4]`, mask `0x0fff`) and 4-bit `LOWER_SCALE` (`bits [3:0]`) across
//!    8/10/12/40/48/80 GiB GA100 framebuffers (with or without inline ECC bit 30), guards
//!    `NV_PFB_PRI_MMU_LOCK_ADDR_LO`/`HI` (`0x001f_a82c`/`0x001f_a830`, PLM `0x001f_a7c8`)
//!    against unprogrammed all-zero register pairs, computes exact top-of-VRAM
//!    `GspFwWprMeta` WPR2 bounds, and provides an opt-in late-PMA / extended-FB region
//!    reconciliation helper that isolates boot-time WPR2 and aligns VRAM + BAR1 sizing.
//!
//! 2. **Feature B (`Ga100HbmPllPlan`, `Ga100HbmRuntimeController`, `MmioOps`):**
//!    Bounds-checked GA100 HBM2 MCLK PLL frequency scaling (`MHz = 27 * ndiv`, valid
//!    `ndiv` in `36..=57` = `972..=1539 MHz`, `0` = keep/restore stock boot clock, out of
//!    range rejected with `-EINVAL`). Produces a deterministic bounded `MmioOp` sequence
//!    and provides a zero-buffer streaming `MmioOps` executor covering `PLM 0x009a_3c7c`,
//!    write-only multicast `0x0098_bc98` (with PRI no-read guard `0x0098_8000..0x0098_c000`),
//!    PRI fence `0x0012_11fc`, and per-FBPA lock polling + COEFF readback verification
//!    across active non-floorswept FBPAs, with automatic rollback on failure. Supports both
//!    module-load application and live runtime sysfs updates.
//!
//! 3. **Feature C (`Ga100RebarStepDown`, `Ga100Bar1Aperture`, `RebarRestoreState`):**
//!    64 GiB / 128 GiB Resizable BAR1 safety helpers: power-of-two size selection for
//!    8/10/12/40/48/80 GiB cards, step-down fallback on `-ENOSPC` or BAR1/BAR3
//!    `IORESOURCE_UNSET` without breaking probe (and `-ENODEV` only if original size
//!    restoration also fails), static BAR1 aperture clamping against actual assigned
//!    `pci_resource_len(pdev, 1)`, accurate `NV2080_CTRL_CMD_FB_GET_INFO_V2` sizing, and
//!    `>4 GiB` dma-buf scatterlist segmentation.
//!
//! 4. **Feature D (`HostBridgeP2pPolicy`, `Ga100P2pPolicyMode`):**
//!    Host-bridge and root-port aware PCIe P2P admission policy. Allows AMD EPYC / Ryzen
//!    root complexes (`0x1022`) under `Auto` / `AllowAmdEpyc` when ACS is off and IOMMU is
//!    not strict-translating; hard-blocks consumer Intel Raptor Lake / Alder Lake root
//!    ports (`0x8086:0xa70d`, `0xa74d`, `0xa72d`, `0x460d`, `0x464d`, `0x462d`) and host
//!    bridge families (`0x8086:0xa700..=0xa709`, `0xa740`, `0x4660`, etc.) unless
//!    explicitly overridden with `ga100_force_unsafe_p2p=1`, emitting structured warning
//!    reasons for kernel `pr_warn`.
//!
//! Kernel ABI guarantees:
//! - `#![no_std]` and `#![forbid(unsafe_code)]`
//! - Zero heap allocation, zero floating point, compact structs (`<= 160 B`)
//! - Zero large stack arrays in execution paths (stays far below the 1024 B stack gate)

#![forbid(unsafe_code)]

/// Standard Linux negative errno constants returned across C/Rust FFI boundaries.
pub const EINVAL: i32 = -22;
pub const EIO: i32 = -5;
pub const ENODEV: i32 = -19;
pub const ENOSPC: i32 = -28;
pub const ENXIO: i32 = -6;
pub const EPERM: i32 = -1;
pub const ETIMEDOUT: i32 = -110;

const KIB: u64 = 1u64 << 10;
const MIB: u64 = 1u64 << 20;
const GIB: u64 = 1u64 << 30;

/// 2 MiB PMA / large-page alignment boundary for late-PMA extended VRAM regions.
pub const GA100_PMA_CHUNK_ALIGN_BYTES: u64 = 2 * MIB;

#[inline]
const fn align_down(v: u64, align: u64) -> u64 {
    v & !(align - 1)
}

#[inline]
const fn align_up(v: u64, align: u64) -> Option<u64> {
    match v.checked_add(align - 1) {
        Some(sum) => Some(sum & !(align - 1)),
        None => None,
    }
}

// ============================================================================
// Feature A: 12-bit GA100 LOCAL_MEMORY_RANGE, MMU_LOCK, WPR2 & Extended FB
// ============================================================================

/// `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` BAR0 offset (580.178.04 `gp102/dev_fb.h`).
/// Packs `LOWER_SCALE` (`[3:0]`), `LOWER_MAG` (`[15:4]` extended 12-bit / `[9:4]` GP102),
/// and `ECC_MODE` (`[30]`) in a single 32-bit register.
pub const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE: u32 = 0x0010_0ce0;
/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` BAR0 offset (`ga100/dev_fb.h`; sysmem flush page lo).
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR: u32 = 0x0010_0c10;
/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI` BAR0 offset (`ga100/dev_fb.h`; sysmem flush page hi).
pub const NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI: u32 = 0x0010_0c40;
/// `NV_PFB_PRI_MMU_LOCK_CFG_PRIV_LEVEL_MASK` BAR0 offset (`ga100/dev_fb.h`, bit 0 = L0 read).
pub const NV_PFB_PRI_MMU_LOCK_CFG_PRIV_LEVEL_MASK: u32 = 0x001f_a7c8;
/// `NV_PFB_PRI_MMU_LOCK_ADDR_LO` BAR0 offset (`ga100/dev_fb.h`, `(val >> 4) << 12`).
pub const NV_PFB_PRI_MMU_LOCK_ADDR_LO: u32 = 0x001f_a82c;
/// `NV_PFB_PRI_MMU_LOCK_ADDR_HI` BAR0 offset (`ga100/dev_fb.h`, `(val >> 4) << 12`).
pub const NV_PFB_PRI_MMU_LOCK_ADDR_HI: u32 = 0x001f_a830;

/// Canonical GA100 `LOCAL_MEMORY_RANGE` encodings (ECC bit 30 clear).
pub const LMR_GA100_8G: u32 = 0x0000_0208; // mag=0x20 (32), scale=8  -> 32 * 256 MiB = 8 GiB
pub const LMR_GA100_8G_GIB: u32 = 0x0000_008a; // mag=0x08 (8),  scale=10 -> 8 * 1 GiB    = 8 GiB
pub const LMR_GA100_10G: u32 = 0x0000_0288; // mag=0x28 (40), scale=8  -> 40 * 256 MiB = 10 GiB
pub const LMR_GA100_10G_GIB: u32 = 0x0000_00aa; // mag=0x0a (10), scale=10 -> 10 * 1 GiB   = 10 GiB
pub const LMR_GA100_12G: u32 = 0x0000_0308; // mag=0x30 (48), scale=8  -> 48 * 256 MiB = 12 GiB
pub const LMR_GA100_40G: u32 = 0x0000_028a; // mag=0x28 (40), scale=10 -> 40 * 1 GiB   = 40 GiB
pub const LMR_GA100_48G: u32 = 0x0000_030a; // mag=0x30 (48), scale=10 -> 48 * 1 GiB   = 48 GiB
pub const LMR_GA100_80G_EXT: u32 = 0x0000_050a; // mag=0x50 (80), scale=10 -> 80 * 1 GiB = 80 GiB (12-bit MAG)
pub const LMR_GA100_80G_NORM: u32 = 0x0000_028b; // mag=0x28 (40), scale=11 -> 40 * 2 GiB = 80 GiB (6-bit GP102 MAG)

/// Bit 30 of `LOCAL_MEMORY_RANGE`: inline ECC mode (deducts 1/16 of addressable FB).
pub const LMR_ECC_MODE_BIT: u32 = 1 << 30;
/// 6-bit `LOWER_MAG` mask from `published/pascal/gp102/dev_fb.h` (`9:4`).
pub const LMR_LOWER_MAG_GP102_MASK: u32 = 0x003f;
/// 12-bit extended `LOWER_MAG` mask (`15:4`) supporting `0x50a` (80 * 1 GiB) without truncation.
pub const LMR_LOWER_MAG_EXT_MASK: u32 = 0x0fff;
/// 4-bit `LOWER_SCALE` mask (`3:0`).
pub const LMR_LOWER_SCALE_MASK: u32 = 0x000f;

/// Displayless GA100 top-of-FB VGA workspace (`DRF_SIZE(NV_PRAMIN)` = 1 MiB).
pub const GA100_VGA_WORKSPACE_BYTES: u64 = 0x0010_0000;
/// Fixed 1 MiB WPR2 metadata / alignment guard below `gsp_fw_heap_offset`.
pub const GA100_WPR2_META_GUARD_BYTES: u64 = 0x0010_0000;
/// `kgspGetNonWprHeapSize` for TU10x / GA100 (1 MiB).
pub const GA100_NON_WPR_HEAP_BYTES: u64 = 0x0010_0000;
/// `GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X` (8 MiB).
pub const GA100_WPR_HEAP_BASE_RM_BYTES: u64 = 8 << 20;
/// `GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE` (96 MiB).
pub const GA100_WPR_HEAP_CLIENT_ALLOC_BYTES: u64 = 96 << 20;
/// `GSP_FW_HEAP_PARAM_SIZE_PER_GB` (96 KiB per GiB of usable FB).
pub const GA100_WPR_HEAP_PER_GIB_BYTES: u64 = 0x0001_8000;
/// `GSP_FW_HEAP_SIZE_OVERRIDE_LIBOS2_MIN_MB` (64 MiB).
pub const GA100_WPR_HEAP_MIN_MB: u32 = 64;
/// `GSP_FW_HEAP_SIZE_OVERRIDE_LIBOS2_MAX_MB` (256 MiB).
pub const GA100_WPR_HEAP_MAX_MB: u32 = 256;
/// `NV_CBC_MAX_SIZE_BUG_2509894_WAR` (1.5 GiB unprotected floor at bottom of FB).
pub const GA100_BOTTOM_UNPROTECTED_MIN_BYTES: u64 = (3u64 << 30) / 2;

/// Errors produced when decoding GA100 memory geometry, WPR2 bounds, or extended FB layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryGeometryError {
    /// Register read returned 0, all-ones (`0xffff_ffff`), or PRI error (`0xbadx_xxxx`).
    InvalidRegisterValue,
    /// Decoded `LOWER_MAG` is zero or shift overflows `u64`.
    InvalidRangeEncoding,
    /// `NV_PFB_PRI_MMU_LOCK_CFG_PRIV_LEVEL_MASK` bit 0 is clear (host read forbidden).
    MmuLockReadDenied,
    /// `MMU_LOCK` bounds are inconsistent with total usable FB size.
    MmuLockOutOfRange,
    /// Firmware image or bootloader size is zero or exceeds available VRAM.
    InsufficientFramebufferForWpr2,
    /// Post-boot extended FB size is smaller than the boot-time usable FB floor.
    ExtendedFbShrinkRejected,
    /// Boot WPR2 bounds are inconsistent with the boot-time FB geometry.
    BootWpr2Mismatch,
}

impl MemoryGeometryError {
    pub const fn to_errno(self) -> i32 {
        match self {
            Self::InvalidRegisterValue => EIO,
            Self::MmuLockReadDenied => EPERM,
            Self::InvalidRangeEncoding
            | Self::MmuLockOutOfRange
            | Self::InsufficientFramebufferForWpr2
            | Self::ExtendedFbShrinkRejected
            | Self::BootWpr2Mismatch => EINVAL,
        }
    }
}

/// Recognized GA100 raw physical framebuffer capacity tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ga100CapacityTier {
    Fb8GiB,
    Fb10GiB,
    Fb12GiB,
    Fb40GiB,
    Fb48GiB,
    Fb80GiB,
    Other(u64),
}

impl Ga100CapacityTier {
    pub const fn from_raw_bytes(raw_bytes: u64) -> Self {
        match raw_bytes {
            x if x == 8 * GIB => Self::Fb8GiB,
            x if x == 10 * GIB => Self::Fb10GiB,
            x if x == 12 * GIB => Self::Fb12GiB,
            x if x == 40 * GIB => Self::Fb40GiB,
            x if x == 48 * GIB => Self::Fb48GiB,
            x if x == 80 * GIB => Self::Fb80GiB,
            other => Self::Other(other),
        }
    }
}

/// Decoded GA100 VBIOS MMU-locked region (`memmgrReadMmuLock_GA100` / Bug 2974274).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100MmuLock {
    /// Lower byte address of the VBIOS-locked top-of-FB region.
    pub lo: u64,
    /// Inclusive upper byte address aligned up to 64 KiB boundary minus 1.
    pub hi_inclusive: u64,
    /// Page-aligned locked region size in bytes.
    pub size_bytes: u64,
}

impl Ga100MmuLock {
    /// Decodes `MMU_LOCK_ADDR_LO`/`HI` (`0x001f_a82c`/`0x001f_a830`) guarded by
    /// `MMU_LOCK_CFG_PRIV_LEVEL_MASK` (`0x001f_a7c8`).
    ///
    /// Returns `Ok(None)` when VBIOS did not establish a lock: either `hi < lo` (stock
    /// VBIOS disabled pattern) or an unprogrammed all-zero pair (`lo == 0 && hi == 0`),
    /// which would otherwise set `vbios_reserved_offset = 0` and underflow WPR2 placement.
    pub const fn from_raw_regs(
        plm: u32,
        raw_lo: u32,
        raw_hi: u32,
        usable_fb_bytes: u64,
    ) -> Result<Option<Self>, MemoryGeometryError> {
        // Open GA100 PLM registers legitimately read `0xffff_ffff`; a dead PCIe link is
        // still caught below because `raw_lo`/`raw_hi` also read `0xffff_ffff`.
        if is_pri_error(plm) {
            return Err(MemoryGeometryError::InvalidRegisterValue);
        }
        if (plm & 1) == 0 {
            return Err(MemoryGeometryError::MmuLockReadDenied);
        }
        if is_pri_error(raw_lo) || is_pri_error(raw_hi) || raw_lo == u32::MAX || raw_hi == u32::MAX
        {
            return Err(MemoryGeometryError::InvalidRegisterValue);
        }
        let lo = ((raw_lo >> 4) as u64) << 12;
        let hi_raw = ((raw_hi >> 4) as u64) << 12;
        if hi_raw < lo || (lo == 0 && hi_raw == 0) {
            return Ok(None);
        }
        let Some(hi_aligned) = align_up(hi_raw, 0x1_0000) else {
            return Err(MemoryGeometryError::MmuLockOutOfRange);
        };
        if hi_aligned == 0 || lo >= usable_fb_bytes || hi_aligned > usable_fb_bytes {
            return Err(MemoryGeometryError::MmuLockOutOfRange);
        }
        let hi_inclusive = hi_aligned - 1;
        let span = hi_inclusive - lo + 1;
        let Some(size_bytes) = align_up(span, 0x1000) else {
            return Err(MemoryGeometryError::MmuLockOutOfRange);
        };
        Ok(Some(Self {
            lo,
            hi_inclusive,
            size_bytes,
        }))
    }
}

/// Inputs required to place `GspFwWprMeta` WPR2 regions at top-of-VRAM on GA100.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100Wpr2LayoutInputs {
    /// Size of the GSP-RM `.fwimage` ELF payload in bytes (e.g. `30_469_792` for 580.178.04).
    pub elf_bytes: u64,
    /// Unaligned size of the GA100 RISC-V bootloader binary (`gspRmBootUcodeSize`).
    pub bootloader_bytes: u64,
    /// Optional VBIOS MMU-locked top-of-FB lower bound (`memmgrReadMmuLock_GA100`).
    pub mmu_lock_lo: Option<u64>,
    /// Recovery margin below `vbios_reserved_offset` (`0` on normal first boot).
    pub wpr_end_margin: u64,
    /// Optional registry override for GSP-RM WPR heap in MiB (`0` = automatic calculation).
    pub heap_override_mb: u32,
}

/// Computed GA100 top-of-VRAM WPR2 bounds matching `kgspPopulateWprMeta_TU102` (580.178.04).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100Wpr2Bounds {
    pub fb_size: u64,
    pub vga_workspace_offset: u64,
    pub vga_workspace_size: u64,
    pub vbios_reserved_offset: u64,
    pub gsp_fw_wpr_end: u64,
    pub frts_offset: u64,
    pub frts_size: u64,
    pub boot_bin_offset: u64,
    pub gsp_fw_offset: u64,
    pub gsp_fw_heap_offset: u64,
    pub gsp_fw_heap_size: u64,
    pub gsp_fw_wpr_start: u64,
    pub non_wpr_heap_offset: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_rsvd_start: u64,
    /// Total contiguous client-allocatable VRAM `[0, gsp_fw_rsvd_start)`.
    pub usable_client_vram_bytes: u64,
    /// Total top-of-VRAM reservation `[gsp_fw_rsvd_start, fb_size)`.
    pub reserved_top_bytes: u64,
}

impl Ga100Wpr2Bounds {
    pub const fn zeroed() -> Self {
        Self {
            fb_size: 0,
            vga_workspace_offset: 0,
            vga_workspace_size: 0,
            vbios_reserved_offset: 0,
            gsp_fw_wpr_end: 0,
            frts_offset: 0,
            frts_size: 0,
            boot_bin_offset: 0,
            gsp_fw_offset: 0,
            gsp_fw_heap_offset: 0,
            gsp_fw_heap_size: 0,
            gsp_fw_wpr_start: 0,
            non_wpr_heap_offset: 0,
            non_wpr_heap_size: 0,
            gsp_fw_rsvd_start: 0,
            usable_client_vram_bytes: 0,
            reserved_top_bytes: 0,
        }
    }

    /// Encodes `(WPR2_ADDR_LO, WPR2_ADDR_HI)` in hardware 4 KiB-shifted register format
    /// (`(addr >> 12) << 4`), where `HI` points to the base of the final 128 KiB WPR2 block.
    pub const fn expected_wpr2_regs(&self) -> (u32, u32) {
        let lo = ((self.gsp_fw_wpr_start >> 12) << 4) as u32;
        let hi_block = self.gsp_fw_wpr_end.saturating_sub(0x2_0000);
        let hi = ((hi_block >> 12) << 4) as u32;
        (lo, hi)
    }

    /// Verifies every alignment and strict ordering invariant required by GA100 SEC2 Booter.
    pub const fn invariants_hold(&self) -> bool {
        (self.gsp_fw_wpr_end & 0x1_ffff) == 0
            && self.frts_size == 0
            && self.frts_offset == self.gsp_fw_wpr_end
            && (self.boot_bin_offset & 0xfff) == 0
            && (self.gsp_fw_offset & 0xffff) == 0
            && (self.gsp_fw_heap_offset & 0xf_ffff) == 0
            && (self.gsp_fw_heap_size & 0xf_ffff) == 0
            && (self.gsp_fw_wpr_start & 0xf_ffff) == 0
            && (self.non_wpr_heap_offset & 0xf_ffff) == 0
            && self.gsp_fw_rsvd_start == self.non_wpr_heap_offset
            && self.non_wpr_heap_offset < self.gsp_fw_wpr_start
            && self.gsp_fw_wpr_start < self.gsp_fw_heap_offset
            && self.gsp_fw_heap_offset < self.gsp_fw_offset
            && self.gsp_fw_offset < self.boot_bin_offset
            && self.boot_bin_offset <= self.gsp_fw_wpr_end
            && self.gsp_fw_wpr_end <= self.vbios_reserved_offset
            && self.vbios_reserved_offset <= self.vga_workspace_offset
            && self.vga_workspace_offset < self.fb_size
            && self.usable_client_vram_bytes + self.reserved_top_bytes == self.fb_size
    }
}

/// Decoded GA100 framebuffer geometry from `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`0x0010_0ce0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100MemoryGeometry {
    pub raw_lmr: u32,
    pub lower_scale: u8,
    pub lower_mag: u16,
    /// True when `LOCAL_MEMORY_RANGE[30]` (inline ECC 15/16 accounting) is set.
    /// Sideband HBM2/HBM2e ECC keeps bit 30 clear and exposes full capacity.
    pub ecc_mode_inline: bool,
    /// Raw addressable FB size before any inline ECC 15/16 deduction.
    pub raw_fb_bytes: u64,
    /// Usable FB size passed to `GspFwWprMeta.fb_size` and RM memory manager.
    pub usable_fb_bytes: u64,
    /// True when `lower_mag > 0x3f` (e.g. `0x50a` for 80 GiB), which legacy 6-bit
    /// `kmemsysReadUsableFbSize_GP102` decoders (`& 0x3f`) silently truncate.
    pub requires_wide_mag_decode: bool,
    pub capacity_tier: Ga100CapacityTier,
}

impl Ga100MemoryGeometry {
    /// Decodes `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`0x0010_0ce0`) using 12-bit `LOWER_MAG`
    /// (`[15:4]`, mask `0x0fff`) so 8/10/12/40/48/80 GiB encodings (including `0x50a` and
    /// `0x28b`) decode cleanly without truncation.
    pub const fn from_local_memory_range(lmr: u32) -> Result<Self, MemoryGeometryError> {
        Self::decode_with_mag_mask(lmr, LMR_LOWER_MAG_EXT_MASK)
    }

    /// Decodes `LOCAL_MEMORY_RANGE` with the strict 6-bit GP102 `LOWER_MAG` mask (`[9:4]`).
    /// Provided to reproduce and guard against `kmemsysReadUsableFbSize_GP102` truncation.
    pub const fn from_local_memory_range_gp102(lmr: u32) -> Result<Self, MemoryGeometryError> {
        Self::decode_with_mag_mask(lmr, LMR_LOWER_MAG_GP102_MASK)
    }

    const fn decode_with_mag_mask(lmr: u32, mag_mask: u32) -> Result<Self, MemoryGeometryError> {
        if lmr == 0 || lmr == u32::MAX || is_pri_error(lmr) {
            return Err(MemoryGeometryError::InvalidRegisterValue);
        }
        let lower_scale = (lmr & LMR_LOWER_SCALE_MASK) as u8;
        let lower_mag = ((lmr >> 4) & mag_mask) as u16;
        if lower_mag == 0 {
            return Err(MemoryGeometryError::InvalidRangeEncoding);
        }
        let shift = (lower_scale as u32) + 20;
        if shift >= 64 {
            return Err(MemoryGeometryError::InvalidRangeEncoding);
        }
        let Some(raw_fb_bytes) = (lower_mag as u64).checked_shl(shift) else {
            return Err(MemoryGeometryError::InvalidRangeEncoding);
        };
        if (raw_fb_bytes >> shift) != (lower_mag as u64) {
            return Err(MemoryGeometryError::InvalidRangeEncoding);
        }
        let ecc_mode_inline = (lmr & LMR_ECC_MODE_BIT) != 0;
        let usable_fb_bytes = if ecc_mode_inline {
            (raw_fb_bytes / 16) * 15
        } else {
            raw_fb_bytes
        };
        Ok(Self {
            raw_lmr: lmr,
            lower_scale,
            lower_mag,
            ecc_mode_inline,
            raw_fb_bytes,
            usable_fb_bytes,
            requires_wide_mag_decode: lower_mag > (LMR_LOWER_MAG_GP102_MASK as u16),
            capacity_tier: Ga100CapacityTier::from_raw_bytes(raw_fb_bytes),
        })
    }

    /// Re-encodes this geometry into a 6-bit `LOWER_MAG` (`9:4`) value compatible with
    /// stock `kmemsysReadUsableFbSize_GP102` (e.g. `0x050a` -> `0x028b`, preserving bit 30).
    pub const fn normalize_lmr_for_gp102(&self) -> Option<u32> {
        let mut mag = self.lower_mag as u32;
        let mut scale = self.lower_scale as u32;
        while mag > LMR_LOWER_MAG_GP102_MASK {
            if (mag & 1) != 0 || scale >= 15 {
                return None;
            }
            mag >>= 1;
            scale += 1;
        }
        let ecc = if self.ecc_mode_inline {
            LMR_ECC_MODE_BIT
        } else {
            0
        };
        Some(ecc | (mag << 4) | (scale & LMR_LOWER_SCALE_MASK))
    }

    /// Exact `_kgspCalculateFwHeapSize` / `fw_heap_size_ga100` calculation for bare-metal GA100.
    pub const fn fw_heap_size_bytes(&self, override_mb: u32) -> u64 {
        if override_mb != 0 {
            let clamped = if override_mb < GA100_WPR_HEAP_MIN_MB {
                GA100_WPR_HEAP_MIN_MB
            } else if override_mb > GA100_WPR_HEAP_MAX_MB {
                GA100_WPR_HEAP_MAX_MB
            } else {
                override_mb
            };
            return (clamped as u64) << 20;
        }
        let gb_ceil = (self.usable_fb_bytes.saturating_add(GIB - 1)) >> 30;
        let per_gb_raw = gb_ceil.saturating_mul(GA100_WPR_HEAP_PER_GIB_BYTES);
        let fb_scale = match align_up(per_gb_raw, MIB) {
            Some(v) => v,
            None => return (GA100_WPR_HEAP_MAX_MB as u64) << 20,
        };
        let raw = GA100_WPR_HEAP_BASE_RM_BYTES + fb_scale + GA100_WPR_HEAP_CLIENT_ALLOC_BYTES;
        let min_bytes = (GA100_WPR_HEAP_MIN_MB as u64) << 20;
        let max_bytes = (GA100_WPR_HEAP_MAX_MB as u64) << 20;
        if raw < min_bytes {
            min_bytes
        } else if raw > max_bytes {
            max_bytes
        } else {
            raw
        }
    }

    /// Computes exact GA100 top-of-VRAM `GspFwWprMeta` WPR2 placement matching
    /// `kgspPopulateWprMeta_TU102` (`kernel_gsp_tu102.c`) and `init_wpr_meta_ga100`.
    pub const fn compute_wpr2_bounds(
        &self,
        inp: &Ga100Wpr2LayoutInputs,
    ) -> Result<Ga100Wpr2Bounds, MemoryGeometryError> {
        if inp.elf_bytes == 0 || inp.bootloader_bytes == 0 {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        }
        let fb_size = self.usable_fb_bytes;
        let Some(vga_workspace_offset) = fb_size.checked_sub(GA100_VGA_WORKSPACE_BYTES) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let vbios_reserved_offset = match inp.mmu_lock_lo {
            Some(0) => return Err(MemoryGeometryError::MmuLockOutOfRange),
            Some(lo) if lo < vga_workspace_offset => lo,
            Some(lo) if lo > fb_size => return Err(MemoryGeometryError::MmuLockOutOfRange),
            _ => vga_workspace_offset,
        };
        let Some(after_margin) = vbios_reserved_offset.checked_sub(inp.wpr_end_margin) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let gsp_fw_wpr_end = align_down(after_margin, 0x2_0000); // 128 KiB
        let frts_size = 0u64; // GA100 has no FRTS region
        let frts_offset = gsp_fw_wpr_end;

        let Some(boot_raw) = frts_offset.checked_sub(inp.bootloader_bytes) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let boot_bin_offset = align_down(boot_raw, 0x1000); // 4 KiB

        let Some(elf_raw) = boot_bin_offset.checked_sub(inp.elf_bytes) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let gsp_fw_offset = align_down(elf_raw, 0x1_0000); // 64 KiB

        let target_heap = self.fw_heap_size_bytes(inp.heap_override_mb);
        let Some(heap_raw) = gsp_fw_offset.checked_sub(target_heap) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let gsp_fw_heap_offset = align_down(heap_raw, MIB); // 1 MiB
        let gsp_fw_heap_size = align_down(gsp_fw_offset - gsp_fw_heap_offset, MIB);

        let Some(gsp_fw_wpr_start) = gsp_fw_heap_offset.checked_sub(GA100_WPR2_META_GUARD_BYTES)
        else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let non_wpr_heap_size = GA100_NON_WPR_HEAP_BYTES;
        let Some(non_wpr_heap_offset) = gsp_fw_wpr_start.checked_sub(non_wpr_heap_size) else {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        };
        let gsp_fw_rsvd_start = non_wpr_heap_offset;
        let usable_client_vram_bytes = gsp_fw_rsvd_start;
        let reserved_top_bytes = fb_size - gsp_fw_rsvd_start;

        let ok = (gsp_fw_wpr_end & 0x1_ffff) == 0
            && (boot_bin_offset & 0xfff) == 0
            && (gsp_fw_offset & 0xffff) == 0
            && (gsp_fw_heap_offset & 0xf_ffff) == 0
            && (gsp_fw_heap_size & 0xf_ffff) == 0
            && (gsp_fw_wpr_start & 0xf_ffff) == 0
            && (non_wpr_heap_offset & 0xf_ffff) == 0
            && non_wpr_heap_offset < gsp_fw_wpr_start
            && gsp_fw_wpr_start < gsp_fw_heap_offset
            && gsp_fw_heap_offset < gsp_fw_offset
            && gsp_fw_offset < boot_bin_offset
            && boot_bin_offset <= gsp_fw_wpr_end
            && gsp_fw_wpr_end <= vbios_reserved_offset
            && vbios_reserved_offset <= vga_workspace_offset
            && vga_workspace_offset < fb_size
            && usable_client_vram_bytes + reserved_top_bytes == fb_size;
        if !ok {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        }

        // Construct directly in the return slot so LLVM writes fields in place with zero memcpy.
        Ok(Ga100Wpr2Bounds {
            fb_size,
            vga_workspace_offset,
            vga_workspace_size: GA100_VGA_WORKSPACE_BYTES,
            vbios_reserved_offset,
            gsp_fw_wpr_end,
            frts_offset,
            frts_size,
            boot_bin_offset,
            gsp_fw_offset,
            gsp_fw_heap_offset,
            gsp_fw_heap_size,
            gsp_fw_wpr_start,
            non_wpr_heap_offset,
            non_wpr_heap_size,
            gsp_fw_rsvd_start,
            usable_client_vram_bytes,
            reserved_top_bytes,
        })
    }

    /// Populates `out` in place with GA100 WPR2 bounds (zero large by-value return copy).
    pub fn compute_wpr2_bounds_into(
        &self,
        inp: &Ga100Wpr2LayoutInputs,
        out: &mut Ga100Wpr2Bounds,
    ) -> Result<(), MemoryGeometryError> {
        let fb_size = self.usable_fb_bytes;
        if inp.elf_bytes == 0 || inp.bootloader_bytes == 0 {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        }
        let vga_workspace_offset = fb_size
            .checked_sub(GA100_VGA_WORKSPACE_BYTES)
            .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?;
        let vbios_reserved_offset = match inp.mmu_lock_lo {
            Some(0) => return Err(MemoryGeometryError::MmuLockOutOfRange),
            Some(lo) if lo < vga_workspace_offset => lo,
            Some(lo) if lo > fb_size => return Err(MemoryGeometryError::MmuLockOutOfRange),
            _ => vga_workspace_offset,
        };
        let after_margin = vbios_reserved_offset
            .checked_sub(inp.wpr_end_margin)
            .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?;
        let gsp_fw_wpr_end = align_down(after_margin, 0x2_0000);
        let frts_offset = gsp_fw_wpr_end;
        let boot_bin_offset = align_down(
            frts_offset
                .checked_sub(inp.bootloader_bytes)
                .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?,
            0x1000,
        );
        let gsp_fw_offset = align_down(
            boot_bin_offset
                .checked_sub(inp.elf_bytes)
                .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?,
            0x1_0000,
        );
        let target_heap = self.fw_heap_size_bytes(inp.heap_override_mb);
        let gsp_fw_heap_offset = align_down(
            gsp_fw_offset
                .checked_sub(target_heap)
                .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?,
            MIB,
        );
        let gsp_fw_heap_size = align_down(gsp_fw_offset - gsp_fw_heap_offset, MIB);
        let gsp_fw_wpr_start = gsp_fw_heap_offset
            .checked_sub(GA100_WPR2_META_GUARD_BYTES)
            .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?;
        let non_wpr_heap_offset = gsp_fw_wpr_start
            .checked_sub(GA100_NON_WPR_HEAP_BYTES)
            .ok_or(MemoryGeometryError::InsufficientFramebufferForWpr2)?;

        out.fb_size = fb_size;
        out.vga_workspace_offset = vga_workspace_offset;
        out.vga_workspace_size = GA100_VGA_WORKSPACE_BYTES;
        out.vbios_reserved_offset = vbios_reserved_offset;
        out.gsp_fw_wpr_end = gsp_fw_wpr_end;
        out.frts_offset = frts_offset;
        out.frts_size = 0;
        out.boot_bin_offset = boot_bin_offset;
        out.gsp_fw_offset = gsp_fw_offset;
        out.gsp_fw_heap_offset = gsp_fw_heap_offset;
        out.gsp_fw_heap_size = gsp_fw_heap_size;
        out.gsp_fw_wpr_start = gsp_fw_wpr_start;
        out.non_wpr_heap_offset = non_wpr_heap_offset;
        out.non_wpr_heap_size = GA100_NON_WPR_HEAP_BYTES;
        out.gsp_fw_rsvd_start = non_wpr_heap_offset;
        out.usable_client_vram_bytes = non_wpr_heap_offset;
        out.reserved_top_bytes = fb_size - non_wpr_heap_offset;
        if !out.invariants_hold() {
            return Err(MemoryGeometryError::InsufficientFramebufferForWpr2);
        }
        Ok(())
    }

    /// Computes bottom-of-FB unprotected region (`memmgrInsertUnprotectedRegionAtBottomOfFb_GA100`,
    /// Bug 2509894): 0 if VBIOS did not set `MMU_LOCK`, else `align_up(max(lock_sz, 1.5 GiB), 1 MiB)`.
    pub const fn bottom_unprotected_bytes(mmu_lock: Option<Ga100MmuLock>) -> u64 {
        let Some(lock) = mmu_lock else {
            return 0;
        };
        let sz = if lock.size_bytes > GA100_BOTTOM_UNPROTECTED_MIN_BYTES {
            lock.size_bytes
        } else {
            GA100_BOTTOM_UNPROTECTED_MIN_BYTES
        };
        match align_up(sz, MIB) {
            Some(v) => v,
            None => sz,
        }
    }
}

/// Half-open `[base, end_exclusive)` physical VRAM span used by PMA / FB region tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100FbRegionSpan {
    pub base: u64,
    pub end_exclusive: u64,
}

impl Ga100FbRegionSpan {
    pub const EMPTY: Self = Self {
        base: 0,
        end_exclusive: 0,
    };

    pub const fn new(base: u64, end_exclusive: u64) -> Self {
        Self {
            base,
            end_exclusive,
        }
    }

    pub const fn size_bytes(&self) -> u64 {
        self.end_exclusive.saturating_sub(self.base)
    }

    pub const fn is_empty(&self) -> bool {
        self.end_exclusive <= self.base
    }

    /// Inclusive limit (`end_exclusive - 1`) matching `FbRegionInfo580::limit`.
    pub const fn limit_inclusive(&self) -> u64 {
        if self.end_exclusive > self.base {
            self.end_exclusive - 1
        } else {
            0
        }
    }

    /// Returns true if two non-empty half-open spans intersect.
    pub const fn overlaps(&self, other: &Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self.base < other.end_exclusive
            && other.base < self.end_exclusive
    }
}

/// Reconciled VRAM pool + WPR2 protected island + BAR1 sizing plan for GA100 cards
/// that either boot directly at 40/48/80 GiB or expose extended usable VRAM above an
/// initial boot floor via opt-in late-PMA registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100ExtendedFbPlan {
    /// Initial boot-time usable FB floor where GSP-RM placed WPR2.
    pub boot_usable_fb_bytes: u64,
    /// Active physical usable FB ceiling after late/extended geometry discovery.
    pub effective_usable_fb_bytes: u64,
    /// Lower client VRAM pool `[0, boot_wpr2.gsp_fw_rsvd_start)`.
    pub primary_client_pool: Ga100FbRegionSpan,
    /// Boot-time GSP-RM + WPR2 + VGA protected island `[gsp_fw_rsvd_start, boot_usable_fb)`.
    /// MUST NEVER be added to PMA or client allocators while GSP-RM is live.
    pub protected_wpr2_island: Ga100FbRegionSpan,
    /// Optional 2 MiB-aligned late-PMA extended VRAM pool above `boot_usable_fb`.
    pub extended_late_pma_pool: Option<Ga100FbRegionSpan>,
    /// True if extended VRAM above the boot floor was detected but not registered because
    /// `opt_in_late_pma` was `false`.
    pub expansion_pending_opt_in: bool,
    /// Total client-allocatable VRAM across primary + extended pools (strictly excluding WPR2).
    pub total_pma_allocatable_bytes: u64,
    /// Minimum power-of-two BAR1 ReBAR target covering `effective_usable_fb_bytes` (capped at 128 GiB).
    pub recommended_bar1_bytes: u64,
    /// Actual usable static BAR1 mapping window (`min(assigned_bar1_bytes, effective_usable_fb_bytes)`).
    pub clamped_bar1_window_bytes: u64,
}

impl Ga100ExtendedFbPlan {
    pub const fn zeroed() -> Self {
        Self {
            boot_usable_fb_bytes: 0,
            effective_usable_fb_bytes: 0,
            primary_client_pool: Ga100FbRegionSpan::EMPTY,
            protected_wpr2_island: Ga100FbRegionSpan::EMPTY,
            extended_late_pma_pool: None,
            expansion_pending_opt_in: false,
            total_pma_allocatable_bytes: 0,
            recommended_bar1_bytes: 0,
            clamped_bar1_window_bytes: 0,
        }
    }

    /// In-place variant of [`Self::reconcile`] avoiding large by-value return copies
    /// (`R_X86_64_GOTPCREL memcpy` safe in kernel stacks).
    pub fn reconcile_into(
        boot_geom: &Ga100MemoryGeometry,
        boot_wpr2: &Ga100Wpr2Bounds,
        extended_geom: &Ga100MemoryGeometry,
        extended_mmu_lock_lo: Option<u64>,
        assigned_bar1_bytes: u64,
        opt_in_late_pma: bool,
        out: &mut Self,
    ) -> Result<(), MemoryGeometryError> {
        if !boot_wpr2.invariants_hold() || boot_wpr2.fb_size != boot_geom.usable_fb_bytes {
            return Err(MemoryGeometryError::BootWpr2Mismatch);
        }
        if extended_geom.usable_fb_bytes < boot_geom.usable_fb_bytes {
            return Err(MemoryGeometryError::ExtendedFbShrinkRejected);
        }
        let primary_client_pool = Ga100FbRegionSpan::new(0, boot_wpr2.gsp_fw_rsvd_start);
        let protected_wpr2_island =
            Ga100FbRegionSpan::new(boot_wpr2.gsp_fw_rsvd_start, boot_geom.usable_fb_bytes);
        let has_extension = extended_geom.usable_fb_bytes > boot_geom.usable_fb_bytes;
        let (effective_usable_fb_bytes, extended_late_pma_pool, expansion_pending_opt_in) =
            if !has_extension {
                (boot_geom.usable_fb_bytes, None, false)
            } else if !opt_in_late_pma {
                (boot_geom.usable_fb_bytes, None, true)
            } else {
                let top_cap = match extended_mmu_lock_lo {
                    Some(0) => return Err(MemoryGeometryError::MmuLockOutOfRange),
                    Some(lo) if lo > extended_geom.usable_fb_bytes => {
                        return Err(MemoryGeometryError::MmuLockOutOfRange)
                    }
                    Some(lo) => lo,
                    None => extended_geom.usable_fb_bytes,
                };
                let ext_base = align_up(boot_geom.usable_fb_bytes, GA100_PMA_CHUNK_ALIGN_BYTES)
                    .ok_or(MemoryGeometryError::InvalidRangeEncoding)?;
                let ext_end = align_down(top_cap, GA100_PMA_CHUNK_ALIGN_BYTES);
                if ext_end > ext_base {
                    (
                        extended_geom.usable_fb_bytes,
                        Some(Ga100FbRegionSpan::new(ext_base, ext_end)),
                        false,
                    )
                } else {
                    (extended_geom.usable_fb_bytes, None, false)
                }
            };
        let ext_bytes = match extended_late_pma_pool {
            Some(span) => span.size_bytes(),
            None => 0,
        };
        let recommended_bar1_bytes = match recommended_rebar_code_for_vram(
            effective_usable_fb_bytes,
            PCI_REBAR_SIZE_128G,
        ) {
            Ok(code) => rebar_code_to_bytes(code).unwrap_or(GA100_BAR1_80G_CAP_BYTES),
            Err(_) => GA100_BAR1_80G_CAP_BYTES,
        };
        out.boot_usable_fb_bytes = boot_geom.usable_fb_bytes;
        out.effective_usable_fb_bytes = effective_usable_fb_bytes;
        out.primary_client_pool = primary_client_pool;
        out.protected_wpr2_island = protected_wpr2_island;
        out.extended_late_pma_pool = extended_late_pma_pool;
        out.expansion_pending_opt_in = expansion_pending_opt_in;
        out.total_pma_allocatable_bytes = primary_client_pool.size_bytes() + ext_bytes;
        out.recommended_bar1_bytes = recommended_bar1_bytes;
        out.clamped_bar1_window_bytes = if assigned_bar1_bytes < effective_usable_fb_bytes {
            assigned_bar1_bytes
        } else {
            effective_usable_fb_bytes
        };
        Ok(())
    }

    /// Reconciles boot-time WPR2 geometry against an active (potentially extended) GA100
    /// `Ga100MemoryGeometry` and actual PCI BAR1 resource length.
    ///
    /// - When `extended_geom.usable_fb_bytes == boot_geom.usable_fb_bytes`: produces a
    ///   single contiguous client pool `[0, boot_wpr2.gsp_fw_rsvd_start)`.
    /// - When `extended_geom.usable_fb_bytes > boot_geom.usable_fb_bytes`:
    ///   - If `opt_in_late_pma == false`: keeps only the boot pool and sets
    ///     `expansion_pending_opt_in = true`.
    ///   - If `opt_in_late_pma == true`: carves a 2 MiB-aligned extended PMA pool
    ///     `[align_up(boot_usable_fb, 2 MiB), align_down(extended_top, 2 MiB))` strictly
    ///     above `protected_wpr2_island` and strictly below any `extended_mmu_lock_lo`
    ///     or top 1 MiB guard.
    pub const fn reconcile(
        boot_geom: &Ga100MemoryGeometry,
        boot_wpr2: &Ga100Wpr2Bounds,
        extended_geom: &Ga100MemoryGeometry,
        extended_mmu_lock_lo: Option<u64>,
        assigned_bar1_bytes: u64,
        opt_in_late_pma: bool,
    ) -> Result<Self, MemoryGeometryError> {
        if !boot_wpr2.invariants_hold() || boot_wpr2.fb_size != boot_geom.usable_fb_bytes {
            return Err(MemoryGeometryError::BootWpr2Mismatch);
        }
        if extended_geom.usable_fb_bytes < boot_geom.usable_fb_bytes {
            return Err(MemoryGeometryError::ExtendedFbShrinkRejected);
        }

        let primary_client_pool = Ga100FbRegionSpan::new(0, boot_wpr2.gsp_fw_rsvd_start);
        let protected_wpr2_island =
            Ga100FbRegionSpan::new(boot_wpr2.gsp_fw_rsvd_start, boot_geom.usable_fb_bytes);

        let has_extension = extended_geom.usable_fb_bytes > boot_geom.usable_fb_bytes;
        let (effective_usable_fb_bytes, extended_late_pma_pool, expansion_pending_opt_in) =
            if !has_extension {
                (boot_geom.usable_fb_bytes, None, false)
            } else if !opt_in_late_pma {
                (boot_geom.usable_fb_bytes, None, true)
            } else {
                let top_cap = match extended_mmu_lock_lo {
                    Some(0) => return Err(MemoryGeometryError::MmuLockOutOfRange),
                    Some(lo) if lo > extended_geom.usable_fb_bytes => {
                        return Err(MemoryGeometryError::MmuLockOutOfRange)
                    }
                    Some(lo) => lo,
                    None => extended_geom.usable_fb_bytes,
                };
                let Some(ext_base) = align_up(boot_geom.usable_fb_bytes, GA100_PMA_CHUNK_ALIGN_BYTES)
                else {
                    return Err(MemoryGeometryError::InvalidRangeEncoding);
                };
                let ext_end = align_down(top_cap, GA100_PMA_CHUNK_ALIGN_BYTES);
                if ext_end > ext_base {
                    (
                        extended_geom.usable_fb_bytes,
                        Some(Ga100FbRegionSpan::new(ext_base, ext_end)),
                        false,
                    )
                } else {
                    (extended_geom.usable_fb_bytes, None, false)
                }
            };

        let ext_bytes = match extended_late_pma_pool {
            Some(span) => span.size_bytes(),
            None => 0,
        };
        let total_pma_allocatable_bytes = primary_client_pool.size_bytes() + ext_bytes;
        let recommended_bar1_bytes = match recommended_rebar_code_for_vram(
            effective_usable_fb_bytes,
            PCI_REBAR_SIZE_128G,
        ) {
            Ok(code) => match rebar_code_to_bytes(code) {
                Some(b) => b,
                None => GA100_BAR1_80G_CAP_BYTES,
            },
            Err(_) => GA100_BAR1_80G_CAP_BYTES,
        };
        let clamped_bar1_window_bytes = if assigned_bar1_bytes < effective_usable_fb_bytes {
            assigned_bar1_bytes
        } else {
            effective_usable_fb_bytes
        };

        Ok(Self {
            boot_usable_fb_bytes: boot_geom.usable_fb_bytes,
            effective_usable_fb_bytes,
            primary_client_pool,
            protected_wpr2_island,
            extended_late_pma_pool,
            expansion_pending_opt_in,
            total_pma_allocatable_bytes,
            recommended_bar1_bytes,
            clamped_bar1_window_bytes,
        })
    }

    /// Verifies that neither client pool overlaps the live WPR2 protected island and
    /// that any late-PMA pool is 2 MiB-aligned within `effective_usable_fb_bytes`.
    pub const fn invariants_hold(&self) -> bool {
        if self.primary_client_pool.overlaps(&self.protected_wpr2_island) {
            return false;
        }
        if let Some(ext) = self.extended_late_pma_pool {
            if ext.overlaps(&self.protected_wpr2_island)
                || ext.overlaps(&self.primary_client_pool)
                || (ext.base & (GA100_PMA_CHUNK_ALIGN_BYTES - 1)) != 0
                || (ext.end_exclusive & (GA100_PMA_CHUNK_ALIGN_BYTES - 1)) != 0
                || ext.end_exclusive > self.effective_usable_fb_bytes
            {
                return false;
            }
        }
        self.clamped_bar1_window_bytes <= self.effective_usable_fb_bytes
    }
}

// ============================================================================
// Feature B: Native GA100 HBM2 MCLK PLL Frequency Scaling (`ga100_hbm_ndiv`)
// ============================================================================

/// GA100 `NV_PMC_BOOT_0` register (`0x0000_0000`) and architecture check (`0x170`).
pub const NV_PMC_BOOT_0: u32 = 0x0000_0000;
pub const GA100_BOOT0_ARCH_MASK: u32 = 0x1ff0_0000;
pub const GA100_BOOT0_ARCH_VALUE: u32 = 0x1700_0000;

/// GA100 XTAL reference frequency (27 MHz); with stock `MDIV = 1, PLDIV = 1`, `MHz = 27 * NDIV`.
pub const GA100_XTAL_MHZ: u32 = 27;
pub const GA100_STOCK_MDIV: u8 = 1;
pub const GA100_STOCK_PLDIV: u8 = 1;

/// Valid `ga100_hbm_ndiv` range `[36..=57]` (`972 MHz ..= 1539 MHz`); `0` = keep/restore stock.
pub const GA100_HBM_NDIV_MIN: u8 = 36; // 972 MHz safe floor
pub const GA100_HBM_NDIV_STOCK: u8 = 45; // 1215 MHz stock HBM2 (A100-40G / CMP 170HX)
pub const GA100_HBM_NDIV_MAX_NO_DDLL: u8 = 54; // 1458 MHz highest verified DDLL-free bit-exact rung
pub const GA100_HBM_NDIV_MAX_NO_ECC: u8 = 54; // 1458 MHz highest verified ECC-off bit-exact rung
pub const GA100_HBM_NDIV_LLM_SAFE: u8 = 55; // 1485 MHz conservative LLM preset
pub const GA100_HBM_NDIV_LLM_PERF: u8 = 56; // 1512 MHz A100-80G / high-BW LLM preset
pub const GA100_HBM_NDIV_MAX: u8 = 57; // 1539 MHz hard HBM2 safety ceiling (cliff at 58)
pub const GA100_HBM2E_STOCK_NDIV: u8 = 56; // 1512 MHz stock HBM2e (A100 80GB PCIe)
pub const GA100_HBM2E_NDIV_MAX: u8 = 68; // 1836 MHz certified HBM2e ECC-on ceiling (A100 80GB)

/// GA100 has 24 FBPA channels (12 FBPs x 2 channels), strided by `0x4000` from `0x0090_0000`.
pub const GA100_FBPA_CHANNEL_COUNT: usize = 24;
pub const GA100_FBPA_ALL_CHANNELS_MASK: u32 = (1u32 << GA100_FBPA_CHANNEL_COUNT) - 1; // 0x00ff_ffff
pub const GA100_FBPA_BASE: u32 = 0x0090_0000;
pub const GA100_FBPA_STRIDE: u32 = 0x0000_4000;
pub const GA100_FBPA_PLM_OFFSET: u32 = 0x3c7c;
pub const GA100_FBPA_CFG_OFFSET: u32 = 0x3c90;
pub const GA100_FBPA_COEFF_OFFSET: u32 = 0x3c98;

/// Broadcast / multicast FBPA HBMPLL control and PRI fence registers on GA100.
pub const GA100_FBPA_BCAST_PLM0: u32 = 0x009a_3c7c;
pub const GA100_FBPA_BCAST_PLM1: u32 = 0x009a_3c80;
pub const GA100_FBPA_BCAST_PLM2: u32 = 0x009a_3c84;
pub const GA100_FBPA_BCAST_CFG: u32 = 0x009a_3c90;
pub const GA100_FBPA_BCAST_COEFF: u32 = 0x009a_3c98;
/// Write-only multicast COEFF register; NEVER read `0x0098_8000..0x0098_c000` (PRI ring hang).
pub const GA100_FBPA_MC_COEFF: u32 = 0x0098_bc98;
pub const GA100_PRI_NO_READ_START: u32 = 0x0098_8000;
pub const GA100_PRI_NO_READ_END: u32 = 0x0098_c000;
/// `NV_PPRIV_SYS_PRI_FENCE`: write `0` to fence posted PRI writes before polling PLL lock.
pub const GA100_PRI_FENCE: u32 = 0x0012_11fc;

/// GA100 broadcast FBPA HBM2e DDLL recalibration control and status registers.
/// Bit `0x40` triggers live DDLL data-eye recalibration after an `FBPA_PLL` frequency change.
pub const GA100_FBPA_BCAST_DDLL_CAL: u32 = 0x009a_11dc;
pub const GA100_FBPA_DDLL_CAL_TRIGGER_BIT: u32 = 0x40;
pub const GA100_FBPA_BCAST_DDLL_ST0: u32 = 0x009a_0674;
pub const GA100_FBPA_BCAST_DDLL_ST1: u32 = 0x009a_0678;
/// Initial settle delay after setting `GA100_FBPA_DDLL_CAL_TRIGGER_BIT` (10 ms).
pub const GA100_DDLL_SETTLE_DELAY_US: u32 = 10_000;
/// Delay between DDLL status poll iterations (1 ms).
pub const GA100_DDLL_POLL_STEP_US: u32 = 1_000;
/// Number of 1 ms status poll iterations during DDLL recalibration (~110 ms total with settle).
pub const GA100_DDLL_POLL_ITERS: u32 = 100;

/// GA100 `NV_FUSE_FEATURE_READOUT` (`ampere/ga100/dev_fuse.h:26-28`) and DRAM ECC readout bit.
pub const GA100_FUSE_FEATURE_READOUT: u32 = 0x0082_3814;
pub const GA100_FUSE_FEATURE_READOUT_ECC_DRAM_BIT: u32 = 1 << 16;

/// GSP-RM internal control `NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG` (`0x2080_0a1c`),
/// identical `v25_06` 40-byte layout on both 580.178.04 and 615.71.09 (`bEnabledEccFBPA` at +5).
pub const NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG: u32 = 0x2080_0a1c;
pub const NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES: usize = 40;
pub const NV2080_CTRL_INTERNAL_MEMSYS_ECC_FBPA_OFFSET: usize = 5;

/// Bit 4 of `FBPA_HBMPLL_PLM` (`WRITE_PROTECTION_LEVEL0_ENABLE`).
/// Stock closed value is `0xffff_ffcf` (bit 4 clear); open reads `0xffff_ffdf` or `0xffff_ffff`.
pub const GA100_PLM_WRITE_LEVEL0_EN: u32 = 1 << 4;
/// Bit 5 of `FBPA_HBMPLL_CFG` (`PLL_LOCK`).
pub const GA100_PLL_CFG_LOCK_BIT: u32 = 1 << 5;
/// `NDIV` field in `FBPA_HBMPLL_COEFF` (`[15:8]`).
pub const GA100_COEFF_NDIV_SHIFT: u32 = 8;
pub const GA100_COEFF_NDIV_MASK: u32 = 0x0000_ff00;
/// Default PLL lock poll iterations (~200k BAR0 reads, matching qualified GA100 lock path).
pub const GA100_PLL_LOCK_POLL_ITERS: u32 = 200_000;
/// Delay between GA100 HBM PLL lock polls in microseconds.
pub const GA100_PLL_LOCK_POLL_DELAY_US: u32 = 10;
/// Hard wall-clock timeout per GA100 HBM PLL phase (500 ms forward, fresh 500 ms rollback, <= 1 s total).
pub const GA100_PLL_LOCK_TIMEOUT_NS: u64 = 500_000_000;

/// Maximum number of `MmioOp` steps emitted for 24-channel unicast mode:
/// 1 entry canary + 2 pre-PLM verifies + 24 RMWs + 1 fence + 24 lock polls + 24 COEFF verifies
/// + 1 post-PLM verify + 1 exit canary = 78.
pub const GA100_HBM_PLAN_MAX_OPS: usize = 80;

#[inline]
pub const fn is_pri_error(val: u32) -> bool {
    (val & 0xfff0_0000) == 0xbad0_0000
}

#[inline]
pub const fn is_bus_or_pri_error(val: u32) -> bool {
    val == u32::MAX || is_pri_error(val)
}

#[inline]
pub const fn is_ga100_boot0(boot0: u32) -> bool {
    !is_bus_or_pri_error(boot0) && (boot0 & GA100_BOOT0_ARCH_MASK) == GA100_BOOT0_ARCH_VALUE
}

#[inline]
pub const fn is_forbidden_read_reg(addr: u32) -> bool {
    addr >= GA100_PRI_NO_READ_START && addr < GA100_PRI_NO_READ_END
}

/// Checks whether a GA100 FBPA PLM register permits host (Level-0) writes.
/// Accepts both `0xffff_ffdf` and `0xffff_ffff`, rejecting PRI errors and stock `0xffff_ffcf`.
#[inline]
pub const fn is_plm_host_writable(plm: u32) -> bool {
    !is_pri_error(plm) && (plm & GA100_PLM_WRITE_LEVEL0_EN) != 0
}

#[inline]
pub const fn fbpa_plm_reg(channel: usize) -> Option<u32> {
    if channel < GA100_FBPA_CHANNEL_COUNT {
        Some(GA100_FBPA_BASE + (channel as u32) * GA100_FBPA_STRIDE + GA100_FBPA_PLM_OFFSET)
    } else {
        None
    }
}

#[inline]
pub const fn fbpa_cfg_reg(channel: usize) -> Option<u32> {
    if channel < GA100_FBPA_CHANNEL_COUNT {
        Some(GA100_FBPA_BASE + (channel as u32) * GA100_FBPA_STRIDE + GA100_FBPA_CFG_OFFSET)
    } else {
        None
    }
}

#[inline]
pub const fn fbpa_coeff_reg(channel: usize) -> Option<u32> {
    if channel < GA100_FBPA_CHANNEL_COUNT {
        Some(GA100_FBPA_BASE + (channel as u32) * GA100_FBPA_STRIDE + GA100_FBPA_COEFF_OFFSET)
    } else {
        None
    }
}

/// Returns the `ordinal`-th active FBPA channel index in `0..24` without stack arrays.
const fn nth_active_channel(mask: u32, ordinal: usize) -> Option<usize> {
    let mut seen = 0usize;
    let mut ch = 0usize;
    while ch < GA100_FBPA_CHANNEL_COUNT {
        if (mask & (1u32 << ch)) != 0 {
            if seen == ordinal {
                return Some(ch);
            }
            seen += 1;
        }
        ch += 1;
    }
    None
}

/// Minimal hardware BAR0 MMIO abstraction executed by the HBM2 PLL state machine.
pub trait MmioOps {
    fn read32(&mut self, reg: u32) -> Result<u32, i32>;
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), i32>;
    fn delay_us(&mut self, _us: u32) {}
    fn monotonic_ns(&mut self) -> Option<u64> {
        None
    }
}

/// Decoded GA100 `NV_PFB_FBPA_HBMPLL_COEFF` (`PLDIV` `[21:16]`, `NDIV` `[15:8]`, `MDIV` `[7:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100HbmCoeff(pub u32);

impl Ga100HbmCoeff {
    pub const fn from_parts(mdiv: u8, ndiv: u8, pldiv: u8) -> Self {
        Self(
            (mdiv as u32)
                | ((ndiv as u32) << GA100_COEFF_NDIV_SHIFT)
                | (((pldiv & 0x3f) as u32) << 16),
        )
    }

    pub const fn stock_ga100(ndiv: u8) -> Self {
        Self::from_parts(GA100_STOCK_MDIV, ndiv, GA100_STOCK_PLDIV)
    }

    #[inline]
    pub const fn mdiv(self) -> u8 {
        self.0 as u8
    }

    #[inline]
    pub const fn ndiv(self) -> u8 {
        ((self.0 >> GA100_COEFF_NDIV_SHIFT) & 0xff) as u8
    }

    #[inline]
    pub const fn pldiv(self) -> u8 {
        ((self.0 >> 16) & 0x3f) as u8
    }

    #[inline]
    pub const fn with_ndiv(self, ndiv: u8) -> Self {
        Self((self.0 & !GA100_COEFF_NDIV_MASK) | ((ndiv as u32) << GA100_COEFF_NDIV_SHIFT))
    }

    #[inline]
    pub const fn has_stock_dividers(self) -> bool {
        self.mdiv() == GA100_STOCK_MDIV && self.pldiv() == GA100_STOCK_PLDIV
    }

    #[inline]
    pub const fn freq_mhz(self) -> u32 {
        let m = if self.mdiv() == 0 {
            1
        } else {
            self.mdiv() as u32
        };
        let p = if self.pldiv() == 0 {
            1
        } else {
            self.pldiv() as u32
        };
        (GA100_XTAL_MHZ * (self.ndiv() as u32)) / (m * p)
    }

    #[inline]
    pub const fn freq_khz(self) -> u32 {
        let m = if self.mdiv() == 0 {
            1
        } else {
            self.mdiv() as u32
        };
        let p = if self.pldiv() == 0 {
            1
        } else {
            self.pldiv() as u32
        };
        (GA100_XTAL_MHZ * 1000 * (self.ndiv() as u32)) / (m * p)
    }
}

/// Strategy for writing FBPA HBMPLL coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ga100HbmWriteMode {
    /// Deterministic read-modify-write on every active unicast FBPA channel (`0x903c98 + i*0x4000`).
    PerChannelUnicast,
    /// Single write-only multicast write to `0x0098_bc98`, verified across all active channels.
    Multicast,
}

/// Single deterministic BAR0 MMIO operation in a [`Ga100HbmPllPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioOp {
    /// Read `reg`, reject PRI/bus errors, and assert `(val & mask) == expected`.
    CheckCanary { reg: u32, mask: u32, expected: u32 },
    /// Read PLM `reg`, reject PRI errors, and assert `(val & required_bit) != 0`.
    VerifyPlmBit { reg: u32, required_bit: u32 },
    /// Read `reg`, clear `clear_mask`, OR in `set_bits`, and write back.
    ReadModifyWrite {
        reg: u32,
        clear_mask: u32,
        set_bits: u32,
    },
    /// Unconditional 32-bit BAR0 write (used for write-only multicast COEFF and PRI fence).
    Write32 { reg: u32, value: u32 },
    /// Poll `reg` up to `max_iters` until `(val & mask) == expected` (rejecting `0xffff_ffff`).
    PollMask {
        reg: u32,
        mask: u32,
        expected: u32,
        reject_all_ones: bool,
        max_iters: u32,
    },
    /// Read back `reg` and verify exact equality with `expected`.
    VerifyEqual { reg: u32, expected: u32 },
}

impl MmioOp {
    pub const fn reg(self) -> u32 {
        match self {
            Self::CheckCanary { reg, .. }
            | Self::VerifyPlmBit { reg, .. }
            | Self::ReadModifyWrite { reg, .. }
            | Self::Write32 { reg, .. }
            | Self::PollMask { reg, .. }
            | Self::VerifyEqual { reg, .. } => reg,
        }
    }

    /// True if this operation performs a BAR0 read (must never target `0x0098_8000..0x0098_c000`).
    pub const fn performs_read(self) -> bool {
        !matches!(self, Self::Write32 { .. })
    }
}

/// Decodes `bEnabledEccFBPA` (offset 5) from a 40-byte
/// `NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_PARAMS` (`v25_06`) reply.
/// Fails closed (`false`) if `buf` is shorter than 40 bytes.
#[inline]
pub const fn decode_memsys_static_config_fbpa_ecc(buf: &[u8]) -> bool {
    if buf.len() < NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES {
        return false;
    }
    buf[NV2080_CTRL_INTERNAL_MEMSYS_ECC_FBPA_OFFSET] != 0
}

/// Reads GA100 `NV_FUSE_FEATURE_READOUT` (`0x0082_3814`) bit 16 (`ECC_DRAM_ENABLED`).
/// Fails closed (`false`) on MMIO transport error, `u32::MAX`, or PRI error (`0xbadx_xxxx`).
#[inline]
pub fn read_ga100_dram_ecc_fuse_enabled<M: MmioOps>(io: &mut M) -> bool {
    match io.read32(GA100_FUSE_FEATURE_READOUT) {
        Ok(v) if !is_bus_or_pri_error(v) => (v & GA100_FUSE_FEATURE_READOUT_ECC_DRAM_BIT) != 0,
        _ => false,
    }
}

/// Fail-closed GA100 HBM2e DRAM ECC policy combiner: returns `true` ONLY when `disable_ecc` is
/// false, GSP-RM reports `bEnabledEccFBPA == true`, and hardware `NV_FUSE_FEATURE_READOUT[16]`
/// is set.
#[inline]
pub const fn resolve_ga100_hbm_ecc_enabled(
    gsp_fbpa_ecc_enabled: bool,
    fuse_ecc_dram_enabled: bool,
    disable_ecc_param: bool,
) -> bool {
    !disable_ecc_param && gsp_fbpa_ecc_enabled && fuse_ecc_dram_enabled
}

/// Errors while validating, building, or executing a [`Ga100HbmPllPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmPllError {
    /// Requested `ga100_hbm_ndiv` is nonzero and outside the allowed range (`-EINVAL`).
    NdivOutOfRange { requested: u32 },
    /// Requested `ga100_hbm_ndiv` exceeds the ECC-off safe ceiling (`54` = 1458 MHz) while
    /// HBM2e DRAM ECC is disabled or unverified (`-EINVAL`).
    NdivRequiresEcc { requested: u32 },
    /// Sysfs ASCII buffer could not be parsed as an unsigned decimal NDIV (`-EINVAL`).
    InvalidSysfsSyntax,
    /// `NV_PMC_BOOT_0` is not a GA100 GPU or returned a bus error (`-ENODEV`).
    NotGa100,
    /// `FBPA_HBMPLL` PLM (`0x009a_3c7c` or unicast) has Level-0 host write disabled (`-EPERM`).
    PlmWriteBlocked { reg: u32, plm: u32 },
    /// Active FBPA channel mask is empty or has bits outside `0..24` (`-EINVAL`).
    InvalidFbpaMask,
    /// Observed baseline COEFF is invalid or does not have GA100 `MDIV=1, PLDIV=1` (`-EINVAL`).
    InvalidBaselineCoeff { coeff: u32 },
    /// Caller-supplied output slice is too small for the emitted MMIO plan (`-ENOSPC`).
    BufferTooSmall { required: usize },
    /// Guard blocked a read inside the write-only multicast PRI range `0x0098_8000..0x0098_c000`.
    ForbiddenReadRegister { reg: u32 },
    /// Underlying BAR0 MMIO read/write returned a kernel errno.
    MmioTransport { reg: u32, errno: i32 },
    /// BAR0 returned `0xffff_ffff` (link drop) or `0xbadx_xxxx` (PRI error).
    BusError { reg: u32, observed: u32 },
    /// `NV_PMC_BOOT_0` canary check failed.
    CanaryFailed { reg: u32, observed: u32 },
    /// PLL `LOCK` bit (bit 5 of `FBPA_CFG`) did not assert within `max_iters`.
    LockTimeout { reg: u32, last_observed: u32 },
    /// Post-write `FBPA_COEFF` readback did not match the programmed target.
    ReadbackMismatch { reg: u32, expected: u32, observed: u32 },
}

impl HbmPllError {
    pub const fn to_errno(self) -> i32 {
        match self {
            Self::NdivOutOfRange { .. }
            | Self::NdivRequiresEcc { .. }
            | Self::InvalidSysfsSyntax
            | Self::InvalidFbpaMask
            | Self::InvalidBaselineCoeff { .. } => EINVAL,
            Self::NotGa100 => ENODEV,
            Self::PlmWriteBlocked { .. } | Self::ForbiddenReadRegister { .. } => EPERM,
            Self::BufferTooSmall { .. } => ENOSPC,
            Self::MmioTransport { errno, .. } => errno,
            Self::BusError { .. } | Self::CanaryFailed { .. } | Self::ReadbackMismatch { .. } => {
                EIO
            }
            Self::LockTimeout { .. } => ETIMEDOUT,
        }
    }
}

/// Outcome of automatic rollback when post-write HBM PLL programming fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollbackStatus {
    /// Failure occurred before any hardware register write (no rollback needed).
    NotNeeded,
    /// Rollback restored and verified the previous `COEFF` across all active FBPAs.
    Succeeded,
    /// Rollback was attempted but failed with the contained error.
    Failed(HbmPllError),
}

/// Detailed failure report returned by [`Ga100HbmPllPlan::execute_with_rollback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmPllExecError {
    pub cause: HbmPllError,
    pub failed_op_index: usize,
    pub rollback: RollbackStatus,
}

impl HbmPllExecError {
    pub const fn to_errno(self) -> i32 {
        self.cause.to_errno()
    }
}

/// Outcome of GA100 HBM2e DDLL data-eye recalibration after an `FBPA_PLL` frequency change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Ga100DdllRecalState {
    /// DDLL recalibration disabled (`ga100_hbm_ddll=0`) or not invoked.
    Disabled = 0,
    /// DDLL recalibration ran (`d | 0x40`, settle/poll, `d & !0x40`) and completed cleanly.
    Ok = 1,
    /// DDLL recalibration skipped safely (PRI error, `u32::MAX`, MMIO error, or mid-poll abort).
    Skipped = 2,
}

/// Compact diagnostic summary of a GA100 HBM2e DDLL recalibration pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100DdllRecalReport {
    pub state: Ga100DdllRecalState,
    pub st0: u32,
    pub st1: u32,
}

impl Ga100DdllRecalReport {
    pub const fn disabled() -> Self {
        Self {
            state: Ga100DdllRecalState::Disabled,
            st0: 0,
            st1: 0,
        }
    }

    pub const fn skipped() -> Self {
        Self {
            state: Ga100DdllRecalState::Skipped,
            st0: 0,
            st1: 0,
        }
    }
}

/// Runs GA100 HBM2e broadcast DDLL data-eye recalibration after `FBPA_PLL` locks at a new NDIV.
///
/// Safety invariants:
/// - Reads `GA100_FBPA_BCAST_DDLL_CAL` (`0x009a_11dc`) first; if the read fails or returns a
///   bus/PRI error (`u32::MAX` or `0xbad0_0000..=0xbadf_ffff`), skips with ZERO writes.
/// - Otherwise sets bit `0x40`, waits 10 ms, polls `ST0` (`0x009a_0674`) and `ST1` (`0x009a_0678`)
///   100 times with 1 ms sleep (~110 ms total), aborting early if `DDLL_CAL` reads `u32::MAX`.
/// - Always clears bit `0x40` (`d & !0x40`) before returning and reads final `ST0`/`ST1` for logging.
#[inline(never)]
pub fn run_ga100_hbm2e_ddll_recal<M: MmioOps>(io: &mut M) -> Ga100DdllRecalReport {
    let d = match io.read32(GA100_FBPA_BCAST_DDLL_CAL) {
        Ok(v) if !is_bus_or_pri_error(v) => v,
        _ => return Ga100DdllRecalReport::skipped(),
    };
    let armed = d | GA100_FBPA_DDLL_CAL_TRIGGER_BIT;
    let cleared = d & !GA100_FBPA_DDLL_CAL_TRIGGER_BIT;
    if io.write32(GA100_FBPA_BCAST_DDLL_CAL, armed).is_err() {
        return Ga100DdllRecalReport::skipped();
    }
    io.delay_us(GA100_DDLL_SETTLE_DELAY_US);
    let mut aborted = false;
    let mut iter = 0u32;
    while iter < GA100_DDLL_POLL_ITERS {
        match io.read32(GA100_FBPA_BCAST_DDLL_CAL) {
            Ok(v) if v != u32::MAX => {}
            _ => {
                aborted = true;
                break;
            }
        }
        let _ = io.read32(GA100_FBPA_BCAST_DDLL_ST0);
        let _ = io.read32(GA100_FBPA_BCAST_DDLL_ST1);
        io.delay_us(GA100_DDLL_POLL_STEP_US);
        iter += 1;
    }
    let clear_ok = io.write32(GA100_FBPA_BCAST_DDLL_CAL, cleared).is_ok();
    let st0 = io.read32(GA100_FBPA_BCAST_DDLL_ST0).unwrap_or(0);
    let st1 = io.read32(GA100_FBPA_BCAST_DDLL_ST1).unwrap_or(0);
    if aborted || !clear_ok {
        Ga100DdllRecalReport {
            state: Ga100DdllRecalState::Skipped,
            st0,
            st1,
        }
    } else {
        Ga100DdllRecalReport {
            state: Ga100DdllRecalState::Ok,
            st0,
            st1,
        }
    }
}

/// Compact success summary returned after programming GA100 HBM2 MCLK PLLs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmPllExecutionReport {
    pub previous_ndiv: u8,
    pub applied_ndiv: u8,
    pub previous_mhz: u32,
    pub applied_mhz: u32,
    pub active_channels: u8,
    pub ops_executed: u16,
    pub ddll: Ga100DdllRecalReport,
}

/// Validated, bounds-checked GA100 HBM2 MCLK PLL programming plan (`<= 48 B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100HbmPllPlan {
    pub requested_ndiv: u32,
    pub target_ndiv: u8,
    pub target_mhz: u32,
    pub target_khz: u32,
    pub current_coeff: Ga100HbmCoeff,
    pub target_coeff: Ga100HbmCoeff,
    pub active_fbpa_mask: u32,
    pub write_mode: Ga100HbmWriteMode,
    pub lock_poll_iters: u32,
}

impl Ga100HbmPllPlan {
    /// Strict bounds check for `ga100_hbm_ndiv` respecting BOTH `ga100_hbm_ddll` and HBM2e ECC:
    /// - `0` -> `Ok(None)` (keep or restore stock boot clock)
    /// - `< 36` or `> 57` -> `Err(HbmPllError::NdivOutOfRange { requested })` (`-EINVAL`)
    /// - `> 54` when `!ddll_enabled` -> `Err(HbmPllError::NdivOutOfRange { requested })` (`-EINVAL`)
    /// - `> 54` when `ddll_enabled && !ecc_enabled` -> `Err(HbmPllError::NdivRequiresEcc { requested })` (`-EINVAL`)
    /// - Otherwise (`36..=54`, or `55..=57` with `ddll_enabled && ecc_enabled`) -> `Ok(Some(ndiv))`
    pub const fn validate_ndiv_with_ceiling(
        requested: u32,
        ddll_enabled: bool,
        ecc_enabled: bool,
        max_ndiv: u8,
    ) -> Result<Option<u8>, HbmPllError> {
        if requested == 0 {
            return Ok(None);
        }
        let ddll_max = if ddll_enabled {
            max_ndiv as u32
        } else {
            GA100_HBM_NDIV_MAX_NO_DDLL as u32
        };
        if requested < (GA100_HBM_NDIV_MIN as u32) || requested > ddll_max {
            return Err(HbmPllError::NdivOutOfRange { requested });
        }
        if !ecc_enabled && requested > (GA100_HBM_NDIV_MAX_NO_ECC as u32) {
            return Err(HbmPllError::NdivRequiresEcc { requested });
        }
        Ok(Some(requested as u8))
    }

    pub const fn validate_ndiv_with_policy(
        requested: u32,
        ddll_enabled: bool,
        ecc_enabled: bool,
    ) -> Result<Option<u8>, HbmPllError> {
        Self::validate_ndiv_with_ceiling(requested, ddll_enabled, ecc_enabled, GA100_HBM_NDIV_MAX)
    }

    /// Strict bounds check for `ga100_hbm_ndiv` respecting `ga100_hbm_ddll` (per-GPU ECC checked
    /// separately via [`Self::validate_ndiv_with_policy`]).
    pub const fn validate_ndiv_with_ddll(
        requested: u32,
        ddll_enabled: bool,
    ) -> Result<Option<u8>, HbmPllError> {
        Self::validate_ndiv_with_policy(requested, ddll_enabled, true)
    }

    /// Strict bounds check for `ga100_hbm_ndiv` with DDLL enabled (`36..=57`, `0` = keep/restore).
    pub const fn validate_ndiv(requested: u32) -> Result<Option<u8>, HbmPllError> {
        Self::validate_ndiv_with_ddll(requested, true)
    }

    /// Parses a sysfs write buffer (e.g. `b"55\n"` or `b"0\n"`) and validates bounds with DDLL mode.
    pub const fn parse_sysfs_ndiv_with_ddll(
        raw: &[u8],
        ddll_enabled: bool,
    ) -> Result<u32, HbmPllError> {
        let mut start = 0usize;
        let mut end = raw.len();
        while start < end && matches!(raw[start], b' ' | b'\t') {
            start += 1;
        }
        while end > start && matches!(raw[end - 1], b' ' | b'\t' | b'\n' | b'\r' | 0) {
            end -= 1;
        }
        if start == end {
            return Err(HbmPllError::InvalidSysfsSyntax);
        }
        let mut acc = 0u32;
        let mut i = start;
        while i < end {
            let b = raw[i];
            if b < b'0' || b > b'9' {
                return Err(HbmPllError::InvalidSysfsSyntax);
            }
            let Some(next) = acc.checked_mul(10) else {
                return Err(HbmPllError::NdivOutOfRange {
                    requested: u32::MAX,
                });
            };
            let Some(sum) = next.checked_add((b - b'0') as u32) else {
                return Err(HbmPllError::NdivOutOfRange {
                    requested: u32::MAX,
                });
            };
            acc = sum;
            i += 1;
        }
        match Self::validate_ndiv_with_ddll(acc, ddll_enabled) {
            Ok(_) => Ok(acc),
            Err(e) => Err(e),
        }
    }

    /// Parses a sysfs write buffer (e.g. `b"55\n"` or `b"0\n"`) and validates bounds (`36..=57`).
    /// Rejects non-numeric, negative, overflowing, or out-of-range values with `-EINVAL`.
    pub const fn parse_sysfs_ndiv(raw: &[u8]) -> Result<u32, HbmPllError> {
        Self::parse_sysfs_ndiv_with_ddll(raw, true)
    }

    /// Computes exact GA100 HBM2 clock in MHz (`27 * ndiv`) for stock `MDIV=1, PLDIV=1`.
    pub const fn mhz_for_ndiv(ndiv: u8) -> u32 {
        GA100_XTAL_MHZ * (ndiv as u32)
    }

    /// Discovers active non-floorswept FBPA channels directly via `MmioOps` without stack arrays.
    /// Also returns the first active channel's baseline `COEFF` register value.
    pub fn discover_active_fbas_mmio<M: MmioOps>(io: &mut M) -> Result<(u32, u32), HbmPllError> {
        let mut mask = 0u32;
        let mut first_coeff = 0u32;
        let mut ch = 0usize;
        while ch < GA100_FBPA_CHANNEL_COUNT {
            let cfg_reg = fbpa_cfg_reg(ch).ok_or(HbmPllError::InvalidFbpaMask)?;
            let coeff_reg = fbpa_coeff_reg(ch).ok_or(HbmPllError::InvalidFbpaMask)?;
            let cfg = io
                .read32(cfg_reg)
                .map_err(|errno| HbmPllError::MmioTransport {
                    reg: cfg_reg,
                    errno,
                })?;
            let coeff = io
                .read32(coeff_reg)
                .map_err(|errno| HbmPllError::MmioTransport {
                    reg: coeff_reg,
                    errno,
                })?;
            if cfg != 0
                && coeff != 0
                && !is_bus_or_pri_error(cfg)
                && !is_bus_or_pri_error(coeff)
                && (cfg & GA100_PLL_CFG_LOCK_BIT) != 0
            {
                if mask == 0 {
                    first_coeff = coeff;
                }
                mask |= 1u32 << ch;
            }
            ch += 1;
        }
        if mask == 0 {
            return Err(HbmPllError::InvalidFbpaMask);
        }
        Ok((mask, first_coeff))
    }

    /// Discovers the 24-bit active FBPA channel mask from pre-sampled `CFG` and `COEFF` arrays.
    pub fn discover_active_fbpa_mask(
        cfg_reads: &[u32; GA100_FBPA_CHANNEL_COUNT],
        coeff_reads: &[u32; GA100_FBPA_CHANNEL_COUNT],
    ) -> u32 {
        let mut mask = 0u32;
        let mut i = 0usize;
        while i < GA100_FBPA_CHANNEL_COUNT {
            let cfg = cfg_reads[i];
            let coeff = coeff_reads[i];
            if cfg != 0
                && coeff != 0
                && !is_bus_or_pri_error(cfg)
                && !is_bus_or_pri_error(coeff)
                && (cfg & GA100_PLL_CFG_LOCK_BIT) != 0
            {
                mask |= 1u32 << i;
            }
            i += 1;
        }
        mask
    }

    const fn build_checked(
        boot0: u32,
        bcast_plm: u32,
        current_coeff_raw: u32,
        active_fbpa_mask: u32,
        requested_ndiv: u32,
        target_ndiv: u8,
        write_mode: Ga100HbmWriteMode,
    ) -> Result<Self, HbmPllError> {
        if !is_ga100_boot0(boot0) {
            return Err(HbmPllError::NotGa100);
        }
        if !is_plm_host_writable(bcast_plm) {
            return Err(HbmPllError::PlmWriteBlocked {
                reg: GA100_FBPA_BCAST_PLM0,
                plm: bcast_plm,
            });
        }
        if active_fbpa_mask == 0 || (active_fbpa_mask & !GA100_FBPA_ALL_CHANNELS_MASK) != 0 {
            return Err(HbmPllError::InvalidFbpaMask);
        }
        if current_coeff_raw == 0 || is_bus_or_pri_error(current_coeff_raw) {
            return Err(HbmPllError::InvalidBaselineCoeff {
                coeff: current_coeff_raw,
            });
        }
        let current_coeff = Ga100HbmCoeff(current_coeff_raw);
        if !current_coeff.has_stock_dividers() {
            return Err(HbmPllError::InvalidBaselineCoeff {
                coeff: current_coeff_raw,
            });
        }
        let target_coeff = current_coeff.with_ndiv(target_ndiv);
        Ok(Self {
            requested_ndiv,
            target_ndiv,
            target_mhz: Self::mhz_for_ndiv(target_ndiv),
            target_khz: Self::mhz_for_ndiv(target_ndiv) * 1000,
            current_coeff,
            target_coeff,
            active_fbpa_mask,
            write_mode,
            lock_poll_iters: GA100_PLL_LOCK_POLL_ITERS,
        })
    }

    /// Builds a strictly bounds-checked GA100 HBM2 PLL scaling plan.
    ///
    /// - Returns `Ok(None)` when `requested_ndiv == 0` (keep stock default).
    /// - Rejects `requested_ndiv` outside `36..=57` with `Err(NdivOutOfRange)` (`-EINVAL`).
    pub const fn build(
        boot0: u32,
        bcast_plm: u32,
        current_coeff_raw: u32,
        active_fbpa_mask: u32,
        requested_ndiv: u32,
        write_mode: Ga100HbmWriteMode,
    ) -> Result<Option<Self>, HbmPllError> {
        let target_ndiv = match Self::validate_ndiv(requested_ndiv) {
            Ok(Some(v)) => v,
            Ok(None) => return Ok(None),
            Err(e) => return Err(e),
        };
        match Self::build_checked(
            boot0,
            bcast_plm,
            current_coeff_raw,
            active_fbpa_mask,
            requested_ndiv,
            target_ndiv,
            write_mode,
        ) {
            Ok(plan) => Ok(Some(plan)),
            Err(e) => Err(e),
        }
    }

    /// Builds a restore-to-boot/stock GA100 HBM2 PLL plan for a previously recorded `boot_coeff`
    /// (or SKU stock NDIV) without imposing the `36..=57` manual tuning ceiling. This allows
    /// non-`0x2082` SKUs such as A100-SXM4-80GB (`0x20b2` / `0x20f3`, boot NDIV 59) to restore
    /// cleanly back to their recorded boot clock after any manual tune.
    pub const fn build_restore(
        boot0: u32,
        bcast_plm: u32,
        current_coeff_raw: u32,
        active_fbpa_mask: u32,
        restore_ndiv: u8,
        write_mode: Ga100HbmWriteMode,
    ) -> Result<Self, HbmPllError> {
        if restore_ndiv == 0 {
            return Err(HbmPllError::NdivOutOfRange { requested: 0 });
        }
        Self::build_checked(
            boot0,
            bcast_plm,
            current_coeff_raw,
            active_fbpa_mask,
            restore_ndiv as u32,
            restore_ndiv,
            write_mode,
        )
    }

    pub const fn with_lock_poll_iters(mut self, max_iters: u32) -> Self {
        self.lock_poll_iters = if max_iters == 0 { 1 } else { max_iters };
        self
    }

    pub const fn active_channel_count(&self) -> usize {
        self.active_fbpa_mask.count_ones() as usize
    }

    pub const fn first_active_channel(&self) -> usize {
        self.active_fbpa_mask.trailing_zeros() as usize
    }

    pub const fn is_noop(&self) -> bool {
        self.current_coeff.ndiv() == self.target_ndiv
    }

    /// Exact number of [`MmioOp`] operations in this plan.
    pub const fn op_count(&self) -> usize {
        let active = self.active_channel_count();
        let write_ops = match self.write_mode {
            Ga100HbmWriteMode::PerChannelUnicast => active,
            Ga100HbmWriteMode::Multicast => 1,
        };
        // 1 entry canary + 2 pre-write PLM verifies (bcast + first live unicast)
        // + write_ops + 1 PRI fence + active lock polls + active COEFF readbacks
        // + 1 post-write bcast PLM verify + 1 exit canary
        1 + 2 + write_ops + 1 + active + active + 1 + 1
    }

    /// Zero-allocation deterministic op generator for index `0..self.op_count()`.
    pub const fn op_at(&self, index: usize) -> Option<MmioOp> {
        let active = self.active_channel_count();
        let write_ops = match self.write_mode {
            Ga100HbmWriteMode::PerChannelUnicast => active,
            Ga100HbmWriteMode::Multicast => 1,
        };
        let fence_idx = 3 + write_ops;
        let poll_start = fence_idx + 1;
        let verify_start = poll_start + active;
        let post_plm_idx = verify_start + active;
        let exit_canary_idx = post_plm_idx + 1;

        if index == 0 || index == exit_canary_idx {
            return Some(MmioOp::CheckCanary {
                reg: NV_PMC_BOOT_0,
                mask: GA100_BOOT0_ARCH_MASK,
                expected: GA100_BOOT0_ARCH_VALUE,
            });
        }
        if index == 1 || index == post_plm_idx {
            return Some(MmioOp::VerifyPlmBit {
                reg: GA100_FBPA_BCAST_PLM0,
                required_bit: GA100_PLM_WRITE_LEVEL0_EN,
            });
        }
        if index == 2 {
            let Some(reg) = fbpa_plm_reg(self.first_active_channel()) else {
                return None;
            };
            return Some(MmioOp::VerifyPlmBit {
                reg,
                required_bit: GA100_PLM_WRITE_LEVEL0_EN,
            });
        }
        if index < fence_idx {
            let ordinal = index - 3;
            return match self.write_mode {
                Ga100HbmWriteMode::Multicast => Some(MmioOp::Write32 {
                    reg: GA100_FBPA_MC_COEFF,
                    value: self.target_coeff.0,
                }),
                Ga100HbmWriteMode::PerChannelUnicast => {
                    let Some(ch) = nth_active_channel(self.active_fbpa_mask, ordinal) else {
                        return None;
                    };
                    let Some(reg) = fbpa_coeff_reg(ch) else {
                        return None;
                    };
                    Some(MmioOp::ReadModifyWrite {
                        reg,
                        clear_mask: GA100_COEFF_NDIV_MASK,
                        set_bits: (self.target_ndiv as u32) << GA100_COEFF_NDIV_SHIFT,
                    })
                }
            };
        }
        if index == fence_idx {
            return Some(MmioOp::Write32 {
                reg: GA100_PRI_FENCE,
                value: 0,
            });
        }
        if index < verify_start {
            let ordinal = index - poll_start;
            let Some(ch) = nth_active_channel(self.active_fbpa_mask, ordinal) else {
                return None;
            };
            let Some(reg) = fbpa_cfg_reg(ch) else {
                return None;
            };
            return Some(MmioOp::PollMask {
                reg,
                mask: GA100_PLL_CFG_LOCK_BIT,
                expected: GA100_PLL_CFG_LOCK_BIT,
                reject_all_ones: true,
                max_iters: self.lock_poll_iters,
            });
        }
        if index < post_plm_idx {
            let ordinal = index - verify_start;
            let Some(ch) = nth_active_channel(self.active_fbpa_mask, ordinal) else {
                return None;
            };
            let Some(reg) = fbpa_coeff_reg(ch) else {
                return None;
            };
            return Some(MmioOp::VerifyEqual {
                reg,
                expected: self.target_coeff.0,
            });
        }
        None
    }

    /// Materializes the deterministic MMIO op list into a caller-provided buffer.
    pub fn emit_ops(&self, out: &mut [MmioOp]) -> Result<usize, HbmPllError> {
        let required = self.op_count();
        if out.len() < required {
            return Err(HbmPllError::BufferTooSmall { required });
        }
        let mut idx = 0usize;
        while idx < required {
            out[idx] = self.op_at(idx).ok_or(HbmPllError::InvalidFbpaMask)?;
            idx += 1;
        }
        Ok(required)
    }

    /// Generates the symmetric rollback plan restoring `current_coeff`.
    pub const fn rollback_plan(&self) -> Self {
        let orig_ndiv = self.current_coeff.ndiv();
        Self {
            requested_ndiv: orig_ndiv as u32,
            target_ndiv: orig_ndiv,
            target_mhz: self.current_coeff.freq_mhz(),
            target_khz: self.current_coeff.freq_khz(),
            current_coeff: self.target_coeff,
            target_coeff: self.current_coeff,
            active_fbpa_mask: self.active_fbpa_mask,
            write_mode: self.write_mode,
            lock_poll_iters: self.lock_poll_iters,
        }
    }

    fn execute_one_op<M: MmioOps>(
        op: MmioOp,
        io: &mut M,
        deadline_ns: Option<u64>,
    ) -> Result<(), HbmPllError> {
        if op.performs_read() && is_forbidden_read_reg(op.reg()) {
            return Err(HbmPllError::ForbiddenReadRegister { reg: op.reg() });
        }
        match op {
            MmioOp::CheckCanary {
                reg,
                mask,
                expected,
            } => {
                let v = io
                    .read32(reg)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                if is_bus_or_pri_error(v) {
                    return Err(HbmPllError::BusError { reg, observed: v });
                }
                if (v & mask) != expected {
                    return Err(HbmPllError::CanaryFailed { reg, observed: v });
                }
                Ok(())
            }
            MmioOp::VerifyPlmBit { reg, required_bit } => {
                let v = io
                    .read32(reg)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                if is_pri_error(v) || (v & required_bit) == 0 {
                    return Err(HbmPllError::PlmWriteBlocked { reg, plm: v });
                }
                Ok(())
            }
            MmioOp::ReadModifyWrite {
                reg,
                clear_mask,
                set_bits,
            } => {
                let v = io
                    .read32(reg)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                if is_bus_or_pri_error(v) {
                    return Err(HbmPllError::BusError { reg, observed: v });
                }
                let next = (v & !clear_mask) | (set_bits & clear_mask);
                io.write32(reg, next)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })
            }
            MmioOp::Write32 { reg, value } => io
                .write32(reg, value)
                .map_err(|errno| HbmPllError::MmioTransport { reg, errno }),
            MmioOp::PollMask {
                reg,
                mask,
                expected,
                reject_all_ones,
                max_iters,
            } => {
                let mut iter = 0u32;
                let mut last = 0u32;
                while iter < max_iters {
                    let v = io
                        .read32(reg)
                        .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                    if is_pri_error(v) || (reject_all_ones && v == u32::MAX) {
                        return Err(HbmPllError::BusError { reg, observed: v });
                    }
                    last = v;
                    if (v & mask) == expected {
                        return Ok(());
                    }
                    if let (Some(deadline), Some(now)) = (deadline_ns, io.monotonic_ns()) {
                        if now >= deadline {
                            break;
                        }
                    }
                    io.delay_us(GA100_PLL_LOCK_POLL_DELAY_US);
                    iter += 1;
                }
                Err(HbmPllError::LockTimeout {
                    reg,
                    last_observed: last,
                })
            }
            MmioOp::VerifyEqual { reg, expected } => {
                let v = io
                    .read32(reg)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                if is_bus_or_pri_error(v) {
                    return Err(HbmPllError::BusError { reg, observed: v });
                }
                if v != expected {
                    return Err(HbmPllError::ReadbackMismatch {
                        reg,
                        expected,
                        observed: v,
                    });
                }
                Ok(())
            }
        }
    }

    fn execute_raw<M: MmioOps>(
        &self,
        io: &mut M,
        deadline_ns: Option<u64>,
    ) -> Result<u16, (HbmPllError, usize, bool)> {
        let total = self.op_count();
        let mut idx = 0usize;
        let mut wrote_hardware = false;
        while idx < total {
            let op = match self.op_at(idx) {
                Some(op) => op,
                None => return Err((HbmPllError::InvalidFbpaMask, idx, wrote_hardware)),
            };
            if matches!(op, MmioOp::Write32 { .. } | MmioOp::ReadModifyWrite { .. }) {
                wrote_hardware = true;
            }
            if let Err(err) = Self::execute_one_op(op, io, deadline_ns) {
                return Err((err, idx, wrote_hardware));
            }
            idx += 1;
        }
        Ok(total as u16)
    }

    /// Executes the plan step-by-step against `io` with zero heap or large stack buffers
    /// under separate monotonic wall-clock deadlines for forward (500 ms) and rollback (fresh
    /// 500 ms, <= 1 s total), so a forward `LockTimeout` never starves rollback lock polling.
    ///
    /// If any pre-write check (including initial PLM check) fails, aborts cleanly without
    /// touching hardware (`RollbackStatus::NotNeeded`). If any post-write check (lock poll,
    /// COEFF readback, post-write PLM verification, or trailing canary) fails, automatically
    /// executes `rollback_plan()` to restore the previous `COEFF`.
    #[inline(never)]
    pub fn execute_with_rollback<M: MmioOps>(
        &self,
        io: &mut M,
    ) -> Result<HbmPllExecutionReport, HbmPllExecError> {
        let forward_deadline_ns = io
            .monotonic_ns()
            .map(|start| start.saturating_add(GA100_PLL_LOCK_TIMEOUT_NS));
        match self.execute_raw(io, forward_deadline_ns) {
            Ok(ops_executed) => Ok(HbmPllExecutionReport {
                previous_ndiv: self.current_coeff.ndiv(),
                applied_ndiv: self.target_ndiv,
                previous_mhz: self.current_coeff.freq_mhz(),
                applied_mhz: self.target_mhz,
                active_channels: self.active_channel_count() as u8,
                ops_executed,
                ddll: Ga100DdllRecalReport::disabled(),
            }),
            Err((cause, failed_op_index, wrote_hardware)) => {
                let rollback = if !wrote_hardware {
                    RollbackStatus::NotNeeded
                } else {
                    let rb = self.rollback_plan();
                    let rb_deadline_ns = io
                        .monotonic_ns()
                        .map(|start| start.saturating_add(GA100_PLL_LOCK_TIMEOUT_NS));
                    match rb.execute_raw(io, rb_deadline_ns) {
                        Ok(_) => RollbackStatus::Succeeded,
                        Err((rb_err, _, _)) => RollbackStatus::Failed(rb_err),
                    }
                };
                Err(HbmPllExecError {
                    cause,
                    failed_op_index,
                    rollback,
                })
            }
        }
    }
}

/// Per-GPU live HBM2 PLL state controller supporting both module-load programming
/// (`ga100_hbm_ndiv=<N>`) and live runtime sysfs updates (`/sys/module/nvidia_rs/parameters/ga100_hbm_ndiv`
/// or `/sys/bus/pci/devices/<bdf>/hbm_ndiv`) with safe rollback and clean teardown restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100HbmRuntimeController {
    pub boot0: u32,
    pub boot_coeff: Ga100HbmCoeff,
    pub active_coeff: Ga100HbmCoeff,
    pub active_fbpa_mask: u32,
    pub write_mode: Ga100HbmWriteMode,
    /// Measured lab SKU stock NDIV override keyed by PCI device ID (`45` for CMP 170HX `0x2082`;
    /// `0` for all other SKUs so default restore always preserves `boot_coeff`). Fits in padding.
    pub sku_stock_ndiv: u8,
    /// When `true` (default), runs HBM2e broadcast DDLL recalibration after any NDIV change and
    /// permits manual targets up to `57` (when `ecc_enabled` is also `true`); when `false`, skips
    /// DDLL and caps targets at `54`.
    pub ddll_enabled: bool,
    /// Verified HBM2e DRAM ECC state for this GPU (fail-closed `false` unless GSP-RM and hardware
    /// fuse readout confirm ECC is active and `disable_ecc=0`). Caps targets at `54` when `false`.
    pub ecc_enabled: bool,
    pub lock_poll_iters: u32,
}

const _: () = assert!(core::mem::size_of::<Ga100HbmRuntimeController>() == 24);

impl Ga100HbmRuntimeController {
    /// Initializes controller state post-`GSP_INIT_DONE`, discovering active FBPAs and
    /// optionally applying `boot_target_ndiv` (`0` = keep stock boot clock, zero PLL/DDLL writes)
    /// with explicit `ddll_enabled` and fail-closed `ecc_enabled` policy.
    #[inline(never)]
    pub fn init_from_hardware_with_policy<M: MmioOps>(
        io: &mut M,
        boot_target_ndiv: u32,
        write_mode: Ga100HbmWriteMode,
        lock_poll_iters: u32,
        ddll_enabled: bool,
        ecc_enabled: bool,
    ) -> Result<(Self, Option<HbmPllExecutionReport>), HbmPllExecError> {
        // Validate NDIV against DDLL + ECC policy first so disallowed targets fail fast with -EINVAL
        // and perform zero BAR0 writes.
        if let Err(cause) = Ga100HbmPllPlan::validate_ndiv_with_policy(
            boot_target_ndiv,
            ddll_enabled,
            ecc_enabled,
        ) {
            return Err(HbmPllExecError {
                cause,
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            });
        }
        let boot0 = io.read32(NV_PMC_BOOT_0).map_err(|errno| HbmPllExecError {
            cause: HbmPllError::MmioTransport {
                reg: NV_PMC_BOOT_0,
                errno,
            },
            failed_op_index: 0,
            rollback: RollbackStatus::NotNeeded,
        })?;
        if !is_ga100_boot0(boot0) {
            return Err(HbmPllExecError {
                cause: HbmPllError::NotGa100,
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            });
        }
        let (active_fbpa_mask, first_coeff_raw) = Ga100HbmPllPlan::discover_active_fbas_mmio(io)
            .map_err(|cause| HbmPllExecError {
                cause,
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            })?;
        let boot_coeff = Ga100HbmCoeff(first_coeff_raw);
        if !boot_coeff.has_stock_dividers() {
            return Err(HbmPllExecError {
                cause: HbmPllError::InvalidBaselineCoeff {
                    coeff: first_coeff_raw,
                },
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            });
        }
        let mut ctrl = Self {
            boot0,
            boot_coeff,
            active_coeff: boot_coeff,
            active_fbpa_mask,
            write_mode,
            sku_stock_ndiv: 0,
            ddll_enabled,
            ecc_enabled,
            lock_poll_iters: if lock_poll_iters == 0 {
                GA100_PLL_LOCK_POLL_ITERS
            } else {
                lock_poll_iters
            },
        };
        if boot_target_ndiv == 0 {
            return Ok((ctrl, None));
        }
        let report = ctrl.apply_runtime_ndiv(io, boot_target_ndiv)?;
        Ok((ctrl, report))
    }

    /// Initializes controller state post-`GSP_INIT_DONE` with explicit `ddll_enabled` and ECC on
    /// (for callers/tests that explicitly assume ECC-qualified silicon).
    #[inline(never)]
    pub fn init_from_hardware_with_ddll<M: MmioOps>(
        io: &mut M,
        boot_target_ndiv: u32,
        write_mode: Ga100HbmWriteMode,
        lock_poll_iters: u32,
        ddll_enabled: bool,
    ) -> Result<(Self, Option<HbmPllExecutionReport>), HbmPllExecError> {
        Self::init_from_hardware_with_policy(
            io,
            boot_target_ndiv,
            write_mode,
            lock_poll_iters,
            ddll_enabled,
            true,
        )
    }

    /// Initializes controller state post-`GSP_INIT_DONE` with DDLL and ECC enabled by default.
    #[inline(never)]
    pub fn init_from_hardware<M: MmioOps>(
        io: &mut M,
        boot_target_ndiv: u32,
        write_mode: Ga100HbmWriteMode,
        lock_poll_iters: u32,
    ) -> Result<(Self, Option<HbmPllExecutionReport>), HbmPllExecError> {
        Self::init_from_hardware_with_policy(
            io,
            boot_target_ndiv,
            write_mode,
            lock_poll_iters,
            true,
            true,
        )
    }

    pub const fn with_ddll_enabled(mut self, ddll_enabled: bool) -> Self {
        self.ddll_enabled = ddll_enabled;
        self
    }

    pub const fn with_ecc_enabled(mut self, ecc_enabled: bool) -> Self {
        self.ecc_enabled = ecc_enabled;
        self
    }

    /// Highest manual NDIV permitted under this controller DDLL + ECC policy (`57` only when
    /// both `ddll_enabled` and `ecc_enabled` are true; `54` otherwise).
    /// True for HBM2e A100 80GB SKUs whose boot NDIV is at least 56 (1512 MHz) and not an HBM2 CMP override.
    pub const fn is_hbm2e(&self) -> bool {
        self.boot_coeff.ndiv() >= GA100_HBM2E_STOCK_NDIV && self.sku_stock_ndiv == 0
    }

    pub const fn max_ddll_ndiv(&self) -> u8 {
        if self.is_hbm2e() {
            GA100_HBM2E_NDIV_MAX
        } else {
            GA100_HBM_NDIV_MAX
        }
    }

    pub const fn max_allowed_ndiv(&self) -> u8 {
        if self.ddll_enabled && self.ecc_enabled {
            self.max_ddll_ndiv()
        } else {
            GA100_HBM_NDIV_MAX_NO_ECC
        }
    }

    /// Applies a live runtime NDIV change from sysfs (`0` restores boot/stock default including
    /// recorded boot NDIV > 57, `36..=57` tunes live MCLK when both DDLL and HBM2e ECC are enabled,
    /// `36..=54` when either DDLL or ECC is off; anything else fails with `-EINVAL`). Runs HBM2e
    /// DDLL recalibration only when `new_ndiv != old_ndiv` and `self.ddll_enabled` is `true`.
    #[inline(never)]
    pub fn apply_runtime_ndiv<M: MmioOps>(
        &mut self,
        io: &mut M,
        requested_ndiv: u32,
    ) -> Result<Option<HbmPllExecutionReport>, HbmPllExecError> {
        let (effective_ndiv, is_restore) = match Ga100HbmPllPlan::validate_ndiv_with_ceiling(
            requested_ndiv,
            self.ddll_enabled,
            self.ecc_enabled,
            self.max_ddll_ndiv(),
        ) {
                Ok(Some(v)) => (v, false),
                Ok(None) => (self.restore_target_ndiv(), true),
                Err(cause) => {
                    return Err(HbmPllExecError {
                        cause,
                        failed_op_index: 0,
                        rollback: RollbackStatus::NotNeeded,
                    });
                }
            };
        if effective_ndiv == self.active_coeff.ndiv() {
            return Ok(None);
        }
        let bcast_plm = io
            .read32(GA100_FBPA_BCAST_PLM0)
            .map_err(|errno| HbmPllExecError {
                cause: HbmPllError::MmioTransport {
                    reg: GA100_FBPA_BCAST_PLM0,
                    errno,
                },
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            })?;
        let plan_res = if is_restore {
            Ga100HbmPllPlan::build_restore(
                self.boot0,
                bcast_plm,
                self.active_coeff.0,
                self.active_fbpa_mask,
                effective_ndiv,
                self.write_mode,
            )
            .map(Some)
        } else {
            Ga100HbmPllPlan::build_checked(
                self.boot0,
                bcast_plm,
                self.active_coeff.0,
                self.active_fbpa_mask,
                requested_ndiv,
                effective_ndiv,
                self.write_mode,
            )
            .map(Some)
        };
        let plan = match plan_res {
            Ok(Some(p)) => p.with_lock_poll_iters(self.lock_poll_iters),
            Ok(None) => return Ok(None),
            Err(cause) => {
                return Err(HbmPllExecError {
                    cause,
                    failed_op_index: 0,
                    rollback: RollbackStatus::NotNeeded,
                });
            }
        };
        let mut report = plan.execute_with_rollback(io)?;
        self.active_coeff = plan.target_coeff;
        if self.ddll_enabled {
            report.ddll = run_ga100_hbm2e_ddll_recal(io);
        }
        Ok(Some(report))
    }

    /// Restores the original boot-time `COEFF` during PCI remove / driver unload.
    pub fn restore_boot_default<M: MmioOps>(
        &mut self,
        io: &mut M,
    ) -> Result<Option<HbmPllExecutionReport>, HbmPllExecError> {
        self.apply_runtime_ndiv(io, 0)
    }

    /// Returns the measured stock HBM NDIV override for a GA100 PCI device ID, or `0` so the
    /// controller preserves `boot_coeff` on default teardown/manual `0`.
    /// Restricted strictly to the measured lab CMP 170HX (`0x2082` -> 45 = 1215 MHz) so every
    /// other SKU (including A100/A800-SXM4-80GB `0x20b2`/`0x20f3` at 1593 MHz / NDIV 59 and
    /// A30X `0x20b9`) never plans a write on default load/unload.
    pub const fn sku_stock_ndiv_for_device(pci_device_id: u16) -> u8 {
        match pci_device_id {
            0x2082 => GA100_HBM_NDIV_STOCK,
            _ => 0,
        }
    }

    /// Attaches the GPU's PCI device ID so reload-while-overclocked detection knows the SKU's
    /// stock NDIV without downgrading SKUs that legitimately boot above NDIV 45 (e.g. A100-80G).
    pub const fn with_pci_device_id(mut self, pci_device_id: u16) -> Self {
        self.sku_stock_ndiv = Self::sku_stock_ndiv_for_device(pci_device_id);
        self
    }

    /// Restore target for teardown and manual `0` writes:
    /// - Normally returns `boot_coeff.ndiv()`, so the default path (`ga100_hbm_ndiv=0`) NEVER
    ///   attempts a write on any card booting at its stock clock (including A100-80G at NDIV 56).
    /// - Only lowers to `sku_stock_ndiv` when `boot_coeff.ndiv()` strictly exceeds that SKU's
    ///   known stock clock (reload-while-overclocked recovery, e.g. CMP 170HX reloaded at NDIV 57).
    pub const fn restore_target_ndiv(&self) -> u8 {
        let boot = self.boot_coeff.ndiv();
        if self.sku_stock_ndiv != 0 && boot > self.sku_stock_ndiv {
            self.sku_stock_ndiv
        } else {
            boot
        }
    }

    /// Lower floor for opt-in auto-backoff stepping: seeded from `restore_target_ndiv()` so only
    /// known-stock SKUs booted above stock (e.g. CMP 170HX `0x2082` -> 45) can step below boot,
    /// while non-`0x2082` SKUs (e.g. A100-80G `0x20b2` at NDIV 59 or `0x20b5` at NDIV 56) never
    /// step below their own stock boot clock.
    pub const fn backoff_floor_ndiv(&self) -> u8 {
        self.restore_target_ndiv()
    }

    /// Reads `COEFF` across ALL active FBPA channels and verifies canary, stock dividers, and
    /// cross-channel uniformity. Returns `Ok(ndiv)` only when every active channel agrees.
    pub fn verify_live_coeff_all_channels<M: MmioOps>(&self, io: &mut M) -> Result<u8, HbmPllError> {
        let boot0 = io.read32(NV_PMC_BOOT_0).map_err(|errno| HbmPllError::MmioTransport {
            reg: NV_PMC_BOOT_0,
            errno,
        })?;
        if is_bus_or_pri_error(boot0) {
            return Err(HbmPllError::BusError {
                reg: NV_PMC_BOOT_0,
                observed: boot0,
            });
        }
        if !is_ga100_boot0(boot0) {
            return Err(HbmPllError::CanaryFailed {
                reg: NV_PMC_BOOT_0,
                observed: boot0,
            });
        }
        if self.active_fbpa_mask == 0 {
            return Err(HbmPllError::InvalidFbpaMask);
        }
        let mut expected_raw: Option<u32> = None;
        let mut ch = 0usize;
        while ch < GA100_FBPA_CHANNEL_COUNT {
            if (self.active_fbpa_mask & (1u32 << ch)) != 0 {
                let reg = fbpa_coeff_reg(ch).ok_or(HbmPllError::InvalidFbpaMask)?;
                let raw = io
                    .read32(reg)
                    .map_err(|errno| HbmPllError::MmioTransport { reg, errno })?;
                if is_bus_or_pri_error(raw) {
                    return Err(HbmPllError::BusError { reg, observed: raw });
                }
                let coeff = Ga100HbmCoeff(raw);
                if !coeff.has_stock_dividers() {
                    return Err(HbmPllError::InvalidBaselineCoeff { coeff: raw });
                }
                match expected_raw {
                    None => expected_raw = Some(raw),
                    Some(prev) if prev == raw => {}
                    Some(prev) => {
                        return Err(HbmPllError::ReadbackMismatch {
                            reg,
                            expected: prev,
                            observed: raw,
                        });
                    }
                }
            }
            ch += 1;
        }
        let raw = expected_raw.ok_or(HbmPllError::InvalidFbpaMask)?;
        Ok(Ga100HbmCoeff(raw).ndiv())
    }

    /// Re-reads `COEFF` across all active FBPA channels to resync `active_coeff` after a
    /// post-write or rollback failure. Returns `None` if hardware readback fails or channels
    /// disagree.
    pub fn resync_from_hardware<M: MmioOps>(&mut self, io: &mut M) -> Option<u8> {
        let ndiv = self.verify_live_coeff_all_channels(io).ok()?;
        self.active_coeff = Ga100HbmCoeff::stock_ga100(ndiv);
        Some(ndiv)
    }

    /// Manual runtime apply with optional pre-check when clearing an auto-backoff lockout:
    /// when `verify_live_before_noop` is `true`, reads `COEFF` across all active channels before
    /// allowing a same-value write to succeed, and forces a verified write if live hardware
    /// drifted away from `requested_ndiv`.
    #[inline(never)]
    pub fn apply_manual_ndiv_verified<M: MmioOps>(
        &mut self,
        io: &mut M,
        requested_ndiv: u32,
        verify_live_before_noop: bool,
    ) -> Result<Option<HbmPllExecutionReport>, HbmPllExecError> {
        if !verify_live_before_noop {
            return self.apply_runtime_ndiv(io, requested_ndiv);
        }
        let effective_ndiv = match Ga100HbmPllPlan::validate_ndiv_with_ceiling(
            requested_ndiv,
            self.ddll_enabled,
            self.ecc_enabled,
            self.max_ddll_ndiv(),
        ) {
                Ok(Some(v)) => v,
                Ok(None) => self.restore_target_ndiv(),
                Err(cause) => {
                    return Err(HbmPllExecError {
                        cause,
                        failed_op_index: 0,
                        rollback: RollbackStatus::NotNeeded,
                    });
                }
            };
        let live_ndiv = self
            .verify_live_coeff_all_channels(io)
            .map_err(|cause| HbmPllExecError {
                cause,
                failed_op_index: 0,
                rollback: RollbackStatus::NotNeeded,
            })?;
        self.active_coeff = Ga100HbmCoeff::stock_ga100(live_ndiv);
        if live_ndiv == effective_ndiv {
            return Ok(None);
        }
        self.apply_runtime_ndiv(io, requested_ndiv)
    }

    pub const fn current_ndiv(&self) -> u8 {
        self.active_coeff.ndiv()
    }

    pub const fn current_mhz(&self) -> u32 {
        self.active_coeff.freq_mhz()
    }
}

// ============================================================================
// Feature C: 64 GiB BAR1 `enable_resizable_bar` Safety Helpers
// ============================================================================

/// Standard PCIe Resizable BAR size codes (`size_bytes = 1 MiB << code`).
pub const PCI_REBAR_SIZE_256M: u8 = 8; // 256 MiB (default stock GA100 BAR1)
pub const PCI_REBAR_SIZE_8G: u8 = 13; // 8 GiB
pub const PCI_REBAR_SIZE_16G: u8 = 14; // 16 GiB
pub const PCI_REBAR_SIZE_32G: u8 = 15; // 32 GiB
pub const PCI_REBAR_SIZE_64G: u8 = 16; // 64 GiB (covers 40 GiB / 48 GiB GA100)
pub const PCI_REBAR_SIZE_128G: u8 = 17; // 128 GiB (covers 80 GiB GA100)
pub const PCI_REBAR_MAX_CODE: u8 = 19; // 512 GiB (upper bound of PCI_REBAR_CAP_SIZES 20-bit mask)

pub const GA100_BAR1_DEFAULT_CAP_BYTES: u64 = 64 * GIB;
pub const GA100_BAR1_80G_CAP_BYTES: u64 = 128 * GIB;
/// Maximum single scatterlist segment length (`u32::MAX` rounded down to 4 KiB page).
pub const DMABUF_MAX_SGL_SEGMENT_BYTES: u64 = 0xffff_f000;

/// Errors for BAR1 ReBAR sizing, mapping bounds, and dma-buf export checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1Error {
    InvalidSize,
    MisalignedAddress,
    OutOfAperture,
    ResourceUnsetAfterRollback,
}

impl Bar1Error {
    pub const fn to_errno(self) -> i32 {
        match self {
            Self::InvalidSize | Self::MisalignedAddress => EINVAL,
            Self::OutOfAperture => ENXIO,
            Self::ResourceUnsetAfterRollback => ENODEV,
        }
    }
}

/// Converts a PCIe ReBAR size code (`0..=19`) to bytes (`1 MiB << code`).
#[inline]
pub const fn rebar_code_to_bytes(code: u8) -> Option<u64> {
    if code > PCI_REBAR_MAX_CODE {
        None
    } else {
        Some(MIB << (code as u32))
    }
}

/// Converts a byte size to the smallest PCIe ReBAR size code `c` with `(1 MiB << c) >= bytes`.
#[inline]
pub const fn rebar_bytes_to_code(bytes: u64) -> Option<u8> {
    if bytes == 0 {
        return None;
    }
    let mut code = 0u8;
    while code <= PCI_REBAR_MAX_CODE {
        if (MIB << (code as u32)) >= bytes {
            return Some(code);
        }
        code += 1;
    }
    None
}

/// Computes the recommended power-of-two BAR1 ReBAR size code for a given GA100 usable VRAM
/// size, capped at `cap_code` (e.g. `PCI_REBAR_SIZE_64G` or `PCI_REBAR_SIZE_128G`).
///
/// Examples:
/// - 8 GiB -> 8 GiB (`code 13`)
/// - 10 GiB / 12 GiB -> 16 GiB (`code 14`)
/// - 40 GiB / 48 GiB -> 64 GiB (`code 16`)
/// - 80 GiB -> 128 GiB (`code 17`) with 128 GiB cap, or 64 GiB (`code 16`) with 64 GiB cap
pub const fn recommended_rebar_code_for_vram(
    usable_fb_bytes: u64,
    cap_code: u8,
) -> Result<u8, Bar1Error> {
    if usable_fb_bytes == 0 || cap_code > PCI_REBAR_MAX_CODE {
        return Err(Bar1Error::InvalidSize);
    }
    let Some(needed) = rebar_bytes_to_code(usable_fb_bytes) else {
        return Err(Bar1Error::InvalidSize);
    };
    if needed > cap_code {
        Ok(cap_code)
    } else {
        Ok(needed)
    }
}

/// Highest set bit index (`0..=19`) in a `pci_rebar_get_possible_sizes` mask.
#[inline]
const fn highest_rebar_code(mask: u32) -> Option<u8> {
    let masked = mask & ((1u32 << (PCI_REBAR_MAX_CODE as u32 + 1)) - 1);
    if masked == 0 {
        None
    } else {
        Some((31 - masked.leading_zeros()) as u8)
    }
}

/// Reason why ReBAR expansion was skipped without modifying PCI BAR resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebarSkipReason {
    DisabledByParam,
    HostPreserveConfig,
    NoSupportedSizes,
    AlreadyAtOrAboveTarget,
}

/// Next step emitted by [`Ga100RebarStepDown`] for `pci_adapter.c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebarAction {
    Skip {
        reason: RebarSkipReason,
    },
    /// Call `pci_resize_resource(pdev, 1, size_code)` followed by `pci_assign_unassigned_bus_resources`.
    TryResize {
        size_code: u8,
        bytes: u64,
    },
    /// All larger candidates failed or starved BAR3; restore `old_size_code` and reassign.
    RestoreOriginal {
        old_size_code: u8,
        bytes: u64,
    },
    /// Completed cleanly; restore saved `PCI_COMMAND` and continue probe.
    Done {
        final_size_code: u8,
        final_bytes: u64,
        resized: bool,
    },
    /// Even restoring `old_size_code` left BAR1 or BAR3 `IORESOURCE_UNSET`; abort probe with `-ENODEV`.
    FailProbe {
        errno: i32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RebarPhase {
    Initial,
    Trying(u8),
    Restoring,
    Finished(RebarAction),
}

/// Deterministic PCIe Resizable BAR1 step-down & rollback state machine.
///
/// Fixes two defects in `pci_adapter.c`:
/// 1. When 64 GiB BAR1 succeeds in `pci_resize_resource` but starves 32 MiB BAR3
///    (`IORESOURCE_UNSET`), steps down one size (64 GiB -> 32 GiB -> 16 GiB) instead of
///    dropping immediately to 256 MiB.
/// 2. If rollback to `old_size_code` still leaves BAR1 or BAR3 `IORESOURCE_UNSET`, emits
///    `RebarAction::FailProbe { errno: -ENODEV }` instead of proceeding with broken BARs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100RebarStepDown {
    candidate_mask: u32,
    old_size_code: u8,
    phase: RebarPhase,
}

impl Ga100RebarStepDown {
    pub const fn new(
        enable_resizable_bar: bool,
        host_preserve_config: bool,
        possible_sizes_mask: u32,
        old_size_code: u8,
        cap_code: u8,
    ) -> Self {
        if !enable_resizable_bar {
            return Self {
                candidate_mask: 0,
                old_size_code,
                phase: RebarPhase::Finished(RebarAction::Skip {
                    reason: RebarSkipReason::DisabledByParam,
                }),
            };
        }
        if host_preserve_config {
            return Self {
                candidate_mask: 0,
                old_size_code,
                phase: RebarPhase::Finished(RebarAction::Skip {
                    reason: RebarSkipReason::HostPreserveConfig,
                }),
            };
        }
        let capped_limit = if cap_code > PCI_REBAR_MAX_CODE {
            PCI_REBAR_MAX_CODE
        } else {
            cap_code
        };
        let cap_mask = (1u32 << (capped_limit as u32 + 1)) - 1;
        let filtered = possible_sizes_mask & cap_mask;
        let Some(top) = highest_rebar_code(filtered) else {
            return Self {
                candidate_mask: 0,
                old_size_code,
                phase: RebarPhase::Finished(RebarAction::Skip {
                    reason: RebarSkipReason::NoSupportedSizes,
                }),
            };
        };
        if top <= old_size_code {
            return Self {
                candidate_mask: 0,
                old_size_code,
                phase: RebarPhase::Finished(RebarAction::Skip {
                    reason: RebarSkipReason::AlreadyAtOrAboveTarget,
                }),
            };
        }
        // Keep only sizes strictly larger than old_size_code as step-down candidates.
        let above_old_mask = !((1u32 << (old_size_code as u32 + 1)) - 1);
        Self {
            candidate_mask: filtered & above_old_mask,
            old_size_code,
            phase: RebarPhase::Initial,
        }
    }

    /// Returns the next PCI action for `pci_adapter.c`.
    pub fn next_action(&mut self) -> RebarAction {
        match self.phase {
            RebarPhase::Finished(act) => act,
            RebarPhase::Trying(code) => RebarAction::TryResize {
                size_code: code,
                bytes: rebar_code_to_bytes(code).unwrap_or(0),
            },
            RebarPhase::Restoring => RebarAction::RestoreOriginal {
                old_size_code: self.old_size_code,
                bytes: rebar_code_to_bytes(self.old_size_code).unwrap_or(0),
            },
            RebarPhase::Initial => {
                if let Some(top) = highest_rebar_code(self.candidate_mask) {
                    self.phase = RebarPhase::Trying(top);
                    RebarAction::TryResize {
                        size_code: top,
                        bytes: rebar_code_to_bytes(top).unwrap_or(0),
                    }
                } else {
                    self.phase = RebarPhase::Restoring;
                    RebarAction::RestoreOriginal {
                        old_size_code: self.old_size_code,
                        bytes: rebar_code_to_bytes(self.old_size_code).unwrap_or(0),
                    }
                }
            }
        }
    }

    /// Feeds the outcome of `pci_resize_resource` + `pci_assign_unassigned_bus_resources`
    /// back into the state machine and returns the next action.
    pub fn record_result(
        &mut self,
        pci_resize_rc: i32,
        bar1_unset: bool,
        bar3_unset: bool,
    ) -> RebarAction {
        match self.phase {
            RebarPhase::Finished(act) => act,
            RebarPhase::Initial => self.next_action(),
            RebarPhase::Trying(current) => {
                if pci_resize_rc == 0 && !bar1_unset && !bar3_unset {
                    let act = RebarAction::Done {
                        final_size_code: current,
                        final_bytes: rebar_code_to_bytes(current).unwrap_or(0),
                        resized: current != self.old_size_code,
                    };
                    self.phase = RebarPhase::Finished(act);
                    return act;
                }
                // Step down one size on -ENOSPC or BAR1/BAR3 IORESOURCE_UNSET starvation.
                let should_step_down =
                    pci_resize_rc == ENOSPC || (pci_resize_rc == 0 && (bar1_unset || bar3_unset));
                if should_step_down {
                    self.candidate_mask &= !(1u32 << (current as u32));
                    if let Some(next_code) = highest_rebar_code(self.candidate_mask) {
                        self.phase = RebarPhase::Trying(next_code);
                        return RebarAction::TryResize {
                            size_code: next_code,
                            bytes: rebar_code_to_bytes(next_code).unwrap_or(0),
                        };
                    }
                }
                self.phase = RebarPhase::Restoring;
                RebarAction::RestoreOriginal {
                    old_size_code: self.old_size_code,
                    bytes: rebar_code_to_bytes(self.old_size_code).unwrap_or(0),
                }
            }
            RebarPhase::Restoring => {
                let act = if pci_resize_rc != 0 || bar1_unset || bar3_unset {
                    RebarAction::FailProbe { errno: ENODEV }
                } else {
                    RebarAction::Done {
                        final_size_code: self.old_size_code,
                        final_bytes: rebar_code_to_bytes(self.old_size_code).unwrap_or(0),
                        resized: false,
                    }
                };
                self.phase = RebarPhase::Finished(act);
                act
            }
        }
    }
}

/// Clean restore / re-init state tracked across probe, S3/S4 resume, and GSP registry sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebarRestoreState {
    pub saved_pci_command: u16,
    pub old_size_code: u8,
    pub current_size_code: u8,
    pub enable_resizable_bar_param: bool,
}

impl RebarRestoreState {
    pub const fn new(
        saved_pci_command: u16,
        old_size_code: u8,
        current_size_code: u8,
        enable_resizable_bar_param: bool,
    ) -> Self {
        Self {
            saved_pci_command,
            old_size_code,
            current_size_code,
            enable_resizable_bar_param,
        }
    }

    /// Exact boolean to send as `EnableResizableBar` in GSP `SET_REGISTRY` (`0x49`).
    /// Fixes `gsp_bringup.rs:2102` where `enable_resizable_bar: true` was hardcoded.
    pub const fn gsp_registry_enable_rebar(&self) -> bool {
        self.enable_resizable_bar_param
    }

    /// Returns true if S3/S4 resume needs to re-apply the resized BAR1 size code.
    pub const fn needs_resume_reapply(&self, post_resume_size_code: u8) -> bool {
        self.enable_resizable_bar_param && post_resume_size_code < self.current_size_code
    }
}

/// Accurate `NV2080_CTRL_CMD_FB_GET_INFO_V2` KiB metrics separating real VRAM from BAR1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100FbInfoKib {
    pub ram_kib: u32,
    pub heap_kib: u32,
    pub free_kib: u32,
    pub bar1_kib: u32,
    pub bar1_avail_kib: u32,
}

/// Static BAR1 aperture clamping helper anchored to actual assigned `pci_resource_len(pdev, 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ga100Bar1Aperture {
    /// Actual Linux-assigned PCI BAR1 length (`pci_resource_len(pdev, 1)`).
    pub assigned_bar1_bytes: u64,
    /// Actual hardware-decoded usable VRAM (`Ga100MemoryGeometry.usable_fb_bytes`).
    pub usable_fb_bytes: u64,
}

impl Ga100Bar1Aperture {
    pub const fn new(assigned_bar1_bytes: u64, usable_fb_bytes: u64) -> Self {
        Self {
            assigned_bar1_bytes,
            usable_fb_bytes,
        }
    }

    /// Effective static BAR1 window covering live VRAM: never exceeds either assigned BAR1
    /// (`pci_resource_len(pdev, 1)`) or physical `usable_fb_bytes`.
    pub const fn effective_static_window_bytes(&self) -> u64 {
        if self.assigned_bar1_bytes < self.usable_fb_bytes {
            self.assigned_bar1_bytes
        } else {
            self.usable_fb_bytes
        }
    }

    /// Validates a 4 KiB-aligned CPU BAR1 mapping `[offset, offset + len)` against actual
    /// assigned `pci_resource_len(pdev, 1)`.
    pub const fn validate_bar1_map(&self, offset: u64, len: u64) -> Result<(), Bar1Error> {
        if len == 0 {
            return Err(Bar1Error::InvalidSize);
        }
        if ((offset | len) & 0xfff) != 0 {
            return Err(Bar1Error::MisalignedAddress);
        }
        let Some(end) = offset.checked_add(len) else {
            return Err(Bar1Error::OutOfAperture);
        };
        if end > self.assigned_bar1_bytes {
            return Err(Bar1Error::OutOfAperture);
        }
        Ok(())
    }

    /// Clamps a requested BAR1 mapping length so it never overruns `assigned_bar1_bytes`.
    pub const fn clamp_map_len(&self, offset: u64, requested_len: u64) -> Result<u64, Bar1Error> {
        if requested_len == 0 {
            return Err(Bar1Error::InvalidSize);
        }
        if ((offset | requested_len) & 0xfff) != 0 {
            return Err(Bar1Error::MisalignedAddress);
        }
        if offset >= self.assigned_bar1_bytes {
            return Err(Bar1Error::OutOfAperture);
        }
        let remaining = align_down(self.assigned_bar1_bytes - offset, 0x1000);
        if remaining == 0 {
            return Err(Bar1Error::OutOfAperture);
        }
        if requested_len < remaining {
            Ok(requested_len)
        } else {
            Ok(remaining)
        }
    }

    /// Computes required multi-entry scatterlist segment count for `dmabuf_p2p.c` BAR1 exports,
    /// preventing 32-bit `sg_dma_len` truncation on `>= 4 GiB` exports of a 64 GiB BAR1.
    pub const fn dmabuf_sgl_segments(
        &self,
        offset: u64,
        export_size: u64,
        max_seg_bytes: u64,
    ) -> Result<usize, Bar1Error> {
        if let Err(e) = self.validate_bar1_map(offset, export_size) {
            return Err(e);
        }
        if max_seg_bytes == 0
            || max_seg_bytes > DMABUF_MAX_SGL_SEGMENT_BYTES
            || (max_seg_bytes & 0xfff) != 0
        {
            return Err(Bar1Error::InvalidSize);
        }
        let segs = export_size / max_seg_bytes + if (export_size % max_seg_bytes) != 0 { 1 } else { 0 };
        Ok(segs as usize)
    }

    /// Computes accurate `NV2080_CTRL_CMD_FB_GET_INFO_V2` KiB fields without confusing
    /// 64 GiB BAR1 aperture size with 48 GiB physical VRAM (fixing `rmapi/gpu.rs:3026-3038`).
    pub const fn fb_info_v2_kib(
        &self,
        reserved_top_bytes: u64,
        allocated_vram_bytes: u64,
    ) -> Ga100FbInfoKib {
        let ram_kib_64 = self.usable_fb_bytes / KIB;
        let ram_kib = if ram_kib_64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            ram_kib_64 as u32
        };
        let rsvd_kib = (reserved_top_bytes / KIB) as u32;
        let heap_kib = ram_kib.saturating_sub(rsvd_kib);
        let alloc_kib = (allocated_vram_bytes / KIB) as u32;
        let free_kib = heap_kib.saturating_sub(alloc_kib);

        let bar1_kib_64 = self.assigned_bar1_bytes / KIB;
        let bar1_kib = if bar1_kib_64 > (u32::MAX as u64) {
            u32::MAX
        } else {
            bar1_kib_64 as u32
        };
        let bar1_avail_kib = bar1_kib.saturating_sub(2048);

        Ga100FbInfoKib {
            ram_kib,
            heap_kib,
            free_kib,
            bar1_kib,
            bar1_avail_kib,
        }
    }
}

// ============================================================================
// Feature D: Host-Bridge Aware PCIe P2P Policy (`HostBridgeP2pPolicy`)
// ============================================================================

pub const PCI_VENDOR_AMD: u16 = 0x1022;
pub const PCI_VENDOR_INTEL: u16 = 0x8086;

/// Intel Raptor Lake-S consumer desktop CPU PCIe root ports (silently corrupt direct P2P
/// across `00:01.0 <-> 00:01.1` even under `iommu=pt` and `ACSCtl=0000`).
pub const PCI_DEV_INTEL_RPL_PEG10: u16 = 0xa70d;
pub const PCI_DEV_INTEL_RPL_PEG60: u16 = 0xa74d;
pub const PCI_DEV_INTEL_RPL_PEG11: u16 = 0xa72d;
/// Intel Alder Lake-S consumer desktop CPU PCIe root ports (same client PEG topology).
pub const PCI_DEV_INTEL_ADL_PEG10: u16 = 0x460d;
pub const PCI_DEV_INTEL_ADL_PEG60: u16 = 0x464d;
pub const PCI_DEV_INTEL_ADL_PEG11: u16 = 0x462d;

/// Intel Raptor Lake-S / Raptor Lake-HX host bridge family (`00:00.0`, `PCI_CLASS_BRIDGE_HOST`).
pub const PCI_DEV_INTEL_RPL_HOST_MIN: u16 = 0xa700;
pub const PCI_DEV_INTEL_RPL_HOST_MAX: u16 = 0xa709;
pub const PCI_DEV_INTEL_RPL_S_HOST_14TH: u16 = 0xa740;
/// Intel Alder Lake-S host bridge IDs.
pub const PCI_DEV_INTEL_ADL_HOST_S8: u16 = 0x4660;
pub const PCI_DEV_INTEL_ADL_HOST_S6: u16 = 0x4668;
pub const PCI_DEV_INTEL_ADL_HOST_HX: u16 = 0x4637;

/// Representative AMD EPYC host bridge / root port device IDs (all under `PCI_VENDOR_AMD`).
pub const PCI_DEV_AMD_ROME_HOST: u16 = 0x1480;
pub const PCI_DEV_AMD_ROME_ROOT_PORT: u16 = 0x1483;
pub const PCI_DEV_AMD_GENOA_HOST: u16 = 0x14a4;
pub const PCI_DEV_AMD_GENOA_ROOT_PORT: u16 = 0x14ab;
pub const PCI_DEV_AMD_TURIN_HOST: u16 = 0x153a;
pub const PCI_DEV_AMD_TURIN_ROOT_PORT: u16 = 0x153d;

/// `force_p2p` module parameter bitmasks.
pub const FORCE_P2P_DISABLED: u32 = 0x0000_0000;
pub const FORCE_P2P_BAR1_RW: u32 = 0x0000_0011;
pub const FORCE_P2P_ATOMICS_BIT: u32 = 0x0000_0200;
/// Explicit opt-in bit allowing P2P even on blocklisted or unverified root complexes.
pub const FORCE_P2P_UNSAFE_OVERRIDE_BIT: u32 = 0x8000_0000;

/// RMAPI `NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2` / `_MATRIX` capability bits.
pub const RM_P2P_CAPS_NONE: u32 = 0x00;
pub const RM_P2P_CAPS_PCIE_BAR1_RW: u32 = 0x47; // WRITE | READ | PROP | PCI (GV100 mailbox)
pub const RM_P2P_CAPS_PCI_BAR1_BIT: u32 = 0x2000; // NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PCI_BAR1_SUPPORTED
pub const RM_P2P_CAPS_STATIC_BAR1_RW: u32 = 0x2043; // WRITE | READ | PCI | PCI_BAR1 (no mailbox PROP bit)
pub const RM_P2P_CAPS_ATOMICS_BIT: u32 = 0x10; // ATOMICS_SUPPORTED -> 0x57

/// CPUID hypervisor classification matching `pci_adapter.c` (`0=Xen, 1=VMware, 2=Hyper-V, 3=KVM, 4=bare-metal/unknown`).
pub const HV_TYPE_XEN: u8 = 0;
pub const HV_TYPE_VMWARE: u8 = 1;
pub const HV_TYPE_HYPERV: u8 = 2;
pub const HV_TYPE_KVM: u8 = 3;
pub const HV_TYPE_UNKNOWN: u8 = 4;
/// VMware virtualized 440BX host bridge (`8086:7190`, subsystem vendor `0x15ad`).
pub const PCI_DEV_INTEL_440BX_HOST: u16 = 0x7190;
pub const PCI_VENDOR_VMWARE: u16 = 0x15ad;
/// x86 CPUID vendor tags captured by `pci_adapter.c` (`nv_rs_p2p_topo.cpu_vendor`).
pub const CPU_VENDOR_UNKNOWN: u8 = 0;
pub const CPU_VENDOR_AMD: u8 = 1;
pub const CPU_VENDOR_INTEL: u8 = 2;
/// Minimum AMD Zen / EPYC CPUID family (`0x17` = Zen/Zen2, `0x19` = Zen3/Milan/Zen4, `0x1a` = Zen5).
pub const AMD_ZEN_MIN_FAMILY: u16 = 0x17;

/// Explicit `ga100_p2p_policy` module parameter selector.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ga100P2pPolicyMode {
    /// Safe automatic policy: allow AMD EPYC / Ryzen (`0x1022`) and ACS-off common switches
    /// under non-translating IOMMU; hard-block Intel Raptor Lake / Alder Lake and unverified
    /// host bridges unless `ga100_force_unsafe_p2p=1`.
    Auto = 0,
    /// Hard-disable all direct PCIe P2P (forces safe host-staged copies on all hosts).
    ForceOff = 1,
    /// Allow only AMD EPYC / Ryzen (`0x1022`) root complexes (with ACS off and non-translating
    /// IOMMU); deny all other topologies unless `ga100_force_unsafe_p2p=1`.
    AllowAmdEpyc = 2,
    /// Permit non-blocklisted unverified host bridges (e.g. Xeon server boards with ACS off
    /// and non-translating IOMMU), while still requiring `ga100_force_unsafe_p2p=1` to bypass
    /// the Intel Raptor Lake / Alder Lake corruption blocklist.
    UnsafeForceAll = 3,
}

impl Ga100P2pPolicyMode {
    pub const fn from_u32(val: u32) -> Result<Self, i32> {
        match val {
            0 => Ok(Self::Auto),
            1 => Ok(Self::ForceOff),
            2 => Ok(Self::AllowAmdEpyc),
            3 => Ok(Self::UnsafeForceAll),
            _ => Err(EINVAL),
        }
    }

    /// Parses numeric (`"0"`..`"3"`) or symbolic policy strings from module param / sysfs.
    pub fn from_str_bytes(raw: &[u8]) -> Result<Self, i32> {
        let mut start = 0usize;
        let mut end = raw.len();
        while start < end && matches!(raw[start], b' ' | b'\t') {
            start += 1;
        }
        while end > start && matches!(raw[end - 1], b' ' | b'\t' | b'\n' | b'\r' | 0) {
            end -= 1;
        }
        match &raw[start..end] {
            b"0" | b"auto" => Ok(Self::Auto),
            b"1" | b"off" | b"force_off" => Ok(Self::ForceOff),
            b"2" | b"amd_epyc" | b"allow_amd_epyc" => Ok(Self::AllowAmdEpyc),
            b"3" | b"unsafe_force_all" => Ok(Self::UnsafeForceAll),
            _ => Err(EINVAL),
        }
    }
}

/// PCI vendor and device ID pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciId {
    pub vendor: u16,
    pub device: u16,
}

impl PciId {
    pub const fn new(vendor: u16, device: u16) -> Self {
        Self { vendor, device }
    }
}

/// Active Linux IOMMU translation mode for the GPU pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IommuMode {
    /// IOMMU disabled (`intel_iommu=off` / `amd_iommu=off`).
    Disabled,
    /// Identity / passthrough DMA domain (`iommu=pt`).
    Passthrough,
    /// Translating DMA-remapping domain (blocks raw physical BAR1 peer addresses).
    StrictTranslating,
}

/// PCIe topology facts gathered by the Linux PCI adapter (`pci_adapter.c` / `rmapi_node.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P2pTopologyInfo {
    /// Host bridge (`00:00.0`, `PCI_CLASS_BRIDGE_HOST`).
    pub host_bridge: PciId,
    /// Host bridge subsystem vendor ID (e.g. `0x15ad` for VMware virtual chipset).
    pub host_subvendor: u16,
    /// Upstream PCIe Root Port of GPU A (`pcie_find_root_port(pdev_a)`).
    pub gpu_a_root_port: Option<PciId>,
    /// Upstream PCIe Root Port of GPU B (`pcie_find_root_port(pdev_b)`).
    pub gpu_b_root_port: Option<PciId>,
    /// True when both GPUs sit behind the same PCIe switch (TLPs turn around in switch).
    pub common_pcie_switch: bool,
    /// True when PCIe ACS request/completion redirect or upstream forwarding is enabled.
    pub acs_redirect_enabled: bool,
    /// True when a non-root upstream bridge (e.g. PCIe switch port) has ACS redirect enabled.
    pub non_root_acs_redirect: bool,
    /// Active IOMMU mode.
    pub iommu_mode: IommuMode,
    /// CPUID vendor (`CPU_VENDOR_AMD`, `CPU_VENDOR_INTEL`, or `CPU_VENDOR_UNKNOWN`).
    pub cpu_vendor: u8,
    /// CPUID x86 family (`0x19` for AMD EPYC Milan/Zen 3).
    pub cpu_family: u16,
    /// CPUID hypervisor type (`HV_TYPE_UNKNOWN = 4` when bare metal or unknown signature).
    pub hypervisor_type: u8,
    /// True whenever `X86_FEATURE_HYPERVISOR` is set, even if the signature is unknown (`N4`).
    pub hypervisor_present: bool,
    /// True when both GPUs in the pair have active 1:1 physical static BAR1 mappings.
    pub static_bar1_ready: bool,
}

impl P2pTopologyInfo {
    pub const EMPTY: Self = Self {
        host_bridge: PciId::new(0, 0),
        host_subvendor: 0,
        gpu_a_root_port: None,
        gpu_b_root_port: None,
        common_pcie_switch: false,
        acs_redirect_enabled: false,
        non_root_acs_redirect: false,
        iommu_mode: IommuMode::StrictTranslating,
        cpu_vendor: CPU_VENDOR_UNKNOWN,
        cpu_family: 0,
        hypervisor_type: HV_TYPE_UNKNOWN,
        hypervisor_present: false,
        static_bar1_ready: false,
    };
}

/// Reason why PCIe P2P was permitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pAllowReason {
    /// Whitelisted AMD EPYC / Ryzen (`0x1022`) root complex with ACS off & non-translating IOMMU.
    AmdEpycRootComplex,
    /// Verified bare-metal AMD EPYC server (`1022:1480`/`14a4`/`153a`) static 1:1 BAR1 P2P
    /// (`ga100_bar1_p2p=1`, non-translating IOMMU; ACS redirect on EPYC root ports allowed).
    AmdEpycStaticBar1,
    /// Verified VMware/AMD Zen passthrough (`8086:7190` subsys `0x15ad`, `AuthenticAMD`
    /// family >= `0x17`, no guest vIOMMU, ACS off) static 1:1 BAR1 P2P (`gb202_bar1_p2p=1`).
    VmwareAmdPassthroughBar1,
    /// Both GPUs share a common PCIe switch with ACS disabled and non-translating IOMMU.
    CommonPcieSwitch,
    /// Non-blocklisted host bridge permitted by `Ga100P2pPolicyMode::UnsafeForceAll`.
    PolicyForceAll,
    /// Permitted only because caller passed explicit unsafe override (`ga100_force_unsafe_p2p=1`).
    ExplicitUnsafeOverride,
}

/// Reason why PCIe P2P was rejected (forcing safe host-staged copies).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pDenyReason {
    /// `ga100_p2p_policy=ForceOff` explicitly disabled direct PCIe P2P.
    DisabledByPolicy,
    /// `force_p2p == 0` explicitly disabled PCIe P2P.
    DisabledByParam,
    /// Consumer Intel Raptor Lake / Alder Lake root port (`0x8086:0xa70d` / `0xa74d` etc.).
    ConsumerIntelRootPort { root_port: PciId },
    /// Consumer Intel Raptor Lake / Alder Lake host bridge family (`0x8086:0xa700..=0xa709` etc.).
    ConsumerIntelHostBridge { host_bridge: PciId },
    /// PCIe ACS forwarding/redirect forces TLPs up to the root complex.
    AcsRedirectEnabled,
    /// Strict translating IOMMU prevents direct peer physical BAR1 DMA.
    IommuStrictTranslating,
    /// Host bridge / root complex is neither whitelisted nor behind a common PCIe switch.
    UnverifiedHostBridge { host_bridge: PciId },
    /// One of the GPUs is a chip without a reviewed direct peer path in this driver
    /// (`ArchFamily::has_reviewed_p2p_path`: GV100 only), or its chip is unknown. No module
    /// parameter overrides it.
    NoReviewedP2pPath,
    /// Static 1:1 physical BAR1 mapping is not ready on one or both GPUs.
    StaticBar1NotReady,
}

/// Structured kernel log event emitted by the C shim (`pr_warn` / `pr_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pLogEvent {
    None,
    /// Emit `pr_warn`: Raptor Lake / Alder Lake silently corrupts PCIe P2P; disabled for safety.
    WarnConsumerIntelBlocked,
    /// Emit `pr_warn`: PCIe P2P disabled due to ACS redirect or strict translating IOMMU.
    WarnAcsOrIommuBlocked,
    /// Emit `pr_warn`: Unverified host bridge; direct PCIe P2P disabled by default.
    WarnUnverifiedBridgeBlocked,
    /// Emit `pr_warn`: Unsafe override forced PCIe P2P on a blocked or unverified host!
    WarnUnsafeOverrideActive,
    /// Emit `pr_info`: Direct PCIe BAR1 P2P enabled on AMD EPYC / common switch.
    InfoP2pEnabled,
    /// Emit `pr_info`: GA100 static BAR1 P2P enabled on verified bare-metal AMD EPYC.
    InfoAmdEpycStaticBar1P2pEnabled,
    /// Emit `pr_info`: GB202 static BAR1 P2P enabled on verified VMware/AMD passthrough.
    InfoVmwareAmdBar1P2pEnabled,
}

/// Decision returned by [`HostBridgeP2pPolicy::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pDecision {
    Allow {
        allow_bar1_p2p: bool,
        allow_atomics: bool,
        allow_dyn_bar1_p2p: bool,
        explicitly_overridden: bool,
        reason: P2pAllowReason,
    },
    Deny {
        reason: P2pDenyReason,
    },
}

impl P2pDecision {
    pub const fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow { .. })
    }

    pub const fn is_static_bar1_p2p(&self) -> bool {
        matches!(
            *self,
            Self::Allow {
                allow_bar1_p2p: true,
                reason: P2pAllowReason::AmdEpycStaticBar1
                    | P2pAllowReason::VmwareAmdPassthroughBar1,
                ..
            }
        )
    }

    /// RMAPI `p2pCaps` bitmask for `NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2` and `_MATRIX`.
    pub const fn rmapi_p2p_caps(&self) -> u32 {
        match *self {
            Self::Allow {
                allow_bar1_p2p: true,
                reason: P2pAllowReason::AmdEpycStaticBar1
                    | P2pAllowReason::VmwareAmdPassthroughBar1,
                ..
            } => RM_P2P_CAPS_STATIC_BAR1_RW,
            Self::Allow {
                allow_bar1_p2p: true,
                allow_atomics,
                ..
            } => {
                RM_P2P_CAPS_PCIE_BAR1_RW
                    | if allow_atomics {
                        RM_P2P_CAPS_ATOMICS_BIT
                    } else {
                        0
                    }
            }
            _ => RM_P2P_CAPS_NONE,
        }
    }

    /// Whether `SET_REGISTRY` (`0x49`) should emit `RMDynBar1P2PEnable=1` + `RMForceP2PType=2`.
    pub const fn gsp_dyn_bar1_p2p_enabled(&self) -> bool {
        match *self {
            Self::Allow {
                allow_dyn_bar1_p2p, ..
            } => allow_dyn_bar1_p2p,
            Self::Deny { .. } => false,
        }
    }

    /// Structured logging advice for the C shim (`pr_warn` on Raptor Lake block / unsafe override).
    pub const fn log_event(&self) -> P2pLogEvent {
        match *self {
            Self::Allow {
                explicitly_overridden: true,
                ..
            } => P2pLogEvent::WarnUnsafeOverrideActive,
            Self::Allow {
                reason: P2pAllowReason::AmdEpycStaticBar1,
                ..
            } => P2pLogEvent::InfoAmdEpycStaticBar1P2pEnabled,
            Self::Allow {
                reason: P2pAllowReason::VmwareAmdPassthroughBar1,
                ..
            } => P2pLogEvent::InfoVmwareAmdBar1P2pEnabled,
            Self::Allow { .. } => P2pLogEvent::InfoP2pEnabled,
            Self::Deny {
                reason:
                    P2pDenyReason::ConsumerIntelRootPort { .. }
                    | P2pDenyReason::ConsumerIntelHostBridge { .. },
            } => P2pLogEvent::WarnConsumerIntelBlocked,
            Self::Deny {
                reason: P2pDenyReason::AcsRedirectEnabled | P2pDenyReason::IommuStrictTranslating,
            } => P2pLogEvent::WarnAcsOrIommuBlocked,
            Self::Deny {
                reason: P2pDenyReason::UnverifiedHostBridge { .. },
            } => P2pLogEvent::WarnUnverifiedBridgeBlocked,
            Self::Deny { .. } => P2pLogEvent::None,
        }
    }
}

/// Safe PCIe P2P admission policy for GA100 multi-GPU hosts (`<= 16 B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostBridgeP2pPolicy {
    /// Explicit `ga100_p2p_policy` selector (`Auto` by default).
    pub policy_mode: Ga100P2pPolicyMode,
    /// Raw `force_p2p` module parameter (`0` disables, `0x11` RW, `0x211` RW+Atomics).
    pub force_p2p: u32,
    /// `dyn_bar1_p2p` module parameter (default `true`).
    pub dyn_bar1_p2p_param: bool,
    /// `ga100_force_unsafe_p2p` explicit unsafe override flag (default `false`).
    pub force_unsafe_p2p: bool,
    /// `ga100_bar1_p2p` explicit opt-in for GA100 static 1:1 BAR1 P2P on bare-metal AMD EPYC (default `false`).
    pub ga100_bar1_p2p: bool,
    /// `gb202_bar1_p2p` explicit opt-in for GB202 static 1:1 BAR1 P2P on VMware/AMD or AMD EPYC (default `false`).
    pub gb202_bar1_p2p: bool,
}

impl HostBridgeP2pPolicy {
    pub const fn new(
        policy_mode: Ga100P2pPolicyMode,
        force_p2p: u32,
        dyn_bar1_p2p_param: bool,
        force_unsafe_p2p: bool,
    ) -> Self {
        Self {
            policy_mode,
            force_p2p,
            dyn_bar1_p2p_param,
            force_unsafe_p2p,
            ga100_bar1_p2p: false,
            gb202_bar1_p2p: false,
        }
    }

    /// Enables or disables opt-in GA100 static BAR1 P2P on bare-metal AMD EPYC.
    pub const fn with_ga100_bar1_p2p(mut self, enabled: bool) -> Self {
        self.ga100_bar1_p2p = enabled;
        self
    }

    /// Enables or disables opt-in GB202 static BAR1 P2P on verified VMware/AMD or AMD EPYC.
    pub const fn with_gb202_bar1_p2p(mut self, enabled: bool) -> Self {
        self.gb202_bar1_p2p = enabled;
        self
    }

    /// Strict VMware/AMD passthrough signature:
    /// Intel 440BX host bridge (`8086:7190`) with VMware subsystem vendor (`0x15ad`)
    /// + AMD Zen/EPYC CPU (`AuthenticAMD`, family >= `0x17`)
    /// + no guest vIOMMU (`IommuMode::Disabled`)
    /// + ACS redirect disabled + static 1:1 BAR1 ready.
    /// Hard-rejects consumer Intel Raptor Lake / Alder Lake even if spoofed.
    pub const fn is_vmware_amd_passthrough_bar1(topo: &P2pTopologyInfo) -> bool {
        if Self::find_blocked_root_port(topo).is_some()
            || Self::is_blocked_consumer_intel_host_bridge(topo.host_bridge)
        {
            return false;
        }
        topo.host_bridge.vendor == PCI_VENDOR_INTEL
            && topo.host_bridge.device == PCI_DEV_INTEL_440BX_HOST
            && topo.host_subvendor == PCI_VENDOR_VMWARE
            && matches!(topo.hypervisor_type, HV_TYPE_VMWARE | HV_TYPE_UNKNOWN)
            && topo.cpu_vendor == CPU_VENDOR_AMD
            && topo.cpu_family >= AMD_ZEN_MIN_FAMILY
            && matches!(topo.iommu_mode, IommuMode::Disabled)
            && !topo.acs_redirect_enabled
            && !topo.non_root_acs_redirect
            && topo.static_bar1_ready
    }

    /// Returns true if `id` is a verified bare-metal AMD EPYC server host bridge
    /// (`1022:1480` Rome/Milan, `1022:14a4` Genoa, `1022:153a` Turin).
    pub const fn is_amd_epyc_server_host(id: PciId) -> bool {
        id.vendor == PCI_VENDOR_AMD
            && matches!(
                id.device,
                PCI_DEV_AMD_ROME_HOST | PCI_DEV_AMD_GENOA_HOST | PCI_DEV_AMD_TURIN_HOST
            )
    }

    /// Positive allow-list of verified AMD EPYC server GPP PCIe root ports
    /// (`1022:1483` Rome/Milan, `1022:14ab` Genoa, `1022:153d` Turin).
    pub const fn is_amd_epyc_server_root_port(id: PciId) -> bool {
        id.vendor == PCI_VENDOR_AMD
            && matches!(
                id.device,
                PCI_DEV_AMD_ROME_ROOT_PORT
                    | PCI_DEV_AMD_GENOA_ROOT_PORT
                    | PCI_DEV_AMD_TURIN_ROOT_PORT
            )
    }

    /// The host-bridge policy once P2P is opted in: `Auto` policy, `force_p2p=0x11`,
    /// `dyn_bar1_p2p=1`, `force_unsafe_p2p=0`. The module default `force_p2p=0`
    /// (`rmapi::client::FORCE_P2P_DEFAULT`) denies before any topology check.
    pub const fn safe_default() -> Self {
        Self::new(Ga100P2pPolicyMode::Auto, FORCE_P2P_BAR1_RW, true, false)
    }

    /// Returns true if `id` is a known-broken consumer Intel desktop CPU PCIe root port.
    pub const fn is_blocked_consumer_intel_root_port(id: PciId) -> bool {
        id.vendor == PCI_VENDOR_INTEL
            && matches!(
                id.device,
                PCI_DEV_INTEL_RPL_PEG10
                    | PCI_DEV_INTEL_RPL_PEG60
                    | PCI_DEV_INTEL_RPL_PEG11
                    | PCI_DEV_INTEL_ADL_PEG10
                    | PCI_DEV_INTEL_ADL_PEG60
                    | PCI_DEV_INTEL_ADL_PEG11
            )
    }

    /// Returns true if `id` belongs to the Intel Raptor Lake / Alder Lake consumer host bridge family.
    pub const fn is_blocked_consumer_intel_host_bridge(id: PciId) -> bool {
        if id.vendor != PCI_VENDOR_INTEL {
            return false;
        }
        (id.device >= PCI_DEV_INTEL_RPL_HOST_MIN && id.device <= PCI_DEV_INTEL_RPL_HOST_MAX)
            || matches!(
                id.device,
                PCI_DEV_INTEL_RPL_S_HOST_14TH
                    | PCI_DEV_INTEL_ADL_HOST_S8
                    | PCI_DEV_INTEL_ADL_HOST_S6
                    | PCI_DEV_INTEL_ADL_HOST_HX
            )
    }

    /// Returns the first blocked consumer Intel root port among the GPU pair, if any.
    pub const fn find_blocked_root_port(topo: &P2pTopologyInfo) -> Option<PciId> {
        if let Some(rp) = topo.gpu_a_root_port {
            if Self::is_blocked_consumer_intel_root_port(rp) {
                return Some(rp);
            }
        }
        if let Some(rp) = topo.gpu_b_root_port {
            if Self::is_blocked_consumer_intel_root_port(rp) {
                return Some(rp);
            }
        }
        None
    }

    /// Returns true for whitelisted AMD EPYC / Ryzen (`0x1022`) root complexes.
    pub const fn is_whitelisted_amd_epyc(topo: &P2pTopologyInfo) -> bool {
        if Self::find_blocked_root_port(topo).is_some()
            || Self::is_blocked_consumer_intel_host_bridge(topo.host_bridge)
        {
            return false;
        }
        if topo.host_bridge.vendor == PCI_VENDOR_AMD {
            return true;
        }
        match (topo.gpu_a_root_port, topo.gpu_b_root_port) {
            (Some(a), Some(b)) => a.vendor == PCI_VENDOR_AMD && b.vendor == PCI_VENDOR_AMD,
            (Some(a), None) => a.vendor == PCI_VENDOR_AMD,
            (None, Some(b)) => b.vendor == PCI_VENDOR_AMD,
            (None, None) => false,
        }
    }

    /// Convenience evaluator for single-GPU GSP boot (`SET_REGISTRY` `RMDynBar1P2PEnable`).
    pub const fn evaluate_single_gpu(
        &self,
        host_bridge: PciId,
        root_port: Option<PciId>,
        acs_redirect_enabled: bool,
        iommu_mode: IommuMode,
    ) -> P2pDecision {
        let topo = P2pTopologyInfo {
            host_bridge,
            gpu_a_root_port: root_port,
            acs_redirect_enabled,
            iommu_mode,
            ..P2pTopologyInfo::EMPTY
        };
        self.evaluate(&topo)
    }

    /// Evaluates whether PCIe BAR1 P2P and `RMDynBar1P2PEnable` may be enabled for `topo`.
    pub const fn evaluate(&self, topo: &P2pTopologyInfo) -> P2pDecision {
        if matches!(self.policy_mode, Ga100P2pPolicyMode::ForceOff) {
            return P2pDecision::Deny {
                reason: P2pDenyReason::DisabledByPolicy,
            };
        }
        // Explicit opt-in GA100 static BAR1 P2P: strict positive allow-list on bare-metal AMD
        // EPYC server host bridge (`1022:1480`/`14a4`/`153a`) AND AMD EPYC server GPP root ports
        // (`1022:1483`/`14ab`/`153d`), with non-translating IOMMU (`Disabled` or `Passthrough`).
        // ACS redirect relaxation is scoped exclusively to allow-listed EPYC root ports and
        // refuses any non-allow-listed root port, non-root switch ACS redirect, strict DMA-domain
        // IOMMU, consumer Intel host/root port, or VM hypervisor.
        if self.ga100_bar1_p2p {
            if let Some(root_port) = Self::find_blocked_root_port(topo) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelRootPort { root_port },
                };
            }
            if Self::is_blocked_consumer_intel_host_bridge(topo.host_bridge) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelHostBridge {
                        host_bridge: topo.host_bridge,
                    },
                };
            }
            if matches!(topo.iommu_mode, IommuMode::StrictTranslating) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::IommuStrictTranslating,
                };
            }
            if topo.non_root_acs_redirect {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::AcsRedirectEnabled,
                };
            }
            // N4: require BOTH no hypervisor CPUID bit AND HV_TYPE_UNKNOWN so an unknown
            // hypervisor signature never counts as bare metal (leaving HV_TYPE_UNKNOWN=4 intact for GSP).
            let epyc_host_bare_metal = Self::is_amd_epyc_server_host(topo.host_bridge)
                && !topo.hypervisor_present
                && topo.hypervisor_type == HV_TYPE_UNKNOWN;
            let root_a_ok = match topo.gpu_a_root_port {
                Some(rp) => Self::is_amd_epyc_server_root_port(rp),
                None => false,
            };
            let root_b_ok = match topo.gpu_b_root_port {
                Some(rp) => Self::is_amd_epyc_server_root_port(rp),
                None => true,
            };
            if epyc_host_bare_metal && root_a_ok && root_b_ok {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics: false,
                    // CPU-local static BAR1 P2P needs zero GSP-RM registry keys (R4).
                    allow_dyn_bar1_p2p: false,
                    explicitly_overridden: false,
                    reason: P2pAllowReason::AmdEpycStaticBar1,
                };
            }
            if topo.acs_redirect_enabled {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::AcsRedirectEnabled,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::UnverifiedHostBridge {
                    host_bridge: topo.host_bridge,
                },
            };
        }

        // Strict opt-in Blackwell2 Static BAR1 P2P path (`gb202_bar1_p2p=1`, independent of
        // legacy `force_p2p`, while `ga100_p2p_policy=ForceOff` still overrides above):
        // hard-blocks Raptor Lake / Alder Lake, requires static_bar1_ready, and admits ONLY
        // reviewed VMware/AMD Zen passthrough or bare-metal AMD EPYC.
        if self.gb202_bar1_p2p {
            if let Some(root_port) = Self::find_blocked_root_port(topo) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelRootPort { root_port },
                };
            }
            if Self::is_blocked_consumer_intel_host_bridge(topo.host_bridge) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelHostBridge {
                        host_bridge: topo.host_bridge,
                    },
                };
            }
            if topo.acs_redirect_enabled || topo.non_root_acs_redirect {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::AcsRedirectEnabled,
                };
            }
            if matches!(topo.iommu_mode, IommuMode::StrictTranslating) {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::IommuStrictTranslating,
                };
            }
            if !topo.static_bar1_ready {
                return P2pDecision::Deny {
                    reason: P2pDenyReason::StaticBar1NotReady,
                };
            }
            if Self::is_vmware_amd_passthrough_bar1(topo) {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics: false,
                    allow_dyn_bar1_p2p: false,
                    explicitly_overridden: false,
                    reason: P2pAllowReason::VmwareAmdPassthroughBar1,
                };
            }
            if Self::is_whitelisted_amd_epyc(topo)
                && !topo.hypervisor_present
                && topo.hypervisor_type == HV_TYPE_UNKNOWN
            {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics: false,
                    allow_dyn_bar1_p2p: false,
                    explicitly_overridden: false,
                    reason: P2pAllowReason::AmdEpycStaticBar1,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::UnverifiedHostBridge {
                    host_bridge: topo.host_bridge,
                },
            };
        }

        if self.force_p2p == FORCE_P2P_DISABLED {
            return P2pDecision::Deny {
                reason: P2pDenyReason::DisabledByParam,
            };
        }

        let explicit_override =
            self.force_unsafe_p2p || (self.force_p2p & FORCE_P2P_UNSAFE_OVERRIDE_BIT) != 0;
        let allow_atomics = (self.force_p2p & FORCE_P2P_ATOMICS_BIT) != 0;
        let allow_dyn_bar1_p2p = self.dyn_bar1_p2p_param;
        let non_translating_iommu = !matches!(topo.iommu_mode, IommuMode::StrictTranslating);

        // Under Auto/UnsafeForceAll, switch-local P2P with ACS off and non-translating IOMMU
        // loops TLPs inside the PCIe switch without entering the CPU root complex.
        if !matches!(self.policy_mode, Ga100P2pPolicyMode::AllowAmdEpyc)
            && topo.common_pcie_switch
            && !topo.acs_redirect_enabled
            && non_translating_iommu
        {
            return P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics,
                allow_dyn_bar1_p2p,
                explicitly_overridden: false,
                reason: P2pAllowReason::CommonPcieSwitch,
            };
        }

        // Hard safety block for consumer Intel Raptor Lake / Alder Lake root ports and host bridges.
        if let Some(root_port) = Self::find_blocked_root_port(topo) {
            if explicit_override {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics,
                    allow_dyn_bar1_p2p,
                    explicitly_overridden: true,
                    reason: P2pAllowReason::ExplicitUnsafeOverride,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::ConsumerIntelRootPort { root_port },
            };
        }
        if Self::is_blocked_consumer_intel_host_bridge(topo.host_bridge) {
            if explicit_override {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics,
                    allow_dyn_bar1_p2p,
                    explicitly_overridden: true,
                    reason: P2pAllowReason::ExplicitUnsafeOverride,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::ConsumerIntelHostBridge {
                    host_bridge: topo.host_bridge,
                },
            };
        }

        if topo.acs_redirect_enabled {
            if explicit_override {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics,
                    allow_dyn_bar1_p2p,
                    explicitly_overridden: true,
                    reason: P2pAllowReason::ExplicitUnsafeOverride,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::AcsRedirectEnabled,
            };
        }

        if !non_translating_iommu {
            if explicit_override {
                return P2pDecision::Allow {
                    allow_bar1_p2p: true,
                    allow_atomics,
                    allow_dyn_bar1_p2p,
                    explicitly_overridden: true,
                    reason: P2pAllowReason::ExplicitUnsafeOverride,
                };
            }
            return P2pDecision::Deny {
                reason: P2pDenyReason::IommuStrictTranslating,
            };
        }

        if Self::is_whitelisted_amd_epyc(topo) {
            return P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics,
                allow_dyn_bar1_p2p,
                explicitly_overridden: false,
                reason: P2pAllowReason::AmdEpycRootComplex,
            };
        }

        if matches!(self.policy_mode, Ga100P2pPolicyMode::UnsafeForceAll) {
            return P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics,
                allow_dyn_bar1_p2p,
                explicitly_overridden: explicit_override,
                reason: if explicit_override {
                    P2pAllowReason::ExplicitUnsafeOverride
                } else {
                    P2pAllowReason::PolicyForceAll
                },
            };
        }

        if explicit_override {
            P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics,
                allow_dyn_bar1_p2p,
                explicitly_overridden: true,
                reason: P2pAllowReason::ExplicitUnsafeOverride,
            }
        } else {
            P2pDecision::Deny {
                reason: P2pDenyReason::UnverifiedHostBridge {
                    host_bridge: topo.host_bridge,
                },
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_ELF_580_BYTES: u64 = 30_469_792; // 580.178.04 gsp_tu10x.bin .fwimage
    const SAMPLE_BOOT_BIN_BYTES: u64 = 4096; // GA100 GSP_RM_BOOT.image.len()

    fn sample_wpr_inputs(mmu_lock_lo: Option<u64>) -> Ga100Wpr2LayoutInputs {
        Ga100Wpr2LayoutInputs {
            elf_bytes: SAMPLE_ELF_580_BYTES,
            bootloader_bytes: SAMPLE_BOOT_BIN_BYTES,
            mmu_lock_lo,
            wpr_end_margin: 0,
            heap_override_mb: 0,
        }
    }

    /// Pure-Rust simulated GA100 BAR0 MMIO device for deterministic HBM PLL state-machine tests.
    struct MockGa100Mmio {
        boot0: u32,
        bcast_plm: u32,
        fbpa_active_mask: u32,
        fbpa_plm: [u32; GA100_FBPA_CHANNEL_COUNT],
        fbpa_cfg: [u32; GA100_FBPA_CHANNEL_COUNT],
        fbpa_coeff: [u32; GA100_FBPA_CHANNEL_COUNT],
        fence_writes: u32,
        mc_writes: u32,
        close_plm_after_write: bool,
        fail_lock_channel: Option<usize>,
        corrupt_readback_channel: Option<usize>,
        drop_link_on_lock_poll: bool,
        forbidden_read_attempted: bool,
        fuse_feature_readout: u32,
        ddll_cal: u32,
        ddll_st0: u32,
        ddll_st1: u32,
        ddll_cal_reads: u32,
        ddll_drop_after_reads: Option<u32>,
        ddll_st0_reads: u32,
        ddll_st1_reads: u32,
        ddll_writes: u32,
        ddll_write_log: [u32; 8],
        delay_calls: u32,
        total_delay_us: u64,
    }

    impl MockGa100Mmio {
        fn new(active_mask: u32, initial_ndiv: u8, plm_open: bool) -> Self {
            let plm = if plm_open { 0xffff_ffdf } else { 0xffff_ffcf };
            let mut s = Self {
                boot0: 0x1700_00a1,
                bcast_plm: plm,
                fbpa_active_mask: active_mask,
                fbpa_plm: [0xbadf_2010; GA100_FBPA_CHANNEL_COUNT],
                fbpa_cfg: [0xbadf_2010; GA100_FBPA_CHANNEL_COUNT],
                fbpa_coeff: [0xbadf_2010; GA100_FBPA_CHANNEL_COUNT],
                fence_writes: 0,
                mc_writes: 0,
                close_plm_after_write: false,
                fail_lock_channel: None,
                corrupt_readback_channel: None,
                drop_link_on_lock_poll: false,
                forbidden_read_attempted: false,
                fuse_feature_readout: 0xec8e_f233, // bit 16 clear by default (ECC off)
                ddll_cal: 0x0000_0001,
                ddll_st0: 0x0012_3456,
                ddll_st1: 0x0078_9abc,
                ddll_cal_reads: 0,
                ddll_drop_after_reads: None,
                ddll_st0_reads: 0,
                ddll_st1_reads: 0,
                ddll_writes: 0,
                ddll_write_log: [0; 8],
                delay_calls: 0,
                total_delay_us: 0,
            };
            let stock = Ga100HbmCoeff::stock_ga100(initial_ndiv).0;
            for ch in 0..GA100_FBPA_CHANNEL_COUNT {
                if (active_mask & (1u32 << ch)) != 0 {
                    s.fbpa_plm[ch] = plm;
                    s.fbpa_cfg[ch] = GA100_PLL_CFG_LOCK_BIT;
                    s.fbpa_coeff[ch] = stock;
                }
            }
            s
        }

        fn decode_fbpa_channel(reg: u32) -> Option<(usize, u32)> {
            if reg >= GA100_FBPA_BASE
                && reg < GA100_FBPA_BASE + (GA100_FBPA_CHANNEL_COUNT as u32) * GA100_FBPA_STRIDE
            {
                let delta = reg - GA100_FBPA_BASE;
                let ch = (delta / GA100_FBPA_STRIDE) as usize;
                let off = delta % GA100_FBPA_STRIDE;
                return Some((ch, off));
            }
            None
        }
    }

    impl MmioOps for MockGa100Mmio {
        fn read32(&mut self, reg: u32) -> Result<u32, i32> {
            if is_forbidden_read_reg(reg) {
                self.forbidden_read_attempted = true;
                return Err(EPERM);
            }
            if reg == NV_PMC_BOOT_0 {
                return Ok(self.boot0);
            }
            if reg == GA100_FBPA_BCAST_PLM0 {
                return Ok(self.bcast_plm);
            }
            if reg == GA100_FUSE_FEATURE_READOUT {
                return Ok(self.fuse_feature_readout);
            }
            if reg == GA100_FBPA_BCAST_DDLL_CAL {
                self.ddll_cal_reads += 1;
                if let Some(after) = self.ddll_drop_after_reads {
                    if self.ddll_cal_reads > after {
                        return Ok(u32::MAX);
                    }
                }
                return Ok(self.ddll_cal);
            }
            if reg == GA100_FBPA_BCAST_DDLL_ST0 {
                self.ddll_st0_reads += 1;
                return Ok(self.ddll_st0);
            }
            if reg == GA100_FBPA_BCAST_DDLL_ST1 {
                self.ddll_st1_reads += 1;
                return Ok(self.ddll_st1);
            }
            if let Some((ch, off)) = Self::decode_fbpa_channel(reg) {
                return match off {
                    GA100_FBPA_PLM_OFFSET => Ok(self.fbpa_plm[ch]),
                    GA100_FBPA_CFG_OFFSET => {
                        if self.drop_link_on_lock_poll {
                            return Ok(u32::MAX);
                        }
                        if self.fail_lock_channel == Some(ch) {
                            return Ok(0);
                        }
                        Ok(self.fbpa_cfg[ch])
                    }
                    GA100_FBPA_COEFF_OFFSET => {
                        if self.corrupt_readback_channel == Some(ch) {
                            return Ok(self.fbpa_coeff[ch] ^ 0x0000_0100);
                        }
                        Ok(self.fbpa_coeff[ch])
                    }
                    _ => Ok(0xbadf_2010),
                };
            }
            Ok(0xbadf_2010)
        }

        fn write32(&mut self, reg: u32, value: u32) -> Result<(), i32> {
            if reg == GA100_PRI_FENCE {
                self.fence_writes += 1;
                return Ok(());
            }
            if reg == GA100_FBPA_BCAST_DDLL_CAL {
                if (self.ddll_writes as usize) < self.ddll_write_log.len() {
                    self.ddll_write_log[self.ddll_writes as usize] = value;
                }
                self.ddll_writes += 1;
                self.ddll_cal = value;
                return Ok(());
            }
            if reg == GA100_FBPA_MC_COEFF {
                self.mc_writes += 1;
                if is_plm_host_writable(self.bcast_plm) {
                    for ch in 0..GA100_FBPA_CHANNEL_COUNT {
                        if (self.fbpa_active_mask & (1u32 << ch)) != 0 {
                            self.fbpa_coeff[ch] = value;
                        }
                    }
                }
                if self.close_plm_after_write {
                    self.bcast_plm = 0xffff_ffcf;
                }
                return Ok(());
            }
            if let Some((ch, off)) = Self::decode_fbpa_channel(reg) {
                if off == GA100_FBPA_COEFF_OFFSET && is_plm_host_writable(self.fbpa_plm[ch]) {
                    self.fbpa_coeff[ch] = value;
                    if self.close_plm_after_write {
                        self.bcast_plm = 0xffff_ffcf;
                    }
                }
                return Ok(());
            }
            Ok(())
        }

        fn delay_us(&mut self, us: u32) {
            self.delay_calls += 1;
            self.total_delay_us = self.total_delay_us.saturating_add(u64::from(us));
        }
    }

    // ------------------------------------------------------------------------
    // Feature A Tests: 8/10/12/40/48/80 GiB Geometry, MMU_LOCK, WPR2, Late-PMA
    // ------------------------------------------------------------------------

    #[test]
    fn feature_a_decodes_8_10_12_40_48_80_gib_without_truncation() {
        let cases = [
            (LMR_GA100_8G, 8 * GIB, Ga100CapacityTier::Fb8GiB, false, 105 * MIB),
            (LMR_GA100_8G_GIB, 8 * GIB, Ga100CapacityTier::Fb8GiB, false, 105 * MIB),
            (LMR_GA100_10G, 10 * GIB, Ga100CapacityTier::Fb10GiB, false, 105 * MIB),
            (LMR_GA100_10G_GIB, 10 * GIB, Ga100CapacityTier::Fb10GiB, false, 105 * MIB),
            (LMR_GA100_12G, 12 * GIB, Ga100CapacityTier::Fb12GiB, false, 106 * MIB),
            (LMR_GA100_40G, 40 * GIB, Ga100CapacityTier::Fb40GiB, false, 108 * MIB),
            (LMR_GA100_48G, 48 * GIB, Ga100CapacityTier::Fb48GiB, false, 109 * MIB),
            (LMR_GA100_80G_EXT, 80 * GIB, Ga100CapacityTier::Fb80GiB, true, 112 * MIB),
            (LMR_GA100_80G_NORM, 80 * GIB, Ga100CapacityTier::Fb80GiB, false, 112 * MIB),
        ];
        for (lmr, expected_bytes, expected_tier, wide, expected_heap) in cases {
            let g = Ga100MemoryGeometry::from_local_memory_range(lmr).unwrap();
            assert_eq!(g.raw_fb_bytes, expected_bytes);
            assert_eq!(g.usable_fb_bytes, expected_bytes);
            assert!(!g.ecc_mode_inline);
            assert_eq!(g.capacity_tier, expected_tier);
            assert_eq!(g.requires_wide_mag_decode, wide);
            assert_eq!(g.fw_heap_size_bytes(0), expected_heap);
        }

        // 80 GiB `0x50a` normalizes cleanly to 6-bit GP102 `0x28b` and demonstrates old 6-bit bug.
        let g80 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_80G_EXT).unwrap();
        assert_eq!(g80.normalize_lmr_for_gp102(), Some(LMR_GA100_80G_NORM));
        let truncated =
            Ga100MemoryGeometry::from_local_memory_range_gp102(LMR_GA100_80G_EXT).unwrap();
        assert_eq!(truncated.usable_fb_bytes, 16 * GIB);
    }

    #[test]
    fn feature_a_ecc_bit30_and_invalid_lmr_guards() {
        let cases = [
            (LMR_GA100_8G | LMR_ECC_MODE_BIT, 7_680 * MIB),
            (LMR_GA100_10G | LMR_ECC_MODE_BIT, 9_600 * MIB),
            (LMR_GA100_40G | LMR_ECC_MODE_BIT, 38_400 * MIB),
            (LMR_GA100_48G | LMR_ECC_MODE_BIT, 46_080 * MIB),
            (LMR_GA100_80G_EXT | LMR_ECC_MODE_BIT, 76_800 * MIB),
        ];
        for (lmr, expected_usable) in cases {
            let g = Ga100MemoryGeometry::from_local_memory_range(lmr).unwrap();
            assert!(g.ecc_mode_inline);
            assert_eq!(g.usable_fb_bytes, expected_usable);
        }
        assert_eq!(
            Ga100MemoryGeometry::from_local_memory_range(0),
            Err(MemoryGeometryError::InvalidRegisterValue)
        );
        assert_eq!(
            Ga100MemoryGeometry::from_local_memory_range(u32::MAX),
            Err(MemoryGeometryError::InvalidRegisterValue)
        );
        assert_eq!(
            Ga100MemoryGeometry::from_local_memory_range(0xbadf_2010),
            Err(MemoryGeometryError::InvalidRegisterValue)
        );
        assert_eq!(
            Ga100MemoryGeometry::from_local_memory_range(0x0000_000a),
            Err(MemoryGeometryError::InvalidRangeEncoding)
        );
    }

    #[test]
    fn feature_a_mmu_lock_zero_guard_and_wpr2_bounds_for_48g_and_80g() {
        // Zero-check guard: (0, 0) must return Ok(None), never Some((0, 0)).
        assert_eq!(
            Ga100MmuLock::from_raw_regs(0x0000_0001, 0, 0, 48 * GIB),
            Ok(None)
        );
        // Stock disabled pattern (hi < lo) also returns Ok(None).
        assert_eq!(
            Ga100MmuLock::from_raw_regs(0x0000_0001, 0x0010_0000, 0x0000_0000, 48 * GIB),
            Ok(None)
        );
        // Live GA100 out-of-FLR open PLM (`0xffff_ffff`) with disabled LO > HI -> Ok(None).
        assert_eq!(
            Ga100MmuLock::from_raw_regs(0xffff_ffff, 0x1fff_fff0, 0x0000_0000, 48 * GIB),
            Ok(None)
        );
        // Dead PCIe link (all 0xffff_ffff) -> Err(InvalidRegisterValue).
        assert_eq!(
            Ga100MmuLock::from_raw_regs(0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 48 * GIB),
            Err(MemoryGeometryError::InvalidRegisterValue)
        );
        // PLM bit 0 clear -> MmuLockReadDenied (-EPERM).
        assert_eq!(
            Ga100MmuLock::from_raw_regs(0x0000_0000, 0, 0, 48 * GIB),
            Err(MemoryGeometryError::MmuLockReadDenied)
        );
        // Valid 16 MiB top-of-FB lock on 48 GiB card.
        let lock_lo = 48 * GIB - 16 * MIB;
        let lock_hi = 48 * GIB;
        let raw_lo = ((lock_lo >> 12) << 4) as u32;
        let raw_hi = ((lock_hi >> 12) << 4) as u32;
        let lock = Ga100MmuLock::from_raw_regs(1, raw_lo, raw_hi, 48 * GIB)
            .unwrap()
            .unwrap();
        assert_eq!(lock.lo, lock_lo);
        assert_eq!(lock.size_bytes, 16 * MIB);
        assert_eq!(
            Ga100MemoryGeometry::bottom_unprotected_bytes(Some(lock)),
            GA100_BOTTOM_UNPROTECTED_MIN_BYTES
        );

        // Exact 48 GiB and 80 GiB (`0x50a`) WPR2 layout invariants.
        let g48 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_48G).unwrap();
        let w48 = g48.compute_wpr2_bounds(&sample_wpr_inputs(None)).unwrap();
        assert!(w48.invariants_hold());
        assert_eq!(w48.gsp_fw_rsvd_start, 0x000b_f720_0000);
        assert_eq!(w48.gsp_fw_wpr_start, 0x000b_f730_0000);
        assert_eq!(w48.gsp_fw_wpr_end, 0x000b_fff0_0000);

        let g80 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_80G_EXT).unwrap();
        let w80 = g80.compute_wpr2_bounds(&sample_wpr_inputs(None)).unwrap();
        assert!(w80.invariants_hold());
        assert_eq!(w80.gsp_fw_rsvd_start, 0x0013_f6f0_0000);
        assert_eq!(w80.gsp_fw_wpr_start, 0x0013_f700_0000);
        assert_eq!(w80.gsp_fw_wpr_end, 0x0013_fff0_0000);
        let (reg_lo, reg_hi) = w80.expected_wpr2_regs();
        assert_eq!(reg_lo, 0x13f7_0000);
        assert_eq!(reg_hi, 0x13ff_ee00);

        // Verify 8 GiB, 10 GiB, 12 GiB, 40 GiB WPR2 invariants also hold cleanly.
        for lmr in [LMR_GA100_8G, LMR_GA100_10G, LMR_GA100_12G, LMR_GA100_40G] {
            let g = Ga100MemoryGeometry::from_local_memory_range(lmr).unwrap();
            let w = g.compute_wpr2_bounds(&sample_wpr_inputs(None)).unwrap();
            assert!(w.invariants_hold());
            assert_eq!(w.fb_size, g.usable_fb_bytes);
            assert!(w.usable_client_vram_bytes > 7 * GIB);
        }
    }

    #[test]
    fn feature_a_late_pma_extended_fb_reconciliation_isolates_wpr2() {
        let boot12 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_12G).unwrap();
        let wpr12 = boot12
            .compute_wpr2_bounds(&sample_wpr_inputs(None))
            .unwrap();
        let ext48 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_48G).unwrap();

        // Without opt-in, late-PMA does not expand and flags expansion_pending_opt_in.
        let held = Ga100ExtendedFbPlan::reconcile(&boot12, &wpr12, &ext48, None, 64 * GIB, false)
            .unwrap();
        assert!(held.invariants_hold());
        assert!(held.expansion_pending_opt_in);
        assert_eq!(held.extended_late_pma_pool, None);
        assert_eq!(held.effective_usable_fb_bytes, 12 * GIB);
        assert_eq!(held.clamped_bar1_window_bytes, 12 * GIB);

        // With opt-in, late-PMA adds [12 GiB, 48 GiB) while keeping boot WPR2 island isolated.
        let expanded =
            Ga100ExtendedFbPlan::reconcile(&boot12, &wpr12, &ext48, None, 64 * GIB, true).unwrap();
        assert!(expanded.invariants_hold());
        assert!(!expanded.expansion_pending_opt_in);
        assert_eq!(expanded.effective_usable_fb_bytes, 48 * GIB);
        assert_eq!(expanded.protected_wpr2_island.base, wpr12.gsp_fw_rsvd_start);
        assert_eq!(expanded.protected_wpr2_island.end_exclusive, 12 * GIB);
        let ext_pool = expanded.extended_late_pma_pool.unwrap();
        assert_eq!(ext_pool.base, 12 * GIB);
        assert_eq!(ext_pool.end_exclusive, 48 * GIB);
        assert!(!ext_pool.overlaps(&expanded.protected_wpr2_island));
        assert_eq!(
            expanded.total_pma_allocatable_bytes,
            wpr12.gsp_fw_rsvd_start + 36 * GIB
        );
        assert_eq!(expanded.recommended_bar1_bytes, 64 * GIB);
        assert_eq!(expanded.clamped_bar1_window_bytes, 48 * GIB);

        // Extended FB smaller than boot floor is rejected cleanly.
        let boot40 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_40G).unwrap();
        let wpr40 = boot40
            .compute_wpr2_bounds(&sample_wpr_inputs(None))
            .unwrap();
        assert_eq!(
            Ga100ExtendedFbPlan::reconcile(&boot40, &wpr40, &boot12, None, 64 * GIB, true),
            Err(MemoryGeometryError::ExtendedFbShrinkRejected)
        );

        // Same-size boot (80 GiB pre-boot) produces a single contiguous pool + 128 GiB rec BAR1.
        let boot80 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_80G_EXT).unwrap();
        let wpr80 = boot80
            .compute_wpr2_bounds(&sample_wpr_inputs(None))
            .unwrap();
        let same80 =
            Ga100ExtendedFbPlan::reconcile(&boot80, &wpr80, &boot80, None, 64 * GIB, true).unwrap();
        assert!(same80.invariants_hold());
        assert_eq!(same80.extended_late_pma_pool, None);
        assert_eq!(same80.recommended_bar1_bytes, 128 * GIB);
        assert_eq!(same80.clamped_bar1_window_bytes, 64 * GIB);
    }

    // ------------------------------------------------------------------------
    // Feature B Tests: GA100 HBM2 PLL Bounds, Register Sequence, Runtime & Rollback
    // ------------------------------------------------------------------------

    #[test]
    fn feature_b_ndiv_bounds_and_sysfs_parser_enforce_einval() {
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(0), Ok(None));
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(36), Ok(Some(36)));
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(45), Ok(Some(45)));
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(55), Ok(Some(55)));
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(56), Ok(Some(56)));
        assert_eq!(Ga100HbmPllPlan::validate_ndiv(57), Ok(Some(57)));
        assert_eq!(
            Ga100HbmPllPlan::validate_ndiv_with_ceiling(68, true, true, GA100_HBM2E_NDIV_MAX),
            Ok(Some(68))
        );
        assert!(matches!(
            Ga100HbmPllPlan::validate_ndiv_with_ceiling(69, true, true, GA100_HBM2E_NDIV_MAX),
            Err(HbmPllError::NdivOutOfRange { requested: 69 })
        ));
        assert!(matches!(
            Ga100HbmPllPlan::validate_ndiv_with_ceiling(68, true, false, GA100_HBM2E_NDIV_MAX),
            Err(HbmPllError::NdivRequiresEcc { requested: 68 })
        ));

        for bad in [1u32, 35, 58, 60, 100, u32::MAX] {
            let err = Ga100HbmPllPlan::validate_ndiv(bad).unwrap_err();
            assert_eq!(err, HbmPllError::NdivOutOfRange { requested: bad });
            assert_eq!(err.to_errno(), EINVAL);
        }

        assert_eq!(Ga100HbmPllPlan::mhz_for_ndiv(36), 972);
        assert_eq!(Ga100HbmPllPlan::mhz_for_ndiv(45), 1215);
        assert_eq!(Ga100HbmPllPlan::mhz_for_ndiv(55), 1485);
        assert_eq!(Ga100HbmPllPlan::mhz_for_ndiv(56), 1512);
        assert_eq!(Ga100HbmPllPlan::mhz_for_ndiv(57), 1539);

        assert_eq!(Ga100HbmPllPlan::parse_sysfs_ndiv(b"0\n"), Ok(0));
        assert_eq!(Ga100HbmPllPlan::parse_sysfs_ndiv(b" 55 \r\n"), Ok(55));
        assert_eq!(Ga100HbmPllPlan::parse_sysfs_ndiv(b"57"), Ok(57));
        assert_eq!(
            Ga100HbmPllPlan::parse_sysfs_ndiv(b"58\n").unwrap_err().to_errno(),
            EINVAL
        );
        assert_eq!(
            Ga100HbmPllPlan::parse_sysfs_ndiv(b"35\n").unwrap_err().to_errno(),
            EINVAL
        );
        assert_eq!(
            Ga100HbmPllPlan::parse_sysfs_ndiv(b"-1\n").unwrap_err().to_errno(),
            EINVAL
        );
        assert_eq!(
            Ga100HbmPllPlan::parse_sysfs_ndiv(b"abc\n").unwrap_err().to_errno(),
            EINVAL
        );
    }

    #[test]
    fn feature_b_multicast_op_sequence_addresses_and_no_forbidden_reads() {
        // 10-FBP (20-channel) card where FBPA0 & FBPA1 are floorswept (bits 2..22 active).
        let active_20 = 0x003f_fffc;
        let stock = Ga100HbmCoeff::stock_ga100(45).0;
        let plan = Ga100HbmPllPlan::build(
            0x1700_00a1,
            0xffff_ffdf,
            stock,
            active_20,
            56,
            Ga100HbmWriteMode::Multicast,
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan.first_active_channel(), 2);
        assert_eq!(plan.active_channel_count(), 20);
        assert_eq!(plan.target_mhz, 1512);
        assert_eq!(plan.op_count(), 1 + 2 + 1 + 1 + 20 + 20 + 1 + 1);

        let mut ops = [MmioOp::Write32 { reg: 0, value: 0 }; GA100_HBM_PLAN_MAX_OPS];
        let n = plan.emit_ops(&mut ops).unwrap();
        assert_eq!(n, plan.op_count());
        assert_eq!(
            ops[0],
            MmioOp::CheckCanary {
                reg: NV_PMC_BOOT_0,
                mask: GA100_BOOT0_ARCH_MASK,
                expected: GA100_BOOT0_ARCH_VALUE
            }
        );
        assert_eq!(
            ops[1],
            MmioOp::VerifyPlmBit {
                reg: GA100_FBPA_BCAST_PLM0,
                required_bit: GA100_PLM_WRITE_LEVEL0_EN
            }
        );
        assert_eq!(
            ops[2],
            MmioOp::VerifyPlmBit {
                reg: fbpa_plm_reg(2).unwrap(),
                required_bit: GA100_PLM_WRITE_LEVEL0_EN
            }
        );
        assert_eq!(
            ops[3],
            MmioOp::Write32 {
                reg: GA100_FBPA_MC_COEFF,
                value: Ga100HbmCoeff::stock_ga100(56).0
            }
        );
        assert_eq!(
            ops[4],
            MmioOp::Write32 {
                reg: GA100_PRI_FENCE,
                value: 0
            }
        );
        // Every emitted op must never read the forbidden multicast PRI range.
        for op in &ops[..n] {
            if op.performs_read() {
                assert!(!is_forbidden_read_reg(op.reg()));
            }
        }
        assert_eq!(
            ops[n - 2],
            MmioOp::VerifyPlmBit {
                reg: GA100_FBPA_BCAST_PLM0,
                required_bit: GA100_PLM_WRITE_LEVEL0_EN
            }
        );
        assert_eq!(
            ops[n - 1],
            MmioOp::CheckCanary {
                reg: NV_PMC_BOOT_0,
                mask: GA100_BOOT0_ARCH_MASK,
                expected: GA100_BOOT0_ARCH_VALUE
            }
        );
    }

    #[test]
    fn feature_b_runtime_controller_load_sysfs_and_teardown_restore() {
        let active_20 = 0x003f_fffc;
        let mut mmio = MockGa100Mmio::new(active_20, 45, true);

        // Module-load init with ga100_hbm_ndiv=55 (1485 MHz).
        let (mut ctrl, init_rep) = Ga100HbmRuntimeController::init_from_hardware(
            &mut mmio,
            55,
            Ga100HbmWriteMode::Multicast,
            16,
        )
        .unwrap();
        let rep = init_rep.unwrap();
        assert_eq!(rep.previous_ndiv, 45);
        assert_eq!(rep.applied_ndiv, 55);
        assert_eq!(rep.applied_mhz, 1485);
        assert_eq!(rep.active_channels, 20);
        assert_eq!(mmio.mc_writes, 1);
        assert_eq!(mmio.fence_writes, 1);
        assert!(!mmio.forbidden_read_attempted);

        // Live sysfs bump to 57 (1539 MHz).
        let rep2 = ctrl.apply_runtime_ndiv(&mut mmio, 57).unwrap().unwrap();
        assert_eq!(rep2.previous_ndiv, 55);
        assert_eq!(rep2.applied_ndiv, 57);
        assert_eq!(rep2.applied_mhz, 1539);
        assert_eq!(ctrl.current_mhz(), 1539);

        // Live sysfs invalid value (58) rejected with -EINVAL without touching hardware.
        let prev_writes = mmio.mc_writes;
        let err = ctrl.apply_runtime_ndiv(&mut mmio, 58).unwrap_err();
        assert_eq!(err.to_errno(), EINVAL);
        assert_eq!(err.rollback, RollbackStatus::NotNeeded);
        assert_eq!(mmio.mc_writes, prev_writes);
        assert_eq!(ctrl.current_ndiv(), 57);

        // Teardown / sysfs write `0` restores original boot NDIV (45 = 1215 MHz).
        let rep_restore = ctrl.restore_boot_default(&mut mmio).unwrap().unwrap();
        assert_eq!(rep_restore.applied_ndiv, 45);
        assert_eq!(rep_restore.applied_mhz, 1215);
        assert_eq!(ctrl.current_ndiv(), 45);
    }

    #[test]
    fn feature_b_plm_block_and_post_write_rollback_paths() {
        // 1. Pre-write closed PLM (`0xffff_ffcf`) aborts before any hardware write.
        let mut closed = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, false);
        let err = Ga100HbmRuntimeController::init_from_hardware(
            &mut closed,
            55,
            Ga100HbmWriteMode::Multicast,
            8,
        )
        .unwrap_err();
        assert_eq!(err.to_errno(), EPERM);
        assert_eq!(err.rollback, RollbackStatus::NotNeeded);
        assert_eq!(closed.mc_writes, 0);

        // 2. Lock timeout triggers automatic rollback back to NDIV=45.
        let mut timeout_hw = MockGa100Mmio::new(0x0000_000f, 45, true);
        let (mut ctrl, _) = Ga100HbmRuntimeController::init_from_hardware(
            &mut timeout_hw,
            0,
            Ga100HbmWriteMode::Multicast,
            4,
        )
        .unwrap();
        timeout_hw.fail_lock_channel = Some(2);
        let err_to = ctrl.apply_runtime_ndiv(&mut timeout_hw, 56).unwrap_err();
        assert!(matches!(err_to.cause, HbmPllError::LockTimeout { .. }));
        assert_eq!(err_to.to_errno(), ETIMEDOUT);
        // Rollback also hits the stuck channel lock, so it reports Failed(LockTimeout)
        // while having written the original NDIV back to hardware.
        assert!(matches!(
            err_to.rollback,
            RollbackStatus::Failed(HbmPllError::LockTimeout { .. })
        ));
        assert_eq!(
            timeout_hw.fbpa_coeff[0],
            Ga100HbmCoeff::stock_ga100(45).0
        );
        assert_eq!(ctrl.current_ndiv(), 45);

        // 3. COEFF readback mismatch on channel 1 triggers clean rollback.
        let mut rb_hw = MockGa100Mmio::new(0x0000_000f, 45, true);
        let (mut ctrl_rb, _) = Ga100HbmRuntimeController::init_from_hardware(
            &mut rb_hw,
            0,
            Ga100HbmWriteMode::PerChannelUnicast,
            4,
        )
        .unwrap();
        rb_hw.corrupt_readback_channel = Some(1);
        let err_rb = ctrl_rb.apply_runtime_ndiv(&mut rb_hw, 55).unwrap_err();
        assert!(matches!(
            err_rb.cause,
            HbmPllError::ReadbackMismatch { .. }
        ));
        assert_eq!(rb_hw.fbpa_coeff[0], Ga100HbmCoeff::stock_ga100(45).0);
        assert_eq!(ctrl_rb.current_ndiv(), 45);

        // 4. Post-write PLM slam-shut detected at post-PLM verify and reported cleanly.
        let mut plm_shut = MockGa100Mmio::new(0x0000_0003, 45, true);
        let (mut ctrl_plm, _) = Ga100HbmRuntimeController::init_from_hardware(
            &mut plm_shut,
            0,
            Ga100HbmWriteMode::Multicast,
            4,
        )
        .unwrap();
        plm_shut.close_plm_after_write = true;
        let err_plm = ctrl_plm.apply_runtime_ndiv(&mut plm_shut, 55).unwrap_err();
        assert!(matches!(
            err_plm.cause,
            HbmPllError::PlmWriteBlocked {
                reg: GA100_FBPA_BCAST_PLM0,
                plm: 0xffff_ffcf
            }
        ));
        assert!(matches!(
            err_plm.rollback,
            RollbackStatus::Failed(HbmPllError::PlmWriteBlocked { .. })
        ));

        // 5. Link drop (`0xffff_ffff`) during lock poll must NOT look like PLL_LOCK=1.
        let mut link_drop = MockGa100Mmio::new(0x0000_0003, 45, true);
        let (mut ctrl_ld, _) = Ga100HbmRuntimeController::init_from_hardware(
            &mut link_drop,
            0,
            Ga100HbmWriteMode::Multicast,
            4,
        )
        .unwrap();
        link_drop.drop_link_on_lock_poll = true;
        let err_ld = ctrl_ld.apply_runtime_ndiv(&mut link_drop, 55).unwrap_err();
        assert!(matches!(
            err_ld.cause,
            HbmPllError::BusError {
                observed: u32::MAX,
                ..
            }
        ));
        assert_eq!(err_ld.to_errno(), EIO);

        // 6. Direct forbidden-read guard blocks any read into 0x0098_8000..0x0098_c000.
        let mut guard_hw = MockGa100Mmio::new(0x0000_0003, 45, true);
        let bad_op = MmioOp::VerifyEqual {
            reg: GA100_FBPA_MC_COEFF,
            expected: 0,
        };
        assert_eq!(
            Ga100HbmPllPlan::execute_one_op(bad_op, &mut guard_hw, None),
            Err(HbmPllError::ForbiddenReadRegister {
                reg: GA100_FBPA_MC_COEFF
            })
        );
        assert!(!guard_hw.forbidden_read_attempted);
    }

    #[test]
    fn feature_b_unicast_mode_executes_and_rolls_back_cleanly() {
        // 8-channel partial mask skipping channels 0 and 1 (floorswept FBP0).
        let mask = 0x0000_03fc;
        let mut mmio = MockGa100Mmio::new(mask, 45, true);
        let (mut ctrl, init_rep) = Ga100HbmRuntimeController::init_from_hardware(
            &mut mmio,
            56,
            Ga100HbmWriteMode::PerChannelUnicast,
            8,
        )
        .unwrap();
        let rep = init_rep.unwrap();
        assert_eq!(rep.active_channels, 8);
        assert_eq!(rep.applied_ndiv, 56);
        assert_eq!(rep.applied_mhz, 1512);
        assert_eq!(mmio.mc_writes, 0);
        assert_eq!(mmio.fence_writes, 1);
        for ch in 2..10 {
            assert_eq!(mmio.fbpa_coeff[ch], Ga100HbmCoeff::stock_ga100(56).0);
        }
        // Floorswept channels 0..2 remained untouched.
        assert_eq!(mmio.fbpa_coeff[0], 0xbadf_2010);
        assert_eq!(mmio.fbpa_coeff[1], 0xbadf_2010);
        // Clean rollback via sysfs write `0`.
        let rb = ctrl.apply_runtime_ndiv(&mut mmio, 0).unwrap().unwrap();
        assert_eq!(rb.applied_ndiv, 45);
        for ch in 2..10 {
            assert_eq!(mmio.fbpa_coeff[ch], Ga100HbmCoeff::stock_ga100(45).0);
        }
    }

    #[test]
    fn feature_b_ddll_default_identity_recal_skip_abort_and_no_ddll_cap() {
        // 1. Default ga100_hbm_ndiv == 0: ZERO reads or writes to 0x009a_11dc / ST0 / ST1,
        //    both during init and teardown restore.
        let mut mmio_def = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        let (mut ctrl_def, rep_def) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
            &mut mmio_def,
            0,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
        )
        .unwrap();
        assert!(rep_def.is_none());
        assert_eq!(ctrl_def.restore_boot_default(&mut mmio_def).unwrap(), None);
        assert_eq!(mmio_def.mc_writes, 0);
        assert_eq!(mmio_def.ddll_cal_reads, 0);
        assert_eq!(mmio_def.ddll_writes, 0);
        assert_eq!(mmio_def.ddll_st0_reads, 0);
        assert_eq!(mmio_def.ddll_st1_reads, 0);

        // 2. NDIV 45 -> 56 with ga100_hbm_ddll=1: writes d | 0x40, waits 10 ms + 100 x 1 ms
        //    polling ST0/ST1, writes d & !0x40, and reports Ok + final ST0/ST1.
        let mut mmio = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        mmio.ddll_cal = 0x0000_0015;
        mmio.ddll_st0 = 0x1122_3344;
        mmio.ddll_st1 = 0x5566_7788;
        let (mut ctrl, init_rep) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
            &mut mmio,
            56,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
        )
        .unwrap();
        let rep = init_rep.unwrap();
        assert_eq!(rep.applied_ndiv, 56);
        assert_eq!(rep.ddll.state, Ga100DdllRecalState::Ok);
        assert_eq!(rep.ddll.st0, 0x1122_3344);
        assert_eq!(rep.ddll.st1, 0x5566_7788);
        assert_eq!(mmio.ddll_writes, 2);
        assert_eq!(mmio.ddll_write_log[0], 0x0000_0055); // d | 0x40
        assert_eq!(mmio.ddll_write_log[1], 0x0000_0015); // d & !0x40
        assert_eq!(mmio.ddll_cal, 0x0000_0015);
        assert_eq!(mmio.ddll_st0_reads, GA100_DDLL_POLL_ITERS + 1);
        assert_eq!(mmio.ddll_st1_reads, GA100_DDLL_POLL_ITERS + 1);
        assert_eq!(
            mmio.total_delay_us,
            u64::from(GA100_DDLL_SETTLE_DELAY_US)
                + u64::from(GA100_DDLL_POLL_ITERS) * u64::from(GA100_DDLL_POLL_STEP_US)
        );

        // S11 teardown restore 56 -> 45 also runs DDLL recalibration.
        let rep_rb = ctrl.restore_boot_default(&mut mmio).unwrap().unwrap();
        assert_eq!(rep_rb.applied_ndiv, 45);
        assert_eq!(rep_rb.ddll.state, Ga100DdllRecalState::Ok);
        assert_eq!(mmio.ddll_writes, 4);
        assert_eq!(mmio.ddll_write_log[2], 0x0000_0055);
        assert_eq!(mmio.ddll_write_log[3], 0x0000_0015);

        // 3. DDLL_CAL returning PRI error 0xbadf_xxxx or 0xffff_ffff skips safely with ZERO writes.
        for bad in [0xbadf_2010u32, 0xbad0_0000, u32::MAX] {
            let mut mmio_bad = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
            mmio_bad.ddll_cal = bad;
            let (_, rep_bad) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
                &mut mmio_bad,
                56,
                Ga100HbmWriteMode::Multicast,
                8,
                true,
            )
            .unwrap();
            let rep_bad = rep_bad.unwrap();
            assert_eq!(rep_bad.applied_ndiv, 56);
            assert_eq!(rep_bad.ddll.state, Ga100DdllRecalState::Skipped);
            assert_eq!(mmio_bad.ddll_writes, 0, "bad value 0x{bad:08x} must not write DDLL_CAL");
            assert_eq!(mmio_bad.delay_calls, 0);
        }

        // 4. Mid-poll link drop (DDLL_CAL reads u32::MAX after 4 reads): aborts early,
        //    restores d & !0x40, and reports Skipped.
        let mut mmio_drop = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        mmio_drop.ddll_cal = 0x0000_0009;
        mmio_drop.ddll_drop_after_reads = Some(4);
        let (_, rep_drop) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
            &mut mmio_drop,
            56,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
        )
        .unwrap();
        let rep_drop = rep_drop.unwrap();
        assert_eq!(rep_drop.ddll.state, Ga100DdllRecalState::Skipped);
        assert_eq!(mmio_drop.ddll_writes, 2);
        assert_eq!(mmio_drop.ddll_write_log[0], 0x0000_0049);
        assert_eq!(mmio_drop.ddll_write_log[1], 0x0000_0009);
        assert!(mmio_drop.ddll_st0_reads < GA100_DDLL_POLL_ITERS);

        // 5. ga100_hbm_ddll=0 refuses NDIV > 54 (-EINVAL) while allowing 36..=54 with zero DDLL writes.
        assert_eq!(
            Ga100HbmPllPlan::validate_ndiv_with_ddll(54, false),
            Ok(Some(54))
        );
        assert_eq!(
            Ga100HbmPllPlan::validate_ndiv_with_ddll(36, false),
            Ok(Some(36))
        );
        for blocked in [55u32, 56, 57, 58] {
            let err = Ga100HbmPllPlan::validate_ndiv_with_ddll(blocked, false).unwrap_err();
            assert_eq!(err.to_errno(), EINVAL);
        }
        let mut mmio_nod = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        let err_init = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
            &mut mmio_nod,
            56,
            Ga100HbmWriteMode::Multicast,
            8,
            false,
        )
        .unwrap_err();
        assert_eq!(err_init.to_errno(), EINVAL);
        assert_eq!(mmio_nod.mc_writes, 0);
        assert_eq!(mmio_nod.ddll_writes, 0);

        let (mut ctrl_nod, rep_54) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
            &mut mmio_nod,
            54,
            Ga100HbmWriteMode::Multicast,
            8,
            false,
        )
        .unwrap();
        let rep_54 = rep_54.unwrap();
        assert_eq!(rep_54.applied_ndiv, 54);
        assert_eq!(rep_54.ddll.state, Ga100DdllRecalState::Disabled);
        assert_eq!(mmio_nod.ddll_cal_reads, 0);
        assert_eq!(mmio_nod.ddll_writes, 0);
        let err_rt = ctrl_nod.apply_runtime_ndiv(&mut mmio_nod, 55).unwrap_err();
        assert_eq!(err_rt.to_errno(), EINVAL);
        assert_eq!(ctrl_nod.current_ndiv(), 54);
    }

    #[test]
    fn feature_b_non_0x2082_boot_ndiv_59_restores_cleanly_after_manual_tune() {
        // A100-SXM4-80GB (0x20b2) booting at NDIV 59 (1593 MHz):
        // - backoff_floor_ndiv() equals restore_target_ndiv() == 59 (not 45)
        // - manual tune 59 -> 54 succeeds
        // - teardown restore / manual 0 (including verified lockout-clear path) restores 54 -> 59
        //   without failing the 57 manual ceiling.
        for ddll_enabled in [true, false] {
            let mut mmio = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 59, true);
            let (raw, _) = Ga100HbmRuntimeController::init_from_hardware_with_ddll(
                &mut mmio,
                0,
                Ga100HbmWriteMode::Multicast,
                8,
                ddll_enabled,
            )
            .unwrap();
            let mut ctrl = raw.with_pci_device_id(0x20b2);
            assert_eq!(ctrl.restore_target_ndiv(), 59);
            assert_eq!(ctrl.backoff_floor_ndiv(), 59);

            let down = ctrl.apply_runtime_ndiv(&mut mmio, 54).unwrap().unwrap();
            assert_eq!(down.previous_ndiv, 59);
            assert_eq!(down.applied_ndiv, 54);
            assert_eq!(ctrl.current_ndiv(), 54);

            // Restore via apply_manual_ndiv_verified(0, true) (locked-out manual 0 path).
            let up = ctrl.apply_manual_ndiv_verified(&mut mmio, 0, true).unwrap().unwrap();
            assert_eq!(up.previous_ndiv, 54);
            assert_eq!(up.applied_ndiv, 59);
            assert_eq!(ctrl.current_ndiv(), 59);

            // Tune down again and verify teardown restore_boot_default() restores 59 cleanly.
            let _ = ctrl.apply_runtime_ndiv(&mut mmio, 50).unwrap().unwrap();
            let td = ctrl.restore_boot_default(&mut mmio).unwrap().unwrap();
            assert_eq!(td.previous_ndiv, 50);
            assert_eq!(td.applied_ndiv, 59);
            assert_eq!(ctrl.current_ndiv(), 59);
        }
    }

    #[test]
    fn feature_b_ecc_gate_refuses_above_54_unless_ddll_and_ecc_both_on() {
        // 1. ECC readout & policy helpers fail closed on unknown/error/disable_ecc=1.
        let mut mmio = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        mmio.fuse_feature_readout = 0xec8e_f233; // bit 16 clear
        assert!(!read_ga100_dram_ecc_fuse_enabled(&mut mmio));
        mmio.fuse_feature_readout = 0xec8f_f233; // bit 16 set (measured ECC-on GA100 readout)
        assert!(read_ga100_dram_ecc_fuse_enabled(&mut mmio));
        mmio.fuse_feature_readout = 0xbadf_2010;
        assert!(!read_ga100_dram_ecc_fuse_enabled(&mut mmio));
        mmio.fuse_feature_readout = u32::MAX;
        assert!(!read_ga100_dram_ecc_fuse_enabled(&mut mmio));

        let mut cfg = [0u8; NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES];
        assert!(!decode_memsys_static_config_fbpa_ecc(&cfg));
        cfg[NV2080_CTRL_INTERNAL_MEMSYS_ECC_FBPA_OFFSET] = 1;
        assert!(decode_memsys_static_config_fbpa_ecc(&cfg));
        assert!(!decode_memsys_static_config_fbpa_ecc(&cfg[..39]));

        // Truth table: disable_ecc=1 ALWAYS forces ecc_enabled=false; only (true, true, false) is true.
        for gsp in [false, true] {
            for fuse in [false, true] {
                for dis in [false, true] {
                    let expected = gsp && fuse && !dis;
                    assert_eq!(
                        resolve_ga100_hbm_ecc_enabled(gsp, fuse, dis),
                        expected,
                        "gsp={gsp} fuse={fuse} disable_ecc={dis}"
                    );
                }
            }
        }
        assert!(!resolve_ga100_hbm_ecc_enabled(true, true, true));

        // 2. ecc_enabled=false, ddll=true: NDIV 54 allowed with DDLL recal; NDIV 55/56/57 refused
        //    with NdivRequiresEcc (-EINVAL) on BOTH init and live sysfs apply_manual_ndiv_verified.
        let mut mmio_noecc = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        for blocked in [55u32, 56, 57] {
            let err = Ga100HbmRuntimeController::init_from_hardware_with_policy(
                &mut mmio_noecc,
                blocked,
                Ga100HbmWriteMode::Multicast,
                8,
                true,
                false,
            )
            .unwrap_err();
            assert_eq!(err.cause, HbmPllError::NdivRequiresEcc { requested: blocked });
            assert_eq!(err.to_errno(), EINVAL);
            assert_eq!(err.rollback, RollbackStatus::NotNeeded);
        }
        assert_eq!(mmio_noecc.mc_writes, 0);
        assert_eq!(mmio_noecc.ddll_writes, 0);

        // Default target 0 with ecc_enabled=false is still a strict zero-write no-op.
        let (mut ctrl_noecc, rep0) = Ga100HbmRuntimeController::init_from_hardware_with_policy(
            &mut mmio_noecc,
            0,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
            false,
        )
        .unwrap();
        assert!(rep0.is_none());
        assert_eq!(mmio_noecc.mc_writes, 0);
        assert_eq!(mmio_noecc.ddll_writes, 0);

        // Live sysfs NDIV 54 succeeds with DDLL recal; 55/56/57 refused (-EINVAL) with zero writes.
        let rep54 = ctrl_noecc
            .apply_manual_ndiv_verified(&mut mmio_noecc, 54, false)
            .unwrap()
            .unwrap();
        assert_eq!(rep54.applied_ndiv, 54);
        assert_eq!(rep54.ddll.state, Ga100DdllRecalState::Ok);
        let mc_after_54 = mmio_noecc.mc_writes;
        let ddll_after_54 = mmio_noecc.ddll_writes;
        for blocked in [55u32, 56, 57] {
            for verify_live in [false, true] {
                let err = ctrl_noecc
                    .apply_manual_ndiv_verified(&mut mmio_noecc, blocked, verify_live)
                    .unwrap_err();
                assert_eq!(err.cause, HbmPllError::NdivRequiresEcc { requested: blocked });
                assert_eq!(err.to_errno(), EINVAL);
            }
        }
        assert_eq!(mmio_noecc.mc_writes, mc_after_54);
        assert_eq!(mmio_noecc.ddll_writes, ddll_after_54);
        assert_eq!(ctrl_noecc.current_ndiv(), 54);

        // 3. ecc_enabled=true, ddll=true: NDIV 56 and 57 allowed cleanly with DDLL recal.
        let mut mmio_ecc = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        let (mut ctrl_ecc, rep56) = Ga100HbmRuntimeController::init_from_hardware_with_policy(
            &mut mmio_ecc,
            56,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
            true,
        )
        .unwrap();
        assert_eq!(rep56.unwrap().applied_ndiv, 56);
        let rep57 = ctrl_ecc
            .apply_manual_ndiv_verified(&mut mmio_ecc, 57, false)
            .unwrap()
            .unwrap();
        assert_eq!(rep57.applied_ndiv, 57);
        assert_eq!(rep57.ddll.state, Ga100DdllRecalState::Ok);

        // 4. ecc_enabled=true, ddll=false: NDIV 55/56/57 still refused (<= 54 cap).
        let mut mmio_nod = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 45, true);
        for blocked in [55u32, 56, 57] {
            let err = Ga100HbmRuntimeController::init_from_hardware_with_policy(
                &mut mmio_nod,
                blocked,
                Ga100HbmWriteMode::Multicast,
                8,
                false,
                true,
            )
            .unwrap_err();
            assert_eq!(err.cause, HbmPllError::NdivOutOfRange { requested: blocked });
            assert_eq!(err.to_errno(), EINVAL);
        }
        assert_eq!(mmio_nod.mc_writes, 0);
        let (mut ctrl_nod, rep54_nod) = Ga100HbmRuntimeController::init_from_hardware_with_policy(
            &mut mmio_nod,
            54,
            Ga100HbmWriteMode::Multicast,
            8,
            false,
            true,
        )
        .unwrap();
        assert_eq!(rep54_nod.unwrap().applied_ndiv, 54);
        let err_live = ctrl_nod
            .apply_manual_ndiv_verified(&mut mmio_nod, 56, false)
            .unwrap_err();
        assert_eq!(err_live.cause, HbmPllError::NdivOutOfRange { requested: 56 });
        assert_eq!(err_live.to_errno(), EINVAL);

        // 5. Non-0x2082 A100-80G booted at 59 with ecc_enabled=false: manual 54 allowed,
        //    manual 56 refused (NdivRequiresEcc), restore 0 still restores cleanly back to 59.
        let mut mmio_59 = MockGa100Mmio::new(GA100_FBPA_ALL_CHANNELS_MASK, 59, true);
        let (raw_59, _) = Ga100HbmRuntimeController::init_from_hardware_with_policy(
            &mut mmio_59,
            0,
            Ga100HbmWriteMode::Multicast,
            8,
            true,
            false,
        )
        .unwrap();
        let mut ctrl_59 = raw_59.with_pci_device_id(0x20b2);
        let _ = ctrl_59.apply_manual_ndiv_verified(&mut mmio_59, 54, false).unwrap().unwrap();
        assert_eq!(
            ctrl_59.apply_manual_ndiv_verified(&mut mmio_59, 56, false).unwrap_err().cause,
            HbmPllError::NdivRequiresEcc { requested: 56 }
        );
        let up = ctrl_59.apply_manual_ndiv_verified(&mut mmio_59, 0, true).unwrap().unwrap();
        assert_eq!(up.applied_ndiv, 59);
    }

    // ------------------------------------------------------------------------
    // Feature C Tests: 64 GiB BAR1 ReBAR Sizing, Step-Down, Aperture Clamping
    // ------------------------------------------------------------------------

    #[test]
    fn feature_c_rebar_size_math_for_all_ga100_tiers() {
        assert_eq!(rebar_code_to_bytes(PCI_REBAR_SIZE_256M), Some(256 * MIB));
        assert_eq!(rebar_code_to_bytes(PCI_REBAR_SIZE_64G), Some(64 * GIB));
        assert_eq!(rebar_code_to_bytes(PCI_REBAR_SIZE_128G), Some(128 * GIB));
        assert_eq!(rebar_code_to_bytes(20), None);

        assert_eq!(
            recommended_rebar_code_for_vram(8 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_8G)
        );
        assert_eq!(
            recommended_rebar_code_for_vram(10 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_16G)
        );
        assert_eq!(
            recommended_rebar_code_for_vram(12 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_16G)
        );
        assert_eq!(
            recommended_rebar_code_for_vram(40 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_64G)
        );
        assert_eq!(
            recommended_rebar_code_for_vram(48 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_64G)
        );
        assert_eq!(
            recommended_rebar_code_for_vram(80 * GIB, PCI_REBAR_SIZE_128G),
            Ok(PCI_REBAR_SIZE_128G)
        );
        // 80 GiB card with 64 GiB host bridge cap clamps cleanly to 64 GiB.
        assert_eq!(
            recommended_rebar_code_for_vram(80 * GIB, PCI_REBAR_SIZE_64G),
            Ok(PCI_REBAR_SIZE_64G)
        );
    }

    #[test]
    fn feature_c_rebar_step_down_handles_bar3_starvation_and_clean_rollback() {
        // Possible sizes: 256M..=64G (bits 8..=16).
        let sizes_to_64g = 0x0001_ff00u32;

        // Case 1: 64 GiB BAR1 succeeds, but BAR3 is IORESOURCE_UNSET -> steps down to 32 GiB and succeeds!
        let mut sm = Ga100RebarStepDown::new(
            true,
            false,
            sizes_to_64g,
            PCI_REBAR_SIZE_256M,
            PCI_REBAR_SIZE_64G,
        );
        assert_eq!(
            sm.next_action(),
            RebarAction::TryResize {
                size_code: PCI_REBAR_SIZE_64G,
                bytes: 64 * GIB
            }
        );
        assert_eq!(
            sm.record_result(0, false, true), // BAR3 starved!
            RebarAction::TryResize {
                size_code: PCI_REBAR_SIZE_32G,
                bytes: 32 * GIB
            }
        );
        assert_eq!(
            sm.record_result(0, false, false),
            RebarAction::Done {
                final_size_code: PCI_REBAR_SIZE_32G,
                final_bytes: 32 * GIB,
                resized: true
            }
        );

        // Case 2: Every larger size returns -ENOSPC -> restores 256M without breaking probe.
        let mut sm_nospc = Ga100RebarStepDown::new(
            true,
            false,
            (1u32 << PCI_REBAR_SIZE_64G) | (1u32 << PCI_REBAR_SIZE_32G),
            PCI_REBAR_SIZE_256M,
            PCI_REBAR_SIZE_64G,
        );
        assert_eq!(
            sm_nospc.next_action(),
            RebarAction::TryResize {
                size_code: PCI_REBAR_SIZE_64G,
                bytes: 64 * GIB
            }
        );
        assert_eq!(
            sm_nospc.record_result(ENOSPC, true, false),
            RebarAction::TryResize {
                size_code: PCI_REBAR_SIZE_32G,
                bytes: 32 * GIB
            }
        );
        assert_eq!(
            sm_nospc.record_result(ENOSPC, true, false),
            RebarAction::RestoreOriginal {
                old_size_code: PCI_REBAR_SIZE_256M,
                bytes: 256 * MIB
            }
        );
        assert_eq!(
            sm_nospc.record_result(0, false, false),
            RebarAction::Done {
                final_size_code: PCI_REBAR_SIZE_256M,
                final_bytes: 256 * MIB,
                resized: false
            }
        );

        // Case 3: RestoreOriginal still leaves BAR1 unset -> FailProbe(-ENODEV).
        let mut sm_dead = Ga100RebarStepDown::new(
            true,
            false,
            1u32 << PCI_REBAR_SIZE_64G,
            PCI_REBAR_SIZE_256M,
            PCI_REBAR_SIZE_64G,
        );
        let _ = sm_dead.next_action();
        assert_eq!(
            sm_dead.record_result(ENOSPC, true, false),
            RebarAction::RestoreOriginal {
                old_size_code: PCI_REBAR_SIZE_256M,
                bytes: 256 * MIB
            }
        );
        assert_eq!(
            sm_dead.record_result(0, true, false),
            RebarAction::FailProbe { errno: ENODEV }
        );

        // Case 4: enable_resizable_bar=0 skips and syncs GSP registry cleanly.
        let mut sm_off = Ga100RebarStepDown::new(
            false,
            false,
            sizes_to_64g,
            PCI_REBAR_SIZE_256M,
            PCI_REBAR_SIZE_64G,
        );
        assert_eq!(
            sm_off.next_action(),
            RebarAction::Skip {
                reason: RebarSkipReason::DisabledByParam
            }
        );
        let restore = RebarRestoreState::new(0x0007, PCI_REBAR_SIZE_256M, PCI_REBAR_SIZE_64G, false);
        assert!(!restore.gsp_registry_enable_rebar());
        assert!(!restore.needs_resume_reapply(PCI_REBAR_SIZE_256M));
        let restore_on =
            RebarRestoreState::new(0x0007, PCI_REBAR_SIZE_256M, PCI_REBAR_SIZE_64G, true);
        assert!(restore_on.gsp_registry_enable_rebar());
        assert!(restore_on.needs_resume_reapply(PCI_REBAR_SIZE_256M));
        assert!(!restore_on.needs_resume_reapply(PCI_REBAR_SIZE_64G));
    }

    #[test]
    fn feature_c_bar1_aperture_clamping_dmabuf_and_fb_info_v2() {
        // 48 GiB card with 64 GiB assigned BAR1: static window clamps to 48 GiB,
        // ram_kib reports 48 GiB (NOT 64 GiB!), bar1_kib reports 64 GiB.
        let ap48 = Ga100Bar1Aperture::new(64 * GIB, 48 * GIB);
        assert_eq!(ap48.effective_static_window_bytes(), 48 * GIB);
        assert_eq!(ap48.validate_bar1_map(0, 48 * GIB), Ok(()));
        assert_eq!(
            ap48.validate_bar1_map(64 * GIB - 4096, 8192),
            Err(Bar1Error::OutOfAperture)
        );
        assert_eq!(ap48.clamp_map_len(64 * GIB - MIB, 4 * MIB), Ok(MIB));

        // 8 GiB dma-buf export splits into 4 segments of 2 GiB (no 32-bit sg_dma_len truncation).
        assert_eq!(ap48.dmabuf_sgl_segments(0, 8 * GIB, 2 * GIB), Ok(4));
        assert_eq!(
            ap48.dmabuf_sgl_segments(0, 8 * GIB, 4 * GIB),
            Err(Bar1Error::InvalidSize)
        );

        let info48 = ap48.fb_info_v2_kib(142 * MIB, 4 * GIB);
        assert_eq!(info48.ram_kib, (48 * GIB / KIB) as u32);
        assert_eq!(info48.bar1_kib, (64 * GIB / KIB) as u32);
        assert_eq!(info48.heap_kib, ((48 * GIB - 142 * MIB) / KIB) as u32);
        assert_eq!(info48.free_kib, ((44 * GIB - 142 * MIB) / KIB) as u32);

        // 48 GiB card with stock 256 MiB BAR1: static window clamps to 256 MiB, ram_kib still 48 GiB.
        let ap256m = Ga100Bar1Aperture::new(256 * MIB, 48 * GIB);
        assert_eq!(ap256m.effective_static_window_bytes(), 256 * MIB);
        assert_eq!(
            ap256m.validate_bar1_map(0, 512 * MIB),
            Err(Bar1Error::OutOfAperture)
        );
        let info256m = ap256m.fb_info_v2_kib(142 * MIB, 0);
        assert_eq!(info256m.ram_kib, (48 * GIB / KIB) as u32);
        assert_eq!(info256m.bar1_kib, (256 * MIB / KIB) as u32);
    }

    // ------------------------------------------------------------------------
    // Feature D Tests: Intel Raptor Lake Host, Dual EPYC Rome Chassis, Genoa/Turin EPYC
    // ------------------------------------------------------------------------

    #[test]
    fn feature_d_rpl_bench_raptor_lake_hard_blocked_unless_unsafe_override() {
        // Intel Raptor Lake host: i9-13900K (host bridge 0x8086:0xa700, root ports 0xa70d & 0xa74d).
        let rpl_bench = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_INTEL, 0xa700),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG60)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };

        // Auto, AllowAmdEpyc, AND UnsafeForceAll (without force_unsafe_p2p=1) all hard-block Intel Raptor Lake!
        for mode in [
            Ga100P2pPolicyMode::Auto,
            Ga100P2pPolicyMode::AllowAmdEpyc,
            Ga100P2pPolicyMode::UnsafeForceAll,
        ] {
            let pol = HostBridgeP2pPolicy::new(mode, FORCE_P2P_BAR1_RW, true, false);
            let dec = pol.evaluate(&rpl_bench);
            assert_eq!(
                dec,
                P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelRootPort {
                        root_port: PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)
                    }
                }
            );
            assert_eq!(dec.rmapi_p2p_caps(), RM_P2P_CAPS_NONE);
            assert!(!dec.gsp_dyn_bar1_p2p_enabled());
            assert_eq!(dec.log_event(), P2pLogEvent::WarnConsumerIntelBlocked);
        }

        // Even single-GPU SET_REGISTRY check without root ports blocks Raptor Lake host bridge!
        let single_dec = HostBridgeP2pPolicy::safe_default().evaluate_single_gpu(
            PciId::new(PCI_VENDOR_INTEL, 0xa700),
            None,
            false,
            IommuMode::Passthrough,
        );
        assert_eq!(
            single_dec,
            P2pDecision::Deny {
                reason: P2pDenyReason::ConsumerIntelHostBridge {
                    host_bridge: PciId::new(PCI_VENDOR_INTEL, 0xa700)
                }
            }
        );
        assert!(!single_dec.gsp_dyn_bar1_p2p_enabled());
        assert_eq!(single_dec.log_event(), P2pLogEvent::WarnConsumerIntelBlocked);

        // Explicit ga100_force_unsafe_p2p=1 overrides with WarnUnsafeOverrideActive.
        let forced =
            HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::Auto, FORCE_P2P_BAR1_RW, true, true);
        let dec_forced = forced.evaluate(&rpl_bench);
        assert!(dec_forced.is_allowed());
        assert_eq!(dec_forced.rmapi_p2p_caps(), RM_P2P_CAPS_PCIE_BAR1_RW);
        assert!(dec_forced.gsp_dyn_bar1_p2p_enabled());
        assert_eq!(dec_forced.log_event(), P2pLogEvent::WarnUnsafeOverrideActive);
    }

    #[test]
    fn feature_d_epyc_rome_chassis_and_genoa_turin_epyc_allowed() {
        // Dual-socket AMD EPYC Rome chassis (0x1022:0x1480 host, 0x1022:0x1483 root ports).
        let epyc_rome_chassis = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_HOST),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };
        // Incoming EPYC board: Genoa (0x1022:0x14a4 / 0x14ab) and Turin (0x1022:0x153a / 0x153d).
        let incoming_genoa = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_GENOA_HOST),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_GENOA_ROOT_PORT)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_GENOA_ROOT_PORT)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Disabled,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };
        let incoming_turin = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_TURIN_HOST),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_TURIN_ROOT_PORT)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_TURIN_ROOT_PORT)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };

        for topo in [epyc_rome_chassis, incoming_genoa, incoming_turin] {
            for mode in [Ga100P2pPolicyMode::Auto, Ga100P2pPolicyMode::AllowAmdEpyc] {
                let pol = HostBridgeP2pPolicy::new(mode, FORCE_P2P_BAR1_RW, true, false);
                let dec = pol.evaluate(&topo);
                assert_eq!(
                    dec,
                    P2pDecision::Allow {
                        allow_bar1_p2p: true,
                        allow_atomics: false,
                        allow_dyn_bar1_p2p: true,
                        explicitly_overridden: false,
                        reason: P2pAllowReason::AmdEpycRootComplex,
                    }
                );
                assert_eq!(dec.rmapi_p2p_caps(), 0x47);
                assert!(dec.gsp_dyn_bar1_p2p_enabled());
                assert_eq!(dec.log_event(), P2pLogEvent::InfoP2pEnabled);
            }

            // ForceOff disables even on AMD EPYC (even if force_unsafe_p2p=1).
            let off = HostBridgeP2pPolicy::new(
                Ga100P2pPolicyMode::ForceOff,
                FORCE_P2P_BAR1_RW,
                true,
                true,
            );
            assert_eq!(
                off.evaluate(&topo),
                P2pDecision::Deny {
                    reason: P2pDenyReason::DisabledByPolicy
                }
            );
        }

        // Strict translating IOMMU or ACS redirect blocks EPYC unless force_unsafe_p2p=1.
        let mut epyc_acs = epyc_rome_chassis;
        epyc_acs.acs_redirect_enabled = true;
        assert_eq!(
            HostBridgeP2pPolicy::safe_default().evaluate(&epyc_acs),
            P2pDecision::Deny {
                reason: P2pDenyReason::AcsRedirectEnabled
            }
        );
        let mut epyc_iommu = incoming_genoa;
        epyc_iommu.iommu_mode = IommuMode::StrictTranslating;
        assert_eq!(
            HostBridgeP2pPolicy::safe_default().evaluate(&epyc_iommu),
            P2pDecision::Deny {
                reason: P2pDenyReason::IommuStrictTranslating
            }
        );

        // Atomics opt-in (`force_p2p=0x211`) advertises 0x57 on EPYC.
        let pol_atomics = HostBridgeP2pPolicy::new(
            Ga100P2pPolicyMode::Auto,
            FORCE_P2P_BAR1_RW | FORCE_P2P_ATOMICS_BIT,
            true,
            false,
        );
        assert_eq!(pol_atomics.evaluate(&incoming_genoa).rmapi_p2p_caps(), 0x57);
    }

    #[test]
    fn feature_d_policy_parser_common_switch_and_xeon_force_all() {
        assert_eq!(Ga100P2pPolicyMode::from_u32(0), Ok(Ga100P2pPolicyMode::Auto));
        assert_eq!(
            Ga100P2pPolicyMode::from_u32(1),
            Ok(Ga100P2pPolicyMode::ForceOff)
        );
        assert_eq!(
            Ga100P2pPolicyMode::from_u32(2),
            Ok(Ga100P2pPolicyMode::AllowAmdEpyc)
        );
        assert_eq!(
            Ga100P2pPolicyMode::from_u32(3),
            Ok(Ga100P2pPolicyMode::UnsafeForceAll)
        );
        assert_eq!(Ga100P2pPolicyMode::from_u32(4), Err(EINVAL));
        assert_eq!(
            Ga100P2pPolicyMode::from_str_bytes(b"allow_amd_epyc\n"),
            Ok(Ga100P2pPolicyMode::AllowAmdEpyc)
        );
        assert_eq!(Ga100P2pPolicyMode::from_str_bytes(b"bogus"), Err(EINVAL));

        // Common PCIe switch with ACS=0 and iommu=pt works under Auto even on Intel host,
        // but is rejected under AllowAmdEpyc.
        let plx_switch = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_INTEL, 0xa700),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)),
            common_pcie_switch: true,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };
        assert_eq!(
            HostBridgeP2pPolicy::safe_default().evaluate(&plx_switch),
            P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics: false,
                allow_dyn_bar1_p2p: true,
                explicitly_overridden: false,
                reason: P2pAllowReason::CommonPcieSwitch,
            }
        );
        let amd_only =
            HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::AllowAmdEpyc, FORCE_P2P_BAR1_RW, true, false);
        assert!(!amd_only.evaluate(&plx_switch).is_allowed());

        // Non-blocklisted Intel Xeon server bridge: denied under Auto, allowed under UnsafeForceAll.
        let xeon_spr = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_INTEL, 0x3258),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_INTEL, 0x352a)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_INTEL, 0x352b)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };
        assert_eq!(
            HostBridgeP2pPolicy::safe_default().evaluate(&xeon_spr),
            P2pDecision::Deny {
                reason: P2pDenyReason::UnverifiedHostBridge {
                    host_bridge: PciId::new(PCI_VENDOR_INTEL, 0x3258)
                }
            }
        );
        let force_all = HostBridgeP2pPolicy::new(
            Ga100P2pPolicyMode::UnsafeForceAll,
            FORCE_P2P_BAR1_RW,
            true,
            false,
        );
        assert_eq!(
            force_all.evaluate(&xeon_spr),
            P2pDecision::Allow {
                allow_bar1_p2p: true,
                allow_atomics: false,
                allow_dyn_bar1_p2p: true,
                explicitly_overridden: false,
                reason: P2pAllowReason::PolicyForceAll,
            }
        );

        // 14th-gen Raptor Lake Refresh (0xa740 / 0xa703) and Alder Lake (0x4660) host bridges blocked.
        for dev in [0xa703u16, PCI_DEV_INTEL_RPL_S_HOST_14TH, PCI_DEV_INTEL_ADL_HOST_S8] {
            let dec = HostBridgeP2pPolicy::safe_default().evaluate_single_gpu(
                PciId::new(PCI_VENDOR_INTEL, dev),
                None,
                false,
                IommuMode::Passthrough,
            );
            assert_eq!(
                dec,
                P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelHostBridge {
                        host_bridge: PciId::new(PCI_VENDOR_INTEL, dev)
                    }
                }
            );
            assert_eq!(dec.log_event(), P2pLogEvent::WarnConsumerIntelBlocked);
        }

        // force_p2p=0 denies even on AMD EPYC.
        let zero_p2p = HostBridgeP2pPolicy::new(
            Ga100P2pPolicyMode::Auto,
            FORCE_P2P_DISABLED,
            true,
            true,
        );
        assert_eq!(
            zero_p2p.evaluate_single_gpu(
                PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_GENOA_HOST),
                Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_GENOA_ROOT_PORT)),
                false,
                IommuMode::Passthrough,
            ),
            P2pDecision::Deny {
                reason: P2pDenyReason::DisabledByParam
            }
        );
    }

    #[test]
    fn feature_a_late_pma_respects_extended_mmu_lock_and_2mib_alignment() {
        let boot10 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_10G).unwrap();
        let wpr10 = boot10
            .compute_wpr2_bounds(&sample_wpr_inputs(None))
            .unwrap();
        let ext40 = Ga100MemoryGeometry::from_local_memory_range(LMR_GA100_40G).unwrap();
        // Top 15 MiB locked at top of 40 GiB -> align_down to 2 MiB leaves 16 MiB headroom.
        let ext_lock_lo = 40 * GIB - 15 * MIB;
        let plan = Ga100ExtendedFbPlan::reconcile(
            &boot10,
            &wpr10,
            &ext40,
            Some(ext_lock_lo),
            32 * GIB,
            true,
        )
        .unwrap();
        assert!(plan.invariants_hold());
        let ext_pool = plan.extended_late_pma_pool.unwrap();
        assert_eq!(ext_pool.base, 10 * GIB);
        assert_eq!(ext_pool.end_exclusive, 40 * GIB - 16 * MIB);
        assert_eq!(plan.clamped_bar1_window_bytes, 32 * GIB);
        assert_eq!(plan.recommended_bar1_bytes, 64 * GIB);

        // In-place kernel ABI helpers match by-value helpers exactly.
        let mut wpr_in_place = Ga100Wpr2Bounds::zeroed();
        boot10
            .compute_wpr2_bounds_into(&sample_wpr_inputs(None), &mut wpr_in_place)
            .unwrap();
        assert_eq!(wpr_in_place, wpr10);
        let mut plan_in_place = Ga100ExtendedFbPlan::zeroed();
        Ga100ExtendedFbPlan::reconcile_into(
            &boot10,
            &wpr_in_place,
            &ext40,
            Some(ext_lock_lo),
            32 * GIB,
            true,
            &mut plan_in_place,
        )
        .unwrap();
        assert_eq!(plan_in_place, plan);
    }

    #[test]
    fn kernel_abi_struct_sizes_stay_compact() {
        assert!(core::mem::size_of::<Ga100MemoryGeometry>() <= 64);
        assert!(core::mem::size_of::<Ga100Wpr2Bounds>() <= 160);
        assert!(core::mem::size_of::<Ga100ExtendedFbPlan>() <= 160);
        assert!(core::mem::size_of::<Ga100HbmPllPlan>() <= 64);
        assert!(core::mem::size_of::<Ga100HbmRuntimeController>() <= 40);
        assert!(core::mem::size_of::<Ga100RebarStepDown>() <= 32);
        assert!(core::mem::size_of::<Ga100Bar1Aperture>() <= 24);
        assert!(core::mem::size_of::<HostBridgeP2pPolicy>() <= 16);
    }

    #[test]
    fn feature_d_ga100_static_bar1_positive_allowlist_and_acs_scoping() {
        let pol = HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::Auto, FORCE_P2P_DISABLED, true, false)
            .with_ga100_bar1_p2p(true);
        let pol_off =
            HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::Auto, FORCE_P2P_DISABLED, true, false);

        let cases_allow = [
            (PCI_DEV_AMD_ROME_HOST, PCI_DEV_AMD_ROME_ROOT_PORT, IommuMode::Passthrough, true),
            (PCI_DEV_AMD_ROME_HOST, PCI_DEV_AMD_ROME_ROOT_PORT, IommuMode::Disabled, false),
            (PCI_DEV_AMD_GENOA_HOST, PCI_DEV_AMD_GENOA_ROOT_PORT, IommuMode::Passthrough, true),
            (PCI_DEV_AMD_TURIN_HOST, PCI_DEV_AMD_TURIN_ROOT_PORT, IommuMode::Disabled, true),
        ];
        for (hdev, rpdev, iommu, acs) in cases_allow {
            let topo = P2pTopologyInfo {
                host_bridge: PciId::new(PCI_VENDOR_AMD, hdev),
                gpu_a_root_port: Some(PciId::new(PCI_VENDOR_AMD, rpdev)),
                gpu_b_root_port: Some(PciId::new(PCI_VENDOR_AMD, rpdev)),
                common_pcie_switch: false,
                acs_redirect_enabled: acs,
                non_root_acs_redirect: false,
                iommu_mode: iommu,
                hypervisor_type: HV_TYPE_UNKNOWN,
                hypervisor_present: false,
                ..P2pTopologyInfo::EMPTY
            };
            assert_eq!(
                pol_off.evaluate(&topo),
                P2pDecision::Deny { reason: P2pDenyReason::DisabledByParam }
            );
            let dec = pol.evaluate(&topo);
            assert!(dec.is_static_bar1_p2p(), "expected allow for {hdev:#x}/{rpdev:#x}: {dec:?}");
            assert_eq!(dec.rmapi_p2p_caps(), RM_P2P_CAPS_STATIC_BAR1_RW);
            assert!(!dec.gsp_dyn_bar1_p2p_enabled());
            assert_eq!(dec.log_event(), P2pLogEvent::InfoAmdEpycStaticBar1P2pEnabled);
        }

        let base_58 = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_HOST),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)),
            common_pcie_switch: false,
            acs_redirect_enabled: true,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };

        let mut strict = base_58;
        strict.iommu_mode = IommuMode::StrictTranslating;
        assert_eq!(
            pol.evaluate(&strict),
            P2pDecision::Deny { reason: P2pDenyReason::IommuStrictTranslating }
        );

        let mut sw_acs = base_58;
        sw_acs.non_root_acs_redirect = true;
        assert_eq!(
            pol.evaluate(&sw_acs),
            P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled }
        );

        for bad_rp in [
            Some(PciId::new(PCI_VENDOR_AMD, 0x9999)),
            Some(PciId::new(PCI_VENDOR_INTEL, 0x2030)),
            None,
        ] {
            let mut bad_a = base_58;
            bad_a.gpu_a_root_port = bad_rp;
            assert_eq!(
                pol.evaluate(&bad_a),
                P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled },
                "ACS relaxation must not widen to root port A {bad_rp:?}"
            );
            if bad_rp.is_some() {
                let mut bad_b = base_58;
                bad_b.gpu_b_root_port = bad_rp;
                assert_eq!(
                    pol.evaluate(&bad_b),
                    P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled },
                    "ACS relaxation must not widen to root port B {bad_rp:?}"
                );
            }
        }

        let mut non_epyc_host = base_58;
        non_epyc_host.host_bridge = PciId::new(PCI_VENDOR_INTEL, 0x09a2);
        assert_eq!(
            pol.evaluate(&non_epyc_host),
            P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled }
        );

        for hv in [HV_TYPE_XEN, HV_TYPE_VMWARE, HV_TYPE_HYPERV, HV_TYPE_KVM] {
            let mut vm = base_58;
            vm.hypervisor_type = hv;
            vm.acs_redirect_enabled = false;
            assert_eq!(
                pol.evaluate(&vm),
                P2pDecision::Deny {
                    reason: P2pDenyReason::UnverifiedHostBridge { host_bridge: base_58.host_bridge }
                }
            );
        }

        let rpl_bench = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_INTEL, 0xa700),
            gpu_a_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)),
            gpu_b_root_port: Some(PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG60)),
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..P2pTopologyInfo::EMPTY
        };
        assert_eq!(
            pol.evaluate(&rpl_bench),
            P2pDecision::Deny {
                reason: P2pDenyReason::ConsumerIntelRootPort {
                    root_port: PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG10)
                }
            }
        );

        let pol_force_off =
            HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::ForceOff, FORCE_P2P_DISABLED, true, false)
                .with_ga100_bar1_p2p(true);
        assert_eq!(
            pol_force_off.evaluate(&base_58),
            P2pDecision::Deny { reason: P2pDenyReason::DisabledByPolicy }
        );
        // N4: unknown hypervisor signature (hypervisor_type=4) with hypervisor_present=true MUST deny!
        let mut unk_hv = base_58;
        unk_hv.hypervisor_type = HV_TYPE_UNKNOWN;
        unk_hv.hypervisor_present = true;
        assert_eq!(
            pol.evaluate(&unk_hv),
            P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled }
        );
    }

    #[test]
    fn gb202_vmware_amd_passthrough_bar1_p2p_policy_and_guards() {
        let vmw_54 = P2pTopologyInfo {
            host_bridge: PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_440BX_HOST),
            host_subvendor: PCI_VENDOR_VMWARE,
            gpu_a_root_port: None,
            gpu_b_root_port: None,
            common_pcie_switch: false,
            acs_redirect_enabled: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Disabled,
            cpu_vendor: CPU_VENDOR_AMD,
            cpu_family: 0x19,
            hypervisor_type: HV_TYPE_VMWARE,
            hypervisor_present: true,
            static_bar1_ready: true,
        };
        // Default gb202_bar1_p2p=false, force_p2p=0 -> denied
        let pol_off = HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::Auto, 0, true, false);
        assert_eq!(
            pol_off.evaluate(&vmw_54),
            P2pDecision::Deny { reason: P2pDenyReason::DisabledByParam }
        );
        // Opt-in gb202_bar1_p2p=true -> allowed with 0x2043 caps, no GSP dyn bar1 keys
        let pol_on = pol_off.with_gb202_bar1_p2p(true);
        let dec = pol_on.evaluate(&vmw_54);
        assert!(dec.is_static_bar1_p2p());
        assert_eq!(dec.rmapi_p2p_caps(), RM_P2P_CAPS_STATIC_BAR1_RW);
        assert!(!dec.gsp_dyn_bar1_p2p_enabled());
        assert_eq!(dec.log_event(), P2pLogEvent::InfoVmwareAmdBar1P2pEnabled);

        // Hidden VMware CPUID (hypervisor.cpuid.v0 = FALSE -> HV_TYPE_UNKNOWN) still admitted
        let hidden = P2pTopologyInfo { hypervisor_type: HV_TYPE_UNKNOWN, hypervisor_present: false, ..vmw_54 };
        assert!(pol_on.evaluate(&hidden).is_static_bar1_p2p());

        // Non-VMware hypervisor (KVM), Intel CPU, strict IOMMU, ACS, or !static_bar1_ready denied
        assert!(!pol_on.evaluate(&P2pTopologyInfo { hypervisor_type: HV_TYPE_KVM, ..vmw_54 }).is_allowed());
        assert!(!pol_on.evaluate(&P2pTopologyInfo { cpu_vendor: CPU_VENDOR_INTEL, ..vmw_54 }).is_allowed());
        assert!(!pol_on.evaluate(&P2pTopologyInfo { iommu_mode: IommuMode::StrictTranslating, ..vmw_54 }).is_allowed());
        assert!(!pol_on.evaluate(&P2pTopologyInfo { acs_redirect_enabled: true, ..vmw_54 }).is_allowed());
        assert_eq!(
            pol_on.evaluate(&P2pTopologyInfo { static_bar1_ready: false, ..vmw_54 }),
            P2pDecision::Deny { reason: P2pDenyReason::StaticBar1NotReady }
        );
        // ForceOff overrides gb202_bar1_p2p
        let pol_force_off = HostBridgeP2pPolicy::new(Ga100P2pPolicyMode::ForceOff, 0, true, false)
            .with_gb202_bar1_p2p(true);
        assert_eq!(
            pol_force_off.evaluate(&vmw_54),
            P2pDecision::Deny { reason: P2pDenyReason::DisabledByPolicy }
        );
    }
}
