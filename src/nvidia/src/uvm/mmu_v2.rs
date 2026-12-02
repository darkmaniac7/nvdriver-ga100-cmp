//! Exact GV100 / Turing / Ampere GA100 5-level MMU V2 page-table entry encoders,
//! matching 580.178.04 `nvidia-uvm/uvm_pascal_mmu.c`, `uvm_volta_mmu.c`, `uvm_turing_mmu.c`,
//! `uvm_ampere_mmu.c`, and `hwref/volta/gv100/dev_mmu.h` bit-for-bit.
//!
//! Layout (`uvm_ampere_mmu.c` lines 24-31):
//! - Depth 0: PDE3 (VA bits 48:47, 4 entries x 8 B)
//! - Depth 1: PDE2 (VA bits 46:38, 512 entries x 8 B)
//! - Depth 2: PDE1 (VA bits 37:29, 512 entries x 8 B, or 512 MiB leaf PTE on Ampere+)
//! - Depth 3: PDE0 (VA bits 28:21, 256 dual entries x 16 B: low 8 B = BIG 64K or 2 MiB leaf PTE,
//!                  high 8 B = SMALL 4K)
//! - Depth 4: PTE_64K (VA bits 20:16, 32 entries x 8 B = 256 B) / PTE_4K (VA bits 20:12, 512 entries x 8 B)

use super::va_space::Protection;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;
pub const PAGE_512M: u64 = 0x2000_0000;

pub const PTE_64K_ENTRIES: usize = 32;
pub const PTE_64K_TABLE_BYTES: u64 = 256;
pub const PTE_4K_ENTRIES: usize = 512;
pub const PTE_4K_PER_64K: usize = 16;

pub const PT_LEVEL_PDE3: u8 = 0;
pub const PT_LEVEL_PDE2: u8 = 1;
pub const PT_LEVEL_PDE1: u8 = 2;
pub const PT_LEVEL_PDE0: u8 = 3;
pub const PT_LEVEL_PTE_4K: u8 = 4;
pub const PT_LEVEL_PTE_64K: u8 = 5;

/// `NV_MMU_VER2_PDE_IS_PTE_TRUE` / `NV_MMU_VER2_DUAL_PDE_IS_PTE_TRUE` (bit 0 = 1 for leaf PTE).
pub const PDE_IS_PTE_TRUE: u64 = 1 << 0;
/// `NV_MMU_VER2_PDE_APERTURE_*` (bits 2:1), `DUAL_PDE_APERTURE_BIG_*` (bits 2:1),
/// and `DUAL_PDE_APERTURE_SMALL_*` (bits 66:65).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_VOL_TRUE: u64 = 1 << 3;
/// `NV_MMU_VER2_DUAL_PDE_ADDRESS_BIG_SHIFT` (`gv100/dev_mmu.h:602`): 256-byte granularity.
pub const DUAL_PDE_ADDRESS_BIG_SHIFT: u32 = 8;
/// `NV_MMU_VER2_DUAL_PDE_ADDRESS_BIG_VID` (`(35-3):(8-4)` = `32:4`, 29 bits covering 128 GiB).
pub const DUAL_PDE_ADDRESS_BIG_VID_MASK: u64 = 0x1fff_ffff;
/// `NV_MMU_VER2_DUAL_PDE_ADDRESS_BIG_SYS` (`53:(8-4)` = `53:4`, 50 bits covering 58-bit PA).
pub const DUAL_PDE_ADDRESS_BIG_SYS_MASK: u64 = 0x0003_ffff_ffff_ffff;

/// `NV_MMU_VER2_PTE_*` bitfields.
pub const PTE_VALID_TRUE: u64 = 1 << 0;
pub const PTE_APERTURE_VIDEO_MEMORY: u64 = 0 << 1;
pub const PTE_APERTURE_PEER_MEMORY: u64 = 1 << 1;
pub const PTE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PTE_APERTURE_SYSTEM_NON_COHERENT_MEMORY: u64 = 3 << 1;
pub const PTE_VOL_TRUE: u64 = 1 << 3;
pub const PTE_PRIVILEGE_TRUE: u64 = 1 << 5;
pub const PTE_READ_ONLY_TRUE: u64 = 1 << 6;
pub const PTE_ATOMIC_DISABLE_TRUE: u64 = 1 << 7;

/// `NV_MMU_PTE_KIND_*` for Pascal / Volta (`hwref/volta/gv100/dev_mmu.h`).
pub const PTE_KIND_PITCH: u64 = 0x00;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xca;
pub const PTE_KIND_GENERIC_16BX2: u64 = 0xfe;

/// `NV_MMU_PTE_KIND_*` for Turing / Ampere GA100 / Ada (`ampere/ga100/dev_mmu.h`).
pub const PTE_KIND_GENERIC_MEMORY_TURING: u64 = 0x06;
pub const PTE_KIND_INVALID_TURING: u64 = 0x07;
pub const PTE_KIND_GENERIC_NO_PLC_GA100: u64 = 0x09;
pub const PTE_KIND_SMSKED_MESSAGE_TURING: u64 = 0x0f;

/// Selects the architecture-exact generic block-linear PTE kind (`0x06` on Turing/Ampere/Ada,
/// `0xfe` on Pascal/Volta).
#[inline]
pub const fn generic_pte_kind(is_turing_or_later: bool) -> u64 {
    if is_turing_or_later {
        PTE_KIND_GENERIC_MEMORY_TURING
    } else {
        PTE_KIND_GENERIC_16BX2
    }
}

/// Extracts the 5 GV100 V2 page-table indices `(pde3, pde2, pde1, pde0, pte4k)` for `va`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16) {
    (
        ((va >> 47) & 0x3) as u16,
        ((va >> 38) & 0x1ff) as u16,
        ((va >> 29) & 0x1ff) as u16,
        ((va >> 21) & 0xff) as u16,
        ((va >> 12) & 0x1ff) as u16,
    )
}

/// Extracts the 5-bit `PTE_64K` index (`va[20:16]`, `0..32`) for `va` (`uvm_ampere_mmu.c:31`).
#[inline]
pub const fn va_index_64k(va: u64) -> u16 {
    ((va >> 16) & 0x1f) as u16
}

/// Returns `true` when a `PDE1` or low-64-bit `PDE0` word encodes a valid leaf PTE (`IS_PTE=1`).
#[inline]
pub const fn is_leaf_pte(entry: u64) -> bool {
    (entry & PDE_IS_PTE_TRUE) != 0
}

/// Exact MMU v2 single PDE (`NV_MMU_VER2_PDE_*`) for PDE3, PDE2, PDE1 with explicit `VOL` bit:
/// `volatile = true` matches stock UVM `single_pde_volta` (`VOL=1`), while `volatile = false`
/// on vidmem matches stock RM `gmmu_walk.c:759` / `memdescGetVolatility` (`VOL=0`, GPU L2-cached).
#[inline]
pub const fn make_single_pde_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    let aperture = if is_video {
        PDE_APERTURE_VIDEO_MEMORY
    } else {
        PDE_APERTURE_SYSTEM_COHERENT_MEMORY
    };
    let addr_bits = if is_video {
        ((phys >> 12) & 0x01ff_ffff) << 8
    } else {
        ((phys >> 12) & 0x003f_ffff_ffff_ffff) << 8
    };
    let vol = if volatile { PDE_VOL_TRUE } else { 0 };
    // IS_PDE_TRUE = 0 (bit 0 = 0).
    addr_bits | aperture | vol
}

/// Exact `single_pde_pascal` / `single_pde_volta` (`VOL=1`) for PDE3, PDE2, PDE1.
#[inline]
pub const fn make_single_pde(phys: u64, is_video: bool) -> u64 {
    make_single_pde_vol(phys, is_video, true)
}

/// Exact MMU v2 small half of the 128-bit PDE0 dual entry (`NV_MMU_VER2_DUAL_PDE_*_SMALL`)
/// with explicit `VOL` bit (upper 64 bits pointing to 4K PTEs).
#[inline]
pub const fn make_dual_pde_small_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    make_single_pde_vol(phys, is_video, volatile)
}

/// Exact `small_half_pde_pascal` / `small_half_pde_volta` (`VOL=1`, upper 64 bits of the
/// 128-bit PDE0 dual entry, pointing to 4K PTEs).
#[inline]
pub const fn make_dual_pde_small(phys: u64, is_video: bool) -> u64 {
    make_dual_pde_small_vol(phys, is_video, true)
}

/// Exact MMU v2 big half of the 128-bit PDE0 dual entry (`NV_MMU_VER2_DUAL_PDE_*_BIG`,
/// lower 64 bits `[63:0]` pointing to a 256-byte aligned 32-entry 64 KiB PTE table) with
/// explicit `VOL_BIG` bit (`uvm_volta_mmu.c:96-120`, `gv100/dev_mmu.h:564-603`).
///
/// `IS_PDE` (bit 0) is 0 (`NV_MMU_VER2_DUAL_PDE_IS_PDE_TRUE`), and the 256-byte aligned
/// physical address `phys >> 8` sits in bits `32:4` (vidmem) or `53:4` (sysmem).
#[inline]
pub const fn make_dual_pde_big_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    let aperture = if is_video {
        PDE_APERTURE_VIDEO_MEMORY
    } else {
        PDE_APERTURE_SYSTEM_COHERENT_MEMORY
    };
    let addr_bits = if is_video {
        ((phys >> DUAL_PDE_ADDRESS_BIG_SHIFT) & DUAL_PDE_ADDRESS_BIG_VID_MASK) << 4
    } else {
        ((phys >> DUAL_PDE_ADDRESS_BIG_SHIFT) & DUAL_PDE_ADDRESS_BIG_SYS_MASK) << 4
    };
    let vol = if volatile { PDE_VOL_TRUE } else { 0 };
    // IS_PDE_TRUE = 0 (bit 0 = 0).
    addr_bits | aperture | vol
}

/// Exact `big_half_pde_pascal` / `big_half_pde_volta` (`VOL_BIG=1`, lower 64 bits of the
/// 128-bit PDE0 dual entry, pointing to 64 KiB PTEs).
#[inline]
pub const fn make_dual_pde_big(phys: u64, is_video: bool) -> u64 {
    make_dual_pde_big_vol(phys, is_video, true)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244`) with explicit `NV_MMU_PTE_KIND_*`.
#[inline]
pub const fn make_pte_4k_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let aperture = if is_video {
        PTE_APERTURE_VIDEO_MEMORY
    } else {
        PTE_APERTURE_SYSTEM_COHERENT_MEMORY
    };
    let vol = if cached { 0 } else { PTE_VOL_TRUE };
    let ro = match prot {
        Protection::ReadOnly => PTE_READ_ONLY_TRUE,
        Protection::ReadWrite | Protection::ReadWriteAtomic => 0,
    };
    let atomic_disable = match prot {
        Protection::ReadWriteAtomic => 0,
        Protection::ReadOnly | Protection::ReadWrite => PTE_ATOMIC_DISABLE_TRUE,
    };
    let addr_bits = if is_video {
        ((phys >> 12) & 0x01ff_ffff) << 8
    } else {
        ((phys >> 12) & 0x003f_ffff_ffff_ffff) << 8
    };
    PTE_VALID_TRUE | aperture | vol | ro | atomic_disable | addr_bits | ((kind & 0xff) << 56)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244`) with `NV_MMU_PTE_KIND_PITCH`.
#[inline]
pub const fn make_pte_4k(phys: u64, is_video: bool, prot: Protection, cached: bool) -> u64 {
    make_pte_4k_kind(phys, is_video, prot, cached, PTE_KIND_PITCH)
}

/// Exact `make_pte_pascal` (`uvm_pascal_mmu.c:244-311`, `gv100/dev_mmu.h:604-642`) for
/// `NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` (`aperture = 1`) with 3-bit `peer_id` in bits `35:33`
/// (`NV_MMU_VER2_PTE_ADDRESS_VID_PEER`) and remote VRAM address in bits `32:8`.
#[inline]
pub const fn make_pte_peer_4k_kind(
    phys: u64,
    peer_id: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let vol = if cached { 0 } else { PTE_VOL_TRUE };
    let ro = match prot {
        Protection::ReadOnly => PTE_READ_ONLY_TRUE,
        Protection::ReadWrite | Protection::ReadWriteAtomic => 0,
    };
    let atomic_disable = match prot {
        Protection::ReadWriteAtomic => 0,
        Protection::ReadOnly | Protection::ReadWrite => PTE_ATOMIC_DISABLE_TRUE,
    };
    let addr_bits = ((phys >> 12) & 0x01ff_ffff) << 8;
    let peer_bits = ((peer_id & 0x7) as u64) << 33;
    PTE_VALID_TRUE
        | PTE_APERTURE_PEER_MEMORY
        | vol
        | ro
        | atomic_disable
        | addr_bits
        | peer_bits
        | ((kind & 0xff) << 56)
}

/// Architecture-aware SKED reflected PTE (`0x0f` on Turing/Ampere GA100/Ada, `0xca` on Pascal/Volta).
#[inline]
pub const fn make_sked_reflected_pte_for(is_turing_or_later: bool) -> u64 {
    let kind = if is_turing_or_later {
        PTE_KIND_SMSKED_MESSAGE_TURING
    } else {
        PTE_KIND_SMSKED_MESSAGE
    };
    PTE_VALID_TRUE | (kind << 56)
}

pub const fn make_sked_reflected_pte() -> u64 {
    make_sked_reflected_pte_for(false)
}

/// Exact `make_sparse_pte_pascal`: `VALID_FALSE | VOL_TRUE`.
#[inline]
pub const fn make_sparse_pte() -> u64 {
    PTE_VOL_TRUE
}

/// Exact `unmapped_pte_pascal(UVM_PAGE_SIZE_64K)` (`uvm_pascal_mmu.c:229-242`,
/// `uvm_page_tree_test.c:1774`): `VALID_FALSE | VOL_FALSE | PRIVILEGE_TRUE` (`0x20`).
///
/// In a mixed dual PDE0 where both BIG and SMALL halves are valid:
/// - `PTE_64K == 0` (`VALID=0, VOL=0, PRIV=0`) tells the MMU to fall through to `PTE_4K`.
/// - `PTE_64K == 0x20` (`VALID=0, VOL=0, PRIV=1`) tells the MMU to stop and ignore `PTE_4K`.
#[inline]
pub const fn make_unmapped_pte_64k() -> u64 {
    PTE_PRIVILEGE_TRUE
}

/// 64 KiB BIG leaf PTE (`PTE_64K` at depth 4, same 64-bit `NV_MMU_VER2_PTE` format as 4 KiB;
/// `uvm_ampere_mmu.c` reuses `make_pte_turing` for all page sizes).
#[inline]
pub const fn make_pte_64k_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_4k_kind(phys & !(PAGE_64K - 1), is_video, prot, cached, kind)
}

/// 2 MiB HUGE leaf PTE (`PDE0` low 64 bits at depth 3 with `IS_PTE=1`, high 64 bits = 0).
#[inline]
pub const fn make_pte_2m_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_4k_kind(phys & !(PAGE_2M - 1), is_video, prot, cached, kind)
}

/// 512 MiB HUGE leaf PTE (`PDE1` 64-bit slot at depth 2 on Ampere+ with `IS_PTE=1`;
/// `uvm_ampere_mmu.c:39-53`, `kern_gmmu_fmt_ga10x.c:55`).
#[inline]
pub const fn make_pte_512m_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_4k_kind(phys & !(PAGE_512M - 1), is_video, prot, cached, kind)
}

/// Peer-VRAM 64 KiB BIG leaf PTE (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`).
#[inline]
pub const fn make_pte_peer_64k_kind(
    phys: u64,
    peer_id: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_peer_4k_kind(phys & !(PAGE_64K - 1), peer_id, prot, cached, kind)
}

/// Peer-VRAM 2 MiB HUGE leaf PTE (`PDE0` low 64 bits at depth 3).
#[inline]
pub const fn make_pte_peer_2m_kind(
    phys: u64,
    peer_id: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_peer_4k_kind(phys & !(PAGE_2M - 1), peer_id, prot, cached, kind)
}

/// GA100 MMU V2 Static BAR1 P2P 4 KiB leaf PTE (`SYS_NONCOH` aperture 3, `VOL=1`,
/// `ATOMIC_DISABLE=1`, `PTE_KIND_GENERIC_MEMORY_TURING` = `0x06`, 40-bit PFN / 52-bit bus addr).
/// Matches stock non-atomic BAR1 P2P (`nv_gpu_ops.c:3560-3577`, 615 `:3687-3700`, and
/// `virt_mem_allocator_gh100.c:139-140`: `CACHE_SNOOP_DISABLE`, low byte `0x8f` RW / `0xcf` RO).
#[inline]
pub const fn make_pte_bar1_p2p_4k_kind(bar1_bus_addr: u64, prot: Protection, kind: u64) -> u64 {
    let ro = match prot {
        Protection::ReadOnly => PTE_READ_ONLY_TRUE,
        Protection::ReadWrite | Protection::ReadWriteAtomic => 0,
    };
    let addr_bits = ((bar1_bus_addr >> 12) & 0x0000_00ff_ffff_ffff) << 8;
    PTE_VALID_TRUE
        | PTE_APERTURE_SYSTEM_NON_COHERENT_MEMORY
        | PTE_VOL_TRUE
        | ro
        | PTE_ATOMIC_DISABLE_TRUE
        | addr_bits
        | ((kind & 0xff) << 56)
}

/// GA100 MMU V2 Static BAR1 P2P 64 KiB BIG leaf PTE.
#[inline]
pub const fn make_pte_bar1_p2p_64k_kind(bar1_bus_addr: u64, prot: Protection, kind: u64) -> u64 {
    make_pte_bar1_p2p_4k_kind(bar1_bus_addr & !(PAGE_64K - 1), prot, kind)
}

/// GA100 MMU V2 Static BAR1 P2P 2 MiB HUGE leaf PTE.
#[inline]
pub const fn make_pte_bar1_p2p_2m_kind(bar1_bus_addr: u64, prot: Protection, kind: u64) -> u64 {
    make_pte_bar1_p2p_4k_kind(bar1_bus_addr & !(PAGE_2M - 1), prot, kind)
}

/// GA100 MMU V2 Static BAR1 P2P 512 MiB HUGE leaf PTE (`PDE1` leaf on Ampere+).
#[inline]
pub const fn make_pte_bar1_p2p_512m_kind(bar1_bus_addr: u64, prot: Protection, kind: u64) -> u64 {
    make_pte_bar1_p2p_4k_kind(bar1_bus_addr & !(PAGE_512M - 1), prot, kind)
}

/// Derives the 4 KiB leaf PTE for subpage `page_idx` (`0..512`) inside a 2 MiB leaf PTE.
/// Because a 2 MiB leaf physical address has bits `[20:12]` == 0 (low 9 bits of PFN at bits `16:8`),
/// adding `(page_idx & 0x1ff) << 8` preserves aperture, peer ID, volatility, protection, and kind
/// bit-for-bit identically across VIDMEM, PEER, and SYSMEM apertures.
#[inline]
pub const fn split_pte_2m_to_4k(pte_2m: u64, page_idx: usize) -> u64 {
    pte_2m + (((page_idx as u64) & 0x1ff) << 8)
}

/// Derives the 4 KiB leaf PTE for subpage `sub_idx` (`0..16`) inside a 64 KiB BIG leaf PTE.
#[inline]
pub const fn split_pte_64k_to_4k(pte_64k: u64, sub_idx: usize) -> u64 {
    pte_64k + (((sub_idx as u64) & 0xf) << 8)
}

/// Derives the 2 MiB leaf PTE for `PDE0` slot `pde0_idx` (`0..256`) inside a 512 MiB leaf PTE.
#[inline]
pub const fn split_pte_512m_to_2m(pte_512m: u64, pde0_idx: usize) -> u64 {
    pte_512m + (((pde0_idx as u64) & 0xff) << 17)
}

/// Populates a 512-entry `PTE_4K` subtable from a split 2 MiB leaf PTE `pte_2m`, clearing ONLY
/// `[unmap_start, unmap_start + unmap_count)` and preserving every surviving 4 KiB page PTE.
/// Returns the number of surviving mapped 4 KiB pages.
pub fn build_split_2m_4k_ptes(
    pte_2m: u64,
    unmap_start: usize,
    unmap_count: usize,
    out: &mut [u64; PTE_4K_ENTRIES],
) -> usize {
    let start = if unmap_start < PTE_4K_ENTRIES {
        unmap_start
    } else {
        PTE_4K_ENTRIES
    };
    let end = start.saturating_add(unmap_count).min(PTE_4K_ENTRIES);
    let mut surviving = 0usize;
    let mut k = 0usize;
    while k < PTE_4K_ENTRIES {
        if k >= start && k < end {
            out[k] = core::hint::black_box(0u64);
        } else {
            out[k] = split_pte_2m_to_4k(pte_2m, k);
            surviving += 1;
        }
        k += 1;
    }
    surviving
}

/// Outcome of a break-before-make unmap that may split partially-covered huge/big leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmapResult {
    /// All PTEs in `[base, base + length)` were cleared cleanly.
    Ok,
    /// Pre-allocation of split page-table pages failed; ZERO live PTEs/PDEs were modified.
    NoMemory,
}

/// Abstract 5-level MMU V2 page-table store shared between the kernel `SysmemPageTree`
/// (`uvm_node.rs`) and host `MockMmu` unit tests (`mmu_v2.rs`).
pub trait PageTableOps {
    /// `false` when the store is not in the 5-level MMU V2 layout (an MMU V3 tree). Every
    /// public walker here then refuses it, fail closed: `range_cuts_live_leaf` reports a cut,
    /// `unmap_range_break_before_make` (and the managed unmap) returns `NoMemory`, and
    /// `split_2m_leaf_break_before_make` returns `false`, each without touching the tree.
    /// Walking it with MMU V2 indices would find nothing and read the range as unmapped.
    fn mmu_v2_layout(&self) -> bool {
        true
    }
    fn find_child(&self, parent: usize, slot: u16, level: u8) -> Option<usize>;
    fn read_entry(&self, page: usize, offset_bytes: u32) -> u64;
    fn write_entry(&self, page: usize, offset_bytes: u32, val: u64);

    /// Zeroes `count` consecutive 4 KiB PTEs starting at `start_slot` in 4K leaf `page`.
    /// Default writes 0 via `write_entry`; `SysmemPageTree` overrides this to batch bulk
    /// (`>= 64` PTE) VRAM leaf unmaps through the CE PT writer when enabled.
    fn zero_entries_4k(&self, page: usize, start_slot: usize, count: usize) {
        let mut k = 0usize;
        while k < count {
            self.write_entry(page, ((start_slot + k) as u32) * 8, 0);
            k += 1;
        }
    }

    /// Commits any pending batched bulk PTE updates before returning from an unmap walk.
    fn finish_bulk_pt_writes(&self) {}

    fn mask_has_bit(&self, page: usize, bit: usize) -> bool;
    fn mask_set_bit(&self, page: usize, bit: usize);
    fn mask_clear_bit(&self, page: usize, bit: usize);
    fn mask_set_range(&self, page: usize, start: usize, count: usize);
    fn mask_clear_range(&self, page: usize, start: usize, count: usize);
    fn mask_any_in_range(&self, page: usize, start: usize, count: usize) -> bool;
    fn mask_is_empty(&self, page: usize) -> bool;

    /// Allocates one zeroed page-table page + tracking slot in a reserved (unlinked) state
    /// without mutating any live PDE/PTE.
    fn alloc_raw_page(&mut self) -> Option<usize>;
    /// Releases an unlinked reserved page-table page back to its allocator immediately.
    fn free_raw_page(&mut self, page: usize);
    /// Attaches a pre-allocated reserved page as a live child of `(parent, slot, level)`
    /// without writing the parent PDE yet. Returns `(phys_addr, is_video)`. Infallible.
    fn attach_raw_page(&mut self, page: usize, parent: usize, slot: u16, level: u8) -> (u64, bool);

    fn pde_is_volatile(&self, child_is_video: bool) -> bool;
    fn sync_pt_writes(&self);
    fn flush_tlb(&self);
    fn mark_pending_free(&self, parent: usize, child: usize, level: u8);
    fn try_unlink_empty_pde0(&self, p1: usize, i1: u16, p0: usize);
}

/// Returns `true` if `boundary` falls strictly inside a live 512 MiB, 2 MiB, or 64 KiB leaf
/// (`leaf_start < boundary < leaf_end`). Does NOT consult `PTE_4K` existence so a cut 64 KiB
/// BIG PTE in a 2 MiB slot that also holds a 4 KiB SMALL table (e.g. 68 KiB map) is detected.
#[inline(never)]
fn boundary_cuts_live_leaf<T: PageTableOps>(ops: &T, boundary: u64) -> bool {
    let cut_512m = (boundary & (PAGE_512M - 1)) != 0;
    if !cut_512m {
        // Aligned to 512 MiB => also aligned to 2 MiB and 64 KiB.
        return false;
    }
    let cut_2m = (boundary & (PAGE_2M - 1)) != 0;
    let cut_64k = (boundary & (PAGE_64K - 1)) != 0;
    let (i3, i2, i1, i0, ip4k) = va_indices_4k(boundary);
    let Some(p2) = ops.find_child(0, i3, PT_LEVEL_PDE2) else {
        return false;
    };
    let Some(p1) = ops.find_child(p2, i2, PT_LEVEL_PDE1) else {
        return false;
    };
    if ops.mask_has_bit(p1, usize::from(i1)) {
        return true;
    }
    if !cut_2m {
        return false;
    }
    let Some(p0) = ops.find_child(p1, i1, PT_LEVEL_PDE0) else {
        return false;
    };
    if ops.mask_has_bit(p0, usize::from(i0)) {
        return true;
    }
    if !cut_64k {
        return false;
    }
    if let Some(big_pt) = ops.find_child(p0, i0, PT_LEVEL_PTE_64K) {
        let b64 = usize::from(ip4k) >> 4;
        if ops.mask_has_bit(big_pt, b64) {
            return true;
        }
    }
    false
}

/// Returns `true` if unmapping `[base, base + length)` would cut a live 512 MiB, 2 MiB, or
/// 64 KiB leaf PTE at either boundary (`base` or `base + length`).
#[inline(never)]
pub fn range_cuts_live_leaf<T: PageTableOps>(ops: &T, base: u64, length: u64) -> bool {
    if length == 0 {
        return false;
    }
    if !ops.mmu_v2_layout() {
        return true;
    }
    let Some(end_excl) = base.checked_add(length) else {
        return true;
    };
    boundary_cuts_live_leaf(ops, base) || boundary_cuts_live_leaf(ops, end_excl)
}

/// Counts the exact number of split PT pages (`0..=4`) needed at the start/end boundaries of
/// `[base, base + length)` before mutating any live PTE/PDE.
#[inline(never)]
fn count_split_pages_needed<T: PageTableOps>(ops: &T, base: u64, length: u64) -> usize {
    if length < PAGE_4K {
        return 0;
    }
    let end_excl = match base.checked_add(length) {
        Some(v) => v,
        None => return 0,
    };
    let end_last = end_excl - PAGE_4K;

    let mut needed = 0usize;
    let mut counted_512m: Option<u64> = None;
    let mut counted_2m_slot: Option<u64> = None;

    let boundaries = [base, end_last];
    let mut b_idx = 0usize;
    while b_idx < 2 {
        let va = boundaries[b_idx];
        let (i3, i2, i1, i0, ip4k) = va_indices_4k(va);
        let key_512m = va >> 29;
        let key_2m = va >> 21;

        if let Some(p2) = ops.find_child(0, i3, PT_LEVEL_PDE2) {
            if let Some(p1) = ops.find_child(p2, i2, PT_LEVEL_PDE1) {
                if ops.mask_has_bit(p1, usize::from(i1)) {
                    let leaf_start = va & !(PAGE_512M - 1);
                    let leaf_end = leaf_start.saturating_add(PAGE_512M);
                    let full_512m = base <= leaf_start && end_excl >= leaf_end;
                    if !full_512m {
                        if counted_512m != Some(key_512m) {
                            counted_512m = Some(key_512m);
                            needed += 1; // 1 PDE0 page for 512M -> 2M split
                        }
                        let m2_start = va & !(PAGE_2M - 1);
                        let m2_end = m2_start.saturating_add(PAGE_2M);
                        let full_2m = base <= m2_start && end_excl >= m2_end;
                        if !full_2m && counted_2m_slot != Some(key_2m) {
                            counted_2m_slot = Some(key_2m);
                            needed += 1; // 1 PTE_4K page for subsequent 2M -> 4K split
                        }
                    }
                } else if let Some(p0) = ops.find_child(p1, i1, PT_LEVEL_PDE0) {
                    if ops.mask_has_bit(p0, usize::from(i0)) {
                        let m2_start = va & !(PAGE_2M - 1);
                        let m2_end = m2_start.saturating_add(PAGE_2M);
                        let full_2m = base <= m2_start && end_excl >= m2_end;
                        if !full_2m && counted_2m_slot != Some(key_2m) {
                            counted_2m_slot = Some(key_2m);
                            needed += 1; // 1 PTE_4K page for 2M -> 4K split
                        }
                    } else if let Some(big_pt) = ops.find_child(p0, i0, PT_LEVEL_PTE_64K) {
                        if ops.find_child(p0, i0, PT_LEVEL_PTE_4K).is_none()
                            && counted_2m_slot != Some(key_2m)
                        {
                            let b64 = usize::from(ip4k) >> 4;
                            if ops.mask_has_bit(big_pt, b64) {
                                let k64_start = va & !(PAGE_64K - 1);
                                let k64_end = k64_start.saturating_add(PAGE_64K);
                                let full_64k = base <= k64_start && end_excl >= k64_end;
                                if !full_64k {
                                    counted_2m_slot = Some(key_2m);
                                    needed += 1; // 1 PTE_4K page for 64K -> 4K split
                                }
                            }
                        }
                    }
                }
            }
        }
        b_idx += 1;
    }
    needed
}

/// Splits a live 2 MiB `PDE0[i0]` leaf PTE into a pre-allocated `PTE_4K` subtable containing
/// ONLY surviving pages outside `[unmap_start, unmap_start + unmap_count)` using strict stock
/// break-before-make ordering (`uvm_va_block.c:6646-6665`):
/// 1. Populate the unlinked `PTE_4K` table and sync writes.
/// 2. BREAK: invalidate `PDE0[i0]` (low = 0, high = 0) and clear `p0`'s 2M mask bit.
/// 3. FLUSH TLB: wait for GPU TLBs to drop the old 2 MiB entry before linking 4 KiB PTEs.
/// 4. MAKE: attach `pt_page` and write `PDE0[i0]` high 64 bits = `SMALL` PDE.
#[inline(never)]
pub fn split_2m_leaf_break_before_make<T: PageTableOps>(
    ops: &mut T,
    p0: usize,
    i0: u16,
    unmap_start: usize,
    unmap_count: usize,
    pt_page: usize,
) -> bool {
    if !ops.mmu_v2_layout() {
        return false;
    }
    let slot_off = u32::from(i0) * 16;
    let pte_2m = ops.read_entry(p0, slot_off);
    if !is_leaf_pte(pte_2m) {
        return false;
    }
    let start = unmap_start.min(PTE_4K_ENTRIES);
    let end = start.saturating_add(unmap_count).min(PTE_4K_ENTRIES);

    let mut k = 0usize;
    while k < PTE_4K_ENTRIES {
        if k < start || k >= end {
            ops.write_entry(pt_page, (k as u32) * 8, split_pte_2m_to_4k(pte_2m, k));
        }
        k += 1;
    }
    if start > 0 {
        ops.mask_set_range(pt_page, 0, start);
    }
    if end < PTE_4K_ENTRIES {
        ops.mask_set_range(pt_page, end, PTE_4K_ENTRIES - end);
    }
    ops.sync_pt_writes();

    // BREAK: clear the 2 MiB leaf PTE completely and flush TLB BEFORE linking the 4K table.
    ops.write_entry(p0, slot_off, 0);
    ops.write_entry(p0, slot_off + 8, 0);
    ops.mask_clear_bit(p0, usize::from(i0));
    ops.flush_tlb();

    // MAKE: attach the populated PTE_4K table and write the SMALL PDE half.
    let (pt_phys, pt_is_video) = ops.attach_raw_page(pt_page, p0, i0, PT_LEVEL_PTE_4K);
    let small_pde = make_dual_pde_small_vol(pt_phys, pt_is_video, ops.pde_is_volatile(pt_is_video));
    ops.write_entry(p0, slot_off + 8, small_pde);
    ops.sync_pt_writes();
    true
}

/// Splits a live 512 MiB `PDE1[i1]` leaf PTE into a pre-allocated `PDE0` directory of 256 x 2 MiB
/// leaves using strict break-before-make ordering: populate unlinked `PDE0` -> sync -> BREAK
/// `PDE1[i1] = 0` -> `flush_tlb` -> MAKE `PDE1[i1] = single_pde(p0)`.
#[inline(never)]
fn split_512m_leaf_break_before_make<T: PageTableOps>(
    ops: &mut T,
    p1: usize,
    i1: u16,
    p0_page: usize,
) -> bool {
    let slot_off = u32::from(i1) * 8;
    let pte_512m = ops.read_entry(p1, slot_off);
    if !is_leaf_pte(pte_512m) {
        return false;
    }
    let mut j = 0usize;
    while j < 256 {
        ops.write_entry(p0_page, (j as u32) * 16, split_pte_512m_to_2m(pte_512m, j));
        j += 1;
    }
    ops.mask_set_range(p0_page, 0, 256);
    ops.sync_pt_writes();

    // BREAK: invalidate 512 MiB leaf and flush TLB BEFORE linking PDE0.
    ops.write_entry(p1, slot_off, 0);
    ops.mask_clear_bit(p1, usize::from(i1));
    ops.flush_tlb();

    // MAKE: attach PDE0 and write PDE1[i1].
    let (p0_phys, p0_is_video) = ops.attach_raw_page(p0_page, p1, i1, PT_LEVEL_PDE0);
    let pde = make_single_pde_vol(p0_phys, p0_is_video, ops.pde_is_volatile(p0_is_video));
    ops.write_entry(p1, slot_off, pde);
    ops.sync_pt_writes();
    true
}

/// Unmaps `[base, base + length)` across 512 MiB / 2 MiB / 64 KiB / 4 KiB MMU V2 leaves.
///
/// When `allow_split` is `true`:
/// - Pre-allocates every split PT page needed (`<= 4`) BEFORE mutating any live PTE/PDE. On OOM,
///   frees all pre-allocated pages and returns `UnmapResult::NoMemory` with the tree untouched.
/// - Executes every leaf split in strict stock break-before-make order (`uvm_va_block.c:6646-6649,
///   7063-7066, 7191-7195`): invalidate big PTE (or write `0x20` unmapped 64K PTE), `flush_tlb`,
///   link lower table / surviving PTEs (and switch 64K PTE `0x20 -> 0x00`), then caller flushes TLB.
#[inline(never)]
pub fn unmap_range_break_before_make<T: PageTableOps>(
    ops: &mut T,
    base: u64,
    length: u64,
    allow_split: bool,
) -> UnmapResult {
    if length < PAGE_4K {
        return UnmapResult::Ok;
    }
    if !ops.mmu_v2_layout() {
        return UnmapResult::NoMemory;
    }
    let aligned_len = length - (length % PAGE_4K);
    let mut reserve = [0usize; 4];
    let mut reserve_len = 0usize;

    if allow_split {
        let needed = count_split_pages_needed(ops, base, aligned_len);
        let mut r = 0usize;
        while r < needed {
            if let Some(page) = ops.alloc_raw_page() {
                reserve[reserve_len] = page;
                reserve_len += 1;
            } else {
                while reserve_len > 0 {
                    reserve_len -= 1;
                    ops.free_raw_page(reserve[reserve_len]);
                }
                return UnmapResult::NoMemory;
            }
            r += 1;
        }
    }

    let mut cur = 0u64;
    while cur < aligned_len {
        let va = base + cur;
        let rem = aligned_len - cur;
        let (i3, i2, i1, i0, ip4k) = va_indices_4k(va);

        let Some(p2) = ops.find_child(0, i3, PT_LEVEL_PDE2) else {
            let step = (1u64 << 47) - (va & ((1u64 << 47) - 1));
            cur += rem.min(step);
            continue;
        };
        let Some(p1) = ops.find_child(p2, i2, PT_LEVEL_PDE1) else {
            let step = (1u64 << 38) - (va & ((1u64 << 38) - 1));
            cur += rem.min(step);
            continue;
        };

        // 1) 512 MiB HUGE leaf PTE in PDE1[i1]
        if ops.mask_has_bit(p1, usize::from(i1)) {
            let full_512m = (va & (PAGE_512M - 1)) == 0 && rem >= PAGE_512M;
            if full_512m || !allow_split || reserve_len == 0 {
                ops.write_entry(p1, u32::from(i1) * 8, 0);
                ops.mask_clear_bit(p1, usize::from(i1));
                let step = PAGE_512M - (va & (PAGE_512M - 1));
                cur += rem.min(step);
                continue;
            }
            reserve_len -= 1;
            let p0_raw = reserve[reserve_len];
            if !split_512m_leaf_break_before_make(ops, p1, i1, p0_raw) {
                ops.free_raw_page(p0_raw);
                ops.write_entry(p1, u32::from(i1) * 8, 0);
                ops.mask_clear_bit(p1, usize::from(i1));
                let step = PAGE_512M - (va & (PAGE_512M - 1));
                cur += rem.min(step);
                continue;
            }
        }

        let Some(p0) = ops.find_child(p1, i1, PT_LEVEL_PDE0) else {
            let step = PAGE_512M - (va & (PAGE_512M - 1));
            cur += rem.min(step);
            continue;
        };

        let start_slot = usize::from(ip4k);
        let slots_in_leaf = PTE_4K_ENTRIES - start_slot;
        let rem_pages = (rem / PAGE_4K) as usize;
        let chunk_pages = rem_pages.min(slots_in_leaf);
        if chunk_pages == 0 {
            break;
        }
        let chunk_bytes = (chunk_pages as u64) * PAGE_4K;

        // 2) 2 MiB HUGE leaf PTE in PDE0[i0]
        if ops.mask_has_bit(p0, usize::from(i0)) {
            let full_2m = start_slot == 0 && chunk_pages == PTE_4K_ENTRIES;
            if !full_2m && allow_split && reserve_len > 0 {
                reserve_len -= 1;
                let pt_raw = reserve[reserve_len];
                if split_2m_leaf_break_before_make(ops, p0, i0, start_slot, chunk_pages, pt_raw) {
                    cur += chunk_bytes;
                    continue;
                }
                ops.free_raw_page(pt_raw);
            }
            let slot_off = u32::from(i0) * 16;
            ops.write_entry(p0, slot_off, 0);
            ops.write_entry(p0, slot_off + 8, 0);
            ops.mask_clear_bit(p0, usize::from(i0));
            ops.try_unlink_empty_pde0(p1, i1, p0);
            cur += chunk_bytes;
            continue;
        }

        // 3) 64 KiB BIG subtable under PDE0[i0] low 64 bits
        if let Some(big_pt) = ops.find_child(p0, i0, PT_LEVEL_PTE_64K) {
            let first_big = start_slot >> 4;
            let end_slot = start_slot + chunk_pages;
            let last_big = (end_slot - 1) >> 4;
            let big_count = last_big - first_big + 1;
            if ops.mask_any_in_range(big_pt, first_big, big_count) {
                let mut b = first_big;
                while b <= last_big {
                    if ops.mask_has_bit(big_pt, b) {
                        let b_start = b * PTE_4K_PER_64K;
                        let b_end = b_start + PTE_4K_PER_64K;
                        let partial = b_start < start_slot || b_end > end_slot;
                        if partial && allow_split {
                            let pte_64k = ops.read_entry(big_pt, (b as u32) * 8);
                            let small_opt = if let Some(s) = ops.find_child(p0, i0, PT_LEVEL_PTE_4K)
                            {
                                Some((s, false))
                            } else if reserve_len > 0 {
                                reserve_len -= 1;
                                Some((reserve[reserve_len], true))
                            } else {
                                None
                            };
                            if is_leaf_pte(pte_64k) {
                                if let Some((small_pt, newly_attached)) = small_opt {
                                    // BREAK: set BIG PTE to unmapped 0x20 (blocks fall-through to 4K)
                                    // and flush TLB BEFORE installing surviving 4K PTEs!
                                    ops.write_entry(big_pt, (b as u32) * 8, make_unmapped_pte_64k());
                                    ops.flush_tlb();

                                    // MAKE: populate surviving 4K PTEs (and link SMALL PDE if new).
                                    let mut sub = 0usize;
                                    while sub < PTE_4K_PER_64K {
                                        let s4k = b_start + sub;
                                        if s4k < start_slot || s4k >= end_slot {
                                            ops.write_entry(
                                                small_pt,
                                                (s4k as u32) * 8,
                                                split_pte_64k_to_4k(pte_64k, sub),
                                            );
                                            ops.mask_set_bit(small_pt, s4k);
                                        }
                                        sub += 1;
                                    }
                                    ops.sync_pt_writes();
                                    if newly_attached {
                                        let (pt_phys, pt_vid) = ops.attach_raw_page(
                                            small_pt,
                                            p0,
                                            i0,
                                            PT_LEVEL_PTE_4K,
                                        );
                                        let small_pde = make_dual_pde_small_vol(
                                            pt_phys,
                                            pt_vid,
                                            ops.pde_is_volatile(pt_vid),
                                        );
                                        ops.write_entry(p0, u32::from(i0) * 16 + 8, small_pde);
                                        ops.sync_pt_writes();
                                    }
                                    // FINISH SPLIT: switch BIG PTE 0x20 -> 0x00 (enable 4K fall-through).
                                    ops.write_entry(big_pt, (b as u32) * 8, 0);
                                    ops.mask_clear_bit(big_pt, b);
                                    b += 1;
                                    continue;
                                }
                            } else if let Some((small_pt, true)) = small_opt {
                                ops.free_raw_page(small_pt);
                            }
                        }
                        ops.write_entry(big_pt, (b as u32) * 8, 0);
                        ops.mask_clear_bit(big_pt, b);
                    }
                    b += 1;
                }
            }
            if ops.mask_is_empty(big_pt) {
                ops.write_entry(p0, u32::from(i0) * 16, 0);
                ops.mark_pending_free(p0, big_pt, PT_LEVEL_PTE_64K);
            }
        }

        // 4) 4 KiB SMALL subtable under PDE0[i0] high 64 bits
        if let Some(pt) = ops.find_child(p0, i0, PT_LEVEL_PTE_4K) {
            ops.zero_entries_4k(pt, start_slot, chunk_pages);
            ops.mask_clear_range(pt, start_slot, chunk_pages);
            if ops.mask_is_empty(pt) {
                ops.write_entry(p0, u32::from(i0) * 16 + 8, 0);
                ops.mark_pending_free(p0, pt, PT_LEVEL_PTE_4K);
            }
        }

        ops.try_unlink_empty_pde0(p1, i1, p0);
        cur += chunk_bytes;
    }

    ops.finish_bulk_pt_writes();

    while reserve_len > 0 {
        reserve_len -= 1;
        ops.free_raw_page(reserve[reserve_len]);
    }
    UnmapResult::Ok
}

/// Managed-memory GPU unmap entry point shared between `KernelUvmBackend::managed_unmap_gpu`
/// and host `MockMmu` unit tests.
///
/// In eager mode (`!on_demand`), managed pages are pinned coherent sysmem (`VOL=1`) with no
/// replayable fault path to refault unmapped sub-ranges back in, so GPU unmap is a no-op.
/// In `on_demand` mode, splits partially-covered leaves via strict break-before-make and returns
/// `UnmapResult::NoMemory` cleanly if split-table pre-allocation fails.
#[inline(never)]
pub fn managed_unmap_range_break_before_make<T: PageTableOps>(
    ops: &mut T,
    base: u64,
    length: u64,
    on_demand: bool,
) -> UnmapResult {
    if !on_demand {
        return UnmapResult::Ok;
    }
    unmap_range_break_before_make(ops, base, length, true)
}

/// Computes the bitmask within word `word_idx` (`0..8`) for the bit range `[start, start + count)`
/// inside a 512-bit table occupancy mask (`0 <= start <= 512`).
#[inline]
pub const fn slot_mask_word_bits(word_idx: usize, start: usize, count: usize) -> u64 {
    if count == 0 || word_idx >= 8 || start >= 512 {
        return 0;
    }
    let end = if start + count > 512 { 512 } else { start + count };
    let w_start = word_idx * 64;
    let w_end = w_start + 64;
    if end <= w_start || start >= w_end {
        return 0;
    }
    let lo = if start > w_start { start - w_start } else { 0 };
    let hi = if end < w_end { end - w_start } else { 64 };
    let width = hi - lo;
    if width == 64 {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << lo
    }
}

/// Maps `UvmGpuMappingAttributes` (`mapping_type`, `caching_type`) to `(Protection, cached)`
/// matching `uvm_mem_translate_gpu_attributes` / `uvm_map_external_allocation_on_gpu`.
///
/// `default_cached` is the allocation's own GPU cache attribute, used for the Default caching
/// type as stock RM does (`nvGpuOpsGetExternalAllocVolatility`, nv_gpu_ops.c: VOL only when
/// the memdesc is `NV_MEMORY_UNCACHED`). Vidmem defaults to cached; sysmem is cached only
/// when it was allocated with `NVOS32_ATTR2_GPU_CACHEABLE_YES` (mem_mgr_gm107.c:345-358).
#[inline]
pub const fn decode_external_attrs(
    mapping_type: u32,
    caching_type: u32,
    default_cached: bool,
) -> (Protection, bool) {
    let prot = match mapping_type {
        3 => Protection::ReadOnly,
        2 => Protection::ReadWrite,
        // 0 = Default, 1 = ReadWriteAtomic
        _ => Protection::ReadWriteAtomic,
    };
    let cached = match caching_type {
        1 => false, // ForceUncached
        2 => true,  // ForceCached
        // 0 = Default: the allocation's own GPU cache attribute
        _ => default_cached,
    };
    (prot, cached)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_caching_follows_the_allocation() {
        // Default caching type: whatever the allocation says.
        assert!(decode_external_attrs(0, 0, true).1);
        assert!(!decode_external_attrs(0, 0, false).1);
        // Forced types win over the allocation.
        assert!(!decode_external_attrs(0, 1, true).1);
        assert!(decode_external_attrs(0, 2, false).1);
        // A GPU-cacheable sysmem page maps with VOL=0, an uncacheable one with VOL=1.
        let cached = decode_external_attrs(2, 0, true).1;
        let uncached = decode_external_attrs(2, 0, false).1;
        let pa = 0x1_2345_6000;
        assert_eq!(make_pte_4k(pa, false, Protection::ReadWrite, cached) & PTE_VOL_TRUE, 0);
        assert_eq!(make_pte_4k(pa, false, Protection::ReadWrite, uncached) & PTE_VOL_TRUE, PTE_VOL_TRUE);
    }

    #[test]
    fn exact_pascal_volta_pte_encodings() {
        // SKED reflected PTE on Pascal/Volta: VALID=1, KIND=0xca (56..63)
        assert_eq!(make_sked_reflected_pte(), 0xca00_0000_0000_0001);
        // Sparse PTE: VALID=0, VOL=1
        assert_eq!(make_sparse_pte(), 0x0000_0000_0000_0008);

        // Sysmem coherent, uncached (VOL=1), ReadWriteAtomic (RO=0, ATOMIC_DISABLE=0)
        // phys = 0x1_2345_6000 -> (phys >> 12) << 8 = 0x1234_5600
        let pte = make_pte_4k(0x1_2345_6000, false, Protection::ReadWriteAtomic, false);
        assert_eq!(pte, 0x0000_0000_1234_560d);

        // Sysmem coherent, cached (VOL=0), ReadWrite (RO=0, ATOMIC_DISABLE=1 -> 0x80)
        let pte = make_pte_4k(0x1_2345_6000, false, Protection::ReadWrite, true);
        assert_eq!(pte, 0x0000_0000_1234_5685);

        // Vidmem, cached (VOL=0), ReadOnly (RO=1 -> 0x40, ATOMIC_DISABLE=1 -> 0x80)
        let pte = make_pte_4k(0x0000_7fdf_0000, true, Protection::ReadOnly, true);
        assert_eq!(pte, 0x0000_0000_07fd_f0c1);

        // Vidmem, cached (VOL=0), ReadWriteAtomic (RO=0, ATOMIC_DISABLE=0)
        let pte = make_pte_4k(0x0000_7fdf_0000, true, Protection::ReadWriteAtomic, true);
        assert_eq!(pte, 0x0000_0000_07fd_f001);

        // Vidmem BlockLinear (NV_MMU_PTE_KIND_GENERIC_16BX2 = 0xfe in bits 63:56)
        let pte_bl = make_pte_4k_kind(
            0x0000_7fdf_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_16BX2,
        );
        assert_eq!(pte_bl, 0xfe00_0000_07fd_f001);

        // Vidmem > 4 GiB (4.5 GiB = 0x1_2000_0000), 2 MiB-aligned huge-page PTE
        // phys >> 12 = 0x12_0000 -> << 8 = 0x1200_0000, VALID=1, VID=0, VOL=0 -> 0x1200_0001
        let pte_4g = make_pte_4k(0x1_2000_0000, true, Protection::ReadWriteAtomic, true);
        assert_eq!(pte_4g, 0x0000_0000_1200_0001);

        // Single PDE in sysmem coherent: IS_PDE=0, AP=2<<1 (0x4), VOL=1<<3 (0x8) -> 0xc
        assert_eq!(make_single_pde(0x2_0000_1000, false), 0x0000_0000_2000_010c);
        // Single PDE in vidmem: IS_PDE=0, AP=1<<1 (0x2), VOL=1<<3 (0x8) -> 0xa
        assert_eq!(make_single_pde(0x0_7ffe_0000, true), 0x0000_0000_07ff_e00a);

        // Peer memory PTE (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY` = 1<<1, VOL=1, ATOMIC_DISABLE=1)
        // phys = 0x1_2000_0000 -> (phys >> 12) << 8 = 0x1200_0000
        // peer_id = 3 -> 3 << 33 = 0x6_0000_0000
        // low byte = VALID(1) | PEER(2) | VOL(8) | ATOMIC_DISABLE(0x80) = 0x8b
        let pte_peer = make_pte_peer_4k_kind(
            0x1_2000_0000,
            3,
            Protection::ReadWrite,
            false,
            PTE_KIND_PITCH,
        );
        assert_eq!(pte_peer, 0x0000_0006_1200_008b);
    }

    /// PDEs of the UVM page trees (`uvm_node.rs` `find_or_alloc_child`). A sysmem child keeps
    /// the exact pre-`uvm_pt_vidmem` encoding (`VOL=1`); a vidmem child supports both
    /// `uvm_pt_vidmem=1` (`VOL=1`, stock UVM `single_pde_volta` / `small_half_pde_volta`) and
    /// `uvm_pt_vidmem=2` (`VOL=0`, GPU L2-cached, stock RM `gmmu_walk.c:759`).
    #[test]
    fn child_pde_encodings_per_aperture_and_vol() {
        let legacy_sys = |phys: u64| ((phys >> 12) & 0x003f_ffff_ffff_ffff) << 8 | 0x4 | 0x8;
        for phys in [
            0x1000u64,
            0x2_0000_1000,
            0x7f_ffff_f000,
            0x000f_ffff_ffff_f000,
            0x0000_0001_2345_6000,
        ] {
            assert_eq!(make_single_pde(phys, false), legacy_sys(phys));
            assert_eq!(make_dual_pde_small(phys, false), legacy_sys(phys));
            assert_eq!(make_single_pde_vol(phys, false, true), legacy_sys(phys));
            assert_eq!(make_dual_pde_small_vol(phys, false, true), legacy_sys(phys));
        }
        for phys in [0x20_0000u64, 0x4_0020_3000, 0x1f_ffff_f000] {
            let pde_vol = make_single_pde_vol(phys, true, true);
            assert_eq!(pde_vol & 1, 0, "IS_PDE");
            assert_eq!((pde_vol >> 1) & 3, 1, "APERTURE_VIDEO_MEMORY");
            assert_eq!(pde_vol & PDE_VOL_TRUE, PDE_VOL_TRUE, "VOL_TRUE for mode 1");
            assert_eq!((pde_vol >> 8) & 0x01ff_ffff, phys >> 12, "ADDRESS_VID 32:8");
            assert_eq!(pde_vol >> 33, 0, "no peer id / sys address bits");
            assert_eq!(make_single_pde(phys, true), pde_vol);
            assert_eq!(make_dual_pde_small_vol(phys, true, true), pde_vol);

            let pde_l2 = make_single_pde_vol(phys, true, false);
            assert_eq!(pde_l2 & 1, 0, "IS_PDE");
            assert_eq!((pde_l2 >> 1) & 3, 1, "APERTURE_VIDEO_MEMORY");
            assert_eq!(pde_l2 & PDE_VOL_TRUE, 0, "VOL_FALSE (L2-cached) for mode 2");
            assert_eq!((pde_l2 >> 8) & 0x01ff_ffff, phys >> 12, "ADDRESS_VID 32:8");
            assert_eq!(pde_l2 >> 33, 0, "no peer id / sys address bits");
            assert_eq!(pde_vol ^ pde_l2, PDE_VOL_TRUE);
            assert_eq!(make_dual_pde_small_vol(phys, true, false), pde_l2);
        }
        assert_eq!(make_single_pde_vol(0x4_0020_3000, true, true), 0x0000_0000_4002_030a);
        assert_eq!(make_single_pde_vol(0x4_0020_3000, true, false), 0x0000_0000_4002_0302);
    }

    #[test]
    fn va_indices_split_49_bit_va() {
        // 0x7f8dfac00000 -> bit 46..38, 37..29, 28..21, 20..12
        let (i3, i2, i1, i0, ip) = va_indices_4k(0x0000_7f8d_fac0_0000);
        assert_eq!(i3, 0);
        assert_eq!(i2, 0x1fe);
        assert_eq!(i1, 0x6f);
        assert_eq!(i0, 0xd6);
        assert_eq!(ip, 0);
    }

    #[test]
    fn sked_reflected_pte_selects_turing_ampere_kind_0x0f() {
        assert_eq!(make_sked_reflected_pte_for(false), 0xca00_0000_0000_0001);
        assert_eq!(make_sked_reflected_pte_for(true), 0x0f00_0000_0000_0001);
        assert_eq!(make_sked_reflected_pte(), 0xca00_0000_0000_0001);
    }

    /// Verifies exact bit-for-bit parity against stock 580 `uvm_page_tree_test.c:1774, 2005-2065`,
    /// `uvm_volta_mmu.c`, `uvm_turing_mmu.c`, and `uvm_ampere_mmu.c` for PDE0 BIG half, 64 KiB
    /// PTEs, 2 MiB PDE0 leaf PTEs, and 512 MiB PDE1 leaf PTEs.
    #[test]
    fn stock580_ampere_dual_pde_big_64k_2m_and_512m_bit_vectors() {
        // Exact stock 580 test vectors (`uvm_page_tree_test.c:2010-2048`):
        // alloc_big_sys = 0x3999_9999_9999_900 -> PDE0_BIG = 0x3999_9999_9999_9C
        // alloc_big_vid = 0x1BBB_BBBB_00       -> PDE0_BIG = 0x1BBB_BBBB_A
        // alloc_sys     = 0x3999_9999_9999_000 -> PDE0_SMALL = 0x3999_9999_9999_0C
        // alloc_vid     = 0x1BBB_BBB0_00       -> PDE0_SMALL = 0x1BBB_BBB0_A
        assert_eq!(
            make_dual_pde_big(0x3999_9999_9999_900, false),
            0x0039_9999_9999_999c
        );
        assert_eq!(
            make_dual_pde_big(0x0000_001b_bbbb_bb00, true),
            0x0000_0001_bbbb_bbba
        );
        assert_eq!(
            make_dual_pde_small(0x3999_9999_9999_000, false),
            0x0039_9999_9999_990c
        );
        assert_eq!(
            make_dual_pde_small(0x0000_001b_bbbb_b000, true),
            0x0000_0001_bbbb_bb0a
        );
        // L2-cached vidmem PDE0_BIG (uvm_pt_vidmem=2: VOL_BIG=0, APERTURE_BIG=VID=1<<1)
        assert_eq!(
            make_dual_pde_big_vol(0x0000_001b_bbbb_bb00, true, false),
            0x0000_0001_bbbb_bbb2
        );
        // 80 GiB VRAM (0x13_ffff_ff00) fits cleanly in 29-bit ADDRESS_BIG_VID (32:4)
        let big_80g = make_dual_pde_big_vol(0x13_ffff_ff00, true, true);
        assert_eq!(big_80g & 1, 0, "IS_PDE must be 0");
        assert_eq!((big_80g >> 1) & 3, 1, "APERTURE_BIG_VIDEO_MEMORY");
        assert_eq!(big_80g & PDE_VOL_TRUE, PDE_VOL_TRUE);
        assert_eq!((big_80g >> 4) & DUAL_PDE_ADDRESS_BIG_VID_MASK, 0x13_ffff_ff);
        assert_eq!(big_80g >> 33, 0, "upper bits above 32 must be 0 for vidmem");

        // Exact stock 580 `unmapped_pte(UVM_PAGE_SIZE_64K)` (`uvm_page_tree_test.c:1774`): 0x20
        assert_eq!(make_unmapped_pte_64k(), 0x20);

        // 512 MiB PDE1 leaf PTE on GA100:
        // PA = 0x10_2000_0000 (64.5 GiB, 512 MiB aligned), VIDMEM, cached (VOL=0),
        // ReadWriteAtomic (RO=0, ATOMIC_DISABLE=0), KIND=0x06 (GENERIC_MEMORY_TURING).
        // (phys >> 12) << 8 = 0x102_0000 << 8 = 0x1_0200_0000
        let pte_512m = make_pte_512m_kind(
            0x10_2000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert!(is_leaf_pte(pte_512m));
        assert_eq!(pte_512m, 0x0600_0001_0200_0001);

        // 2 MiB PDE0 leaf PTE: PA = 0x0_4020_0000 (1 GiB + 2 MiB)
        let pte_2m = make_pte_2m_kind(
            0x0_4020_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert!(is_leaf_pte(pte_2m));
        assert_eq!(pte_2m, 0x0600_0000_0402_0001);

        // 64 KiB BIG PTE: PA = 0x0_0021_0000
        let pte_64k = make_pte_64k_kind(
            0x0_0021_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert!(is_leaf_pte(pte_64k));
        assert_eq!(pte_64k, 0x0600_0000_0002_1001);
        assert_eq!(va_index_64k(0x7f8d_fac0_0000), 0);
        assert_eq!(va_index_64k(0x7f8d_fac1_0000), 1);
        assert_eq!(va_index_64k(0x7f8d_fadf_f000), 31);

        // GpuProperties::ampere_ga100 advertises 4K | 64K | 2M | 512M (`uvm_ampere_mmu.c:52`).
        let props = super::super::va_space::GpuProperties::ampere_ga100(0, [0x42; 16]);
        assert_eq!(props.page_sizes, PAGE_4K | PAGE_64K | PAGE_2M | PAGE_512M);
    }

    #[test]
    fn slot_mask_word_bits_handles_boundaries_and_64k_subranges() {
        // Full 512-slot range sets all 8 words to u64::MAX
        for w in 0..8 {
            assert_eq!(slot_mask_word_bits(w, 0, 512), u64::MAX);
        }
        // Single bit across word boundary (63, 64)
        assert_eq!(slot_mask_word_bits(0, 63, 2), 1u64 << 63);
        assert_eq!(slot_mask_word_bits(1, 63, 2), 1u64);
        assert_eq!(slot_mask_word_bits(2, 63, 2), 0);
        // 64 KiB chunk 1 = 4K slots [16..32)
        assert_eq!(slot_mask_word_bits(0, 16, 16), 0xffffu64 << 16);
        assert_eq!(slot_mask_word_bits(1, 16, 16), 0);
        // Empty count returns 0
        assert_eq!(slot_mask_word_bits(0, 0, 0), 0);
    }

    /// Hardware MMU V2 walk model verifying VA-slot unpoisoning (4K -> unmap -> TLB flush -> 2M,
    /// 2M -> unmap -> TLB flush -> 512M), mixed 4K+64K dual-PDE0 coexistence, and strict
    /// flush-before-free ordering.
    // Simulated 4 KiB page pool (16 pages of 512 u64 entries each)
    struct MockMmu {
        mem: [[u64; 512]; 16],
        in_use: [bool; 16],
        pending_free: [bool; 16],
        tlb_flushes: u32,
    }
    impl MockMmu {
        fn new() -> Self {
            Self {
                mem: [[0u64; 512]; 16],
                in_use: [false; 16],
                pending_free: [false; 16],
                tlb_flushes: 0,
            }
        }
        fn alloc(&mut self) -> usize {
            for i in 0..16 {
                if !self.in_use[i] {
                    self.in_use[i] = true;
                    self.pending_free[i] = false;
                    self.mem[i] = [0u64; 512];
                    return i;
                }
            }
            panic!("mock pool exhausted");
        }
        fn phys(idx: usize) -> u64 {
            ((idx as u64) + 1) * PAGE_4K
        }
        fn idx_of(phys: u64) -> usize {
            ((phys / PAGE_4K) - 1) as usize
        }
        fn defer_free(&mut self, idx: usize) {
            // Page must remain allocated until flush_tlb completes!
            assert!(self.in_use[idx]);
            self.pending_free[idx] = true;
        }
        fn flush_tlb(&mut self) {
            self.tlb_flushes += 1;
            for i in 0..16 {
                if self.pending_free[i] {
                    self.in_use[i] = false;
                    self.pending_free[i] = false;
                    self.mem[i] = [0xdead_beef_dead_beef; 512];
                }
            }
        }
        /// Exact GA100 hardware MMU V2 page-table walker returning `(pa, page_size)`.
        fn hw_walk(&self, root_idx: usize, va: u64) -> Option<(u64, u64)> {
            let (i3, i2, i1, i0, ip4k) = va_indices_4k(va);
            let e3 = self.mem[root_idx][usize::from(i3)];
            if (e3 & 6) == 0 {
                return None;
            }
            let p2 = Self::idx_of(((e3 >> 8) & 0x01ff_ffff) << 12);
            let e2 = self.mem[p2][usize::from(i2)];
            if (e2 & 6) == 0 {
                return None;
            }
            let p1 = Self::idx_of(((e2 >> 8) & 0x01ff_ffff) << 12);
            let e1 = self.mem[p1][usize::from(i1)];
            if is_leaf_pte(e1) {
                // 512 MiB PDE1 leaf PTE!
                let pa = (((e1 >> 8) & 0x01ff_ffff) << 12) | (va & (PAGE_512M - 1));
                return Some((pa, PAGE_512M));
            }
            if (e1 & 6) == 0 {
                return None;
            }
            let p0 = Self::idx_of(((e1 >> 8) & 0x01ff_ffff) << 12);
            let e0_lo = self.mem[p0][usize::from(i0) * 2];
            let e0_hi = self.mem[p0][usize::from(i0) * 2 + 1];
            if is_leaf_pte(e0_lo) {
                // 2 MiB PDE0 leaf PTE!
                let pa = (((e0_lo >> 8) & 0x01ff_ffff) << 12) | (va & (PAGE_2M - 1));
                return Some((pa, PAGE_2M));
            }
            // Dual PDE0: check BIG (64K) first; if BIG PTE is 0, fall through to SMALL (4K).
            if (e0_lo & 6) != 0 {
                let big_phys = ((e0_lo >> 4) & DUAL_PDE_ADDRESS_BIG_VID_MASK) << 8;
                let big_pt = Self::idx_of(big_phys);
                let ib = usize::from(va_index_64k(va));
                let pte_big = self.mem[big_pt][ib];
                if is_leaf_pte(pte_big) {
                    let pa = (((pte_big >> 8) & 0x01ff_ffff) << 12) | (va & (PAGE_64K - 1));
                    return Some((pa, PAGE_64K));
                }
                if (pte_big & PTE_PRIVILEGE_TRUE) != 0 {
                    // Unmapped big PTE (0x20) stops the walk and ignores 4K PTEs.
                    return None;
                }
            }
            if (e0_hi & 6) != 0 {
                let small_phys = ((e0_hi >> 8) & 0x01ff_ffff) << 12;
                let small_pt = Self::idx_of(small_phys);
                let pte_small = self.mem[small_pt][usize::from(ip4k)];
                if is_leaf_pte(pte_small) {
                    let pa = (((pte_small >> 8) & 0x01ff_ffff) << 12) | (va & (PAGE_4K - 1));
                    return Some((pa, PAGE_4K));
                }
            }
            None
        }
    }


    #[test]
    fn mmu_v2_hardware_walk_unpoisoning_mixed_dual_pde0_and_deferred_free() {
        let mut mmu = MockMmu::new();
        let root = mmu.alloc();
        let p2 = mmu.alloc();
        let p1 = mmu.alloc();
        let p0 = mmu.alloc();
        let va_base = 0x0000_0040_0000_0000u64; // 512 MiB-aligned VA
        let (i3, i2, i1, i0, _) = va_indices_4k(va_base);
        mmu.mem[root][usize::from(i3)] = make_single_pde(MockMmu::phys(p2), true);
        mmu.mem[p2][usize::from(i2)] = make_single_pde(MockMmu::phys(p1), true);
        mmu.mem[p1][usize::from(i1)] = make_single_pde(MockMmu::phys(p0), true);

        // 1) Mixed 4K + 64K inside the same 2 MiB PDE0 slot:
        //    chunk 0 (va_base + 0..64K) mapped via PDE0_BIG -> PTE_64K[0]
        //    chunk 1 subpage 3 (va_base + 64K + 12K) mapped via PDE0_SMALL -> PTE_4K[19]
        let big_pt = mmu.alloc();
        let small_pt = mmu.alloc();
        mmu.mem[p0][usize::from(i0) * 2] = make_dual_pde_big(MockMmu::phys(big_pt), true);
        mmu.mem[p0][usize::from(i0) * 2 + 1] = make_dual_pde_small(MockMmu::phys(small_pt), true);
        mmu.mem[big_pt][0] = make_pte_64k_kind(
            0x0_1000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        mmu.mem[small_pt][19] = make_pte_4k_kind(
            0x0_2000_3000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(mmu.hw_walk(root, va_base + 0x1234), Some((0x0_1000_1234, PAGE_64K)));
        assert_eq!(mmu.hw_walk(root, va_base + PAGE_64K + 0x3456), Some((0x0_2000_3456, PAGE_4K)));
        assert_eq!(mmu.hw_walk(root, va_base + PAGE_64K), None);

        // 2) Unmap 64K chunk -> clears PDE0_BIG only, PDE0_SMALL stays live, big_pt deferred until TLB flush.
        mmu.mem[big_pt][0] = 0;
        mmu.mem[p0][usize::from(i0) * 2] = 0;
        mmu.defer_free(big_pt);
        assert!(mmu.in_use[big_pt], "must NOT free PT page before TLB flush");
        assert_eq!(mmu.hw_walk(root, va_base + PAGE_64K + 0x3456), Some((0x0_2000_3456, PAGE_4K)));
        mmu.flush_tlb();
        assert!(!mmu.in_use[big_pt], "reclaimed after TLB flush");

        // 3) Unmap 4K page -> clears PDE0_SMALL, unpoisons 2 MiB VA slot -> 2 MiB leaf PTE succeeds!
        mmu.mem[small_pt][19] = 0;
        mmu.mem[p0][usize::from(i0) * 2 + 1] = 0;
        mmu.defer_free(small_pt);
        mmu.flush_tlb();
        assert!(!mmu.in_use[small_pt]);

        mmu.mem[p0][usize::from(i0) * 2] = make_pte_2m_kind(
            0x0_4000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        mmu.mem[p0][usize::from(i0) * 2 + 1] = 0;
        assert_eq!(mmu.hw_walk(root, va_base + 0x12_3456), Some((0x0_4012_3456, PAGE_2M)));

        // 4) Unmap 2 MiB page -> PDE0 now empty -> unlink PDE0 from PDE1 -> flush TLB -> 512 MiB PDE1 leaf succeeds!
        mmu.mem[p0][usize::from(i0) * 2] = 0;
        mmu.mem[p1][usize::from(i1)] = 0;
        mmu.defer_free(p0);
        assert!(mmu.in_use[p0], "PDE0 must remain valid until TLB flush");
        mmu.flush_tlb();
        assert!(!mmu.in_use[p0]);

        mmu.mem[p1][usize::from(i1)] = make_pte_512m_kind(
            0x1_0000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(
            mmu.hw_walk(root, va_base + 0x1234_5678),
            Some((0x1_1234_5678, PAGE_512M))
        );
    }

    #[test]
    fn partial_unmap_of_2m_managed_leaf_preserves_surviving_pages() {
        let mut mmu = MockMmu::new();
        let root = mmu.alloc();
        let p2 = mmu.alloc();
        let p1 = mmu.alloc();
        let p0 = mmu.alloc();

        let va_base = 0x7f00_4000_0000u64;
        let phys_base = 0x0000_0001_2000_0000u64; // 2 MiB-aligned order-9 split sysmem block
        let (i3, i2, i1, i0, _) = va_indices_4k(va_base);

        mmu.mem[root][usize::from(i3)] = make_single_pde(MockMmu::phys(p2), false);
        mmu.mem[p2][usize::from(i2)] = make_single_pde(MockMmu::phys(p1), false);
        mmu.mem[p1][usize::from(i1)] = make_single_pde(MockMmu::phys(p0), false);

        // Install 2 MiB managed leaf PTE (sysmem, VOL=1, RW+Atomic, Turing/Ampere kind 0x06).
        let pte_2m = make_pte_2m_kind(
            phys_base,
            false,
            Protection::ReadWriteAtomic,
            false,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        mmu.mem[p0][usize::from(i0) * 2] = pte_2m;
        mmu.mem[p0][usize::from(i0) * 2 + 1] = 0;

        // Whole 2 MiB range initially walks as a 2 MiB leaf.
        assert_eq!(mmu.hw_walk(root, va_base), Some((phys_base, PAGE_2M)));
        assert_eq!(
            mmu.hw_walk(root, va_base + 0x10_0000),
            Some((phys_base + 0x10_0000, PAGE_2M))
        );

        // Partial unmap of [4 KiB .. 1 MiB) -> slots [1 .. 256) (255 pages unmapped, 257 survive).
        let unmap_start = 1usize;
        let unmap_count = 255usize;
        let pt4k = mmu.alloc();
        let surviving = build_split_2m_4k_ptes(pte_2m, unmap_start, unmap_count, &mut mmu.mem[pt4k]);
        assert_eq!(surviving, 512 - 255);
        // Install SMALL half FIRST, then clear low 64-bit 2 MiB leaf PTE.
        mmu.mem[p0][usize::from(i0) * 2 + 1] = make_dual_pde_small(MockMmu::phys(pt4k), false);
        mmu.mem[p0][usize::from(i0) * 2] = 0;

        // Verify page 0 (before hole) and pages 256..512 (after hole) stay mapped with exact PTEs,
        // while pages 1..256 (4 KiB..1 MiB) are unmapped!
        for k in 0..512usize {
            let va = va_base + (k as u64) * PAGE_4K;
            let expected_phys = phys_base + (k as u64) * PAGE_4K;
            if k >= unmap_start && k < unmap_start + unmap_count {
                assert_eq!(mmu.mem[pt4k][k], 0);
                assert_eq!(mmu.hw_walk(root, va), None, "slot {k} must be unmapped");
            } else {
                let want_pte = make_pte_4k_kind(
                    expected_phys,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    PTE_KIND_GENERIC_MEMORY_TURING,
                );
                assert_eq!(mmu.mem[pt4k][k], want_pte, "slot {k} PTE mismatch");
                assert_eq!(
                    mmu.hw_walk(root, va + 0x123),
                    Some((expected_phys + 0x123, PAGE_4K)),
                    "slot {k} must survive partial unmap"
                );
            }
        }

        // Verify split_pte_2m_to_4k, split_pte_64k_to_4k, and split_pte_512m_to_2m across VID/PEER/SYS.
        let vid_2m = make_pte_2m_kind(
            0x2_0000_0000,
            true,
            Protection::ReadOnly,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(
            split_pte_2m_to_4k(vid_2m, 511),
            make_pte_4k_kind(
                0x2_0000_0000 + 511 * PAGE_4K,
                true,
                Protection::ReadOnly,
                true,
                PTE_KIND_GENERIC_MEMORY_TURING
            )
        );
        let peer_2m = make_pte_peer_2m_kind(
            0x1_0000_0000,
            5,
            Protection::ReadWrite,
            false,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(
            split_pte_2m_to_4k(peer_2m, 333),
            make_pte_peer_4k_kind(
                0x1_0000_0000 + 333 * PAGE_4K,
                5,
                Protection::ReadWrite,
                false,
                PTE_KIND_GENERIC_MEMORY_TURING
            )
        );
        let big_64k = make_pte_64k_kind(
            0x0_4001_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(
            split_pte_64k_to_4k(big_64k, 15),
            make_pte_4k_kind(
                0x0_4001_0000 + 15 * PAGE_4K,
                true,
                Protection::ReadWriteAtomic,
                true,
                PTE_KIND_GENERIC_MEMORY_TURING
            )
        );
        let huge_512m = make_pte_512m_kind(
            0x1_0000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY_TURING,
        );
        assert_eq!(
            split_pte_512m_to_2m(huge_512m, 255),
            make_pte_2m_kind(
                0x1_0000_0000 + 255 * PAGE_2M,
                true,
                Protection::ReadWriteAtomic,
                true,
                PTE_KIND_GENERIC_MEMORY_TURING
            )
        );
    }

    #[test]
    fn break_before_make_splits_and_oom_rollback_on_mock_mmu() {
        extern crate alloc;
        use alloc::vec::Vec;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Ev {
            Break512M(usize, u16),
            Break2M(usize, u16),
            Break64KUnmapped(usize, usize),
            FlushTlb,
            LinkPde0(usize, u16),
            LinkSmall(usize, u16),
            Clear64KFallthrough(usize, usize),
        }

        use core::cell::{Cell, RefCell};

        struct CellMmu {
            mmu: RefCell<MockMmu>,
            parent: [Cell<u32>; 16],
            slot: [Cell<u16>; 16],
            level: [Cell<u8>; 16],
            live: [Cell<bool>; 16],
            mask: [[Cell<u64>; 8]; 16],
            oom_after: Option<usize>,
            allocs: usize,
            events: RefCell<Vec<Ev>>,
        }

        impl CellMmu {
            fn new() -> Self {
                Self {
                    mmu: RefCell::new(MockMmu::new()),
                    parent: [const { Cell::new(u32::MAX) }; 16],
                    slot: [const { Cell::new(0) }; 16],
                    level: [const { Cell::new(0xff) }; 16],
                    live: [const { Cell::new(false) }; 16],
                    mask: [const { [const { Cell::new(0u64) }; 8] }; 16],
                    oom_after: None,
                    allocs: 0,
                    events: RefCell::new(Vec::new()),
                }
            }
            fn alloc_linked(&mut self, parent: u32, slot: u16, level: u8) -> usize {
                let idx = self.mmu.borrow_mut().alloc();
                self.parent[idx].set(parent);
                self.slot[idx].set(slot);
                self.level[idx].set(level);
                self.live[idx].set(true);
                for w in &self.mask[idx] {
                    w.set(0);
                }
                idx
            }
            fn hw_walk(&self, root: usize, va: u64) -> Option<(u64, u64)> {
                self.mmu.borrow().hw_walk(root, va)
            }
            fn in_use_count(&self) -> usize {
                self.mmu.borrow().in_use.iter().filter(|&&b| b).count()
            }
            fn take_events(&self) -> Vec<Ev> {
                core::mem::take(&mut *self.events.borrow_mut())
            }
        }

        impl PageTableOps for CellMmu {
            fn find_child(&self, parent: usize, slot: u16, level: u8) -> Option<usize> {
                (1..16).find(|&i| {
                    self.live[i].get()
                        && self.parent[i].get() == parent as u32
                        && self.slot[i].get() == slot
                        && self.level[i].get() == level
                })
            }
            fn read_entry(&self, page: usize, offset_bytes: u32) -> u64 {
                self.mmu.borrow().mem[page][(offset_bytes / 8) as usize]
            }
            fn write_entry(&self, page: usize, offset_bytes: u32, val: u64) {
                let qw = (offset_bytes / 8) as usize;
                let mut m = self.mmu.borrow_mut();
                let prev = m.mem[page][qw];
                let lvl = self.level[page].get();
                if lvl == PT_LEVEL_PDE1 && val == 0 && is_leaf_pte(prev) {
                    self.events.borrow_mut().push(Ev::Break512M(page, qw as u16));
                } else if lvl == PT_LEVEL_PDE1 && val != 0 && !is_leaf_pte(val) {
                    assert_eq!(prev, 0, "PDE1 must be broken before linking PDE0");
                    self.events.borrow_mut().push(Ev::LinkPde0(page, qw as u16));
                } else if lvl == PT_LEVEL_PDE0 && (qw & 1) == 0 && val == 0 && is_leaf_pte(prev) {
                    self.events.borrow_mut().push(Ev::Break2M(page, (qw / 2) as u16));
                } else if lvl == PT_LEVEL_PDE0 && (qw & 1) == 1 && val != 0 {
                    assert!(
                        !is_leaf_pte(m.mem[page][qw - 1]),
                        "2M leaf must be invalidated before linking SMALL PDE"
                    );
                    self.events.borrow_mut().push(Ev::LinkSmall(page, (qw / 2) as u16));
                } else if lvl == PT_LEVEL_PTE_64K && val == make_unmapped_pte_64k() {
                    self.events.borrow_mut().push(Ev::Break64KUnmapped(page, qw));
                } else if lvl == PT_LEVEL_PTE_64K && val == 0 && prev == make_unmapped_pte_64k() {
                    self.events.borrow_mut().push(Ev::Clear64KFallthrough(page, qw));
                }
                m.mem[page][qw] = val;
            }
            fn mask_has_bit(&self, page: usize, bit: usize) -> bool {
                bit < 512 && (self.mask[page][bit >> 6].get() & (1u64 << (bit & 63))) != 0
            }
            fn mask_set_bit(&self, page: usize, bit: usize) {
                if bit < 512 {
                    let w = bit >> 6;
                    self.mask[page][w].set(self.mask[page][w].get() | (1u64 << (bit & 63)));
                }
            }
            fn mask_clear_bit(&self, page: usize, bit: usize) {
                if bit < 512 {
                    let w = bit >> 6;
                    self.mask[page][w].set(self.mask[page][w].get() & !(1u64 << (bit & 63)));
                }
            }
            fn mask_set_range(&self, page: usize, start: usize, count: usize) {
                if count == 0 || start >= 512 {
                    return;
                }
                let end = (start + count).min(512);
                let mut w = start >> 6;
                let last = (end - 1) >> 6;
                while w <= last {
                    let bits = slot_mask_word_bits(w, start, end - start);
                    self.mask[page][w].set(self.mask[page][w].get() | bits);
                    w += 1;
                }
            }
            fn mask_clear_range(&self, page: usize, start: usize, count: usize) {
                if count == 0 || start >= 512 {
                    return;
                }
                let end = (start + count).min(512);
                let mut w = start >> 6;
                let last = (end - 1) >> 6;
                while w <= last {
                    let bits = slot_mask_word_bits(w, start, end - start);
                    self.mask[page][w].set(self.mask[page][w].get() & !bits);
                    w += 1;
                }
            }
            fn mask_any_in_range(&self, page: usize, start: usize, count: usize) -> bool {
                if count == 0 || start >= 512 {
                    return false;
                }
                let end = (start + count).min(512);
                let mut w = start >> 6;
                let last = (end - 1) >> 6;
                while w <= last {
                    let bits = slot_mask_word_bits(w, start, end - start);
                    if (self.mask[page][w].get() & bits) != 0 {
                        return true;
                    }
                    w += 1;
                }
                false
            }
            fn mask_is_empty(&self, page: usize) -> bool {
                self.mask[page].iter().all(|w| w.get() == 0)
            }
            fn alloc_raw_page(&mut self) -> Option<usize> {
                if self.oom_after.is_some_and(|lim| self.allocs >= lim) {
                    return None;
                }
                self.allocs += 1;
                let idx = self.mmu.borrow_mut().alloc();
                self.parent[idx].set(u32::MAX);
                self.slot[idx].set(0);
                self.level[idx].set(0xff);
                self.live[idx].set(false);
                for w in &self.mask[idx] {
                    w.set(0);
                }
                Some(idx)
            }
            fn free_raw_page(&mut self, page: usize) {
                self.mmu.borrow_mut().in_use[page] = false;
                self.live[page].set(false);
                self.parent[page].set(u32::MAX);
                self.level[page].set(0xff);
            }
            fn attach_raw_page(&mut self, page: usize, parent: usize, slot: u16, level: u8) -> (u64, bool) {
                self.parent[page].set(parent as u32);
                self.slot[page].set(slot);
                self.level[page].set(level);
                self.live[page].set(true);
                (MockMmu::phys(page), false)
            }
            fn pde_is_volatile(&self, _child_is_video: bool) -> bool {
                true
            }
            fn sync_pt_writes(&self) {}
            fn flush_tlb(&self) {
                self.events.borrow_mut().push(Ev::FlushTlb);
                self.mmu.borrow_mut().flush_tlb();
            }
            fn mark_pending_free(&self, _parent: usize, child: usize, _level: u8) {
                self.live[child].set(false);
                self.parent[child].set(u32::MAX);
                self.mmu.borrow_mut().defer_free(child);
            }
            fn try_unlink_empty_pde0(&self, p1: usize, i1: u16, p0: usize) {
                if !self.mask_is_empty(p0) {
                    return;
                }
                let has_child = (1..16).any(|i| self.live[i].get() && self.parent[i].get() == p0 as u32);
                if !has_child {
                    self.write_entry(p1, u32::from(i1) * 8, 0);
                    self.mark_pending_free(p1, p0, PT_LEVEL_PDE0);
                }
            }
        }

        // Case 1: 2 MiB managed leaf partial unmap [4 KiB .. 1 MiB) -> strict BREAK -> FLUSH -> MAKE.
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0 = cm.alloc_linked(p1 as u32, 0, PT_LEVEL_PDE0);
            let va_base = 0x0u64;
            let phys_base = 0x1_2000_0000u64;
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            cm.write_entry(p1, 0, make_single_pde(MockMmu::phys(p0), false));
            let pte_2m = make_pte_2m_kind(
                phys_base,
                false,
                Protection::ReadWriteAtomic,
                false,
                PTE_KIND_GENERIC_MEMORY_TURING,
            );
            cm.write_entry(p0, 0, pte_2m);
            cm.mask_set_bit(p0, 0);
            cm.take_events();

            // Eager mode (!on_demand): managed GPU unmap is a complete no-op (zero writes, zero flushes).
            let pages_before = cm.in_use_count();
            assert_eq!(
                managed_unmap_range_break_before_make(&mut cm, va_base + PAGE_4K, (1u64 << 20) - PAGE_4K, false),
                UnmapResult::Ok
            );
            assert_eq!(cm.in_use_count(), pages_before);
            assert!(cm.take_events().is_empty());
            assert_eq!(cm.hw_walk(root, va_base + PAGE_4K), Some((phys_base + PAGE_4K, PAGE_2M)));

            // on_demand OOM pre-allocation: fails cleanly with ZERO live PTEs mutated and ZERO leaked pages!
            cm.oom_after = Some(0);
            assert_eq!(
                managed_unmap_range_break_before_make(&mut cm, va_base + PAGE_4K, (1u64 << 20) - PAGE_4K, true),
                UnmapResult::NoMemory
            );
            assert_eq!(cm.in_use_count(), pages_before);
            assert!(cm.take_events().is_empty());
            assert_eq!(cm.hw_walk(root, va_base + PAGE_4K), Some((phys_base + PAGE_4K, PAGE_2M)));

            // on_demand with memory available: executes strict break-before-make split.
            cm.oom_after = None;
            assert_eq!(
                managed_unmap_range_break_before_make(&mut cm, va_base + PAGE_4K, (1u64 << 20) - PAGE_4K, true),
                UnmapResult::Ok
            );
            cm.flush_tlb();
            let evs = cm.take_events();
            assert_eq!(evs, alloc::vec![Ev::Break2M(p0, 0), Ev::FlushTlb, Ev::LinkSmall(p0, 0), Ev::FlushTlb]);
            assert_eq!(cm.hw_walk(root, va_base), Some((phys_base, PAGE_4K)));
            assert_eq!(cm.hw_walk(root, va_base + PAGE_4K), None);
            assert_eq!(cm.hw_walk(root, va_base + (1u64 << 20) - PAGE_4K), None);
            assert_eq!(
                cm.hw_walk(root, va_base + (1u64 << 20)),
                Some((phys_base + (1u64 << 20), PAGE_4K))
            );
        }

        // Case 2: 512 MiB -> 2 MiB -> 4 KiB cascade partial unmap + partial OOM rollback.
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            let phys_512m = 0x2_0000_0000u64;
            cm.write_entry(
                p1,
                0,
                make_pte_512m_kind(
                    phys_512m,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                    PTE_KIND_GENERIC_MEMORY_TURING,
                ),
            );
            cm.mask_set_bit(p1, 0);
            cm.take_events();

            // Unmap [4 KiB .. 5 MiB - 4 KiB): needs 3 pages (1 PDE0 + 2 PTE_4K).
            // Allow only 2 allocs -> 3rd fails -> rolls back first 2 pages, zero live writes!
            let pages_before = cm.in_use_count();
            cm.oom_after = Some(2);
            assert_eq!(
                unmap_range_break_before_make(&mut cm, PAGE_4K, (5u64 << 20) - 2 * PAGE_4K, true),
                UnmapResult::NoMemory
            );
            assert_eq!(cm.in_use_count(), pages_before);
            assert!(cm.take_events().is_empty());
            assert_eq!(cm.hw_walk(root, PAGE_4K), Some((phys_512m + PAGE_4K, PAGE_512M)));

            // Now succeed and verify Break512M -> Flush -> LinkPde0 -> Break2M -> Flush -> LinkSmall ...
            cm.oom_after = None;
            cm.allocs = 0;
            assert_eq!(
                unmap_range_break_before_make(&mut cm, PAGE_4K, (5u64 << 20) - 2 * PAGE_4K, true),
                UnmapResult::Ok
            );
            cm.flush_tlb();
            let evs = cm.take_events();
            assert_eq!(evs[0], Ev::Break512M(p1, 0));
            assert_eq!(evs[1], Ev::FlushTlb);
            assert_eq!(evs[2], Ev::LinkPde0(p1, 0));
            assert!(matches!(evs[3], Ev::Break2M(_, 0)));
            assert_eq!(evs[4], Ev::FlushTlb);
            assert!(matches!(evs[5], Ev::LinkSmall(_, 0)));
            // Surviving boundaries and interior 2M leaves stay mapped; hole is unmapped!
            assert_eq!(cm.hw_walk(root, 0), Some((phys_512m, PAGE_4K)));
            assert_eq!(cm.hw_walk(root, PAGE_4K), None);
            assert_eq!(cm.hw_walk(root, 2u64 << 20), None);
            assert_eq!(cm.hw_walk(root, (5u64 << 20) - 2 * PAGE_4K), None);
            assert_eq!(
                cm.hw_walk(root, (5u64 << 20) - PAGE_4K),
                Some((phys_512m + (5u64 << 20) - PAGE_4K, PAGE_4K))
            );
            assert_eq!(
                cm.hw_walk(root, 6u64 << 20),
                Some((phys_512m + (6u64 << 20), PAGE_2M))
            );
        }

        // Case 3: 64 KiB BIG partial unmap [4 KiB .. 80 KiB) straddling b=0 and b=1 ->
        // strict 0x20 unmapped -> FlushTlb -> surviving 4K PTEs -> 0x00 fall-through!
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0 = cm.alloc_linked(p1 as u32, 0, PT_LEVEL_PDE0);
            let big = cm.alloc_linked(p0 as u32, 0, PT_LEVEL_PTE_64K);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            cm.write_entry(p1, 0, make_single_pde(MockMmu::phys(p0), false));
            cm.write_entry(p0, 0, make_dual_pde_big(MockMmu::phys(big), false));
            let phys_base = 0x0_8000_0000u64;
            for b in 0..2usize {
                cm.write_entry(
                    big,
                    (b as u32) * 8,
                    make_pte_64k_kind(
                        phys_base + (b as u64) * PAGE_64K,
                        true,
                        Protection::ReadWriteAtomic,
                        true,
                        PTE_KIND_GENERIC_MEMORY_TURING,
                    ),
                );
                cm.mask_set_bit(big, b);
            }
            cm.take_events();

            assert_eq!(
                unmap_range_break_before_make(&mut cm, PAGE_4K, 19 * PAGE_4K, true),
                UnmapResult::Ok
            );
            cm.flush_tlb();
            let evs = cm.take_events();
            assert_eq!(
                evs,
                alloc::vec![
                    Ev::Break64KUnmapped(big, 0),
                    Ev::FlushTlb,
                    Ev::LinkSmall(p0, 0),
                    Ev::Clear64KFallthrough(big, 0),
                    Ev::Break64KUnmapped(big, 1),
                    Ev::FlushTlb,
                    Ev::Clear64KFallthrough(big, 1),
                    Ev::FlushTlb,
                ]
            );
            assert_eq!(cm.hw_walk(root, 0), Some((phys_base, PAGE_4K)));
            for k in 1..20u64 {
                assert_eq!(cm.hw_walk(root, k * PAGE_4K), None, "4K slot {k} must be unmapped");
            }
            for k in 20..32u64 {
                assert_eq!(
                    cm.hw_walk(root, k * PAGE_4K),
                    Some((phys_base + k * PAGE_4K, PAGE_4K)),
                    "4K slot {k} must survive 64K split"
                );
            }
        }

        // Case 4 (P1 + P2): range_cuts_live_leaf on real mixed-leaf page trees (68K, 3M, 512M+2M, 2M sysmem).
        // 4a) 68 KiB vidmem map (64K BIG PTE + 4K SMALL PTE in same PDE0[0] slot).
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0 = cm.alloc_linked(p1 as u32, 0, PT_LEVEL_PDE0);
            let big = cm.alloc_linked(p0 as u32, 0, PT_LEVEL_PTE_64K);
            let small = cm.alloc_linked(p0 as u32, 0, PT_LEVEL_PTE_4K);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            cm.write_entry(p1, 0, make_single_pde(MockMmu::phys(p0), false));
            cm.write_entry(p0, 0, make_dual_pde_big(MockMmu::phys(big), false));
            cm.write_entry(p0, 8, make_dual_pde_small(MockMmu::phys(small), false));
            let phys = 0x1_0000_0000u64;
            cm.write_entry(
                big,
                0,
                make_pte_64k_kind(phys, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY_TURING),
            );
            cm.mask_set_bit(big, 0);
            cm.write_entry(
                small,
                16 * 8,
                make_pte_4k_kind(phys + PAGE_64K, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY_TURING),
            );
            cm.mask_set_bit(small, 16);

            // Cutting the 64K leaf (even though PTE_4K already exists in PDE0[0]!) MUST be caught.
            assert!(range_cuts_live_leaf(&cm, 0, PAGE_4K));
            assert!(range_cuts_live_leaf(&cm, PAGE_4K, PAGE_64K));
            assert!(range_cuts_live_leaf(&cm, PAGE_4K, PAGE_4K));
            // Exact leaf boundaries are allowed and unmap cleanly with allow_split=false.
            assert!(!range_cuts_live_leaf(&cm, 0, PAGE_64K));
            assert!(!range_cuts_live_leaf(&cm, PAGE_64K, PAGE_4K));
            assert_eq!(unmap_range_break_before_make(&mut cm, 0, PAGE_64K, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, 0), None);
            assert_eq!(cm.hw_walk(root, PAGE_64K), Some((phys + PAGE_64K, PAGE_4K)));
            assert_eq!(unmap_range_break_before_make(&mut cm, PAGE_64K, PAGE_4K, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, PAGE_64K), None);
        }

        // 4b) 3 MiB vidmem map (2M HUGE PTE + 16 x 64K BIG PTEs).
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0 = cm.alloc_linked(p1 as u32, 0, PT_LEVEL_PDE0);
            let big1 = cm.alloc_linked(p0 as u32, 1, PT_LEVEL_PTE_64K);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            cm.write_entry(p1, 0, make_single_pde(MockMmu::phys(p0), false));
            let phys = 0x1_2000_0000u64;
            cm.write_entry(
                p0,
                0,
                make_pte_2m_kind(phys, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY_TURING),
            );
            cm.mask_set_bit(p0, 0);
            cm.write_entry(p0, 16, make_dual_pde_big(MockMmu::phys(big1), false));
            for b in 0..16usize {
                cm.write_entry(
                    big1,
                    (b as u32) * 8,
                    make_pte_64k_kind(
                        phys + PAGE_2M + (b as u64) * PAGE_64K,
                        true,
                        Protection::ReadWriteAtomic,
                        true,
                        PTE_KIND_GENERIC_MEMORY_TURING,
                    ),
                );
                cm.mask_set_bit(big1, b);
            }

            // Cutting the 2M leaf at 64K boundary OR cutting a 64K leaf at 4K boundary MUST be caught.
            assert!(range_cuts_live_leaf(&cm, 0, PAGE_64K));
            assert!(range_cuts_live_leaf(&cm, PAGE_64K, (3u64 << 20) - PAGE_64K));
            assert!(range_cuts_live_leaf(&cm, PAGE_2M, PAGE_4K));
            // Exact [0, 2M) and [2M, 3M) boundaries are allowed.
            assert!(!range_cuts_live_leaf(&cm, 0, PAGE_2M));
            assert!(!range_cuts_live_leaf(&cm, PAGE_2M, 1u64 << 20));
            assert_eq!(unmap_range_break_before_make(&mut cm, 0, PAGE_2M, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, 0), None);
            assert_eq!(cm.hw_walk(root, PAGE_2M), Some((phys + PAGE_2M, PAGE_64K)));
            assert_eq!(unmap_range_break_before_make(&mut cm, PAGE_2M, 1u64 << 20, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, PAGE_2M), None);
        }

        // 4c) 512 MiB + 2 MiB vidmem map (512M HUGE PTE + 2M HUGE PTE).
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0_hi = cm.alloc_linked(p1 as u32, 1, PT_LEVEL_PDE0);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            let phys = 0x2_0000_0000u64;
            cm.write_entry(
                p1,
                0,
                make_pte_512m_kind(phys, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY_TURING),
            );
            cm.mask_set_bit(p1, 0);
            cm.write_entry(p1, 8, make_single_pde(MockMmu::phys(p0_hi), false));
            cm.write_entry(
                p0_hi,
                0,
                make_pte_2m_kind(phys + PAGE_512M, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY_TURING),
            );
            cm.mask_set_bit(p0_hi, 0);

            // Cutting the 512M leaf at 2M boundary MUST be caught.
            assert!(range_cuts_live_leaf(&cm, 0, PAGE_2M));
            assert!(range_cuts_live_leaf(&cm, PAGE_2M, PAGE_512M));
            // Exact [512M, 514M) and [0, 512M) boundaries are allowed.
            assert!(!range_cuts_live_leaf(&cm, PAGE_512M, PAGE_2M));
            assert!(!range_cuts_live_leaf(&cm, 0, PAGE_512M));
            assert_eq!(unmap_range_break_before_make(&mut cm, PAGE_512M, PAGE_2M, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, PAGE_512M), None);
            assert_eq!(cm.hw_walk(root, 0), Some((phys, PAGE_512M)));
        }

        // 4d) 2 MiB-aligned sysmem map (all 4K PTEs): 4K partial unmap is allowed (P2).
        {
            let mut cm = CellMmu::new();
            let root = cm.alloc_linked(u32::MAX, 0, PT_LEVEL_PDE3);
            let p2 = cm.alloc_linked(root as u32, 0, PT_LEVEL_PDE2);
            let p1 = cm.alloc_linked(p2 as u32, 0, PT_LEVEL_PDE1);
            let p0 = cm.alloc_linked(p1 as u32, 0, PT_LEVEL_PDE0);
            let small = cm.alloc_linked(p0 as u32, 0, PT_LEVEL_PTE_4K);
            cm.write_entry(root, 0, make_single_pde(MockMmu::phys(p2), false));
            cm.write_entry(p2, 0, make_single_pde(MockMmu::phys(p1), false));
            cm.write_entry(p1, 0, make_single_pde(MockMmu::phys(p0), false));
            cm.write_entry(p0, 8, make_dual_pde_small(MockMmu::phys(small), false));
            let phys = 0x0_4000_0000u64;
            for k in 0..512usize {
                cm.write_entry(
                    small,
                    (k as u32) * 8,
                    make_pte_4k_kind(
                        phys + (k as u64) * PAGE_4K,
                        false,
                        Protection::ReadWriteAtomic,
                        false,
                        PTE_KIND_GENERIC_MEMORY_TURING,
                    ),
                );
            }
            cm.mask_set_range(small, 0, 512);

            assert!(!range_cuts_live_leaf(&cm, 0, PAGE_4K));
            assert!(!range_cuts_live_leaf(&cm, PAGE_4K, PAGE_64K));
            assert_eq!(unmap_range_break_before_make(&mut cm, 0, PAGE_4K, false), UnmapResult::Ok);
            cm.flush_tlb();
            assert_eq!(cm.hw_walk(root, 0), None);
            assert_eq!(cm.hw_walk(root, PAGE_4K), Some((phys + PAGE_4K, PAGE_4K)));
            assert_eq!(cm.hw_walk(root, PAGE_2M - PAGE_4K), Some((phys + PAGE_2M - PAGE_4K, PAGE_4K)));
        }
    }

    #[test]
    fn bar1_p2p_sys_noncoh_ptes_match_ga100_mmu_v2_encoding() {
        let bus_addr = 0x4012_3456_7000u64;
        let rw = make_pte_bar1_p2p_4k_kind(bus_addr, Protection::ReadWrite, 0x06);
        let ro = make_pte_bar1_p2p_4k_kind(bus_addr, Protection::ReadOnly, 0x06);
        assert_eq!(rw & 0xff, 0x8f);
        assert_eq!(ro & 0xff, 0xcf);
        assert_eq!((rw >> 56) & 0xff, 0x06);
        assert_eq!(((rw >> 8) & 0x0000_00ff_ffff_ffff) << 12, bus_addr);
        let p64 = make_pte_bar1_p2p_64k_kind(0x4012_3456_0000, Protection::ReadWrite, 0x06);
        let p2m = make_pte_bar1_p2p_2m_kind(0x4012_3400_0000, Protection::ReadOnly, 0x06);
        let p512m = make_pte_bar1_p2p_512m_kind(0x4020_0000_0000, Protection::ReadWrite, 0x06);
        assert_eq!(p64 & 0xff, 0x8f);
        assert_eq!(p2m & 0xff, 0xcf);
        assert_eq!(p512m & 0xff, 0x8f);
        assert_eq!((p512m >> 56) & 0xff, 0x06);
        assert_eq!(((p512m >> 8) & 0x0000_00ff_ffff_ffff) << 12, 0x4020_0000_0000);
    }
}
