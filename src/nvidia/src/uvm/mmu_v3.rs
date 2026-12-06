//! Exact Hopper (GH100) & Blackwell (GB100/GB202) 6-level 57-bit MMU V3 page-table entry
//! encoders and page-tree geometry, matching NVIDIA 580.178.04 `nvidia-uvm/uvm_hopper_mmu.c`,
//! `nvidia-uvm/uvm_blackwell_mmu.c`, and `hwref/hopper/gh100/dev_mmu.h` bit-for-bit.
//!
//! Hardware page-tree layout (`uvm_hopper_mmu.c:24-32`, `uvm_blackwell_mmu.c:24-32`):
//! - Depth 0: PDE4 (`56:56`, 1 bit, 2 entries x 8 B, 4 KiB-aligned)
//! - Depth 1: PDE3 (`55:47`, 9 bits, 512 entries x 8 B)
//! - Depth 2: PDE2 (`46:38`, 9 bits; or 256 GiB leaf PTE on Blackwell discrete)
//! - Depth 3: PDE1 (`37:29`, 9 bits; or 512 MiB leaf PTE on Hopper/Blackwell)
//! - Depth 4: PDE0 (`28:21`, 8 bits, 256 dual entries x 16 B: low = BIG 64K, high = SMALL 4K; or 2 MiB PTE)
//! - Depth 5: PTE_64K (`20:16`, 5 bits, 256 B table) / PTE_4K (`20:12`, 9 bits, 4 KiB table)

use super::va_space::Protection;

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_2M: u64 = 1 << 21;
pub const PAGE_512M: u64 = 1 << 29;
pub const PAGE_256G: u64 = 1 << 38;

pub const PTE_64K_ENTRIES: usize = 32;
pub const PTE_64K_TABLE_BYTES: u64 = 256;
pub const PTE_4K_ENTRIES: usize = 512;
pub const PTE_4K_PER_64K: usize = 16;

pub const NUM_VA_BITS: u32 = 57;
/// Root `PDE4` entry count (`VA[56:56]`, 1 bit -> 2 entries x 64 PB = 128 PB).
pub const ROOT_PDE4_ENTRIES: u32 = 2;

/// `NV_MMU_VER3_PDE_IS_PTE_TRUE` / `NV_MMU_VER3_DUAL_PDE_IS_PTE_TRUE` (bit 0 = 1 for leaf PTE).
pub const PDE_IS_PTE_TRUE: u64 = 1 << 0;
/// 40-bit shifted physical address mask (`NV_MMU_VER3_PTE_ADDRESS` / `PDE_ADDRESS` bits 51:12).
pub const ADDR_4K_MASK: u64 = 0x00ff_ffff_ffff;
/// 44-bit shifted physical address mask (`NV_MMU_VER3_DUAL_PDE_ADDRESS_BIG` bits 51:8).
pub const DUAL_PDE_ADDR_BIG_MASK: u64 = 0x0fff_ffff_ffff;

/// `NV_MMU_VER3_PTE_APERTURE_*` (bits 2:1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    Peer(u8),
    SystemCoherent,
    SystemNonCoherent,
}

/// `NV_MMU_VER3_PDE_APERTURE_*` (bits 2:1) and `DUAL_PDE_APERTURE_SMALL_*` (bits 66:65).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY: u64 = 3 << 1;

/// `NV_MMU_VER3_PDE_PCF_*` (bits 5:3, also `DUAL_PDE_PCF_BIG` 5:3 and `PCF_SMALL` 69:67).
pub const PDE_PCF_VALID_CACHED_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_VALID_UNCACHED_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED: u64 = 0x3;
pub const PDE_PCF_INVALID_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_SPARSE_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_INVALID_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_SPARSE_ATS_NOT_ALLOWED: u64 = 0x3;

/// `NV_MMU_VER3_PTE_VALID_TRUE` (bit 0).
pub const PTE_VALID_TRUE: u64 = 1 << 0;

/// `NV_MMU_VER3_PTE_PCF_*` invalid-entry encodings (bits 7:3 when VALID=0).
pub const PTE_PCF_INVALID: u64 = 0x00;
pub const PTE_PCF_SPARSE: u64 = 0x01;
pub const PTE_PCF_MAPPING_NOWHERE: u64 = 0x02;
pub const PTE_PCF_NO_VALID_4KB_PAGE: u64 = 0x03;

/// `NV_MMU_VER3_PTE_PCF_*` valid-entry encodings (bits 7:3 when VALID=1).
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE: u64 = 0x00;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE: u64 = 0x01;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE: u64 = 0x08;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE: u64 = 0x09;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE: u64 = 0x0c;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE: u64 = 0x0d;
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD: u64 = 0x10;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD: u64 = 0x11;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD: u64 = 0x18;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD: u64 = 0x19;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD: u64 = 0x1c;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1d;
pub const PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1f;

/// `NV_MMU_PTE_KIND_*` for Hopper/Blackwell (`hwref/hopper/gh100/dev_mmu.h`, bits 11:8).
pub const PTE_KIND_PITCH: u64 = 0x0;
pub const PTE_KIND_GENERIC_MEMORY: u64 = 0x6;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xf;

/// Supported page-size bitmask for Hopper (`uvm_hopper_mmu.c`).
pub const HOPPER_PAGE_SIZES: u64 = PAGE_512M | PAGE_2M | PAGE_64K | PAGE_4K;
/// Supported page-size bitmask for Blackwell discrete (`uvm_blackwell_mmu.c:60`).
pub const BLACKWELL_PAGE_SIZES: u64 = PAGE_256G | PAGE_512M | PAGE_2M | PAGE_64K | PAGE_4K;
/// Supported page-size bitmask for Blackwell integrated (`uvm_blackwell_mmu.c:65`).
pub const BLACKWELL_INTEGRATED_PAGE_SIZES: u64 = PAGE_2M | PAGE_64K | PAGE_4K;

/// Page-table depth for a given page size (`page_table_depth_hopper` / `page_table_depth_blackwell`).
#[inline]
pub const fn page_table_depth(page_size: u64, blackwell_256g: bool) -> u32 {
    match page_size {
        PAGE_2M => 4,
        PAGE_512M => 3,
        PAGE_256G if blackwell_256g => 2,
        _ => 5,
    }
}

/// Number of 64-bit words per index at `depth` (`entries_per_index_hopper`).
#[inline]
pub const fn entries_per_index(depth: u32) -> u32 {
    if depth == 4 {
        2
    } else {
        1
    }
}

/// Byte size of one directory/table entry at `depth` (`entry_size_hopper`).
#[inline]
pub const fn entry_size(depth: u32) -> usize {
    (entries_per_index(depth) as usize) * 8
}

/// Number of VA index bits consumed at `depth` (`index_bits_hopper`).
#[inline]
pub const fn index_bits(depth: u32, page_size: u64) -> u32 {
    match depth {
        0 => 1,
        1..=3 => 9,
        4 => 8,
        5 => match page_size {
            PAGE_4K => 9,
            PAGE_64K => 5,
            _ => 0,
        },
        _ => 0,
    }
}

/// Byte allocation size of the table at `depth` (`allocation_size_hopper`).
#[inline]
pub const fn allocation_size(depth: u32, page_size: u64) -> usize {
    if depth == 5 && page_size == PAGE_64K {
        256
    } else {
        4096
    }
}

/// Extracts the 6 Hopper/Blackwell 57-bit VA indices `(pde4, pde3, pde2, pde1, pde0, pte4k)`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16, u16) {
    (
        ((va >> 56) & 0x1) as u16,
        ((va >> 47) & 0x1ff) as u16,
        ((va >> 38) & 0x1ff) as u16,
        ((va >> 29) & 0x1ff) as u16,
        ((va >> 21) & 0xff) as u16,
        ((va >> 12) & 0x1ff) as u16,
    )
}

/// Extracts the 5-bit `PTE_64K` index (`va[20:16]`, `0..32`) for `va` (`uvm_hopper_mmu.c:32`).
#[inline]
pub const fn va_index_64k(va: u64) -> u16 {
    ((va >> 16) & 0x1f) as u16
}

/// Returns `true` when a `PDE2`, `PDE1`, low-64-bit `PDE0`, or `PTE` word is a valid leaf PTE
/// (`NV_MMU_VER3_PDE_IS_PTE_TRUE` / `NV_MMU_VER3_PTE_VALID_TRUE`).
#[inline]
pub const fn is_leaf_pte(entry: u64) -> bool {
    (entry & PDE_IS_PTE_TRUE) != 0
}

/// Exact `pte_pcf` (`uvm_hopper_mmu.c:129-172`).
#[inline]
pub const fn pte_pcf(prot: Protection, cached: bool, access_counters_enabled: bool) -> u64 {
    match (access_counters_enabled, prot, cached) {
        (true, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE,
        (false, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD,
    }
}

/// Exact MMU V3 leaf PTE encoder (`uvm_hopper_mmu.c:174-218`, `kern_gmmu_fmt_gh10x.c:160-181`,
/// `hopper/gh100/dev_mmu.h:130-188`) with explicit 4-bit `NV_MMU_PTE_KIND_*` (`bits 11:8`) and
/// full 52-bit physical address (`NV_MMU_VER3_PTE_ADDRESS` bits `51:12`) across all apertures.
#[inline]
pub const fn make_pte_kind(
    aperture: Aperture,
    phys: u64,
    prot: Protection,
    cached: bool,
    access_counters_enabled: bool,
    kind: u64,
) -> u64 {
    let ap_bits: u64 = match aperture {
        Aperture::Video => 0,
        Aperture::Peer(_) => 1,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNonCoherent => 3,
    };
    let pcf = pte_pcf(prot, cached, access_counters_enabled);
    // NV_MMU_VER3_PTE_ADDRESS 51:12 (40 bits, full 52-bit PA for vidmem/sysmem/peer).
    let addr_bits = ((phys >> 12) & ADDR_4K_MASK) << 12;
    let peer_bits = match aperture {
        Aperture::Peer(id) => ((id as u64) & 0x7) << 61,
        _ => 0,
    };
    PTE_VALID_TRUE
        | (ap_bits << 1)
        | (pcf << 3)
        | ((kind & 0xf) << 8)
        | addr_bits
        | peer_bits
}

/// Exact `make_pte_hopper` (`uvm_hopper_mmu.c:174-218`), shared by Hopper and Blackwell.
#[inline]
pub const fn make_pte(
    aperture: Aperture,
    phys: u64,
    prot: Protection,
    cached: bool,
    access_counters_enabled: bool,
) -> u64 {
    make_pte_kind(
        aperture,
        phys,
        prot,
        cached,
        access_counters_enabled,
        PTE_KIND_GENERIC_MEMORY,
    )
}

/// 4 KiB SMALL leaf PTE (`PTE_4K` at depth 5), matching stock `uvm_mem.c:1020` (`ACE` enabled).
#[inline]
pub const fn make_pte_4k_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    let ap = if is_video {
        Aperture::Video
    } else {
        Aperture::SystemCoherent
    };
    make_pte_kind(ap, phys, prot, cached, true, kind)
}

/// 4 KiB peer leaf PTE (`NV_MMU_VER3_PTE_APERTURE_PEER_MEMORY`, `PEER_ID` bits `63:61`).
#[inline]
pub const fn make_pte_peer_4k_kind(
    phys: u64,
    peer_id: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_kind(Aperture::Peer(peer_id), phys, prot, cached, true, kind)
}

/// 64 KiB BIG leaf PTE (`PTE_64K` at depth 5, aligned to 64 KiB).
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

/// 64 KiB peer BIG leaf PTE (`PTE_64K` at depth 5, aligned to 64 KiB).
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

/// 2 MiB leaf PTE (`PDE0` low 64 bits at depth 4 with `IS_PTE=1`, high 64 bits = 0).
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

/// 2 MiB peer leaf PTE (`PDE0` low 64 bits at depth 4, aligned to 2 MiB).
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

/// 512 MiB HUGE leaf PTE (`PDE1` at depth 3 with `IS_PTE=1`, aligned to 512 MiB).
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

/// 256 GiB leaf PTE (`PDE2` at depth 2 on Blackwell discrete with `IS_PTE=1`, aligned to 256 GiB).
#[inline]
pub const fn make_pte_256g_kind(
    phys: u64,
    is_video: bool,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> u64 {
    make_pte_4k_kind(phys & !(PAGE_256G - 1), is_video, prot, cached, kind)
}

/// Returns the MMU V3 system aperture required for Static 1:1 BAR1 P2P leaf PTEs:
/// Blackwell (`GB1XX`, `GB2XX`, `Rubin`) uses `Aperture::SystemCoherent` (`2`);
/// Hopper (`GH100`) and earlier BAR1 P2P paths use `Aperture::SystemNonCoherent` (`3`).
#[inline]
pub const fn bar1_p2p_aperture(family: crate::gpu::chip_arch::ArchFamily) -> Aperture {
    match family {
        crate::gpu::chip_arch::ArchFamily::Blackwell1
        | crate::gpu::chip_arch::ArchFamily::Blackwell2
        | crate::gpu::chip_arch::ArchFamily::Rubin => Aperture::SystemCoherent,
        _ => Aperture::SystemNonCoherent,
    }
}

/// Normalizes a BAR1 P2P aperture to a system aperture (`SystemCoherent` or `SystemNonCoherent`)
/// so a Static BAR1 P2P PTE can never encode `Aperture::Peer` or a non-zero `PEER_ID`.
#[inline]
const fn sanitize_bar1_p2p_aperture(aperture: Aperture) -> Aperture {
    match aperture {
        Aperture::SystemCoherent => Aperture::SystemCoherent,
        _ => Aperture::SystemNonCoherent,
    }
}

/// Demotes `ReadWriteAtomic` to `ReadWrite` (`NO_ATOMIC`) for PCIe BAR1 P2P PTEs.
#[inline]
const fn sanitize_bar1_p2p_prot(prot: Protection) -> Protection {
    match prot {
        Protection::ReadOnly => Protection::ReadOnly,
        Protection::ReadWrite | Protection::ReadWriteAtomic => Protection::ReadWrite,
    }
}

/// 4 KiB Static BAR1 P2P leaf PTE (`PTE_4K` at depth 5):
/// `APERTURE = SystemCoherent` (GB1XX+/GB2XX UVM) or `SystemNonCoherent` (GH100 / 0x57),
/// `VOL=1` (`cached=false`), `ACD` (`access_counters_enabled=false`, matching stock RM builders
/// `nv_gpu_ops.c:3638-3639, 4019-4022`), `NO_ATOMIC` (deliberate safe deviation on .54 where
/// PCIe AtomicOps are masked), `PEER_ID=0`, full 52-bit peer BAR1 GPA/DMA address.
#[inline]
pub const fn make_pte_bar1_p2p_4k_kind(
    dma_addr: u64,
    aperture: Aperture,
    prot: Protection,
    kind: u64,
) -> u64 {
    make_pte_kind(
        sanitize_bar1_p2p_aperture(aperture),
        dma_addr & !(PAGE_4K - 1),
        sanitize_bar1_p2p_prot(prot),
        false,
        false,
        kind,
    )
}

/// 64 KiB Static BAR1 P2P BIG leaf PTE (`PTE_64K` at depth 5, aligned to 64 KiB).
#[inline]
pub const fn make_pte_bar1_p2p_64k_kind(
    dma_addr: u64,
    aperture: Aperture,
    prot: Protection,
    kind: u64,
) -> u64 {
    make_pte_bar1_p2p_4k_kind(dma_addr & !(PAGE_64K - 1), aperture, prot, kind)
}

/// 2 MiB Static BAR1 P2P leaf PTE (`PDE0` low 64 bits at depth 4 with `IS_PTE=1`, aligned to 2 MiB).
#[inline]
pub const fn make_pte_bar1_p2p_2m_kind(
    dma_addr: u64,
    aperture: Aperture,
    prot: Protection,
    kind: u64,
) -> u64 {
    make_pte_bar1_p2p_4k_kind(dma_addr & !(PAGE_2M - 1), aperture, prot, kind)
}

/// 512 MiB Static BAR1 P2P HUGE leaf PTE (`PDE1` at depth 3 with `IS_PTE=1`, aligned to 512 MiB).
#[inline]
pub const fn make_pte_bar1_p2p_512m_kind(
    dma_addr: u64,
    aperture: Aperture,
    prot: Protection,
    kind: u64,
) -> u64 {
    make_pte_bar1_p2p_4k_kind(dma_addr & !(PAGE_512M - 1), aperture, prot, kind)
}

/// Exact `make_sked_reflected_pte_hopper` (`uvm_hopper_mmu.c:220-231`):
/// `VALID=1 | APERTURE=SYS_NON_COHERENT(3) | PCF=REGULAR_RW_ATOMIC_UNCACHED_ACE(1) | KIND=SMSKED_MESSAGE(0xf)`.
#[inline]
pub const fn make_sked_reflected_pte() -> u64 {
    PTE_VALID_TRUE
        | (3 << 1)
        | (PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE << 3)
        | (PTE_KIND_SMSKED_MESSAGE << 8)
}

/// Exact `make_sparse_pte_hopper` (`uvm_hopper_mmu.c:233-237`): `VALID=0 | PCF=SPARSE(1)`.
#[inline]
pub const fn make_sparse_pte() -> u64 {
    PTE_PCF_SPARSE << 3
}

/// Exact `unmapped_pte_hopper` (`uvm_hopper_mmu.c:239-251`):
/// `0` for non-64K, `VALID=0 | PCF=NO_VALID_4KB_PAGE(3)` for 64K.
#[inline]
pub const fn unmapped_pte(page_size: u64) -> u64 {
    if page_size == PAGE_64K {
        PTE_PCF_NO_VALID_4KB_PAGE << 3
    } else {
        0
    }
}

/// Exact `poisoned_pte_hopper` (`uvm_hopper_mmu.c:253-269`):
/// VID `0x2bad000000`, `PCF=PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD(0x1f)`, `KIND=GENERIC_MEMORY(6)`.
#[inline]
pub const fn poisoned_pte() -> u64 {
    const POISON_ADDR: u64 = 0x2bad000000;
    PTE_VALID_TRUE
        | (PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | (((POISON_ADDR >> 12) & 0x0fff_ffff) << 12)
}

/// Exact `NV_MMU_VER3_PDE_PCF_*` / `DUAL_PDE_PCF_*` (`kern_gmmu_gh100.c:215-262`,
/// `gmmu_walk.c:750-755`): `cached = true` (`VOL=0`) enables GPU L2 caching on vidmem page
/// tables (`uvm_pt_vidmem=2`), while `cached = false` (`VOL=1`) matches stock UVM uncached PDEs
/// (`uvm_pt_vidmem=0|1`).
#[inline]
pub const fn pde_pcf(valid: bool, cached: bool, ats_allowed: bool) -> u64 {
    match (valid, cached, ats_allowed) {
        (true, true, true) => PDE_PCF_VALID_CACHED_ATS_ALLOWED,
        (true, false, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, true, false) => PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED,
        (true, false, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, _, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, _, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    }
}

/// Exact MMU V3 single PDE (`NV_MMU_VER3_PDE_*`) for PDE4, PDE3, PDE2, PDE1 with explicit
/// `cached` PCF control (`gmmu_walk.c:750-755`, `uvm_hopper_mmu.c:367-401`).
#[inline]
pub const fn make_single_pde_cached(
    phys: Option<(u64, bool)>,
    cached: bool,
    ats_allowed: bool,
) -> u64 {
    let pcf = pde_pcf(phys.is_some(), cached, ats_allowed);
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = phys {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // IS_PTE=0 (bit 0 = 0), ADDRESS 51:12
        bits |= ap | (((addr >> 12) & ADDR_4K_MASK) << 12);
    }
    bits
}

/// Exact `single_pde_hopper` (`uvm_hopper_mmu.c:367-401`, uncached) for PDE4, PDE3, PDE2, PDE1.
#[inline]
pub const fn make_single_pde(phys: Option<(u64, bool)>, ats_allowed: bool) -> u64 {
    make_single_pde_cached(phys, false, ats_allowed)
}

/// Non-ATS MMU V3 single PDE mirroring `mmu_v2::make_single_pde_vol`: `volatile = true` sets
/// `PCF_VALID_UNCACHED_ATS_ALLOWED (1)`, `volatile = false` sets `PCF_VALID_CACHED_ATS_ALLOWED (0)`.
#[inline]
pub const fn make_single_pde_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    make_single_pde_cached(Some((phys, is_video)), !volatile, true)
}

/// Exact MMU V3 dual PDE big half (`PDE0` low 64 bits, 256-byte aligned `ADDRESS_BIG 51:8`)
/// with explicit `cached` and `ats_allowed` PCF bits (`uvm_hopper_mmu.c:403-439`).
#[inline]
pub const fn make_dual_pde_big_cached(
    big: Option<(u64, bool)>,
    cached: bool,
    ats_allowed: bool,
) -> u64 {
    let pcf = pde_pcf(big.is_some(), cached, ats_allowed);
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = big {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // IS_PTE=0 (bit 0 = 0), NV_MMU_VER3_DUAL_PDE_ADDRESS_BIG 51:8 (shift = 8).
        bits |= ap | (((addr >> 8) & DUAL_PDE_ADDR_BIG_MASK) << 8);
    }
    bits
}

/// Exact MMU V3 dual PDE small half (`PDE0` high 64 bits, 4 KiB aligned `ADDRESS_SMALL 115:76`)
/// with explicit `cached` and `ats_allowed` PCF bits (`uvm_hopper_mmu.c:441-477`).
#[inline]
pub const fn make_dual_pde_small_cached(
    small: Option<(u64, bool)>,
    cached: bool,
    ats_allowed: bool,
) -> u64 {
    let pcf = pde_pcf(small.is_some(), cached, ats_allowed);
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = small {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // NV_MMU_VER3_DUAL_PDE_ADDRESS_SMALL 115:76 -> [51:12] in upper u64.
        bits |= ap | (((addr >> 12) & ADDR_4K_MASK) << 12);
    }
    bits
}

/// Non-ATS MMU V3 dual PDE big half mirroring `mmu_v2::make_dual_pde_big_vol`.
#[inline]
pub const fn make_dual_pde_big_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    make_dual_pde_big_cached(Some((phys, is_video)), !volatile, true)
}

/// Non-ATS MMU V3 dual PDE small half mirroring `mmu_v2::make_dual_pde_small_vol`.
#[inline]
pub const fn make_dual_pde_small_vol(phys: u64, is_video: bool, volatile: bool) -> u64 {
    make_dual_pde_small_cached(Some((phys, is_video)), !volatile, true)
}

/// Exact MMU V3 dual PDE (depth 4 / PDE0) with per-half `cached` PCF control.
/// Returns `[big_64k_half, small_4k_half]`.
#[inline]
pub const fn make_dual_pde_cached(
    big: Option<(u64, bool)>,
    big_cached: bool,
    small: Option<(u64, bool)>,
    small_cached: bool,
    ats_allowed: bool,
) -> [u64; 2] {
    [
        make_dual_pde_big_cached(big, big_cached, ats_allowed),
        make_dual_pde_small_cached(small, small_cached, ats_allowed),
    ]
}

/// Exact `make_pde_hopper` dual PDE (depth 4 / PDE0, uncached, `uvm_hopper_mmu.c:403-501`).
/// Returns `[big_64k_half, small_4k_half]`.
#[inline]
pub const fn make_dual_pde(
    big: Option<(u64, bool)>,
    small: Option<(u64, bool)>,
    ats_allowed: bool,
) -> [u64; 2] {
    make_dual_pde_cached(big, false, small, false, ats_allowed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hopper_blackwell_pte_and_pde_encodings() {
        // SKED reflected PTE: VALID(1) | AP=3<<1 (6) | PCF=1<<3 (8) | KIND=0xf<<8 (0xf00) = 0xf0f
        assert_eq!(make_sked_reflected_pte(), 0x0000_0000_0000_0f0f);
        // Sparse PTE: VALID=0 | PCF=1<<3 = 0x8
        assert_eq!(make_sparse_pte(), 0x0000_0000_0000_0008);
        // Unmapped PTE: 0 for 4K/2M, 0x18 (PCF=3<<3) for 64K
        assert_eq!(unmapped_pte(PAGE_4K), 0);
        assert_eq!(unmapped_pte(PAGE_2M), 0);
        assert_eq!(unmapped_pte(PAGE_64K), 0x18);
        // Poisoned PTE: 0x2bad000000 | VALID(1) | PCF=0x1f<<3 (0xf8) | KIND=6<<8 (0x600)
        assert_eq!(poisoned_pte(), 0x0000_002b_ad00_06f9);

        // Sysmem coherent, uncached, ReadWriteAtomic, ACE=true
        // phys = 0x1_2345_6000 -> bits 51:12 = 0x1_2345_6000; VALID=1, AP=2<<1 (4), PCF=1<<3 (8), KIND=6<<8
        let pte = make_pte(
            Aperture::SystemCoherent,
            0x1_2345_6000,
            Protection::ReadWriteAtomic,
            false,
            true,
        );
        assert_eq!(pte, 0x0000_0001_2345_660d);

        // Peer 5, cached, ReadWrite, ACD (access_counters_enabled=false -> PCF=0x18<<3 = 0xc0)
        let peer_pte = make_pte(
            Aperture::Peer(5),
            0x0_8000_1000,
            Protection::ReadWrite,
            true,
            false,
        );
        assert_eq!(peer_pte, (5u64 << 61) | 0x0000_0000_8000_16c3);

        // Vidmem, cached, ReadOnly, ACE -> PCF=0x0c<<3 = 0x60, AP=0
        let vid_pte = make_pte(
            Aperture::Video,
            0x0_7fdf_0000,
            Protection::ReadOnly,
            true,
            true,
        );
        assert_eq!(vid_pte, 0x0000_0000_7fdf_0661);

        // Single PDE in vidmem, ATS allowed -> AP=1<<1 (2), PCF=1<<3 (8) -> 0xa
        assert_eq!(
            make_single_pde(Some((0x0_7ffe_0000, true)), true),
            0x0000_0000_7ffe_000a
        );
        // Single PDE invalid, ATS not allowed -> PCF=2<<3 = 0x10
        assert_eq!(make_single_pde(None, false), 0x10);

        // Dual PDE: big in sysmem 256B-aligned (0x1_0000_0100), small in vidmem 4K-aligned (0x7ffe_1000)
        let [big, small] = make_dual_pde(
            Some((0x1_0000_0100, false)),
            Some((0x0_7ffe_1000, true)),
            true,
        );
        assert_eq!(big, 0x0000_0001_0000_010c);
        assert_eq!(small, 0x0000_0000_7ffe_100a);
    }

    #[test]
    fn hopper_blackwell_page_tree_geometry() {
        assert_eq!(page_table_depth(PAGE_2M, false), 4);
        assert_eq!(page_table_depth(PAGE_512M, false), 3);
        assert_eq!(page_table_depth(PAGE_256G, false), 5);
        assert_eq!(page_table_depth(PAGE_256G, true), 2);
        assert_eq!(entries_per_index(4), 2);
        assert_eq!(entry_size(4), 16);
        assert_eq!(allocation_size(5, PAGE_64K), 256);
        assert_eq!(allocation_size(5, PAGE_4K), 4096);

        // 57-bit VA split
        let (i4, i3, i2, i1, i0, ip) = va_indices_4k(0x0100_0000_0000_0000);
        assert_eq!((i4, i3, i2, i1, i0, ip), (1, 0, 0, 0, 0, 0));
        assert_eq!(va_index_64k(0x0100_0000_001f_0000), 31);
        assert_eq!(ROOT_PDE4_ENTRIES, 2);
    }

    /// Exact golden hex vectors from stock 580.178.04 MIT
    /// `kernel-open/nvidia-uvm/uvm_page_tree_test.c:2086-2285` (`entry_test_hopper` /
    /// `entry_test_blackwell`), exercising 52-bit PAs (`0x9999999999000` / `0x9999999999900`),
    /// dual PDE big/small 256B/4K alignment, ATS allowed/not-allowed, and cached vs uncached PDEs.
    #[test]
    fn stock_580_entry_test_hopper_blackwell_golden_vectors() {
        const SYS_52B: u64 = 0x0009_9999_9999_9000;
        const SYS_BIG_52B: u64 = 0x0009_9999_9999_9900;
        const VID_PA: u64 = 0x0000_00bb_bbbb_b000;
        const VID_BIG_PA: u64 = 0x0000_00bb_bbbb_bb00;

        // Cleared PDEs (single and dual).
        assert_eq!(make_single_pde(None, true), 0);
        assert_eq!(make_single_pde(None, false), 0x10);
        assert_eq!(make_dual_pde(None, None, true), [0, 0]);

        // Single PDEs: uncached ATS allowed & ATS not allowed, plus L2-cached vidmem (mode 2).
        assert_eq!(make_single_pde(Some((SYS_52B, false)), true), 0x0009_9999_9999_900c);
        assert_eq!(make_single_pde(Some((SYS_52B, false)), false), 0x0009_9999_9999_901c);
        assert_eq!(make_single_pde(Some((VID_PA, true)), true), 0x0000_00bb_bbbb_b00a);
        assert_eq!(make_single_pde_vol(SYS_52B, false, true), 0x0009_9999_9999_900c);
        assert_eq!(make_single_pde_vol(VID_PA, true, true), 0x0000_00bb_bbbb_b00a);
        assert_eq!(make_single_pde_vol(VID_PA, true, false), 0x0000_00bb_bbbb_b002);
        assert_eq!(make_single_pde_cached(Some((VID_PA, true)), true, false), 0x0000_00bb_bbbb_b012);

        // Dual PDEs: [big_sys, small_vid] and [big_vid, small_sys].
        assert_eq!(
            make_dual_pde(Some((SYS_BIG_52B, false)), Some((VID_PA, true)), true),
            [0x0009_9999_9999_990c, 0x0000_00bb_bbbb_b00a]
        );
        assert_eq!(
            make_dual_pde(Some((SYS_BIG_52B, false)), Some((VID_PA, true)), false),
            [0x0009_9999_9999_991c, 0x0000_00bb_bbbb_b01a]
        );
        assert_eq!(
            make_dual_pde(Some((VID_BIG_PA, true)), Some((SYS_52B, false)), true),
            [0x0000_00bb_bbbb_bb0a, 0x0009_9999_9999_900c]
        );
        assert_eq!(
            make_dual_pde(Some((VID_BIG_PA, true)), Some((SYS_52B, false)), false),
            [0x0000_00bb_bbbb_bb1a, 0x0009_9999_9999_901c]
        );
        // L2-cached vidmem dual halves (uvm_pt_vidmem=2 -> VOL=0 -> PCF_VALID_CACHED_ATS_ALLOWED=0).
        assert_eq!(make_dual_pde_big_vol(VID_BIG_PA, true, false), 0x0000_00bb_bbbb_bb02);
        assert_eq!(make_dual_pde_small_vol(VID_PA, true, false), 0x0000_00bb_bbbb_b002);
        assert_eq!(make_dual_pde_big_vol(SYS_BIG_52B, false, true), 0x0009_9999_9999_990c);
        assert_eq!(make_dual_pde_small_vol(SYS_52B, false, true), 0x0009_9999_9999_900c);

        // Exact PTE vectors from uvm_page_tree_test.c:2220-2274.
        assert_eq!(
            make_pte(Aperture::SystemCoherent, SYS_52B, Protection::ReadWriteAtomic, false, false),
            0x0009_9999_9999_968d
        );
        assert_eq!(
            make_pte(Aperture::SystemCoherent, SYS_52B, Protection::ReadWriteAtomic, true, false),
            0x0009_9999_9999_9685
        );
        assert_eq!(
            make_pte(Aperture::SystemCoherent, SYS_52B, Protection::ReadWriteAtomic, true, true),
            0x0009_9999_9999_9605
        );
        assert_eq!(
            make_pte(Aperture::SystemCoherent, SYS_52B, Protection::ReadWrite, true, true),
            0x0009_9999_9999_9645
        );
        assert_eq!(
            make_pte(Aperture::SystemCoherent, SYS_52B, Protection::ReadOnly, true, true),
            0x0009_9999_9999_9665
        );
        assert_eq!(
            make_pte(Aperture::Video, VID_PA, Protection::ReadOnly, true, true),
            0x0000_00bb_bbbb_b661
        );
        assert_eq!(
            make_pte(Aperture::Peer(1), VID_PA, Protection::ReadOnly, true, true),
            0x2000_00bb_bbbb_b663
        );
        assert_eq!(make_sparse_pte(), 0x8);
        assert_eq!(make_sked_reflected_pte(), 0xf0f);
        assert_eq!(unmapped_pte(PAGE_4K), 0);
        assert_eq!(unmapped_pte(PAGE_64K), 0x18);
        assert_eq!(unmapped_pte(PAGE_2M), 0);
        assert_eq!(unmapped_pte(PAGE_512M), 0);
        assert_eq!(unmapped_pte(PAGE_256G), 0);
    }

    /// Verifies 52-bit physical addresses (`> 0x0001_0000_0000_0000`, up to `0x000f_ffff_ffff_f000`)
    /// survive lossless encoding/decoding across MMU V3 PDEs/PTEs, RAMIN `SC_PDB`, and MMIO TLB
    /// invalidation (`0x00B8_30A0` / `0x00B8_30A4`, `UPPER_PDB_ADDR_MASK = 0x000f_ffff`).
    #[test]
    fn blackwell_52bit_pa_roundtrip_across_pde_pte_ramin_and_tlb_mmio() {
        use crate::gpu::gsp_cuda_mem_580::{
            ga100_mmio_pdb_reg_vals, ramin_pdb_to_tlb_target, MMU_INVALIDATE_PDB_APERTURE_SYS_MEM,
            MMU_INVALIDATE_PDB_APERTURE_VID_MEM, MMU_INVALIDATE_UPPER_PDB_ADDR_MASK,
        };

        let pa_4k = 0x000f_fedc_ba98_7000u64;
        let pa_big_256 = 0x000f_fedc_ba98_7900u64;
        let pa_64k = 0x000d_4321_8765_0000u64;
        let pa_2m = 0x000e_1234_5660_0000u64;
        let pa_512m = 0x000a_8000_0000_0000u64;
        let pa_256g = 0x000c_0000_0000_0000u64;

        // Single PDE, dual PDE BIG (256B), dual PDE SMALL (4K) preserve all 52 PA bits.
        let spde = make_single_pde_vol(pa_4k, false, true);
        assert_eq!(spde & (ADDR_4K_MASK << 12), pa_4k);
        let bpde = make_dual_pde_big_vol(pa_big_256, true, false);
        assert_eq!(bpde & (DUAL_PDE_ADDR_BIG_MASK << 8), pa_big_256);
        let smpde = make_dual_pde_small_vol(pa_4k, true, false);
        assert_eq!(smpde & (ADDR_4K_MASK << 12), pa_4k);

        // Leaf PTEs (4K/64K/2M/512M/256G + peer) preserve all 52 PA bits and 3-bit PEER_ID.
        for (pte, expected_pa) in [
            (make_pte_4k_kind(pa_4k, false, Protection::ReadWriteAtomic, false, PTE_KIND_GENERIC_MEMORY), pa_4k),
            (make_pte_4k_kind(pa_4k, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY), pa_4k),
            (make_pte_64k_kind(pa_64k + 0x3000, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY), pa_64k),
            (make_pte_2m_kind(pa_2m + 0x1_0000, false, Protection::ReadWriteAtomic, false, PTE_KIND_GENERIC_MEMORY), pa_2m),
            (make_pte_512m_kind(pa_512m + 0x20_0000, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY), pa_512m),
            (make_pte_256g_kind(pa_256g + 0x2000_0000, true, Protection::ReadWriteAtomic, true, PTE_KIND_GENERIC_MEMORY), pa_256g),
        ] {
            assert!(is_leaf_pte(pte));
            assert_eq!(pte & (ADDR_4K_MASK << 12), expected_pa);
            assert_eq!((pte >> 8) & 0xf, PTE_KIND_GENERIC_MEMORY);
        }

        let peer_pte = make_pte_peer_4k_kind(pa_4k, 7, Protection::ReadWrite, false, PTE_KIND_GENERIC_MEMORY);
        assert_eq!(peer_pte & (ADDR_4K_MASK << 12), pa_4k);
        assert_eq!((peer_pte >> 61) & 0x7, 7);
        assert_eq!((peer_pte >> 1) & 0x3, 1);

        // RAMIN PAGE_DIR_BASE / SC_PDB[0] + MMIO TLB invalidation register pair round-trip at 52-bit PA.
        let ramin_sys = pa_4k | 0x0c06; // TARGET=SYS_MEM_COHERENT(2) | VOL(4) | VER/BIG_64K
        let (decoded_pa, is_vid) = ramin_pdb_to_tlb_target(ramin_sys);
        assert_eq!((decoded_pa, is_vid), (pa_4k, false));
        let (lo, hi) = ga100_mmio_pdb_reg_vals(decoded_pa, is_vid);
        assert_eq!(lo & 0x2, MMU_INVALIDATE_PDB_APERTURE_SYS_MEM);
        assert_eq!(hi & !MMU_INVALIDATE_UPPER_PDB_ADDR_MASK, 0);
        let reconstructed = ((u64::from(hi) << 28) | u64::from(lo >> 4)) << 12;
        assert_eq!(reconstructed, pa_4k);

        let ramin_vid = pa_4k | 0x0c00; // TARGET=VID_MEM(0)
        let (decoded_vid, is_vid2) = ramin_pdb_to_tlb_target(ramin_vid);
        assert_eq!((decoded_vid, is_vid2), (pa_4k, true));
        let (lo_v, hi_v) = ga100_mmio_pdb_reg_vals(decoded_vid, is_vid2);
        assert_eq!(lo_v & 0x2, MMU_INVALIDATE_PDB_APERTURE_VID_MEM);
        assert_eq!(((u64::from(hi_v) << 28) | u64::from(lo_v >> 4)) << 12, pa_4k);
    }

    /// Host-runnable 6-level 57-bit MMU V3 hardware page-tree simulation verifying:
    /// - Full 6-level walk `PDE4 -> PDE3 -> PDE2 (256G) -> PDE1 (512M) -> PDE0 (2M / dual 64K+4K) -> PTE`
    /// - High 57-bit VAs (`>= 1 << 49` under `PDE4[0]`, bit 56 = 1 under `PDE4[1]`, canonical upper VAs)
    /// - 52-bit PAs (`> 0x0001_0000_0000_0000`) at EVERY directory and leaf level
    /// - Mixed 4K + 64K dual-`PDE0` coexistence (`0` fallthrough and `0x18` `NO_VALID_4KB_PAGE` mask)
    /// - Mixed VRAM cached (`uvm_pt_vidmem=2`, PCF=0) + sysmem uncached (`uvm_pt_vidmem=0`, PCF=1)
    /// - 2 MiB and 512 MiB VA-slot unpoisoning with TLB-safe deferred PT reclamation
    #[test]
    fn mmu_v3_6level_57bit_hardware_walk_unpoisoning_mixed_dual_pde0_and_deferred_free() {
        const PHYS_BASE_52B: u64 = 0x000a_5000_0000_0000;

        struct MockMmuV3 {
            mem: [[u64; 512]; 24],
            in_use: [bool; 24],
            pending_free: [bool; 24],
            next: usize,
        }

        impl MockMmuV3 {
            fn new() -> Self {
                Self {
                    mem: [[0u64; 512]; 24],
                    in_use: [false; 24],
                    pending_free: [false; 24],
                    next: 1,
                }
            }

            fn alloc(&mut self) -> usize {
                let idx = self.next;
                self.next += 1;
                self.mem[idx] = [0u64; 512];
                self.in_use[idx] = true;
                self.pending_free[idx] = false;
                idx
            }

            fn phys(idx: usize) -> u64 {
                PHYS_BASE_52B + (idx as u64) * PAGE_4K
            }

            fn idx_of(phys: u64) -> usize {
                ((phys - PHYS_BASE_52B) / PAGE_4K) as usize
            }

            fn defer_free(&mut self, idx: usize) {
                self.pending_free[idx] = true;
            }

            fn flush_tlb(&mut self) {
                for i in 0..self.in_use.len() {
                    if self.pending_free[i] {
                        self.pending_free[i] = false;
                        self.in_use[i] = false;
                        self.mem[i] = [0xdead_beef_dead_beef; 512];
                    }
                }
            }

            /// Exact hardware 6-level 57-bit MMU V3 walker (`PDE4 -> PDE3 -> PDE2 -> PDE1 -> PDE0 -> PTE`).
            fn hw_walk(&self, root: usize, va: u64) -> Option<(u64, u64)> {
                let (i4, i3, i2, i1, i0, ip4k) = va_indices_4k(va);
                let ib64k = va_index_64k(va);

                let e4 = self.mem[root][usize::from(i4)];
                if (e4 & 0x6) == 0 || is_leaf_pte(e4) {
                    return None;
                }
                let p3 = Self::idx_of(e4 & (ADDR_4K_MASK << 12));
                assert!(self.in_use[p3], "walked freed PDE3");

                let e3 = self.mem[p3][usize::from(i3)];
                if (e3 & 0x6) == 0 || is_leaf_pte(e3) {
                    return None;
                }
                let p2 = Self::idx_of(e3 & (ADDR_4K_MASK << 12));
                assert!(self.in_use[p2], "walked freed PDE2");

                let e2 = self.mem[p2][usize::from(i2)];
                if is_leaf_pte(e2) {
                    let pa = (e2 & (ADDR_4K_MASK << 12)) | (va & (PAGE_256G - 1));
                    return Some((pa, PAGE_256G));
                }
                if (e2 & 0x6) == 0 {
                    return None;
                }
                let p1 = Self::idx_of(e2 & (ADDR_4K_MASK << 12));
                assert!(self.in_use[p1], "walked freed PDE1");

                let e1 = self.mem[p1][usize::from(i1)];
                if is_leaf_pte(e1) {
                    let pa = (e1 & (ADDR_4K_MASK << 12)) | (va & (PAGE_512M - 1));
                    return Some((pa, PAGE_512M));
                }
                if (e1 & 0x6) == 0 {
                    return None;
                }
                let p0 = Self::idx_of(e1 & (ADDR_4K_MASK << 12));
                assert!(self.in_use[p0], "walked freed PDE0");

                let e0_lo = self.mem[p0][usize::from(i0) * 2];
                let e0_hi = self.mem[p0][usize::from(i0) * 2 + 1];
                if is_leaf_pte(e0_lo) {
                    let pa = (e0_lo & (ADDR_4K_MASK << 12)) | (va & (PAGE_2M - 1));
                    return Some((pa, PAGE_2M));
                }
                if (e0_lo & 0x6) != 0 {
                    let big_phys = e0_lo & (DUAL_PDE_ADDR_BIG_MASK << 8);
                    let big_pt = Self::idx_of(big_phys);
                    assert!(self.in_use[big_pt], "walked freed PTE_64K");
                    let pte_big = self.mem[big_pt][usize::from(ib64k)];
                    if is_leaf_pte(pte_big) {
                        let pa = (pte_big & (ADDR_4K_MASK << 12)) | (va & (PAGE_64K - 1));
                        return Some((pa, PAGE_64K));
                    }
                    // MMU V3: VALID=0 | PCF=NO_VALID_4KB_PAGE (0x18) suppresses 4K lookup.
                    if ((pte_big >> 3) & 0x1f) == PTE_PCF_NO_VALID_4KB_PAGE {
                        return None;
                    }
                }
                if (e0_hi & 0x6) != 0 {
                    let small_phys = e0_hi & (ADDR_4K_MASK << 12);
                    let small_pt = Self::idx_of(small_phys);
                    assert!(self.in_use[small_pt], "walked freed PTE_4K");
                    let pte_small = self.mem[small_pt][usize::from(ip4k)];
                    if is_leaf_pte(pte_small) {
                        let pa = (pte_small & (ADDR_4K_MASK << 12)) | (va & (PAGE_4K - 1));
                        return Some((pa, PAGE_4K));
                    }
                }
                None
            }
        }

        let mut mmu = MockMmuV3::new();
        let root = mmu.alloc(); // PDE4 (2 entries: bit 56 = 0 and bit 56 = 1)
        let p3_hi = mmu.alloc(); // PDE3 under PDE4[1]
        let p2_hi = mmu.alloc();
        let p1_hi = mmu.alloc();
        let p0_hi = mmu.alloc();

        // High 57-bit VA (bit 56 = 1, PDE3 index = 3, 512 MiB-aligned) -> exercises all 6 levels!
        let va_hi = (1u64 << 56) | (3u64 << 47) | 0x0000_0040_0000_0000u64;
        let (i4, i3, i2, i1, i0, _) = va_indices_4k(va_hi);
        assert_eq!((i4, i3), (1, 3));

        // Mix cached vidmem PDEs (uvm_pt_vidmem=2 -> vol=false -> PCF=0) and sysmem PDEs (vol=true -> PCF=1).
        mmu.mem[root][usize::from(i4)] = make_single_pde_vol(MockMmuV3::phys(p3_hi), true, false);
        mmu.mem[p3_hi][usize::from(i3)] = make_single_pde_vol(MockMmuV3::phys(p2_hi), false, true);
        mmu.mem[p2_hi][usize::from(i2)] = make_single_pde_vol(MockMmuV3::phys(p1_hi), true, false);
        mmu.mem[p1_hi][usize::from(i1)] = make_single_pde_vol(MockMmuV3::phys(p0_hi), true, true);
        assert_eq!((mmu.mem[root][usize::from(i4)] >> 3) & 0x7, PDE_PCF_VALID_CACHED_ATS_ALLOWED);
        assert_eq!((mmu.mem[p3_hi][usize::from(i3)] >> 3) & 0x7, PDE_PCF_VALID_UNCACHED_ATS_ALLOWED);

        // 1) Mixed 64K BIG + 4K SMALL inside the same 2 MiB PDE0 slot with 52-bit PAs.
        let big_pt = mmu.alloc();
        let small_pt = mmu.alloc();
        mmu.mem[p0_hi][usize::from(i0) * 2] = make_dual_pde_big_vol(MockMmuV3::phys(big_pt), true, false);
        mmu.mem[p0_hi][usize::from(i0) * 2 + 1] = make_dual_pde_small_vol(MockMmuV3::phys(small_pt), false, true);

        let pa_64k = 0x000b_1000_0000_0000u64;
        let pa_4k = 0x000c_2000_0000_3000u64;
        mmu.mem[big_pt][0] = make_pte_64k_kind(
            pa_64k,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY,
        );
        mmu.mem[small_pt][19] = make_pte_4k_kind(
            pa_4k,
            false,
            Protection::ReadWriteAtomic,
            false,
            PTE_KIND_GENERIC_MEMORY,
        );
        // Chunk 0 resolves via 64K BIG; chunk 1 subpage 3 falls through PTE_64K[1]==0 to 4K SMALL.
        assert_eq!(mmu.hw_walk(root, va_hi + 0x1234), Some((pa_64k + 0x1234, PAGE_64K)));
        assert_eq!(mmu.hw_walk(root, va_hi + PAGE_64K + 0x3456), Some((pa_4k + 0x456, PAGE_4K)));
        assert_eq!(mmu.hw_walk(root, va_hi + PAGE_64K), None);

        // Canonical upper 57-bit VA (bits 63:57 all 1s) maps to the exact same PDE4[1] slot.
        let va_canon = va_hi | 0xfe00_0000_0000_0000u64;
        assert_eq!(mmu.hw_walk(root, va_canon + 0x1234), Some((pa_64k + 0x1234, PAGE_64K)));

        // Writing unmapped_pte(PAGE_64K) = 0x18 (NO_VALID_4KB_PAGE) blocks fallthrough to PTE_4K[19].
        mmu.mem[big_pt][1] = unmapped_pte(PAGE_64K);
        assert_eq!(mmu.hw_walk(root, va_hi + PAGE_64K + 0x3456), None);
        mmu.mem[big_pt][1] = 0;
        assert_eq!(mmu.hw_walk(root, va_hi + PAGE_64K + 0x3456), Some((pa_4k + 0x456, PAGE_4K)));

        // 2) Unmap 64K -> clear PDE0_BIG only, PDE0_SMALL stays live, big_pt deferred until flush_tlb.
        mmu.mem[big_pt][0] = 0;
        mmu.mem[p0_hi][usize::from(i0) * 2] = 0;
        mmu.defer_free(big_pt);
        assert!(mmu.in_use[big_pt], "PTE_64K must not be freed before TLB flush");
        assert_eq!(mmu.hw_walk(root, va_hi + PAGE_64K + 0x3456), Some((pa_4k + 0x456, PAGE_4K)));
        mmu.flush_tlb();
        assert!(!mmu.in_use[big_pt]);

        // 3) Unmap 4K -> clear PDE0_SMALL -> unpoison 2 MiB VA slot -> install 2 MiB leaf with 52-bit PA.
        mmu.mem[small_pt][19] = 0;
        mmu.mem[p0_hi][usize::from(i0) * 2 + 1] = 0;
        mmu.defer_free(small_pt);
        assert!(mmu.in_use[small_pt], "PTE_4K must not be freed before TLB flush");
        mmu.flush_tlb();
        assert!(!mmu.in_use[small_pt]);

        let pa_2m = 0x000d_4000_0000_0000u64;
        mmu.mem[p0_hi][usize::from(i0) * 2] = make_pte_2m_kind(
            pa_2m,
            false,
            Protection::ReadWriteAtomic,
            false,
            PTE_KIND_GENERIC_MEMORY,
        );
        mmu.mem[p0_hi][usize::from(i0) * 2 + 1] = 0;
        assert_eq!(mmu.hw_walk(root, va_hi + 0x12_3456), Some((pa_2m + 0x12_3456, PAGE_2M)));

        // 4) Unmap 2 MiB leaf -> PDE0 empty -> unlink PDE0 from PDE1 -> flush TLB -> 512 MiB leaf succeeds!
        mmu.mem[p0_hi][usize::from(i0) * 2] = 0;
        mmu.mem[p1_hi][usize::from(i1)] = 0;
        mmu.defer_free(p0_hi);
        assert!(mmu.in_use[p0_hi], "PDE0 must remain live until TLB flush");
        mmu.flush_tlb();
        assert!(!mmu.in_use[p0_hi]);

        let pa_512m = 0x000e_8000_0000_0000u64;
        mmu.mem[p1_hi][usize::from(i1)] = make_pte_512m_kind(
            pa_512m,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(mmu.hw_walk(root, va_hi + 0x1234_5678), Some((pa_512m + 0x1234_5678, PAGE_512M)));

        // 5) Independent PDE4[0] branch (VA >= 1<<49, above V2 49-bit ceiling) with 256 GiB leaf in PDE2.
        let p3_lo = mmu.alloc();
        let p2_lo = mmu.alloc();
        let va_256g = (1u64 << 50) | (5u64 << 38); // PDE4[0], PDE3[8], PDE2[5]
        let (l4, l3, l2, _, _, _) = va_indices_4k(va_256g);
        assert_eq!((l4, l3, l2), (0, 8, 5));
        mmu.mem[root][usize::from(l4)] = make_single_pde_vol(MockMmuV3::phys(p3_lo), true, false);
        mmu.mem[p3_lo][usize::from(l3)] = make_single_pde_vol(MockMmuV3::phys(p2_lo), true, false);
        let pa_256g = 0x000c_0000_0000_0000u64;
        mmu.mem[p2_lo][usize::from(l2)] = make_pte_256g_kind(
            pa_256g,
            true,
            Protection::ReadWriteAtomic,
            true,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(
            mmu.hw_walk(root, va_256g + 0x12_3456_7890),
            Some((pa_256g + 0x12_3456_7890, PAGE_256G))
        );
        // PDE4[1] 512M mapping remained undisturbed.
        assert_eq!(mmu.hw_walk(root, va_hi + 0x1234_5678), Some((pa_512m + 0x1234_5678, PAGE_512M)));
    }

    #[test]
    fn blackwell_and_hopper_gpu_properties_and_57bit_va_space() {
        use super::super::va_space::GpuProperties;

        let bw = GpuProperties::blackwell(0, [0xbb; 16]);
        assert_eq!(bw.va_bits, 57);
        assert_eq!(bw.max_channel_va, 1u64 << 57);
        assert!(bw.plc_supported);
        assert_eq!(bw.page_sizes, BLACKWELL_PAGE_SIZES);
        assert_eq!(bw.default_pte_kind, PTE_KIND_GENERIC_MEMORY as u8);
        assert!(bw.uses_mmu_v3());

        let hopper = GpuProperties::hopper(1, [0x90; 16]);
        assert_eq!(hopper.va_bits, 57);
        assert_eq!(hopper.max_channel_va, 1u64 << 57);
        assert!(hopper.plc_supported);
        assert_eq!(hopper.page_sizes, HOPPER_PAGE_SIZES);
        assert_eq!(hopper.default_pte_kind, PTE_KIND_GENERIC_MEMORY as u8);
        assert!(hopper.uses_mmu_v3());

        let ga100 = GpuProperties::ampere_ga100(2, [0x17; 16]);
        assert_eq!(ga100.va_bits, 49);
        assert_eq!(ga100.default_pte_kind, PTE_KIND_GENERIC_MEMORY as u8);
        assert!(!ga100.uses_mmu_v3());

        let gv100 = GpuProperties::volta(3, [0x14; 16]);
        assert_eq!(gv100.va_bits, 49);
        assert_eq!(gv100.default_pte_kind, 0);
        assert!(!gv100.uses_mmu_v3());
    }

    #[test]
    fn bar1_p2p_pte_layouts_encode_gb202_sys_coh_and_gh100_sys_ncoh() {
        use crate::gpu::chip_arch::ArchFamily;

        assert_eq!(bar1_p2p_aperture(ArchFamily::Blackwell2), Aperture::SystemCoherent);
        assert_eq!(bar1_p2p_aperture(ArchFamily::Blackwell1), Aperture::SystemCoherent);
        assert_eq!(bar1_p2p_aperture(ArchFamily::Rubin), Aperture::SystemCoherent);
        assert_eq!(bar1_p2p_aperture(ArchFamily::Hopper), Aperture::SystemNonCoherent);

        // Exact .54 ESXi GB202 128 GiB BAR1 GPAs: GPU0 0x1fc0_0000_0000, GPU2 0x1f80_0000_0000.
        let gpu0_bar1 = 0x1fc0_0000_0000u64;
        let gpu2_bar1 = 0x1f80_0000_0000u64;
        let gpu2_plus_4g = gpu2_bar1 + (4u64 << 30); // 0x1f81_0000_0000

        // Concrete .54 example: VALID=1, AP=SYS_COH(2), PCF=RW_NO_ATOMIC_UNCACHED_ACD(0x19),
        // KIND=GENERIC_MEMORY(0x6), PEER_ID=0 -> low 12 bits = 0x6cd.
        let pte_4k = make_pte_bar1_p2p_4k_kind(
            gpu2_plus_4g,
            bar1_p2p_aperture(ArchFamily::Blackwell2),
            Protection::ReadWriteAtomic, // must demote to NO_ATOMIC
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_4k, 0x0000_1f81_0000_06cd);
        assert_eq!(pte_4k & 1, 1);
        assert_eq!((pte_4k >> 1) & 0x3, 2); // SystemCoherent
        assert_eq!((pte_4k >> 3) & 0x1f, PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD);
        assert_eq!((pte_4k >> 8) & 0xf, PTE_KIND_GENERIC_MEMORY);
        assert_eq!((pte_4k >> 12) & ADDR_4K_MASK, gpu2_plus_4g >> 12);
        assert_eq!(pte_4k >> 61, 0); // PEER_ID = 0

        // ReadOnly uses RO_NO_ATOMIC_UNCACHED_ACD (0x1d) -> low 12 bits = 0x6ed.
        let pte_ro = make_pte_bar1_p2p_4k_kind(
            gpu0_bar1 + 0x2000,
            Aperture::SystemCoherent,
            Protection::ReadOnly,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_ro, 0x0000_1fc0_0000_26ed);
        assert_eq!((pte_ro >> 3) & 0x1f, PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD);
        assert_eq!(pte_ro >> 61, 0);

        // GH100 / 0x57 uses SystemNonCoherent (3 << 1 = 0x6) -> RW 0x6cf, RO 0x6ef.
        let pte_gh100 = make_pte_bar1_p2p_4k_kind(
            gpu2_plus_4g,
            bar1_p2p_aperture(ArchFamily::Hopper),
            Protection::ReadWrite,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_gh100, 0x0000_1f81_0000_06cf);
        assert_eq!((pte_gh100 >> 1) & 0x3, 3); // SystemNonCoherent
        assert_eq!(pte_gh100 >> 61, 0);
        let pte_gh100_ro = make_pte_bar1_p2p_4k_kind(
            gpu2_plus_4g,
            Aperture::SystemNonCoherent,
            Protection::ReadOnly,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_gh100_ro, 0x0000_1f81_0000_06ef);

        // 64K, 2M, and 512M encoders align down and preserve 52-bit GPA bits [51:12].
        let pte_64k = make_pte_bar1_p2p_64k_kind(
            gpu0_bar1 + 0x0003_ffff,
            Aperture::SystemCoherent,
            Protection::ReadWrite,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_64k, (gpu0_bar1 + 0x0003_0000) | 0x6cd);

        let pte_2m = make_pte_bar1_p2p_2m_kind(
            gpu2_bar1 + 0x003f_ffff,
            Aperture::SystemCoherent,
            Protection::ReadWriteAtomic,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_2m, (gpu2_bar1 + 0x0020_0000) | 0x6cd);

        let pte_512m = make_pte_bar1_p2p_512m_kind(
            gpu2_bar1 + 0x3fff_ffff,
            Aperture::SystemCoherent,
            Protection::ReadWrite,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!(pte_512m, (gpu2_bar1 + 0x2000_0000) | 0x6cd);

        // Maximum 52-bit GPA (0x000f_ffff_e000_0000) survives intact with PEER_ID=0.
        let max_52_512m = 0x000f_ffff_e000_0000u64;
        let pte_max = make_pte_bar1_p2p_512m_kind(
            max_52_512m,
            Aperture::SystemCoherent,
            Protection::ReadWrite,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!((pte_max >> 12) & ADDR_4K_MASK, max_52_512m >> 12);
        assert_eq!(pte_max >> 61, 0);

        // Defensive guard: Aperture::Peer(_) or Aperture::Video cannot sneak into BAR1 P2P PTE.
        let pte_sanitized = make_pte_bar1_p2p_4k_kind(
            gpu2_bar1,
            Aperture::Peer(5),
            Protection::ReadWrite,
            PTE_KIND_GENERIC_MEMORY,
        );
        assert_eq!((pte_sanitized >> 1) & 0x3, 3);
        assert_eq!(pte_sanitized >> 61, 0);
    }
}
