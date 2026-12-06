//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a GPU page-table walker
//! (`SysmemPageTree`, supporting 5-level 49-bit MMU V2 on Volta/Turing/Ampere/Ada and
//! 6-level 57-bit MMU V3 on Hopper/Blackwell). Page-table pages are sysmem (`uvm_pt_vidmem=0`), or with
//! `uvm_pt_vidmem=1|2` come from a per-GPU VRAM pool (`VidPtPool`) with a sysmem fallback
//! (`1`: vidmem PDEs `VOL=1`, `2`: vidmem PDEs `VOL=0` GPU L2-cached). With `uvm_pt_4k_sysmem=1`
//! a pool tree keeps its 4 KiB leaf tables in sysmem (`SysmemPageTree::leaf_4k_sysmem`).
//!
//! Locking: every function here runs under `nv_rs_uvm_lock` (uvm_node.c), which also guards
//! `VID_PT_POOLS`. Creating or retiring a pool also needs `nv_rs_rmapi_lock` (taken first; it
//! guards `GSP_FB_ALLOC` and the GPU node table): pools are made only from
//! `create_gpu_va_space` (UVM ioctl, both locks) and retired from the GSP-RM teardown paths
//! through `nv_rs_uvm_pt_pool_shutdown*` (both locks). UVM mmap and vm close hold
//! `nv_rs_uvm_lock` only, so they may take and free pages of an existing pool but never make
//! or retire one. Per-GPU golden-context trees (`GOLDEN_PAGE_TREES`, RM path,
//! `nv_rs_rmapi_lock` only) never use the pool.
use crate::kernel_vec::KernelVec;
use crate::rmapi_node;
use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::ioctl::{self, MappingAttributes};
use nv_rs_core::uvm::{mmu_v2, mmu_v3};
use nv_rs_core::uvm::pt_pool::{self, PtPageBitmap, PtVidmemMode, PtVidmemRequest};
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    Backend, ChannelInfo, ChannelResource, Environment, GpuProperties, KernelFile, Protection,
    RmUserObject, Vma,
};

extern "C" {
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_phys(cpu_ptr: *mut c_void) -> u64;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_write64(cpu_ptr: *mut c_void, offset: u32, val: u64);
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_managed_2m(phys_out: *mut u64, cpu_pages_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_managed_pages(cpu_pages_out: *mut *mut c_void, count: u32) -> u32;
    fn nv_rs_uvm_free_managed_pages(cpu_pages: *const *mut c_void, count: u32);
    fn nv_rs_uvm_insert_pages(
        vma: *mut c_void,
        addr: u64,
        cpu_pages: *const *mut c_void,
        count: u32,
    ) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_rmapi_os_pages_phys(
        token: u64,
        start_page: u64,
        out_phys: *mut u64,
        count: u64,
    ) -> i32;
    fn nv_rs_uvm_pt_vidmem_mode() -> u32;
    fn nv_rs_uvm_pt_4k_sysmem() -> u32;
    fn nv_rs_uvm_bar1_store_probe() -> u32;
    fn nv_rs_uvm_pt_bar1_probe_uc(phys: u64) -> i32;
    fn nv_rs_uvm_pt_bar1_probe_wc(io: *mut c_void, gpu_id: u32) -> i32;
    fn nv_rs_uvm_hypervisor_present() -> bool;
    fn nv_rs_uvm_pt_probe_light(io: *mut c_void, best_ns: *mut u64) -> i32;
    fn nv_rs_uvm_pt_auto_log(gpu_id: u32, mode: u32, reasons: u32, best_ns: u64, stores: u32);
    fn nv_rs_uvm_pt_probe_rounds(io: *mut c_void, round_ns: *mut u64, rounds: u32) -> i32;
    fn nv_rs_uvm_pt_pool_hwm_note(pages: u32);
    fn nv_rs_uvm_pt_pool_full_once(gpu_id: u32, fb_base: u64, in_use: u32);
    fn nv_rs_uvm_pt_auto_median_log(
        gpu_id: u32,
        mode: u32,
        reasons: u32,
        median_ns: u64,
        best_ns: u64,
        stores: u32,
        rounds: u32,
    );
    fn nv_rs_uvm_pt_vidmem_resolved_set(mode: u32);
    fn nv_rs_uvm_pt_ioremap(phys: u64, size: u64) -> *mut c_void;
    fn nv_rs_uvm_pt_iounmap(io: *mut c_void);
    fn nv_rs_uvm_pt_io_zero(io_page: *mut c_void);
    fn nv_rs_uvm_pt_io_write64(io_page: *mut c_void, offset: u32, val: u64);
    fn nv_rs_uvm_pt_io_write64_batch(
        io_page: *mut c_void,
        offset: u32,
        vals: *const u64,
        count: u32,
    );
    fn nv_rs_uvm_pt_io_zero_qwords(io_page: *mut c_void, offset: u32, count: u32);
    // Only the debug walk (debug_walk_va) reads page tables back.
    #[allow(dead_code)]
    fn nv_rs_uvm_pt_io_read64(io_page: *mut c_void, offset: u32) -> u64;
    fn nv_rs_uvm_pt_io_flush(io: *mut c_void);
    fn nv_rs_fb_scrub_zero(io: *mut c_void, size: u64) -> u64;
    fn nv_rs_uvm_pt_pool_shutdown(gpu_id: u32);
    fn nv_rs_uvm_pt_pool_shutdown_unlocked(gpu_id: u32);
    fn nv_rs_uvm_lock_under_rmapi();
    fn nv_rs_uvm_unlock_under_rmapi();
    fn nv_rs_gsp_vmm_ipc() -> bool;
    fn nv_rs_rmapi_gpu_bar1(gpu_id: u32, phys_out: *mut u64, size_out: *mut u64) -> i32;
    fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
    /// Module parameter `sysmem_large_pte` (rmapi_node.c): 2, or 0 for every other value.
    fn nv_rs_sysmem_large_pte() -> u32;
    /// Module parameter `gsp_debug`.
    fn nv_rs_gsp_debug_enabled() -> bool;
    /// Prints the session line of the sysmem page-size counters (rmapi_node.c), adding the
    /// allocator's own; `count` must be `SPT_COUNT`.
    fn nv_rs_sysmem_pte_report(counters: *const u64, count: u32);
    fn nv_rs_clock_ktime_ns() -> u64;
    /// The allocation behind `token` is one nv_alloc_pages made write-back (rmapi_node.c):
    /// the kind sysmem_large_pte=2 backs with order-9 blocks.
    fn nv_rs_rmapi_os_pages_chunk_eligible(token: u64) -> bool;
}

const MAX_RANGES: usize = 4096;
const MAX_CHANNELS: usize = 1024;
const MAX_MANAGED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_64K: u64 = mmu_v2::PAGE_64K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;
const PAGE_512M: u64 = mmu_v2::PAGE_512M;

const PT_LEVEL_PDE4: u8 = 0;
const PT_LEVEL_PDE3: u8 = 1;
const PT_LEVEL_PDE2: u8 = 2;
const PT_LEVEL_PDE1: u8 = 3;
const PT_LEVEL_PDE0: u8 = 4;
const PT_LEVEL_PTE_4K: u8 = 5;
const PT_LEVEL_PTE_64K: u8 = 6;

/// Translates `mmu_v2::PT_LEVEL_*` (5-level numbering: PDE3=0..PTE_64K=5) into
/// `SysmemPageTree`'s unified 6-level numbering (PDE4=0, PDE3=1..PTE_64K=6).
///
/// An unknown level maps to `u8::MAX`, which no page carries. That fails OPEN, not closed: a
/// lookup with it finds nothing, so an mmu_v2 walker reads the range as unmapped and skips it
/// (F1's symptom), and `attach_raw_page` would tag an orphan. It cannot happen today, since
/// every `mmu_v2` level is const-asserted below; the PageTableOps impl translates through
/// [`v2_level`], which stops a debug build on a miss and counts it in release builds.
#[inline]
const fn mmu_v2_level_to_tree(level: u8) -> u8 {
    match level {
        mmu_v2::PT_LEVEL_PDE3 => PT_LEVEL_PDE3,
        mmu_v2::PT_LEVEL_PDE2 => PT_LEVEL_PDE2,
        mmu_v2::PT_LEVEL_PDE1 => PT_LEVEL_PDE1,
        mmu_v2::PT_LEVEL_PDE0 => PT_LEVEL_PDE0,
        mmu_v2::PT_LEVEL_PTE_4K => PT_LEVEL_PTE_4K,
        mmu_v2::PT_LEVEL_PTE_64K => PT_LEVEL_PTE_64K,
        _ => u8::MAX,
    }
}

const _: () = {
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PDE3) == PT_LEVEL_PDE3);
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PDE2) == PT_LEVEL_PDE2);
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PDE1) == PT_LEVEL_PDE1);
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PDE0) == PT_LEVEL_PDE0);
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PTE_4K) == PT_LEVEL_PTE_4K);
    assert!(mmu_v2_level_to_tree(mmu_v2::PT_LEVEL_PTE_64K) == PT_LEVEL_PTE_64K);
    assert!(mmu_v2_level_to_tree(0xfe) == u8::MAX);
};

/// [`mmu_v2_level_to_tree`] for the PageTableOps impl. A level `mmu_v2` does not define is a
/// bug: debug builds (the host tests) stop here, release builds count it in the session line
/// (`v2_guard`) and go on with the failing-open sentinel.
#[inline]
fn v2_level(level: u8) -> u8 {
    let tree = mmu_v2_level_to_tree(level);
    if tree == u8::MAX {
        debug_assert!(false, "mmu_v2 level {level} has no SysmemPageTree level");
        spt_add(SPT_V2_GUARD, 1);
    }
    tree
}

const PT_STATE_LIVE: u8 = 0;
const PT_STATE_PENDING_FREE: u8 = 1;
const PT_STATE_REUSABLE: u8 = 2;
const PT_STATE_RESERVED: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PeerPteMode {
    Local,
    Mailbox(u8),
    Bar1P2pV2,
    Bar1P2pV3(mmu_v3::Aperture),
}

/// Live count of cross-GPU peer VRAM `ext_maps` entries across all `PAGE_TREES` (R15).
/// Lets `gsp_peer_p2p_teardown_gpu` skip taking `nv_rs_uvm_lock` when no peer maps exist.
static UVM_PEER_EXT_MAP_COUNT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

/// Monotonic generation stamped on every `SysmemPageTree::init` (R20), preventing stale `0x57`
/// peer DMA unmaps from touching a recycled tree slot with the same `(client, h_vaspace)`.
static PAGE_TREE_GEN: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(1);

#[inline]
fn next_page_tree_gen() -> u32 {
    let g = PAGE_TREE_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    if g == 0 {
        PAGE_TREE_GEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed)
    } else {
        g
    }
}

#[inline]
fn dec_peer_ext_map_count() {
    let mut cur = UVM_PEER_EXT_MAP_COUNT.load(core::sync::atomic::Ordering::Acquire);
    while cur != 0 {
        match UVM_PEER_EXT_MAP_COUNT.compare_exchange_weak(
            cur,
            cur - 1,
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

#[inline]
pub(crate) fn has_active_peer_vram_maps() -> bool {
    UVM_PEER_EXT_MAP_COUNT.load(core::sync::atomic::Ordering::Acquire) != 0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    NoMemory,
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

struct PtPage {
    /// System physical address, or FB offset for a pool page.
    phys: core::cell::Cell<u64>,
    /// Kernel address of a sysmem page, or `__iomem` address of a pool page inside the
    /// pool's BAR1 mapping. Null once freed or once a pool shutdown abandoned the page.
    cpu: core::cell::Cell<*mut c_void>,
    /// Parent table index (or next free-slot index when `state == PT_STATE_REUSABLE`).
    parent: core::cell::Cell<u32>,
    /// Slot index inside `parent` (`0..512`).
    slot: core::cell::Cell<u16>,
    /// Number of live child page-table pages linked under this directory.
    child_count: core::cell::Cell<u16>,
    /// Level tag (`PT_LEVEL_PDE4..=PT_LEVEL_PTE_64K`).
    level: core::cell::Cell<u8>,
    /// Page from the GPU's page-table VRAM pool: accessed with writeq/readq only, and the
    /// PDE pointing at it uses aperture VIDEO_MEMORY.
    is_video: core::cell::Cell<bool>,
    /// Lifecycle state (`PT_STATE_LIVE`, `PT_STATE_PENDING_FREE`, `PT_STATE_REUSABLE`).
    state: core::cell::Cell<u8>,
    /// H1 quarantine: an unconfirmed CE PT failure may still execute a queued DMA write into
    /// this VRAM page, so it MUST NOT return to `VidPtPool` for the rest of the session.
    quarantined: core::cell::Cell<bool>,
    /// Exact 512-bit leaf-PTE occupancy mask (zero BAR1 reads on unmap/conflict check):
    /// - `PT_LEVEL_PTE_4K`: bits `0..512` = live 4 KiB PTEs.
    /// - `PT_LEVEL_PTE_64K`: bits `0..32` in word 0 = live 64 KiB BIG PTEs.
    /// - `PT_LEVEL_PDE0`: bits `0..256` in words `0..4` = live 2 MiB leaf PTEs.
    /// - `PT_LEVEL_PDE1`: bits `0..512` = live 512 MiB leaf PTEs.
    live_mask: [core::cell::Cell<u64>; 8],
}

impl PtPage {
    fn new(phys: u64, cpu: *mut c_void, parent: u32, slot: u16, level: u8, is_video: bool) -> Self {
        let z = core::hint::black_box(0u64);
        Self {
            phys: core::cell::Cell::new(phys),
            cpu: core::cell::Cell::new(cpu),
            parent: core::cell::Cell::new(parent),
            slot: core::cell::Cell::new(slot),
            child_count: core::cell::Cell::new(0),
            level: core::cell::Cell::new(level),
            is_video: core::cell::Cell::new(is_video),
            state: core::cell::Cell::new(PT_STATE_LIVE),
            quarantined: core::cell::Cell::new(false),
            live_mask: [
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
                core::cell::Cell::new(z),
            ],
        }
    }

    #[inline]
    fn reinit(&self, phys: u64, cpu: *mut c_void, parent: u32, slot: u16, level: u8, is_video: bool) {
        self.phys.set(phys);
        self.cpu.set(cpu);
        self.parent.set(parent);
        self.slot.set(slot);
        self.child_count.set(0);
        self.level.set(level);
        self.is_video.set(is_video);
        self.state.set(PT_STATE_LIVE);
        self.quarantined.set(false);
        self.mask_clear_all();
    }

    #[inline]
    fn write64(&self, offset: u32, val: u64) {
        let cpu = self.cpu.get();
        if cpu.is_null() {
            return;
        }
        unsafe {
            if self.is_video.get() {
                nv_rs_uvm_pt_io_write64(cpu, offset, val);
                pt_pool_note_write();
            } else {
                nv_rs_uvm_write64(cpu, offset, val);
            }
        }
    }

    #[inline]
    fn read64(&self, offset: u32) -> u64 {
        let cpu = self.cpu.get();
        if cpu.is_null() {
            return 0;
        }
        unsafe {
            if self.is_video.get() {
                pt_io_note_readback();
                nv_rs_uvm_pt_io_read64(cpu, offset)
            } else {
                ptr::read_volatile((cpu as *const u8).add(offset as usize) as *const u64)
            }
        }
    }

    #[inline]
    fn mask_clear_all(&self) {
        let z = core::hint::black_box(0u64);
        let mut i = 0usize;
        while i < 8 {
            self.live_mask[i].set(z);
            i += 1;
        }
    }

    #[inline]
    fn mask_has_bit(&self, bit: usize) -> bool {
        if bit >= 512 {
            return false;
        }
        (self.live_mask[bit >> 6].get() & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    fn mask_set_bit(&self, bit: usize) {
        if bit < 512 {
            let w = bit >> 6;
            self.live_mask[w].set(self.live_mask[w].get() | (1u64 << (bit & 63)));
        }
    }

    #[inline]
    fn mask_clear_bit(&self, bit: usize) {
        if bit < 512 {
            let w = bit >> 6;
            self.live_mask[w].set(self.live_mask[w].get() & !(1u64 << (bit & 63)));
        }
    }

    #[inline]
    fn mask_set_range(&self, start: usize, count: usize) {
        if count == 0 || start >= 512 {
            return;
        }
        let end = (start + count).min(512);
        let mut w = start >> 6;
        let last = (end - 1) >> 6;
        while w <= last {
            let bits = mmu_v2::slot_mask_word_bits(w, start, end - start);
            self.live_mask[w].set(self.live_mask[w].get() | bits);
            w += 1;
        }
    }

    #[inline]
    fn mask_clear_range(&self, start: usize, count: usize) {
        if count == 0 || start >= 512 {
            return;
        }
        let end = (start + count).min(512);
        let mut w = start >> 6;
        let last = (end - 1) >> 6;
        while w <= last {
            let bits = mmu_v2::slot_mask_word_bits(w, start, end - start);
            self.live_mask[w].set(self.live_mask[w].get() & !bits);
            w += 1;
        }
    }

    #[inline]
    fn mask_any_in_range(&self, start: usize, count: usize) -> bool {
        if count == 0 || start >= 512 {
            return false;
        }
        let end = (start + count).min(512);
        let mut w = start >> 6;
        let last = (end - 1) >> 6;
        while w <= last {
            let bits = mmu_v2::slot_mask_word_bits(w, start, end - start);
            if (self.live_mask[w].get() & bits) != 0 {
                return true;
            }
            w += 1;
        }
        false
    }

    #[inline]
    fn mask_is_empty(&self) -> bool {
        let mut acc = 0u64;
        let mut i = 0usize;
        while i < 8 {
            acc |= self.live_mask[i].get();
            i += 1;
        }
        acc == 0
    }
}

/// Reference to an RM memory allocation pinned by an active UVM external GPU mapping.
#[derive(Clone, Copy)]
struct ExternalMapRef {
    base: u64,
    length: u64,
    is_video: bool,
    gpu_cached: bool,
    gpu_id: u32,
    backing: u64,
}

const _: () = assert!(core::mem::size_of::<ExternalMapRef>() == 32);

/// Flushes GPU L2 sysmem lines for every distinct GPU that held a cached non-video
/// external mapping (in `range` if `Some((base, end))`, or across all active mappings if `None`).
/// Returns `(failed_gpus, failed_count)` so callers quarantine backing pages on any GPU whose
/// L2 evict failed.
#[inline(never)]
fn flush_cached_sysmem_gpus(
    tree_gpu_id: u32,
    ext_maps: &[ExternalMapRef],
    range: Option<(u64, u64)>,
    reason: u32,
) -> ([u32; 8], usize) {
    let mut gpus = [0u32; 8];
    let mut tags = [0u32; 8];
    let mut count = 0usize;
    let mut failed = [0u32; 8];
    let mut failed_count = 0usize;
    let mut record_failed = |gid: u32| {
        let mut f = 0usize;
        while f < failed_count {
            if failed[f] == gid {
                return;
            }
            f += 1;
        }
        if failed_count < failed.len() {
            failed[failed_count] = gid;
            failed_count += 1;
        }
    };
    for slot in ext_maps {
        if slot.length == 0 || slot.is_video || !slot.gpu_cached {
            continue;
        }
        if let Some((base, end)) = range {
            if slot.base < base || slot.base.saturating_add(slot.length) > end {
                continue;
            }
        }
        let slot_tag = slot.backing as u32;
        for gid in [tree_gpu_id, slot.gpu_id] {
            if gid == 0 {
                continue;
            }
            let mut seen = false;
            let mut k = 0usize;
            while k < count {
                if gpus[k] == gid {
                    seen = true;
                    break;
                }
                k += 1;
            }
            if !seen {
                if count < gpus.len() {
                    gpus[count] = gid;
                    tags[count] = slot_tag;
                    count += 1;
                } else if !unsafe { rmapi_node::flush_gpu_l2_sysmem(gid, reason, slot_tag) } {
                    record_failed(gid);
                }
            }
        }
    }
    let mut i = 0usize;
    while i < count {
        if !unsafe { rmapi_node::flush_gpu_l2_sysmem(gpus[i], reason, tags[i]) } {
            record_failed(gpus[i]);
        }
        i += 1;
    }
    (failed, failed_count)
}

#[inline]
fn gpu_in_failed_list(failed: &[u32; 8], failed_count: usize, gid: u32) -> bool {
    if gid == 0 || failed_count == 0 {
        return false;
    }
    let mut i = 0usize;
    while i < failed_count {
        if failed[i] == gid {
            return true;
        }
        i += 1;
    }
    false
}

/// Dynamically scaled GPU page-table tree supporting both:
/// - 5-level 49-bit MMU V2 (`PDE3 -> PDE2 -> PDE1 (or 512M) -> PDE0 (dual 64K/4K or 2M) -> PTE`)
/// - 6-level 57-bit MMU V3 (`PDE4 -> PDE3 -> PDE2 -> PDE1 (or 512M) -> PDE0 (dual 64K/4K or 2M) -> PTE`)
/// backed by sysmem pages or VRAM pool pages with per-page sysmem fallback (`pt_session != 0`).
struct SysmemPageTree {
    active: bool,
    is_turing_plus: bool,
    /// `true` on Ampere+ (`arch >= 0x170`), enabling 512 MiB leaf PTEs in `PDE1`.
    supports_512m: bool,
    /// `true` on Hopper/Blackwell/Rubin 6-level 57-bit MMU V3 (`PDE4` root, 2 entries);
    /// `false` on Volta/Turing/Ampere/Ada 5-level 49-bit MMU V2 (`PDE3` root, 4 entries).
    mmu_v3: bool,
    token: u64,
    /// The `/dev/nvidia-rs-uvm` file (`UvmFile` address) that registered this GPU VA
    /// space. Lookups from a file only see its own trees, and managed pages are only
    /// mapped into the trees of the file that owns the range.
    owner: usize,
    gpu_id: u32,
    root_phys: u64,
    pages: KernelVec<PtPage>,
    /// Active external mappings pinning underlying RM VRAM/sysmem until unmap or VA-space teardown.
    ext_maps: KernelVec<ExternalMapRef>,
    /// Last child found per target child level
    /// (`0=PDE3 [V3], 1=PDE2, 2=PDE1, 3=PDE0, 4=PTE_4K, 5=PTE_64K`).
    last_child: core::cell::Cell<[u32; 6]>,
    /// Intrusive freelist head of `PT_STATE_REUSABLE` indices in `pages` (0 = empty; slot 0 is root).
    free_slot_head: core::cell::Cell<u32>,
    /// `true` while at least one unlinked PT/PDE0 page awaits TLB invalidation before free.
    has_pending_free: core::cell::Cell<bool>,
    /// Session of the page-table VRAM pool this tree takes pages from
    /// (`gsp_bringup::physical_bar1_session`); 0: sysmem pages only, which is always the case
    /// with `uvm_pt_vidmem=0`.
    pt_session: u64,
    /// Pool pages currently held in `pages` (live + pending-free + abandoned).
    vid_pages: core::cell::Cell<u32>,
    /// A pool shutdown abandoned this tree's pool pages (zeroed, then no CPU access): nothing
    /// is mapped into it any more and its root is not registered again.
    dead: bool,
    /// Packed flags: bits 1:0 = `PtVidmemMode`, bit 6 = `leaf_4k_sysmem`, bit 7 = `is_golden`.
    pt_mode_flags: u8,
    /// Monotonic generation assigned on `init()` to detect recycled VA-space handles (R20).
    gen: u32,
    /// Pool I/O of this tree (diag 0x00a5 at destroy) and its TLB invalidates.
    io: PtIoCells,
}

impl SysmemPageTree {
    const fn new() -> Self {
        Self {
            active: false,
            is_turing_plus: false,
            supports_512m: false,
            mmu_v3: false,
            token: 0,
            owner: 0,
            gpu_id: 0,
            root_phys: 0,
            pages: KernelVec::new(),
            ext_maps: KernelVec::new(),
            last_child: core::cell::Cell::new([0; 6]),
            free_slot_head: core::cell::Cell::new(0),
            has_pending_free: core::cell::Cell::new(false),
            pt_session: 0,
            vid_pages: core::cell::Cell::new(0),
            dead: false,
            pt_mode_flags: 0,
            gen: 0,
            io: PtIoCells::new(),
        }
    }

    const PT_MODE_MASK: u8 = 0x03;
    const FLAG_LEAF_4K_SYSMEM: u8 = 0x40;
    const FLAG_IS_GOLDEN: u8 = 0x80;

    #[inline]
    const fn pt_mode(&self) -> PtVidmemMode {
        PtVidmemMode::from_param((self.pt_mode_flags & Self::PT_MODE_MASK) as u32)
    }

    #[inline]
    fn set_pt_mode(&mut self, mode: PtVidmemMode) {
        self.pt_mode_flags =
            (self.pt_mode_flags & !Self::PT_MODE_MASK) | ((mode as u8) & Self::PT_MODE_MASK);
    }

    #[inline]
    const fn is_golden(&self) -> bool {
        (self.pt_mode_flags & Self::FLAG_IS_GOLDEN) != 0
    }

    #[inline]
    fn set_golden(&mut self, golden: bool) {
        if golden {
            self.pt_mode_flags |= Self::FLAG_IS_GOLDEN;
        } else {
            self.pt_mode_flags &= !Self::FLAG_IS_GOLDEN;
        }
    }

    #[inline]
    const fn leaf_4k_sysmem(&self) -> bool {
        (self.pt_mode_flags & Self::FLAG_LEAF_4K_SYSMEM) != 0
    }

    #[inline]
    fn set_leaf_4k_sysmem(&mut self, enabled: bool) {
        if enabled {
            self.pt_mode_flags |= Self::FLAG_LEAF_4K_SYSMEM;
        } else {
            self.pt_mode_flags &= !Self::FLAG_LEAF_4K_SYSMEM;
        }
    }

    #[inline]
    const fn hint_slot(target_level: u8) -> usize {
        match target_level {
            PT_LEVEL_PDE3 => 0,
            PT_LEVEL_PDE2 => 1,
            PT_LEVEL_PDE1 => 2,
            PT_LEVEL_PDE0 => 3,
            PT_LEVEL_PTE_4K => 4,
            _ => 5, // PT_LEVEL_PTE_64K
        }
    }

    /// Root page directory entry count passed to `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY`:
    /// `2` for MMU V3 (`PDE4`, VA bit 56) and `4` for MMU V2 (`PDE3`, VA bits 48:47).
    #[inline]
    const fn root_entries(&self) -> u32 {
        if self.mmu_v3 {
            mmu_v3::ROOT_PDE4_ENTRIES
        } else {
            4
        }
    }

    #[inline]
    fn va_indices(&self, va: u64) -> (u16, u16, u16, u16, u16, u16) {
        if self.mmu_v3 {
            mmu_v3::va_indices_4k(va)
        } else {
            let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);
            (0, i3, i2, i1, i0, ip)
        }
    }

    #[inline]
    fn find_pde3(&self, i4: u16) -> Option<usize> {
        if self.mmu_v3 {
            self.find_child(0, i4, PT_LEVEL_PDE3)
        } else {
            Some(0)
        }
    }

    #[inline]
    fn find_or_alloc_pde3(&mut self, i4: u16) -> Option<usize> {
        if self.mmu_v3 {
            self.find_or_alloc_child(0, i4, PT_LEVEL_PDE3)
        } else {
            Some(0)
        }
    }

    #[inline]
    fn encode_pte_4k(
        &self,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_4k_kind(phys, is_video, prot, cached, kind)
        } else {
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_peer_4k(
        &self,
        phys: u64,
        peer_id: u8,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_peer_4k_kind(phys, peer_id, prot, cached, kind)
        } else {
            mmu_v2::make_pte_peer_4k_kind(phys, peer_id, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_64k(
        &self,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_64k_kind(phys, is_video, prot, cached, kind)
        } else {
            mmu_v2::make_pte_64k_kind(phys, is_video, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_peer_64k(
        &self,
        phys: u64,
        peer_id: u8,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_peer_64k_kind(phys, peer_id, prot, cached, kind)
        } else {
            mmu_v2::make_pte_peer_64k_kind(phys, peer_id, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_2m(
        &self,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_2m_kind(phys, is_video, prot, cached, kind)
        } else {
            mmu_v2::make_pte_2m_kind(phys, is_video, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_peer_2m(
        &self,
        phys: u64,
        peer_id: u8,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_peer_2m_kind(phys, peer_id, prot, cached, kind)
        } else {
            mmu_v2::make_pte_peer_2m_kind(phys, peer_id, prot, cached, kind)
        }
    }

    #[inline]
    fn encode_pte_512m(
        &self,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.mmu_v3 {
            mmu_v3::make_pte_512m_kind(phys, is_video, prot, cached, kind)
        } else {
            mmu_v2::make_pte_512m_kind(phys, is_video, prot, cached, kind)
        }
    }

    fn record_ext_map(&mut self, entry: ExternalMapRef) -> bool {
        let is_peer_vram = entry.length != 0
            && entry.is_video
            && entry.gpu_id != 0
            && self.gpu_id != 0
            && entry.gpu_id != self.gpu_id;
        let stored = {
            let mut placed = false;
            for slot in self.ext_maps.iter_mut() {
                if slot.length == 0 {
                    *slot = entry;
                    placed = true;
                    break;
                }
            }
            if placed {
                true
            } else {
                self.ext_maps.push(entry).is_some()
            }
        };
        if stored && is_peer_vram {
            UVM_PEER_EXT_MAP_COUNT.fetch_add(1, core::sync::atomic::Ordering::Release);
        }
        stored
    }

    fn release_ext_maps_in(&mut self, base: u64, length: u64, tlb_flushed: bool) {
        if length == 0 {
            return;
        }
        let end = base.saturating_add(length);
        let (failed, failed_count) = flush_cached_sysmem_gpus(
            self.gpu_id,
            self.ext_maps.as_slice(),
            Some((base, end)),
            crate::gsp_bringup::evict_reason::UVM_UNMAP,
        );
        let len = self.ext_maps.len();
        let mut idx = 0usize;
        while idx < len {
            let m = self.ext_maps.as_slice()[idx];
            if m.length == 0 {
                idx += 1;
                continue;
            }
            let m_end = m.base.saturating_add(m.length);
            if m_end <= base || m.base >= end {
                idx += 1;
                continue;
            }
            if m.base >= base && m_end <= end {
                self.ext_maps.as_mut_slice()[idx].length = 0;
                let is_peer_vram =
                    m.is_video && m.gpu_id != 0 && self.gpu_id != 0 && m.gpu_id != self.gpu_id;
                if is_peer_vram {
                    dec_peer_ext_map_count();
                }
                if is_peer_vram && !tlb_flushed {
                    unsafe {
                        rmapi_node::record_peer_vram_quarantine(self.gpu_id, m.gpu_id, m.backing, m.length);
                    }
                    idx += 1;
                    continue;
                }
                let quarantine = !m.is_video
                    && m.gpu_cached
                    && (gpu_in_failed_list(&failed, failed_count, self.gpu_id)
                        || gpu_in_failed_list(&failed, failed_count, m.gpu_id));
                if !quarantine {
                    unsafe { rmapi_node::release_memory_backing(m.is_video, m.gpu_id, m.backing) };
                } else {
                    let q_gpu = if self.gpu_id != 0 { self.gpu_id } else { m.gpu_id };
                    unsafe { rmapi_node::record_l2_quarantined_token(q_gpu, m.backing) };
                }
            } else if base <= m.base {
                let slot = &mut self.ext_maps.as_mut_slice()[idx];
                slot.base = end;
                slot.length = m_end - end;
            } else if end >= m_end {
                self.ext_maps.as_mut_slice()[idx].length = base - m.base;
            } else {
                // Middle split: keep backing ref for the right half too before trimming left half.
                let retained =
                    unsafe { rmapi_node::retain_memory_backing(m.is_video, m.gpu_id, m.backing) };
                if retained {
                    let right = ExternalMapRef {
                        base: end,
                        length: m_end - end,
                        is_video: m.is_video,
                        gpu_cached: m.gpu_cached,
                        gpu_id: m.gpu_id,
                        backing: m.backing,
                    };
                    if self.record_ext_map(right) {
                        self.ext_maps.as_mut_slice()[idx].length = base - m.base;
                    } else {
                        unsafe { rmapi_node::release_memory_backing(m.is_video, m.gpu_id, m.backing) };
                    }
                }
            }
            idx += 1;
        }
    }

    #[inline(never)]
    fn alloc_raw_pt_page(&mut self) -> Option<usize> {
        // A split table's level is not known yet: with leaf_4k_sysmem it is always sysmem.
        let (phys, cpu, is_video) = if pt_pool::page_from_pool(
            self.pt_session != 0 && !self.dead,
            true,
            self.leaf_4k_sysmem(),
        ) {
            if let Some((fb_phys, io)) = pt_pool_alloc(self.gpu_id, self.pt_session) {
                (fb_phys, io, true)
            } else {
                let mut sys_phys = 0u64;
                let mut sys_cpu: *mut c_void = ptr::null_mut();
                if unsafe { nv_rs_uvm_alloc_pt_page(&mut sys_phys, &mut sys_cpu) } != 0 {
                    return None;
                }
                (sys_phys, sys_cpu, false)
            }
        } else {
            let mut sys_phys = 0u64;
            let mut sys_cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut sys_phys, &mut sys_cpu) } != 0 {
                return None;
            }
            (sys_phys, sys_cpu, false)
        };

        let reuse = self.free_slot_head.get() as usize;
        let idx = if reuse != 0 && reuse < self.pages.len() {
            let slice = self.pages.as_slice();
            let next_free = slice[reuse].parent.get();
            self.free_slot_head.set(next_free);
            slice[reuse].reinit(phys, cpu, u32::MAX, 0, 0xff, is_video);
            slice[reuse].state.set(PT_STATE_RESERVED);
            reuse
        } else {
            let page = PtPage::new(phys, cpu, u32::MAX, 0, 0xff, is_video);
            page.state.set(PT_STATE_RESERVED);
            let Some(new_idx) = self.pages.push(page) else {
                if is_video {
                    pt_pool_free(self.gpu_id, self.pt_session, phys);
                } else {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                }
                return None;
            };
            new_idx
        };

        if is_video {
            self.vid_pages.set(self.vid_pages.get().saturating_add(1));
        }
        Some(idx)
    }

    #[inline(never)]
    fn free_raw_pt_page(&mut self, idx: usize) {
        let slice = self.pages.as_slice();
        if idx == 0 || idx >= slice.len() {
            return;
        }
        let page = &slice[idx];
        if page.state.get() != PT_STATE_RESERVED {
            return;
        }
        let cpu = page.cpu.get();
        let phys = page.phys.get();
        let is_video = page.is_video.get();
        page.cpu.set(ptr::null_mut());
        page.phys.set(0);
        page.is_video.set(false);
        page.state.set(PT_STATE_REUSABLE);
        page.parent.set(self.free_slot_head.get());
        self.free_slot_head.set(idx as u32);
        if is_video {
            self.vid_pages.set(self.vid_pages.get().saturating_sub(1));
            if !self.dead && self.pt_session != 0 {
                pt_pool_free(self.gpu_id, self.pt_session, phys);
            }
        } else if !cpu.is_null() {
            unsafe { nv_rs_uvm_free_pt_page(cpu) };
        }
    }

    #[inline(never)]
    fn attach_raw_pt_page_ref(&self, idx: usize, parent: usize, slot: u16, level: u8) -> (u64, bool) {
        let slice = self.pages.as_slice();
        let page = &slice[idx];
        page.parent.set(parent as u32);
        page.slot.set(slot);
        page.level.set(level);
        page.state.set(PT_STATE_LIVE);
        if parent < slice.len() {
            slice[parent]
                .child_count
                .set(slice[parent].child_count.get().saturating_add(1));
        }
        let mut last = self.last_child.get();
        last[Self::hint_slot(level)] = idx as u32;
        self.last_child.set(last);
        (page.phys.get(), page.is_video.get())
    }

    #[inline(never)]
    fn attach_raw_pt_page(&mut self, idx: usize, parent: usize, slot: u16, level: u8) -> (u64, bool) {
        self.attach_raw_pt_page_ref(idx, parent, slot, level)
    }

    /// Allocates an unzeroed `PT_STATE_RESERVED` VRAM pool page for full-page CE DMA fill.
    /// Safety invariant: caller MUST populate all 4,096 bytes in VRAM (via CE DMA or full-page
    /// BAR1 fallback + `pt_pool_sync`) BEFORE linking the page into any `PDE0` slot.
    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn alloc_raw_vid_pt_page_unzeroed(&mut self) -> Option<usize> {
        if self.pt_session == 0 || self.dead || self.leaf_4k_sysmem() {
            return None;
        }
        let (phys, cpu) = pt_pool_alloc_unzeroed(self.gpu_id, self.pt_session)?;
        let reuse = self.free_slot_head.get() as usize;
        let idx = if reuse != 0 && reuse < self.pages.len() {
            let slice = self.pages.as_slice();
            let next_free = slice[reuse].parent.get();
            self.free_slot_head.set(next_free);
            slice[reuse].reinit(phys, cpu, u32::MAX, 0, 0xff, true);
            slice[reuse].state.set(PT_STATE_RESERVED);
            reuse
        } else {
            let page = PtPage::new(phys, cpu, u32::MAX, 0, 0xff, true);
            page.state.set(PT_STATE_RESERVED);
            let Some(new_idx) = self.pages.push(page) else {
                pt_pool_free(self.gpu_id, self.pt_session, phys);
                return None;
            };
            new_idx
        };
        self.vid_pages.set(self.vid_pages.get().saturating_add(1));
        Some(idx)
    }

    #[inline(never)]
    fn alloc_page(&mut self, parent: u32, slot: u16, level: u8) -> Option<usize> {
        // `level` is the tree's own numbering (PT_LEVEL_*, PDE4 = 0 on both MMU v2 and v3), never
        // mmu_v2's: its PT_LEVEL_PTE_4K is this tree's PDE0 (F1).
        let (phys, cpu, is_video) = if pt_pool::page_from_pool(
            self.pt_session != 0 && !self.dead,
            level == PT_LEVEL_PTE_4K,
            self.leaf_4k_sysmem(),
        ) {
            if let Some((fb_phys, io)) = pt_pool_alloc(self.gpu_id, self.pt_session) {
                (fb_phys, io, true)
            } else {
                // Pool full: this page comes from sysmem, as stock falls back per directory.
                let mut sys_phys = 0u64;
                let mut sys_cpu: *mut c_void = ptr::null_mut();
                if unsafe { nv_rs_uvm_alloc_pt_page(&mut sys_phys, &mut sys_cpu) } != 0 {
                    return None;
                }
                (sys_phys, sys_cpu, false)
            }
        } else {
            let mut sys_phys = 0u64;
            let mut sys_cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut sys_phys, &mut sys_cpu) } != 0 {
                return None;
            }
            (sys_phys, sys_cpu, false)
        };

        let reuse = self.free_slot_head.get() as usize;
        let idx = if reuse != 0 && reuse < self.pages.len() {
            let slice = self.pages.as_slice();
            let next_free = slice[reuse].parent.get();
            self.free_slot_head.set(next_free);
            slice[reuse].reinit(phys, cpu, parent, slot, level, is_video);
            reuse
        } else {
            let Some(new_idx) = self
                .pages
                .push(PtPage::new(phys, cpu, parent, slot, level, is_video))
            else {
                if is_video {
                    pt_pool_free(self.gpu_id, self.pt_session, phys);
                } else {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                }
                return None;
            };
            new_idx
        };

        if is_video {
            self.vid_pages.set(self.vid_pages.get().saturating_add(1));
        }
        if parent != u32::MAX {
            let p_idx = parent as usize;
            let slice = self.pages.as_slice();
            if p_idx < slice.len() {
                slice[p_idx]
                    .child_count
                    .set(slice[p_idx].child_count.get().saturating_add(1));
            }
        }
        Some(idx)
    }

    /// `pt_session`: the GPU's page-table pool session to draw pages from, or 0 for sysmem only.
    fn init(&mut self, token: u64, gpu_id: u32, pt_session: u64, pt_mode: PtVidmemMode) -> bool {
        if self.active && self.token == token {
            return true;
        }
        // Set before the root page so that it can come from the pool as well.
        self.gpu_id = gpu_id;
        self.pt_session = pt_session;
        self.set_pt_mode(if pt_session != 0 { pt_mode } else { PtVidmemMode::Off });
        self.vid_pages.set(0);
        self.free_slot_head.set(0);
        self.has_pending_free.set(false);
        self.dead = false;
        self.set_golden(false);
        self.set_leaf_4k_sysmem(false);
        self.io.reset();
        let mmu_v3 = gpu_id != 0 && unsafe { pt_gpu_uses_mmu_v3(gpu_id) };
        let root_level = if mmu_v3 { PT_LEVEL_PDE4 } else { PT_LEVEL_PDE3 };
        if let Some(root) = self.alloc_page(u32::MAX, 0, root_level) {
            self.token = token;
            self.mmu_v3 = mmu_v3;
            self.is_turing_plus =
                mmu_v3 || (gpu_id != 0 && unsafe { rmapi_node::gpu_is_turing_or_later(gpu_id) });
            self.supports_512m =
                mmu_v3 || (gpu_id != 0 && unsafe { rmapi_node::gpu_is_ampere_or_later(gpu_id) });
            self.root_phys = self.pages.as_slice()[root].phys.get();
            self.gen = next_page_tree_gen();
            self.active = true;
            true
        } else {
            self.gpu_id = 0;
            self.pt_session = 0;
            self.set_pt_mode(PtVidmemMode::Off);
            false
        }
    }

    fn has_live_ptes_or_ext_maps(&self) -> bool {
        if self.ext_maps.as_slice().iter().any(|s| s.length != 0) {
            return true;
        }
        for page in self.pages.iter() {
            let mut w = 0usize;
            while w < page.live_mask.len() {
                if page.live_mask[w].get() != 0 {
                    return true;
                }
                w += 1;
            }
        }
        false
    }

    fn flush_tlb_for_destroy(&self) -> bool {
        self.flush_tlb_for_destroy_inner(true)
    }

    fn flush_tlb_for_destroy_inner(&self, reclaim_pending: bool) -> bool {
        let has_peer_vram = self.ext_maps.as_slice().iter().any(|m| {
            m.length != 0
                && m.is_video
                && m.gpu_id != 0
                && self.gpu_id != 0
                && m.gpu_id != self.gpu_id
        });
        if self.gpu_id != 0
            && self.root_phys != 0
            && !self.dead
            && !self.is_golden()
            && self.has_live_ptes_or_ext_maps()
            && (has_peer_vram
                || ((crate::gsp_bringup::uvm_destroy_tlb_flush_enabled()
                    || crate::gsp_bringup::l2_sysmem_evict_enabled())
                    && unsafe { rmapi_node::gpu_mmio_healthy(self.gpu_id) }))
        {
            if reclaim_pending {
                self.flush_tlb()
            } else {
                self.flush_tlb_without_reclaim()
            }
        } else {
            false
        }
    }

    fn destroy(&mut self) {
        self.destroy_inner(false);
    }

    fn destroy_inner(&mut self, tlb_already_flushed: bool) {
        let peer_tlb_flushed = if !tlb_already_flushed {
            self.flush_tlb_for_destroy()
        } else {
            true
        };
        let (failed, failed_count) = flush_cached_sysmem_gpus(
            self.gpu_id,
            self.ext_maps.as_slice(),
            None,
            crate::gsp_bringup::evict_reason::UVM_DESTROY,
        );
        for slot in self.ext_maps.iter_mut() {
            if slot.length != 0 {
                let m = *slot;
                slot.length = 0;
                let is_peer_vram =
                    m.is_video && m.gpu_id != 0 && self.gpu_id != 0 && m.gpu_id != self.gpu_id;
                if is_peer_vram {
                    dec_peer_ext_map_count();
                }
                if is_peer_vram && !peer_tlb_flushed {
                    unsafe {
                        rmapi_node::record_peer_vram_quarantine(self.gpu_id, m.gpu_id, m.backing, m.length);
                    }
                    continue;
                }
                let quarantine = !m.is_video
                    && m.gpu_cached
                    && (gpu_in_failed_list(&failed, failed_count, self.gpu_id)
                        || gpu_in_failed_list(&failed, failed_count, m.gpu_id));
                if !quarantine {
                    unsafe { rmapi_node::release_memory_backing(m.is_video, m.gpu_id, m.backing) };
                } else {
                    let q_gpu = if self.gpu_id != 0 { self.gpu_id } else { m.gpu_id };
                    unsafe { rmapi_node::record_l2_quarantined_token(q_gpu, m.backing) };
                }
            }
        }
        self.ext_maps.clear_and_free();
        let gpu_id = self.gpu_id;
        let session = self.pt_session;
        for page in self.pages.iter() {
            let cpu = page.cpu.get();
            if cpu.is_null() {
                // Already reclaimed, never allocated, or abandoned by a pool shutdown.
                continue;
            }
            if page.is_video.get() {
                if !page.quarantined.get() {
                    pt_pool_free(gpu_id, session, page.phys.get());
                }
            } else {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
            }
        }
        if self.io.touched_pool() {
            let flags = (u64::from(self.leaf_4k_sysmem() as u32) << 3)
                | (u64::from(self.pt_mode() as u32) << 1)
                | u64::from(self.dead as u32);
            let c = self.io.snapshot();
            unsafe {
                pt_io_emit(PT_DIAG_TREE_IO, (u64::from(gpu_id) << 32) | flags, &c, self.io.invalidates.get())
            };
        }
        let vid = self.vid_pages.get();
        if vid != 0 {
            let total = self.pages.len() as u64;
            unsafe {
                nv_rs_gsp_diag(
                    PT_DIAG_TREE_DESTROY,
                    (u64::from(gpu_id) << 32) | u64::from(self.dead as u32),
                    self.root_phys,
                    (u64::from(vid) << 32) | total.saturating_sub(u64::from(vid)),
                    u64::from(pt_pool_in_use(gpu_id, session)),
                )
            };
        }
        self.pages.clear_and_free();
        self.forget_state();
    }

    /// Gives the tree up without freeing anything it holds: its page-table pages and the
    /// backing references of its external mappings stay allocated for good, because the GPU
    /// may still walk it (its GSP-RM could not be verified stopped). Only the bookkeeping goes,
    /// so the tree's slot can be reused.
    #[cfg(not(nv_rs_edu_guest))]
    fn abandon(&mut self) {
        for slot in self.ext_maps.as_slice() {
            if slot.length != 0
                && slot.is_video
                && slot.gpu_id != 0
                && self.gpu_id != 0
                && slot.gpu_id != self.gpu_id
            {
                dec_peer_ext_map_count();
                unsafe {
                    rmapi_node::record_peer_vram_quarantine(self.gpu_id, slot.gpu_id, slot.backing, slot.length);
                }
            }
        }
        self.ext_maps.clear_and_free();
        self.pages.clear_and_free();
        self.forget_state();
    }

    /// Resets everything but `pages` and `ext_maps` to the state of [`Self::new`].
    fn forget_state(&mut self) {
        self.token = 0;
        self.owner = 0;
        self.gpu_id = 0;
        self.is_turing_plus = false;
        self.supports_512m = false;
        self.mmu_v3 = false;
        self.root_phys = 0;
        self.active = false;
        self.pt_session = 0;
        self.set_pt_mode(PtVidmemMode::Off);
        self.vid_pages.set(0);
        self.free_slot_head.set(0);
        self.has_pending_free.set(false);
        self.last_child.set([0; 6]);
        self.dead = false;
        self.set_golden(false);
        self.set_leaf_4k_sysmem(false);
        self.gen = 0;
        self.io.reset();
    }

    /// The root page lives in the VRAM pool (registered with aperture VIDMEM).
    fn root_is_video(&self) -> bool {
        self.pages.as_slice().first().is_some_and(|p| p.is_video.get())
    }

    /// Makes every earlier store to this tree's pool pages visible to the GPU (wmb + BAR1
    /// read-back). No-op for a sysmem-only tree. With `leaf_4k_sysmem` the read-back is skipped
    /// when no store reached the pool since its last one (a batch of sysmem leaf PTEs only).
    #[inline]
    fn sync_pt_writes(&self) {
        #[cfg(not(nv_rs_edu_guest))]
        let _ = self.flush_ce_pt_batch();
        if self.vid_pages.get() != 0 {
            if self.leaf_4k_sysmem() {
                pt_pool_sync_if_written(self.gpu_id, self.pt_session, &self.io);
            } else {
                pt_pool_sync(self.gpu_id, self.pt_session, &self.io);
            }
        }
    }

    /// Commits any pending batched CE VRAM 4 KiB page-table copies (`uvm_pt_ce_write=1`).
    ///
    /// - L6: verifies `batch.owner_tree == self` before submitting or linking any `PDE0`s.
    /// - N1: unconditionally calls `pt_pool_sync_if_written` before CE submit (fast counter compare
    ///   when nothing was written) so no prior posted BAR1 store can race CE DMA.
    /// - H1 fail-closed:
    ///   - `SubmitOutcome::Done`: VRAM contents are globally visible -> link new `PDE0`s.
    ///   - `SubmitOutcome::FallbackBar1`: GSP-RM confirmed channel stop + client free -> rewrite
    ///     every op over BAR1 + `pt_pool_sync`, then link new `PDE0`s.
    ///   - `SubmitOutcome::UnconfirmedQuarantine`: stop NOT confirmed (or GPU shutting down) ->
    ///     quarantine every pool page named by the batch for the rest of the session, link ZERO
    ///     `PDE0`s, reset batch, and return `false` so callers fail the operation cleanly.
    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn flush_ce_pt_batch(&self) -> bool {
        use crate::ce_pt::SubmitOutcome;
        let batch = unsafe { &mut *ptr::addr_of_mut!(CE_PT_BATCH) };
        let len = batch.len;
        if len == 0 {
            return true;
        }
        let self_ptr = self as *const Self as usize;
        if batch.owner_tree != self_ptr {
            // L6: refuse to submit or link a batch owned by a different tree.
            return false;
        }
        let gpu_id = batch.gpu_id;
        let session = batch.session;
        let mut i = 0usize;
        while i < len {
            let op = batch.ops[i];
            let src_pa = if op.staging_off == CE_PT_ZERO_SENTINEL {
                batch.zero_page_phys
            } else {
                batch.staging_phys + u64::from(op.staging_off)
            };
            batch.copy_ops[i] = nv_rs_core::uvm::pushbuffer::CePhysCopyOp {
                src_pa,
                dst_pa: op.dst_fb_phys,
                bytes: op.byte_len,
            };
            i += 1;
        }
        // N1: unconditionally drain any pending CPU WC BAR1 stores before CE DMA submit.
        pt_pool_sync_if_written(gpu_id, session, &self.io);

        let outcome =
            unsafe { crate::ce_pt::submit_and_wait(gpu_id, session, &batch.copy_ops[..len]) };
        let slice = self.pages.as_slice();
        match outcome {
            SubmitOutcome::Done => {}
            SubmitOutcome::FallbackBar1 => {
                // Confirmed stop + free: safe to rewrite every staged entry over BAR1 and sync
                // before publishing any newly allocated PDE0 slot.
                let mut j = 0usize;
                while j < len {
                    let op = batch.ops[j];
                    let qwords = (op.byte_len / 8) as usize;
                    let mut k = 0usize;
                    if op.staging_off == CE_PT_ZERO_SENTINEL {
                        while k < qwords {
                            unsafe {
                                nv_rs_uvm_pt_io_write64(op.dst_io, (k as u32) * 8, 0);
                            }
                            pt_pool_note_write();
                            k += 1;
                        }
                    } else {
                        let src_q = unsafe {
                            batch.staging_cpu.add(op.staging_off as usize) as *const u64
                        };
                        while k < qwords {
                            let v = unsafe { ptr::read_volatile(src_q.add(k)) };
                            unsafe {
                                nv_rs_uvm_pt_io_write64(op.dst_io, (k as u32) * 8, v);
                            }
                            pt_pool_note_write();
                            k += 1;
                        }
                    }
                    j += 1;
                }
                pt_pool_sync(gpu_id, session, &self.io);
            }
            SubmitOutcome::UnconfirmedQuarantine => {
                // H1 fail-closed: channel may still execute the queued batch later. Do NOT link
                // any new PDE0, and quarantine EVERY pool page named by this batch for the session.
                let mut q = 0usize;
                while q < len {
                    let op = batch.ops[q];
                    let pt_idx = op.target_pt_idx as usize;
                    if pt_idx < slice.len() {
                        let page = &slice[pt_idx];
                        page.quarantined.set(true);
                        if op.link_parent_p0 != u32::MAX {
                            // Unlinked PT_STATE_RESERVED page: release the software slot while
                            // leaking the VRAM pool page (do NOT call pt_pool_free).
                            if !page.cpu.get().is_null() && page.is_video.get() {
                                self.vid_pages.set(self.vid_pages.get().saturating_sub(1));
                            }
                            page.cpu.set(ptr::null_mut());
                            page.phys.set(0);
                            page.child_count.set(0);
                            page.mask_clear_all();
                            page.state.set(PT_STATE_REUSABLE);
                            page.parent.set(self.free_slot_head.get());
                            self.free_slot_head.set(pt_idx as u32);
                        }
                    }
                    q += 1;
                }
                batch.reset();
                return false;
            }
        }
        // Publish brand-new 4 KiB leaf pages into PDE0 strictly AFTER VRAM contents are visible.
        let mut m = 0usize;
        while m < len {
            let op = batch.ops[m];
            if op.link_parent_p0 != u32::MAX {
                let p0 = op.link_parent_p0 as usize;
                let i0 = op.link_slot_i0;
                let pt_idx = op.link_pt_idx as usize;
                let has_big_sibling = self.find_child(p0, i0, PT_LEVEL_PTE_64K).is_some();
                let (child_phys, child_is_video) =
                    self.attach_raw_pt_page_ref(pt_idx, p0, i0, PT_LEVEL_PTE_4K);
                let pde_vol = self.pt_mode().pde_is_volatile(child_is_video);
                let pde = if self.mmu_v3 {
                    mmu_v3::make_dual_pde_small_vol(child_phys, child_is_video, pde_vol)
                } else {
                    mmu_v2::make_dual_pde_small_vol(child_phys, child_is_video, pde_vol)
                };
                let parent_page = &slice[p0];
                let slot_off = u32::from(i0) * 16;
                if !has_big_sibling {
                    parent_page.mask_clear_bit(usize::from(i0));
                    parent_page.write64(slot_off, 0);
                }
                #[cfg(test)]
                crate::ce_pt::test_hooks::record_order(
                    crate::ce_pt::test_hooks::OrderEvent::Pde0Write(pde),
                );
                parent_page.write64(slot_off + 8, pde);
            }
            m += 1;
        }
        batch.reset();
        true
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn stage_ce_pt_zero_4k(
        &self,
        pt_idx: usize,
        pt_page: &PtPage,
        start_slot: usize,
        count: usize,
    ) -> bool {
        if !nv_rs_core::gpu::ce_pt_channel::should_use_ce_pt(count)
            || !pt_page.is_video.get()
            || self.pt_session == 0
            || self.dead
            || self.leaf_4k_sysmem()
        {
            return false;
        }
        let self_ptr = self as *const Self as usize;
        let batch = unsafe { &mut *ptr::addr_of_mut!(CE_PT_BATCH) };
        if batch.len != 0 && batch.owner_tree != self_ptr {
            // L6: never flush or mix with another tree's batch.
            return false;
        }
        if batch.len >= nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS
            || (batch.len != 0 && (batch.gpu_id != self.gpu_id || batch.session != self.pt_session))
        {
            if !self.flush_ce_pt_batch() {
                return false;
            }
        }
        let Some((stg_cpu, stg_phys, zero_phys)) =
            (unsafe { crate::ce_pt::staging_buffer(self.gpu_id, self.pt_session) })
        else {
            return false;
        };
        if batch.len == 0 {
            batch.owner_tree = self_ptr;
            batch.gpu_id = self.gpu_id;
            batch.session = self.pt_session;
            batch.staging_cpu = stg_cpu;
            batch.staging_phys = stg_phys;
            batch.zero_page_phys = zero_phys;
        }
        let byte_off = (start_slot as u64) * 8;
        let dst_io = unsafe { pt_page.cpu.get().cast::<u8>().add(byte_off as usize).cast::<c_void>() };
        let idx = batch.len;
        batch.ops[idx] = CePtPendingOp {
            dst_fb_phys: pt_page.phys.get() + byte_off,
            dst_io,
            staging_off: CE_PT_ZERO_SENTINEL,
            byte_len: (count as u32) * 8,
            link_parent_p0: u32::MAX,
            link_slot_i0: 0,
            link_pt_idx: 0,
            target_pt_idx: pt_idx as u32,
        };
        batch.len = idx + 1;
        true
    }

    /// Frees every PT/PDE0 page that `unmap_range` unlinked from its parent PDE.
    /// MUST ONLY be called strictly AFTER `sync_pt_writes()` + GPU TLB invalidation so the
    /// hardware MMU can never walk a freed or recycled page-table page.
    #[inline(never)]
    fn reclaim_pending_pages(&self) {
        if !self.has_pending_free.get() {
            return;
        }
        let slice = self.pages.as_slice();
        let mut idx = 1usize;
        while idx < slice.len() {
            let page = &slice[idx];
            if page.state.get() == PT_STATE_PENDING_FREE {
                let cpu = page.cpu.get();
                let phys = page.phys.get();
                let is_video = page.is_video.get();
                page.cpu.set(ptr::null_mut());
                page.phys.set(0);
                page.child_count.set(0);
                page.mask_clear_all();
                page.state.set(PT_STATE_REUSABLE);
                page.parent.set(self.free_slot_head.get());
                self.free_slot_head.set(idx as u32);
                if !cpu.is_null() {
                    if is_video {
                        if !page.quarantined.get() {
                            pt_pool_free(self.gpu_id, self.pt_session, phys);
                        }
                        self.vid_pages.set(self.vid_pages.get().saturating_sub(1));
                    } else {
                        unsafe { nv_rs_uvm_free_pt_page(cpu) };
                    }
                }
            }
            idx += 1;
        }
        self.has_pending_free.set(false);
    }

    /// Invalidates the GPU TLBs for this tree's PDB and aperture (`VID_MEM` when the root
    /// lives in the VRAM pool, `SYS_MEM` otherwise) after draining any pending WC BAR1 writes,
    /// without reclaiming any pending-free PT/PDE0 pages yet.
    fn flush_tlb_without_reclaim(&self) -> bool {
        self.sync_pt_writes();
        self.io.invalidates.set(self.io.invalidates.get().wrapping_add(1));
        unsafe {
            rmapi_node::flush_gpu_tlb_aperture(self.gpu_id, self.root_phys, self.root_is_video())
        }
    }

    /// Invalidates the GPU TLBs for this tree and then reclaims any PT/PDE0 pages unlinked
    /// since the previous flush.
    fn flush_tlb(&self) -> bool {
        let flushed = self.flush_tlb_without_reclaim();
        if flushed && self.has_pending_free.get() {
            self.reclaim_pending_pages();
        }
        flushed
    }

    /// Unlinks `child` from `parent` in software bookkeeping and marks it `PT_STATE_PENDING_FREE`
    /// so the physical page stays valid until `flush_tlb()` completes TLB invalidation.
    #[inline]
    fn mark_pending_free(&self, parent: usize, child: usize, level: u8) {
        let slice = self.pages.as_slice();
        let child_page = &slice[child];
        if child_page.state.get() != PT_STATE_LIVE {
            return;
        }
        child_page.state.set(PT_STATE_PENDING_FREE);
        child_page.parent.set(u32::MAX);
        slice[parent]
            .child_count
            .set(slice[parent].child_count.get().saturating_sub(1));
        let hs = Self::hint_slot(level);
        let mut last = self.last_child.get();
        if last[hs] as usize == child {
            last[hs] = 0;
            self.last_child.set(last);
        }
        self.has_pending_free.set(true);
    }

    /// If `PDE0` page `p0` has no live 2 MiB leaf PTEs and no live 4K/64K child tables,
    /// clears `PDE1[i1]` and schedules `p0` for post-TLB-flush reclamation so the 512 MiB
    /// VA slot is unpoisoned for future 512 MiB HUGE pages.
    #[inline]
    fn try_unlink_empty_pde0(&self, p1: usize, i1: u16, p0: usize) {
        let slice = self.pages.as_slice();
        let p0_page = &slice[p0];
        if p0_page.state.get() == PT_STATE_LIVE
            && p0_page.child_count.get() == 0
            && p0_page.mask_is_empty()
        {
            slice[p1].write64(u32::from(i1) * 8, 0);
            self.mark_pending_free(p1, p0, PT_LEVEL_PDE0);
        }
    }

    fn find_child(&self, parent: usize, slot: u16, target_level: u8) -> Option<usize> {
        let slice = self.pages.as_slice();
        let is_child = |i: usize| {
            i > 0
                && i < slice.len()
                && slice[i].state.get() == PT_STATE_LIVE
                && slice[i].parent.get() == parent as u32
                && slice[i].slot.get() == slot
                && slice[i].level.get() == target_level
        };
        let hs = Self::hint_slot(target_level);
        let mut last = self.last_child.get();
        let hint = last[hs] as usize;
        // Sequential VAs: the same child again, or the one allocated right after it.
        let found = if is_child(hint) {
            Some(hint)
        } else if is_child(hint + 1) {
            Some(hint + 1)
        } else {
            (1..slice.len()).find(|&i| is_child(i))
        };
        if let Some(i) = found {
            last[hs] = i as u32;
            self.last_child.set(last);
        }
        found
    }

    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot, level) {
            return Some(i);
        }
        // Check sibling half of dual PDE0 BEFORE allocating `child` so we never clobber a live
        // BIG (64K) or SMALL (4K) subtable in the same 2 MiB slot.
        let has_big_sibling = level == PT_LEVEL_PTE_4K
            && self.find_child(parent, slot, PT_LEVEL_PTE_64K).is_some();
        let has_small_sibling = level == PT_LEVEL_PTE_64K
            && self.find_child(parent, slot, PT_LEVEL_PTE_4K).is_some();

        let child = self.alloc_page(parent as u32, slot, level)?;
        let mut last = self.last_child.get();
        last[Self::hint_slot(level)] = child as u32;
        self.last_child.set(last);

        let slice = self.pages.as_slice();
        // Each PDE names its own child's aperture (a tree may mix pool and sysmem pages).
        // Mode 1 sets VOL=1 on vidmem PDEs (stock UVM single_pde_volta / big_half_pde_volta /
        // small_half_pde_volta); mode 2 sets VOL=0 (GPU L2-cached, stock RM gmmu_walk.c:759).
        // Sysmem children always keep VOL=1.
        let child_phys = slice[child].phys.get();
        let child_is_video = slice[child].is_video.get();
        let parent_page = &slice[parent];
        let pde_vol = self.pt_mode().pde_is_volatile(child_is_video);
        if level == PT_LEVEL_PTE_4K {
            // PDE0 upper 64 bits point to the 4K PTE table. Clear low 64 bits ONLY when no
            // live 64K BIG subtable occupies this 2 MiB slot (in case a 2M PTE lived here).
            let pde = if self.mmu_v3 {
                mmu_v3::make_dual_pde_small_vol(child_phys, child_is_video, pde_vol)
            } else {
                mmu_v2::make_dual_pde_small_vol(child_phys, child_is_video, pde_vol)
            };
            let slot_off = u32::from(slot) * 16;
            if !has_big_sibling {
                parent_page.mask_clear_bit(usize::from(slot));
                parent_page.write64(slot_off, 0);
            }
            parent_page.write64(slot_off + 8, pde);
        } else if level == PT_LEVEL_PTE_64K {
            // PDE0 lower 64 bits point to the 256-byte-aligned 64K BIG PTE table (IS_PTE=0).
            // Clear upper 64 bits ONLY when no live 4K SMALL subtable occupies this 2 MiB slot.
            let pde = if self.mmu_v3 {
                mmu_v3::make_dual_pde_big_vol(child_phys, child_is_video, pde_vol)
            } else {
                mmu_v2::make_dual_pde_big_vol(child_phys, child_is_video, pde_vol)
            };
            let slot_off = u32::from(slot) * 16;
            parent_page.mask_clear_bit(usize::from(slot));
            if !has_small_sibling {
                parent_page.write64(slot_off + 8, 0);
            }
            parent_page.write64(slot_off, pde);
        } else {
            if level == PT_LEVEL_PDE0 {
                parent_page.mask_clear_bit(usize::from(slot));
            }
            let pde = if self.mmu_v3 {
                mmu_v3::make_single_pde_vol(child_phys, child_is_video, pde_vol)
            } else {
                mmu_v2::make_single_pde_vol(child_phys, child_is_video, pde_vol)
            };
            parent_page.write64(u32::from(slot) * 8, pde);
        }
        Some(child)
    }

    /// Writes a 512 MiB HUGE leaf PTE directly into `PDE1` (depth 2, 8-byte slot with
    /// `IS_PTE=1`), matching Ampere GA100 `uvm_ampere_mmu.c:39-53` and `kern_gmmu_fmt_ga10x.c:55`.
    fn write_pte_512m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active || self.dead {
            return HugeMapResult::NoMemory;
        }
        if !self.supports_512m {
            return HugeMapResult::HasSubtable;
        }
        let (i4, i3, i2, i1, _, _) = self.va_indices(va);
        let Some(p3) = self.find_or_alloc_pde3(i4) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, PT_LEVEL_PDE2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, PT_LEVEL_PDE1) else {
            return HugeMapResult::NoMemory;
        };
        if self.find_child(p1, i1, PT_LEVEL_PDE0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        let p1_page = &self.pages.as_slice()[p1];
        p1_page.write64(u32::from(i1) * 8, pte);
        p1_page.mask_set_bit(usize::from(i1));
        HugeMapResult::Mapped
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PTE=1, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active || self.dead {
            return HugeMapResult::NoMemory;
        }
        let (i4, i3, i2, i1, i0, _) = self.va_indices(va);
        let Some(p3) = self.find_or_alloc_pde3(i4) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, PT_LEVEL_PDE2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, PT_LEVEL_PDE1) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, PT_LEVEL_PDE0) else {
            return HugeMapResult::NoMemory;
        };
        if self.find_child(p0, i0, PT_LEVEL_PTE_4K).is_some()
            || self.find_child(p0, i0, PT_LEVEL_PTE_64K).is_some()
        {
            return HugeMapResult::HasSubtable;
        }
        let slot_off = u32::from(i0) * 16;
        let p0_page = &self.pages.as_slice()[p0];
        if p0_page.mask_has_bit(usize::from(i0)) && p0_page.read64(slot_off) == pte {
            return HugeMapResult::Mapped;
        }
        p0_page.write64(slot_off, pte);
        p0_page.write64(slot_off + 8, 0);
        p0_page.mask_set_bit(usize::from(i0));
        HugeMapResult::Mapped
    }

    /// Writes `ptes.len()` contiguous 64 KiB BIG PTEs into `PDE0[i0]`'s BIG subtable
    /// (`PTE_64K`, 32 entries). All entries must lie within the same 2 MiB slot.
    ///
    /// Safe under mixed 4K/64K coexistence: if a 4 KiB SMALL subtable already lives in this
    /// 2 MiB slot and holds any live 4 KiB PTE overlapping `[start_big .. start_big + ptes.len())`,
    /// returns `HugeMapResult::HasSubtable` so the caller falls back cleanly to 4 KiB PTEs.
    /// Non-overlapping 64 KiB chunks coexist safely because unmapped `PTE_64K` entries are `0`
    /// (`VALID=0, VOL=0, PRIV=0`), causing the GA100 MMU to fall through to `PTE_4K`.
    fn write_pte_64k_batch(&mut self, va: u64, ptes: &[u64]) -> HugeMapResult {
        if !self.active || self.dead {
            return HugeMapResult::NoMemory;
        }
        if ptes.is_empty() {
            return HugeMapResult::Mapped;
        }
        let (i4, i3, i2, i1, i0, _) = self.va_indices(va);
        let start_big = usize::from(mmu_v2::va_index_64k(va));
        if start_big + ptes.len() > mmu_v2::PTE_64K_ENTRIES {
            return HugeMapResult::HasSubtable;
        }
        let Some(p3) = self.find_or_alloc_pde3(i4) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, PT_LEVEL_PDE2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, PT_LEVEL_PDE1) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, PT_LEVEL_PDE0) else {
            return HugeMapResult::NoMemory;
        };
        // Check for any live 4 KiB PTE overlapping the target 64 KiB chunks.
        if let Some(small_pt) = self.find_child(p0, i0, PT_LEVEL_PTE_4K) {
            let start_4k = start_big * mmu_v2::PTE_4K_PER_64K;
            let count_4k = ptes.len() * mmu_v2::PTE_4K_PER_64K;
            if self.pages.as_slice()[small_pt].mask_any_in_range(start_4k, count_4k) {
                return HugeMapResult::HasSubtable;
            }
        }
        let Some(big_pt) = self.find_or_alloc_child(p0, i0, PT_LEVEL_PTE_64K) else {
            return HugeMapResult::NoMemory;
        };
        let big_page = &self.pages.as_slice()[big_pt];
        let cpu = big_page.cpu.get();
        if cpu.is_null() {
            return HugeMapResult::NoMemory;
        }
        if big_page.is_video.get() {
            pool_write_run(cpu, start_big, ptes);
        } else {
            let pt_cpu = cpu as *mut u64;
            let mut i = 0usize;
            while i < ptes.len() {
                unsafe { ptr::write_volatile(pt_cpu.add(start_big + i), ptes[i]) };
                i += 1;
            }
        }
        big_page.mask_set_range(start_big, ptes.len());
        HugeMapResult::Mapped
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        let one = [pte];
        self.write_pte_4k_batch(va, &one)
    }

    /// Walks `PDE3 -> PDE2 -> PDE1 -> PDE0 -> PT` once for the 2 MiB leaf PT covering
    /// `va`, then writes `ptes.len()` contiguous 4 KiB PTEs into either sysmem (tight
    /// `ptr::write_volatile` loop) or VRAM-pooled WC BAR1 (one `pool_write_run` call, no call
    /// or bookkeeping between the BAR1 stores).
    /// All entries must lie within the same 2 MiB leaf table.
    fn write_pte_4k_batch(&mut self, va: u64, ptes: &[u64]) -> bool {
        self.write_pte_4k_batch_inner(va, ptes, false)
    }

    #[inline(never)]
    fn write_pte_4k_batch_inner(&mut self, va: u64, ptes: &[u64], defer_flush: bool) -> bool {
        if !self.active || self.dead {
            return false;
        }
        if ptes.is_empty() {
            return true;
        }
        let (i4, i3, i2, i1, i0, ip) = self.va_indices(va);
        let start_slot = usize::from(ip);
        if start_slot + ptes.len() > 512 {
            return false;
        }
        let Some(p3) = self.find_or_alloc_pde3(i4) else {
            return false;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, PT_LEVEL_PDE2) else {
            return false;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, PT_LEVEL_PDE1) else {
            return false;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, PT_LEVEL_PDE0) else {
            return false;
        };
        // If a 2 MiB HUGE leaf currently occupies PDE0[i0], split it via break-before-make
        // with unmap_count=0 so every untouched 4 KiB page survives and TLBs never hold both sizes.
        if self.pages.as_slice()[p0].mask_has_bit(usize::from(i0)) {
            if self.mmu_v3 {
                // MMU V3 uses 6-level PCF PDE/PTE encodings; never invoke the MMU V2 splitter.
                return false;
            }
            let Some(pt_raw) = self.alloc_raw_pt_page() else {
                return false;
            };
            if !mmu_v2::split_2m_leaf_break_before_make(self, p0, i0, 0, 0, pt_raw) {
                self.free_raw_pt_page(pt_raw);
                return false;
            }
        }
        // If a 64 KiB BIG subtable shares this 2 MiB slot and any overlapping 64 KiB PTE was
        // somehow live, clear it to 0 so the MMU falls through to the new 4 KiB PTEs.
        if let Some(big_pt) = self.find_child(p0, i0, PT_LEVEL_PTE_64K) {
            let first_big = start_slot >> 4;
            let last_big = (start_slot + ptes.len() - 1) >> 4;
            let big_count = last_big - first_big + 1;
            let slice = self.pages.as_slice();
            let big_page = &slice[big_pt];
            if big_page.mask_any_in_range(first_big, big_count) {
                let mut b = first_big;
                while b <= last_big {
                    if big_page.mask_has_bit(b) {
                        big_page.write64((b as u32) * 8, 0);
                    }
                    b += 1;
                }
                big_page.mask_clear_range(first_big, big_count);
                if big_page.mask_is_empty() {
                    slice[p0].write64(u32::from(i0) * 16, 0);
                    self.mark_pending_free(p0, big_pt, PT_LEVEL_PTE_64K);
                }
            }
        }
        #[cfg(not(nv_rs_edu_guest))]
        if nv_rs_core::gpu::ce_pt_channel::should_use_ce_pt(ptes.len())
            && self.pt_session != 0
            && !self.dead
            && !self.leaf_4k_sysmem()
            && crate::ce_pt::is_ready(self.gpu_id, self.pt_session)
        {
            match self.try_stage_ce_pt_write_4k(p0, i0, start_slot, ptes) {
                StageCeResult::Staged => {
                    if !defer_flush && !self.flush_ce_pt_batch() {
                        return false;
                    }
                    return true;
                }
                StageCeResult::FailedQuarantined => return false,
                StageCeResult::UseBar1 => {}
            }
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = defer_flush;
        #[cfg(not(nv_rs_edu_guest))]
        {
            let self_ptr = self as *const Self as usize;
            let batch = unsafe { &*ptr::addr_of!(CE_PT_BATCH) };
            if batch.owner_tree == self_ptr && batch.has_unlinked_slot(p0 as u32, i0) {
                if !self.flush_ce_pt_batch() {
                    return false;
                }
            }
        }
        let Some(pt) = self.find_or_alloc_child(p0, i0, PT_LEVEL_PTE_4K) else {
            return false;
        };
        let pt_page = &self.pages.as_slice()[pt];
        let cpu = pt_page.cpu.get();
        if cpu.is_null() {
            return false;
        }
        if pt_page.is_video.get() {
            pool_write_run(cpu, start_slot, ptes);
        } else {
            let pt_cpu = cpu as *mut u64;
            let mut i = 0usize;
            while i < ptes.len() {
                unsafe { ptr::write_volatile(pt_cpu.add(start_slot + i), ptes[i]) };
                i += 1;
            }
        }
        pt_page.mask_set_range(start_slot, ptes.len());
        true
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn try_stage_ce_pt_write_4k(
        &mut self,
        p0: usize,
        i0: u16,
        start_slot: usize,
        ptes: &[u64],
    ) -> StageCeResult {
        let self_ptr = self as *const Self as usize;
        let batch = unsafe { &mut *ptr::addr_of_mut!(CE_PT_BATCH) };
        if batch.len != 0 && batch.owner_tree != self_ptr {
            // L6: never flush or mix with another tree's batch.
            return StageCeResult::UseBar1;
        }
        if batch.has_unlinked_slot(p0 as u32, i0) {
            if !self.flush_ce_pt_batch() {
                return StageCeResult::FailedQuarantined;
            }
        }
        let existing_pt = self.find_child(p0, i0, PT_LEVEL_PTE_4K);
        if let Some(pt) = existing_pt {
            let pt_page = &self.pages.as_slice()[pt];
            if !pt_page.is_video.get() || pt_page.cpu.get().is_null() {
                return StageCeResult::UseBar1;
            }
        }
        let need_bytes = if existing_pt.is_some() {
            ptes.len() * 8
        } else {
            4096usize
        };
        if batch.len >= nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS
            || batch.staging_used + need_bytes > nv_rs_core::gpu::ce_pt_channel::CE_PT_STAGING_BYTES
            || (batch.len != 0 && (batch.gpu_id != self.gpu_id || batch.session != self.pt_session))
        {
            if !self.flush_ce_pt_batch() {
                return StageCeResult::FailedQuarantined;
            }
        }
        let Some((stg_cpu, stg_phys, zero_phys)) =
            (unsafe { crate::ce_pt::staging_buffer(self.gpu_id, self.pt_session) })
        else {
            return StageCeResult::UseBar1;
        };
        if batch.len == 0 {
            batch.owner_tree = self_ptr;
            batch.gpu_id = self.gpu_id;
            batch.session = self.pt_session;
            batch.staging_cpu = stg_cpu;
            batch.staging_phys = stg_phys;
            batch.zero_page_phys = zero_phys;
        }
        let stg_off = batch.staging_used;
        let stg_q = unsafe { stg_cpu.add(stg_off) as *mut u64 };
        if let Some(pt) = existing_pt {
            let pt_page = &self.pages.as_slice()[pt];
            let mut k = 0usize;
            while k < ptes.len() {
                unsafe { ptr::write_volatile(stg_q.add(k), ptes[k]) };
                k += 1;
            }
            let byte_off = (start_slot as u64) * 8;
            let dst_io =
                unsafe { pt_page.cpu.get().cast::<u8>().add(byte_off as usize).cast::<c_void>() };
            let idx = batch.len;
            batch.ops[idx] = CePtPendingOp {
                dst_fb_phys: pt_page.phys.get() + byte_off,
                dst_io,
                staging_off: stg_off as u32,
                byte_len: need_bytes as u32,
                link_parent_p0: u32::MAX,
                link_slot_i0: 0,
                link_pt_idx: 0,
                target_pt_idx: pt as u32,
            };
            batch.len = idx + 1;
            batch.staging_used = stg_off + need_bytes;
            pt_page.mask_set_range(start_slot, ptes.len());
            StageCeResult::Staged
        } else {
            let Some(pt_raw) = self.alloc_raw_vid_pt_page_unzeroed() else {
                return StageCeResult::UseBar1;
            };
            let end_slot = start_slot + ptes.len();
            let mut k = 0usize;
            while k < start_slot {
                unsafe { ptr::write_volatile(stg_q.add(k), 0) };
                k += 1;
            }
            let mut j = 0usize;
            while j < ptes.len() {
                unsafe { ptr::write_volatile(stg_q.add(start_slot + j), ptes[j]) };
                j += 1;
            }
            let mut tail = end_slot;
            while tail < 512 {
                unsafe { ptr::write_volatile(stg_q.add(tail), 0) };
                tail += 1;
            }
            let pt_page = &self.pages.as_slice()[pt_raw];
            pt_page.mask_set_range(start_slot, ptes.len());
            let idx = batch.len;
            batch.ops[idx] = CePtPendingOp {
                dst_fb_phys: pt_page.phys.get(),
                dst_io: pt_page.cpu.get(),
                staging_off: stg_off as u32,
                byte_len: 4096,
                link_parent_p0: p0 as u32,
                link_slot_i0: i0,
                link_pt_idx: pt_raw as u32,
                target_pt_idx: pt_raw as u32,
            };
            batch.len = idx + 1;
            batch.staging_used = stg_off + 4096;
            StageCeResult::Staged
        }
    }

    /// Maps a contiguous physical range `[base_phys, base_phys + length)` at `base_va` using
    /// the largest supported MMU V2 page size at each step:
    /// `512 MiB (PDE1 leaf, local Ampere+ VIDMEM) -> 2 MiB (PDE0 leaf) -> 64 KiB (PDE0_BIG) -> 4 KiB batch`.
    /// On OOM, rolls back all partially installed PTEs in `[base_va, base_va + cur)`.
    #[inline(never)]
    /// Returns `true` if any live leaf PTE (`512M`, `2M`, `64K`, or `4K`) already exists in
    /// `[base_va, base_va + length)` in this MMU V2 (GA100) tree (R10 overlap guard).
    #[cfg(test)]
    fn has_live_pte_in_range_mmu_v3(&self, base: u64, length: u64) -> bool {
        if !self.active || self.dead || !self.mmu_v3 || length == 0 {
            return false;
        }
        let slice = self.pages.as_slice();
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            let rem = length - cur;
            let (i4, i3, i2, i1, i0, ip4k) = self.va_indices(va);
            let Some(p3) = self.find_pde3(i4) else {
                let step = (1u64 << 56) - (va & ((1u64 << 56) - 1));
                cur += rem.min(step);
                continue;
            };
            let Some(p2) = self.find_child(p3, i3, PT_LEVEL_PDE2) else {
                let step = (1u64 << 47) - (va & ((1u64 << 47) - 1));
                cur += rem.min(step);
                continue;
            };
            let Some(p1) = self.find_child(p2, i2, PT_LEVEL_PDE1) else {
                let step = (1u64 << 38) - (va & ((1u64 << 38) - 1));
                cur += rem.min(step);
                continue;
            };
            if slice[p1].mask_has_bit(usize::from(i1)) {
                return true;
            }
            let Some(p0) = self.find_child(p1, i1, PT_LEVEL_PDE0) else {
                let step = PAGE_512M - (va & (PAGE_512M - 1));
                cur += rem.min(step);
                continue;
            };
            let start_slot = usize::from(ip4k);
            let slots_in_leaf = 512 - start_slot;
            let rem_pages = (rem / PAGE_4K) as usize;
            let chunk_pages = rem_pages.min(slots_in_leaf);
            if chunk_pages == 0 {
                break;
            }
            if slice[p0].mask_has_bit(usize::from(i0)) {
                return true;
            }
            if let Some(big_pt) = self.find_child(p0, i0, PT_LEVEL_PTE_64K) {
                let first_big = start_slot >> 4;
                let last_big = (start_slot + chunk_pages - 1) >> 4;
                if slice[big_pt].mask_any_in_range(first_big, last_big - first_big + 1) {
                    return true;
                }
            }
            if let Some(pt) = self.find_child(p0, i0, PT_LEVEL_PTE_4K) {
                if slice[pt].mask_any_in_range(start_slot, chunk_pages) {
                    return true;
                }
            }
            cur += (chunk_pages as u64) * PAGE_4K;
        }
        false
    }

    fn has_live_pte_in_range_mmu_v2(&self, base_va: u64, length: u64) -> bool {
        if !self.active || self.dead || self.mmu_v3 || length == 0 {
            return false;
        }
        let Some(end_va) = base_va.checked_add(length) else {
            return true;
        };
        let mut va = base_va;
        while va < end_va {
            let (i3, i2, i1, i0, ip4) = mmu_v2::va_indices_4k(va);
            let Some(p2) = self.find_child(0, i3, PT_LEVEL_PDE2) else {
                let next = (va & !((1u64 << 38) - 1)).saturating_add(1u64 << 38);
                va = next.max(va + PAGE_4K);
                continue;
            };
            let Some(p1) = self.find_child(p2, i2, PT_LEVEL_PDE1) else {
                let next = (va & !((1u64 << 29) - 1)).saturating_add(1u64 << 29);
                va = next.max(va + PAGE_4K);
                continue;
            };
            let pde1_val = self.pages.as_slice()[p1].read64(u32::from(i1) * 8);
            if (pde1_val & mmu_v2::PTE_VALID_TRUE) != 0 {
                return true;
            }
            let Some(p0) = self.find_child(p1, i1, PT_LEVEL_PDE0) else {
                let next = (va & !(PAGE_512M - 1)).saturating_add(PAGE_512M);
                va = next.max(va + PAGE_4K);
                continue;
            };
            let pde0_lo = self.pages.as_slice()[p0].read64(u32::from(i0) * 16);
            if (pde0_lo & mmu_v2::PTE_VALID_TRUE) != 0 {
                return true;
            }
            let pt64 = self.find_child(p0, i0, PT_LEVEL_PTE_64K);
            let pt4 = self.find_child(p0, i0, PT_LEVEL_PTE_4K);
            if pt64.is_none() && pt4.is_none() {
                let next = (va & !(PAGE_2M - 1)).saturating_add(PAGE_2M);
                va = next.max(va + PAGE_4K);
                continue;
            }
            if let Some(p64) = pt64 {
                let idx64 = mmu_v2::va_index_64k(va);
                if (self.pages.as_slice()[p64].read64(u32::from(idx64) * 8) & mmu_v2::PTE_VALID_TRUE) != 0 {
                    return true;
                }
            }
            if let Some(p4) = pt4 {
                if (self.pages.as_slice()[p4].read64(u32::from(ip4) * 8) & mmu_v2::PTE_VALID_TRUE) != 0 {
                    return true;
                }
                va = va.saturating_add(PAGE_4K);
            } else {
                let next = (va & !(PAGE_64K - 1)).saturating_add(PAGE_64K);
                va = next.max(va + PAGE_4K);
            }
        }
        false
    }

    fn map_contig_range(
        &mut self,
        base_va: u64,
        base_phys: u64,
        length: u64,
        is_video: bool,
        peer_mode: PeerPteMode,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        if !self.active || self.dead {
            return false;
        }
        let batch_buf = unsafe { &mut *ptr::addr_of_mut!(UVM_PHYS_BATCH_BUF) };
        let mut cur = 0u64;
        while cur < length {
            let va = base_va + cur;
            let phys = base_phys + cur;
            let rem = length - cur;

            // 1) 512 MiB HUGE leaf PTE in PDE1 (local Ampere+ VIDMEM or GA100 MMU V2 Bar1P2p)
            let allow_512m = match peer_mode {
                PeerPteMode::Local => self.supports_512m,
                PeerPteMode::Bar1P2pV2 => !self.mmu_v3 && self.supports_512m,
                PeerPteMode::Bar1P2pV3(_) => self.mmu_v3 && self.supports_512m,
                PeerPteMode::Mailbox(_) => false,
            };
            if is_video
                && allow_512m
                && (va & (PAGE_512M - 1)) == 0
                && (phys & (PAGE_512M - 1)) == 0
                && rem >= PAGE_512M
            {
                let pte = match peer_mode {
                    PeerPteMode::Local => self.encode_pte_512m(phys, true, prot, cached, kind),
                    PeerPteMode::Bar1P2pV2 => mmu_v2::make_pte_bar1_p2p_512m_kind(phys, prot, kind),
                    PeerPteMode::Bar1P2pV3(ap) => {
                        mmu_v3::make_pte_bar1_p2p_512m_kind(phys, ap, prot, kind)
                    }
                    PeerPteMode::Mailbox(_) => unreachable!(),
                };
                match self.write_pte_512m(va, pte) {
                    HugeMapResult::Mapped => {
                        cur += PAGE_512M;
                        continue;
                    }
                    HugeMapResult::NoMemory => {
                        #[cfg(not(nv_rs_edu_guest))]
                        let _ = self.flush_ce_pt_batch();
                        if cur > 0 {
                            self.unmap_range(base_va, cur);
                        }
                        return false;
                    }
                    HugeMapResult::HasSubtable => {}
                }
            }

            // 2) 2 MiB HUGE leaf PTE in PDE0
            if is_video
                && (va & (PAGE_2M - 1)) == 0
                && (phys & (PAGE_2M - 1)) == 0
                && rem >= PAGE_2M
            {
                let pte = match peer_mode {
                    PeerPteMode::Local => self.encode_pte_2m(phys, true, prot, cached, kind),
                    PeerPteMode::Mailbox(peer_id) => {
                        self.encode_pte_peer_2m(phys, peer_id, prot, cached, kind)
                    }
                    PeerPteMode::Bar1P2pV2 => mmu_v2::make_pte_bar1_p2p_2m_kind(phys, prot, kind),
                    PeerPteMode::Bar1P2pV3(ap) => {
                        mmu_v3::make_pte_bar1_p2p_2m_kind(phys, ap, prot, kind)
                    }
                };
                match self.write_pte_2m(va, pte) {
                    HugeMapResult::Mapped => {
                        cur += PAGE_2M;
                        continue;
                    }
                    HugeMapResult::NoMemory => {
                        #[cfg(not(nv_rs_edu_guest))]
                        let _ = self.flush_ce_pt_batch();
                        if cur > 0 {
                            self.unmap_range(base_va, cur);
                        }
                        return false;
                    }
                    HugeMapResult::HasSubtable => {}
                }
            }

            // 3) 64 KiB BIG PTEs via PDE0 BIG half (batched up to next 2 MiB boundary)
            if is_video
                && (va & (PAGE_64K - 1)) == 0
                && (phys & (PAGE_64K - 1)) == 0
                && rem >= PAGE_64K
            {
                let slot_big = usize::from(mmu_v2::va_index_64k(va));
                let max_big = mmu_v2::PTE_64K_ENTRIES - slot_big;
                let rem_64k = (rem / PAGE_64K) as usize;
                let chunk_64k = rem_64k.min(max_big);
                let mut i = 0usize;
                match peer_mode {
                    PeerPteMode::Mailbox(peer_id) => {
                        while i < chunk_64k {
                            let p = phys + (i as u64) * PAGE_64K;
                            batch_buf[i] =
                                self.encode_pte_peer_64k(p, peer_id, prot, cached, kind);
                            i += 1;
                        }
                    }
                    PeerPteMode::Bar1P2pV2 => {
                        while i < chunk_64k {
                            let p = phys + (i as u64) * PAGE_64K;
                            batch_buf[i] = mmu_v2::make_pte_bar1_p2p_64k_kind(p, prot, kind);
                            i += 1;
                        }
                    }
                    PeerPteMode::Bar1P2pV3(ap) => {
                        while i < chunk_64k {
                            let p = phys + (i as u64) * PAGE_64K;
                            batch_buf[i] = mmu_v3::make_pte_bar1_p2p_64k_kind(p, ap, prot, kind);
                            i += 1;
                        }
                    }
                    PeerPteMode::Local => {
                        while i < chunk_64k {
                            let p = phys + (i as u64) * PAGE_64K;
                            batch_buf[i] = self.encode_pte_64k(p, true, prot, cached, kind);
                            i += 1;
                        }
                    }
                }
                match self.write_pte_64k_batch(va, &batch_buf[..chunk_64k]) {
                    HugeMapResult::Mapped => {
                        cur += (chunk_64k as u64) * PAGE_64K;
                        continue;
                    }
                    HugeMapResult::NoMemory => {
                        #[cfg(not(nv_rs_edu_guest))]
                        let _ = self.flush_ce_pt_batch();
                        if cur > 0 {
                            self.unmap_range(base_va, cur);
                        }
                        return false;
                    }
                    HugeMapResult::HasSubtable => {}
                }
            }

            // 4) 4 KiB SMALL PTE batch fallback (stop at next 64 KiB boundary if head is
            //    4K-unaligned or a single 64K chunk had a 4K conflict so the remainder upgrades)
            let slot_in_leaf = ((va & (PAGE_2M - 1)) / PAGE_4K) as usize;
            let max_in_leaf = 512 - slot_in_leaf;
            let rem_pages = ((rem) / PAGE_4K) as usize;
            if rem_pages == 0 {
                break;
            }
            let mut chunk_pages = rem_pages.min(max_in_leaf);
            if is_video && ((va ^ phys) & (PAGE_64K - 1)) == 0 {
                let to_next_64k = 16 - (slot_in_leaf & 15);
                if chunk_pages > to_next_64k {
                    chunk_pages = to_next_64k;
                }
            }
            let mut i = 0usize;
            match peer_mode {
                PeerPteMode::Mailbox(peer_id) => {
                    while i < chunk_pages {
                        let p = phys + (i as u64) * PAGE_4K;
                        batch_buf[i] = self.encode_pte_peer_4k(p, peer_id, prot, cached, kind);
                        i += 1;
                    }
                }
                PeerPteMode::Bar1P2pV2 => {
                    while i < chunk_pages {
                        let p = phys + (i as u64) * PAGE_4K;
                        batch_buf[i] = mmu_v2::make_pte_bar1_p2p_4k_kind(p, prot, kind);
                        i += 1;
                    }
                }
                PeerPteMode::Bar1P2pV3(ap) => {
                    while i < chunk_pages {
                        let p = phys + (i as u64) * PAGE_4K;
                        batch_buf[i] = mmu_v3::make_pte_bar1_p2p_4k_kind(p, ap, prot, kind);
                        i += 1;
                    }
                }
                PeerPteMode::Local => {
                    while i < chunk_pages {
                        let p = phys + (i as u64) * PAGE_4K;
                        batch_buf[i] = self.encode_pte_4k(p, is_video, prot, cached, kind);
                        i += 1;
                    }
                }
            }
            if !self.write_pte_4k_batch_inner(va, &batch_buf[..chunk_pages], true) {
                #[cfg(not(nv_rs_edu_guest))]
                let _ = self.flush_ce_pt_batch();
                if cur > 0 {
                    self.unmap_range(base_va, cur);
                }
                return false;
            }
            cur += (chunk_pages as u64) * PAGE_4K;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if !self.flush_ce_pt_batch() {
            if cur > 0 {
                self.unmap_range(base_va, cur);
            }
            return false;
        }
        true
    }

    /// Writes the PTEs of the sysmem external map `[base, base + length)` (the sysmem branch of
    /// `map_external`) one window at a time. A window ends at the next 2 MiB VA boundary;
    /// `phys_of(first, out)` fills `out` with the physical addresses of the map's pages
    /// `first..first + out.len()` and returns `false` when the allocation does not have them.
    ///
    /// - `large` (sysmem_large_pte=2): a full window (512 pages from a 2 MiB VA boundary)
    ///   whose addresses are one contiguous run starting 2 MiB aligned gets one
    ///   SYSTEM_COHERENT 2 MiB leaf. Contiguity is checked on every window, never assumed. A
    ///   window whose 2 MiB slot already holds a 4 KiB or 64 KiB table (`HasSubtable`) takes
    ///   the 4 KiB batch. `map_contig_range` is not used: its encoders hard-code VIDEO and it
    ///   rewrites `UVM_PHYS_BATCH_BUF`.
    /// - `classify`: every full window also goes into `stats.hist`.
    /// - Neither: the 4 KiB batch loop the branch always ran (the differential host test
    ///   checks it writes the same entries as before).
    ///
    /// A failure undoes what this call wrote (unmap and TLB flush) and returns
    /// `INVALID_ARGUMENT` when a lookup fails, `NO_MEMORY` when a page-table page cannot be
    /// allocated. Runs under `nv_rs_uvm_lock` (`UVM_PHYS_BATCH_BUF`).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn map_sysmem_windows<F: FnMut(u64, &mut [u64]) -> bool>(
        &mut self,
        base: u64,
        length: u64,
        prot: Protection,
        cached: bool,
        kind: u64,
        large: bool,
        classify: bool,
        mut phys_of: F,
        stats: &mut SysmemMapStats,
    ) -> NvStatus {
        let batch_buf = unsafe { &mut *ptr::addr_of_mut!(UVM_PHYS_BATCH_BUF) };
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            let slot_in_leaf = ((va & (PAGE_2M - 1)) / PAGE_4K) as usize;
            let max_in_leaf = 512 - slot_in_leaf;
            let rem_pages = ((length - cur) / PAGE_4K) as usize;
            let chunk_pages = rem_pages.min(max_in_leaf);
            let page_idx = cur / PAGE_4K;
            if !phys_of(page_idx, &mut batch_buf[..chunk_pages]) {
                #[cfg(not(nv_rs_edu_guest))]
                let _ = self.flush_ce_pt_batch();
                if cur > 0 {
                    self.unmap_range(base, cur);
                    self.flush_tlb();
                }
                return status::INVALID_ARGUMENT;
            }
            // A full window starts at a 2 MiB VA boundary (slot_in_leaf == 0).
            if chunk_pages == 512 && (large || classify) {
                let shape = classify_sysmem_window(&batch_buf[..512]);
                stats.hist[sysmem_hist_bucket(shape)] += 1;
                if large && shape.leaf_2m {
                    let pte = self.encode_pte_2m(batch_buf[0], false, prot, cached, kind);
                    match self.write_pte_2m(va, pte) {
                        HugeMapResult::Mapped => {
                            stats.leaves_2m += 1;
                            cur += PAGE_2M;
                            continue;
                        }
                        HugeMapResult::NoMemory => {
                            #[cfg(not(nv_rs_edu_guest))]
                            let _ = self.flush_ce_pt_batch();
                            if cur > 0 {
                                self.unmap_range(base, cur);
                                self.flush_tlb();
                            }
                            return status::NO_MEMORY;
                        }
                        HugeMapResult::HasSubtable => stats.subtable_fallbacks += 1,
                    }
                }
            }
            let mut i = 0usize;
            while i < chunk_pages {
                batch_buf[i] = self.encode_pte_4k(batch_buf[i], false, prot, cached, kind);
                i += 1;
            }
            if !self.write_pte_4k_batch_inner(va, &batch_buf[..chunk_pages], true) {
                #[cfg(not(nv_rs_edu_guest))]
                let _ = self.flush_ce_pt_batch();
                if cur > 0 {
                    self.unmap_range(base, cur);
                    self.flush_tlb();
                }
                return status::NO_MEMORY;
            }
            stats.ptes_4k += chunk_pages as u64;
            cur += (chunk_pages as u64) * PAGE_4K;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if !self.flush_ce_pt_batch() {
            if cur > 0 {
                self.unmap_range(base, cur);
                self.flush_tlb();
            }
            return status::INVALID_STATE;
        }
        status::OK
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        let pte = self.encode_pte_4k(phys, is_video, prot, cached, kind);
        self.write_pte_4k(va, pte)
    }

    #[inline]
    fn default_pte_kind(&self) -> u64 {
        if self.mmu_v3 {
            mmu_v3::PTE_KIND_GENERIC_MEMORY
        } else if self.is_turing_plus {
            mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING
        } else {
            mmu_v2::PTE_KIND_PITCH
        }
    }

    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        let kind = self.default_pte_kind();
        self.map_page_4k_kind(va, phys, is_video, prot, cached, kind)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        let pte = if self.mmu_v3 {
            mmu_v3::make_sked_reflected_pte()
        } else {
            mmu_v2::make_sked_reflected_pte_for(self.is_turing_plus)
        };
        self.write_pte_4k(va, pte)
    }

    /// Returns `true` if `boundary` falls strictly inside a live 512 MiB, 2 MiB, or 64 KiB leaf
    /// on a 6-level MMU V3 page tree.
    #[inline(never)]
    fn boundary_cuts_live_leaf_mmu_v3(&self, boundary: u64) -> bool {
        let cut_512m = (boundary & (PAGE_512M - 1)) != 0;
        if !cut_512m {
            return false;
        }
        let cut_2m = (boundary & (PAGE_2M - 1)) != 0;
        let cut_64k = (boundary & (PAGE_64K - 1)) != 0;
        let (i4, i3, i2, i1, i0, ip4k) = self.va_indices(boundary);
        let Some(p3) = self.find_pde3(i4) else {
            return false;
        };
        let Some(p2) = self.find_child(p3, i3, PT_LEVEL_PDE2) else {
            return false;
        };
        let Some(p1) = self.find_child(p2, i2, PT_LEVEL_PDE1) else {
            return false;
        };
        let slice = self.pages.as_slice();
        if slice[p1].mask_has_bit(usize::from(i1)) {
            return true;
        }
        if !cut_2m {
            return false;
        }
        let Some(p0) = self.find_child(p1, i1, PT_LEVEL_PDE0) else {
            return false;
        };
        if slice[p0].mask_has_bit(usize::from(i0)) {
            return true;
        }
        if !cut_64k {
            return false;
        }
        if let Some(big_pt) = self.find_child(p0, i0, PT_LEVEL_PTE_64K) {
            let b64 = usize::from(ip4k) >> 4;
            if slice[big_pt].mask_has_bit(b64) {
                return true;
            }
        }
        false
    }

    /// Returns `true` if unmapping `[base, base + length)` on a 6-level MMU V3 tree would cut a
    /// live 512 MiB, 2 MiB, or 64 KiB leaf PTE at either boundary.
    #[inline(never)]
    fn range_cuts_live_leaf_mmu_v3(&self, base: u64, length: u64) -> bool {
        if length == 0 {
            return false;
        }
        let Some(end_excl) = base.checked_add(length) else {
            return true;
        };
        self.boundary_cuts_live_leaf_mmu_v3(base) || self.boundary_cuts_live_leaf_mmu_v3(end_excl)
    }

    /// Unmaps `[base, base + length)` on 5-level MMU V2 via
    /// `mmu_v2::unmap_range_break_before_make`, or via the 6-level MMU V3 walk on
    /// Hopper/Blackwell/Rubin. When `allow_split` is `true` on MMU V2, pre-allocates any
    /// needed split tables before mutating live PTE/PDE entries and returns
    /// `UnmapResult::NoMemory` cleanly on allocation failure. On MMU V3, which has no splitter
    /// yet, `allow_split` with a boundary inside a live leaf returns `NoMemory` and leaves the
    /// leaf alone.
    #[inline(never)]
    fn unmap_range_opts(&mut self, base: u64, length: u64, allow_split: bool) -> mmu_v2::UnmapResult {
        if !self.active || self.dead || length == 0 {
            return mmu_v2::UnmapResult::Ok;
        }
        if !self.mmu_v3 {
            return mmu_v2::unmap_range_break_before_make(self, base, length, allow_split);
        }
        if allow_split && self.range_cuts_live_leaf_mmu_v3(base, length) {
            // MMU V3 does not split live huge/big leaves break-before-make yet; fail closed
            // without clearing the enclosing leaf.
            return mmu_v2::UnmapResult::NoMemory;
        }
        self.unmap_range_mmu_v3(base, length);
        mmu_v2::UnmapResult::Ok
    }

    #[inline(never)]
    fn unmap_range_mmu_v3(&self, base: u64, length: u64) {
        let slice = self.pages.as_slice();
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            let rem = length - cur;
            let (i4, i3, i2, i1, i0, ip4k) = self.va_indices(va);

            let Some(p3) = self.find_pde3(i4) else {
                let step = (1u64 << 56) - (va & ((1u64 << 56) - 1));
                cur += rem.min(step);
                continue;
            };
            let Some(p2) = self.find_child(p3, i3, PT_LEVEL_PDE2) else {
                let step = (1u64 << 47) - (va & ((1u64 << 47) - 1));
                cur += rem.min(step);
                continue;
            };
            let Some(p1) = self.find_child(p2, i2, PT_LEVEL_PDE1) else {
                let step = (1u64 << 38) - (va & ((1u64 << 38) - 1));
                cur += rem.min(step);
                continue;
            };

            // 1) 512 MiB HUGE leaf PTE in PDE1[i1]
            let p1_page = &slice[p1];
            if p1_page.mask_has_bit(usize::from(i1)) {
                p1_page.write64(u32::from(i1) * 8, 0);
                p1_page.mask_clear_bit(usize::from(i1));
                let step = PAGE_512M - (va & (PAGE_512M - 1));
                cur += rem.min(step);
                continue;
            }

            let Some(p0) = self.find_child(p1, i1, PT_LEVEL_PDE0) else {
                let step = PAGE_512M - (va & (PAGE_512M - 1));
                cur += rem.min(step);
                continue;
            };

            let start_slot = usize::from(ip4k);
            let slots_in_leaf = 512 - start_slot;
            let rem_pages = (rem / PAGE_4K) as usize;
            let chunk_pages = rem_pages.min(slots_in_leaf);
            if chunk_pages == 0 {
                break;
            }
            let chunk_bytes = (chunk_pages as u64) * PAGE_4K;
            let p0_page = &slice[p0];

            // 2) 2 MiB HUGE leaf PTE in PDE0[i0]
            if p0_page.mask_has_bit(usize::from(i0)) {
                if !p0_page.cpu.get().is_null() {
                    if p0_page.is_video.get() {
                        let slot_off = u32::from(i0) * 16;
                        p0_page.write64(slot_off, 0);
                        p0_page.write64(slot_off + 8, 0);
                    } else {
                        let p0_cpu = p0_page.cpu.get() as *mut u64;
                        let slot_qword = usize::from(i0) * 2;
                        unsafe {
                            ptr::write_volatile(p0_cpu.add(slot_qword), 0);
                            ptr::write_volatile(p0_cpu.add(slot_qword + 1), 0);
                        }
                    }
                }
                p0_page.mask_clear_bit(usize::from(i0));
                self.try_unlink_empty_pde0(p1, i1, p0);
                cur += chunk_bytes;
                continue;
            }

            // 3) 64 KiB BIG subtable under PDE0[i0] low 64 bits
            if let Some(big_pt) = self.find_child(p0, i0, PT_LEVEL_PTE_64K) {
                let first_big = start_slot >> 4;
                let last_big = (start_slot + chunk_pages - 1) >> 4;
                let big_count = last_big - first_big + 1;
                let big_page = &slice[big_pt];
                if big_page.mask_any_in_range(first_big, big_count) {
                    let cpu = big_page.cpu.get();
                    if !cpu.is_null() {
                        if big_page.is_video.get() {
                            let mut b = first_big;
                            while b <= last_big {
                                if big_page.mask_has_bit(b) {
                                    big_page.write64((b as u32) * 8, 0);
                                }
                                b += 1;
                            }
                        } else {
                            let pt_cpu = cpu as *mut u64;
                            let mut b = first_big;
                            while b <= last_big {
                                if big_page.mask_has_bit(b) {
                                    unsafe { ptr::write_volatile(pt_cpu.add(b), 0) };
                                }
                                b += 1;
                            }
                        }
                    }
                    big_page.mask_clear_range(first_big, big_count);
                }
                if big_page.mask_is_empty() {
                    // Clear PDE0 BIG half only; preserve PDE0 SMALL half if still live.
                    p0_page.write64(u32::from(i0) * 16, 0);
                    self.mark_pending_free(p0, big_pt, PT_LEVEL_PTE_64K);
                }
            }

            // 4) 4 KiB SMALL subtable under PDE0[i0] high 64 bits
            if let Some(pt) = self.find_child(p0, i0, PT_LEVEL_PTE_4K) {
                let pt_page = &slice[pt];
                let cpu = pt_page.cpu.get();
                if !cpu.is_null() {
                    if pt_page.is_video.get() {
                        #[cfg(not(nv_rs_edu_guest))]
                        let ce_staged = self.stage_ce_pt_zero_4k(pt, pt_page, start_slot, chunk_pages);
                        #[cfg(nv_rs_edu_guest)]
                        let ce_staged = false;
                        if !ce_staged {
                            pool_zero_run(cpu, start_slot, chunk_pages);
                        }
                    } else {
                        let pt_cpu = cpu as *mut u64;
                        let mut i = 0usize;
                        while i < chunk_pages {
                            unsafe { ptr::write_volatile(pt_cpu.add(start_slot + i), 0) };
                            i += 1;
                        }
                    }
                }
                pt_page.mask_clear_range(start_slot, chunk_pages);
                if pt_page.mask_is_empty() {
                    // Clear PDE0 SMALL half only; preserve PDE0 BIG half if still live.
                    p0_page.write64(u32::from(i0) * 16 + 8, 0);
                    self.mark_pending_free(p0, pt, PT_LEVEL_PTE_4K);
                }
            }

            self.try_unlink_empty_pde0(p1, i1, p0);
            cur += chunk_bytes;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let _ = self.flush_ce_pt_batch();
    }

    #[inline(never)]
    fn unmap_range(&mut self, base: u64, length: u64) {
        let _ = self.unmap_range_opts(base, length, false);
    }
}

impl mmu_v2::PageTableOps for SysmemPageTree {
    /// The mmu_v2 walkers refuse an MMU v3 tree (F9 guard at the impl): a 5-level walk of a
    /// 6-level tree would find nothing and read the range as unmapped. Counted (`v2_guard`)
    /// because no call site should get here with one.
    fn mmu_v2_layout(&self) -> bool {
        if self.mmu_v3 {
            spt_add(SPT_V2_GUARD, 1);
            return false;
        }
        true
    }
    fn find_child(&self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        SysmemPageTree::find_child(self, parent, slot, v2_level(level))
    }
    fn read_entry(&self, page: usize, offset_bytes: u32) -> u64 {
        self.pages.as_slice()[page].read64(offset_bytes)
    }
    fn write_entry(&self, page: usize, offset_bytes: u32, val: u64) {
        self.pages.as_slice()[page].write64(offset_bytes, val);
    }
    fn zero_entries_4k(&self, page: usize, start_slot: usize, count: usize) {
        let pt_page = &self.pages.as_slice()[page];
        #[cfg(not(nv_rs_edu_guest))]
        if pt_page.is_video.get()
            && !pt_page.cpu.get().is_null()
            && self.stage_ce_pt_zero_4k(page, pt_page, start_slot, count)
        {
            return;
        }
        let mut k = 0usize;
        while k < count {
            pt_page.write64(((start_slot + k) as u32) * 8, 0);
            k += 1;
        }
    }
    fn finish_bulk_pt_writes(&self) {
        #[cfg(not(nv_rs_edu_guest))]
        let _ = self.flush_ce_pt_batch();
    }
    fn mask_has_bit(&self, page: usize, bit: usize) -> bool {
        self.pages.as_slice()[page].mask_has_bit(bit)
    }
    fn mask_set_bit(&self, page: usize, bit: usize) {
        self.pages.as_slice()[page].mask_set_bit(bit);
    }
    fn mask_clear_bit(&self, page: usize, bit: usize) {
        self.pages.as_slice()[page].mask_clear_bit(bit);
    }
    fn mask_set_range(&self, page: usize, start: usize, count: usize) {
        self.pages.as_slice()[page].mask_set_range(start, count);
    }
    fn mask_clear_range(&self, page: usize, start: usize, count: usize) {
        self.pages.as_slice()[page].mask_clear_range(start, count);
    }
    fn mask_any_in_range(&self, page: usize, start: usize, count: usize) -> bool {
        self.pages.as_slice()[page].mask_any_in_range(start, count)
    }
    fn mask_is_empty(&self, page: usize) -> bool {
        self.pages.as_slice()[page].mask_is_empty()
    }
    fn alloc_raw_page(&mut self) -> Option<usize> {
        self.alloc_raw_pt_page()
    }
    fn free_raw_page(&mut self, page: usize) {
        self.free_raw_pt_page(page);
    }
    fn attach_raw_page(&mut self, page: usize, parent: usize, slot: u16, level: u8) -> (u64, bool) {
        self.attach_raw_pt_page(page, parent, slot, v2_level(level))
    }
    fn pde_is_volatile(&self, child_is_video: bool) -> bool {
        self.pt_mode().pde_is_volatile(child_is_video)
    }
    fn sync_pt_writes(&self) {
        SysmemPageTree::sync_pt_writes(self);
    }
    fn flush_tlb(&self) {
        let _ = SysmemPageTree::flush_tlb(self);
    }
    fn mark_pending_free(&self, parent: usize, child: usize, level: u8) {
        SysmemPageTree::mark_pending_free(self, parent, child, v2_level(level));
    }
    fn try_unlink_empty_pde0(&self, p1: usize, i1: u16, p0: usize) {
        SysmemPageTree::try_unlink_empty_pde0(self, p1, i1, p0);
    }
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();
const MAX_GOLDEN_TREES: usize = nv_rs_core::rmapi::gsp_route::MAX_GOLDEN_CTX_GPUS;
static mut GOLDEN_TREE_REG: nv_rs_core::rmapi::gsp_route::GoldenTreeRegistry =
    nv_rs_core::rmapi::gsp_route::GoldenTreeRegistry::new();
static mut GOLDEN_PAGE_TREES: [SysmemPageTree; MAX_GOLDEN_TREES] = [
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
];
/// BSS scratch buffer for batched sysmem PFN lookups and 4 KiB PTE fills (guarded by `nv_rs_uvm_lock`).
static mut UVM_PHYS_BATCH_BUF: [u64; 512] = [0u64; 512];

#[cfg(not(nv_rs_edu_guest))]
const CE_PT_ZERO_SENTINEL: u32 = u32::MAX;

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageCeResult {
    Staged,
    UseBar1,
    FailedQuarantined,
}

#[cfg(not(nv_rs_edu_guest))]
#[derive(Clone, Copy)]
struct CePtPendingOp {
    dst_fb_phys: u64,
    dst_io: *mut c_void,
    staging_off: u32,
    byte_len: u32,
    link_parent_p0: u32,
    link_slot_i0: u16,
    link_pt_idx: u32,
    target_pt_idx: u32,
}

#[cfg(not(nv_rs_edu_guest))]
impl CePtPendingOp {
    const EMPTY: Self = Self {
        dst_fb_phys: 0,
        dst_io: ptr::null_mut(),
        staging_off: 0,
        byte_len: 0,
        link_parent_p0: u32::MAX,
        link_slot_i0: 0,
        link_pt_idx: 0,
        target_pt_idx: u32::MAX,
    };
}

#[cfg(not(nv_rs_edu_guest))]
struct CePtBatchState {
    owner_tree: usize,
    gpu_id: u32,
    session: u64,
    staging_cpu: *mut u8,
    staging_phys: u64,
    zero_page_phys: u64,
    len: usize,
    staging_used: usize,
    ops: [CePtPendingOp; nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS],
    copy_ops: [nv_rs_core::uvm::pushbuffer::CePhysCopyOp; nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS],
}

#[cfg(not(nv_rs_edu_guest))]
impl CePtBatchState {
    const EMPTY: Self = Self {
        owner_tree: 0,
        gpu_id: 0,
        session: 0,
        staging_cpu: ptr::null_mut(),
        staging_phys: 0,
        zero_page_phys: 0,
        len: 0,
        staging_used: 0,
        ops: [CePtPendingOp::EMPTY; nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS],
        copy_ops: [nv_rs_core::uvm::pushbuffer::CePhysCopyOp {
            src_pa: 0,
            dst_pa: 0,
            bytes: 0,
        }; nv_rs_core::gpu::ce_pt_channel::CE_PT_MAX_BATCH_OPS],
    };

    #[inline]
    fn reset(&mut self) {
        self.owner_tree = 0;
        self.gpu_id = 0;
        self.session = 0;
        self.staging_cpu = ptr::null_mut();
        self.staging_phys = 0;
        self.zero_page_phys = 0;
        self.len = 0;
        self.staging_used = 0;
    }

    #[inline]
    fn has_unlinked_slot(&self, p0: u32, i0: u16) -> bool {
        let mut i = 0usize;
        while i < self.len {
            let op = self.ops[i];
            if op.link_parent_p0 == p0 && op.link_slot_i0 == i0 {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// BSS batch table for Plan 2.3 CE VRAM page-table updates (guarded by `nv_rs_uvm_lock`,
/// keeps kernel stack frames tiny and zero heap allocations in the hot path).
#[cfg(not(nv_rs_edu_guest))]
static mut CE_PT_BATCH: CePtBatchState = CePtBatchState::EMPTY;

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) unsafe fn reset_ce_pt_batch_for_test() {
    (*ptr::addr_of_mut!(CE_PT_BATCH)).reset();
}

/// Part A (`sysmem_large_pte`): `0x003a`, one line per sysmem external map with `gsp_debug`:
/// a = PTE-write ns << 32 | memory handle, b = base VA, c = TLB-flush ns << 32 | 2 MiB leaves,
/// d = 64 KiB leaves << 32 | 4 KiB PTEs (no 64 KiB leaves before stage 2). The ns halves (plan
/// item 3.2, per map so each host-allocation size can be told apart) saturate at 2^32 - 1.
const SYSMEM_DIAG_MAP_LEAVES: u32 = 0x003a;

/// Natural-contiguity classes of a full window (512 pages from a 2 MiB VA boundary), in this
/// order: one contiguous run starting 2 MiB aligned (a 2 MiB leaf); all 32 64 KiB groups
/// contiguous and 64 KiB aligned but not one such run; 16-31 such groups; 1-15; none.
const SYSMEM_HIST_BUCKETS: usize = 5;

/// How contiguous one window of sysmem physical addresses is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SysmemWindowShape {
    /// 512 addresses, the first 2 MiB aligned, each the previous one plus 4 KiB.
    leaf_2m: bool,
    /// 16-page groups (from indices 0, 16, ...) whose first address is 64 KiB aligned and
    /// whose addresses are contiguous.
    groups_64k: u32,
}

#[inline(never)]
fn classify_sysmem_window(phys: &[u64]) -> SysmemWindowShape {
    let n = phys.len();
    if n == 0 {
        return SysmemWindowShape {
            leaf_2m: false,
            groups_64k: 0,
        };
    }
    let first = phys[0];
    let mut contiguous = true;
    let mut groups = 0u32;
    let mut g = 0usize;
    while g < n {
        let group_base = phys[g];
        let whole = g + 16 <= n;
        let end = if whole { g + 16 } else { n };
        let mut group_ok = whole && (group_base & (PAGE_64K - 1)) == 0;
        let mut i = g;
        while i < end {
            let p = phys[i];
            if p != first.wrapping_add((i as u64) * PAGE_4K) {
                contiguous = false;
            }
            if p != group_base.wrapping_add(((i - g) as u64) * PAGE_4K) {
                group_ok = false;
            }
            i += 1;
        }
        if group_ok {
            groups += 1;
        }
        g = end;
    }
    SysmemWindowShape {
        leaf_2m: n == 512 && contiguous && (first & (PAGE_2M - 1)) == 0,
        groups_64k: groups,
    }
}

#[inline]
const fn sysmem_hist_bucket(shape: SysmemWindowShape) -> usize {
    if shape.leaf_2m {
        0
    } else if shape.groups_64k >= 32 {
        1
    } else if shape.groups_64k >= 16 {
        2
    } else if shape.groups_64k >= 1 {
        3
    } else {
        4
    }
}

/// What `map_external` adds to a map's [`SysmemMapStats`] for the session counters and 0x003a.
#[derive(Clone, Copy, Default)]
struct SysmemMapNote {
    /// ns of the map's PTE writes and of its TLB flush (gsp_debug only, else 0).
    pte_ns: u64,
    tlb_ns: u64,
    /// The allocation is one nv_alloc_pages made write-back: at sysmem_large_pte=2 it holds
    /// order-9 blocks wherever the buddy allocator had them (the maps the 95 % rule counts).
    wb: bool,
}

/// What `map_sysmem_windows` wrote for one map.
#[derive(Clone, Copy, Default)]
struct SysmemMapStats {
    leaves_2m: u64,
    ptes_4k: u64,
    /// Full windows that could take a 2 MiB leaf but found a 4 KiB or 64 KiB table in the slot.
    subtable_fallbacks: u64,
    /// Full windows per `SYSMEM_HIST_BUCKETS` class (with `large` or `classify` only).
    hist: [u64; SYSMEM_HIST_BUCKETS],
}

/// `0x003c`, with `gsp_debug`: a partial external unmap refused because a boundary cuts a
/// live 512 MiB, 2 MiB or 64 KiB leaf. a = GPU VA space, b = base, c = length, d = 1 on MMU v3.
const SYSMEM_DIAG_REFUSED_CUT: u32 = 0x003c;

/// Session counters of this module load, printed at module unload by
/// `nv_rs_sysmem_pte_report` (rmapi_node.c, whose NV_RS_UPC_* indices follow this layout).
/// Map counters are kept with sysmem_large_pte=2 or gsp_debug; refused cuts always.
const SPT_MAPS: usize = 0;
const SPT_MAP_BYTES: usize = 1;
const SPT_BYTES_2M: usize = 2;
/// Under 64 KiB leaves: stage 2 adds to it. Until then only the layout test reads the
/// index; the slot keeps the line's layout fixed.
#[cfg_attr(not(test), allow(dead_code))]
const SPT_BYTES_64K: usize = 3;
const SPT_BYTES_4K: usize = 4;
/// Bytes of maps of 2 MiB or more, the denominator of the "95 % under 2 MiB leaves" rule.
const SPT_GE2M_BYTES: usize = 5;
const SPT_SUBTABLE_FALLBACKS: usize = 6;
const SPT_REFUSED_CUTS: usize = 7;
/// `SYSMEM_HIST_BUCKETS` counters of full windows per contiguity class.
const SPT_HIST: usize = 8;
/// gsp_debug only (plan item 3.2): ns and calls of the PTE writes of sysmem external maps
/// (`map_sysmem_windows`) and of the TLB flush that ends each of them.
const SPT_PTE_NS: usize = SPT_HIST + SYSMEM_HIST_BUCKETS;
const SPT_PTE_CALLS: usize = SPT_PTE_NS + 1;
const SPT_TLB_NS: usize = SPT_PTE_NS + 2;
const SPT_TLB_CALLS: usize = SPT_PTE_NS + 3;
/// mmu_v2 walkers refused an MMU v3 tree, or an mmu_v2 level had no tree level (both bugs).
const SPT_V2_GUARD: usize = SPT_PTE_NS + 4;
/// Bytes of the maps of 2 MiB or more over write-back nv_alloc_pages memory, and their bytes
/// under 2 MiB leaves: the two terms of the "95 % under 2 MiB leaves" rule, which leaves out
/// uncached, write-combined and pinned user memory (never backed by blocks).
const SPT_WB_GE2M_BYTES: usize = SPT_V2_GUARD + 1;
const SPT_WB_BYTES_2M: usize = SPT_V2_GUARD + 2;
const SPT_COUNT: usize = SPT_WB_BYTES_2M + 1;

static SYSMEM_PTE_COUNTERS: [AtomicU64; SPT_COUNT] = [const { AtomicU64::new(0) }; SPT_COUNT];

#[inline]
fn spt_add(index: usize, value: u64) {
    SYSMEM_PTE_COUNTERS[index].fetch_add(value, Ordering::Relaxed);
}

/// Hands a snapshot of the session counters to `nv_rs_sysmem_pte_report` (module unload).
#[inline(never)]
fn sysmem_pte_report() {
    let mut snap = [0u64; SPT_COUNT];
    let mut i = 0usize;
    while i < SPT_COUNT {
        snap[i] = SYSMEM_PTE_COUNTERS[i].load(Ordering::Relaxed);
        i += 1;
    }
    unsafe { nv_rs_sysmem_pte_report(snap.as_ptr(), SPT_COUNT as u32) };
}

/// Records a sysmem external map that `map_external` completed with sysmem_large_pte=2 or
/// gsp_debug: the session counters and diag `0x003a`.
#[inline(never)]
fn note_sysmem_map(handle: u32, base: u64, length: u64, stats: &SysmemMapStats, note: &SysmemMapNote) {
    spt_add(SPT_MAPS, 1);
    spt_add(SPT_MAP_BYTES, length);
    spt_add(SPT_BYTES_2M, stats.leaves_2m * PAGE_2M);
    spt_add(SPT_BYTES_4K, stats.ptes_4k * PAGE_4K);
    if length >= PAGE_2M {
        spt_add(SPT_GE2M_BYTES, length);
        if note.wb {
            spt_add(SPT_WB_GE2M_BYTES, length);
            spt_add(SPT_WB_BYTES_2M, stats.leaves_2m * PAGE_2M);
        }
    }
    spt_add(SPT_SUBTABLE_FALLBACKS, stats.subtable_fallbacks);
    let mut k = 0usize;
    while k < SYSMEM_HIST_BUCKETS {
        spt_add(SPT_HIST + k, stats.hist[k]);
        k += 1;
    }
    unsafe {
        nv_rs_gsp_diag(
            SYSMEM_DIAG_MAP_LEAVES,
            (note.pte_ns.min(0xffff_ffff) << 32) | u64::from(handle),
            base,
            (note.tlb_ns.min(0xffff_ffff) << 32) | stats.leaves_2m.min(0xffff_ffff),
            stats.ptes_4k.min(0xffff_ffff),
        )
    };
}

/// `gsp_diag` tags (printed with `gsp_debug=1`) of the page-table VRAM pool.
/// `0x00a0` pool creation: a = gpu_id, b = FB base, c = size, d = mode (1 or 2; 0x10 for the
///   `fb_carve_top_down` placebo at mode 0; with `uvm_pt_vidmem=3`, 0x100 | the mode auto chose
///   | `pt_pool::auto_reason` bits << 12, and c = 0 when the chunk was let go; b = 0 as well
///   when auto decided before carving one, under a hypervisor without `bar1_store_probe=1`,
///   `auto_reason::SKIPPED`; with `uvm_pt_vidmem=4` the same with 0x200 for 0x100, and b = 0
///   also on a chip but GA100, `auto_reason::NOT_GA100`) or
///   0x8000_0000 | reason (1 no physical-mode BAR1 on an active session, 2 no pool slot,
///   3 FB allocation failed, 4 BAR1 window unknown or too small, 5 ioremap failed,
///   6 already retired in this session). Under `uvm_pt_vidmem=3`, reasons 3 to 5 are a
///   decision of 0 as well (`auto_reason::NO_PROBE`, in 0x00a7 line 4 and the log line).
const PT_DIAG_POOL_CREATE: u32 = 0x00a0;
/// `0x00a1` root registered (set_page_directory): a = gpu_id << 32 | leaf_4k_sysmem << 3 |
///   mode << 1 | root in vidmem,
///   b = root address, c = pool pages << 32 | sysmem pages of the tree,
///   d = pool pages in use on the GPU << 32 | NV status.
///   Registration comes right after creation, when a tree holds only its root: c reads
///   `1 << 32` (root in the pool) or `1` (pool full), never a count of leaf tables. Where the
///   4 KiB leaf and split tables of a `leaf_4k_sysmem` tree went shows at its destroy: the
///   sysmem pages in 0x00a2 c (low half) and the pool pages zeroed in 0x00a5 c (high half).
const PT_DIAG_TREE_ROOT: u32 = 0x00a1;
/// `0x00a2` tree with pool pages destroyed: a = gpu_id << 32 | dead, b = root address,
///   c = pool pages << 32 | sysmem pages, d = pool pages in use on the GPU after the free.
const PT_DIAG_TREE_DESTROY: u32 = 0x00a2;
/// `0x00a3` pool shut down: a = gpu_id, b = FB base, c = pages in use << 32 | pages abandoned,
///   d = dead trees << 1 | chunk returned to GSP_FB_ALLOC.
const PT_DIAG_POOL_SHUTDOWN: u32 = 0x00a3;
/// `0x00a4` first sysmem fallback because the pool is full: a = gpu_id, b = FB base,
///   c = pages in use. Ungated by `gsp_debug`, the load's first one also prints a line
///   (`nv_rs_uvm_pt_pool_full_once`, printed once ungated by `gsp_debug`).
const PT_DIAG_POOL_FULL: u32 = 0x00a4;
/// `0x00a5` page-table pool I/O of a tree, at its destroy (trees that touched a pool):
///   a = gpu_id << 32 | leaf_4k_sysmem << 3 | mode << 1 | dead, b = BAR1 stores into pool pages,
///   c = pool pages zeroed << 32 | BAR1 read-backs, d = TLB invalidates << 32 | us of pool I/O
///   (batch windows from the first pool access to the sync; 0 unless timed under `gsp_debug`).
///   b counts PTE and PDE `writeq` only: a zeroed page is 512 qword stores more, so the qword
///   stores of the tree's whole life are b + 512 * (c >> 32).
const PT_DIAG_TREE_IO: u32 = 0x00a5;
/// `0x00a6` page-table pool I/O of a pool, at its retire: a = gpu_id << 32 | session end,
///   b = BAR1 stores, c = pages zeroed << 32 | read-backs, d = drains << 32 | us (as `0x00a5`,
///   qword stores b + 512 * (c >> 32), over the pool's whole session).
///   Abandoned pages zeroed by the retire count as zeroed; the session-end chunk scrub does not.
const PT_DIAG_POOL_IO: u32 = 0x00a6;
// `0x00a7` lines 0-3 and 5: the bar1_store_probe results, printed by uvm_node.c
// (`nv_rs_uvm_pt_bar1_probe_wc`).
/// `0x00a7` line 4, an auto decision: a = gpu_id << 32 | 4, b = fastest round ns (of
///   `AUTO_PROBE_ROUNDS` x `AUTO_PROBE_STORES` stores; 0 without a probe), c = canary ok |
///   hypervisor << 1, d = mode chosen | `auto_reason` bits << 8.
/// `0x00a7` line 6, a `uvm_pt_vidmem=4` decision: a = gpu_id << 32 | 6, b = median round ns
///   (of `AUTO_MEDIAN_ROUNDS` x `AUTO_PROBE_STORES` stores; 0 without a probe), c = fastest
///   round ns, d = mode chosen | `auto_reason` bits << 8 | canary ok << 24 | hypervisor << 25 |
///   GA100 << 26.
const PT_DIAG_PROBE: u32 = 0x00a7;

/// Page-table pool I/O over some span: one tree's life, or one pool's.
#[derive(Clone, Copy)]
struct PtIoCounts {
    /// BAR1 `writeq` into pool pages (PTEs and PDEs).
    stores: u64,
    /// Pool pages zeroed at hand-out (512 `writeq` each, `nv_rs_uvm_pt_io_zero`).
    zeroed: u64,
    /// BAR1 `readq`: entry reads and the read-back of every drain.
    readbacks: u64,
    /// Syncs that drained the write-combining buffers and read the mapping back.
    drains: u64,
    /// With `gsp_debug`: ns of the batch windows (first pool access to the sync).
    ns: u64,
}

/// [`PtIoCounts`] of a tree, updated through `&self` (plus its TLB invalidates).
struct PtIoCells {
    stores: core::cell::Cell<u64>,
    zeroed: core::cell::Cell<u64>,
    readbacks: core::cell::Cell<u64>,
    drains: core::cell::Cell<u64>,
    ns: core::cell::Cell<u64>,
    invalidates: core::cell::Cell<u64>,
}

impl PtIoCells {
    const fn new() -> Self {
        Self {
            stores: core::cell::Cell::new(0),
            zeroed: core::cell::Cell::new(0),
            readbacks: core::cell::Cell::new(0),
            drains: core::cell::Cell::new(0),
            ns: core::cell::Cell::new(0),
            invalidates: core::cell::Cell::new(0),
        }
    }

    fn reset(&self) {
        let z = core::hint::black_box(0u64);
        self.stores.set(z);
        self.zeroed.set(z);
        self.readbacks.set(z);
        self.drains.set(z);
        self.ns.set(z);
        self.invalidates.set(z);
    }

    fn add(&self, d: &PtIoCounts) {
        self.stores.set(self.stores.get().wrapping_add(d.stores));
        self.zeroed.set(self.zeroed.get().wrapping_add(d.zeroed));
        self.readbacks.set(self.readbacks.get().wrapping_add(d.readbacks));
        self.drains.set(self.drains.get().wrapping_add(d.drains));
        self.ns.set(self.ns.get().wrapping_add(d.ns));
    }

    fn touched_pool(&self) -> bool {
        (self.stores.get() | self.zeroed.get() | self.readbacks.get()) != 0
    }

    fn snapshot(&self) -> PtIoCounts {
        PtIoCounts {
            stores: self.stores.get(),
            zeroed: self.zeroed.get(),
            readbacks: self.readbacks.get(),
            drains: self.drains.get(),
            ns: self.ns.get(),
        }
    }
}

/// Prints `tag` (0x00a5 or 0x00a6) for `c`, with `hi_d` in the high half of d.
unsafe fn pt_io_emit(tag: u32, a: u64, c: &PtIoCounts, hi_d: u64) {
    let lo32 = |v: u64| v.min(u64::from(u32::MAX));
    nv_rs_gsp_diag(
        tag,
        a,
        c.stores,
        (lo32(c.zeroed) << 32) | lo32(c.readbacks),
        (lo32(hi_d) << 32) | lo32(c.ns / 1000),
    );
}

/// Pool I/O not yet charged to a tree. Everything here runs under `nv_rs_uvm_lock`, and every
/// batch that stores into a pool ends in its tree's sync, which charges the batch to that tree
/// and its pool (`pt_io_attribute`).
struct PtIoPending {
    /// `PT_POOL_WRITES` at the last attribution (stores = writes since - zeroed).
    writes_mark: u64,
    zeroed: u64,
    readbacks: u64,
    drains: u64,
    /// Start of the open timed window, 0 when none is open.
    t0: u64,
    /// `gsp_debug` as of the last attribution: time the next windows.
    timed: bool,
}

static mut PT_IO_PENDING: PtIoPending = PtIoPending {
    writes_mark: 0,
    zeroed: 0,
    readbacks: 0,
    drains: 0,
    t0: 0,
    timed: false,
};

#[inline]
fn pt_io_window_open(pending: &mut PtIoPending) {
    if pending.timed && pending.t0 == 0 {
        pending.t0 = unsafe { nv_rs_clock_ktime_ns() } | 1;
    }
}

#[inline]
fn pt_io_note_readback() {
    let pending = unsafe { &mut *ptr::addr_of_mut!(PT_IO_PENDING) };
    pending.readbacks = pending.readbacks.wrapping_add(1);
    pt_io_window_open(pending);
}

/// Charges the pending pool I/O to `tree` and to the pool `total`, closes the timed window and
/// samples `gsp_debug` for the next one.
fn pt_io_attribute(tree: &PtIoCells, total: &mut PtIoCounts) {
    let pending = unsafe { &mut *ptr::addr_of_mut!(PT_IO_PENDING) };
    let writes = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
    let mut d = PtIoCounts {
        stores: writes
            .wrapping_sub(pending.writes_mark)
            .saturating_sub(pending.zeroed),
        zeroed: pending.zeroed,
        readbacks: pending.readbacks,
        drains: pending.drains,
        ns: 0,
    };
    if pending.t0 != 0 {
        d.ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(pending.t0 & !1);
        pending.t0 = 0;
    }
    pending.writes_mark = writes;
    pending.zeroed = 0;
    pending.readbacks = 0;
    pending.drains = 0;
    pending.timed = unsafe { nv_rs_gsp_debug_enabled() };
    tree.add(&d);
    total.stores = total.stores.wrapping_add(d.stores);
    total.zeroed = total.zeroed.wrapping_add(d.zeroed);
    total.readbacks = total.readbacks.wrapping_add(d.readbacks);
    total.drains = total.drains.wrapping_add(d.drains);
    total.ns = total.ns.wrapping_add(d.ns);
}

const MAX_VID_PT_POOLS: usize = 8;

/// Page-table VRAM pool of one GPU (`uvm_pt_vidmem=1`): one contiguous chunk of
/// `pt_pool::PT_POOL_BYTES` from `GSP_FB_ALLOC`, mapped once for the CPU through physical-mode
/// BAR1 (`ioremap_wc`) and handed out as zeroed 4 KiB pages. Guarded by `nv_rs_uvm_lock`;
/// made and retired under `nv_rs_rmapi_lock` as well (module doc).
///
/// Slot states: free (`gpu_id == 0`), active (`io` non-null), retired (`gpu_id != 0`, `io`
/// null: shut down in GSP session `session`, so no new pool is made in that session).
struct VidPtPool {
    gpu_id: u32,
    /// GSP session the pool belongs to (`gsp_bringup::physical_bar1_session`, never 0).
    session: u64,
    /// FB offset of the chunk (its `GSP_FB_ALLOC` base); BAR1 offset of the mapping.
    fb_base: u64,
    /// `ioremap_wc(bar1 + fb_base, PT_POOL_BYTES)`; null unless active.
    io: *mut c_void,
    pages: PtPageBitmap,
    /// `PT_DIAG_POOL_FULL` was printed for this pool.
    full_noted: bool,
    /// Most pages in use at once in this GPU pool during its session.
    hwm: u32,
    /// Cumulative sysmem fallback allocations when this GPU pool was full.
    fallbacks: u64,
    /// `PT_POOL_WRITES` at the last drain of this pool's mapping (`pt_pool_sync` or
    /// `pt_pool_sync_if_written`, used by `leaf_4k_sysmem` trees and before CE PT batch submits);
    /// it never exceeds `PT_POOL_WRITES`.
    flushed_at: u64,
    /// Pool I/O charged to this pool since its creation (diag 0x00a6 at retire).
    io_total: PtIoCounts,
    /// Mode its trees run in; `Off` for the `fb_carve_top_down` placebo at `uvm_pt_vidmem=0`, a
    /// chunk carved, mapped and retired as a pool's from which no tree takes a page.
    mode: PtVidmemMode,
    /// `uvm_pt_vidmem=3` or `4` resolved to 0 in `session` and let the chunk go (or none could
    /// be carved or mapped): later trees of the session get sysmem pages without a new probe, a
    /// new carve or a diag line.
    auto_off: bool,
}

impl VidPtPool {
    const fn empty() -> Self {
        Self {
            gpu_id: 0,
            session: 0,
            fb_base: 0,
            io: ptr::null_mut(),
            pages: PtPageBitmap::new(),
            full_noted: false,
            hwm: 0,
            fallbacks: 0,
            flushed_at: 0,
            io_total: PtIoCounts {
                stores: 0,
                zeroed: 0,
                readbacks: 0,
                drains: 0,
                ns: 0,
            },
            mode: PtVidmemMode::Off,
            auto_off: false,
        }
    }
}

/// What a new tree gets from the active pool of `session`: the session and the pool's mode, or
/// sysmem pages only from a placebo.
#[inline]
fn pool_grant(session: u64, mode: PtVidmemMode) -> (u64, PtVidmemMode) {
    if mode.is_enabled() {
        (session, mode)
    } else {
        (0, PtVidmemMode::Off)
    }
}

/// Stores into page-table pool pages (BAR1 `writeq` and page zeroing) since load, all pools;
/// only ever grows. Guarded by `nv_rs_uvm_lock`, as every pool access is.
static mut PT_POOL_WRITES: u64 = 0;

#[inline]
fn pt_pool_note_write() {
    pt_pool_note_writes(1);
}

/// `n` stores into pool pages; a run helper counts all of its stores at once.
#[inline]
fn pt_pool_note_writes(n: u64) {
    unsafe {
        let w = ptr::addr_of_mut!(PT_POOL_WRITES);
        *w = (*w).wrapping_add(n);
        pt_io_window_open(&mut *ptr::addr_of_mut!(PT_IO_PENDING));
    }
}

/// Stores `vals` into the pool page `cpu` from entry `first` with one
/// `nv_rs_uvm_pt_io_write64_batch` call (uvm_node.c): back-to-back BAR1 stores, where one
/// `PtPage::write64` per entry cost 150-175 ns per store in an ESXi guest against 28 ns back to back
/// (the pt=1 map cost). Caller holds `nv_rs_uvm_lock`; `first + vals.len()` is within the page.
#[inline]
fn pool_write_run(cpu: *mut c_void, first: usize, vals: &[u64]) {
    pt_pool_note_writes(vals.len() as u64);
    unsafe {
        nv_rs_uvm_pt_io_write64_batch(cpu, (first as u32) * 8, vals.as_ptr(), vals.len() as u32)
    };
}

/// Zeroes `count` entries of the pool page `cpu` from entry `first` with one
/// `nv_rs_uvm_pt_io_zero_qwords` call. Caller holds `nv_rs_uvm_lock`.
#[inline]
fn pool_zero_run(cpu: *mut c_void, first: usize, count: usize) {
    pt_pool_note_writes(count as u64);
    unsafe { nv_rs_uvm_pt_io_zero_qwords(cpu, (first as u32) * 8, count as u32) };
}

/// A pool page was zeroed at hand-out: one pool write, counted as a zeroed page.
#[inline]
fn pt_pool_note_zero() {
    pt_pool_note_write();
    let pending = unsafe { &mut *ptr::addr_of_mut!(PT_IO_PENDING) };
    pending.zeroed = pending.zeroed.wrapping_add(1);
}

static mut VID_PT_POOLS: [VidPtPool; MAX_VID_PT_POOLS] =
    [const { VidPtPool::empty() }; MAX_VID_PT_POOLS];

/// `gsp_bringup::has_active_session`, for pool creation (host tests fake their test GPU).
#[inline(always)]
fn pt_gsp_active(gpu_id: u32) -> bool {
    #[cfg(test)]
    if let Some(session) = tests::fake_gsp_session(gpu_id) {
        return session.is_some();
    }
    crate::gsp_bringup::has_active_session(gpu_id)
}

/// `gsp_bringup::physical_bar1_session`, for pool creation (host tests fake their test GPU).
#[inline(always)]
fn pt_gsp_bar1_session(gpu_id: u32) -> Option<u64> {
    #[cfg(test)]
    if let Some(session) = tests::fake_gsp_session(gpu_id) {
        return session;
    }
    crate::gsp_bringup::physical_bar1_session(gpu_id)
}

/// Whether `gpu_id`'s live GSP-RM session is GA100 (`gsp_bringup::session_family`, which takes
/// the GSP RPC mutex; host tests fake their test GPU's family). For `uvm_pt_vidmem=4` only.
#[inline(always)]
fn pt_gsp_is_ga100(gpu_id: u32) -> bool {
    use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
    #[cfg(test)]
    if let Some(family) = tests::fake_gsp_family(gpu_id) {
        return matches!(family, Some(GspFirmwareChipFamily::Ga100));
    }
    matches!(crate::gsp_bringup::session_family(gpu_id), Some(GspFirmwareChipFamily::Ga100))
}

/// The auto rule a pool creation runs, with what it read of the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoRule {
    /// `uvm_pt_vidmem=3`: `pt_pool::resolve_auto` on the fastest of `AUTO_PROBE_ROUNDS` rounds.
    Fastest,
    /// `uvm_pt_vidmem=4`: `pt_pool::resolve_auto_median` on the median of
    /// `AUTO_MEDIAN_ROUNDS` rounds; `ga100`: the GPU's GSP-RM session is GA100.
    MedianGa100 { ga100: bool },
}

impl AutoRule {
    /// The rule of `request` for `gpu_id` (`Fastest` for any request but `AutoGa100`; only an
    /// auto request ever uses it). Only `AutoGa100` reads the chip family, which takes the GSP
    /// RPC mutex: pool creation holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock`, which order
    /// before it.
    #[inline]
    fn of(request: PtVidmemRequest, gpu_id: u32) -> Self {
        if request == PtVidmemRequest::AutoGa100 {
            Self::MedianGa100 { ga100: pt_gsp_is_ga100(gpu_id) }
        } else {
            Self::Fastest
        }
    }

    /// Whether the rule carves and probes a chunk before it decides.
    #[inline]
    fn probes(self, hypervisor: bool, bar1_store_probe: bool) -> bool {
        match self {
            Self::Fastest => pt_pool::auto_probes(hypervisor, bar1_store_probe),
            Self::MedianGa100 { ga100 } => {
                pt_pool::auto_median_probes(ga100, hypervisor, bar1_store_probe)
            }
        }
    }

    /// The decision's bits of diag 0x00a0 d: 0x100 (`3`) or 0x200 (`4`) | reasons << 12.
    #[inline]
    fn diag_bits(self, d: pt_pool::AutoDecision) -> u64 {
        let tag = match self {
            Self::Fastest => 0x100,
            Self::MedianGa100 { .. } => 0x200,
        };
        tag | (u64::from(d.reasons) << 12)
    }
}

/// `rmapi_node::gpu_uses_mmu_v3`, for tree creation (host tests fake their test GPU's format).
#[inline(always)]
unsafe fn pt_gpu_uses_mmu_v3(gpu_id: u32) -> bool {
    #[cfg(test)]
    if let Some(v3) = tests::fake_gpu_mmu_v3(gpu_id) {
        return v3;
    }
    rmapi_node::gpu_uses_mmu_v3(gpu_id)
}

/// The active pool of `gpu_id` made in `session`. Caller holds `nv_rs_uvm_lock`.
fn pt_pool_active(gpu_id: u32, session: u64) -> Option<&'static mut VidPtPool> {
    if gpu_id == 0 || session == 0 {
        return None;
    }
    let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
    pools
        .iter_mut()
        .find(|p| !p.io.is_null() && p.gpu_id == gpu_id && p.session == session)
}

/// Makes the page-table pool of `gpu_id` if `uvm_pt_vidmem` is non-zero (`1` or `2`), the GPU
/// has an active GSP-RM session with physical-mode BAR1, and no pool exists or was retired in
/// that session. Returns `(session, mode)` to give new trees, or `(0, PtVidmemMode::Off)`.
/// With `fb_carve_top_down` at `uvm_pt_vidmem=0` it makes the placebo instead: the same chunk
/// (carved top down), mapped and later retired like a pool, and trees still get sysmem only
/// (only on a GPU the carve suits, `rmapi_node::fb_carve_top_down_on`).
/// With `uvm_pt_vidmem=3` (auto) the new chunk is probed first and `pt_pool::resolve_auto`
/// picks the session's mode; at 0 the chunk goes back (or stays as the placebo). A chunk that
/// cannot be carved or mapped (reasons 3 to 5) is an auto decision of 0 too. Under a
/// hypervisor without `bar1_store_probe=1` (`pt_pool::auto_probes`) auto decides 0 before any
/// carve: no chunk is taken and no BAR1 store is made, except for the placebo, which
/// `fb_carve_top_down` still carves and maps (unprobed). `uvm_pt_vidmem=4` runs the same way
/// with `pt_pool::resolve_auto_median` ([`AutoRule::MedianGa100`]), and decides 0 before any
/// carve on a chip but GA100 as well (`pt_pool::auto_median_probes`).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (GSP_FB_ALLOC, the GPU node table) and `nv_rs_uvm_lock`.
#[inline(never)]
unsafe fn pt_pool_ensure(gpu_id: u32) -> (u64, PtVidmemMode) {
    let request = PtVidmemRequest::from_param(nv_rs_uvm_pt_vidmem_mode());
    let auto = request.is_auto();
    let mode = match request {
        PtVidmemRequest::Fixed(mode) => mode,
        // Until the probe decides: the mode auto picks when nothing rules the pool out.
        PtVidmemRequest::Auto => pt_pool::AUTO_TARGET,
        PtVidmemRequest::AutoGa100 => pt_pool::AUTO_GA100_TARGET,
    };
    let placebo = !mode.is_enabled() && rmapi_node::fb_carve_top_down_on(gpu_id);
    let chunk_mode = if placebo { PtVidmemMode::VidmemVolatile } else { mode };
    if !pt_pool::tree_uses_vidmem(chunk_mode, gpu_id, pt_gsp_active(gpu_id)) {
        return (0, PtVidmemMode::Off);
    }
    let fail = |reason: u64| {
        nv_rs_gsp_diag(PT_DIAG_POOL_CREATE, u64::from(gpu_id), 0, 0, 0x8000_0000 | reason);
        (0u64, PtVidmemMode::Off)
    };
    let Some(session) = pt_gsp_bar1_session(gpu_id) else {
        return fail(1);
    };
    let pools = &mut *ptr::addr_of_mut!(VID_PT_POOLS);
    let slot = if let Some(i) = pools.iter().position(|p| p.gpu_id == gpu_id) {
        if pools[i].session == session {
            if !pools[i].io.is_null() {
                return pool_grant(session, pools[i].mode);
            }
            if pools[i].auto_off {
                return (0, PtVidmemMode::Off);
            }
            return fail(6);
        }
        if !pools[i].io.is_null() {
            // An active pool of an earlier session: every GSP teardown path retires the pool
            // first, so this is only a guard. Both locks are held here.
            pt_pool_retire(&mut pools[i], false);
        }
        i
    } else if let Some(i) = pools
        .iter()
        .position(|p| p.gpu_id == 0)
        .or_else(|| pools.iter().position(|p| p.io.is_null()))
    {
        i
    } else {
        return fail(2);
    };
    // bar1_store_probe=1 (diag 0x00a7, uvm_node.c): uncached stores while no mapping of the chunk
    // exists, then write-combined ones through the pool's own mapping, before any page is used.
    let probe = nv_rs_uvm_bar1_store_probe() == 1;
    let hypervisor = auto && nv_rs_uvm_hypervisor_present();
    let rule = AutoRule::of(request, gpu_id);
    // Auto under a hypervisor is 0 whatever a probe would read (and `uvm_pt_vidmem=4` on a chip
    // but GA100): without bar1_store_probe=1 it decides here, before any carve or BAR1 store.
    // Only the fb_carve_top_down placebo is still carved and mapped, unprobed, below.
    let mut decided = None;
    if auto && !rule.probes(hypervisor, probe) {
        let d = pt_pool_auto_report_unprobed(gpu_id, hypervisor, rule, true);
        if !rmapi_node::fb_carve_top_down_on(gpu_id) {
            pt_pool_note_auto_off(&mut pools[slot], gpu_id, session);
            nv_rs_gsp_diag(PT_DIAG_POOL_CREATE, u64::from(gpu_id), 0, 0, rule.diag_bits(d));
            return (0, PtVidmemMode::Off);
        }
        decided = Some(d);
    }
    let Some(fb_base) =
        rmapi_node::pt_pool_fb_alloc(gpu_id, pt_pool::PT_POOL_BYTES, pt_pool::PT_POOL_ALIGN)
    else {
        if auto {
            let reported = decided.is_some();
            pt_pool_auto_unprobed(gpu_id, hypervisor, rule, session, &mut pools[slot], reported);
        }
        return fail(3);
    };
    let mut bar1_phys = 0u64;
    let mut bar1_size = 0u64;
    let io_phys = if nv_rs_rmapi_gpu_bar1(gpu_id, &mut bar1_phys, &mut bar1_size) == 0
        && pt_pool::fits_bar1(fb_base, pt_pool::PT_POOL_BYTES, bar1_size)
    {
        bar1_phys.checked_add(fb_base)
    } else {
        None
    };
    let Some(io_phys) = io_phys else {
        rmapi_node::pt_pool_fb_free(gpu_id, fb_base);
        if auto {
            let reported = decided.is_some();
            pt_pool_auto_unprobed(gpu_id, hypervisor, rule, session, &mut pools[slot], reported);
        }
        return fail(4);
    };
    if probe && nv_rs_uvm_pt_bar1_probe_uc(io_phys) < 0 {
        rmapi_node::pt_pool_fb_free(gpu_id, fb_base);
        if auto {
            let reported = decided.is_some();
            pt_pool_auto_unprobed(gpu_id, hypervisor, rule, session, &mut pools[slot], reported);
        } else {
            pt_pool_note_failed(&mut pools[slot], gpu_id, session);
        }
        return fail(7);
    }
    let io = nv_rs_uvm_pt_ioremap(io_phys, pt_pool::PT_POOL_BYTES);
    let wc_bus_lost = if probe {
        nv_rs_uvm_pt_bar1_probe_wc(io, gpu_id) < 0
    } else {
        false
    };
    if io.is_null() {
        rmapi_node::pt_pool_fb_free(gpu_id, fb_base);
        if auto {
            let reported = decided.is_some();
            pt_pool_auto_unprobed(gpu_id, hypervisor, rule, session, &mut pools[slot], reported);
        }
        return fail(5);
    }
    if wc_bus_lost {
        nv_rs_uvm_pt_iounmap(io);
        rmapi_node::pt_pool_fb_free(gpu_id, fb_base);
        if auto {
            let reported = decided.is_some();
            pt_pool_auto_unprobed(gpu_id, hypervisor, rule, session, &mut pools[slot], reported);
        } else {
            pt_pool_note_failed(&mut pools[slot], gpu_id, session);
        }
        return fail(7);
    }
    let mut mode = mode;
    let mut auto_bits = 0u64;
    if auto {
        let decision = match decided {
            Some(d) => d,
            None => pt_pool_auto_decide(gpu_id, hypervisor, rule, io),
        };
        mode = decision.mode;
        auto_bits = rule.diag_bits(decision);
        if !mode.is_enabled() && !rmapi_node::fb_carve_top_down_on(gpu_id) {
            // Sysmem page tables for this session: the chunk goes back, the slot remembers.
            nv_rs_uvm_pt_iounmap(io);
            rmapi_node::pt_pool_fb_free(gpu_id, fb_base);
            pt_pool_note_auto_off(&mut pools[slot], gpu_id, session);
            nv_rs_gsp_diag(PT_DIAG_POOL_CREATE, u64::from(gpu_id), fb_base, 0, auto_bits);
            return (0, PtVidmemMode::Off);
        }
    }
    let p = &mut pools[slot];
    p.gpu_id = gpu_id;
    p.session = session;
    p.fb_base = fb_base;
    p.io = io;
    p.pages.reset();
    p.full_noted = false;
    p.hwm = 0;
    p.fallbacks = 0;
    p.flushed_at = 0;
    p.io_total = PtIoCounts {
        stores: 0,
        zeroed: 0,
        readbacks: 0,
        drains: 0,
        ns: 0,
    };
    p.mode = mode;
    p.auto_off = false;
    nv_rs_gsp_diag(
        PT_DIAG_POOL_CREATE,
        u64::from(gpu_id),
        fb_base,
        pt_pool::PT_POOL_BYTES,
        u64::from(mode as u32) | (u64::from(!mode.is_enabled() as u32) << 4) | auto_bits,
    );
    #[cfg(not(nv_rs_edu_guest))]
    if mode.is_enabled() && crate::ce_pt::enabled() {
        if let Some((test_fb, test_io)) = pt_pool_alloc_unzeroed(gpu_id, session) {
            let init_res = crate::ce_pt::init_for_pool(gpu_id, session, test_fb, test_io);
            if init_res != crate::ce_pt::InitOutcome::FailedUnconfirmed {
                pt_pool_free(gpu_id, session, test_fb);
            }
        }
    }
    pool_grant(session, mode)
}

/// `uvm_pt_vidmem=3`: probes the fresh chunk mapped at `io` (`nv_rs_uvm_pt_probe_light`, which
/// leaves it zeroed), applies `pt_pool::resolve_auto` and reports the decision (log line,
/// diag 0x00a7 line 4, the `uvm_pt_vidmem_resolved` status). `uvm_pt_vidmem=4`
/// ([`AutoRule::MedianGa100`]): `nv_rs_uvm_pt_probe_rounds` (also leaving it zeroed) and
/// `pt_pool::resolve_auto_median` instead ([`pt_pool_auto_median_report`]).
///
/// # Safety
/// Caller holds both locks (pool creation) and `io` maps the chunk no page was handed out of.
#[inline(never)]
unsafe fn pt_pool_auto_decide(
    gpu_id: u32,
    hypervisor: bool,
    rule: AutoRule,
    io: *mut c_void,
) -> pt_pool::AutoDecision {
    if let AutoRule::MedianGa100 { ga100 } = rule {
        let mut probe = pt_pool::MedianProbe {
            ran: true,
            skipped: false,
            stores: pt_pool::AUTO_PROBE_STORES,
            rounds_run: pt_pool::AUTO_MEDIAN_ROUNDS,
            ..pt_pool::MedianProbe::NONE
        };
        probe.canary_ok = nv_rs_uvm_pt_probe_rounds(
            io,
            probe.round_ns.as_mut_ptr(),
            pt_pool::AUTO_MEDIAN_ROUNDS,
        ) == 1;
        return pt_pool_auto_median_report(gpu_id, ga100, hypervisor, &probe);
    }
    let mut best_ns = 0u64;
    let canary_ok = nv_rs_uvm_pt_probe_light(io, &mut best_ns) == 1;
    pt_pool_auto_report(
        gpu_id,
        hypervisor,
        pt_pool::AutoProbe {
            ran: true,
            skipped: false,
            stores: pt_pool::AUTO_PROBE_STORES,
            best_ns,
            canary_ok,
        },
    )
}

/// `uvm_pt_vidmem=3` or `4` when the session's chunk could not be carved or mapped (pool
/// creation reasons 3 to 5): a decision of 0 as well (`auto_reason::NO_PROBE`, plus the
/// hypervisor bit when it applies), reported as a probed one is, and remembered in slot `p` so
/// that the session's later trees neither carve again nor leave `uvm_pt_vidmem_resolved`
/// undecided. `reported`: the decision was taken and reported before the carve (a hypervisor,
/// or with `4` a chip but GA100, without `bar1_store_probe=1`, whose placebo chunk then
/// failed), so it is only remembered.
///
/// # Safety
/// Caller holds both locks (pool creation); `p` holds no live pool.
#[inline(never)]
unsafe fn pt_pool_auto_unprobed(
    gpu_id: u32,
    hypervisor: bool,
    rule: AutoRule,
    session: u64,
    p: &mut VidPtPool,
    reported: bool,
) {
    if !reported {
        pt_pool_auto_report_unprobed(gpu_id, hypervisor, rule, false);
    }
    pt_pool_note_auto_off(p, gpu_id, session);
}

/// Reports an auto decision taken with no probe of a chunk: `skipped`, none was wanted
/// ([`AutoRule::probes`] false: `auto_reason::SKIPPED`), else none could be had
/// (`auto_reason::NO_PROBE`).
///
/// # Safety
/// Caller holds both locks (pool creation).
unsafe fn pt_pool_auto_report_unprobed(
    gpu_id: u32,
    hypervisor: bool,
    rule: AutoRule,
    skipped: bool,
) -> pt_pool::AutoDecision {
    match rule {
        AutoRule::Fastest => {
            let probe = pt_pool::AutoProbe {
                ran: false,
                skipped,
                stores: 0,
                best_ns: 0,
                canary_ok: false,
            };
            pt_pool_auto_report(gpu_id, hypervisor, probe)
        }
        AutoRule::MedianGa100 { ga100 } => {
            let probe = pt_pool::MedianProbe { skipped, ..pt_pool::MedianProbe::NONE };
            pt_pool_auto_median_report(gpu_id, ga100, hypervisor, &probe)
        }
    }
}

/// Applies `pt_pool::resolve_auto_median` to `probe` and reports the `uvm_pt_vidmem=4`
/// decision: the log line (which names `uvm_pt_vidmem_resolved=N`, the median and the fastest
/// round), diag 0x00a7 line 6 and the `uvm_pt_vidmem_resolved` status.
///
/// # Safety
/// Caller holds both locks (pool creation).
unsafe fn pt_pool_auto_median_report(
    gpu_id: u32,
    ga100: bool,
    hypervisor: bool,
    probe: &pt_pool::MedianProbe,
) -> pt_pool::AutoDecision {
    let d = pt_pool::resolve_auto_median(ga100, hypervisor, probe);
    let median = probe.median_ns();
    let best = probe.best_ns();
    let rounds = probe.rounds().len() as u32;
    let stores = if rounds == 0 { 0 } else { probe.stores };
    nv_rs_uvm_pt_auto_median_log(gpu_id, d.mode as u32, d.reasons, median, best, stores, rounds);
    nv_rs_uvm_pt_vidmem_resolved_set(d.mode as u32);
    nv_rs_gsp_diag(
        PT_DIAG_PROBE,
        (u64::from(gpu_id) << 32) | 6,
        median,
        best,
        u64::from(d.mode as u32)
            | (u64::from(d.reasons) << 8)
            | (u64::from(probe.canary_ok as u32) << 24)
            | (u64::from(hypervisor as u32) << 25)
            | (u64::from(ga100 as u32) << 26),
    );
    d
}

/// Applies `pt_pool::resolve_auto` to `probe` and reports the decision: the log line, diag
/// 0x00a7 line 4 and the `uvm_pt_vidmem_resolved` status.
///
/// # Safety
/// Caller holds both locks (pool creation).
unsafe fn pt_pool_auto_report(
    gpu_id: u32,
    hypervisor: bool,
    probe: pt_pool::AutoProbe,
) -> pt_pool::AutoDecision {
    let d = pt_pool::resolve_auto(hypervisor, probe);
    nv_rs_uvm_pt_auto_log(gpu_id, d.mode as u32, d.reasons, probe.best_ns, probe.stores);
    nv_rs_uvm_pt_vidmem_resolved_set(d.mode as u32);
    nv_rs_gsp_diag(
        PT_DIAG_PROBE,
        (u64::from(gpu_id) << 32) | 4,
        probe.best_ns,
        u64::from(probe.canary_ok as u32) | (u64::from(hypervisor as u32) << 1),
        u64::from(d.mode as u32) | (u64::from(d.reasons) << 8),
    );
    d
}

/// Slot `p` remembers that `uvm_pt_vidmem=3` gave `session` of `gpu_id` sysmem page tables:
/// the session's later trees get sysmem pages with no new probe, chunk or diag line.
fn pt_pool_note_auto_off(p: &mut VidPtPool, gpu_id: u32, session: u64) {
    p.gpu_id = gpu_id;
    p.session = session;
    p.fb_base = 0;
    p.io = ptr::null_mut();
    p.pages.reset();
    p.full_noted = false;
    p.mode = PtVidmemMode::Off;
    p.auto_off = true;
}

/// Slot `p` remembers a terminal pool-init failure (such as diagnostic probe bus loss in fixed
/// mode) so subsequent trees in `session` fall back to sysmem with zero further BAR1 MMIO.
fn pt_pool_note_failed(p: &mut VidPtPool, gpu_id: u32, session: u64) {
    p.gpu_id = gpu_id;
    p.session = session;
    p.fb_base = 0;
    p.io = ptr::null_mut();
    p.pages.reset();
    p.full_noted = false;
    p.mode = PtVidmemMode::Off;
    p.auto_off = false;
}

/// Most pool pages in use at once in any pool since load: the `uvm_pt_pool_hwm` status
/// (uvm_node.c), which [`pt_pool_note_in_use`] raises. Guarded by `nv_rs_uvm_lock`.
static mut PT_POOL_HWM: u32 = 0;

/// A pool now has `in_use` pages handed out: past the since-load mark, the mark and the
/// `uvm_pt_pool_hwm` status rise (one C call per new mark, at most `PT_POOL_PAGES` per load).
/// Caller holds `nv_rs_uvm_lock`.
#[inline]
fn pt_pool_note_in_use(in_use: u32) {
    let hwm = unsafe { &mut *ptr::addr_of_mut!(PT_POOL_HWM) };
    if in_use > *hwm {
        *hwm = in_use;
        unsafe { nv_rs_uvm_pt_pool_hwm_note(in_use) };
    }
}

/// A zeroed page of the pool: `(FB address, __iomem address)`. `None` when the pool is gone
/// or full (the caller falls back to sysmem). Caller holds `nv_rs_uvm_lock`.
fn pt_pool_alloc(gpu_id: u32, session: u64) -> Option<(u64, *mut c_void)> {
    let p = pt_pool_active(gpu_id, session)?;
    let Some(index) = p.pages.alloc() else {
        p.fallbacks = p.fallbacks.saturating_add(1);
        if !p.full_noted {
            p.full_noted = true;
            unsafe { nv_rs_uvm_pt_pool_full_once(gpu_id, p.fb_base, p.pages.in_use()) };
            unsafe {
                nv_rs_gsp_diag(
                    PT_DIAG_POOL_FULL,
                    u64::from(gpu_id),
                    p.fb_base,
                    u64::from(p.pages.in_use()),
                    0,
                )
            };
        }
        return None;
    };
    let io_page = unsafe {
        p.io
            .cast::<u8>()
            .add(index as usize * pt_pool::PT_PAGE_BYTES as usize)
            .cast::<c_void>()
    };
    // Zeroed (and drained, wmb) before any PDE can point at it.
    unsafe { nv_rs_uvm_pt_io_zero(io_page) };
    pt_pool_note_zero();
    let in_use = p.pages.in_use();
    if in_use > p.hwm {
        p.hwm = in_use;
    }
    pt_pool_note_in_use(in_use);
    Some((pt_pool::page_addr(p.fb_base, index), io_page))
}

/// Snapshot per-GPU page-table pool telemetry (`in_use`, `hwm`, `cap`, `fallbacks`) for every
/// populated `VID_PT_POOLS` slot (`gpu_id != 0`). Caller holds `nv_rs_uvm_lock`.
#[no_mangle]
pub extern "C" fn nv_rs_uvm_pt_pool_stats_read(
    out_gpu: *mut u32,
    out_vals: *mut u64,
    cap: u32,
) -> u32 {
    if out_gpu.is_null() || out_vals.is_null() || cap == 0 {
        return 0;
    }
    let pools = unsafe { &*ptr::addr_of!(VID_PT_POOLS) };
    let mut n: u32 = 0;
    for p in pools.iter() {
        if p.gpu_id == 0 {
            continue;
        }
        if n >= cap {
            break;
        }
        let idx = n as usize;
        unsafe {
            *out_gpu.add(idx) = p.gpu_id;
            let base = out_vals.add(idx * 4);
            *base.add(0) = u64::from(p.pages.in_use());
            *base.add(1) = u64::from(p.hwm);
            *base.add(2) = u64::from(pt_pool::PT_POOL_PAGES);
            *base.add(3) = p.fallbacks;
        }
        n += 1;
    }
    n
}

/// Allocates a pool page WITHOUT BAR1 zeroing (`uvm_pt_ce_write=1`). Caller MUST overwrite
/// all 4,096 bytes in VRAM before any PDE points at it. Caller holds `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[cfg(test)]
static TEST_PT_POOL_UNZEROED_ALLOCS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

fn pt_pool_alloc_unzeroed(gpu_id: u32, session: u64) -> Option<(u64, *mut c_void)> {
    #[cfg(test)]
    TEST_PT_POOL_UNZEROED_ALLOCS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
    let p = pt_pool_active(gpu_id, session)?;
    let Some(index) = p.pages.alloc() else {
        p.fallbacks = p.fallbacks.saturating_add(1);
        if !p.full_noted {
            p.full_noted = true;
            unsafe { nv_rs_uvm_pt_pool_full_once(gpu_id, p.fb_base, p.pages.in_use()) };
            unsafe {
                nv_rs_gsp_diag(
                    PT_DIAG_POOL_FULL,
                    u64::from(gpu_id),
                    p.fb_base,
                    u64::from(p.pages.in_use()),
                    0,
                )
            };
        }
        return None;
    };
    let io_page = unsafe {
        p.io
            .cast::<u8>()
            .add(index as usize * pt_pool::PT_PAGE_BYTES as usize)
            .cast::<c_void>()
    };
    let in_use = p.pages.in_use();
    if in_use > p.hwm {
        p.hwm = in_use;
    }
    pt_pool_note_in_use(in_use);
    Some((pt_pool::page_addr(p.fb_base, index), io_page))
}

/// Returns a page to its pool; nothing happens once the pool is gone. Caller holds
/// `nv_rs_uvm_lock`.
fn pt_pool_free(gpu_id: u32, session: u64, fb_addr: u64) {
    if let Some(p) = pt_pool_active(gpu_id, session) {
        if let Some(index) = pt_pool::page_index(p.fb_base, fb_addr) {
            p.pages.free(index);
        }
    }
}

/// Posted-write flush of the pool mapping (`nv_rs_uvm_pt_io_flush`). Caller holds
/// `nv_rs_uvm_lock`.
fn pt_pool_sync(gpu_id: u32, session: u64, io: &PtIoCells) {
    if let Some(p) = pt_pool_active(gpu_id, session) {
        let writes = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
        unsafe { nv_rs_uvm_pt_io_flush(p.io) };
        p.flushed_at = writes;
        pt_io_note_drain();
        pt_io_attribute(io, &mut p.io_total);
    }
}

/// A sync drained the pool mapping: one drain and one BAR1 read-back.
#[inline]
fn pt_io_note_drain() {
    let pending = unsafe { &mut *ptr::addr_of_mut!(PT_IO_PENDING) };
    pending.drains = pending.drains.wrapping_add(1);
    pending.readbacks = pending.readbacks.wrapping_add(1);
}

/// [`pt_pool_sync`] for a `leaf_4k_sysmem` tree: drains and reads back only when a store
/// reached a pool since this pool's last such drain (`pt_pool::pool_flush_needed`). Any store
/// to this pool after that drain raised `PT_POOL_WRITES`, so a skipped read-back never leaves
/// one of them unflushed. Caller holds `nv_rs_uvm_lock`.
fn pt_pool_sync_if_written(gpu_id: u32, session: u64, io: &PtIoCells) {
    if let Some(p) = pt_pool_active(gpu_id, session) {
        let writes = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
        if pt_pool::pool_flush_needed(true, writes, p.flushed_at) {
            unsafe { nv_rs_uvm_pt_io_flush(p.io) };
            p.flushed_at = writes;
            pt_io_note_drain();
        }
        pt_io_attribute(io, &mut p.io_total);
    }
}

fn pt_pool_in_use(gpu_id: u32, session: u64) -> u32 {
    pt_pool_active(gpu_id, session).map_or(0, |p| p.pages.in_use())
}

/// Retires an active pool while BAR1 is still in physical mode and GSP-RM still runs. Trees
/// that hold pool pages (normally none: UVM trees go before GSP teardown) get those pages
/// zeroed and the GPU TLBs invalidated, so the GPU reaches nothing through them; the pages
/// are then abandoned (no CPU access, never freed) and the tree is marked dead. Sysmem pages
/// of such a tree stay as they are, so later unmaps still clear PTEs in them. The mapping goes,
/// and the chunk returns to `GSP_FB_ALLOC` unless an abandoned page may still be a registered
/// root (then it stays allocated rather than being handed out again). `session_end`: the
/// pool's GSP session is ending (`nv_rs_uvm_pt_pool_shutdown_locked`), so with `vram_scrub` on
/// the whole chunk is zeroed through the pool mapping first: its free pages still hold
/// page-table entries of the session's processes (stock frees page tables through PMA, which
/// scrubs them), and the unload VRAM scrub does not walk kernel chunks. Not for the guard in
/// `pt_pool_ensure`: an earlier session's chunk may belong to someone else by then.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock`.
#[inline(never)]
unsafe fn pt_pool_retire(p: &mut VidPtPool, session_end: bool) {
    #[cfg(not(nv_rs_edu_guest))]
    let _ = crate::ce_pt::teardown_for_pool(p.gpu_id, p.session);
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    let mut dead_trees = 0u64;
    let mut abandoned = 0u64;
    for tree in trees.iter_mut() {
        if !tree.active || tree.gpu_id != p.gpu_id || tree.pt_session != p.session {
            continue;
        }
        tree.pt_session = 0;
        tree.set_pt_mode(PtVidmemMode::Off);
        if tree.vid_pages.get() == 0 {
            continue;
        }
        for page in tree.pages.iter() {
            let cpu = page.cpu.get();
            if page.is_video.get() && !cpu.is_null() {
                nv_rs_uvm_pt_io_zero(cpu);
                page.cpu.set(ptr::null_mut());
                abandoned += 1;
            }
        }
        tree.dead = true;
        dead_trees += 1;
    }
    if abandoned != 0 {
        nv_rs_uvm_pt_io_flush(p.io);
        // pdb_phys == 0 forces ALL_PDB | ALL_VA across every VA space on this GPU.
        rmapi_node::flush_gpu_tlb_aperture(p.gpu_id, 0, false);
        p.io_total.zeroed = p.io_total.zeroed.wrapping_add(abandoned);
        p.io_total.drains = p.io_total.drains.wrapping_add(1);
        p.io_total.readbacks = p.io_total.readbacks.wrapping_add(1);
    }
    if session_end && rmapi_node::fb_scrub_enabled() {
        // Every tree on the pool is dead and its live pages are zero already: no page of the
        // chunk is reachable any more. The readback of the zeroing must return zero.
        let zeroed = nv_rs_fb_scrub_zero(p.io, pt_pool::PT_POOL_BYTES) == 0;
        rmapi_node::fb_scrub_note_pool_chunk(p.gpu_id, p.fb_base, pt_pool::PT_POOL_BYTES, zeroed);
    }
    nv_rs_uvm_pt_iounmap(p.io);
    p.io = ptr::null_mut();
    let in_use = p.pages.in_use();
    let returned = in_use == 0 && rmapi_node::pt_pool_fb_free(p.gpu_id, p.fb_base);
    nv_rs_gsp_diag(
        PT_DIAG_POOL_SHUTDOWN,
        u64::from(p.gpu_id),
        p.fb_base,
        (u64::from(in_use) << 32) | abandoned,
        (dead_trees << 1) | u64::from(returned as u32),
    );
    let total = p.io_total;
    pt_io_emit(
        PT_DIAG_POOL_IO,
        (u64::from(p.gpu_id) << 32) | u64::from(session_end as u32),
        &total,
        total.drains,
    );
    p.pages.reset();
    p.fb_base = 0;
    p.full_noted = false;
}

/// Retires the page-table pool of `gpu_id` (0: all) before GSP-RM teardown restores BAR1 or
/// the CPU-RM FB allocator is purged. No-op with `uvm_pt_vidmem=0`.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and none of `nv_rs_uvm_lock`, `rm_api`, the GSP RPC mutex or
/// `mmap_lock`.
pub(crate) unsafe fn pt_pool_shutdown(gpu_id: u32) {
    nv_rs_uvm_pt_pool_shutdown(gpu_id);
}

/// As [`pt_pool_shutdown`] for a caller holding none of the driver locks.
pub(crate) fn pt_pool_shutdown_unlocked(gpu_id: u32) {
    unsafe { nv_rs_uvm_pt_pool_shutdown_unlocked(gpu_id) };
}

/// Retires the page-table pools of `gpu_id` (0: all); see [`pt_pool_retire`]. For one GPU it
/// also marks the GPU's current GSP session as retired, pool or not, so that no pool is made
/// in it between this call and the session's teardown (a GSP-RM boot over a live session drops
/// both locks before `install` tears the old session down).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock` (uvm_node.c `nv_rs_uvm_pt_pool_shutdown`).
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_pt_pool_shutdown_locked(gpu_id: u32) {
    let pools = &mut *ptr::addr_of_mut!(VID_PT_POOLS);
    let mut i = 0usize;
    while i < MAX_VID_PT_POOLS {
        if !pools[i].io.is_null() && (gpu_id == 0 || pools[i].gpu_id == gpu_id) {
            pt_pool_retire(&mut pools[i], true);
        }
        i += 1;
    }
    if gpu_id == 0 {
        return;
    }
    let Some(session) = crate::gsp_bringup::physical_bar1_session(gpu_id) else {
        return;
    };
    let slot = pools
        .iter()
        .position(|p| p.gpu_id == gpu_id)
        .or_else(|| pools.iter().position(|p| p.gpu_id == 0))
        .or_else(|| pools.iter().position(|p| p.io.is_null()));
    if let Some(i) = slot {
        let p = &mut pools[i];
        if p.io.is_null() {
            p.gpu_id = gpu_id;
            p.session = session;
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn build_golden_page_tree(
    gpu_id: u32,
    maps: &[(u64, u64, u64, bool, u8)],
) -> Option<u64> {
    use nv_rs_core::rmapi::gsp_route::GoldenTreeBuildPlan;
    let reg = &mut *ptr::addr_of_mut!(GOLDEN_TREE_REG);
    let (slot, destroy_existing) = match reg.plan_build(gpu_id) {
        GoldenTreeBuildPlan::UseSlot {
            slot,
            destroy_existing,
        } => (slot, destroy_existing),
        GoldenTreeBuildPlan::Refused => return None,
    };
    let trees = &mut *ptr::addr_of_mut!(GOLDEN_PAGE_TREES);
    let tree = &mut trees[slot];
    if destroy_existing {
        tree.destroy();
    }
    // Sysmem only: this runs on the RM path without nv_rs_uvm_lock, which guards the pool,
    // and gsp_golden_setup_vas registers its root as SYSMEM_COH.
    let token = 0xdead_601d_0000_0000u64 | u64::from(gpu_id);
    if !tree.init(token, gpu_id, 0, PtVidmemMode::Off) {
        reg.abort_build(slot);
        return None;
    }
    tree.set_golden(true);
    let mut m = 0usize;
    while m < maps.len() {
        let (va, phys, size, is_video, kind) = maps[m];
        if size != 0 {
            let pages = size.div_ceil(PAGE_4K);
            // Honor explicit PTE kind directly so sysmem PITCH (0x00) is not
            // overwritten with default_pte_kind() (GENERIC_MEMORY 0x06).
            let pte_kind = u64::from(kind);
            let mut i = 0u64;
            while i < pages {
                if !tree.map_page_4k_kind(
                    va + i * PAGE_4K,
                    phys + i * PAGE_4K,
                    is_video,
                    Protection::ReadWriteAtomic,
                    is_video,
                    pte_kind,
                ) {
                    tree.destroy();
                    reg.abort_build(slot);
                    return None;
                }
                i += 1;
            }
        }
        m += 1;
    }
    reg.commit_build(slot, gpu_id);
    Some(tree.root_phys)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn mark_golden_page_tree_leaked(gpu_id: u32) {
    (&mut *ptr::addr_of_mut!(GOLDEN_TREE_REG)).mark_leaked(gpu_id);
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn destroy_golden_page_tree(gpu_id: u32) {
    let reg = &mut *ptr::addr_of_mut!(GOLDEN_TREE_REG);
    if let Some(slot) = reg.plan_destroy(gpu_id) {
        (&mut *ptr::addr_of_mut!(GOLDEN_PAGE_TREES))[slot].destroy();
        reg.commit_destroy(slot);
    }
}

/// Page-tree slots of the kernel CE scrubber channels (`ce_scrub.rs`), one per scrubber slot.
#[cfg(not(nv_rs_edu_guest))]
pub(crate) const SCRUB_PAGE_TREE_SLOTS: usize = 8;

/// Page trees of the kernel CE scrubber VA spaces. Like `GOLDEN_PAGE_TREE` they live on the RM
/// path (`nv_rs_rmapi_lock` only) and use sysmem pages only, never the VRAM pool.
#[cfg(not(nv_rs_edu_guest))]
static mut SCRUB_PAGE_TREES: [SysmemPageTree; SCRUB_PAGE_TREE_SLOTS] =
    [const { SysmemPageTree::new() }; SCRUB_PAGE_TREE_SLOTS];

/// Builds the page tree of scrubber `slot`: `bytes` of coherent sysmem at DMA address `phys`
/// mapped at `va` in 4 KiB pages, read-write, uncached (`VOL`, as the golden tree maps sysmem).
/// Any earlier tree of `slot` is freed first, so the caller must know the GPU can no longer
/// walk it. Returns the PDE3 root to register with `SET_PAGE_DIRECTORY` as SYSMEM_COH.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn build_scrub_page_tree(
    slot: usize,
    gpu_id: u32,
    va: u64,
    phys: u64,
    bytes: u64,
) -> Option<u64> {
    if slot >= SCRUB_PAGE_TREE_SLOTS || bytes == 0 || ((va | phys | bytes) & (PAGE_4K - 1)) != 0
    {
        return None;
    }
    let tree = &mut *ptr::addr_of_mut!(SCRUB_PAGE_TREES[slot]);
    tree.destroy();
    if !tree.init(0x5c5c_0000 | slot as u64, gpu_id, 0, PtVidmemMode::Off) {
        return None;
    }
    let kind = tree.default_pte_kind();
    let pages = bytes / PAGE_4K;
    let mut i = 0u64;
    while i < pages {
        if !tree.map_page_4k_kind(
            va + i * PAGE_4K,
            phys + i * PAGE_4K,
            false,
            Protection::ReadWriteAtomic,
            false,
            kind,
        ) {
            tree.destroy();
            return None;
        }
        i += 1;
    }
    Some(tree.root_phys)
}

/// Invalidates the GPU TLB for scrubber `slot`'s page tree without freeing or reclaiming
/// any pages yet, allowing callers (e.g. GB202 `ce_scrub::destroy_channel`) to uphold the
/// TLB-before-L2-evict ordering invariant before invoking `flush_gpu_l2_sysmem` and only
/// freeing pages once the L2 evict succeeds.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn flush_scrub_page_tree_tlb(slot: usize) {
    if slot < SCRUB_PAGE_TREE_SLOTS {
        let tree = &*ptr::addr_of!(SCRUB_PAGE_TREES[slot]);
        debug_assert!(
            !tree.has_pending_free.get(),
            "scrub page tree must not hold pending-free pages before L2 evict"
        );
        tree.flush_tlb_for_destroy_inner(false);
    }
}

/// Frees scrubber `slot`'s page tree after [`flush_scrub_page_tree_tlb`] has already run
/// (skipping a duplicate TLB invalidate RPC).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and confirmed the GPU can no longer walk the tree.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn destroy_scrub_page_tree_after_tlb(slot: usize) {
    if slot < SCRUB_PAGE_TREE_SLOTS {
        (&mut *ptr::addr_of_mut!(SCRUB_PAGE_TREES[slot])).destroy_inner(true);
    }
}

/// Frees the page tree of scrubber `slot` (no-op when it holds none).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and knows the GPU can no longer walk the tree: GSP-RM
/// confirmed the free of the scrubber client, or the session that used it is gone.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn destroy_scrub_page_tree(slot: usize) {
    if slot < SCRUB_PAGE_TREE_SLOTS {
        (&mut *ptr::addr_of_mut!(SCRUB_PAGE_TREES[slot])).destroy();
    }
}

/// Gives up the page tree of scrubber `slot` without freeing its pages (no-op when it holds
/// none): the GPU may still walk it, because the GSP-RM teardown of its session could not verify
/// the stop. The pages stay allocated for good, as that session's DMA set does; the slot can
/// build a new tree.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn abandon_scrub_page_tree(slot: usize) {
    if slot < SCRUB_PAGE_TREE_SLOTS {
        (&mut *ptr::addr_of_mut!(SCRUB_PAGE_TREES[slot])).abandon();
    }
}

/// Page trees for the kernel CE page-table writer (`ce_pt.rs`), guarded by `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
static mut CE_PT_PAGE_TREES: [SysmemPageTree; crate::ce_pt::MAX_CE_PT_GPUS] = [
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
    SysmemPageTree::new(),
];

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn build_ce_pt_page_tree(
    slot: usize,
    gpu_id: u32,
    va: u64,
    phys: u64,
    bytes: u64,
) -> Option<u64> {
    if slot >= crate::ce_pt::MAX_CE_PT_GPUS
        || bytes == 0
        || ((va | phys | bytes) & (PAGE_4K - 1)) != 0
    {
        return None;
    }
    let tree = &mut *ptr::addr_of_mut!(CE_PT_PAGE_TREES[slot]);
    if tree.active {
        // M1: never destroy a still-active or kept CE PT page tree.
        return None;
    }
    if !tree.init(0x705c_0000 | slot as u64, gpu_id, 0, PtVidmemMode::Off) {
        return None;
    }
    let kind = tree.default_pte_kind();
    let pages = bytes / PAGE_4K;
    let mut i = 0u64;
    while i < pages {
        if !tree.map_page_4k_kind(
            va + i * PAGE_4K,
            phys + i * PAGE_4K,
            false,
            Protection::ReadWriteAtomic,
            false,
            kind,
        ) {
            tree.destroy();
            return None;
        }
        i += 1;
    }
    Some(tree.root_phys)
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn ce_pt_page_tree_root(slot: usize) -> Option<u64> {
    if slot < crate::ce_pt::MAX_CE_PT_GPUS {
        let root = (&*ptr::addr_of!(CE_PT_PAGE_TREES[slot])).root_phys;
        if root != 0 {
            return Some(root);
        }
    }
    None
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn destroy_ce_pt_page_tree(slot: usize) {
    if slot < crate::ce_pt::MAX_CE_PT_GPUS {
        (&mut *ptr::addr_of_mut!(CE_PT_PAGE_TREES[slot])).destroy();
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn abandon_ce_pt_page_tree(slot: usize) {
    if slot < crate::ce_pt::MAX_CE_PT_GPUS {
        (&mut *ptr::addr_of_mut!(CE_PT_PAGE_TREES[slot])).abandon();
    }
}

/// Entry point called by `uvm_node.c::nv_rs_uvm_ce_pt_abandon` under `nv_rs_rmapi_lock ->
/// nv_rs_uvm_lock` when GSP-RM teardown could not verify GPU stop (M1).
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_uvm_ce_pt_abandon_locked(gpu_id: u32) {
    #[cfg(not(nv_rs_edu_guest))]
    crate::ce_pt::abandon_tree_of_unstopped_gpu_locked(gpu_id);
    #[cfg(nv_rs_edu_guest)]
    let _ = gpu_id;
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
#[allow(dead_code)]
pub(crate) unsafe fn debug_walk_va(client: u32, gpu_id: u32, va: u64) {
    let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) else {
        nv_rs_gsp_diag(0x0060, 0xdead_0001, u64::from(client), u64::from(gpu_id), va);
        return;
    };
    let (i4, i3, i2, i1, i0, ip) = tree.va_indices(va);
    let pages = tree.pages.as_slice();
    if pages.is_empty() {
        nv_rs_gsp_diag(0x0060, 0xdead_0002, tree.token, tree.root_phys, va);
        return;
    }
    let rd64 = |idx: usize, byte_off: usize| -> u64 {
        let page = &pages[idx];
        let raw_cpu = page.cpu.get();
        let cpu = raw_cpu as *const u8;
        if cpu.is_null() || byte_off > 4088 {
            return 0xdead_bad0;
        }
        if page.is_video.get() {
            // Pool page: an __iomem address in the BAR1 mapping.
            nv_rs_uvm_pt_io_read64(raw_cpu, byte_off as u32)
        } else {
            ptr::read_volatile(cpu.add(byte_off) as *const u64)
        }
    };
    let e4 = if tree.mmu_v3 {
        rd64(0, usize::from(i4) * 8)
    } else {
        0
    };
    let mut e3 = 0u64;
    let mut e2 = 0u64;
    let mut e1 = 0u64;
    let mut e0_lo = 0u64;
    let mut e0_hi = 0u64;
    let mut pte = 0u64;
    let mut p3_i = 0usize;
    let mut p2_i = 0usize;
    let mut p1_i = 0usize;
    let mut p0_i = 0usize;
    let mut pt_i = 0usize;
    if let Some(p3) = tree.find_pde3(i4) {
        p3_i = p3;
        e3 = rd64(p3, usize::from(i3) * 8);
        if let Some(p2) = tree.find_child(p3, i3, PT_LEVEL_PDE2) {
            p2_i = p2;
            e2 = rd64(p2, usize::from(i2) * 8);
            if let Some(p1) = tree.find_child(p2, i2, PT_LEVEL_PDE1) {
                p1_i = p1;
                e1 = rd64(p1, usize::from(i1) * 8);
                if let Some(p0) = tree.find_child(p1, i1, PT_LEVEL_PDE0) {
                    p0_i = p0;
                    e0_lo = rd64(p0, usize::from(i0) * 16);
                    e0_hi = rd64(p0, usize::from(i0) * 16 + 8);
                    let ib = usize::from(mmu_v2::va_index_64k(va));
                    if let Some(big_pt) = tree.find_child(p0, i0, PT_LEVEL_PTE_64K) {
                        let big_pte = rd64(big_pt, ib * 8);
                        if big_pte != 0 {
                            pt_i = big_pt;
                            pte = big_pte;
                        }
                    }
                    if pte == 0 {
                        if let Some(pt) = tree.find_child(p0, i0, PT_LEVEL_PTE_4K) {
                            pt_i = pt;
                            pte = rd64(pt, usize::from(ip) * 8);
                        }
                    }
                }
            }
        }
    }
    let flags = u64::from(tree.is_turing_plus as u32) | (u64::from(tree.mmu_v3 as u32) << 1);
    nv_rs_gsp_diag(0x0060, tree.root_phys, e3, e2, e1);
    nv_rs_gsp_diag(0x0061, va, e0_lo, e0_hi, pte);
    nv_rs_gsp_diag(
        0x0062,
        ((pages.len() as u64) << 32) | flags,
        ((p2_i as u64) << 32) | (p1_i as u64),
        ((p0_i as u64) << 32) | (pt_i as u64),
        tree.token,
    );
    if tree.mmu_v3 {
        nv_rs_gsp_diag(0x0063, va, e4, p3_i as u64, tree.root_phys);
    }
}

/// The UVM file the current ioctl, mmap, close or release runs for (0 outside them).
#[inline]
fn current_owner() -> usize {
    unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) }
}

fn find_tree_mut(token: u64) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let owner = current_owner();
    trees
        .iter_mut()
        .find(|t| t.active && t.token == token && t.owner == owner)
}

fn find_tree(token: u64) -> Option<&'static SysmemPageTree> {
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    let owner = current_owner();
    trees
        .iter()
        .find(|t| t.active && t.token == token && t.owner == owner)
}

fn find_tree_by_client_and_gpu_mut(
    client: u32,
    gpu_id: u32,
) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let owner = current_owner();
    let mine = |t: &SysmemPageTree| t.active && t.owner == owner && (t.token >> 32) as u32 == client;
    if let Some(pos) = trees.iter().position(|t| mine(t) && t.gpu_id == gpu_id) {
        return Some(&mut trees.as_mut_slice()[pos]);
    }
    trees.iter_mut().find(|t| mine(t))
}

fn alloc_tree(token: u64, gpu_id: u32) -> Option<&'static mut SysmemPageTree> {
    let owner = current_owner();
    {
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        if let Some(pos) = trees
            .iter()
            .position(|t| t.active && t.token == token && t.owner == owner)
        {
            return Some(&mut trees.as_mut_slice()[pos]);
        }
    }
    // create_gpu_va_space, the only caller, runs under nv_rs_rmapi_lock and nv_rs_uvm_lock.
    // Before the tree table is borrowed again: retiring a stale pool walks the trees.
    let (pt_session, pt_mode) = unsafe { pt_pool_ensure(gpu_id) };
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        // Built in place: a pushed `SysmemPageTree::new()` temporary (176 bytes) would be
        // zero-filled with a `memset` call. All-zero bytes are `new()`
        // (tests::sysmem_page_tree_new_is_all_zero_bytes).
        unsafe { trees.push_zeroed()? }
    };
    let slice = trees.as_mut_slice();
    if slice[pos].init(token, gpu_id, pt_session, pt_mode) {
        slice[pos].owner = owner;
        // After init: the root is a directory, which the pool holds either way.
        slice[pos].set_leaf_4k_sysmem(pt_session != 0
            && pt_pool::leaf_4k_sysmem_from_param(unsafe { nv_rs_uvm_pt_4k_sysmem() }));
        Some(&mut slice[pos])
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct SemPage {
    phys: u64,
    cpu: *mut c_void,
}

struct SemPool {
    active: bool,
    owner: usize,
    base: u64,
    length: u64,
    /// Per-pool pages indexed directly by `(va - base) >> 12` for O(1) lookup.
    pages: KernelVec<SemPage>,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            active: false,
            owner: 0,
            base: 0,
            length: 0,
            pages: KernelVec::new(),
        }
    }

    fn free_pages(&mut self) {
        for slot in self.pages.iter() {
            if !slot.cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
            }
        }
        self.pages.clear_and_free();
        self.active = false;
        self.owner = 0;
        self.base = 0;
        self.length = 0;
    }

    #[inline]
    fn lookup_va(&self, va: u64, width: u64) -> Option<(&SemPage, u32)> {
        let (page_idx, page_off) = nv_rs_core::uvm::sem_pool::sem_pool_page_offset(
            self.base,
            self.length,
            self.pages.len(),
            va,
            width,
        )?;
        self.pages.as_slice().get(page_idx).map(|p| (p, page_off))
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
        }
    }

    fn find_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| p.active && p.owner == owner && p.base == base)
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        if base.checked_add(length).is_none() {
            return status::INVALID_ARGUMENT;
        }
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let pool_idx = if let Some(idx) = self.pools.iter().position(|p| !p.active) {
            idx
        } else {
            let Some(idx) = self.pools.push(SemPool::empty()) else {
                return status::NO_MEMORY;
            };
            idx
        };
        let pool = &mut self.pools.as_mut_slice()[pool_idx];
        pool.free_pages();
        for _ in 0..count {
            let mut phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                pool.free_pages();
                return status::NO_MEMORY;
            }
            if pool.pages.push(SemPage { phys, cpu }).is_none() {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
                pool.free_pages();
                return status::NO_MEMORY;
            }
        }
        pool.active = true;
        pool.owner = owner;
        pool.base = base;
        pool.length = length;
        status::OK
    }

    fn free(&mut self, owner: usize, base: u64) {
        if let Some(pool_idx) = self.find_pool(owner, base) {
            self.pools.as_mut_slice()[pool_idx].free_pages();
        }
    }

    fn free_all_for_owner(&mut self, owner: usize) {
        for pool in self.pools.iter_mut() {
            if pool.active && pool.owner == owner {
                pool.free_pages();
            }
        }
    }

    fn destroy_all(&mut self) {
        for pool in self.pools.iter_mut() {
            pool.free_pages();
        }
        self.pools.clear_and_free();
    }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
struct KernelUvmBackend;

impl Backend for KernelUvmBackend {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        _rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        let (minor, gpu_id) =
            unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }.unwrap_or((0, 0));
        if gpu_id != 0 {
            if let Some(family) = unsafe { rmapi_node::gpu_arch_family(gpu_id) } {
                use nv_rs_core::gpu::chip_arch::ArchFamily;
                match family {
                    ArchFamily::Hopper => return Ok(Ok(GpuProperties::hopper(minor, *uuid))),
                    ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin => {
                        return Ok(Ok(GpuProperties::blackwell(minor, *uuid)));
                    }
                    _ => {}
                }
            }
            if unsafe { rmapi_node::gpu_is_gsp_rm(gpu_id) } {
                return Ok(Ok(GpuProperties::ampere_ga100(minor, *uuid)));
            }
        }
        Ok(Ok(GpuProperties::volta(minor, *uuid)))
    }

    fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
        Ok(())
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<u64, NvStatus>, Unavailable> {
        // The page directory is set on, and later unset from, this client's 0x90f1 object.
        if !unsafe { rmapi_node::uvm_client_owned_by_fd(rm.control_fd, rm.client) } {
            return Ok(Err(status::INVALID_CLIENT));
        }
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) }.unwrap_or(0);
        // The tree is built for one GPU and its root goes to the GPU of the RM VA space object
        // (set_page_directory), while map_channel_resource and map_external key what they write
        // by the tree's GPU: the two must be the same GPU, as stock nvGpuOpsDupAddressSpace
        // requires (OTHER_DEVICE_FOUND). Otherwise GPU X would walk FB offsets of GPU A
        // A UVM GPU id that names no GPU gets no tree.
        if gpu_id == 0 {
            return Ok(Err(status::INVALID_DEVICE));
        }
        if unsafe { rmapi_node::uvm_vaspace_gpu(rm.client, rm.object) }.is_some_and(|g| g != gpu_id) {
            return Ok(Err(status::OTHER_DEVICE_FOUND));
        }
        if alloc_tree(token, gpu_id).is_none() {
            return Ok(Err(status::NO_MEMORY));
        }
        Ok(Ok(token))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if tree.root_phys == 0 || tree.dead {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        // The root's real aperture, as stock passes `aperture == UVM_APERTURE_VID`
        // (uvm_va_space.c:1394-1397); its zeroing and PDEs reach the GPU first.
        let root_video = tree.root_is_video();
        tree.sync_pt_writes();
        let st = unsafe {
            rmapi_node::set_vaspace_page_directory_full(
                client,
                handle,
                Some(tree.root_phys),
                tree.root_entries(),
                !root_video,
            )
        };
        if tree.pt_session != 0 {
            let total = tree.pages.len() as u64;
            let vid = tree.vid_pages.get();
            unsafe {
                nv_rs_gsp_diag(
                    PT_DIAG_TREE_ROOT,
                    (u64::from(tree.gpu_id) << 32)
                        | (u64::from(tree.leaf_4k_sysmem() as u32) << 3)
                        | (u64::from(tree.pt_mode() as u32) << 1)
                        | u64::from(root_video as u32),
                    tree.root_phys,
                    (u64::from(vid) << 32) | total.saturating_sub(u64::from(vid)),
                    (u64::from(pt_pool_in_use(tree.gpu_id, tree.pt_session)) << 32)
                        | u64::from(st.0),
                )
            };
        }
        Ok(st)
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let _ = unsafe { rmapi_node::set_vaspace_page_directory_full(client, handle, None, 0, true) };
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.destroy();
        }
        Ok(())
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        if !unsafe { rmapi_node::uvm_client_owned_by_fd(memory.control_fd, memory.client) } {
            return Ok(status::INVALID_CLIENT);
        }
        let Some((is_video, mem_gpu_id, token_or_vram, size, obj_pte_kind)) =
            (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) })
        else {
            return Ok(status::INVALID_ARGUMENT);
        };
        // The range checks RM applies before it hands out the PTEs (nv_gpu_ops.c:4363-4380):
        // offset inside the allocation, offset + length not past its end, both page-aligned.
        if let Err(st) = nv_rs_core::uvm::interface_dispatch::UvmInterfaceRegistry::
            external_alloc_range_pages(offset, length, size, PAGE_4K, PAGE_4K)
        {
            return Ok(st);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let is_peer_vram = is_video && tree.gpu_id != 0 && mem_gpu_id != tree.gpu_id;
        let (peer_mode, map_phys, peer_atomics) = if is_peer_vram {
            match unsafe { rmapi_node::resolve_peer_transport(tree.gpu_id, mem_gpu_id) } {
                Some(rmapi_node::PeerTransport::Mailbox { .. }) => {
                    let Some(peer_id) =
                        (unsafe { rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id) })
                    else {
                        return Ok(status::INVALID_STATE);
                    };
                    let Some(pa) = token_or_vram.checked_add(offset) else {
                        return Ok(status::INVALID_ARGUMENT);
                    };
                    (PeerPteMode::Mailbox(peer_id), pa, false)
                }
                Some(rmapi_node::PeerTransport::Bar1P2p {
                    dst_bar1_dma_base,
                    dst_bar1_bytes,
                    dst_usable_fb_base,
                    dst_usable_fb_bytes,
                    atomic_supported,
                }) => {
                    let Some(dma_start) = rmapi_node::PeerTransport::validate_bar1_range(
                        dst_bar1_dma_base,
                        dst_bar1_bytes,
                        dst_usable_fb_base,
                        dst_usable_fb_bytes,
                        token_or_vram,
                        offset,
                        length,
                    ) else {
                        unsafe {
                            rmapi_node::warn_peer_bar1_out_of_range(
                                mem_gpu_id,
                                token_or_vram.saturating_add(offset),
                                length,
                            );
                        }
                        return Ok(status::INVALID_ARGUMENT);
                    };
                    let mode = if tree.mmu_v3 {
                        let fam = unsafe { rmapi_node::gpu_arch_family(tree.gpu_id) }
                            .unwrap_or(nv_rs_core::gpu::chip_arch::ArchFamily::Blackwell2);
                        PeerPteMode::Bar1P2pV3(mmu_v3::bar1_p2p_aperture(fam))
                    } else {
                        PeerPteMode::Bar1P2pV2
                    };
                    (mode, dma_start, atomic_supported)
                }
                None => return Ok(status::INVALID_STATE),
            }
        } else {
            let Some(pa) = token_or_vram.checked_add(offset) else {
                return Ok(status::INVALID_ARGUMENT);
            };
            (PeerPteMode::Local, pa, true)
        };
        let pte_is_video = is_video && !is_peer_vram;
        let default_cached =
            unsafe { rmapi_node::lookup_memory_gpu_cacheable(memory.client, memory.object, pte_is_video) };
        let (mut prot, mut cached) = mmu_v2::decode_external_attrs(
            attributes.mapping_type,
            attributes.caching_type,
            default_cached,
        );
        // F3: matches external_ptes.rs:235-242 / nv_gpu_ops.c:3661-3667 for READ_ONLY handles.
        let mem_writable =
            unsafe { rmapi_node::lookup_memory_writable(memory.client, memory.object) };
        if !mem_writable {
            if attributes.mapping_type != 0 && attributes.mapping_type != 3 {
                return Ok(nv_rs_core::uvm::status::INVALID_ACCESS_TYPE);
            }
            prot = Protection::ReadOnly;
        }
        if is_peer_vram {
            cached = false;
            if !peer_atomics && matches!(prot, Protection::ReadWriteAtomic) {
                prot = Protection::ReadWrite;
            }
        }
        let is_turing_plus = tree.mmu_v3
            || tree.is_turing_plus
            || (tree.gpu_id != 0 && unsafe { rmapi_node::gpu_is_turing_or_later(tree.gpu_id) });
        let kind = if is_turing_plus {
            if attributes.format_type == 1 || obj_pte_kind == 0 || is_peer_vram {
                if tree.mmu_v3 {
                    mmu_v3::PTE_KIND_GENERIC_MEMORY
                } else {
                    mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING
                }
            } else {
                u64::from(obj_pte_kind)
            }
        } else if is_peer_vram {
            mmu_v2::PTE_KIND_PITCH
        } else if attributes.format_type == 1 {
            mmu_v2::PTE_KIND_GENERIC_16BX2
        } else {
            u64::from(obj_pte_kind)
        };
        let mut observe = false;
        let mut timed = false;
        let mut sysmem_stats = SysmemMapStats::default();
        let mut map_note = SysmemMapNote::default();
        if is_video {
            if !tree.map_contig_range(
                base,
                map_phys,
                length,
                true,
                peer_mode,
                prot,
                cached,
                kind,
            ) {
                let _ = tree.flush_tlb();
                return Ok(status::NO_MEMORY);
            }
        } else {
            let slp_large = unsafe { nv_rs_sysmem_large_pte() } == 2;
            let large = slp_large || unsafe { nv_rs_gsp_vmm_ipc() };
            let classify = unsafe { nv_rs_gsp_debug_enabled() };
            observe = slp_large || classify;
            // gsp_debug also times the PTE writes and the TLB flush (plan item 3.2).
            timed = classify;
            let t0 = if timed { unsafe { nv_rs_clock_ktime_ns() } } else { 0 };
            let start_page = offset / PAGE_4K;
            let st = tree.map_sysmem_windows(
                base,
                length,
                prot,
                cached,
                kind,
                large,
                classify,
                |first, out: &mut [u64]| unsafe {
                    nv_rs_rmapi_os_pages_phys(
                        token_or_vram,
                        start_page + first,
                        out.as_mut_ptr(),
                        out.len() as u64,
                    ) == 0
                },
                &mut sysmem_stats,
            );
            if st != status::OK {
                return Ok(st);
            }
            if timed {
                map_note.pte_ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(t0);
                spt_add(SPT_PTE_NS, map_note.pte_ns);
                spt_add(SPT_PTE_CALLS, 1);
            }
        }
        let retained =
            unsafe { rmapi_node::retain_memory_backing(is_video, mem_gpu_id, token_or_vram) };
        if is_video && !retained {
            tree.unmap_range(base, length);
            let _ = tree.flush_tlb();
            return Ok(status::INSUFFICIENT_RESOURCES);
        }
        let gpu_cached = !is_video && cached;
        if retained
            && !tree.record_ext_map(ExternalMapRef {
                base,
                length,
                is_video,
                gpu_cached,
                gpu_id: mem_gpu_id,
                backing: token_or_vram,
            })
        {
            tree.unmap_range(base, length);
            let flushed = tree.flush_tlb();
            if is_peer_vram && !flushed {
                unsafe {
                    rmapi_node::record_peer_vram_quarantine(
                        tree.gpu_id,
                        mem_gpu_id,
                        token_or_vram,
                        length,
                    );
                }
            } else {
                let safe_to_release = if gpu_cached && tree.gpu_id != 0 {
                    unsafe {
                        rmapi_node::flush_gpu_l2_sysmem(
                            tree.gpu_id,
                            crate::gsp_bringup::evict_reason::UVM_UNMAP,
                            token_or_vram as u32,
                        )
                    }
                } else {
                    true
                };
                if safe_to_release {
                    unsafe {
                        rmapi_node::release_memory_backing(is_video, mem_gpu_id, token_or_vram);
                    }
                }
            }
            return Ok(status::NO_MEMORY);
        }
        let t_flush = if timed { unsafe { nv_rs_clock_ktime_ns() } } else { 0 };
        if is_peer_vram {
            unsafe {
                rmapi_node::fb_taint_shared(
                    mem_gpu_id,
                    token_or_vram,
                    nv_rs_core::rmapi::gsp_route::FB_TAG_FOREIGN,
                );
            }
        }
        let _ = tree.flush_tlb();
        if timed {
            map_note.tlb_ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(t_flush);
            spt_add(SPT_TLB_NS, map_note.tlb_ns);
            spt_add(SPT_TLB_CALLS, 1);
        }
        unsafe {
            // Bit 33 records `gpu_cached` (VOL=0) alongside bit 32 `is_video` and bits 31..0 handle.
            nv_rs_gsp_diag(
                0x0039,
                (u64::from(gpu_cached as u32) << 33)
                    | (u64::from(is_video as u32) << 32)
                    | u64::from(memory.object),
                base,
                length,
                token_or_vram.wrapping_add(offset),
            );
        }
        if observe {
            map_note.wb = unsafe { nv_rs_rmapi_os_pages_chunk_eligible(token_or_vram) };
            note_sysmem_map(memory.object, base, length, &sysmem_stats, &map_note);
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn external_unmap_cuts_leaf(&self, gpu_va_space: u64, base: u64, length: u64) -> bool {
        if let Some(tree) = find_tree(gpu_va_space) {
            if !tree.active || tree.dead {
                return false;
            }
            let cuts = if tree.mmu_v3 {
                tree.range_cuts_live_leaf_mmu_v3(base, length)
            } else {
                mmu_v2::range_cuts_live_leaf(tree, base, length)
            };
            if cuts {
                // The caller refuses the unmap (INVALID_ADDRESS), as stock refuses a cut
                // through a big-page map (uvm_map_external.c:713-714).
                spt_add(SPT_REFUSED_CUTS, 1);
                unsafe {
                    nv_rs_gsp_diag(
                        SYSMEM_DIAG_REFUSED_CUT,
                        gpu_va_space,
                        base,
                        length,
                        u64::from(tree.mmu_v3),
                    )
                };
            }
            return cuts;
        }
        false
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.unmap_range(base, length);
            // Flush GPU TLB before dropping the backing reference so no GPU access can race
            // with VRAM/sysmem reclamation.
            let tlb_flushed = tree.flush_tlb();
            tree.release_ext_maps_in(base, length, tlb_flushed);
        }
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        // Bind and stop later act on this client's channel through the returned token.
        if !unsafe { rmapi_node::uvm_client_owned_by_fd(channel.control_fd, channel.client) } {
            return Ok(status::INVALID_CLIENT);
        }
        // The channel must run on the GPU of the VA space it is registered against, as stock
        // nvGpuOpsVerifyChannel requires (OTHER_DEVICE_FOUND): its resources are FB offsets and
        // context buffers of its own GPU, which in another GPU's tree would name that GPU's
        // VRAM. Checked before anything is retained or recorded.
        let Some(tree_gpu) = find_tree(gpu_va_space).map(|t| t.gpu_id) else {
            return Ok(status::INVALID_STATE);
        };
        match unsafe { rmapi_node::uvm_channel_gpu(channel.client, channel.object) } {
            None => return Ok(status::INVALID_CHANNEL),
            Some(g) if g == 0 || g != tree_gpu => return Ok(status::OTHER_DEVICE_FOUND),
            Some(_) => {}
        }
        // P0-4: For GSP-RM GA100 channels, fetch GR context buffers via 0x2080_1219.
        if let Some(retained) = unsafe {
            rmapi_node::retain_gsp_channel_resources(
                channel.client,
                channel.object,
                &mut out.resources,
            )
        } {
            // A buffer that could not be recorded fails the retain (NO_MEMORY): nothing of the
            // channel is retained and none of its descriptors reaches map_channel_resource.
            let (runlist_id, group_id, count) = match retained {
                Ok(r) => r,
                Err(st) => return Ok(st),
            };
            out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
            out.runlist_id = runlist_id;
            out.tsg = Some(group_id);
            out.resource_count = count;
            return Ok(status::OK);
        }
        let Some((runlist_id, group_id, _chid, _inst_addr, ctx_vram, ctx_size)) =
            (unsafe { rmapi_node::lookup_channel(channel.client, channel.object) })
        else {
            return Ok(status::INVALID_CHANNEL);
        };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if runlist_id == 0 && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        static mut UVM_CTX_PTES_BUF: [u64; 128] = [0u64; 128];
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::OK);
        };
        if resource.descriptor == 0 || resource.size == 0 {
            return Ok(status::OK);
        }
        if let Some((is_video, is_contig, kind, gpu_id, cli, ch, buf_type, psize, phys_base)) =
            unsafe { rmapi_node::lookup_gsp_ctx_buf(resource.descriptor, tree.gpu_id) }
        {
            let pte_kind = if kind == 0 {
                tree.default_pte_kind()
            } else {
                u64::from(kind)
            };
            if is_contig && phys_base != 0 {
                let aligned_len = resource.size.div_ceil(PAGE_4K) * PAGE_4K;
                // The mapping holds a reference on the VRAM it names until it is unmapped or
                // the tree goes, as stock's retain refcounts the context buffer memdescs (review
                //): a TSG freed while UVM still maps its MAIN, PM and PATCH buffers
                // leaves them allocated (GSP_FB_ALLOC defers the free) instead of handing them
                // to the next allocation. Buffers GSP_FB_ALLOC does not hold (GSP-RM's own) are
                // mapped as before.
                let pinned =
                    is_video && unsafe { rmapi_node::retain_memory_backing(true, gpu_id, phys_base) };
                if !tree.map_contig_range(
                    va,
                    phys_base,
                    aligned_len,
                    is_video,
                    PeerPteMode::Local,
                    Protection::ReadWriteAtomic,
                    is_video,
                    pte_kind,
                ) {
                    if pinned {
                        // No PTE of a partial mapping outlives the reference.
                        tree.unmap_range(va, aligned_len);
                    }
                    tree.flush_tlb();
                    if pinned {
                        unsafe { rmapi_node::release_memory_backing(true, gpu_id, phys_base) };
                    }
                    return Ok(status::NO_MEMORY);
                }
                if pinned
                    && !tree.record_ext_map(ExternalMapRef {
                        base: va,
                        length: aligned_len,
                        is_video: true,
                        gpu_cached: false,
                        gpu_id,
                        backing: phys_base,
                    })
                {
                    tree.unmap_range(va, aligned_len);
                    tree.flush_tlb();
                    unsafe { rmapi_node::release_memory_backing(true, gpu_id, phys_base) };
                    return Ok(status::NO_MEMORY);
                }
            } else {
                // Non-contiguous (or PA=0) GR ctx buffer: fetch backing chunks via 0x2080_0a28
                // and map each contiguous chunk at 2 MiB / 64 KiB / batched 4 KiB granularity.
                let chunk_sz = u64::from(psize).max(PAGE_4K);
                let mut first_page = 0u32;
                let mut mapped_bytes = 0u64;
                let ptes = unsafe { &mut *ptr::addr_of_mut!(UVM_CTX_PTES_BUF) };
                while mapped_bytes < resource.size {
                    let Some((n, no_more)) = (unsafe {
                        rmapi_node::fetch_gsp_ctx_buf_ptes(
                            gpu_id, cli, ch, buf_type, first_page, ptes,
                        )
                    }) else {
                        if mapped_bytes > 0 {
                            tree.unmap_range(va, mapped_bytes);
                            tree.flush_tlb();
                        }
                        return Ok(status::INVALID_STATE);
                    };
                    if n == 0 {
                        break;
                    }
                    let mut p = 0usize;
                    while p < n && mapped_bytes < resource.size {
                        let base_pa = ptes[p];
                        let rem_aligned = (resource.size - mapped_bytes).div_ceil(PAGE_4K) * PAGE_4K;
                        let seg_len = chunk_sz.min(rem_aligned);
                        if !tree.map_contig_range(
                            va + mapped_bytes,
                            base_pa,
                            seg_len,
                            is_video,
                            PeerPteMode::Local,
                            Protection::ReadWriteAtomic,
                            is_video,
                            pte_kind,
                        ) {
                            if mapped_bytes > 0 {
                                tree.unmap_range(va, mapped_bytes);
                            }
                            tree.flush_tlb();
                            return Ok(status::NO_MEMORY);
                        }
                        mapped_bytes += seg_len;
                        p += 1;
                    }
                    if no_more {
                        break;
                    }
                    first_page = first_page.saturating_add(n as u32);
                }
            }
            tree.flush_tlb();
            return Ok(status::OK);
        }
        // Not recorded for this GPU. Only a GPU without GSP-RM (GV100: retain_channel_into hands
        // UVM its group's GR context buffer from lookup_channel) gives UVM a raw VRAM offset.
        // On a GSP GPU every descriptor a retain returns is recorded (T2), so a miss has no
        // known aperture or backing (another GPU's record, or one dropped since): refuse it,
        // never map it as VRAM. Not session-gated alone, so a session that went away since the
        // retain still refuses. A tree of no GPU (gpu_id 0) refuses as well, whatever
        // gpu_is_gsp_rm(0) says, and so does any tree for a descriptor with bit 62 or
        // 63 set: GSP retains tag sysmem and synthetic descriptors so, and a GV100 FB offset
        // never has them.
        if tree.gpu_id == 0
            || tree.mmu_v3
            || tree.is_turing_plus
            || resource.descriptor & rmapi_node::GSP_CTX_DESC_TAGS != 0
            || unsafe { rmapi_node::gpu_is_gsp_rm(tree.gpu_id) }
        {
            unsafe {
                rmapi_node::warn_unrecorded_channel_resource(
                    tree.gpu_id,
                    resource.descriptor,
                    resource.size,
                )
            };
            return Ok(status::INVALID_STATE);
        }
        let aligned_len = (resource.size / PAGE_4K) * PAGE_4K;
        let kind = tree.default_pte_kind();
        if !tree.map_contig_range(
            va,
            resource.descriptor,
            aligned_len,
            true,
            PeerPteMode::Local,
            Protection::ReadWriteAtomic,
            true,
            kind,
        ) {
            tree.flush_tlb();
            return Ok(status::NO_MEMORY);
        }
        tree.flush_tlb();
        Ok(status::OK)
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let length = size - (size % PAGE_4K);
            tree.unmap_range(va, length);
            // TLB first, then the references map_channel_resource took.
            let tlb_flushed = tree.flush_tlb();
            tree.release_ext_maps_in(va, length, tlb_flushed);
        }
        Ok(())
    }

    fn bind_channel(
        &mut self,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        let (st, gpu_id) = unsafe { rmapi_node::bind_channel_context(client, handle, resources) };
        if let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) {
            // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB)
            // referenced by the saved golden context image into the client's V2 VA space.
            if !resources.is_empty() {
                let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
                for &(va, phys, size) in &globals {
                    if va != 0 && phys != 0 && size != 0 {
                        let pages = size / PAGE_4K;
                        for i in 0..pages {
                            let _ = tree.map_page_4k(
                                va + i * PAGE_4K,
                                phys + i * PAGE_4K,
                                true,
                                Protection::ReadWriteAtomic,
                                true,
                            );
                        }
                    }
                }
            }
            tree.flush_tlb();
        }
        Ok(st)
    }

    fn stop_channel(&mut self, channel: u64) -> Result<(), Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        unsafe { rmapi_node::stop_channel_context(client, handle) };
        Ok(())
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        _cached: bool,
    ) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let pool = &table.pools.as_slice()[pool_idx];
        // Medium #7 / L10: unconditionally map sysmem semaphore-pool pages VOL=1 (uncached
        // coherent sysmem). Stock `uvm_va_range_create_semaphore_pool` (`uvm_va_range.c:386-388`)
        // defaults `is_cacheable = false`, while an explicit owner GPU (`ForceCached`,
        // `uvm_va_range.c:443-452`) would map VOL=0 on stock; overriding `ForceCached` to VOL=1
        // here prevents dirty L2 lines from outliving `semaphore_pool_free` (which does not evict).
        for (idx, slot) in pool.pages.as_slice().iter().enumerate() {
            let va = base + (idx as u64) * PAGE_4K;
            if !tree.map_page_4k(va, slot.phys, false, protection, false) {
                return Ok(status::NO_MEMORY);
            }
        }
        tree.flush_tlb();
        Ok(status::OK)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base) {
            let length = table.pools.as_slice()[pool_idx].length;
            if let Some(tree) = find_tree_mut(gpu_va_space) {
                tree.unmap_range(base, length - (length % PAGE_4K));
                tree.flush_tlb();
            }
        }
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let pool = &table.pools.as_slice()[pool_idx];
        for (idx, slot) in pool.pages.as_slice().iter().enumerate() {
            let va = base + (idx as u64) * PAGE_4K;
            if unsafe { nv_rs_uvm_insert_page(vma, va, slot.cpu) } != 0 {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        table.free(owner, base);
        Ok(())
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let pages = length / PAGE_4K;
        for i in 0..pages {
            if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                return Ok(status::NO_MEMORY);
            }
        }
        tree.flush_tlb();
        Ok(status::OK)
    }

    fn can_enable_peer_access(&mut self, gpu_a: u8, gpu_b: u8) -> Result<bool, Unavailable> {
        let Some(ga) = (unsafe { rmapi_node::gpu_id_of_minor(gpu_a) }) else {
            return Ok(false);
        };
        let Some(gb) = (unsafe { rmapi_node::gpu_id_of_minor(gpu_b) }) else {
            return Ok(false);
        };
        let ab = unsafe { rmapi_node::resolve_peer_transport(ga, gb) };
        let ba = unsafe { rmapi_node::resolve_peer_transport(gb, ga) };
        Ok(ab.is_some() && ba.is_some())
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.unmap_range(base, length - (length % PAGE_4K));
            tree.flush_tlb();
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if length == 0 || !length.is_multiple_of(PAGE_4K) || length > MAX_MANAGED_BYTES {
            return Ok(status::NO_MEMORY);
        }
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active) {
            idx
        } else {
            let Some(idx) = table.push(ManagedRange::empty()) else {
                return Ok(status::NO_MEMORY);
            };
            idx
        };
        let pages = (length / PAGE_4K) as usize;
        let ptr_array = unsafe {
            nv_rs_uvm_kvzalloc(pages.saturating_mul(mem::size_of::<*mut c_void>()))
                .cast::<*mut c_void>()
        };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let phys_buf = unsafe { &mut *ptr::addr_of_mut!(UVM_PHYS_BATCH_BUF) };
        let pte_buf = unsafe { &mut *ptr::addr_of_mut!(UVM_MANAGED_PTE_BUF) };
        let mut allocated = 0usize;
        let mut failed = false;
        let mut i = 0usize;
        while i < pages {
            let va = base + (i as u64) * PAGE_4K;
            let rem = pages - i;
            let mut chunk = 0usize;
            let mut is_huge_2m = false;
            let mut huge_phys = 0u64;

            // Allocate a 2 MiB physically contiguous order-9 block (split to 512 order-0
            // pages) on 2 MiB-aligned VA spans so both CPU vm_insert_pages and GPU 2 MiB
            // PDE0 PTEs (eager or fault-mapped) fire without compound-page edge cases.
            if (va & (PAGE_2M - 1)) == 0 && rem >= 512 {
                let mut phys = 0u64;
                if unsafe { nv_rs_uvm_alloc_managed_2m(&mut phys, ptr_array.add(i)) } == 0 {
                    chunk = 512;
                    if phys != 0 && (phys & (PAGE_2M - 1)) == 0 {
                        is_huge_2m = true;
                        huge_phys = phys;
                    }
                }
            }
            if chunk == 0 {
                // Unaligned head/tail or order-9 fragmentation fallback, capped to the
                // current 2 MiB leaf boundary so write_pte_4k_batch stays in one table.
                let pages_to_2m = (((PAGE_2M - (va & (PAGE_2M - 1))) / PAGE_4K) as usize).min(512);
                let want = rem.min(pages_to_2m);
                let got =
                    unsafe { nv_rs_uvm_alloc_managed_pages(ptr_array.add(i), want as u32) } as usize;
                if got < want {
                    allocated = i + got;
                    failed = true;
                    break;
                }
                chunk = want;
            }
            allocated = i + chunk;
            if unsafe {
                nv_rs_uvm_insert_pages(vma, va, ptr_array.add(i) as *const *mut c_void, chunk as u32)
            } != 0
            {
                failed = true;
                break;
            }
            // Only the GPU VA spaces of the file that maps the range. Keep cached=false
            // (VOL=1) on sysmem-pinned managed pages for CPU/GPU coherence.
            if !on_demand {
                let mut phys_ready = false;
                for tree in trees.iter_mut() {
                    if !(tree.active && tree.owner == owner) {
                        continue;
                    }
                    let kind = tree.default_pte_kind();
                    if is_huge_2m {
                        let pte_2m = tree.encode_pte_2m(
                            huge_phys,
                            false,
                            Protection::ReadWriteAtomic,
                            false,
                            kind,
                        );
                        match tree.write_pte_2m(va, pte_2m) {
                            HugeMapResult::Mapped => continue,
                            HugeMapResult::NoMemory => {
                                failed = true;
                                break;
                            }
                            HugeMapResult::HasSubtable => {}
                        }
                    }
                    if !phys_ready {
                        for k in 0..chunk {
                            let cpu = unsafe { ptr::read(ptr_array.add(i + k)) };
                            phys_buf[k] = unsafe { nv_rs_uvm_cpu_to_phys(cpu) };
                        }
                        phys_ready = true;
                    }
                    for k in 0..chunk {
                        pte_buf[k] = tree.encode_pte_4k(
                            phys_buf[k],
                            false,
                            Protection::ReadWriteAtomic,
                            false,
                            kind,
                        );
                    }
                    if !tree.write_pte_4k_batch(va, &pte_buf[..chunk]) {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                break;
            }
            i += chunk;
        }
        if failed {
            // PTEs off and the TLBs flushed before any page goes back.
            if !on_demand && allocated > 0 {
                let clear_len = allocated as u64 * PAGE_4K;
                for tree in trees.iter_mut() {
                    if tree.active && tree.owner == owner {
                        tree.unmap_range(base, clear_len);
                        tree.flush_tlb();
                    }
                }
            }
            if allocated > 0 {
                unsafe {
                    nv_rs_uvm_free_managed_pages(ptr_array as *const *mut c_void, allocated as u32);
                }
            }
            unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
            return Ok(status::NO_MEMORY);
        }
        if !on_demand {
            for tree in trees.iter() {
                if tree.active && tree.owner == owner {
                    tree.flush_tlb();
                }
            }
        }
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            owner,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
        };
        if on_demand {
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = current_owner();
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        if let Some(slot) = table
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot);
        }
        Ok(())
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        for pool in table.pools.iter() {
            if pool.active && pool.owner == owner {
                if let Some((slot, page_off)) = pool.lookup_va(addr, 4) {
                    if !slot.cpu.is_null() {
                        unsafe { nv_rs_uvm_write32(slot.cpu, page_off, payload) };
                        return Ok(status::OK);
                    }
                    return Ok(status::INVALID_ADDRESS);
                }
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let owner = current_owner();
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let kind = tree.default_pte_kind();
        let aligned_len = length - (length % PAGE_4K);
        let mut cur = 0u64;
        let mut ret = status::OK;
        while cur < aligned_len {
            let va = base + cur;
            let Some(range) = table.iter().find(|r| {
                r.active
                    && r.owner == owner
                    && va >= r.base
                    && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                ret = status::INVALID_ADDRESS;
                break;
            };
            if let Some(aligned_va) =
                nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages)
            {
                if let Some(base_phys) = managed_range_2m_phys(range, aligned_va) {
                    let pte = tree.encode_pte_2m(
                        base_phys,
                        false,
                        Protection::ReadWriteAtomic,
                        false,
                        kind,
                    );
                    match tree.write_pte_2m(aligned_va, pte) {
                        HugeMapResult::Mapped => {
                            let step = (aligned_va + PAGE_2M).saturating_sub(va);
                            cur = cur.saturating_add(step).min(aligned_len);
                            continue;
                        }
                        HugeMapResult::NoMemory => {
                            ret = status::NO_MEMORY;
                            break;
                        }
                        HugeMapResult::HasSubtable => {}
                    }
                }
            }
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                ret = status::INVALID_ADDRESS;
                break;
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() {
                ret = status::INVALID_ADDRESS;
                break;
            }
            let phys = unsafe { nv_rs_uvm_cpu_to_phys(cpu) };
            if phys == 0 {
                ret = status::INVALID_ADDRESS;
                break;
            }
            if !tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                ret = status::NO_MEMORY;
                break;
            }
            cur += PAGE_4K;
        }
        // Always flush TLB when any PTE or split occurred, even on an early error return (N1).
        if cur > 0 || ret == status::OK {
            tree.flush_tlb();
        }
        Ok(ret)
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        if !on_demand {
            return Ok(status::OK);
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if !tree.active || tree.dead {
                return Ok(status::OK);
            }
            let unmap_res = if tree.mmu_v3 {
                tree.unmap_range_opts(base, length - length % PAGE_4K, on_demand)
            } else {
                mmu_v2::managed_unmap_range_break_before_make(
                    tree,
                    base,
                    length - length % PAGE_4K,
                    on_demand,
                )
            };
            if unmap_res != mmu_v2::UnmapResult::Ok
            {
                return Ok(status::NO_MEMORY);
            }
            tree.flush_tlb();
        }
        Ok(status::OK)
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    owner: usize,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
        }
    }
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();
/// BSS scratch buffer for managed 4 KiB PTE batch fills (guarded by `nv_rs_uvm_lock`).
static mut UVM_MANAGED_PTE_BUF: [u64; 512] = [0u64; 512];

/// Returns the 2 MiB-aligned base physical address of `[aligned_va, aligned_va + 2 MiB)`
/// inside `range` when all 512 backing pages are present and physically contiguous.
fn managed_range_2m_phys(range: &ManagedRange, aligned_va: u64) -> Option<u64> {
    if range.cpu_pages.is_null() || aligned_va < range.base {
        return None;
    }
    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
    if base_idx.saturating_add(512) > range.pages as usize {
        return None;
    }
    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
    if base_cpu.is_null() {
        return None;
    }
    let base_phys = unsafe { nv_rs_uvm_cpu_to_phys(base_cpu) };
    if base_phys == 0 || (base_phys & (PAGE_2M - 1)) != 0 {
        return None;
    }
    for k in 1..512usize {
        let c = unsafe { ptr::read(range.cpu_pages.add(base_idx + k)) };
        if c.is_null() || unsafe { nv_rs_uvm_cpu_to_phys(c) } != base_phys + (k as u64) * PAGE_4K {
            return None;
        }
    }
    Some(base_phys)
}

/// Clears `[base, base + length)` from the page trees of `owner` (4 KiB PTEs and the
/// 2 MiB PDE0 PTEs the fault mapper installs) and flushes those GPUs' TLBs.
fn unmap_managed_from_owner_trees(owner: usize, base: u64, length: u64) {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    for tree in trees.iter_mut() {
        if tree.active && tree.owner == owner {
            tree.unmap_range(base, length);
            tree.flush_tlb();
        }
    }
}

/// Frees a managed range: GPU PTEs of its owner's trees off, TLBs flushed, and only then
/// the pages (a page freed before the flush stays reachable through stale TLB entries).
fn free_managed_range_slot(slot: &mut ManagedRange) {
    if !slot.active {
        return;
    }
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    unmap_managed_from_owner_trees(slot.owner, slot.base, u64::from(slot.pages) * PAGE_4K);
    if !ptr_array.is_null() {
        if pages > 0 {
            unsafe {
                nv_rs_uvm_free_managed_pages(ptr_array as *const *mut c_void, pages as u32);
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
    *slot = ManagedRange::empty();
}

fn free_managed_ranges_for_owner(owner: usize) {
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in table.iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`. A fault is resolved to the UVM file whose GPU VA space the
/// faulting channel runs in (instance pointer -> RM channel -> client -> page tree), and
/// only that file's managed range is mapped, only into its trees on the faulting GPU.
struct ManagedFaultMapper {
    gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn begin_gpu(&mut self, gpu_id: u32) {
        self.gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let gpu_id = self.gpu_id;
        let Some((client, space)) =
            (unsafe { rmapi_node::channel_client_by_instance(gpu_id, fault.inst_ptr) })
        else {
            return FaultMapResult::Cancel;
        };
        map_managed_fault(gpu_id, client, space, fault, false)
    }
}

/// Maps the managed page a replayable fault names into the page trees, on `gpu_id`, of the UVM
/// file that owns the faulting space `(client, space)` (its tree of that space, else any of its
/// trees on the GPU). `flush`: invalidate the TLBs of the trees it went into here (GSP-RM GPUs,
/// whose replay carries no page directory); without it the caller's replay invalidates.
fn map_managed_fault(
    gpu_id: u32,
    client: u32,
    space: u32,
    fault: &CoalescedFault,
    flush: bool,
) -> FaultMapResult {
    {
        let va = fault.page_va;
        let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let token = (u64::from(client) << 32) | u64::from(space);
        let on_gpu = |t: &&SysmemPageTree| t.active && t.gpu_id == gpu_id;
        let Some(owner) = trees
            .iter()
            .find(|t| on_gpu(t) && t.token == token)
            .or_else(|| trees.iter().find(|t| on_gpu(t) && (t.token >> 32) as u32 == client))
            .map(|t| t.owner)
        else {
            return FaultMapResult::Cancel;
        };
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let Some(range) = table.iter().find(|r| {
            r.active
                && r.owner == owner
                && va >= r.base
                && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
        }) else {
            return FaultMapResult::Cancel;
        };
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let phys = unsafe { nv_rs_uvm_cpu_to_phys(cpu) };
        if phys == 0 {
            return FaultMapResult::Cancel;
        }

        // Finding A (integrated / unified-memory THP preservation): if the
        // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
        // pages are physically contiguous and 2 MiB-aligned, install a single
        // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
        let mut huge_2m: Option<(u64, u64)> = None;
        if let Some(aligned_va) =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages)
        {
            if let Some(base_phys) = managed_range_2m_phys(range, aligned_va) {
                huge_2m = Some((aligned_va, base_phys));
            }
        }

        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut mapped_any = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if tree.active && tree.owner == owner && tree.gpu_id == gpu_id {
                active_trees += 1;
                if let Some((aligned_va, base_phys)) = huge_2m {
                    let kind = tree.default_pte_kind();
                    let pte = tree.encode_pte_2m(
                        base_phys,
                        false,
                        Protection::ReadWriteAtomic,
                        false,
                        kind,
                    );
                    if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                        // Visible before the caller's TLB invalidate and replay.
                        tree.sync_pt_writes();
                        if flush {
                            tree.flush_tlb();
                        }
                        mapped_any = true;
                        target_pdb = tree.root_phys;
                        continue;
                    }
                }
                if tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                    tree.sync_pt_writes();
                    if flush {
                        tree.flush_tlb();
                    }
                    mapped_any = true;
                    target_pdb = tree.root_phys;
                }
            }
        }
        if !mapped_any {
            return FaultMapResult::Cancel;
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// GA100 GSP-RM replayable fault of channel space `(client, space)`: maps a managed page and
/// invalidates the TLBs of the trees it went into (`gsp_fault`).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and `nv_rs_uvm_lock`.
pub(crate) unsafe fn gsp_map_managed_fault(
    gpu_id: u32,
    client: u32,
    space: u32,
    fault: &CoalescedFault,
) -> FaultMapResult {
    map_managed_fault(gpu_id, client, space, fault, true)
}

/// Page directory (root address, video memory) of the UVM tree of space `(client, space)` on
/// `gpu_id`: the one nvidia_rs installed with `SET_PAGE_DIRECTORY`. Without an exact match, the
/// client's only tree on the GPU; `None` when there is none or more than one, or the tree is dead.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`.
pub(crate) unsafe fn gsp_tree_pdb(gpu_id: u32, client: u32, space: u32) -> Option<(u64, bool)> {
    let trees = &*ptr::addr_of!(PAGE_TREES);
    let token = (u64::from(client) << 32) | u64::from(space);
    let usable = |t: &&SysmemPageTree| t.active && !t.dead && t.gpu_id == gpu_id && t.root_phys != 0;
    let tree = match trees.iter().filter(usable).find(|t| t.token == token) {
        Some(t) => t,
        None => {
            let mut of_client = trees.iter().filter(usable).filter(|t| (t.token >> 32) as u32 == client);
            let first = of_client.next()?;
            if of_client.next().is_some() {
                return None;
            }
            first
        }
    };
    Some((tree.root_phys, tree.root_is_video()))
}

#[cfg(not(nv_rs_edu_guest))]
struct UvmLockUnderRmGuard;

#[cfg(not(nv_rs_edu_guest))]
impl UvmLockUnderRmGuard {
    #[inline(always)]
    unsafe fn acquire() -> Self {
        nv_rs_uvm_lock_under_rmapi();
        Self
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for UvmLockUnderRmGuard {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { nv_rs_uvm_unlock_under_rmapi() };
    }
}

#[cfg(not(nv_rs_edu_guest))]
unsafe fn find_gsp_tree_for_vaspace_mut(
    gpu_id: u32,
    client: u32,
    h_vaspace: u32,
) -> Option<&'static mut SysmemPageTree> {
    if h_vaspace == 0 {
        return None;
    }
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    let token = (u64::from(client) << 32) | u64::from(h_vaspace);
    let slice = trees.as_mut_slice();
    let mut i = 0usize;
    while i < slice.len() {
        let t = &slice[i];
        if t.active && !t.dead && t.gpu_id == gpu_id && t.root_phys != 0 && t.token == token {
            return Some(&mut slice[i]);
        }
        i += 1;
    }
    None
}

/// Installs local GA100 MMU V2 Static BAR1 P2P (`SYS_COH`) leaf PTEs for cross-GPU
/// `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) into `gpu_id`'s exact `(client, h_vaspace)` page tree
/// without forwarding the foreign memory handle to GSP-RM.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and not `nv_rs_uvm_lock`.
#[cfg(all(test, not(nv_rs_edu_guest)))]
#[inline(never)]
pub(crate) unsafe fn map_bar1_p2p_dma_range(
    gpu_id: u32,
    client: u32,
    h_vaspace: u32,
    va: u64,
    peer_dma_phys: u64,
    length: u64,
    prot: nv_rs_core::uvm::va_space::Protection,
) -> Result<(usize, u64, u32), NvStatus> {
    use nv_rs_core::rmapi::status;
    let _guard = UvmLockUnderRmGuard::acquire();
    let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, h_vaspace) else {
        return Err(status::OBJECT_NOT_FOUND);
    };
    // R10: never scribble cross-GPU 0x57 PTEs into a /dev/nvidia-rs-uvm managed VA space.
    if tree.owner != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    let (has_live, mode, kind) = if tree.mmu_v3 {
        (
            tree.has_live_pte_in_range_mmu_v3(va, length),
            PeerPteMode::Bar1P2pV3(mmu_v3::Aperture::SystemNonCoherent),
            mmu_v3::PTE_KIND_GENERIC_MEMORY,
        )
    } else {
        (
            tree.has_live_pte_in_range_mmu_v2(va, length),
            PeerPteMode::Bar1P2pV2,
            mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
        )
    };
    // R10: refuse to silently overwrite any existing live leaf PTE in [va, va + length).
    if has_live {
        return Err(status::STATE_IN_USE);
    }
    let ok = tree.map_contig_range(
        va,
        peer_dma_phys,
        length,
        true,
        mode,
        prot,
        false,
        kind,
    );
    if !ok {
        let _ = tree.flush_tlb();
        return Err(status::NO_MEMORY);
    }
    let _ = tree.flush_tlb();
    Ok((tree.owner, tree.root_phys, tree.gen))
}

/// Unmaps a previously installed cross-GPU `0x57` Static BAR1 P2P mapping (`0x58` or teardown).
/// Verifies `(expected_owner, expected_root_phys, expected_gen)` (R20) so a recycled VA-space
/// handle cannot be unmapped by mistake, and returns whether the GPU TLB invalidation succeeded
/// (R5: caller quarantines peer VRAM pins when `false`).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and not `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn unmap_bar1_p2p_dma_range(
    gpu_id: u32,
    client: u32,
    h_vaspace: u32,
    expected_owner: usize,
    expected_root_phys: u64,
    expected_gen: u32,
    va: u64,
    length: u64,
) -> bool {
    let _guard = UvmLockUnderRmGuard::acquire();
    if let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, h_vaspace) {
        if tree.owner == expected_owner
            && tree.root_phys == expected_root_phys
            && tree.gen == expected_gen
        {
            tree.unmap_range(va, length);
            return tree.flush_tlb();
        }
    }
    rmapi_node::flush_gpu_tlb_aperture(gpu_id, 0, false)
}

/// BSS scratch buffer for [`purge_peer_vram_for_gpu`] (guarded by `nv_rs_rmapi_lock` + `nv_rs_uvm_lock`).
#[cfg(not(nv_rs_edu_guest))]
static mut UVM_PURGE_PEER_BACKINGS: [(u32, u64, u64); 256] = [(0, 0, 0); 256];

/// Scans all active UVM `PAGE_TREES` on other GPUs and unmaps, TLB-flushes, drops `ext_maps`
/// records, and releases (or quarantines on flush failure, R5) VRAM pins for every peer external
/// mapping involving `target_gpu_id`. Must run BEFORE `target_gpu_id`'s session teardown / unload
/// VRAM scrub.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` and not `nv_rs_uvm_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) unsafe fn purge_peer_vram_for_gpu(target_gpu_id: u32) {
    if target_gpu_id == 0 {
        return;
    }
    let _guard = UvmLockUnderRmGuard::acquire();
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    let buf = &mut *ptr::addr_of_mut!(UVM_PURGE_PEER_BACKINGS);
    let slice = trees.as_mut_slice();
    let mut ti = 0usize;
    while ti < slice.len() {
        let tree = &mut slice[ti];
        if tree.active && !tree.dead {
            loop {
                let mut count = 0usize;
                let mut more = false;
                let ext_len = tree.ext_maps.len();
                let mut ei = 0usize;
                while ei < ext_len {
                    let m = tree.ext_maps.as_slice()[ei];
                    let is_target_peer = (tree.gpu_id != target_gpu_id && m.gpu_id == target_gpu_id)
                        || (tree.gpu_id == target_gpu_id && m.gpu_id != 0 && m.gpu_id != target_gpu_id);
                    if m.length > 0 && m.is_video && is_target_peer {
                        if count == buf.len() {
                            more = true;
                            break;
                        }
                        tree.unmap_range(m.base, m.length);
                        tree.ext_maps.as_mut_slice()[ei].length = 0;
                        dec_peer_ext_map_count();
                        buf[count] = (m.gpu_id, m.backing, m.length);
                        count += 1;
                    }
                    ei += 1;
                }
                if count == 0 {
                    break;
                }
                let flushed = tree.flush_tlb();
                let mut bi = 0usize;
                while bi < count {
                    let (gid, backing, len) = buf[bi];
                    if flushed {
                        rmapi_node::release_memory_backing(true, gid, backing);
                    } else {
                        rmapi_node::record_peer_vram_quarantine(tree.gpu_id, gid, backing, len);
                    }
                    bi += 1;
                }
                if !more {
                    break;
                }
            }
        }
        ti += 1;
    }
}

#[cfg(test)]
pub(crate) use tests::{test_set_gpu_bar1_override, RealPtGuard};

#[cfg(test)]
pub(crate) unsafe fn test_install_v2_tree(
    gpu_id: u32,
    client: u32,
    space: u32,
) -> Option<tests::RealPtGuard> {
    let guard = tests::RealPtGuard::start_held();
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    let token = (u64::from(client) << 32) | u64::from(space);
    let mut t = SysmemPageTree::new();
    t.gpu_id = gpu_id;
    t.mmu_v3 = false;
    t.is_turing_plus = true;
    t.supports_512m = true;
    let root = t.alloc_page(u32::MAX, 0, PT_LEVEL_PDE3)?;
    t.token = token;
    t.root_phys = t.pages.as_slice()[root].phys.get();
    t.gen = next_page_tree_gen();
    t.active = true;
    t.dead = false;
    let ok = if let Some(pos) = trees.iter().position(|e| !e.active) {
        trees.as_mut_slice()[pos] = t;
        true
    } else {
        trees.push(t).is_some()
    };
    if ok { Some(guard) } else { None }
}

#[cfg(test)]
pub(crate) unsafe fn test_install_v2_tree_extra(
    gpu_id: u32,
    client: u32,
    space: u32,
) -> bool {
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    let token = (u64::from(client) << 32) | u64::from(space);
    let mut t = SysmemPageTree::new();
    t.gpu_id = gpu_id;
    t.mmu_v3 = false;
    t.is_turing_plus = true;
    t.supports_512m = true;
    let Some(root) = t.alloc_page(u32::MAX, 0, PT_LEVEL_PDE3) else {
        return false;
    };
    t.token = token;
    t.root_phys = t.pages.as_slice()[root].phys.get();
    t.gen = next_page_tree_gen();
    t.active = true;
    t.dead = false;
    if let Some(pos) = trees.iter().position(|e| !e.active) {
        trees.as_mut_slice()[pos] = t;
        true
    } else {
        trees.push(t).is_some()
    }
}

#[cfg(test)]
pub(crate) unsafe fn test_read_v2_pte(
    gpu_id: u32,
    client: u32,
    space: u32,
    va: u64,
    page_size: u64,
) -> Option<u64> {
    let tree = find_gsp_tree_for_vaspace_mut(gpu_id, client, space)?;
    let (i3, i2, i1, i0, ip4) = mmu_v2::va_indices_4k(va);
    let p2 = tree.find_child(0, i3, PT_LEVEL_PDE2)?;
    let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1)?;
    if page_size == PAGE_512M {
        return Some(tree.pages.as_slice()[p1].read64(u32::from(i1) * 8));
    }
    let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0)?;
    if page_size == PAGE_2M {
        return Some(tree.pages.as_slice()[p0].read64(u32::from(i0) * 16));
    }
    if page_size == PAGE_64K {
        let pt64 = tree.find_child(p0, i0, PT_LEVEL_PTE_64K)?;
        return Some(tree.pages.as_slice()[pt64].read64(u32::from(mmu_v2::va_index_64k(va)) * 8));
    }
    let pt4 = tree.find_child(p0, i0, PT_LEVEL_PTE_4K)?;
    Some(tree.pages.as_slice()[pt4].read64(u32::from(ip4) * 8))
}

#[cfg(test)]
pub(crate) unsafe fn test_install_v2_peer_ext_map(
    src_gpu_id: u32,
    client: u32,
    space: u32,
    va: u64,
    peer_dma_phys: u64,
    length: u64,
    mem_gpu_id: u32,
    fb_base: u64,
) -> bool {
    let Some(tree) = find_gsp_tree_for_vaspace_mut(src_gpu_id, client, space) else {
        return false;
    };
    if !tree.map_contig_range(
        va,
        peer_dma_phys,
        length,
        true,
        PeerPteMode::Bar1P2pV2,
        Protection::ReadWrite,
        false,
        mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
    ) {
        return false;
    }
    tree.record_ext_map(ExternalMapRef {
        base: va,
        length,
        is_video: true,
        gpu_cached: false,
        gpu_id: mem_gpu_id,
        backing: fb_base,
    })
}

#[cfg(test)]
pub(crate) unsafe fn test_tree_ext_map_count(gpu_id: u32, client: u32, space: u32) -> usize {
    let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, space) else {
        return 0;
    };
    tree.ext_maps.as_slice().iter().filter(|m| m.length > 0).count()
}

#[cfg(test)]
pub(crate) unsafe fn test_can_enable_peer_access(minor_a: u8, minor_b: u8) -> bool {
    use nv_rs_core::uvm::va_space::Backend;
    KernelUvmBackend.can_enable_peer_access(minor_a, minor_b).unwrap_or(false)
}

#[cfg(test)]
pub(crate) unsafe fn test_map_external_vram(
    client: u32,
    space: u32,
    control_fd: i32,
    h_mem: u32,
    base: u64,
    length: u64,
    offset: u64,
) -> NvStatus {
    use nv_rs_core::uvm::ioctl::MappingAttributes;
    use nv_rs_core::uvm::va_space::{Backend, RmUserObject};
    let token = (u64::from(client) << 32) | u64::from(space);
    let mem = RmUserObject {
        control_fd,
        client,
        object: h_mem,
    };
    let attrs = MappingAttributes {
        gpu_uuid: [0; 16],
        mapping_type: 2,
        caching_type: 0,
        format_type: 0,
        element_bits: 0,
        compression_type: 0,
    };
    KernelUvmBackend
        .map_external(token, &mem, base, length, offset, &attrs)
        .unwrap_or(nv_rs_core::rmapi::status::INVALID_STATE)
}

#[cfg(test)]
pub(crate) unsafe fn test_map_external_with_type(
    client: u32,
    space: u32,
    control_fd: i32,
    h_mem: u32,
    base: u64,
    length: u64,
    offset: u64,
    mapping_type: u32,
) -> NvStatus {
    use nv_rs_core::uvm::ioctl::MappingAttributes;
    use nv_rs_core::uvm::va_space::{Backend, RmUserObject};
    let token = (u64::from(client) << 32) | u64::from(space);
    let mem = RmUserObject {
        control_fd,
        client,
        object: h_mem,
    };
    let attrs = MappingAttributes {
        gpu_uuid: [0; 16],
        mapping_type,
        caching_type: 0,
        format_type: 0,
        element_bits: 0,
        compression_type: 0,
    };
    KernelUvmBackend
        .map_external(token, &mem, base, length, offset, &attrs)
        .unwrap_or(nv_rs_core::rmapi::status::INVALID_STATE)
}

#[cfg(test)]
pub(crate) unsafe fn test_unmap_external(
    client: u32,
    space: u32,
    base: u64,
    length: u64,
) {
    use nv_rs_core::uvm::va_space::Backend;
    let token = (u64::from(client) << 32) | u64::from(space);
    let _ = KernelUvmBackend.unmap_external(token, base, length);
}

#[cfg(test)]
pub(crate) unsafe fn test_destroy_v2_tree(gpu_id: u32, client: u32, space: u32) -> bool {
    if let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, space) {
        tree.destroy();
        true
    } else {
        false
    }
}

#[cfg(test)]
pub(crate) unsafe fn test_v2_tree_has_pending_free(gpu_id: u32, client: u32, space: u32) -> bool {
    find_gsp_tree_for_vaspace_mut(gpu_id, client, space).is_some_and(|t| t.has_pending_free.get())
}

#[cfg(test)]
pub(crate) unsafe fn test_set_tree_owner(gpu_id: u32, client: u32, space: u32, owner: usize) {
    if let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, space) {
        tree.owner = owner;
    }
}

#[cfg(test)]
pub(crate) unsafe fn test_recycle_v2_tree(gpu_id: u32, client: u32, space: u32) -> bool {
    if let Some(tree) = find_gsp_tree_for_vaspace_mut(gpu_id, client, space) {
        tree.gen = next_page_tree_gen();
        true
    } else {
        false
    }
}

#[cfg(test)]
pub(crate) unsafe fn test_clear_v2_trees() {
    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    for t in trees.as_mut_slice() {
        t.pages.clear_and_free();
        t.ext_maps.clear_and_free();
        t.active = false;
        t.dead = false;
    }
    trees.clear_and_free();
    UVM_PEER_EXT_MAP_COUNT.store(0, Ordering::SeqCst);
}

/// Services pending GV100 replayable MMU faults.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_lock` (the mapper reads RM channels) and `nv_rs_uvm_lock`;
/// `pages_mapped_out` and `replays_out` are optional writable pointers.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    if !cancelled_gpu_id_out.is_null() {
        ptr::write(cancelled_gpu_id_out, 0);
    }
    if !cancelled_inst_ptr_out.is_null() {
        ptr::write(cancelled_inst_ptr_out, 0);
    }
    if !cancelled_va_out.is_null() {
        ptr::write(cancelled_va_out, 0);
    }
    let mut mapper = ManagedFaultMapper { gpu_id: 0 };
    if let Some((summary, cancelled_gpu_id)) = rmapi_node::service_replayable_faults(&mut mapper) {
        if !pages_mapped_out.is_null() {
            ptr::write(pages_mapped_out, summary.pages_mapped);
        }
        if !replays_out.is_null() {
            ptr::write(
                replays_out,
                u32::from(
                    summary.replay_issued != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                ),
            );
        }
        if let Some(fatal) = summary.first_cancelled {
            if !cancelled_gpu_id_out.is_null() {
                ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
            }
            if !cancelled_inst_ptr_out.is_null() {
                ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
            }
            if !cancelled_va_out.is_null() {
                ptr::write(cancelled_va_out, fatal.page_va);
            }
        }
        summary.raw_fetched
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[no_mangle]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// # Safety
/// `file` is exclusive writable zero-initialized storage of `nv_rs_uvm_file_size()` bytes
/// (allocated via `kvzalloc` in `uvm_node.c`).
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    if !valid(file) {
        return EINVAL;
    }
    // SAFETY: `uvm_node.c` allocates `file` via `kvzalloc` (all zeros). Every field of
    // `UvmFile` (`KernelFile` / `VaSpace`) is guaranteed valid when zero-initialized
    // (`#[repr(C, u8)] Slot::Empty = 0`, `#[repr(u8)] MmState::Uninitialized = 0`), and
    // `init_from_zeroed` sets the single non-zero sentinel (`tools_notification_threshold = 1`).
    (&mut *file).init_from_zeroed();
    0
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command.
///
/// # Safety
/// `size` is writable.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    if size.is_null() {
        return EINVAL;
    }
    if command == ioctl::UVM_DEINITIALIZE {
        ptr::write(size, 0);
        return 1;
    }
    let is_615 = crate::rmapi_node::is_gsp_abi_615();
    match ioctl::route_of_for_abi(command, is_615) {
        Some(route) => {
            ptr::write(size, route.size);
            0
        }
        None => ENOSYS,
    }
}

/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
) -> i32 {
    if !valid(file) || (block.is_null() && length != 0) {
        return EINVAL;
    }
    let slice = if length == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(block, length)
    };
    let other = if !mm_other.is_null() && valid(mm_other) && mm_other != file {
        Some(&mut *mm_other)
    } else {
        None
    };
    let mut backend = KernelUvmBackend;
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
    let is_615 = crate::rmapi_node::is_gsp_abi_615();
    let rc = match (&mut *file).ioctl_for_abi(
        &Environment::PROPRIETARY_BUILD,
        &mut backend,
        command,
        slice,
        mm_same,
        other,
        is_615,
    ) {
        Ok(rc) => rc,
        Err(_) => EOPNOTSUPP,
    };
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    rc
}

/// # Safety
/// `offset` is writable.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    if offset.is_null() {
        return EINVAL;
    }
    let is_615 = crate::rmapi_node::is_gsp_abi_615();
    match ioctl::route_of_for_abi(command, is_615) {
        Some(route) => {
            ptr::write(offset, route.status);
            0
        }
        None => ENOSYS,
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
) -> i32 {
    if !valid(file) || vma.is_null() {
        return EINVAL;
    }
    *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
    let mut backend = KernelUvmBackend;
    let desc = Vma {
        start,
        end,
        offset,
        shared_rw,
        same_mm,
    };
    let rc = match (&mut *file).mmap(&Environment::PROPRIETARY_BUILD, &mut backend, &desc) {
        Ok(rc) => rc,
        Err(_) => EOPNOTSUPP,
    };
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
    rc
}

/// # Safety
/// `file` was initialized.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(file: *mut UvmFile, start: u64, end: u64) {
    if !valid(file) {
        return;
    }
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
    let mut backend = KernelUvmBackend;
    (&mut *file).vma_closed(&mut backend, start, end);
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
}

/// # Safety
/// `file` was initialized.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    if !valid(file) {
        return;
    }
    let owner = file as usize;
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
    let mut backend = KernelUvmBackend;
    let _ = (&mut *file).release(&mut backend);
    (&mut *ptr::addr_of_mut!(SEM_POOLS)).free_all_for_owner(owner);
    free_managed_ranges_for_owner(owner);
    *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock` after deregistering `/dev/nvidia-rs-uvm` and stopping fault polling.
#[no_mangle]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    let ranges = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
    for slot in ranges.iter_mut() {
        free_managed_range_slot(slot);
    }
    ranges.clear_and_free();

    (&mut *ptr::addr_of_mut!(SEM_POOLS)).destroy_all();

    let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
    for tree in trees.iter_mut() {
        if tree.active {
            tree.destroy();
        } else {
            tree.ext_maps.clear_and_free();
            tree.pages.clear_and_free();
        }
    }
    trees.clear_and_free();

    // Release non-leaked per-GPU golden page trees; leave leaked trees intact (H1 invariant)
    // because a wedged GPU whose GOLD_CLIENT free failed may still walk their PDB.
    let greg = &mut *ptr::addr_of_mut!(GOLDEN_TREE_REG);
    let gtrees = &mut *ptr::addr_of_mut!(GOLDEN_PAGE_TREES);
    let mut gi = 0usize;
    while gi < MAX_GOLDEN_TREES {
        if greg.can_cleanup_slot(gi) {
            if gtrees[gi].active {
                gtrees[gi].destroy();
            } else {
                gtrees[gi].ext_maps.clear_and_free();
                gtrees[gi].pages.clear_and_free();
            }
            greg.commit_destroy(gi);
        }
        gi += 1;
    }
    // Session end (module unload): no UVM or RM file is open any more.
    sysmem_pte_report();
}

#[cfg(test)]
pub(crate) use tests::{
    test_alloc_pt_page, test_auto_log, test_auto_median_log, test_bar1_store_probe,
    test_carve_refused, test_fake_carve_scrubber, test_fb_carve_top_down, test_gpu_bar1,
    test_hypervisor_present, test_pool_full_once, test_pool_hwm_note, test_probe_light,
    test_probe_rounds, test_probe_uc, test_probe_wc, test_pt_4k_sysmem, test_resolved_set,
    test_pt_io_flush, test_pt_io_read64, test_pt_io_write64, test_pt_io_write64_batch,
    test_pt_io_zero, test_pt_io_zero_qwords, test_pt_ioremap,
    test_pt_iounmap, test_pt_vidmem_mode, test_write64,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rmapi_node::test_trace::{TraceEvent, TraceSession};

    fn make_test_tree(gpu_id: u32, root_phys: u64, root_cpu_tag: usize) -> SysmemPageTree {
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.gpu_id = gpu_id;
        tree.root_phys = root_phys;
        let root_page = PtPage::new(root_phys, root_cpu_tag as *mut c_void, u32::MAX, 0, 0, false);
        assert!(tree.pages.push(root_page).is_some());
        tree
    }

    #[test]
    fn external_map_ref_keeps_32_byte_size() {
        assert_eq!(core::mem::size_of::<ExternalMapRef>(), 32);
    }

    #[test]
    fn tree_destroy_flushes_tlb_then_l2_sysmem_before_releasing_cached_sysmem_and_pt_pages() {
        let trace = TraceSession::start();
        let gpu_id = 0x6401;
        let root_phys = 0x1_2345_0000;
        let root_cpu = 0xfeed_0000usize;
        let mut tree = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x10_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: true,
            gpu_id,
            backing: 0xaa01,
        }));
        tree.destroy();
        let events = trace.take();
        assert_eq!(
            events,
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::FlushL2Sysmem(gpu_id),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xaa01),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );
    }

    #[test]
    fn tree_destroy_skips_l2_sysmem_evict_for_uncached_sysmem_and_vram_while_still_flushing_tlb() {
        let trace = TraceSession::start();
        let gpu_id = 0x6402;
        let root_phys = 0x2_3456_0000;
        let root_cpu = 0xfeed_1000usize;
        let mut tree = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x20_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: false,
            gpu_id,
            backing: 0xbb01,
        }));
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x30_0000,
            length: 0x2_0000,
            is_video: true,
            gpu_cached: false,
            gpu_id,
            backing: 0xcc01,
        }));
        tree.destroy();
        let events = trace.take();
        assert_eq!(
            events,
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xbb01),
                TraceEvent::ReleaseBacking(true, gpu_id, 0xcc01),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );
    }

    #[test]
    fn unmap_external_release_flushes_l2_only_for_cached_sysmem_after_tlb_and_before_release() {
        let trace = TraceSession::start();
        let gpu_id = 0x6403;
        let root_phys = 0x3_4567_0000;
        let root_cpu = 0xfeed_2000usize;
        let mut tree = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x10_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: true,
            gpu_id,
            backing: 0xdd01,
        }));
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x20_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: false,
            gpu_id,
            backing: 0xdd02,
        }));
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x30_0000,
            length: 0x1_0000,
            is_video: true,
            gpu_cached: false,
            gpu_id,
            backing: 0xdd03,
        }));

        // Unmap cached sysmem range: FlushTlb -> FlushL2Sysmem -> ReleaseBacking.
        let flushed = tree.flush_tlb();
        tree.release_ext_maps_in(0x10_0000, 0x1_0000, flushed);
        assert_eq!(
            trace.take(),
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::FlushL2Sysmem(gpu_id),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xdd01),
            ]
        );

        // Unmap uncached sysmem + VRAM ranges: FlushTlb -> ReleaseBacking, zero FlushL2Sysmem.
        let flushed = tree.flush_tlb();
        tree.release_ext_maps_in(0x20_0000, 0x20_0000, flushed);
        assert_eq!(
            trace.take(),
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xdd02),
                TraceEvent::ReleaseBacking(true, gpu_id, 0xdd03),
            ]
        );

        // After all ranges are unmapped, destroy() must NOT emit a redundant FlushTlb (Low #20).
        tree.destroy();
        assert_eq!(trace.take(), [TraceEvent::FreePtPage(root_cpu)]);
    }

    #[test]
    fn tree_destroy_skips_tlb_when_unhealthy_and_quarantines_cached_sysmem_on_evict_failure() {
        let trace = TraceSession::start();
        let gpu_id = 0x6404;
        let root_phys = 0x4_5678_0000;
        let root_cpu = 0xfeed_3000usize;
        let mut tree = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x10_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: true,
            gpu_id,
            backing: 0xee01,
        }));
        assert!(tree.record_ext_map(ExternalMapRef {
            base: 0x20_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: false,
            gpu_id,
            backing: 0xee02,
        }));
        rmapi_node::test_trace::set_mmio_healthy(false);
        rmapi_node::test_trace::set_evict_fail(true);
        tree.destroy();
        rmapi_node::test_trace::set_mmio_healthy(true);
        rmapi_node::test_trace::set_evict_fail(false);
        // Unhealthy GPU skips FlushTlb; failed evict quarantines cached sysmem (0xee01) while
        // still releasing uncached sysmem (0xee02) and PT pages.
        assert_eq!(
            trace.take(),
            [
                TraceEvent::FlushL2Sysmem(gpu_id),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xee02),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );
    }

    #[test]
    fn tree_destroy_respects_uvm_destroy_tlb_flush_param_and_skips_golden_trees() {
        use core::sync::atomic::Ordering;
        let trace = TraceSession::start();
        let gpu_id = 0x6405;
        let root_phys = 0x5_6789_0000;
        let root_cpu = 0xfeed_4000usize;

        // (a) uvm_destroy_tlb_flush=false AND l2_sysmem_evict=false skips destroy() TLB flush.
        let mut tree_off = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree_off.record_ext_map(ExternalMapRef {
            base: 0x10_0000,
            length: 0x1_0000,
            is_video: true,
            gpu_cached: false,
            gpu_id,
            backing: 0xff01,
        }));
        crate::gsp_bringup::tests::TEST_UVM_DESTROY_TLB_FLUSH.store(false, Ordering::SeqCst);
        crate::gsp_bringup::tests::TEST_L2_EVICT_ENABLED.store(false, Ordering::SeqCst);
        tree_off.destroy();
        assert_eq!(
            trace.take(),
            [
                TraceEvent::ReleaseBacking(true, gpu_id, 0xff01),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );

        // (a2) L-6: l2_sysmem_evict=true forces destroy() TLB flush BEFORE L2 evict even when
        // uvm_destroy_tlb_flush=false.
        let mut tree_forced = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree_forced.record_ext_map(ExternalMapRef {
            base: 0x18_0000,
            length: 0x1_0000,
            is_video: false,
            gpu_cached: true,
            gpu_id,
            backing: 0xff11,
        }));
        crate::gsp_bringup::tests::TEST_L2_EVICT_ENABLED.store(true, Ordering::SeqCst);
        tree_forced.destroy();
        crate::gsp_bringup::tests::TEST_UVM_DESTROY_TLB_FLUSH.store(true, Ordering::SeqCst);
        assert_eq!(
            trace.take(),
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::FlushL2Sysmem(gpu_id),
                TraceEvent::ReleaseBacking(false, gpu_id, 0xff11),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );

        // (b) uvm_destroy_tlb_flush=true invalidates a non-golden tree with live mappings.
        let mut tree_on = make_test_tree(gpu_id, root_phys, root_cpu);
        assert!(tree_on.record_ext_map(ExternalMapRef {
            base: 0x20_0000,
            length: 0x1_0000,
            is_video: true,
            gpu_cached: false,
            gpu_id,
            backing: 0xff02,
        }));
        tree_on.destroy();
        assert_eq!(
            trace.take(),
            [
                TraceEvent::FlushTlb(gpu_id, root_phys, false),
                TraceEvent::ReleaseBacking(true, gpu_id, 0xff02),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );

        // (c) Golden tree skips destroy() TLB invalidate even when uvm_destroy_tlb_flush=true.
        let mut tree_golden = make_test_tree(gpu_id, root_phys, root_cpu);
        tree_golden.set_golden(true);
        assert!(tree_golden.record_ext_map(ExternalMapRef {
            base: 0x30_0000,
            length: 0x1_0000,
            is_video: true,
            gpu_cached: false,
            gpu_id,
            backing: 0xff03,
        }));
        tree_golden.destroy();
        assert_eq!(
            trace.take(),
            [
                TraceEvent::ReleaseBacking(true, gpu_id, 0xff03),
                TraceEvent::FreePtPage(root_cpu),
            ]
        );
    }

    // ---- Real-page host test backing for SysmemPageTree F1 + F9 regression tests ----
    static REAL_PT_PAGES: core::sync::atomic::AtomicBool =
        core::sync::atomic::AtomicBool::new(false);
    static REAL_PT_ALLOCS: std::sync::Mutex<std::vec::Vec<usize>> =
        std::sync::Mutex::new(std::vec::Vec::new());
    /// Makes the n-th page-table page allocation from now fail (0: none fails), so a test can
    /// reach the NO_MEMORY paths while every other page stays real (REAL_PT_PAGES stays on:
    /// turning it off would also make every page-table write a no-op). RealPtGuard resets it.
    static PT_ALLOC_FAIL_AT: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
    /// Physical address the next real sysmem test page reports: a fixed sequence per guard
    /// session (the tree never dereferences it), so PDE values, which embed child addresses,
    /// are the same in every run and every build.
    const REAL_PT_PHYS_BASE: u64 = 0x7_0000_0000;
    static REAL_PT_NEXT_PHYS: core::sync::atomic::AtomicU64 =
        core::sync::atomic::AtomicU64::new(REAL_PT_PHYS_BASE);

    pub(crate) fn test_alloc_pt_page(p: *mut u64, c: *mut *mut c_void) -> i32 {
        if !REAL_PT_PAGES.load(core::sync::atomic::Ordering::SeqCst) {
            return -12;
        }
        let fail_at = PT_ALLOC_FAIL_AT.load(core::sync::atomic::Ordering::SeqCst);
        if fail_at != 0 {
            PT_ALLOC_FAIL_AT.store(fail_at - 1, core::sync::atomic::Ordering::SeqCst);
            if fail_at == 1 {
                return -12;
            }
        }
        let layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
        let page = unsafe { std::alloc::alloc_zeroed(layout) };
        if page.is_null() {
            return -12;
        }
        REAL_PT_ALLOCS.lock().unwrap().push(page as usize);
        let phys = REAL_PT_NEXT_PHYS.fetch_add(0x1000, core::sync::atomic::Ordering::SeqCst);
        unsafe {
            *p = phys;
            *c = page as *mut c_void;
        }
        0
    }

    // ---- Fake BAR1 mapping of a page-table VRAM pool chunk for real-tree tests ----
    // `nv_rs_uvm_pt_io_*` (rmapi_node.rs stand-ins) reach these. They act only while a real-page
    // guard is live and only inside the mapping a FakePool installed, else they stay no-ops.
    static FAKE_POOL_MAP: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));
    static FAKE_POOL_FLUSHES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

    fn fake_pool_holds(addr: usize, len: usize) -> bool {
        if !REAL_PT_PAGES.load(core::sync::atomic::Ordering::SeqCst) {
            return false;
        }
        let (base, bytes) = *FAKE_POOL_MAP.lock().unwrap();
        base != 0 && addr >= base && addr.checked_add(len).is_some_and(|end| end <= base + bytes)
    }

    /// Calls of the pool store stand-ins: per entry, batch, zero run.
    static PT_IO_SINGLE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    static PT_IO_BATCH: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    static PT_IO_ZERO_RUNS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

    fn pt_io_calls() -> (u64, u64, u64) {
        use core::sync::atomic::Ordering::SeqCst;
        (PT_IO_SINGLE.load(SeqCst), PT_IO_BATCH.load(SeqCst), PT_IO_ZERO_RUNS.load(SeqCst))
    }

    /// Runs the C helpers drop whole (`nv_rs_uvm_pt_io_run`, uvm_node.c: not 8-byte aligned or
    /// not inside the page), as (offset, count), recorded while a `RealPtGuard` is live. The C
    /// helper drops such a run without a word, after its Rust caller has counted the run's
    /// stores and marked its entries live, so a run that does not fit is a caller bug: the
    /// stand-ins drop it as C does and the guard fails the test that made it. (A panic in the
    /// stand-in would abort the whole test binary at the `extern "C"` boundary.)
    /// tools/check_uvm_pt_io.sh tests the C side.
    static PT_IO_BAD_RUNS: std::sync::Mutex<std::vec::Vec<(u32, u32)>> =
        std::sync::Mutex::new(std::vec::Vec::new());

    fn pt_io_bad_run(off: u32, count: u32) {
        if REAL_PT_PAGES.load(core::sync::atomic::Ordering::SeqCst) {
            PT_IO_BAD_RUNS.lock().unwrap_or_else(|e| e.into_inner()).push((off, count));
        }
    }

    /// Pool stores in program order while a test logs them (`pt_io_log_start`): (address,
    /// value, `true` for a whole-page zero by `nv_rs_uvm_pt_io_zero`). `RealPtGuard` stops the
    /// log and clears it.
    static PT_IO_LOG: std::sync::Mutex<std::vec::Vec<(usize, u64, bool)>> =
        std::sync::Mutex::new(std::vec::Vec::new());
    static PT_IO_LOG_ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

    fn pt_io_log(addr: usize, val: u64, page_zero: bool) {
        if PT_IO_LOG_ON.load(core::sync::atomic::Ordering::SeqCst) {
            PT_IO_LOG.lock().unwrap_or_else(|e| e.into_inner()).push((addr, val, page_zero));
        }
    }

    fn pt_io_log_start() {
        PT_IO_LOG.lock().unwrap_or_else(|e| e.into_inner()).clear();
        PT_IO_LOG_ON.store(true, core::sync::atomic::Ordering::SeqCst);
    }

    fn pt_io_log_stop() -> std::vec::Vec<(usize, u64, bool)> {
        PT_IO_LOG_ON.store(false, core::sync::atomic::Ordering::SeqCst);
        core::mem::take(&mut *PT_IO_LOG.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn fake_pool_store(io: *mut c_void, off: u32, val: u64) {
        let addr = (io as usize).wrapping_add(off as usize);
        if fake_pool_holds(addr, 8) && off <= 4088 {
            crate::ce_pt::test_hooks::record_order(
                crate::ce_pt::test_hooks::OrderEvent::Bar1Write(val),
            );
            unsafe { core::ptr::write_volatile(addr as *mut u64, val) };
            pt_io_log(addr, val, false);
        }
    }

    pub(crate) fn test_pt_io_write64(io: *mut c_void, off: u32, val: u64) {
        PT_IO_SINGLE.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        fake_pool_store(io, off, val);
    }

    /// The C run helpers' bounds (`nv_rs_uvm_pt_io_run`): 8-byte aligned and inside the page,
    /// or the whole run is dropped (and recorded in `PT_IO_BAD_RUNS`). Held to the reference
    /// rule tests/uvm-pt-io/test.c holds the C helper to (`pt_io_run_fits_is_the_c_helpers_rule`).
    fn pt_io_run_fits(off: u32, count: u32) -> bool {
        off % 8 == 0 && off <= 4096 && count <= (4096 - off) / 8
    }

    pub(crate) fn test_pt_io_write64_batch(io: *mut c_void, off: u32, vals: *const u64, count: u32) {
        PT_IO_BATCH.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        if vals.is_null() || !pt_io_run_fits(off, count) {
            pt_io_bad_run(off, count);
            return;
        }
        for i in 0..count {
            fake_pool_store(io, off + 8 * i, unsafe { *vals.add(i as usize) });
        }
    }

    pub(crate) fn test_pt_io_zero_qwords(io: *mut c_void, off: u32, count: u32) {
        PT_IO_ZERO_RUNS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
        if !pt_io_run_fits(off, count) {
            pt_io_bad_run(off, count);
            return;
        }
        for i in 0..count {
            fake_pool_store(io, off + 8 * i, 0);
        }
    }

    pub(crate) fn test_pt_io_read64(io: *mut c_void, off: u32) -> u64 {
        let addr = (io as usize).wrapping_add(off as usize);
        if fake_pool_holds(addr, 8) && off <= 4088 {
            unsafe { core::ptr::read_volatile(addr as *const u64) }
        } else {
            0
        }
    }

    pub(crate) fn test_pt_io_zero(io: *mut c_void) {
        if fake_pool_holds(io as usize, 4096) {
            unsafe { core::ptr::write_bytes(io as *mut u8, 0, 4096) };
            pt_io_log(io as usize, 0, true);
        }
    }

    pub(crate) fn test_pt_io_flush(io: *mut c_void) {
        if fake_pool_holds(io as usize, 8) {
            FAKE_POOL_FLUSHES.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
            crate::ce_pt::test_hooks::record_order(
                crate::ce_pt::test_hooks::OrderEvent::PtPoolSync,
            );
        }
    }

    const FAKE_POOL_GPU: u32 = 0x0000_6510;
    const FAKE_POOL_SESSION: u64 = 0x5e55;
    const FAKE_POOL_FB_BASE: u64 = 0x4_0000_0000;
    /// Every qword of a chunk after `FakePool::dirty`.
    const POOL_DIRT: u64 = 0xa5a5_a5a5_a5a5_a5a5;

    /// A page-table pool slot of `VID_PT_POOLS` made active over host memory standing in for
    /// the `ioremap_wc` BAR1 mapping. Install it after a `RealPtGuard`; dropping it frees the
    /// slot and the memory.
    struct FakePool {
        slot: usize,
        buf: usize,
    }

    impl FakePool {
        fn install() -> Self {
            let layout =
                std::alloc::Layout::from_size_align(pt_pool::PT_POOL_BYTES as usize, 4096).unwrap();
            let buf = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
            assert!(buf != 0);
            *FAKE_POOL_MAP.lock().unwrap() = (buf, pt_pool::PT_POOL_BYTES as usize);
            FAKE_POOL_FLUSHES.store(0, core::sync::atomic::Ordering::SeqCst);
            let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
            let slot = pools
                .iter()
                .position(|p| p.gpu_id == 0 && p.io.is_null())
                .expect("free pool slot");
            let p = &mut pools[slot];
            p.gpu_id = FAKE_POOL_GPU;
            p.session = FAKE_POOL_SESSION;
            p.fb_base = FAKE_POOL_FB_BASE;
            p.io = buf as *mut c_void;
            p.pages.reset();
            p.full_noted = false;
            p.flushed_at = 0;
            p.io_total = PtIoCounts {
                stores: 0,
                zeroed: 0,
                readbacks: 0,
                drains: 0,
                ns: 0,
            };
            Self { slot, buf }
        }

        fn flushes(&self) -> u64 {
            FAKE_POOL_FLUSHES.load(core::sync::atomic::Ordering::SeqCst)
        }

        /// Fills the whole chunk with `POOL_DIRT`. `install` allocates it zeroed, so without
        /// this a page handed out without its zero would read as zeroed all the same.
        fn dirty(&self) {
            unsafe { core::ptr::write_bytes(self.buf as *mut u8, 0xa5, pt_pool::PT_POOL_BYTES as usize) };
        }

        fn in_use(&self) -> u32 {
            pt_pool_in_use(FAKE_POOL_GPU, FAKE_POOL_SESSION)
        }
    }

    impl Drop for FakePool {
        fn drop(&mut self) {
            let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
            let p = &mut pools[self.slot];
            p.gpu_id = 0;
            p.session = 0;
            p.fb_base = 0;
            p.io = ptr::null_mut();
            p.pages.reset();
            p.full_noted = false;
            *FAKE_POOL_MAP.lock().unwrap() = (0, 0);
            let layout =
                std::alloc::Layout::from_size_align(pt_pool::PT_POOL_BYTES as usize, 4096).unwrap();
            unsafe { std::alloc::dealloc(self.buf as *mut u8, layout) };
        }
    }

    // ---- Fake GPU for pt_pool_ensure: a GSP session with physical BAR1, an FB region, a BAR1
    // window, the module parameters, and stand-ins for the mapping and the probes ----
    const ENV_GPU: u32 = 0x0000_6520;
    const ENV_SESSION: u64 = 0x5e56;
    const ENV_BAR1_PHYS: u64 = 0x38_0000_0000;
    const ENV_BAR1_SIZE: u64 = 32 << 30;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum EnvCall {
        ProbeUc(u64),
        Ioremap(u64),
        ProbeWc(bool),
        Iounmap,
        ProbeLight,
        AutoLog(u32, u32),
        Resolved(u32),
        /// The `uvm_pt_vidmem=4` probe of that many rounds.
        ProbeRounds(u32),
        /// A `uvm_pt_vidmem=4` decision: mode, reasons, median round ns.
        AutoMedianLog(u32, u32, u64),
        /// `fb_carve_top_down` refused for the fake GPU: the `carve_refusal` reason.
        CarveRefused(u32),
    }

    struct EnvState {
        on: bool,
        vidmem_mode: u32,
        bar1_store_probe: u32,
        carve: bool,
        map_ok: bool,
        buf: usize,
        session: u64,
        hypervisor: bool,
        /// What the light probe reports: fastest round ns, canary result.
        light: (u64, bool),
        /// What the `uvm_pt_vidmem=4` probe reports for each round (its canary is `light.1`).
        rounds: [u64; pt_pool::AUTO_MEDIAN_ROUNDS as usize],
        /// The `uvm_pt_4k_sysmem` parameter.
        pt_4k_sysmem: u32,
        /// The fake GPU uses MMU v3 (a PDE4 root), else MMU v2.
        mmu_v3: bool,
        /// What the `fb_carve_top_down` rule reads of the fake GPU's copy-engine scrubber
        /// (`rmapi_node::fb_carve_refusal`): `vram_scrub_ce`, the chip family, its state.
        carve_scrubber: (bool, Option<Family>, CarveScrubber),
        /// BAR1 aperture size the fake GPU reports.
        bar1_size: u64,
        /// Return values of `nv_rs_uvm_pt_bar1_probe_uc` and `_wc` (0 = ok, < 0 = bus loss).
        probe_uc_rc: i32,
        probe_wc_rc: i32,
        calls: std::vec::Vec<EnvCall>,
    }

    use crate::rmapi_node::{fb_carve_refusal, CarveScrubber};
    use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily as Family;

    /// The fake GPU's copy-engine scrubber unless a test sets another: GA100 GSP-RM with
    /// `vram_scrub_ce`, and the scrubber ready.
    const ENV_CARVE_SCRUBBER: (bool, Option<Family>, CarveScrubber) =
        (true, Some(Family::Ga100), CarveScrubber::Ready);

    static ENV: std::sync::Mutex<EnvState> = std::sync::Mutex::new(EnvState {
        on: false,
        vidmem_mode: 0,
        bar1_store_probe: 0,
        carve: false,
        map_ok: true,
        buf: 0,
        session: ENV_SESSION,
        hypervisor: false,
        light: (0, true),
        rounds: [0; pt_pool::AUTO_MEDIAN_ROUNDS as usize],
        pt_4k_sysmem: 0,
        mmu_v3: false,
        carve_scrubber: ENV_CARVE_SCRUBBER,
        bar1_size: ENV_BAR1_SIZE,
        probe_uc_rc: 0,
        probe_wc_rc: 0,
        calls: std::vec::Vec::new(),
    });

    fn env() -> std::sync::MutexGuard<'static, EnvState> {
        ENV.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `Some(session)` for the fake GPU while a FakeGpuEnv is live; `None`: ask GSP state.
    pub(crate) fn fake_gsp_session(gpu_id: u32) -> Option<Option<u64>> {
        let e = env();
        (e.on && gpu_id == ENV_GPU).then_some(Some(e.session))
    }

    pub(crate) fn test_hypervisor_present() -> bool {
        env().hypervisor
    }

    /// The light probe on the fake mapping: reports the configured numbers and, like the C
    /// probe, leaves its 8 pages zero.
    pub(crate) fn test_probe_light(io: *mut c_void, best_ns: *mut u64) -> i32 {
        let mut e = env();
        e.calls.push(EnvCall::ProbeLight);
        if io.is_null() || io as usize != e.buf {
            return 0;
        }
        unsafe {
            core::ptr::write_bytes(io as *mut u8, 0, 8 * 4096);
            *best_ns = e.light.0;
        }
        i32::from(e.light.1)
    }

    /// The `uvm_pt_vidmem=4` probe on the fake mapping: reports the configured rounds and the
    /// light probe's canary and, like the C probe, leaves its 8 pages zero.
    pub(crate) fn test_probe_rounds(io: *mut c_void, round_ns: *mut u64, rounds: u32) -> i32 {
        let mut e = env();
        e.calls.push(EnvCall::ProbeRounds(rounds));
        if io.is_null() || io as usize != e.buf || rounds == 0 || rounds > 8 {
            return 0;
        }
        unsafe {
            core::ptr::write_bytes(io as *mut u8, 0, 8 * 4096);
            for i in 0..rounds as usize {
                *round_ns.add(i) = e.rounds.get(i).copied().unwrap_or(0);
            }
        }
        i32::from(e.light.1)
    }

    pub(crate) fn test_auto_median_log(
        _gpu_id: u32,
        mode: u32,
        reasons: u32,
        median_ns: u64,
        best_ns: u64,
        stores: u32,
        rounds: u32,
    ) {
        // A probe's stores and rounds, or none at all (and no times) when nothing was probed,
        // whether it could not be (NO_PROBE) or was not wanted (SKIPPED).
        use pt_pool::auto_reason::{NO_PROBE, SKIPPED};
        let unprobed = reasons & (NO_PROBE | SKIPPED) != 0;
        if unprobed {
            assert_eq!((stores, rounds, median_ns, best_ns), (0, 0, 0, 0));
        } else {
            assert_eq!((stores, rounds), (pt_pool::AUTO_PROBE_STORES, pt_pool::AUTO_MEDIAN_ROUNDS));
            assert!(best_ns <= median_ns);
        }
        env().calls.push(EnvCall::AutoMedianLog(mode, reasons, median_ns));
    }

    /// What `nv_rs_uvm_pt_pool_hwm_note` (the `uvm_pt_pool_hwm` status) was given.
    static POOL_HWM_NOTES: std::sync::Mutex<std::vec::Vec<u32>> =
        std::sync::Mutex::new(std::vec::Vec::new());
    /// What `nv_rs_uvm_pt_pool_full_once` (the ungated pool-full line) was given.
    static POOL_FULL_ONCE: std::sync::Mutex<std::vec::Vec<(u32, u64, u32)>> =
        std::sync::Mutex::new(std::vec::Vec::new());

    pub(crate) fn test_pool_hwm_note(pages: u32) {
        POOL_HWM_NOTES.lock().unwrap_or_else(|e| e.into_inner()).push(pages);
    }

    pub(crate) fn test_pool_full_once(gpu_id: u32, fb_base: u64, in_use: u32) {
        POOL_FULL_ONCE.lock().unwrap_or_else(|e| e.into_inner()).push((gpu_id, fb_base, in_use));
    }

    /// `uvm_pt_pool_hwm` rises with the pages a pool hands out, one C call
    /// per new mark, and never falls when pages come back; a full pool's first sysmem fallback
    /// reports once (the ungated pr_info_once line) beside diag 0x00a4.
    #[test]
    fn pool_hwm_status_rises_once_per_mark_and_a_full_pool_reports_its_first_fallback() {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        unsafe { *ptr::addr_of_mut!(PT_POOL_HWM) = 0 };
        POOL_HWM_NOTES.lock().unwrap().clear();
        POOL_FULL_ONCE.lock().unwrap().clear();
        rmapi_node::test_trace::clear_diags();
        let _a = pt_pool_alloc(FAKE_POOL_GPU, FAKE_POOL_SESSION).expect("page");
        let b = pt_pool_alloc(FAKE_POOL_GPU, FAKE_POOL_SESSION).expect("page");
        assert_eq!(*POOL_HWM_NOTES.lock().unwrap(), [1, 2]);
        pt_pool_free(FAKE_POOL_GPU, FAKE_POOL_SESSION, b.0);
        assert_eq!(pool.in_use(), 1);
        let _b = pt_pool_alloc(FAKE_POOL_GPU, FAKE_POOL_SESSION).expect("page");
        assert_eq!(*POOL_HWM_NOTES.lock().unwrap(), [1, 2], "back at 2: no new mark");
        while pt_pool_alloc(FAKE_POOL_GPU, FAKE_POOL_SESSION).is_some() {}
        let notes = POOL_HWM_NOTES.lock().unwrap().clone();
        assert_eq!(notes.len(), pt_pool::PT_POOL_PAGES as usize);
        assert!(notes.windows(2).all(|w| w[1] == w[0] + 1));
        assert_eq!(notes.last(), Some(&pt_pool::PT_POOL_PAGES));
        assert_eq!(unsafe { *ptr::addr_of!(PT_POOL_HWM) }, pt_pool::PT_POOL_PAGES);
        let full = [(FAKE_POOL_GPU, FAKE_POOL_FB_BASE, pt_pool::PT_POOL_PAGES)];
        assert_eq!(*POOL_FULL_ONCE.lock().unwrap(), full);
        assert!(pt_pool_alloc(FAKE_POOL_GPU, FAKE_POOL_SESSION).is_none());
        assert_eq!(*POOL_FULL_ONCE.lock().unwrap(), full, "once per pool");
        let diags = rmapi_node::test_trace::take_diags();
        assert_eq!(diags.iter().filter(|d| d.0 == PT_DIAG_POOL_FULL).count(), 1);
        let mut gpus = [0u32; 4];
        let mut vals = [0u64; 16];
        let cnt = nv_rs_uvm_pt_pool_stats_read(gpus.as_mut_ptr(), vals.as_mut_ptr(), 4);
        assert_eq!(cnt, 1);
        assert_eq!(gpus[0], FAKE_POOL_GPU);
        assert_eq!(vals[0], u64::from(pt_pool::PT_POOL_PAGES));
        assert_eq!(vals[1], u64::from(pt_pool::PT_POOL_PAGES));
        assert_eq!(vals[2], u64::from(pt_pool::PT_POOL_PAGES));
        assert_eq!(vals[3], 2, "two full-pool allocation fallbacks recorded");
        drop(pool);
    }

    /// `Some(family)` of the fake GPU's GSP-RM session while a FakeGpuEnv is live (the family
    /// the `fb_carve_top_down` rule reads too); `None`: ask GSP state.
    pub(crate) fn fake_gsp_family(gpu_id: u32) -> Option<Option<Family>> {
        let e = env();
        (e.on && gpu_id == ENV_GPU).then_some(e.carve_scrubber.1)
    }

    pub(crate) fn test_auto_log(_gpu_id: u32, mode: u32, reasons: u32, best_ns: u64, stores: u32) {
        // The probe's store count, or none at all (and no time) when no chunk was probed,
        // whether it could not be (NO_PROBE) or was not wanted (SKIPPED).
        use pt_pool::auto_reason::{NO_PROBE, SKIPPED};
        let unprobed = reasons & (NO_PROBE | SKIPPED) != 0;
        assert_eq!(
            (stores, unprobed && best_ns != 0),
            (if unprobed { 0 } else { pt_pool::AUTO_PROBE_STORES }, false)
        );
        env().calls.push(EnvCall::AutoLog(mode, reasons));
    }

    pub(crate) fn test_resolved_set(mode: u32) {
        env().calls.push(EnvCall::Resolved(mode));
    }

    pub(crate) fn test_pt_vidmem_mode() -> u32 {
        let e = env();
        if e.on { e.vidmem_mode } else { 0 }
    }

    pub(crate) fn test_bar1_store_probe() -> u32 {
        let e = env();
        if e.on { e.bar1_store_probe } else { 0 }
    }

    pub(crate) fn test_fb_carve_top_down() -> bool {
        let e = env();
        e.on && e.carve
    }

    pub(crate) fn test_probe_uc(phys: u64) -> i32 {
        let mut e = env();
        e.calls.push(EnvCall::ProbeUc(phys));
        e.probe_uc_rc
    }

    pub(crate) fn test_probe_wc(io: *mut c_void, _gpu_id: u32) -> i32 {
        let mut e = env();
        e.calls.push(EnvCall::ProbeWc(!io.is_null()));
        e.probe_wc_rc
    }

    static TEST_GPU_BAR1_OVERRIDE: std::sync::Mutex<Option<(u32, u64, u64)>> =
        std::sync::Mutex::new(None);

    pub(crate) fn test_set_gpu_bar1_override(ov: Option<(u32, u64, u64)>) {
        *TEST_GPU_BAR1_OVERRIDE.lock().unwrap() = ov;
    }

    pub(crate) fn test_gpu_bar1(gpu_id: u32, phys: *mut u64, size: *mut u64) -> i32 {
        if let Some((ov_gpu, ov_phys, ov_size)) = *TEST_GPU_BAR1_OVERRIDE.lock().unwrap() {
            if gpu_id == ov_gpu {
                unsafe {
                    *phys = ov_phys;
                    *size = ov_size;
                }
                return 0;
            }
        }
        let e = env();
        if !(e.on && gpu_id == ENV_GPU) {
            return -19;
        }
        unsafe {
            *phys = ENV_BAR1_PHYS;
            *size = e.bar1_size;
        }
        0
    }

    pub(crate) fn test_pt_4k_sysmem() -> u32 {
        let e = env();
        if e.on { e.pt_4k_sysmem } else { 0 }
    }

    /// `Some(MMU v3)` for the fake GPU while a FakeGpuEnv is live; `None`: ask the GPU table.
    pub(crate) fn fake_gpu_mmu_v3(gpu_id: u32) -> Option<bool> {
        let e = env();
        (e.on && gpu_id == ENV_GPU).then_some(e.mmu_v3)
    }

    /// For the fake GPU while a FakeGpuEnv is live: what the `fb_carve_top_down` rule reads of
    /// its copy-engine scrubber (`vram_scrub_ce`, chip family, state); the rule itself runs as
    /// in the module.
    pub(crate) fn test_fake_carve_scrubber(
        gpu_id: u32,
    ) -> Option<(bool, Option<Family>, CarveScrubber)> {
        let e = env();
        (e.on && gpu_id == ENV_GPU).then_some(e.carve_scrubber)
    }

    pub(crate) fn test_carve_refused(gpu_id: u32, why: u32, _region_end: u64, _bar1_size: u64) {
        let mut e = env();
        if e.on && gpu_id == ENV_GPU {
            e.calls.push(EnvCall::CarveRefused(why));
        }
    }

    /// A pool chunk mapping: fresh host memory that the pool I/O stand-ins then act on.
    pub(crate) fn test_pt_ioremap(phys: u64, size: u64) -> *mut c_void {
        let mut e = env();
        if !e.on {
            return ptr::null_mut();
        }
        e.calls.push(EnvCall::Ioremap(phys));
        if !e.map_ok || e.buf != 0 || size != pt_pool::PT_POOL_BYTES {
            return ptr::null_mut();
        }
        let layout = std::alloc::Layout::from_size_align(size as usize, 4096).unwrap();
        let buf = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
        e.buf = buf;
        *FAKE_POOL_MAP.lock().unwrap() = (buf, size as usize);
        buf as *mut c_void
    }

    pub(crate) fn test_pt_iounmap(io: *mut c_void) {
        let mut e = env();
        if !e.on {
            return;
        }
        e.calls.push(EnvCall::Iounmap);
        if e.buf != 0 && io as usize == e.buf {
            fake_env_unmap(&mut e);
        }
    }

    fn fake_env_unmap(e: &mut EnvState) {
        let layout =
            std::alloc::Layout::from_size_align(pt_pool::PT_POOL_BYTES as usize, 4096).unwrap();
        unsafe { std::alloc::dealloc(e.buf as *mut u8, layout) };
        e.buf = 0;
        *FAKE_POOL_MAP.lock().unwrap() = (0, 0);
    }

    /// The fake GPU, live until dropped. Start it under a `RealPtGuard`.
    struct FakeGpuEnv;

    impl FakeGpuEnv {
        fn start(vidmem_mode: u32, bar1_store_probe: u32) -> Self {
            assert!(unsafe { rmapi_node::test_fb_seed(ENV_GPU, 0, (4u64 << 30) - 1) });
            let mut e = env();
            e.on = true;
            e.vidmem_mode = vidmem_mode;
            e.bar1_store_probe = bar1_store_probe;
            e.carve = false;
            e.map_ok = true;
            e.session = ENV_SESSION;
            e.hypervisor = false;
            e.light = (0, true);
            e.rounds = [0; pt_pool::AUTO_MEDIAN_ROUNDS as usize];
            e.pt_4k_sysmem = 0;
            e.mmu_v3 = false;
            e.carve_scrubber = ENV_CARVE_SCRUBBER;
            e.probe_uc_rc = 0;
            e.probe_wc_rc = 0;
            e.bar1_size = ENV_BAR1_SIZE;
            e.calls.clear();
            drop(e);
            rmapi_node::test_reset_carve_refusal_log();
            FakeGpuEnv
        }

        fn calls(&self) -> std::vec::Vec<EnvCall> {
            env().calls.clone()
        }

        fn set_map_ok(&self, ok: bool) {
            env().map_ok = ok;
        }

        fn set_carve(&self, on: bool) {
            env().carve = on;
        }

        /// The host and its BAR1 stores: every `uvm_pt_vidmem=4` round reads `best_ns` too.
        fn set_host(&self, hypervisor: bool, best_ns: u64, canary_ok: bool) {
            let mut e = env();
            e.hypervisor = hypervisor;
            e.light = (best_ns, canary_ok);
            e.rounds = [best_ns; pt_pool::AUTO_MEDIAN_ROUNDS as usize];
        }

        /// The `uvm_pt_vidmem=4` rounds, in ns per store.
        fn set_rounds(&self, per_store: [u64; pt_pool::AUTO_MEDIAN_ROUNDS as usize]) {
            env().rounds = per_store.map(|ns| ns * STORES);
        }

        /// The chip family of the fake GPU's GSP-RM session (the carve rule reads it too).
        fn set_family(&self, family: Option<Family>) {
            env().carve_scrubber.1 = family;
        }

        fn set_session(&self, session: u64) {
            env().session = session;
        }

        fn set_pt_4k_sysmem(&self, raw: u32) {
            env().pt_4k_sysmem = raw;
        }

        fn set_mmu_v3(&self, v3: bool) {
            env().mmu_v3 = v3;
        }

        fn set_carve_scrubber(&self, vram_scrub_ce: bool, family: Option<Family>, state: CarveScrubber) {
            env().carve_scrubber = (vram_scrub_ce, family, state);
        }

        fn set_bar1_size(&self, bytes: u64) {
            env().bar1_size = bytes;
        }

        fn fb_allocs(&self) -> usize {
            unsafe { rmapi_node::test_fb_alloc_count(ENV_GPU) }
        }

        /// The fake GPU's FB touched end: the bound of its unload walk.
        fn touched_end(&self) -> u64 {
            unsafe { rmapi_node::test_fb_touched_end(ENV_GPU) }
        }

        /// The fake GPU's pool slot (active, retired or resolved), if any.
        fn slot(&self) -> Option<&'static mut VidPtPool> {
            let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
            pools.iter_mut().find(|p| p.gpu_id == ENV_GPU)
        }
    }

    impl Drop for FakeGpuEnv {
        fn drop(&mut self) {
            if let Some(p) = self.slot() {
                p.gpu_id = 0;
                p.session = 0;
                p.fb_base = 0;
                p.io = ptr::null_mut();
                p.pages.reset();
                p.full_noted = false;
                p.auto_off = false;
            }
            let mut e = env();
            if e.buf != 0 {
                fake_env_unmap(&mut e);
            }
            e.on = false;
            e.carve = false;
            e.hypervisor = false;
            e.pt_4k_sysmem = 0;
            e.mmu_v3 = false;
            e.carve_scrubber = ENV_CARVE_SCRUBBER;
            e.probe_uc_rc = 0;
            e.probe_wc_rc = 0;
            e.bar1_size = ENV_BAR1_SIZE;
            e.calls.clear();
            drop(e);
            unsafe { rmapi_node::test_fb_purge(ENV_GPU) };
        }
    }

    /// A real tree on the fake pool's GPU: MMU v3 (PDE4 root) or v2 (PDE3 root), page-table
    /// mode `mode` (`Off`: sysmem pages only, as `uvm_pt_vidmem=0` builds it).
    fn make_real_pool_tree(v3: bool, mode: PtVidmemMode) -> SysmemPageTree {
        let mut t = SysmemPageTree::new();
        t.gpu_id = FAKE_POOL_GPU;
        if mode.is_enabled() {
            t.pt_session = FAKE_POOL_SESSION;
            t.set_pt_mode(mode);
        }
        t.mmu_v3 = v3;
        t.is_turing_plus = true;
        t.supports_512m = true;
        let root_level = if v3 { PT_LEVEL_PDE4 } else { PT_LEVEL_PDE3 };
        let root = t.alloc_page(u32::MAX, 0, root_level).expect("root");
        t.token = 0x5e00 | u64::from(v3);
        t.root_phys = t.pages.as_slice()[root].phys.get();
        t.active = true;
        t
    }

    fn fnv(h: &mut u64, v: u64) {
        for b in v.to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Folds everything the GPU or a later operation can see of `t` into `h`: every page's
    /// bookkeeping, address, aperture and level tag, and the 512 qwords of every page still
    /// held (sysmem or pool).
    fn digest_tree(t: &SysmemPageTree, h: &mut u64) {
        let slice = t.pages.as_slice();
        fnv(h, slice.len() as u64);
        for (i, pg) in slice.iter().enumerate() {
            fnv(h, i as u64);
            fnv(
                h,
                u64::from(pg.state.get())
                    | (u64::from(pg.level.get()) << 8)
                    | (u64::from(pg.is_video.get()) << 16)
                    | (u64::from(pg.slot.get()) << 24)
                    | (u64::from(pg.child_count.get()) << 40),
            );
            fnv(h, u64::from(pg.parent.get()));
            fnv(h, pg.phys.get());
            for w in pg.live_mask.iter() {
                fnv(h, w.get());
            }
            let cpu = pg.cpu.get();
            if !cpu.is_null() {
                for q in 0..512usize {
                    fnv(h, unsafe { ptr::read_volatile((cpu as *const u64).add(q)) });
                }
            }
        }
        fnv(h, u64::from(t.vid_pages.get()));
        fnv(h, u64::from(t.free_slot_head.get()));
        fnv(h, u64::from(t.has_pending_free.get()));
        for x in t.last_child.get() {
            fnv(h, u64::from(x));
        }
    }

    /// A fixed script of maps, splits and unmaps over every leaf size, plus syncs that follow no
    /// store; after each step the tree, the pool's pages in use, its BAR1 flush count and the
    /// TLB invalidates so far go into one FNV-1a digest. Run on the baseline page-tree configuration it gives
    /// the constants in `pt_placement_digest_*`: any change to where pages land, what is
    /// written or when it is flushed changes the digest.
    fn run_digest_script(t: &mut SysmemPageTree, pool: &FakePool, rec: &rmapi_node::test_trace::TraceRecording) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let prot = Protection::ReadWrite;
        let kind = t.default_pte_kind();
        let base = 0x10_0000_0000u64;
        let va_a = base + 0x1234_5000;
        let va_b = base + 0x4000_0000;
        let va_c = base + 0x8000_0000;
        let va_d = base + 0xc040_0000;
        let va_e = base + 0x1_0000_0000;
        let mut ptes = [0u64; 300];
        for (i, p) in ptes.iter_mut().enumerate() {
            *p = t.encode_pte_4k(0x9_0000_0000 + (i as u64) * PAGE_4K, false, prot, false, kind);
        }
        let mut big = [0u64; 8];
        for (i, p) in big.iter_mut().enumerate() {
            *p = t.encode_pte_64k(0x6_0000_0000 + (i as u64) * PAGE_64K, true, prot, true, kind);
        }
        let step = |t: &mut SysmemPageTree, n: u64, r: u64, h: &mut u64| {
            fnv(h, n);
            fnv(h, r);
            digest_tree(t, h);
            fnv(h, u64::from(pool.in_use()));
            fnv(h, pool.flushes());
            fnv(h, rec.take().len() as u64);
        };
        let r = t.write_pte_4k(va_a, t.encode_pte_4k(0x9_1000_0000, false, prot, false, kind));
        step(t, 1, r as u64, &mut h);
        let r = t.write_pte_4k_batch(va_b, &ptes);
        step(t, 2, r as u64, &mut h);
        let pte_2m = t.encode_pte_2m(0x5_0020_0000, true, prot, true, kind);
        let r = t.write_pte_2m(va_c, pte_2m) == HugeMapResult::Mapped;
        step(t, 3, r as u64, &mut h);
        let r = t.write_pte_64k_batch(va_d, &big) == HugeMapResult::Mapped;
        step(t, 4, r as u64, &mut h);
        let r = t.write_pte_4k(va_c + 5 * PAGE_4K, t.encode_pte_4k(0x9_2000_0000, false, prot, false, kind));
        step(t, 5, r as u64, &mut h);
        let pte_512m = t.encode_pte_512m(0x2_0000_0000, true, prot, true, kind);
        let r = t.write_pte_512m(va_e, pte_512m) == HugeMapResult::Mapped;
        step(t, 6, r as u64, &mut h);
        t.flush_tlb();
        step(t, 7, 0, &mut h);
        // A sync with no store since the last one: a pool tree drains it all the same.
        t.flush_tlb();
        step(t, 15, 0, &mut h);
        t.unmap_range(va_a, PAGE_4K);
        step(t, 8, 0, &mut h);
        let r = t.unmap_range_opts(va_b + 10 * PAGE_4K, 20 * PAGE_4K, true) == mmu_v2::UnmapResult::Ok;
        step(t, 9, r as u64, &mut h);
        t.flush_tlb();
        step(t, 10, 0, &mut h);
        let r = t.unmap_range_opts(va_e + PAGE_2M, PAGE_2M, true) == mmu_v2::UnmapResult::Ok;
        step(t, 11, r as u64, &mut h);
        t.unmap_range(va_d, 8 * PAGE_64K);
        t.flush_tlb();
        step(t, 12, 0, &mut h);
        let r = t.write_pte_4k(va_a, t.encode_pte_4k(0x9_3000_0000, false, prot, false, kind));
        step(t, 13, r as u64, &mut h);
        t.unmap_range(base, 0x2_0000_0000);
        t.flush_tlb();
        step(t, 14, 0, &mut h);
        t.flush_tlb();
        step(t, 16, 0, &mut h);
        h
    }

    pub(crate) fn test_write64(cpu: *mut c_void, off: u32, val: u64) {
        if !REAL_PT_PAGES.load(core::sync::atomic::Ordering::SeqCst) || cpu.is_null() {
            return;
        }
        unsafe {
            core::ptr::write_volatile((cpu as *mut u8).add(off as usize) as *mut u64, val);
        }
    }

    pub(crate) struct RealPtGuard {
        _lock: Option<std::sync::MutexGuard<'static, ()>>,
    }

    impl RealPtGuard {
        fn start() -> Self {
            let lock = crate::test_lock::lock();
            let mut g = Self::start_held();
            g._lock = Some(lock);
            g
        }

        pub(crate) fn start_held() -> Self {
            REAL_PT_ALLOCS.lock().unwrap().clear();
            PT_ALLOC_FAIL_AT.store(0, core::sync::atomic::Ordering::SeqCst);
            REAL_PT_NEXT_PHYS.store(REAL_PT_PHYS_BASE, core::sync::atomic::Ordering::SeqCst);
            PT_IO_BAD_RUNS.lock().unwrap_or_else(|e| e.into_inner()).clear();
            let _ = pt_io_log_stop();
            #[cfg(not(nv_rs_edu_guest))]
            unsafe { reset_ce_pt_batch_for_test() };
            REAL_PT_PAGES.store(true, core::sync::atomic::Ordering::SeqCst);
            Self { _lock: None }
        }
    }

    impl Drop for RealPtGuard {
        /// Also fails the test when a pool run that the C helpers drop whole was made under the
        /// guard (`PT_IO_BAD_RUNS`), unless the test is failing already.
        fn drop(&mut self) {
            #[cfg(not(nv_rs_edu_guest))]
            unsafe { reset_ce_pt_batch_for_test() };
            REAL_PT_PAGES.store(false, core::sync::atomic::Ordering::SeqCst);
            PT_ALLOC_FAIL_AT.store(0, core::sync::atomic::Ordering::SeqCst);
            let layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
            let ptrs = core::mem::take(&mut *REAL_PT_ALLOCS.lock().unwrap());
            for addr in ptrs {
                unsafe { std::alloc::dealloc(addr as *mut u8, layout) };
            }
            let _ = pt_io_log_stop();
            let bad = core::mem::take(&mut *PT_IO_BAD_RUNS.lock().unwrap_or_else(|e| e.into_inner()));
            if !bad.is_empty() && !std::thread::panicking() {
                panic!("pool runs the C helpers drop whole (offset, count): {bad:?}");
            }
        }
    }

    fn make_real_v2_tree() -> (SysmemPageTree, RealPtGuard) {
        let g = RealPtGuard::start();
        let mut t = SysmemPageTree::new();
        assert!(t.init(0x5151, 0, 0, PtVidmemMode::Off));
        assert!(!t.mmu_v3);
        (t, g)
    }

    fn make_real_v3_tree() -> (SysmemPageTree, RealPtGuard) {
        let g = RealPtGuard::start();
        let mut t = SysmemPageTree::new();
        t.gpu_id = 0;
        t.pt_session = 0;
        t.set_pt_mode(PtVidmemMode::Off);
        t.mmu_v3 = true;
        t.is_turing_plus = true;
        t.supports_512m = true;
        let root = t.alloc_page(u32::MAX, 0, PT_LEVEL_PDE4).expect("PDE4 root");
        t.token = 0x5353;
        t.root_phys = t.pages.as_slice()[root].phys.get();
        t.active = true;
        (t, g)
    }

    fn walk_v2(t: &SysmemPageTree, va: u64) -> [Option<usize>; 5] {
        let (i3, i2, i1, i0, _ip) = mmu_v2::va_indices_4k(va);
        let p2 = t.find_child(0, i3, PT_LEVEL_PDE2);
        let p1 = p2.and_then(|p| t.find_child(p, i2, PT_LEVEL_PDE1));
        let p0 = p1.and_then(|p| t.find_child(p, i1, PT_LEVEL_PDE0));
        let pt4 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_4K));
        let pt64 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_64K));
        [p2, p1, p0, pt4, pt64]
    }

    fn walk_v3(t: &SysmemPageTree, va: u64) -> [Option<usize>; 6] {
        let (i4, i3, i2, i1, i0, _ip) = mmu_v3::va_indices_4k(va);
        let p3 = t.find_pde3(i4);
        let p2 = p3.and_then(|p| t.find_child(p, i3, PT_LEVEL_PDE2));
        let p1 = p2.and_then(|p| t.find_child(p, i2, PT_LEVEL_PDE1));
        let p0 = p1.and_then(|p| t.find_child(p, i1, PT_LEVEL_PDE0));
        let pt4 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_4K));
        let pt64 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_64K));
        [p3, p2, p1, p0, pt4, pt64]
    }

    /// A UVM channel mapping holds a reference on the client-managed
    /// VRAM it maps, as stock's retain does, so the TSG's free cannot hand that VRAM to the next
    /// allocation while the client's GPU VA still reaches it. MAIN and PM of a GR TSG are
    /// mapped, PATCH is not. The TSG's free returns PATCH at once and defers MAIN and PM; the
    /// unmap of MAIN returns MAIN, and the tree's destroy (VA space teardown) returns PM. A TSG
    /// whose buffers UVM never mapped frees all three at once, as before. A failed map takes
    /// no reference.
    #[test]
    fn a_mapped_context_buffer_outlives_its_tsg_until_unmapped() {
        const A: u32 = 0x5e30;
        const CH: u32 = 0x5c00_5e31;
        const TSG: u32 = 0xa06c_5e31;
        const CH2: u32 = 0x5c00_5e32;
        const TSG2: u32 = 0xa06c_5e32;
        const CH3: u32 = 0x5c00_5e33;
        const TSG3: u32 = 0xa06c_5e33;
        const VAS: u32 = 0x5e00_90f2;
        const VA_MAIN: u64 = 0x2_0560_0000;
        const VA_PM: u64 = 0x2_0570_0000;
        let _g = RealPtGuard::start();
        unsafe {
            let (_node, prev, client) = rmapi_node::test_uvm_node_setup(&[A], 0x5d31);
            rmapi_node::test_clear_ctx_bufs();
            rmapi_node::test_fb_purge(A);
            assert!(rmapi_node::test_fb_seed(A, 0, (64u64 << 20) - 1));
            let alloc3 = || {
                [
                    rmapi_node::test_fb_alloc(A, 0x1000),
                    rmapi_node::test_fb_alloc(A, 0x2000),
                    rmapi_node::test_fb_alloc(A, 0x3000),
                ]
            };
            let bufs = alloc3();
            let bufs2 = alloc3();
            rmapi_node::test_route_gr_channel(client, CH, TSG, A, bufs);
            rmapi_node::test_route_gr_channel(client, CH2, TSG2, A, bufs2);
            let token = (u64::from(client) << 32) | u64::from(VAS);
            let mut t = SysmemPageTree::new();
            assert!(t.init(token, A, 0, PtVidmemMode::Off));
            t.owner = current_owner();
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            let pos = trees.push(t).expect("register tree");
            let rm = |object: u32| RmUserObject { control_fd: 77, client, object };
            let mut info = ChannelInfo {
                token: 0,
                runlist_id: 0,
                tsg: None,
                resources: [ChannelResource::default(); 16],
                resource_count: 0,
            };
            assert_eq!(KernelUvmBackend.retain_channel_into(token, &rm(CH), &mut info).unwrap(), status::OK);
            let res = |id: u32| *info.resources[..info.resource_count].iter().find(|r| r.id == id).unwrap();
            let (main, pm) = (res(0), res(1));
            assert_eq!((main.descriptor, pm.descriptor), (bufs[0], bufs[1]));
            assert_eq!(KernelUvmBackend.map_channel_resource(token, &main, VA_MAIN).unwrap(), status::OK);
            assert_eq!(KernelUvmBackend.map_channel_resource(token, &pm, VA_PM).unwrap(), status::OK);
            let state = |b: u64| rmapi_node::test_fb_state(A, b);
            assert_eq!([state(bufs[0]), state(bufs[1]), state(bufs[2])], [(true, true), (true, true), (true, false)]);

            // The TSG goes first: PATCH is returned, MAIN and PM stay allocated for the mappings.
            rmapi_node::test_free_gr_tsg(client, TSG);
            assert_eq!([state(bufs[0]), state(bufs[1]), state(bufs[2])], [(true, true), (true, true), (false, false)]);
            // UVM unregisters MAIN's range: its reference goes, and so does MAIN.
            KernelUvmBackend.unmap_channel_resource(token, VA_MAIN, 0x1000).unwrap();
            assert_eq!([state(bufs[0]), state(bufs[1])], [(false, false), (true, true)]);
            // The VA space goes: PM goes with it.
            trees.as_mut_slice()[pos].destroy();
            assert_eq!(state(bufs[1]), (false, false));

            // A TSG whose buffers UVM never mapped: its free returns all three at once.
            rmapi_node::test_free_gr_tsg(client, TSG2);
            assert_eq!([state(bufs2[0]), state(bufs2[1]), state(bufs2[2])], [(false, false); 3]);

            // A map that fails (its tree cannot take a page-table page) takes no reference.
            let bufs3 = alloc3();
            rmapi_node::test_route_gr_channel(client, CH3, TSG3, A, bufs3);
            let mut t = SysmemPageTree::new();
            assert!(t.init(token, A, 0, PtVidmemMode::Off));
            t.owner = current_owner();
            core::mem::forget(core::mem::replace(&mut trees.as_mut_slice()[pos], t));
            let mut info = ChannelInfo { resource_count: 0, ..info };
            assert_eq!(KernelUvmBackend.retain_channel_into(token, &rm(CH3), &mut info).unwrap(), status::OK);
            let main3 = *info.resources[..info.resource_count].iter().find(|r| r.id == 0).unwrap();
            REAL_PT_PAGES.store(false, core::sync::atomic::Ordering::SeqCst);
            let st = KernelUvmBackend.map_channel_resource(token, &main3, VA_MAIN).unwrap();
            REAL_PT_PAGES.store(true, core::sync::atomic::Ordering::SeqCst);
            assert_eq!(st, status::NO_MEMORY);
            assert_eq!(state(bufs3[0]), (true, false));
            assert!(!trees.as_slice()[pos].has_live_ptes_or_ext_maps());
            trees.as_mut_slice()[pos].destroy();

            rmapi_node::test_uvm_node_teardown(&[A], prev);
        }
    }

    #[test]
    fn f1_v2_unmap_4k_clears_pte_and_unlinks_empty_table() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x7f00_1234_5000u64;
        let pte = 0x0000_0001_2345_6001u64;
        assert!(t.write_pte_4k(va, pte));
        let w = walk_v2(&t, va);
        let pt4 = w[3].expect("4K table after map");
        let ip = ((va >> 12) & 0x1ff) as u32;
        let (i3, _, _, _, _) = mmu_v2::va_indices_4k(va);
        assert_eq!(
            <SysmemPageTree as mmu_v2::PageTableOps>::find_child(&t, 0, i3, mmu_v2::PT_LEVEL_PDE2),
            w[0]
        );
        assert_eq!(t.pages.as_slice()[pt4].read64(ip * 8), pte);
        assert!(t.pages.as_slice()[pt4].mask_has_bit(ip as usize));
        // The GPU walks the entries, not the bookkeeping: PDE0's small half and PDE1's entry
        // point at the tables before the unmap, and the unmap clears both.
        let (_, _, i1, i0, _) = mmu_v2::va_indices_4k(va);
        let (p1, p0) = (w[1].expect("PDE1"), w[2].expect("PDE0"));
        {
            let slice = t.pages.as_slice();
            assert_eq!(
                slice[p0].read64(u32::from(i0) * 16 + 8),
                mmu_v2::make_dual_pde_small_vol(slice[pt4].phys.get(), false, true)
            );
            assert_eq!(
                slice[p1].read64(u32::from(i1) * 8),
                mmu_v2::make_single_pde_vol(slice[p0].phys.get(), false, true)
            );
        }

        t.unmap_range(va, PAGE_4K);
        assert_eq!(t.pages.as_slice()[pt4].read64(ip * 8), 0);
        assert!(!t.pages.as_slice()[pt4].mask_has_bit(ip as usize));
        assert_eq!(t.pages.as_slice()[pt4].state.get(), PT_STATE_PENDING_FREE);
        assert!(walk_v2(&t, va)[3].is_none());
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16 + 8), 0, "PDE0 small half");
        assert_eq!(t.pages.as_slice()[p1].read64(u32::from(i1) * 8), 0, "PDE1 entry of the empty PDE0");
        core::mem::forget(t);
    }

    #[test]
    fn f1_v2_range_cuts_live_leaf_and_unmaps_2m() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x2_0000_0000u64;
        let pte = 0x0000_0040_0000_0001u64;
        assert!(t.write_pte_2m(va, pte) == HugeMapResult::Mapped);
        let p0 = walk_v2(&t, va)[2].expect("PDE0 after 2M map");
        let i0 = ((va >> 21) & 0xff) as u32;
        assert!(mmu_v2::range_cuts_live_leaf(&t, va + PAGE_4K, PAGE_4K));
        assert!(!mmu_v2::range_cuts_live_leaf(&t, va, PAGE_2M));
        assert_eq!(t.pages.as_slice()[p0].read64(i0 * 16), pte, "the leaf was written");

        t.unmap_range(va, PAGE_2M);
        assert_eq!(t.pages.as_slice()[p0].read64(i0 * 16), 0);
        assert!(!t.pages.as_slice()[p0].mask_has_bit(i0 as usize));
        core::mem::forget(t);
    }

    #[test]
    fn f1_v2_split_2m_tags_pte_4k_without_orphaning() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x4_0000_0000u64;
        let pte2m = 0x0000_0080_0000_0001u64;
        assert!(t.write_pte_2m(va, pte2m) == HugeMapResult::Mapped);
        let p0 = walk_v2(&t, va)[2].expect("PDE0");
        let i0 = ((va >> 21) & 0xff) as u16;
        assert!(t.write_pte_4k(va + 5 * PAGE_4K, 0x0000_00ff_0000_0001u64));

        let pt4 = walk_v2(&t, va)[3].expect("4K table after split");
        let slice = t.pages.as_slice();
        let mut live_children = 0usize;
        for pg in slice.iter().skip(1) {
            if pg.state.get() == PT_STATE_LIVE && pg.parent.get() == p0 as u32 && pg.slot.get() == i0
            {
                assert_eq!(pg.level.get(), PT_LEVEL_PTE_4K);
                live_children += 1;
            }
        }
        assert_eq!(live_children, 1, "split table must not be orphaned");
        let live_bits = (0..512).filter(|&b| slice[pt4].mask_has_bit(b)).count();
        assert_eq!(live_bits, 512);
        core::mem::forget(t);
    }

    #[test]
    fn f1_v2_64k_map_succeeds_after_4k_map_and_unmap() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x6_0000_0000u64;
        assert!(t.write_pte_4k(va, 0x0000_0001_0000_0001u64));
        t.unmap_range(va, PAGE_4K);
        assert!(t.write_pte_64k_batch(va, &[0x0000_0002_0000_0001u64]) == HugeMapResult::Mapped);
        core::mem::forget(t);
    }

    #[test]
    fn f1_v2_managed_unmap_clears_live_pte() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x8_0000_0000u64;
        assert!(t.write_pte_4k(va, 0x0000_0003_0000_0001u64));
        let pt4 = walk_v2(&t, va)[3].expect("4K table");
        let res = mmu_v2::managed_unmap_range_break_before_make(&mut t, va, PAGE_4K, true);
        assert_eq!(res, mmu_v2::UnmapResult::Ok);
        assert_eq!(t.pages.as_slice()[pt4].read64(0), 0);
        assert!(!t.pages.as_slice()[pt4].mask_has_bit(0));
        core::mem::forget(t);
    }

    #[test]
    fn f9_v3_range_cuts_live_leaf_detects_2m_and_64k_including_high_va() {
        let (mut t, _g) = make_real_v3_tree();
        // High 57-bit VA with i4 = 1 (bit 56 set) so PDE4 routing is exercised.
        let va_2m = (1u64 << 56) + 0x2000_0000u64;
        let pte_2m = t.encode_pte_2m(0x8000_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_2m(va_2m, pte_2m) == HugeMapResult::Mapped);
        assert!(t.range_cuts_live_leaf_mmu_v3(va_2m + PAGE_4K, PAGE_4K));
        assert!(t.range_cuts_live_leaf_mmu_v3(va_2m, PAGE_4K));
        assert!(!t.range_cuts_live_leaf_mmu_v3(va_2m, PAGE_2M));

        let va_64k = (1u64 << 56) + 0x2020_0000u64;
        let pte_64k = t.encode_pte_64k(0x8020_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_64k_batch(va_64k, &[pte_64k]) == HugeMapResult::Mapped);
        assert!(t.range_cuts_live_leaf_mmu_v3(va_64k + PAGE_4K, PAGE_4K));
        assert!(!t.range_cuts_live_leaf_mmu_v3(va_64k, PAGE_64K));
        core::mem::forget(t);
    }

    #[test]
    fn f9_v3_refuses_v2_2m_split_and_partial_allow_split_unmap_without_clearing_leaf() {
        let (mut t, _g) = make_real_v3_tree();
        let va = 0x2_0000_0000u64;
        let pte_2m = t.encode_pte_2m(0x4000_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
        let (i4, i3, i2, i1, i0, _) = t.va_indices(va);
        let p3 = t.find_pde3(i4).unwrap();
        let p2 = t.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
        let p1 = t.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
        let p0 = t.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();

        // write_pte_4k on a live 2 MiB leaf must refuse rather than running the MMU V2 splitter.
        assert!(!t.write_pte_4k(va + PAGE_4K, 0x1001));
        assert!(t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), pte_2m);

        // Partial allow_split unmap (managed on-demand path) must refuse and keep the 2 MiB leaf intact.
        assert_eq!(
            t.unmap_range_opts(va + PAGE_4K, PAGE_4K, true),
            mmu_v2::UnmapResult::NoMemory
        );
        assert!(t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), pte_2m);

        // Full aligned unmap succeeds and clears the 2 MiB leaf.
        assert_eq!(t.unmap_range_opts(va, PAGE_2M, true), mmu_v2::UnmapResult::Ok);
        assert!(!t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), 0);
        core::mem::forget(t);
    }

    #[test]
    fn f9_external_unmap_cuts_leaf_routes_v3_tree() {
        let (mut t, _g) = make_real_v3_tree();
        let va = 0x2_0000_0000u64;
        let pte_2m = t.encode_pte_2m(0x4000_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
        t.owner = current_owner();
        let token = t.token;
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let pos = trees.push(t).expect("register tree");
        let backend = KernelUvmBackend;
        let cut_partial = backend.external_unmap_cuts_leaf(token, va + PAGE_4K, PAGE_4K);
        let cut_whole = backend.external_unmap_cuts_leaf(token, va, PAGE_2M);
        let parked = core::mem::replace(&mut trees.as_mut_slice()[pos], SysmemPageTree::new());
        core::mem::forget(parked);
        assert!(cut_partial, "v3 partial unmap inside a live 2 MiB leaf must report a cut");
        assert!(!cut_whole);
    }

    #[test]
    fn f9_v3_cut_detected_at_base_only_and_in_512m_leaf() {
        let (mut t, _g) = make_real_v3_tree();
        let va = 0x2_0000_0000u64;
        let pte_2m = t.encode_pte_2m(0x4000_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
        assert!(t.range_cuts_live_leaf_mmu_v3(va + PAGE_4K, PAGE_2M - PAGE_4K));
        let va_512m = 0x4_0000_0000u64;
        let pte_512m = t.encode_pte_512m(0x8000_0000, true, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_512m(va_512m, pte_512m) == HugeMapResult::Mapped);
        assert!(t.range_cuts_live_leaf_mmu_v3(va_512m + PAGE_2M, PAGE_2M));
        assert!(!t.range_cuts_live_leaf_mmu_v3(va_512m, PAGE_512M));
        core::mem::forget(t);
    }

    #[test]
    fn f1_v2_unmap_drops_pte_4k_hint_of_pending_free_table() {
        let (mut t, _g) = make_real_v2_tree();
        let va = 0x7f00_1234_5000u64;
        assert!(t.write_pte_4k(va, 0x0000_0001_2345_6001u64));
        let pt4 = walk_v2(&t, va)[3].expect("4K table");
        t.unmap_range(va, PAGE_4K);
        assert_eq!(t.pages.as_slice()[pt4].state.get(), PT_STATE_PENDING_FREE);
        let last = t.last_child.get();
        assert_ne!(last[SysmemPageTree::hint_slot(PT_LEVEL_PTE_4K)] as usize, pt4);
        core::mem::forget(t);
    }

    // ---- Part A (sysmem_large_pte): sysmem external windows on the real SysmemPageTree ----
    // Every tree test runs on MMU v2 and v3 trees and finds entries through the tree's own
    // level constants (find_pde3 / find_child with PT_LEVEL_*), never mmu_v2's numbering (F1).

    const PA_PROT: Protection = Protection::ReadWrite;

    fn pa_tree(v3: bool) -> (SysmemPageTree, RealPtGuard) {
        if v3 {
            make_real_v3_tree()
        } else {
            make_real_v2_tree()
        }
    }

    /// Another real tree, for a test that already holds the `RealPtGuard`.
    fn pa_new_tree(v3: bool) -> SysmemPageTree {
        let mut t = SysmemPageTree::new();
        if v3 {
            t.mmu_v3 = true;
            t.is_turing_plus = true;
            t.supports_512m = true;
            let root = t.alloc_page(u32::MAX, 0, PT_LEVEL_PDE4).expect("PDE4 root");
            t.token = 0x5353;
            t.root_phys = t.pages.as_slice()[root].phys.get();
            t.active = true;
        } else {
            assert!(t.init(0x5151, 0, 0, PtVidmemMode::Off));
        }
        t
    }

    fn pa_rand(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Pages of a sysmem_large_pte=2 allocation of `count` pages: one order-9 block per whole
    /// 512-page slot (blocks 6 MiB apart, never adjacent), then order-0 tail pages scattered
    /// downwards.
    fn pa_chunked_phys(count: usize) -> std::vec::Vec<u64> {
        let mut v = std::vec::Vec::with_capacity(count);
        let mut b = 0u64;
        while v.len() + 512 <= count {
            let block = 0x1_0000_0000u64 + b * 0x60_0000;
            for i in 0..512u64 {
                v.push(block + i * PAGE_4K);
            }
            b += 1;
        }
        let mut p = 0x7_0000_0000u64;
        while v.len() < count {
            v.push(p);
            p -= 3 * PAGE_4K;
        }
        v
    }

    /// Pages mixing 2 MiB-aligned blocks, contiguous runs that are not 2 MiB aligned, reversed
    /// runs and scattered pages, in segments that do not line up with 512-page slots.
    fn pa_random_phys(seed: &mut u64, count: usize) -> std::vec::Vec<u64> {
        let mut v = std::vec::Vec::with_capacity(count);
        let mut next = 0x1_0000_0000u64;
        while v.len() < count {
            let left = count - v.len();
            match pa_rand(seed) % 4 {
                0 => {
                    for i in 0..left.min(512) as u64 {
                        v.push(next + i * PAGE_4K);
                    }
                }
                1 => {
                    let start = next + PAGE_64K * (1 + pa_rand(seed) % 31);
                    for i in 0..left.min(1 + (pa_rand(seed) % 700) as usize) as u64 {
                        v.push(start + i * PAGE_4K);
                    }
                }
                2 => {
                    let top = next + 0x40_0000;
                    for i in 0..left.min(1 + (pa_rand(seed) % 600) as usize) as u64 {
                        v.push(top - (i + 1) * PAGE_4K);
                    }
                }
                _ => {
                    for _ in 0..left.min(1 + (pa_rand(seed) % 64) as usize) {
                        v.push(0x40_0000_0000 + (pa_rand(seed) % 0x100_0000) * PAGE_4K);
                    }
                }
            }
            next += 0x60_0000;
        }
        v
    }

    /// Maps `pages` pages of `phys` from page `start` at `base` as map_external's sysmem
    /// branch does, in the given mode.
    #[allow(clippy::too_many_arguments)]
    fn pa_map(
        t: &mut SysmemPageTree,
        base: u64,
        phys: &[u64],
        start: usize,
        pages: usize,
        large: bool,
        classify: bool,
        cached: bool,
    ) -> (NvStatus, SysmemMapStats) {
        let mut stats = SysmemMapStats::default();
        let kind = t.default_pte_kind();
        let st = t.map_sysmem_windows(
            base,
            (pages as u64) * PAGE_4K,
            PA_PROT,
            cached,
            kind,
            large,
            classify,
            |first, out: &mut [u64]| {
                let s = start + first as usize;
                if s + out.len() > phys.len() {
                    return false;
                }
                out.copy_from_slice(&phys[s..s + out.len()]);
                true
            },
            &mut stats,
        );
        (st, stats)
    }

    /// The baseline 4 KiB sysmem branch of map_external, with the lookup
    /// reading `phys` instead of the RM allocation.
    #[allow(clippy::too_many_arguments)]
    fn pa_legacy_map(
        tree: &mut SysmemPageTree,
        base: u64,
        length: u64,
        phys: &[u64],
        start_page: usize,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> NvStatus {
        let batch_buf = unsafe { &mut *ptr::addr_of_mut!(UVM_PHYS_BATCH_BUF) };
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            let slot_in_leaf = ((va & (PAGE_2M - 1)) / PAGE_4K) as usize;
            let max_in_leaf = 512 - slot_in_leaf;
            let rem_pages = ((length - cur) / PAGE_4K) as usize;
            let chunk_pages = rem_pages.min(max_in_leaf);
            let page_idx = (cur / PAGE_4K) as usize;
            let s = start_page + page_idx;
            if s + chunk_pages > phys.len() {
                if cur > 0 {
                    tree.unmap_range(base, cur);
                    tree.flush_tlb();
                }
                return status::INVALID_ARGUMENT;
            }
            batch_buf[..chunk_pages].copy_from_slice(&phys[s..s + chunk_pages]);
            let mut i = 0usize;
            while i < chunk_pages {
                batch_buf[i] = tree.encode_pte_4k(batch_buf[i], false, prot, cached, kind);
                i += 1;
            }
            if !tree.write_pte_4k_batch(va, &batch_buf[..chunk_pages]) {
                if cur > 0 {
                    tree.unmap_range(base, cur);
                    tree.flush_tlb();
                }
                return status::NO_MEMORY;
            }
            cur += (chunk_pages as u64) * PAGE_4K;
        }
        status::OK
    }

    /// Full windows of a map whose pages form one contiguous run starting 2 MiB aligned.
    fn pa_promotable_windows(base: u64, phys: &[u64], start: usize, pages: usize) -> u64 {
        pa_expected_hist(base, phys, start, pages)[0]
    }

    /// The natural-contiguity histogram of a map's full windows (512 pages from a 2 MiB VA
    /// boundary), each window classified on its own.
    fn pa_expected_hist(base: u64, phys: &[u64], start: usize, pages: usize) -> [u64; SYSMEM_HIST_BUCKETS] {
        let mut hist = [0u64; SYSMEM_HIST_BUCKETS];
        let mut cur = 0usize;
        while cur < pages {
            let va = base + (cur as u64) * PAGE_4K;
            let slot = ((va & (PAGE_2M - 1)) / PAGE_4K) as usize;
            let len = (pages - cur).min(512 - slot);
            if len == 512 {
                let shape = classify_sysmem_window(&phys[start + cur..start + cur + 512]);
                hist[sysmem_hist_bucket(shape)] += 1;
            }
            cur += len;
        }
        hist
    }

    /// The leaf entry that translates `va`, with its page size, found through the tree's own
    /// level constants on either format.
    fn pa_leaf_at(t: &SysmemPageTree, va: u64) -> Option<(u64, u64)> {
        let (i4, i3, i2, i1, i0, ip) = t.va_indices(va);
        let p3 = t.find_pde3(i4)?;
        let p2 = t.find_child(p3, i3, PT_LEVEL_PDE2)?;
        let p1 = t.find_child(p2, i2, PT_LEVEL_PDE1)?;
        let s = t.pages.as_slice();
        if s[p1].mask_has_bit(usize::from(i1)) {
            return Some((s[p1].read64(u32::from(i1) * 8), PAGE_512M));
        }
        let p0 = t.find_child(p1, i1, PT_LEVEL_PDE0)?;
        if s[p0].mask_has_bit(usize::from(i0)) {
            return Some((s[p0].read64(u32::from(i0) * 16), PAGE_2M));
        }
        let pt = t.find_child(p0, i0, PT_LEVEL_PTE_4K)?;
        if s[pt].mask_has_bit(usize::from(ip)) {
            return Some((s[pt].read64(u32::from(ip) * 8), PAGE_4K));
        }
        None
    }

    /// Every page of the map translates to its own physical page with the sysmem aperture
    /// and the map's attributes, through a 2 MiB leaf (only on a 2 MiB VA boundary, over 512
    /// contiguous pages) or a 4 KiB PTE. Returns (2 MiB leaves, 4 KiB PTEs).
    fn pa_check_translation(
        t: &SysmemPageTree,
        base: u64,
        phys: &[u64],
        start: usize,
        pages: usize,
        cached: bool,
    ) -> (usize, usize) {
        let kind = t.default_pte_kind();
        let (mut n2m, mut n4k) = (0usize, 0usize);
        let mut i = 0usize;
        while i < pages {
            let va = base + (i as u64) * PAGE_4K;
            let (pte, size) = pa_leaf_at(t, va).expect("every page of the map is mapped");
            assert_eq!((pte >> 1) & 3, 2, "SYSTEM_COHERENT aperture at {va:#x}");
            if size == PAGE_2M {
                assert_eq!(va & (PAGE_2M - 1), 0, "2 MiB leaf reached mid-window at {va:#x}");
                let p0 = phys[start + i];
                assert_eq!(pte, t.encode_pte_2m(p0, false, PA_PROT, cached, kind));
                for j in 0..512usize {
                    assert_eq!(phys[start + i + j], p0 + (j as u64) * PAGE_4K);
                }
                n2m += 1;
                i += 512;
            } else {
                assert_eq!(size, PAGE_4K);
                assert_eq!(pte, t.encode_pte_4k(phys[start + i], false, PA_PROT, cached, kind));
                n4k += 1;
                i += 1;
            }
        }
        (n2m, n4k)
    }

    /// Every live child is pointed at by its parent's entry in the format's PDE encoding
    /// (sysmem children, VOL=1), and no 2 MiB leaf shares a PDE0 slot with a table.
    fn pa_check_pde_links(t: &SysmemPageTree) {
        let s = t.pages.as_slice();
        for (c, pg) in s.iter().enumerate().skip(1) {
            if pg.state.get() != PT_STATE_LIVE {
                continue;
            }
            let p = pg.parent.get() as usize;
            let slot = u32::from(pg.slot.get());
            let lvl = pg.level.get();
            let phys = pg.phys.get();
            let (entry, want) = if lvl == PT_LEVEL_PTE_4K {
                let want = if t.mmu_v3 {
                    mmu_v3::make_dual_pde_small_vol(phys, false, true)
                } else {
                    mmu_v2::make_dual_pde_small_vol(phys, false, true)
                };
                (s[p].read64(slot * 16 + 8), want)
            } else if lvl == PT_LEVEL_PTE_64K {
                let want = if t.mmu_v3 {
                    mmu_v3::make_dual_pde_big_vol(phys, false, true)
                } else {
                    mmu_v2::make_dual_pde_big_vol(phys, false, true)
                };
                (s[p].read64(slot * 16), want)
            } else {
                let want = if t.mmu_v3 {
                    mmu_v3::make_single_pde_vol(phys, false, true)
                } else {
                    mmu_v2::make_single_pde_vol(phys, false, true)
                };
                (s[p].read64(slot * 8), want)
            };
            assert_eq!(entry, want, "page {c} level {lvl} under {p} slot {slot}");
            if lvl == PT_LEVEL_PTE_4K || lvl == PT_LEVEL_PTE_64K {
                assert!(!s[p].mask_has_bit(slot as usize), "2 MiB leaf beside a table, slot {slot}");
            }
        }
    }

    /// What a tree holds apart from where its page-table pages live: per page its level,
    /// parent, slot, state, child count and live mask; every entry of live leaf tables; and
    /// the 2 MiB and 512 MiB leaf entries of live directories.
    fn pa_tree_image(t: &SysmemPageTree) -> std::vec::Vec<u64> {
        let mut v = std::vec::Vec::new();
        for pg in t.pages.as_slice() {
            let lvl = pg.level.get();
            v.push(u64::from(lvl));
            v.push(u64::from(pg.parent.get()));
            v.push(u64::from(pg.slot.get()));
            v.push(u64::from(pg.state.get()));
            v.push(u64::from(pg.child_count.get()));
            for w in &pg.live_mask {
                v.push(w.get());
            }
            if pg.state.get() != PT_STATE_LIVE {
                continue;
            }
            if lvl == PT_LEVEL_PTE_4K || lvl == PT_LEVEL_PTE_64K {
                for k in 0..512u32 {
                    v.push(pg.read64(k * 8));
                }
            } else if lvl == PT_LEVEL_PDE0 {
                for k in 0..256u32 {
                    if pg.mask_has_bit(k as usize) {
                        v.push(pg.read64(k * 16));
                        v.push(pg.read64(k * 16 + 8));
                    }
                }
            } else if lvl == PT_LEVEL_PDE1 {
                for k in 0..512u32 {
                    if pg.mask_has_bit(k as usize) {
                        v.push(pg.read64(k * 8));
                    }
                }
            }
        }
        v
    }

    #[test]
    fn pa_window_classes() {
        let aligned: std::vec::Vec<u64> = (0..512u64).map(|i| 0x4000_0000 + i * PAGE_4K).collect();
        let s = classify_sysmem_window(&aligned);
        assert!(s.leaf_2m && s.groups_64k == 32 && sysmem_hist_bucket(s) == 0);
        // Contiguous and 64 KiB aligned but not 2 MiB aligned: every group, no leaf.
        let off64: std::vec::Vec<u64> = (0..512u64).map(|i| 0x4001_0000 + i * PAGE_4K).collect();
        let s = classify_sysmem_window(&off64);
        assert!(!s.leaf_2m && s.groups_64k == 32 && sysmem_hist_bucket(s) == 1);
        // Contiguous but only 4 KiB aligned (the shape of a map offset by one page).
        let off4: std::vec::Vec<u64> = (0..512u64).map(|i| 0x4000_1000 + i * PAGE_4K).collect();
        let s = classify_sysmem_window(&off4);
        assert!(!s.leaf_2m && s.groups_64k == 0 && sysmem_hist_bucket(s) == 4);
        let rev: std::vec::Vec<u64> = (0..512u64).map(|i| 0x4020_0000 - (i + 1) * PAGE_4K).collect();
        let s = classify_sysmem_window(&rev);
        assert!(!s.leaf_2m && s.groups_64k == 0 && sysmem_hist_bucket(s) == 4);
        let mut swap = aligned.clone();
        swap.swap(100, 101);
        let s = classify_sysmem_window(&swap);
        assert!(!s.leaf_2m && s.groups_64k == 31 && sysmem_hist_bucket(s) == 2);
        let mut half = aligned.clone();
        for g in (0..32usize).step_by(2) {
            half[g * 16 + 3] += 0x100_0000;
        }
        let s = classify_sysmem_window(&half);
        assert!(!s.leaf_2m && s.groups_64k == 16 && sysmem_hist_bucket(s) == 2);
        let mut few = aligned.clone();
        for g in 0..31usize {
            few[g * 16 + 5] ^= 0x8000_0000;
        }
        let s = classify_sysmem_window(&few);
        assert!(!s.leaf_2m && s.groups_64k == 1 && sysmem_hist_bucket(s) == 3);
        // A tail window never takes a leaf; an incomplete last group is not counted.
        let s = classify_sysmem_window(&aligned[..511]);
        assert!(!s.leaf_2m && s.groups_64k == 31);
        let s = classify_sysmem_window(&[]);
        assert!(!s.leaf_2m && s.groups_64k == 0);
    }

    /// A sysmem 2 MiB leaf is the 4 KiB PTE of its first page (aperture, VOL or PCF, read-only,
    /// atomics and kind all carried over) on both formats, and never the VRAM encoding.
    #[test]
    fn pa_2m_sysmem_leaf_is_the_4k_pte_of_its_first_page_v2_v3() {
        for v3 in [false, true] {
            let (t, _g) = pa_tree(v3);
            let kind = t.default_pte_kind();
            for prot in [Protection::ReadOnly, Protection::ReadWrite, Protection::ReadWriteAtomic] {
                for cached in [false, true] {
                    let p = 0x12_3460_0000u64;
                    let leaf = t.encode_pte_2m(p, false, prot, cached, kind);
                    assert_eq!(leaf, t.encode_pte_4k(p, false, prot, cached, kind));
                    assert_eq!((leaf >> 1) & 3, 2, "SYSTEM_COHERENT aperture");
                    assert_ne!(leaf, t.encode_pte_2m(p, true, prot, cached, kind));
                }
            }
            core::mem::forget(t);
        }
    }

    /// Whole 2 MiB windows of contiguous, 2 MiB-aligned pages get one SYSTEM_COHERENT leaf
    /// each (on v3 also at a VA with bit 56 set), and unmap clears them.
    #[test]
    fn pa_aligned_contiguous_windows_get_2m_leaves_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let phys = pa_chunked_phys(1024);
            let bases: &[u64] = if v3 {
                &[0x7a37_eba0_0000, (1u64 << 56) + 0x4000_0000]
            } else {
                &[0x7a37_eba0_0000]
            };
            for &base in bases {
                for cached in [false, true] {
                    let (st, stats) = pa_map(&mut t, base, &phys, 0, 1024, true, false, cached);
                    assert_eq!(st, status::OK);
                    assert_eq!((stats.leaves_2m, stats.ptes_4k, stats.subtable_fallbacks), (2, 0, 0));
                    assert_eq!(stats.hist, [2, 0, 0, 0, 0]);
                    assert_eq!(pa_check_translation(&t, base, &phys, 0, 1024, cached), (2, 0));
                    pa_check_pde_links(&t);
                    t.unmap_range(base, 1024 * PAGE_4K);
                    assert!(pa_leaf_at(&t, base).is_none());
                    assert!(pa_leaf_at(&t, base + PAGE_2M).is_none());
                }
            }
            core::mem::forget(t);
        }
    }

    /// The 0x5ec000 and 0x8d1000 maps of run 010113 on a sysmem_large_pte=2 allocation: whole
    /// windows take 2 MiB leaves, the tails (492 and 209 pages) keep 4 KiB PTEs.
    #[test]
    fn pa_010113_shapes_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            for (bytes, leaves, ptes) in [(0x5ec000u64, 2u64, 492u64), (0x8d1000, 4, 209)] {
                let pages = (bytes / PAGE_4K) as usize;
                let phys = pa_chunked_phys(pages);
                let base = 0x7a37_eba0_0000u64;
                let (st, stats) = pa_map(&mut t, base, &phys, 0, pages, true, true, false);
                assert_eq!(st, status::OK);
                assert_eq!((stats.leaves_2m, stats.ptes_4k), (leaves, ptes));
                assert_eq!(stats.hist, [leaves, 0, 0, 0, 0]);
                assert_eq!(
                    pa_check_translation(&t, base, &phys, 0, pages, false),
                    (leaves as usize, ptes as usize)
                );
                pa_check_pde_links(&t);
                t.unmap_range(base, bytes);
                assert!(pa_leaf_at(&t, base).is_none());
                assert!(pa_leaf_at(&t, base + bytes - PAGE_4K).is_none());
            }
            core::mem::forget(t);
        }
    }

    /// Windows that are not one contiguous 2 MiB-aligned run keep 4 KiB PTEs at
    /// sysmem_large_pte=2: non-contiguous, reversed, contiguous but offset by one page (a map
    /// offset into two adjacent blocks), a VA 64 KiB into its 2 MiB slot, and a tail.
    #[test]
    fn pa_non_contiguous_reversed_offset_tail_windows_stay_4k_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let mut swapped = pa_chunked_phys(512);
            swapped.swap(7, 300);
            let reversed: std::vec::Vec<u64> =
                (0..512u64).map(|i| 0x1_0020_0000 - (i + 1) * PAGE_4K).collect();
            let adjacent: std::vec::Vec<u64> =
                (0..1024u64).map(|i| 0x3_0000_0000 + i * PAGE_4K).collect();
            let chunked = pa_chunked_phys(1024);
            // (pages, first page, page count, VA offset into the 2 MiB slot, histogram)
            let cases: [(&[u64], usize, usize, u64, [u64; 5]); 5] = [
                (&swapped, 0, 512, 0, [0, 0, 1, 0, 0]),
                (&reversed, 0, 512, 0, [0, 0, 0, 0, 1]),
                (&adjacent, 1, 512, 0, [0, 0, 0, 0, 1]),
                (&chunked, 0, 1024, PAGE_64K, [0, 1, 0, 0, 0]),
                (&chunked, 0, 511, 0, [0, 0, 0, 0, 0]),
            ];
            for (k, (phys, start, pages, va_off, hist)) in cases.iter().enumerate() {
                let va = 0x2_0000_0000u64 + (k as u64) * 0x1000_0000 + va_off;
                let (st, stats) = pa_map(&mut t, va, phys, *start, *pages, true, true, false);
                assert_eq!(st, status::OK, "case {k}");
                assert_eq!((stats.leaves_2m, stats.ptes_4k), (0, *pages as u64), "case {k}");
                assert_eq!(stats.hist, *hist, "case {k}");
                assert_eq!(pa_check_translation(&t, va, phys, *start, *pages, false), (0, *pages));
            }
            pa_check_pde_links(&t);
            core::mem::forget(t);
        }
    }

    /// A 2 MiB slot that already holds a 4 KiB table takes the 4 KiB batch (HasSubtable).
    #[test]
    fn pa_has_subtable_falls_back_to_4k_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x4_0000_0000u64;
            let kind = t.default_pte_kind();
            let other = t.encode_pte_4k(0x9_9999_9000, false, PA_PROT, false, kind);
            assert!(t.write_pte_4k(base + 5 * PAGE_4K, other));
            let phys = pa_chunked_phys(512);
            let (st, stats) = pa_map(&mut t, base, &phys, 0, 512, true, false, false);
            assert_eq!(st, status::OK);
            assert_eq!((stats.leaves_2m, stats.ptes_4k, stats.subtable_fallbacks), (0, 512, 1));
            assert_eq!(pa_check_translation(&t, base, &phys, 0, 512, false), (0, 512));
            pa_check_pde_links(&t);
            core::mem::forget(t);
        }
    }

    /// A lookup that fails in the second window undoes the first window's 2 MiB leaf.
    #[test]
    fn pa_lookup_failure_undoes_the_2m_leaf_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x6_0000_0000u64;
            let phys = pa_chunked_phys(512);
            let (st, stats) = pa_map(&mut t, base, &phys, 0, 1024, true, false, false);
            assert_eq!(st, status::INVALID_ARGUMENT);
            assert_eq!(stats.leaves_2m, 1);
            assert!(pa_leaf_at(&t, base).is_none());
            core::mem::forget(t);
        }
    }

    /// sysmem_large_pte=0 keeps today's path. Over random maps (VA alignment, map offset,
    /// length, cache mode, chunked or mixed pages), map_sysmem_windows with large=false, with
    /// or without the gsp_debug classification, builds exactly the tree the loop
    /// map_external ran before Part A builds (pa_legacy_map); with large=true it builds the
    /// same tree whenever no window is a contiguous 2 MiB-aligned run, and otherwise one that
    /// translates every page to the same address.
    #[test]
    fn pa_mode0_writes_what_the_pre_part_a_loop_wrote_v2_v3() {
        for v3 in [false, true] {
            let _g = RealPtGuard::start();
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(v3);
            let mut promoted = 0u64;
            for round in 0..64u64 {
                let pages = 1 + (pa_rand(&mut seed) % 2600) as usize;
                let start = (pa_rand(&mut seed) % 3) as usize * 256;
                let phys = if pa_rand(&mut seed) & 1 == 0 {
                    pa_chunked_phys(start + pages)
                } else {
                    pa_random_phys(&mut seed, start + pages)
                };
                let va_off = [0u64, PAGE_4K, PAGE_64K, PAGE_2M - PAGE_4K][(pa_rand(&mut seed) % 4) as usize];
                let base = 0x10_0000_0000u64 + round * 0x4000_0000 + va_off;
                let cached = pa_rand(&mut seed) & 1 == 1;
                let length = (pages as u64) * PAGE_4K;
                let mut legacy = pa_new_tree(v3);
                let kind = legacy.default_pte_kind();
                assert_eq!(
                    pa_legacy_map(&mut legacy, base, length, &phys, start, PA_PROT, cached, kind),
                    status::OK
                );
                let want = pa_tree_image(&legacy);
                let hist = pa_expected_hist(base, &phys, start, pages);
                for classify in [false, true] {
                    let mut t = pa_new_tree(v3);
                    let (st, stats) = pa_map(&mut t, base, &phys, start, pages, false, classify, cached);
                    assert_eq!(st, status::OK);
                    assert_eq!((stats.leaves_2m, stats.ptes_4k), (0, pages as u64));
                    assert_eq!(pa_tree_image(&t), want, "round {round} classify {classify}");
                    // gsp_debug classifies every full window at sysmem_large_pte=0 too.
                    let want_hist = if classify { hist } else { [0; SYSMEM_HIST_BUCKETS] };
                    assert_eq!(stats.hist, want_hist, "round {round} classify {classify}");
                    pa_check_pde_links(&t);
                    core::mem::forget(t);
                }
                let windows = pa_promotable_windows(base, &phys, start, pages);
                let mut t = pa_new_tree(v3);
                let (st, stats) = pa_map(&mut t, base, &phys, start, pages, true, false, cached);
                assert_eq!(st, status::OK);
                assert_eq!(stats.leaves_2m, windows, "round {round}");
                assert_eq!(stats.hist, hist, "round {round} large");
                if windows == 0 {
                    assert_eq!(pa_tree_image(&t), want, "round {round} large");
                }
                assert_eq!(
                    pa_check_translation(&t, base, &phys, start, pages, cached),
                    (windows as usize, pages - 512 * windows as usize)
                );
                pa_check_pde_links(&t);
                promoted += windows;
                core::mem::forget(t);
                core::mem::forget(legacy);
            }
            assert!(promoted > 0, "the random maps include promotable windows");
        }
    }

    /// A partial external unmap through a sysmem 2 MiB leaf is refused (as stock refuses a cut
    /// through a big-page map) and counted once, on MMU v2 and v3, through the same backend
    /// call va_space's unmap_external makes; a whole-leaf range and a cut in the 4 KiB tail
    /// are not refused.
    #[test]
    fn pa_partial_cut_of_a_sysmem_2m_leaf_is_refused_and_counted_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x7a37_eba0_0000u64;
            let phys = pa_chunked_phys(1124);
            let (st, stats) = pa_map(&mut t, base, &phys, 0, 1124, true, false, false);
            assert_eq!(st, status::OK);
            assert_eq!((stats.leaves_2m, stats.ptes_4k), (2, 100));
            let tail = base + 2 * PAGE_2M;
            if v3 {
                assert!(t.range_cuts_live_leaf_mmu_v3(base + PAGE_4K, PAGE_4K));
                assert!(t.range_cuts_live_leaf_mmu_v3(base, PAGE_2M + PAGE_4K));
                assert!(!t.range_cuts_live_leaf_mmu_v3(base, PAGE_2M));
                assert!(!t.range_cuts_live_leaf_mmu_v3(tail + PAGE_4K, PAGE_4K));
            } else {
                assert!(mmu_v2::range_cuts_live_leaf(&t, base + PAGE_4K, PAGE_4K));
                assert!(mmu_v2::range_cuts_live_leaf(&t, base, PAGE_2M + PAGE_4K));
                assert!(!mmu_v2::range_cuts_live_leaf(&t, base, PAGE_2M));
                assert!(!mmu_v2::range_cuts_live_leaf(&t, tail + PAGE_4K, PAGE_4K));
            }
            t.owner = current_owner();
            let token = t.token;
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let pos = trees.push(t).expect("register tree");
            let backend = KernelUvmBackend;
            rmapi_node::test_trace::clear_diags();
            let before = SYSMEM_PTE_COUNTERS[SPT_REFUSED_CUTS].load(Ordering::Relaxed);
            let cut_mid = backend.external_unmap_cuts_leaf(token, base + PAGE_4K, PAGE_2M);
            let cut_whole = backend.external_unmap_cuts_leaf(token, base, 2 * PAGE_2M);
            let cut_tail = backend.external_unmap_cuts_leaf(token, tail + PAGE_4K, PAGE_4K);
            let after = SYSMEM_PTE_COUNTERS[SPT_REFUSED_CUTS].load(Ordering::Relaxed);
            let diags = rmapi_node::test_trace::take_diags();
            let parked = core::mem::replace(&mut trees.as_mut_slice()[pos], SysmemPageTree::new());
            core::mem::forget(parked);
            assert!(cut_mid, "a cut through a sysmem 2 MiB leaf is refused");
            assert!(!cut_whole && !cut_tail);
            assert_eq!(after - before, 1);
            let refused: std::vec::Vec<&(u32, u64, u64, u64, u64)> =
                diags.iter().filter(|d| d.0 == SYSMEM_DIAG_REFUSED_CUT).collect();
            assert_eq!(
                refused,
                [&(SYSMEM_DIAG_REFUSED_CUT, token, base + PAGE_4K, PAGE_2M, u64::from(v3))]
            );
        }
    }

    /// note_sysmem_map adds each map to the session counters (and diag 0x003a), and the
    /// unload report hands them to nv_rs_sysmem_pte_report.
    #[test]
    fn pa_session_counters_and_report() {
        let _lock = crate::test_lock::lock();
        let before: std::vec::Vec<u64> =
            SYSMEM_PTE_COUNTERS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        rmapi_node::test_trace::clear_diags();
        let big = SysmemMapStats {
            leaves_2m: 2,
            ptes_4k: 492,
            subtable_fallbacks: 1,
            hist: [2, 0, 1, 0, 0],
        };
        // Timed (gsp_debug) and write-back; the TLB time saturates in its 32-bit half.
        let timed_wb = SysmemMapNote {
            pte_ns: 0x1234,
            tlb_ns: 0x5_0000_0000,
            wb: true,
        };
        note_sysmem_map(0x5c00_0077, 0x7a37_eba0_0000, 0x5ec000, &big, &timed_wb);
        let small = SysmemMapStats {
            ptes_4k: 16,
            ..SysmemMapStats::default()
        };
        // Write-back but under 2 MiB: in neither term of the 95 % rule.
        let wb = SysmemMapNote {
            wb: true,
            ..SysmemMapNote::default()
        };
        note_sysmem_map(0x5c00_0078, 0x7a37_ec00_0000, 0x10000, &small, &wb);
        // Exactly 2 MiB is a map of "2 MiB or more"; not write-back nv_alloc_pages memory (a
        // write-combined object, say), so not in the write-back terms.
        let one = SysmemMapStats {
            leaves_2m: 1,
            hist: [1, 0, 0, 0, 0],
            ..SysmemMapStats::default()
        };
        note_sysmem_map(0x5c00_0079, 0x7a37_ec20_0000, PAGE_2M, &one, &SysmemMapNote::default());
        let diags = rmapi_node::test_trace::take_diags();
        sysmem_pte_report();
        let got = rmapi_node::test_trace::take_sysmem_report();
        assert_eq!(got.len(), SPT_COUNT);
        let delta = |i: usize| got[i] - before[i];
        assert_eq!(delta(SPT_MAPS), 3);
        assert_eq!(delta(SPT_MAP_BYTES), 0x5ec000 + 0x10000 + PAGE_2M);
        assert_eq!(delta(SPT_BYTES_2M), 3 * PAGE_2M);
        assert_eq!(delta(SPT_BYTES_64K), 0);
        assert_eq!(delta(SPT_BYTES_4K), (492 + 16) * PAGE_4K);
        assert_eq!(delta(SPT_GE2M_BYTES), 0x5ec000 + PAGE_2M);
        assert_eq!(delta(SPT_WB_GE2M_BYTES), 0x5ec000);
        assert_eq!(delta(SPT_WB_BYTES_2M), 2 * PAGE_2M);
        assert_eq!(delta(SPT_SUBTABLE_FALLBACKS), 1);
        assert_eq!(delta(SPT_HIST), 3);
        assert_eq!(delta(SPT_HIST + 2), 1);
        assert_eq!(
            diags,
            [
                (
                    SYSMEM_DIAG_MAP_LEAVES,
                    (0x1234 << 32) | 0x5c00_0077,
                    0x7a37_eba0_0000,
                    (0xffff_ffff << 32) | 2,
                    492
                ),
                (SYSMEM_DIAG_MAP_LEAVES, 0x5c00_0078, 0x7a37_ec00_0000, 0, 16),
                (SYSMEM_DIAG_MAP_LEAVES, 0x5c00_0079, 0x7a37_ec20_0000, 1, 0),
            ]
        );
    }

    /// rmapi_node.c reads the report by its NV_RS_UPC_* enum: every NV_RS_UPC_<X> has the
    /// value of SPT_<X>, and NV_RS_UPC_COUNT is SPT_COUNT.
    #[test]
    fn pa_report_layout_matches_rmapi_node_c() {
        let src = std::fs::read_to_string("kernel-open/nvidia/rmapi_node.c")
            .expect("run-kernel-tests.sh runs the tests from the repository root");
        let at = src.find("enum nv_rs_uvm_sysmem_counter {").expect("NV_RS_UPC enum");
        let body = &src[at..];
        let body = &body[body.find('{').unwrap() + 1..body.find("};").unwrap()];
        let mut c_layout = std::vec::Vec::new();
        for item in body.split(',') {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            let (name, value) = item.split_once('=').expect("explicit values");
            c_layout.push((
                name.trim().trim_start_matches("NV_RS_UPC_").to_owned(),
                value.trim().parse::<usize>().expect("a number"),
            ));
        }
        let rust_layout = [
            ("MAPS", SPT_MAPS),
            ("MAP_BYTES", SPT_MAP_BYTES),
            ("BYTES_2M", SPT_BYTES_2M),
            ("BYTES_64K", SPT_BYTES_64K),
            ("BYTES_4K", SPT_BYTES_4K),
            ("GE2M_BYTES", SPT_GE2M_BYTES),
            ("SUBTABLE_FALLBACKS", SPT_SUBTABLE_FALLBACKS),
            ("REFUSED_CUTS", SPT_REFUSED_CUTS),
            ("HIST", SPT_HIST),
            ("PTE_NS", SPT_PTE_NS),
            ("PTE_CALLS", SPT_PTE_CALLS),
            ("TLB_NS", SPT_TLB_NS),
            ("TLB_CALLS", SPT_TLB_CALLS),
            ("V2_GUARD", SPT_V2_GUARD),
            ("WB_GE2M_BYTES", SPT_WB_GE2M_BYTES),
            ("WB_BYTES_2M", SPT_WB_BYTES_2M),
            ("COUNT", SPT_COUNT),
        ];
        let rust_layout: std::vec::Vec<(std::string::String, usize)> =
            rust_layout.iter().map(|(n, v)| ((*n).to_owned(), *v)).collect();
        assert_eq!(c_layout, rust_layout);
    }

    /// The cleanup below links free_managed_range_slot in. No host test makes a managed range,
    /// and the cleanup test parks the table empty, so this stand-in is never reached.
    #[no_mangle]
    extern "C" fn nv_rs_uvm_free_managed_pages(_cpu_pages: *const *mut c_void, _count: u32) {
        panic!("no host test frees managed pages");
    }

    /// Module unload ends with the session report: nv_rs_uvm_node_cleanup itself hands the
    /// counters, as they stand, to nv_rs_sysmem_pte_report (whose stub keeps them). Every
    /// hardware pass rule for single-GPU Raptor Lake bench and ESXi hypervisor guest reads that line. The tables the cleanup walks are
    /// parked first, so it releases nothing another test left, and are put back after.
    #[test]
    fn pa_module_cleanup_reports_the_session_counters() {
        let _lock = crate::test_lock::lock();
        // SAFETY (each block): the test lock serializes every host test that touches them.
        let parked = unsafe {
            (
                mem::replace(&mut *ptr::addr_of_mut!(PAGE_TREES), KernelVec::new()),
                mem::replace(&mut *ptr::addr_of_mut!(MANAGED_RANGES), KernelVec::new()),
                mem::replace(&mut *ptr::addr_of_mut!(SEM_POOLS), SemaphorePoolTable::new()),
                mem::replace(
                    &mut *ptr::addr_of_mut!(GOLDEN_TREE_REG),
                    nv_rs_core::rmapi::gsp_route::GoldenTreeRegistry::new(),
                ),
                mem::replace(
                    &mut *ptr::addr_of_mut!(GOLDEN_PAGE_TREES),
                    [const { SysmemPageTree::new() }; MAX_GOLDEN_TREES],
                ),
            )
        };
        // The first and the last counter move, so a zeroed, short or shifted snapshot fails.
        spt_add(SPT_MAPS, 1);
        spt_add(SPT_REFUSED_CUTS, 1);
        spt_add(SPT_COUNT - 1, PAGE_2M);
        let want = pa_counters();
        let _ = rmapi_node::test_trace::take_sysmem_report();
        unsafe { nv_rs_uvm_node_cleanup() };
        let got = rmapi_node::test_trace::take_sysmem_report();
        unsafe {
            let empty_trees = mem::replace(&mut *ptr::addr_of_mut!(PAGE_TREES), parked.0);
            let empty_ranges = mem::replace(&mut *ptr::addr_of_mut!(MANAGED_RANGES), parked.1);
            *ptr::addr_of_mut!(SEM_POOLS) = parked.2;
            *ptr::addr_of_mut!(GOLDEN_TREE_REG) = parked.3;
            *ptr::addr_of_mut!(GOLDEN_PAGE_TREES) = parked.4;
            assert_eq!((empty_trees.len(), empty_ranges.len()), (0, 0));
        }
        assert_eq!(got.len(), SPT_COUNT, "the cleanup made no sysmem_pte report");
        assert_eq!(got[..], want[..]);
    }

    /// rmapi_node.c's block-record bookkeeping, read from the source as the layout test reads
    /// the enum, because no host test compiles the allocator: nv_alloc_pages sets the record's
    /// chunked flag in one place, after the order-9 fill, and moves the three record counters
    /// only in the `if (alloc->chunked)` block after the record is made; the last put returns a
    /// chunked record's pages through nv_rs_sysmem_chunk_release and counts them freed there
    /// alone. A merge that drops the flag (block pages would go to the order-0 pool with every
    /// session-line rule still green) or moves a counter out of that block fails here.
    #[test]
    fn f15_rmapi_node_c_numa_allocs_always_zero_pages() {
        let c_src = include_str!("../../../kernel-open/nvidia/rmapi_node.c");
        let start = c_src
            .find("static u32 nv_rs_rmapi_os_alloc_pages_impl(")
            .expect("nv_rs_rmapi_os_alloc_pages_impl missing");
        let tail = &c_src[start..];
        let end = tail
            .find("
u32 nv_rs_rmapi_os_alloc_pages(")
            .expect("end of nv_rs_rmapi_os_alloc_pages_impl missing");
        let body = &tail[..end];
        let mut checked = 0usize;
        for call_pat in ["alloc_pages_bulk_array_node(", "alloc_pages_node("] {
            let mut pos = 0usize;
            while let Some(rel) = body[pos..].find(call_pat) {
                let abs = pos + rel;
                let stmt_end = body[abs..].find(';').expect("call must end with ';'");
                let stmt = &body[abs..abs + stmt_end];
                assert!(
                    stmt.contains("__GFP_ZERO"),
                    "F15/P06: NUMA page allocation in rmapi_node.c missing __GFP_ZERO: {stmt}"
                );
                checked += 1;
                pos = abs + call_pat.len();
            }
        }
        assert!(checked >= 2, "expected at least 2 NUMA alloc_pages*_node calls, found {checked}");
    }

    #[test]
    fn pa_rmapi_node_c_chunk_record_bookkeeping() {
        let src = std::fs::read_to_string("kernel-open/nvidia/rmapi_node.c")
            .expect("run-kernel-tests.sh runs the tests from the repository root");
        let body = |head: &str| -> &str {
            let at = src.find(head).unwrap_or_else(|| panic!("no `{head}` in rmapi_node.c"));
            let rest = &src[at..];
            &rest[..rest.find("\n}\n").expect("the function's closing brace") + 3]
        };
        let count = |hay: &str, needle: &str| hay.matches(needle).count();
        // The definitions, not their prototypes.
        let alloc = body(concat!(
            "static u32 nv_rs_rmapi_os_alloc_pages_impl(u64 count, u64 page, bool contiguous,\n",
            "                                           u32 cache, s32 node, u64 *token)\n{"
        ));
        let wrap = body(concat!(
            "u32 nv_rs_rmapi_os_alloc_pages(u64 count, u64 page, bool contiguous, u32 cache, ",
            "u64 *token)\n{"
        ));
        assert!(wrap.contains("nv_rs_rmapi_os_alloc_pages_impl(count, page, contiguous, cache, -1, token)"));
        let wrap_numa = body(concat!(
            "u32 nv_rs_rmapi_os_alloc_pages_node(u64 count, u64 page, bool contiguous, u32 cache,\n",
            "                                    s32 node, u64 *token)\n{"
        ));
        assert!(wrap_numa.contains("nv_rs_rmapi_os_alloc_pages_impl(count, page, contiguous, cache, node, token)"));
        let fill = alloc.find("have = nv_rs_sysmem_chunk_fill(").expect("the order-9 fill");
        let fill_numa = alloc.find("have = nv_rs_sysmem_chunk_fill_node(").expect("the NUMA order-9 fill");
        let flag = alloc.find("alloc->chunked = true;").expect("nv_alloc_pages sets the flag");
        assert_eq!(count(&src, "alloc->chunked = true;"), 1, "one place sets the flag");
        assert!(fill < flag && fill_numa < flag, "the flag follows both fills");
        let made = alloc.find("nv_rs_rmapi_alloc_insert(alloc);").expect("the record is made");
        let block_at = made
            + alloc[made..].find("    if (alloc->chunked) {\n").expect("the record counters' block");
        let block_end = block_at + alloc[block_at..].find("\n    }\n").expect("its end");
        let block = &alloc[block_at..block_end];
        for counter in ["NV_RS_SPC_CHUNK_RECORDS", "NV_RS_SPC_CHUNKS", "NV_RS_SPC_CHUNK_RECORD_PAGES"] {
            let needle = std::format!("&nv_rs_spc[{counter}]");
            assert_eq!(count(&src, &needle), 1, "{counter} moves in one place");
            assert_eq!(count(block, &needle), 1, "{counter} moves only for a record made with the flag");
        }
        let put = body("static void nv_rs_rmapi_alloc_put(struct nv_rs_rmapi_alloc *alloc)\n{");
        let arm = put.find("} else if (alloc->chunked) {").expect("the chunked arm of the last put");
        let arm_end = arm + put[arm..].find("} else {").expect("the order-0 arm after it");
        let arm = &put[arm..arm_end];
        assert_eq!(count(arm, "nv_rs_sysmem_chunk_release(alloc->pages, alloc->count);"), 1);
        assert_eq!(count(arm, "&nv_rs_spc[NV_RS_SPC_CHUNK_FREED]"), 1);
        assert_eq!(count(&src, "&nv_rs_spc[NV_RS_SPC_CHUNK_FREED]"), 1, "freed pages are counted there alone");
    }

    /// Every mmu_v2 level translates without the guard, and v2 walkers on a v2 tree never
    /// trip it.
    #[test]
    fn f1_v2_level_guard_passes_every_defined_level() {
        let (mut t, _g) = make_real_v2_tree();
        let before = SYSMEM_PTE_COUNTERS[SPT_V2_GUARD].load(Ordering::Relaxed);
        for (v2, tree) in [
            (mmu_v2::PT_LEVEL_PDE3, PT_LEVEL_PDE3),
            (mmu_v2::PT_LEVEL_PDE2, PT_LEVEL_PDE2),
            (mmu_v2::PT_LEVEL_PDE1, PT_LEVEL_PDE1),
            (mmu_v2::PT_LEVEL_PDE0, PT_LEVEL_PDE0),
            (mmu_v2::PT_LEVEL_PTE_4K, PT_LEVEL_PTE_4K),
            (mmu_v2::PT_LEVEL_PTE_64K, PT_LEVEL_PTE_64K),
        ] {
            assert_eq!(v2_level(v2), tree);
        }
        let va = 0x8_0000_0000u64;
        assert!(t.write_pte_2m(va, 0x0000_0040_0000_0001u64) == HugeMapResult::Mapped);
        assert!(mmu_v2::range_cuts_live_leaf(&t, va + PAGE_4K, PAGE_4K));
        assert_eq!(
            mmu_v2::unmap_range_break_before_make(&mut t, va, PAGE_2M, true),
            mmu_v2::UnmapResult::Ok
        );
        assert_eq!(SYSMEM_PTE_COUNTERS[SPT_V2_GUARD].load(Ordering::Relaxed), before);
        core::mem::forget(t);
    }

    /// An undefined mmu_v2 level stops a debug build instead of failing open.
    #[test]
    #[should_panic(expected = "has no SysmemPageTree level")]
    fn f1_v2_level_guard_stops_on_an_undefined_level() {
        let _ = v2_level(0xfe);
    }

    /// The mmu_v2 walkers refuse an MMU v3 tree, fail closed (the F9 guard at the impl): a
    /// cut is reported, an unmap (the managed one too) and a 2 MiB split fail, the v3 tree
    /// stays as it was, and each refusal is counted. The v3 paths still work on it.
    #[test]
    fn f9_v2_walkers_refuse_a_v3_tree_fail_closed() {
        let (mut t, _g) = make_real_v3_tree();
        let va = 0x2_0000_0000u64;
        let pte_2m = t.encode_pte_2m(0x4000_0000, false, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
        let small_va = 0x3_0000_0000u64;
        let pte_4k = t.encode_pte_4k(0x5000_0000, false, Protection::ReadWrite, true, 0);
        assert!(t.write_pte_4k(small_va, pte_4k));
        let before = SYSMEM_PTE_COUNTERS[SPT_V2_GUARD].load(Ordering::Relaxed);
        let image = pa_tree_image(&t);
        assert!(mmu_v2::range_cuts_live_leaf(&t, va, PAGE_2M), "fail closed: a cut");
        assert_eq!(
            mmu_v2::unmap_range_break_before_make(&mut t, va, PAGE_2M, false),
            mmu_v2::UnmapResult::NoMemory
        );
        assert_eq!(
            mmu_v2::unmap_range_break_before_make(&mut t, small_va, PAGE_4K, true),
            mmu_v2::UnmapResult::NoMemory
        );
        assert_eq!(
            mmu_v2::managed_unmap_range_break_before_make(&mut t, small_va, PAGE_4K, true),
            mmu_v2::UnmapResult::NoMemory
        );
        assert_eq!(pa_tree_image(&t), image, "the v3 tree is untouched");
        let (i4, i3, i2, i1, i0, _) = t.va_indices(va);
        let p3 = t.find_pde3(i4).unwrap();
        let p2 = t.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
        let p1 = t.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
        let p0 = t.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
        let raw = t.alloc_raw_pt_page().expect("raw page");
        assert!(!mmu_v2::split_2m_leaf_break_before_make(&mut t, p0, i0, 0, 0, raw));
        t.free_raw_pt_page(raw);
        assert!(t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), pte_2m);
        assert_eq!(SYSMEM_PTE_COUNTERS[SPT_V2_GUARD].load(Ordering::Relaxed) - before, 5);
        assert!(!t.range_cuts_live_leaf_mmu_v3(va, PAGE_2M));
        t.unmap_range(va, PAGE_2M);
        assert!(pa_leaf_at(&t, va).is_none());
        assert_eq!(pa_leaf_at(&t, small_va), Some((pte_4k, PAGE_4K)));
        core::mem::forget(t);
    }

    // ---- Part A review round 1: the failure paths of map_sysmem_windows ----
    // Each test runs on real MMU v2 and v3 trees and compares against the baseline 4 KiB mapping loop
    // (pa_legacy_map) or walks the tree with its own level constants (the F1 lesson).

    /// Pages of a random map: a sysmem_large_pte=2 allocation, or mixed runs.
    fn pa_any_phys(seed: &mut u64, count: usize) -> std::vec::Vec<u64> {
        if pa_rand(seed) & 1 == 0 {
            pa_chunked_phys(count)
        } else {
            pa_random_phys(seed, count)
        }
    }

    /// Page-table pages allocated since the RealPtGuard started.
    fn pa_pt_allocs() -> usize {
        REAL_PT_ALLOCS.lock().unwrap().len()
    }

    /// No page of `[base, base + pages * 4 KiB)` is translated any more.
    fn pa_assert_unmapped(t: &SysmemPageTree, base: u64, pages: usize, what: &str) {
        for i in 0..pages {
            let va = base + (i as u64) * PAGE_4K;
            assert!(pa_leaf_at(t, va).is_none(), "{what}: page {i} ({va:#x}) still translated");
        }
    }

    /// A dynamic-parallelism (SKED reflected) range on the real MMU v2 and v3 trees, through
    /// the backend calls va_space makes: map writes the format's SKED PTE on every 4 KiB page,
    /// and the full-range unmap that UVM_FREE requests (under 580 and 615)
    /// clears them all. The length 0 615's free passed before clears nothing, which is how the
    /// PTEs outlived their range.
    #[test]
    fn sked_reflected_free_length_clears_every_sked_pte_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            t.is_turing_plus = true;
            t.owner = current_owner();
            t.token = 0x5ced_d000 + u64::from(v3);
            let token = t.token;
            let sked = if v3 {
                mmu_v3::make_sked_reflected_pte()
            } else {
                mmu_v2::make_sked_reflected_pte_for(true)
            };
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let pos = trees.push(t).expect("register tree");
            let mut backend = KernelUvmBackend;
            for (base, length) in [(0x7f8d_fac0_0000u64, PAGE_4K), (0x20_0000u64, PAGE_2M)] {
                let what = std::format!("v3 {v3} range {base:#x} {length:#x}");
                let pages = (length / PAGE_4K) as usize;
                assert_eq!(backend.map_sked_reflected(token, base, length).ok(), Some(status::OK), "{what}");
                let tree = &trees.as_slice()[pos];
                for i in 0..pages {
                    let va = base + (i as u64) * PAGE_4K;
                    assert_eq!(pa_leaf_at(tree, va), Some((sked, PAGE_4K)), "{what}: page {i}");
                }
                assert!(backend.unmap_sked_reflected(token, base, 0).is_ok());
                let tree = &trees.as_slice()[pos];
                assert_eq!(pa_leaf_at(tree, base), Some((sked, PAGE_4K)), "{what}: length 0 unmaps nothing");
                assert!(backend.unmap_sked_reflected(token, base, length).is_ok());
                pa_assert_unmapped(&trees.as_slice()[pos], base, pages, &what);
            }
            let parked = core::mem::replace(&mut trees.as_mut_slice()[pos], SysmemPageTree::new());
            core::mem::forget(parked);
        }
    }

    /// A lookup that fails at a random window: with sysmem_large_pte=0 (with and without the
    /// gsp_debug classification) the call returns what the baseline 4 KiB loop returns and leaves the
    /// same tree, rollback included; with 2 the rollback leaves no page of the map translated,
    /// 2 MiB leaves included.
    #[test]
    fn pa_lookup_failure_rollback_matches_the_pre_part_a_loop_v2_v3() {
        for v3 in [false, true] {
            let _g = RealPtGuard::start();
            let mut seed = 0x51ed_2701_aa55_0f0fu64 ^ u64::from(v3);
            let mut rolled_back_leaves = 0u64;
            for round in 0..96u64 {
                let pages = 2 + (pa_rand(&mut seed) % 3000) as usize;
                let start = (pa_rand(&mut seed) % 3) as usize * 256;
                let full = pa_any_phys(&mut seed, start + pages);
                // The allocation ends before the map does: some window's lookup fails.
                let cut = start + 1 + (pa_rand(&mut seed) % (pages as u64 - 1)) as usize;
                let phys = &full[..cut];
                let va_off = [0u64, PAGE_4K, PAGE_64K, PAGE_2M - PAGE_4K][(pa_rand(&mut seed) % 4) as usize];
                let base = 0x10_0000_0000u64 + round * 0x4000_0000 + va_off;
                let cached = pa_rand(&mut seed) & 1 == 1;
                let length = (pages as u64) * PAGE_4K;
                let mut legacy = pa_new_tree(v3);
                let kind = legacy.default_pte_kind();
                let st_legacy = pa_legacy_map(&mut legacy, base, length, phys, start, PA_PROT, cached, kind);
                assert_eq!(st_legacy, status::INVALID_ARGUMENT, "round {round}");
                let want = pa_tree_image(&legacy);
                for classify in [false, true] {
                    let mut t = pa_new_tree(v3);
                    let (st, _) = pa_map(&mut t, base, phys, start, pages, false, classify, cached);
                    assert_eq!(st, st_legacy, "round {round} classify {classify}");
                    assert_eq!(pa_tree_image(&t), want, "round {round} classify {classify}");
                    core::mem::forget(t);
                }
                let mut t = pa_new_tree(v3);
                let (st, stats) = pa_map(&mut t, base, phys, start, pages, true, false, cached);
                assert_eq!(st, status::INVALID_ARGUMENT, "round {round} large");
                rolled_back_leaves += stats.leaves_2m;
                pa_assert_unmapped(&t, base, pages, "lookup failure");
                pa_check_pde_links(&t);
                core::mem::forget(t);
                core::mem::forget(legacy);
            }
            assert!(rolled_back_leaves > 0, "some rollbacks undid 2 MiB leaves");
        }
    }

    /// A page-table page that cannot be allocated, at a random allocation of the map: with
    /// sysmem_large_pte=0 the call returns NO_MEMORY and leaves exactly the tree the baseline 4 KiB
    /// loop leaves; with 2 it returns NO_MEMORY and no page of the map stays translated.
    #[test]
    fn pa_pt_alloc_failure_rollback_matches_the_pre_part_a_loop_v2_v3() {
        for v3 in [false, true] {
            let _g = RealPtGuard::start();
            let mut seed = 0x0dd5_eed5_1234_9876u64 ^ u64::from(v3);
            let mut checked = (0u32, 0u32);
            for round in 0..80u64 {
                let pages = 1 + (pa_rand(&mut seed) % 3000) as usize;
                let start = (pa_rand(&mut seed) % 3) as usize * 256;
                let phys = pa_any_phys(&mut seed, start + pages);
                let va_off = [0u64, PAGE_4K, PAGE_64K, PAGE_2M - PAGE_4K][(pa_rand(&mut seed) % 4) as usize];
                let base = 0x10_0000_0000u64 + round * 0x4000_0000 + va_off;
                let cached = pa_rand(&mut seed) & 1 == 1;
                let length = (pages as u64) * PAGE_4K;
                // Count the allocations of a clean map, then fail one of them.
                let mut probe = pa_new_tree(v3);
                let kind = probe.default_pte_kind();
                let a0 = pa_pt_allocs();
                assert_eq!(
                    pa_legacy_map(&mut probe, base, length, &phys, start, PA_PROT, cached, kind),
                    status::OK
                );
                let n = pa_pt_allocs() - a0;
                core::mem::forget(probe);
                if n > 0 {
                    let k = 1 + (pa_rand(&mut seed) % n as u64) as usize;
                    let mut legacy = pa_new_tree(v3);
                    PT_ALLOC_FAIL_AT.store(k, core::sync::atomic::Ordering::SeqCst);
                    let st_legacy = pa_legacy_map(&mut legacy, base, length, &phys, start, PA_PROT, cached, kind);
                    PT_ALLOC_FAIL_AT.store(0, core::sync::atomic::Ordering::SeqCst);
                    assert_eq!(st_legacy, status::NO_MEMORY, "round {round}");
                    let want = pa_tree_image(&legacy);
                    for classify in [false, true] {
                        let mut t = pa_new_tree(v3);
                        PT_ALLOC_FAIL_AT.store(k, core::sync::atomic::Ordering::SeqCst);
                        let (st, _) = pa_map(&mut t, base, &phys, start, pages, false, classify, cached);
                        PT_ALLOC_FAIL_AT.store(0, core::sync::atomic::Ordering::SeqCst);
                        assert_eq!(st, st_legacy, "round {round} classify {classify}");
                        assert_eq!(pa_tree_image(&t), want, "round {round} classify {classify} k {k}");
                        core::mem::forget(t);
                    }
                    core::mem::forget(legacy);
                    checked.0 += 1;
                }
                let mut probe2 = pa_new_tree(v3);
                let a2 = pa_pt_allocs();
                let (st2, _) = pa_map(&mut probe2, base, &phys, start, pages, true, false, cached);
                assert_eq!(st2, status::OK);
                let n2 = pa_pt_allocs() - a2;
                core::mem::forget(probe2);
                if n2 > 0 {
                    let k2 = 1 + (pa_rand(&mut seed) % n2 as u64) as usize;
                    let mut t = pa_new_tree(v3);
                    PT_ALLOC_FAIL_AT.store(k2, core::sync::atomic::Ordering::SeqCst);
                    let (st, _) = pa_map(&mut t, base, &phys, start, pages, true, false, cached);
                    PT_ALLOC_FAIL_AT.store(0, core::sync::atomic::Ordering::SeqCst);
                    assert_eq!(st, status::NO_MEMORY, "round {round} large k {k2}");
                    pa_assert_unmapped(&t, base, pages, "NO_MEMORY");
                    pa_check_pde_links(&t);
                    core::mem::forget(t);
                    checked.1 += 1;
                }
            }
            assert!(checked.0 > 20 && checked.1 > 20, "{checked:?}");
        }
    }

    /// sysmem_large_pte=0 on trees that already hold an entry in a slot the map covers (a
    /// 4 KiB PTE, a 64 KiB big PTE, or a 2 MiB leaf, which the v2 4 KiB writer splits and the
    /// v3 one refuses): the call returns what the baseline 4 KiB loop returns and leaves the same tree.
    #[test]
    fn pa_mode0_on_populated_trees_matches_the_pre_part_a_loop_v2_v3() {
        for v3 in [false, true] {
            let _g = RealPtGuard::start();
            let mut seed = 0x7777_1234_cafe_f00du64 ^ u64::from(v3);
            let mut statuses = [0u32; 2];
            for round in 0..64u64 {
                let pages = 1 + (pa_rand(&mut seed) % 2600) as usize;
                let start = (pa_rand(&mut seed) % 3) as usize * 256;
                let phys = pa_any_phys(&mut seed, start + pages);
                let va_off = [0u64, PAGE_4K, PAGE_64K, PAGE_2M - PAGE_4K][(pa_rand(&mut seed) % 4) as usize];
                let base = 0x10_0000_0000u64 + round * 0x4000_0000 + va_off;
                let cached = pa_rand(&mut seed) & 1 == 1;
                let length = (pages as u64) * PAGE_4K;
                let slot0 = base & !(PAGE_2M - 1);
                let pre_kind = pa_rand(&mut seed) % 3;
                let pre_slot = slot0 + PAGE_2M * (pa_rand(&mut seed) % 2);
                let populate = |t: &mut SysmemPageTree| {
                    let kind = t.default_pte_kind();
                    match pre_kind {
                        0 => {
                            let pte = t.encode_pte_4k(0x9_0000_0000, false, PA_PROT, false, kind);
                            assert!(t.write_pte_4k(pre_slot + 7 * PAGE_4K, pte));
                        }
                        1 => {
                            let pte = t.encode_pte_64k(0x9_0001_0000, true, PA_PROT, true, kind);
                            assert!(t.write_pte_64k_batch(pre_slot + 3 * PAGE_64K, &[pte]) == HugeMapResult::Mapped);
                        }
                        _ => {
                            let pte = t.encode_pte_2m(0x9_0020_0000, true, PA_PROT, true, kind);
                            assert!(t.write_pte_2m(pre_slot, pte) == HugeMapResult::Mapped);
                        }
                    }
                };
                let mut legacy = pa_new_tree(v3);
                populate(&mut legacy);
                let kind = legacy.default_pte_kind();
                let st_legacy = pa_legacy_map(&mut legacy, base, length, &phys, start, PA_PROT, cached, kind);
                statuses[usize::from(st_legacy != status::OK)] += 1;
                let want = pa_tree_image(&legacy);
                for classify in [false, true] {
                    let mut t = pa_new_tree(v3);
                    populate(&mut t);
                    let (st, _) = pa_map(&mut t, base, &phys, start, pages, false, classify, cached);
                    assert_eq!(st, st_legacy, "round {round} pre {pre_kind}");
                    assert_eq!(pa_tree_image(&t), want, "round {round} pre {pre_kind} classify {classify}");
                    core::mem::forget(t);
                }
                core::mem::forget(legacy);
            }
            assert!(statuses[0] > 10, "{statuses:?}");
            if v3 {
                assert!(statuses[1] > 0, "the v3 writer refused some splits: {statuses:?}");
            }
        }
    }

    /// A 2 MiB leaf written, then NO_MEMORY on the next window's leaf (its PDE0 page, past a
    /// 512 MiB boundary, cannot be allocated): the first leaf is rolled back, its PDE0 entry
    /// reads 0 again while the PDE0 page stays live for a neighbouring 4 KiB PTE, which
    /// survives.
    #[test]
    fn pa_2m_nomemory_after_a_leaf_rolls_it_back_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x8000_0000u64 - PAGE_2M;
            let kind = t.default_pte_kind();
            let keep = t.encode_pte_4k(0x9_9999_9000, false, PA_PROT, false, kind);
            assert!(t.write_pte_4k(base - PAGE_2M, keep));
            let phys = pa_chunked_phys(1024);
            let mut calls = 0u32;
            let mut stats = SysmemMapStats::default();
            let st = t.map_sysmem_windows(
                base,
                1024 * PAGE_4K,
                PA_PROT,
                false,
                kind,
                true,
                false,
                |first, out: &mut [u64]| {
                    calls += 1;
                    if calls == 2 {
                        // The next page-table allocation is the second window's PDE0 page.
                        PT_ALLOC_FAIL_AT.store(1, core::sync::atomic::Ordering::SeqCst);
                    }
                    let s = first as usize;
                    out.copy_from_slice(&phys[s..s + out.len()]);
                    true
                },
                &mut stats,
            );
            assert_eq!(PT_ALLOC_FAIL_AT.load(core::sync::atomic::Ordering::SeqCst), 0, "the injected failure was hit");
            assert_eq!((st, stats.leaves_2m), (status::NO_MEMORY, 1), "v3 {v3}");
            assert!(pa_leaf_at(&t, base).is_none(), "the first window's leaf is gone (v3 {v3})");
            assert!(pa_leaf_at(&t, base + PAGE_2M).is_none());
            let (i4, i3, i2, i1, i0, _) = t.va_indices(base);
            let p3 = t.find_pde3(i4).unwrap();
            let p2 = t.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = t.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = t.find_child(p1, i1, PT_LEVEL_PDE0).expect("PDE0 kept live");
            assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), 0, "leaf entry cleared");
            assert!(!t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
            assert_eq!(pa_leaf_at(&t, base - PAGE_2M), Some((keep, PAGE_4K)));
            pa_check_pde_links(&t);
            core::mem::forget(t);
        }
    }

    /// The 2 MiB sysmem leaf of a map carries that map's protection and cache mode: it is the
    /// 4 KiB PTE of the window's first page for ReadOnly, ReadWrite and ReadWriteAtomic.
    #[test]
    fn pa_2m_leaf_carries_the_map_protection_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let phys = pa_chunked_phys(512);
            let kind = t.default_pte_kind();
            let mut k = 0u64;
            for prot in [Protection::ReadOnly, Protection::ReadWrite, Protection::ReadWriteAtomic] {
                for cached in [false, true] {
                    let base = 0x9_0000_0000u64 + k * 4 * PAGE_2M;
                    k += 1;
                    let mut stats = SysmemMapStats::default();
                    let st = t.map_sysmem_windows(
                        base,
                        512 * PAGE_4K,
                        prot,
                        cached,
                        kind,
                        true,
                        false,
                        |first, out: &mut [u64]| {
                            let s = first as usize;
                            out.copy_from_slice(&phys[s..s + out.len()]);
                            true
                        },
                        &mut stats,
                    );
                    assert_eq!((st, stats.leaves_2m), (status::OK, 1));
                    let (pte, size) = pa_leaf_at(&t, base).expect("leaf");
                    assert_eq!(size, PAGE_2M);
                    assert_eq!(pte, t.encode_pte_4k(phys[0], false, prot, cached, kind), "{v3} {cached}");
                }
            }
            core::mem::forget(t);
        }
    }

    /// v2: a 4 KiB write into a slot that holds a sysmem 2 MiB leaf splits it, and every other
    /// page still translates to its own sysmem address. v3: the writer refuses and the leaf
    /// stays. (map_external never overlaps a live map; this checks the leaf's encoding survives
    /// the v2 splitter.)
    #[test]
    fn pa_v2_split_of_a_sysmem_2m_leaf_keeps_its_translation_v3_refuses() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x5_0000_0000u64;
            let phys = pa_chunked_phys(512);
            let (st, stats) = pa_map(&mut t, base, &phys, 0, 512, true, false, true);
            assert_eq!((st, stats.leaves_2m), (status::OK, 1));
            let kind = t.default_pte_kind();
            let other = t.encode_pte_4k(0xa_0000_0000, false, PA_PROT, true, kind);
            let wrote = t.write_pte_4k(base + 9 * PAGE_4K, other);
            if v3 {
                assert!(!wrote);
                assert_eq!(pa_leaf_at(&t, base).map(|x| x.1), Some(PAGE_2M));
            } else {
                assert!(wrote);
                for i in 0..512usize {
                    let (pte, size) = pa_leaf_at(&t, base + (i as u64) * PAGE_4K).expect("mapped");
                    assert_eq!(size, PAGE_4K);
                    let want = if i == 9 {
                        other
                    } else {
                        t.encode_pte_4k(phys[i], false, PA_PROT, true, kind)
                    };
                    assert_eq!(pte, want, "page {i}");
                }
                pa_check_pde_links(&t);
            }
            core::mem::forget(t);
        }
    }

    /// VA reuse: a 4 KiB map and its unmap leave nothing that keeps a later 2 MiB leaf out of
    /// the same slots (no subtable fallback, even before the TLB flush reclaims the emptied
    /// tables); after the leaves are unmapped, a 4 KiB map of the same VA translates every page.
    #[test]
    fn pa_va_reuse_after_unmap_v2_v3() {
        for v3 in [false, true] {
            let (mut t, _g) = pa_tree(v3);
            let base = 0x7a37_eba0_0000u64;
            let chunked = pa_chunked_phys(1024);
            let mut scattered = chunked.clone();
            scattered.swap(3, 700);
            let (st, s1) = pa_map(&mut t, base, &scattered, 0, 1024, true, false, false);
            assert_eq!((st, s1.leaves_2m), (status::OK, 0));
            // No flush here: the emptied 4 KiB tables wait, pending free, and find_child does
            // not see them.
            t.unmap_range(base, 1024 * PAGE_4K);
            let (st, s2) = pa_map(&mut t, base, &chunked, 0, 1024, true, false, false);
            assert_eq!((st, s2.leaves_2m, s2.subtable_fallbacks), (status::OK, 2, 0));
            assert_eq!(pa_check_translation(&t, base, &chunked, 0, 1024, false), (2, 0));
            t.unmap_range(base, 1024 * PAGE_4K);
            t.flush_tlb();
            pa_assert_unmapped(&t, base, 1024, "after the leaves' unmap");
            let (st, s3) = pa_map(&mut t, base, &scattered, 0, 1024, false, false, false);
            assert_eq!((st, s3.ptes_4k), (status::OK, 1024));
            assert_eq!(pa_check_translation(&t, base, &scattered, 0, 1024, false), (0, 1024));
            pa_check_pde_links(&t);
            core::mem::forget(t);
        }
    }

    /// Session counters as they stand now.
    fn pa_counters() -> [u64; SPT_COUNT] {
        let mut v = [0u64; SPT_COUNT];
        for (i, c) in SYSMEM_PTE_COUNTERS.iter().enumerate() {
            v[i] = c.load(Ordering::Relaxed);
        }
        v
    }

    /// map_external, the real backend call, follows the module parameters on MMU v2 and v3
    /// trees: sysmem_large_pte=0, and 1 (not implemented), writes 4 KiB PTEs only and, without
    /// gsp_debug, records nothing; 2 gives every promotable window one 2 MiB leaf; gsp_debug
    /// adds the histogram, the session counters, the per-map phase times and 0x003a in both
    /// states. Only write-back nv_alloc_pages memory enters the write-back terms of the 95 %
    /// rule. The page lookup starts at the map's offset into the allocation, and
    /// unmap_external leaves no page translated. Not in EDU guest builds, which have no
    /// rmapi_node::uvm_map_fixture.
    #[test]
    #[cfg(not(nv_rs_edu_guest))]
    fn pa_map_external_follows_sysmem_large_pte_and_gsp_debug_v2_v3() {
        let token = 0x7e57_0001u64;
        // Two order-9 blocks, then 300 order-0 tail pages.
        let phys = pa_chunked_phys(1024 + 300);
        // (VA, first page of the allocation, pages): the second block and the tail, from 2 MiB
        // into the allocation (one promotable window, then a 300-page tail); and 1024 pages
        // from one page in, whose windows straddle the blocks and never take a leaf.
        let maps = [(0x7a37_eba0_0000u64, 512usize, 812usize), (0x7a38_0000_0000u64, 1usize, 1024usize)];
        let mut seen_leaves = 0u64;
        let loads = [
            (0u32, false, 0u32),
            (0, true, 0),
            (1, false, 0),
            (1, true, 0),
            (2, false, 0),
            (2, true, 0),
            // A write-combined object: never backed by blocks, so outside the write-back terms
            // (its pages are contiguous here only to show the counters do not follow leaves).
            (2, true, 2),
        ];
        for v3 in [false, true] {
            for (param, debug, cache) in loads {
                let _g = RealPtGuard::start();
                let fx = unsafe {
                    rmapi_node::uvm_map_fixture::SysmemObject::install(token, &phys, cache, param, debug)
                };
                let mut t = pa_new_tree(v3);
                // GA100 (v2) and GB202 (v3) are both Turing or later.
                t.is_turing_plus = true;
                t.supports_512m = true;
                t.token = 0x7e57_5100 + u64::from(v3);
                t.owner = current_owner();
                let gva = t.token;
                let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
                let pos = trees.push(t).expect("register tree");
                let memory = RmUserObject {
                    control_fd: rmapi_node::uvm_map_fixture::FD,
                    client: fx.client,
                    object: fx.object,
                };
                let attrs = MappingAttributes {
                    gpu_uuid: [0; 16],
                    mapping_type: 2,
                    caching_type: 0,
                    format_type: 0,
                    element_bits: 0,
                    compression_type: 0,
                };
                let what = std::format!("v3 {v3} sysmem_large_pte {param} gsp_debug {debug} cache {cache}");
                let before = pa_counters();
                rmapi_node::test_trace::clear_diags();
                // Every clock read advances 1 us, so a timed phase reads more than 0.
                rmapi_node::test_trace::set_clock_step_ns(1000);
                let mut backend = KernelUvmBackend;
                for &(base, first, pages) in &maps {
                    let st = backend.map_external(
                        gva,
                        &memory,
                        base,
                        (pages as u64) * PAGE_4K,
                        (first as u64) * PAGE_4K,
                        &attrs,
                    );
                    assert_eq!(st.ok(), Some(status::OK), "{what}");
                }
                rmapi_node::test_trace::set_clock_step_ns(0);
                let diags = rmapi_node::test_trace::take_diags();
                let after = pa_counters();
                let large = param == 2;
                let observe = large || debug;
                let mut want_maps = std::vec::Vec::new();
                let mut want_hist = [0u64; SYSMEM_HIST_BUCKETS];
                let (mut leaves, mut ptes, mut bytes) = (0u64, 0u64, 0u64);
                {
                    let tree = &trees.as_slice()[pos];
                    for &(base, first, pages) in &maps {
                        let n2m = if large { pa_promotable_windows(base, &phys, first, pages) } else { 0 };
                        let n4k = pages as u64 - 512 * n2m;
                        assert_eq!(
                            pa_check_translation(tree, base, &phys, first, pages, false),
                            (n2m as usize, n4k as usize),
                            "{what}"
                        );
                        let h = pa_expected_hist(base, &phys, first, pages);
                        for k in 0..SYSMEM_HIST_BUCKETS {
                            want_hist[k] += h[k];
                        }
                        leaves += n2m;
                        ptes += n4k;
                        bytes += (pages as u64) * PAGE_4K;
                        want_maps.push((base, n2m, n4k));
                    }
                    pa_check_pde_links(tree);
                }
                assert_eq!(want_hist, [1, 0, 0, 0, 2], "the fixture's windows");
                seen_leaves += leaves;
                let delta = |i: usize| after[i] - before[i];
                let mut got_maps = std::vec::Vec::new();
                let (mut pte_ns, mut tlb_ns) = (0u64, 0u64);
                for d in &diags {
                    if d.0 == SYSMEM_DIAG_MAP_LEAVES {
                        assert_eq!(d.1 & 0xffff_ffff, u64::from(fx.object), "{what}");
                        // Per-map PTE-write and TLB-flush times: gsp_debug only.
                        assert_eq!(d.1 >> 32 != 0, debug, "{what} PTE time");
                        assert_eq!(d.3 >> 32 != 0, debug, "{what} TLB time");
                        pte_ns += d.1 >> 32;
                        tlb_ns += d.3 >> 32;
                        got_maps.push((d.2, d.3 & 0xffff_ffff, d.4));
                    }
                }
                assert_eq!((delta(SPT_PTE_NS), delta(SPT_TLB_NS)), (pte_ns, tlb_ns), "{what}");
                assert_eq!(diags.iter().filter(|d| d.0 == 0x0039).count(), 2, "{what}");
                if observe {
                    assert_eq!(got_maps, want_maps, "{what}");
                    assert_eq!(delta(SPT_MAPS), 2, "{what}");
                    assert_eq!(delta(SPT_MAP_BYTES), bytes);
                    assert_eq!(delta(SPT_BYTES_2M), leaves * PAGE_2M);
                    assert_eq!(delta(SPT_BYTES_4K), ptes * PAGE_4K);
                    assert_eq!(delta(SPT_GE2M_BYTES), bytes);
                    let (wb_bytes, wb_2m) = if cache == 0 { (bytes, leaves * PAGE_2M) } else { (0, 0) };
                    assert_eq!((delta(SPT_WB_GE2M_BYTES), delta(SPT_WB_BYTES_2M)), (wb_bytes, wb_2m), "{what}");
                    assert_eq!(delta(SPT_SUBTABLE_FALLBACKS), 0);
                    for k in 0..SYSMEM_HIST_BUCKETS {
                        assert_eq!(delta(SPT_HIST + k), want_hist[k], "{what} bucket {k}");
                    }
                } else {
                    // sysmem_large_pte=0 (or 1) without gsp_debug: the map leaves no trace.
                    assert!(got_maps.is_empty(), "{what}");
                    assert_eq!(after, before, "{what}");
                }
                let calls = if debug { 2 } else { 0 };
                assert_eq!((delta(SPT_PTE_CALLS), delta(SPT_TLB_CALLS)), (calls, calls), "{what}");
                for &(base, _, pages) in &maps {
                    assert!(backend.unmap_external(gva, base, (pages as u64) * PAGE_4K).is_ok());
                    pa_assert_unmapped(&trees.as_slice()[pos], base, pages, &what);
                }
                let parked = core::mem::replace(&mut trees.as_mut_slice()[pos], SysmemPageTree::new());
                core::mem::forget(parked);
                drop(fx);
            }
        }
        assert_eq!(seen_leaves, 6, "one leaf per sysmem_large_pte=2 load (2 formats x 3 loads)");
    }

    /// Digest of [`run_digest_script`] for one tree shape, with the fake pool installed.
    fn placement_digest(v3: bool, mode: PtVidmemMode) -> u64 {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let rec = rmapi_node::test_trace::TraceRecording::start_locked();
        let mut t = make_real_pool_tree(v3, mode);
        let got = run_digest_script(&mut t, &pool, &rec);
        core::mem::forget(t);
        got
    }

    /// Differential test of page trees: baseline digests for MMU v2 and v3 (`uvm_pt_vidmem`
    /// 0, 1, and 2). Opt-in placement changes must preserve these digests while their module
    /// parameters remain 0. The two syncs that follow no store (steps 15 and 16) verify that
    /// a pool tree drains on every sync.
    #[test]
    fn pt_placement_digest_matches_baseline_trees_with_new_params_off() {
        let cases = [
            (false, PtVidmemMode::Off, 0xc8b2_819f_0e9a_ec08_u64),
            (false, PtVidmemMode::VidmemVolatile, 0x7d05_a4df_1aec_5982),
            (false, PtVidmemMode::VidmemL2Cached, 0x9e75_47a4_cc38_cf5a),
            (true, PtVidmemMode::Off, 0xb483_3e5d_c840_1a8c),
            (true, PtVidmemMode::VidmemVolatile, 0x34c8_83ef_124f_1bb3),
            (true, PtVidmemMode::VidmemL2Cached, 0x3278_042f_3b1c_0c83),
        ];
        let mut bad = 0usize;
        for (v3, mode, want) in cases {
            let got = placement_digest(v3, mode);
            std::println!("placement digest v3={} mode={:?}: 0x{:016x}", v3, mode, got);
            if got != want {
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "page-tree placement digests changed");
    }

    // ---- uvm_pt_4k_sysmem (hybrid) on real MMU v2 and v3 trees with a fake pool ----

    fn make_hybrid_tree(v3: bool, mode: PtVidmemMode) -> SysmemPageTree {
        let mut t = make_real_pool_tree(v3, mode);
        t.set_leaf_4k_sysmem(true);
        t
    }

    fn is_pool_fb(phys: u64) -> bool {
        pt_pool::page_index(FAKE_POOL_FB_BASE, phys).is_some()
    }

    fn is_test_sysmem(phys: u64) -> bool {
        (REAL_PT_PHYS_BASE..REAL_PT_PHYS_BASE + (1 << 32)).contains(&phys)
    }

    /// Tables of `va` by the tree's own levels: [PDE3, PDE2, PDE1, PDE0, PTE_4K, PTE_64K]
    /// (PDE3 is the root on MMU v2).
    fn walk(t: &SysmemPageTree, va: u64) -> [Option<usize>; 6] {
        let (i4, i3, i2, i1, i0, _) = t.va_indices(va);
        let p3 = t.find_pde3(i4);
        let p2 = p3.and_then(|p| t.find_child(p, i3, PT_LEVEL_PDE2));
        let p1 = p2.and_then(|p| t.find_child(p, i2, PT_LEVEL_PDE1));
        let p0 = p1.and_then(|p| t.find_child(p, i1, PT_LEVEL_PDE0));
        let pt4 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_4K));
        let pt64 = p0.and_then(|p| t.find_child(p, i0, PT_LEVEL_PTE_64K));
        [p3, p2, p1, p0, pt4, pt64]
    }

    /// The managed (on-demand) GPU unmap as `KernelUvmBackend::managed_unmap_gpu` routes it.
    fn managed_unmap(t: &mut SysmemPageTree, base: u64, len: u64) -> mmu_v2::UnmapResult {
        if t.mmu_v3 {
            t.unmap_range_opts(base, len, true)
        } else {
            mmu_v2::managed_unmap_range_break_before_make(t, base, len, true)
        }
    }

    fn small_pde(t: &SysmemPageTree, phys: u64, video: bool) -> u64 {
        let vol = t.pt_mode().pde_is_volatile(video);
        if t.mmu_v3 {
            mmu_v3::make_dual_pde_small_vol(phys, video, vol)
        } else {
            mmu_v2::make_dual_pde_small_vol(phys, video, vol)
        }
    }

    fn big_pde(t: &SysmemPageTree, phys: u64, video: bool) -> u64 {
        let vol = t.pt_mode().pde_is_volatile(video);
        if t.mmu_v3 {
            mmu_v3::make_dual_pde_big_vol(phys, video, vol)
        } else {
            mmu_v2::make_dual_pde_big_vol(phys, video, vol)
        }
    }

    fn single_pde(t: &SysmemPageTree, phys: u64, video: bool) -> u64 {
        let vol = t.pt_mode().pde_is_volatile(video);
        if t.mmu_v3 {
            mmu_v3::make_single_pde_vol(phys, video, vol)
        } else {
            mmu_v2::make_single_pde_vol(phys, video, vol)
        }
    }

    /// A VA high enough to need every level: VA bit 56 (PDE4 slot 1) on MMU v3, a 49-bit one
    /// with PDE3 slot 2 on MMU v2.
    fn high_va(v3: bool) -> u64 {
        if v3 {
            (1u64 << 56) | 0x1_2345_6780_0000
        } else {
            0x1_2345_6780_0000
        }
    }

    #[test]
    fn hybrid_places_4k_leaves_in_sysmem_and_every_other_level_in_the_pool_v2_v3() {
        // The F1 trap: mmu_v2 numbers PDE3..PTE_64K from 0, so its PTE_4K value is this tree's
        // PDE0. The placement must use the tree's numbering on both MMU versions.
        assert_eq!(mmu_v2::PT_LEVEL_PTE_4K, PT_LEVEL_PDE0);
        assert_eq!((PT_LEVEL_PDE4, PT_LEVEL_PDE0, PT_LEVEL_PTE_4K, PT_LEVEL_PTE_64K), (0, 4, 5, 6));
        for v3 in [false, true] {
            for mode in [PtVidmemMode::VidmemVolatile, PtVidmemMode::VidmemL2Cached] {
                let _g = RealPtGuard::start();
                let pool = FakePool::install();
                let mut t = make_hybrid_tree(v3, mode);
                let prot = Protection::ReadWrite;
                let kind = t.default_pte_kind();
                let va = high_va(v3);
                let va_64k = va + 2 * PAGE_2M;
                let va_2m = va + 4 * PAGE_2M;
                let pte = t.encode_pte_4k(0x9_0000_0000, false, prot, false, kind);
                assert!(t.write_pte_4k(va, pte));
                let big = [
                    t.encode_pte_64k(0x6_0000_0000, true, prot, true, kind),
                    t.encode_pte_64k(0x6_0001_0000, true, prot, true, kind),
                ];
                assert!(t.write_pte_64k_batch(va_64k, &big) == HugeMapResult::Mapped);
                let pte_2m = t.encode_pte_2m(0x5_0000_0000, true, prot, true, kind);
                assert!(t.write_pte_2m(va_2m, pte_2m) == HugeMapResult::Mapped);

                let slice = t.pages.as_slice();
                let (mut leaves_4k, mut leaves_64k, mut dirs) = (0, 0, 0);
                for pg in slice.iter().filter(|p| p.state.get() == PT_STATE_LIVE) {
                    let level = pg.level.get();
                    if level == PT_LEVEL_PTE_4K {
                        leaves_4k += 1;
                        assert!(!pg.is_video.get(), "v3={v3}: a 4 KiB leaf in the pool");
                        assert!(is_test_sysmem(pg.phys.get()));
                    } else {
                        if level == PT_LEVEL_PTE_64K {
                            leaves_64k += 1;
                        } else {
                            dirs += 1;
                        }
                        assert!(pg.is_video.get(), "v3={v3}: level {level} not in the pool");
                        assert!(is_pool_fb(pg.phys.get()));
                    }
                }
                assert_eq!((leaves_4k, leaves_64k), (1, 1));
                // Root, PDE3 (v3), PDE2, PDE1, PDE0 x 3 (4K, 64K and 2M slots share one PDE0).
                assert_eq!(dirs, if v3 { 5 } else { 4 });
                assert_eq!(t.vid_pages.get() as usize, dirs + 1);
                assert_eq!(pool.in_use(), t.vid_pages.get());

                let w = walk(&t, va);
                let (p1, p0, pt4) = (w[2].unwrap(), w[3].unwrap(), w[4].unwrap());
                let (_, _, _, i1, i0, ip) = t.va_indices(va);
                // PDE0 (tree level 4) is in the pool, the leaf under it in sysmem with VOL=1.
                assert_eq!(slice[p0].level.get(), PT_LEVEL_PDE0);
                assert!(slice[p0].is_video.get() && !slice[pt4].is_video.get());
                assert_eq!(slice[p1].read64(u32::from(i1) * 8), single_pde(&t, slice[p0].phys.get(), true));
                assert_eq!(slice[p0].read64(u32::from(i0) * 16), 0);
                assert_eq!(slice[p0].read64(u32::from(i0) * 16 + 8), small_pde(&t, slice[pt4].phys.get(), false));
                assert!(t.pt_mode().pde_is_volatile(false), "a sysmem leaf keeps VOL=1");
                assert_eq!(slice[pt4].read64(u32::from(ip) * 8), pte);
                // The 64 KiB table stays in the pool, its PDE with the mode's VOL.
                let w64 = walk(&t, va_64k);
                let big_pt = w64[5].unwrap();
                let (_, _, _, _, i0b, _) = t.va_indices(va_64k);
                assert_eq!(slice[w64[3].unwrap()].read64(u32::from(i0b) * 16), big_pde(&t, slice[big_pt].phys.get(), true));
                core::mem::forget(t);
            }
        }
    }

    #[test]
    fn hybrid_sync_reads_the_pool_back_only_after_a_pool_store() {
        for v3 in [false, true] {
            let va = high_va(v3);
            // Without the hybrid every sync of a pool tree drains and reads back, as before.
            {
                let _g = RealPtGuard::start();
                let pool = FakePool::install();
                let mut t = make_real_pool_tree(v3, PtVidmemMode::VidmemVolatile);
                assert!(t.write_pte_4k(va, 0x1001));
                t.flush_tlb();
                let f = pool.flushes();
                assert!(t.write_pte_4k(va + PAGE_4K, 0x2001));
                t.flush_tlb();
                assert_eq!(pool.flushes(), f + 1);
                t.flush_tlb();
                assert_eq!(pool.flushes(), f + 2);
                core::mem::forget(t);
            }
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            let rec = rmapi_node::test_trace::TraceRecording::start_locked();
            let mut t = make_hybrid_tree(v3, PtVidmemMode::VidmemVolatile);
            // New directories and a PDE0 small half: pool stores, so one read-back.
            let f0 = pool.flushes();
            assert!(t.write_pte_4k(va, 0x1001));
            t.flush_tlb();
            let f1 = pool.flushes();
            assert_eq!(f1, f0 + 1);
            // Stores into the existing sysmem leaf only: no BAR1 read-back.
            assert!(t.write_pte_4k(va + PAGE_4K, 0x2001));
            t.flush_tlb();
            let batch = [0x3001u64; 16];
            assert!(t.write_pte_4k_batch(va + 16 * PAGE_4K, &batch));
            t.flush_tlb();
            t.unmap_range(va + PAGE_4K, PAGE_4K);
            t.flush_tlb();
            assert_eq!(pool.flushes(), f1, "sysmem-only batches must not read BAR1 back");
            // A new leaf in a new 2 MiB slot writes its PDE0 small half into the pool.
            assert!(t.write_pte_4k(va + PAGE_2M, 0x4001));
            t.flush_tlb();
            let f2 = pool.flushes();
            assert_eq!(f2, f1 + 1);
            // Unmapping that leaf's only page clears the small half in the pool: read back.
            t.unmap_range(va + PAGE_2M, PAGE_4K);
            t.flush_tlb();
            assert_eq!(pool.flushes(), f2 + 1);
            // Every flush_tlb still invalidated the TLB.
            let tlb = rec
                .take()
                .iter()
                .filter(|e| matches!(e, rmapi_node::test_trace::TraceEvent::FlushTlb(..)))
                .count();
            assert_eq!(tlb, 6);
            core::mem::forget(t);
        }
    }

    #[test]
    fn hybrid_2m_splits_build_the_split_table_in_sysmem_under_the_pool_pde0() {
        let prot = Protection::ReadWrite;
        for mode in [PtVidmemMode::VidmemVolatile, PtVidmemMode::VidmemL2Cached] {
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            let mut t = make_hybrid_tree(false, mode);
            let kind = t.default_pte_kind();
            let va = 0x4_0000_0000u64;
            let pte_2m = t.encode_pte_2m(0x8000_0000, true, prot, true, kind);
            assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
            let p0 = walk(&t, va)[3].expect("PDE0");
            let (_, _, _, _, i0, _) = t.va_indices(va);
            let pool_pages = pool.in_use();
            // A 4 KiB map inside the live 2 MiB leaf splits it (MMU v2 break-before-make).
            let pte_new = t.encode_pte_4k(0x9_0000_0000, false, prot, false, kind);
            assert!(t.write_pte_4k(va + 5 * PAGE_4K, pte_new));
            assert_eq!(pool.in_use(), pool_pages, "the split table must not come from the pool");
            let pt4 = walk(&t, va)[4].expect("split table");
            let slice = t.pages.as_slice();
            let pg = &slice[pt4];
            assert!(!pg.is_video.get() && is_test_sysmem(pg.phys.get()));
            assert_eq!(pg.level.get(), PT_LEVEL_PTE_4K);
            assert!(slice[p0].is_video.get());
            let live_children = slice
                .iter()
                .skip(1)
                .filter(|c| {
                    c.state.get() == PT_STATE_LIVE && c.parent.get() == p0 as u32 && c.slot.get() == i0
                })
                .count();
            assert_eq!(live_children, 1, "split table must not be orphaned");
            assert_eq!(slice[p0].read64(u32::from(i0) * 16), 0);
            assert_eq!(slice[p0].read64(u32::from(i0) * 16 + 8), small_pde(&t, pg.phys.get(), false));
            assert!(!slice[p0].mask_has_bit(usize::from(i0)));
            for k in [0usize, 4, 6, 511] {
                assert_eq!(pg.read64((k as u32) * 8), mmu_v2::split_pte_2m_to_4k(pte_2m, k));
            }
            assert_eq!(pg.read64(5 * 8), pte_new);
            assert_eq!((0..512).filter(|&b| pg.mask_has_bit(b)).count(), 512);

            // An on-demand managed unmap inside another live 2 MiB leaf splits through a raw
            // page, which also comes from sysmem.
            let va2 = va + PAGE_2M;
            let pte_2m_b = t.encode_pte_2m(0x8020_0000, true, prot, true, kind);
            assert!(t.write_pte_2m(va2, pte_2m_b) == HugeMapResult::Mapped);
            let pool_pages = pool.in_use();
            assert_eq!(managed_unmap(&mut t, va2 + PAGE_4K, PAGE_4K), mmu_v2::UnmapResult::Ok);
            t.flush_tlb();
            assert_eq!(pool.in_use(), pool_pages);
            let pt4b = walk(&t, va2)[4].expect("split table of the managed unmap");
            let pgb = &t.pages.as_slice()[pt4b];
            assert!(!pgb.is_video.get());
            assert_eq!(pgb.read64(8), 0);
            assert!(!pgb.mask_has_bit(1));
            assert_eq!(pgb.read64(0), mmu_v2::split_pte_2m_to_4k(pte_2m_b, 0));
            assert_eq!(pgb.read64(16), mmu_v2::split_pte_2m_to_4k(pte_2m_b, 2));
            core::mem::forget(t);
        }
        // MMU v3: no MMU v2 splitter on a v3 tree, hybrid or not (F9).
        let _g = RealPtGuard::start();
        let _pool = FakePool::install();
        let mut t = make_hybrid_tree(true, PtVidmemMode::VidmemVolatile);
        let va = high_va(true) & !(PAGE_2M - 1);
        let pte_2m = t.encode_pte_2m(0x4000_0000, true, prot, true, 0);
        assert!(t.write_pte_2m(va, pte_2m) == HugeMapResult::Mapped);
        let p0 = walk(&t, va)[3].unwrap();
        let (_, _, _, _, i0, _) = t.va_indices(va);
        assert!(!t.write_pte_4k(va + PAGE_4K, 0x1001));
        assert_eq!(managed_unmap(&mut t, va + PAGE_4K, PAGE_4K), mmu_v2::UnmapResult::NoMemory);
        assert!(t.pages.as_slice()[p0].mask_has_bit(usize::from(i0)));
        assert_eq!(t.pages.as_slice()[p0].read64(u32::from(i0) * 16), pte_2m);
        assert!(walk(&t, va)[4].is_none());
        core::mem::forget(t);
    }

    /// The five F1 probe cases of REREVIEW_MERGE_STEP56 on hybrid trees (VRAM PDE0, sysmem
    /// PTE_4K), MMU v2 and v3, levels named by the tree's own constants.
    #[test]
    fn hybrid_trees_pass_the_five_f1_probe_cases_v2_v3() {
        let prot = Protection::ReadWrite;
        for v3 in [false, true] {
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            let mut t = make_hybrid_tree(v3, PtVidmemMode::VidmemVolatile);
            let kind = t.default_pte_kind();
            let base = high_va(v3) & !(PAGE_512M - 1);

            // 1. Unmap clears the PTE and unlinks the empty table (and the empty PDE0); after
            //    the TLB flush the sysmem leaf is freed and the PDE0 goes back to the pool.
            let va = base + 0x1234_5000;
            assert!(t.write_pte_4k(va, 0x0000_0001_2345_6001));
            let w = walk(&t, va);
            let (p1, p0, pt4) = (w[2].unwrap(), w[3].unwrap(), w[4].unwrap());
            let (_, _, _, i1, i0, ip) = t.va_indices(va);
            let in_use = pool.in_use();
            t.unmap_range(va, PAGE_4K);
            let slice = t.pages.as_slice();
            assert_eq!(slice[pt4].read64(u32::from(ip) * 8), 0);
            assert!(!slice[pt4].mask_has_bit(usize::from(ip)));
            assert_eq!(slice[pt4].state.get(), PT_STATE_PENDING_FREE);
            assert_eq!(slice[p0].read64(u32::from(i0) * 16 + 8), 0);
            assert_eq!(slice[p0].state.get(), PT_STATE_PENDING_FREE);
            assert_eq!(slice[p1].read64(u32::from(i1) * 8), 0);
            assert!(walk(&t, va)[4].is_none() && walk(&t, va)[3].is_none());
            t.flush_tlb();
            assert_eq!(t.pages.as_slice()[pt4].state.get(), PT_STATE_REUSABLE);
            assert_eq!(pool.in_use(), in_use - 1);

            // 2. A cut of a live 2 MiB leaf is detected, and a full unmap clears it.
            let va2 = base + 0x2000_0000 - 4 * PAGE_2M;
            let pte_2m = t.encode_pte_2m(0x4000_0000, true, prot, true, kind);
            assert!(t.write_pte_2m(va2, pte_2m) == HugeMapResult::Mapped);
            let cuts = |t: &SysmemPageTree, b: u64, l: u64| {
                if v3 {
                    t.range_cuts_live_leaf_mmu_v3(b, l)
                } else {
                    mmu_v2::range_cuts_live_leaf(t, b, l)
                }
            };
            assert!(cuts(&t, va2 + PAGE_4K, PAGE_4K));
            assert!(!cuts(&t, va2, PAGE_2M));
            let p0b = walk(&t, va2)[3].unwrap();
            let (_, _, _, _, i0b, _) = t.va_indices(va2);
            t.unmap_range(va2, PAGE_2M);
            assert_eq!(t.pages.as_slice()[p0b].read64(u32::from(i0b) * 16), 0);
            assert!(!t.pages.as_slice()[p0b].mask_has_bit(usize::from(i0b)));

            // 3. A split tags its table PTE_4K (tree level 5) without orphaning it: MMU v2 only;
            //    a v3 tree refuses the split and keeps the leaf.
            let va3 = base + 0x0800_0000;
            assert!(t.write_pte_2m(va3, t.encode_pte_2m(0x4020_0000, true, prot, true, kind)) == HugeMapResult::Mapped);
            let split = t.write_pte_4k(va3 + 3 * PAGE_4K, 0x0000_00ff_0000_0001);
            assert_eq!(split, !v3);
            if !v3 {
                let p0c = walk(&t, va3)[3].unwrap();
                let (_, _, _, _, i0c, _) = t.va_indices(va3);
                let tagged: std::vec::Vec<u8> = t
                    .pages
                    .as_slice()
                    .iter()
                    .skip(1)
                    .filter(|c| c.state.get() == PT_STATE_LIVE && c.parent.get() == p0c as u32 && c.slot.get() == i0c)
                    .map(|c| c.level.get())
                    .collect();
                assert_eq!(tagged, [PT_LEVEL_PTE_4K]);
            }

            // 4. A 64 KiB map after a 4 KiB map and unmap at the same VA succeeds.
            let va4 = base + 0x0c00_0000;
            assert!(t.write_pte_4k(va4, 0x0000_0001_0000_0001));
            t.unmap_range(va4, PAGE_4K);
            t.flush_tlb();
            let pte64 = t.encode_pte_64k(0x6_0000_0000, true, prot, true, kind);
            assert!(t.write_pte_64k_batch(va4, &[pte64]) == HugeMapResult::Mapped);
            let big_pt = walk(&t, va4)[5].expect("64 KiB table");
            assert!(t.pages.as_slice()[big_pt].is_video.get());

            // 5. An on-demand managed unmap clears a live 4 KiB PTE.
            let va5 = base + 0x1000_0000;
            assert!(t.write_pte_4k(va5, 0x0000_0003_0000_0001));
            let pt5 = walk(&t, va5)[4].unwrap();
            assert!(!t.pages.as_slice()[pt5].is_video.get());
            assert_eq!(managed_unmap(&mut t, va5, PAGE_4K), mmu_v2::UnmapResult::Ok);
            assert_eq!(t.pages.as_slice()[pt5].read64(0), 0);
            assert!(!t.pages.as_slice()[pt5].mask_has_bit(0));
            core::mem::forget(t);
        }
    }

    fn placement_digest_hybrid(v3: bool, mode: PtVidmemMode) -> u64 {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let rec = rmapi_node::test_trace::TraceRecording::start_locked();
        let mut t = make_real_pool_tree(v3, mode);
        t.set_leaf_4k_sysmem(true);
        let got = run_digest_script(&mut t, &pool, &rec);
        core::mem::forget(t);
        got
    }

    /// alloc_tree builds trees with `KernelVec::push_zeroed`: all-zero bytes must be `new()`.
    #[test]
    fn sysmem_page_tree_new_is_all_zero_bytes() {
        // A new field changes the size: check its zero value here before updating the size.
        assert_eq!(core::mem::size_of::<SysmemPageTree>(), 176);
        let mut v: KernelVec<SysmemPageTree> = KernelVec::new();
        let i = unsafe { v.push_zeroed() }.expect("slot");
        let z = &v.as_slice()[i];
        let n = SysmemPageTree::new();
        assert_eq!(
            (z.active, z.is_turing_plus, z.supports_512m, z.mmu_v3, z.dead, z.is_golden(), z.leaf_4k_sysmem()),
            (n.active, n.is_turing_plus, n.supports_512m, n.mmu_v3, n.dead, n.is_golden(), n.leaf_4k_sysmem())
        );
        assert_eq!((z.token, z.owner, z.gpu_id, z.root_phys, z.pt_session, z.gen), (n.token, n.owner, n.gpu_id, n.root_phys, n.pt_session, n.gen));
        assert_eq!((z.pages.len(), z.pages.as_slice().is_empty(), z.ext_maps.len()), (0, true, 0));
        assert_eq!(z.last_child.get(), n.last_child.get());
        assert_eq!((z.free_slot_head.get(), z.has_pending_free.get(), z.vid_pages.get()), (0, false, 0));
        assert_eq!(z.pt_mode(), PtVidmemMode::Off);
        let c = z.io.snapshot();
        assert_eq!((c.stores, c.zeroed, c.readbacks, c.drains, c.ns, z.io.invalidates.get()), (0, 0, 0, 0, 0, 0));
        v.clear_and_free();
    }

    #[test]
    fn pool_creation_aborts_on_diagnostic_probe_bus_loss_without_further_bar1() {
        // 1. UC bus loss under uvm_pt_vidmem=4 + bar1_store_probe=1: skips ioremap, WC probe,
        //    and mode-4 probe, frees FB, and remembers auto-off for the rest of the session.
        {
            let _g = RealPtGuard::start();
            let env_guard = FakeGpuEnv::start(4, 1);
            env().probe_uc_rc = -5;
            rmapi_node::test_trace::clear_diags();
            let got = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got, (0, PtVidmemMode::Off));
            let calls = env_guard.calls();
            assert!(matches!(calls.first(), Some(EnvCall::ProbeUc(_))));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::Ioremap(_))));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::ProbeWc(_))));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::ProbeRounds(_))));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::ProbeLight)));
            // Second ensure in the same session remembers auto-off and issues zero BAR1 calls.
            env().calls.clear();
            let got2 = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got2, (0, PtVidmemMode::Off));
            assert!(env_guard.calls().is_empty());
        }
        // 2. WC bus loss under uvm_pt_vidmem=4 + bar1_store_probe=1: unmaps io immediately,
        //    skips mode-4 probe, frees FB, and remembers auto-off for the rest of the session.
        {
            let _g = RealPtGuard::start();
            let env_guard = FakeGpuEnv::start(4, 1);
            env().probe_wc_rc = -5;
            rmapi_node::test_trace::clear_diags();
            let got = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got, (0, PtVidmemMode::Off));
            let calls = env_guard.calls();
            assert!(matches!(calls.get(0), Some(EnvCall::ProbeUc(_))));
            assert!(matches!(calls.get(1), Some(EnvCall::Ioremap(_))));
            assert!(matches!(calls.get(2), Some(EnvCall::ProbeWc(true))));
            assert!(matches!(calls.get(3), Some(EnvCall::Iounmap)));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::ProbeRounds(_))));
            assert!(!calls.iter().any(|c| matches!(c, EnvCall::ProbeLight)));
            env().calls.clear();
            let got2 = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got2, (0, PtVidmemMode::Off));
            assert!(env_guard.calls().is_empty());
        }
        // 3. Fixed mode (uvm_pt_vidmem=1) + bar1_store_probe=1 WC bus loss: unmaps io, remembers
        //    terminal failure for the session, and makes zero further BAR1 calls on retry.
        {
            let _g = RealPtGuard::start();
            let env_guard = FakeGpuEnv::start(1, 1);
            env().probe_wc_rc = -5;
            rmapi_node::test_trace::clear_diags();
            let got = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got, (0, PtVidmemMode::Off));
            let calls = env_guard.calls();
            assert!(matches!(calls.get(0), Some(EnvCall::ProbeUc(_))));
            assert!(matches!(calls.get(1), Some(EnvCall::Ioremap(_))));
            assert!(matches!(calls.get(2), Some(EnvCall::ProbeWc(true))));
            assert!(matches!(calls.get(3), Some(EnvCall::Iounmap)));
            env().calls.clear();
            let got2 = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got2, (0, PtVidmemMode::Off));
            assert!(env_guard.calls().is_empty());
        }
    }

    #[test]
    fn pool_creation_probes_uncached_before_the_wc_mapping_and_write_combined_through_it() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(1, 1);
        rmapi_node::test_trace::clear_diags();
        let got = unsafe { pt_pool_ensure(ENV_GPU) };
        assert_eq!(got, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        let p = env.slot().expect("pool slot");
        let (fb, io) = (p.fb_base, p.io);
        assert!(fb != 0 && !io.is_null());
        assert_eq!(
            env.calls(),
            [EnvCall::ProbeUc(ENV_BAR1_PHYS + fb), EnvCall::Ioremap(ENV_BAR1_PHYS + fb), EnvCall::ProbeWc(true)]
        );
        let diags = rmapi_node::test_trace::take_diags();
        let create: std::vec::Vec<_> = diags.iter().filter(|d| d.0 == PT_DIAG_POOL_CREATE).collect();
        assert_eq!(create, [&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 1)]);
        // The same session again: the pool exists and nothing is probed or mapped again.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert_eq!(env.calls().len(), 3);
        assert_eq!(env.fb_allocs(), 1);
    }

    #[test]
    fn pool_creation_without_the_probe_only_maps_and_a_failed_mapping_still_reports_uc() {
        {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(2, 0);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemL2Cached));
            let fb = env.slot().unwrap().fb_base;
            assert_eq!(env.calls(), [EnvCall::Ioremap(ENV_BAR1_PHYS + fb)]);
        }
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(1, 1);
        env.set_map_ok(false);
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let calls = env.calls();
        assert!(matches!(calls[..], [EnvCall::ProbeUc(a), EnvCall::Ioremap(b), EnvCall::ProbeWc(false)] if a == b));
        assert_eq!(env.fb_allocs(), 0, "the chunk goes back when the mapping fails");
        let diags = rmapi_node::test_trace::take_diags();
        assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x8000_0005)));
    }

    #[test]
    fn pt0_creates_no_pool_and_runs_no_probe() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(0, 1);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert!(env.calls().is_empty());
        assert_eq!(env.fb_allocs(), 0);
        assert!(env.slot().is_none());
    }

    const ENV_REGION_TOP: u64 = 4 << 30;

    #[test]
    fn carve_top_down_puts_kernel_chunks_at_the_top_and_off_keeps_them_bottom_up() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(1, 0);
        let mb = 1u64 << 20;
        // Off: bottom up, as before (the region starts at 2 MiB).
        let slab = unsafe { rmapi_node::chan_pool_fb_alloc(ENV_GPU, 2 * mb, 2 * mb) }.unwrap();
        assert_eq!(slab, 2 * mb);
        assert!(unsafe { rmapi_node::chan_pool_fb_free(ENV_GPU, slab) });
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert_eq!(env.slot().unwrap().fb_base, 2 * mb);
        drop(env);
        let env = FakeGpuEnv::start(1, 0);
        env.set_carve(true);
        // On: the pool chunk, then a slab chunk and a scrubber chunk below it, from the top.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert_eq!(env.slot().unwrap().fb_base, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES);
        let slab = unsafe { rmapi_node::chan_pool_fb_alloc(ENV_GPU, 2 * mb, 2 * mb) }.unwrap();
        assert_eq!(slab, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES - 2 * mb);
        let chunk = unsafe { rmapi_node::chan_pool_fb_alloc(ENV_GPU, 64 * mb, 2 * mb) }.unwrap();
        assert_eq!(chunk, slab - 64 * mb);
        assert!(unsafe { rmapi_node::chan_pool_fb_free(ENV_GPU, chunk) });
        assert!(unsafe { rmapi_node::chan_pool_fb_free(ENV_GPU, slab) });
    }

    #[test]
    fn carve_placebo_at_pt0_holds_the_pool_chunk_and_gives_trees_sysmem_only() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(0, 0);
        env.set_carve(true);
        rmapi_node::test_trace::clear_diags();
        // A placebo: the chunk is carved (top down) and mapped, trees get sysmem pages only.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let p = env.slot().expect("placebo slot");
        let fb = p.fb_base;
        assert_eq!(fb, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES);
        assert!(!p.io.is_null() && p.mode == PtVidmemMode::Off && p.pages.in_use() == 0);
        assert_eq!(env.calls(), [EnvCall::Ioremap(ENV_BAR1_PHYS + fb)]);
        let diags = rmapi_node::test_trace::take_diags();
        assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 0x10)));
        // Later VA spaces of the session: nothing new is carved or mapped.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!((env.calls().len(), env.fb_allocs()), (1, 1));
        // Retired at session end like a pool: unmapped, the chunk returned.
        unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
        assert_eq!(env.calls().last(), Some(&EnvCall::Iounmap));
        assert_eq!(env.fb_allocs(), 0);
        assert!(diags.iter().all(|d| d.0 != PT_DIAG_POOL_FULL));
        // At uvm_pt_vidmem=0 without the carve control nothing is made at all.
        drop(env);
        let env = FakeGpuEnv::start(0, 0);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert!(env.calls().is_empty() && env.slot().is_none());
    }

    const STORES: u64 = pt_pool::AUTO_PROBE_STORES as u64;

    #[test]
    fn auto_on_bare_metal_with_fast_stores_keeps_the_pool_in_mode_1() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(3, 0);
        env.set_host(false, STORES * 67 / 10, true);
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        let p = env.slot().unwrap();
        let fb = p.fb_base;
        assert!(!p.io.is_null() && p.mode == PtVidmemMode::VidmemVolatile && !p.auto_off);
        assert_eq!(
            env.calls(),
            [
                EnvCall::Ioremap(ENV_BAR1_PHYS + fb),
                EnvCall::ProbeLight,
                EnvCall::AutoLog(1, 0),
                EnvCall::Resolved(1),
            ]
        );
        let diags = rmapi_node::test_trace::take_diags();
        assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 0x101)));
        assert!(diags.contains(&(PT_DIAG_PROBE, (u64::from(ENV_GPU) << 32) | 4, STORES * 67 / 10, 1, 1)));
        // The session's later trees get the pool without a new probe.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert_eq!(env.calls().len(), 4);
    }

    /// Under a hypervisor (such as an ESXi guest) auto is 0 whatever a probe would read, so without
    /// `bar1_store_probe=1` it decides before any carve: no chunk, no mapping, no BAR1 store, and
    /// the FB touched end (the unload walk's bound) stays where it was. Still one log line, the
    /// 0x00a7 line 4 and the status per GSP session, remembered for the session's later trees.
    #[test]
    fn auto_under_a_hypervisor_decides_0_without_a_chunk_or_a_bar1_store() {
        use pt_pool::auto_reason::{HYPERVISOR, SKIPPED};
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(3, 0);
        env.set_host(true, STORES * 450, true);
        let touched = env.touched_end();
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let reasons = HYPERVISOR | SKIPPED;
        let calls = env.calls();
        assert_eq!(calls, [EnvCall::AutoLog(0, reasons), EnvCall::Resolved(0)]);
        assert_eq!((env.fb_allocs(), env.touched_end()), (0, touched), "nothing was carved");
        let p = env.slot().unwrap();
        assert!(p.io.is_null() && p.auto_off && p.session == ENV_SESSION && p.fb_base == 0);
        let diags = rmapi_node::test_trace::take_diags();
        assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x100 | (u64::from(reasons) << 12))));
        assert!(diags.contains(&(PT_DIAG_PROBE, (u64::from(ENV_GPU) << 32) | 4, 0, 1 << 1, u64::from(reasons) << 8)));
        // Later trees of the session: sysmem, quietly, nothing decided or carved again.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!(env.calls().len(), calls.len());
        assert!(rmapi_node::test_trace::take_diags().is_empty());
        // A new GSP session decides again, the same way.
        env.set_session(ENV_SESSION + 1);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!(env.calls()[calls.len()..], [EnvCall::AutoLog(0, reasons), EnvCall::Resolved(0)]);
        assert_eq!((env.fb_allocs(), env.touched_end()), (0, touched));
        // On bare metal a new session probes again.
        env.set_session(ENV_SESSION + 2);
        env.set_host(false, STORES * 7, true);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION + 2, PtVidmemMode::VidmemVolatile));
        assert!(!env.slot().unwrap().auto_off);
    }

    /// `bar1_store_probe=1` measures the guest anyway: the chunk is carved, probed uncached and
    /// write-combined, then by the auto probe, the decision (0) logs the store time, and the
    /// chunk goes back.
    #[test]
    fn auto_under_a_hypervisor_with_bar1_store_probe_measures_logs_and_lets_the_chunk_go() {
        use pt_pool::auto_reason::{HYPERVISOR, SLOW_STORE};
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(3, 1);
        env.set_host(true, STORES * 450, true);
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let reasons = HYPERVISOR | SLOW_STORE;
        let calls = env.calls();
        assert!(matches!(calls[..2], [EnvCall::ProbeUc(a), EnvCall::Ioremap(b)] if a == b));
        assert_eq!(
            calls[2..],
            [
                EnvCall::ProbeWc(true),
                EnvCall::ProbeLight,
                EnvCall::AutoLog(0, reasons),
                EnvCall::Resolved(0),
                EnvCall::Iounmap
            ]
        );
        assert_eq!(env.fb_allocs(), 0, "the chunk goes back");
        let p = env.slot().unwrap();
        assert!(p.io.is_null() && p.auto_off && p.session == ENV_SESSION);
        let diags = rmapi_node::test_trace::take_diags();
        let line = diags.iter().find(|d| d.0 == PT_DIAG_POOL_CREATE).unwrap();
        assert!(line.2 != 0, "the chunk let go is named");
        assert_eq!((line.3, line.4), (0, 0x100 | (u64::from(reasons) << 12)));
        assert!(diags.contains(&(PT_DIAG_PROBE, (u64::from(ENV_GPU) << 32) | 4, STORES * 450, 1 | 1 << 1, u64::from(reasons) << 8)));
        // Later trees of the session: sysmem, quietly, no second probe or chunk.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!(env.calls().len(), calls.len());
        assert!(rmapi_node::test_trace::take_diags().is_empty());
    }

    #[test]
    fn auto_on_bare_metal_resolves_to_0_on_slow_stores_or_a_failed_canary() {
        use pt_pool::auto_reason::{CANARY, SLOW_STORE};
        for (ns, canary, reasons) in [(STORES * 20 + 1, true, SLOW_STORE), (STORES * 6, false, CANARY)] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(3, 0);
            env.set_host(false, ns, canary);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert!(env.calls().contains(&EnvCall::AutoLog(0, reasons)));
            assert_eq!(env.fb_allocs(), 0);
        }
        // Exactly 20 ns per store keeps the pool.
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(3, 0);
        env.set_host(false, STORES * 20, true);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
    }

    #[test]
    fn auto_resolved_to_0_with_the_carve_control_keeps_the_chunk_as_the_placebo() {
        use pt_pool::auto_reason::{HYPERVISOR, SKIPPED, SLOW_STORE};
        // Bare metal, probed and found slow; then a hypervisor, decided before the carve, whose
        // placebo is carved and mapped all the same but never probed.
        for (hypervisor, reasons) in [(false, SLOW_STORE), (true, HYPERVISOR | SKIPPED)] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(3, 0);
            env.set_carve(true);
            env.set_host(hypervisor, STORES * 21, true);
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            let p = env.slot().unwrap();
            assert!(!p.io.is_null() && p.mode == PtVidmemMode::Off && !p.auto_off);
            let fb = p.fb_base;
            assert_eq!(fb, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES);
            assert_eq!(env.fb_allocs(), 1);
            let diags = rmapi_node::test_trace::take_diags();
            let line = diags.iter().find(|d| d.0 == PT_DIAG_POOL_CREATE).unwrap();
            assert_eq!(*line, (PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 0x10 | 0x100 | (u64::from(reasons) << 12)));
            let decided = [EnvCall::AutoLog(0, reasons), EnvCall::Resolved(0)];
            let calls = env.calls();
            if hypervisor {
                assert_eq!(calls[..2], decided);
                assert_eq!(calls[2..], [EnvCall::Ioremap(ENV_BAR1_PHYS + fb)]);
            } else {
                assert_eq!(calls[..2], [EnvCall::Ioremap(ENV_BAR1_PHYS + fb), EnvCall::ProbeLight]);
                assert_eq!(calls[2..], decided);
            }
            // Later trees: sysmem from the placebo, nothing decided again.
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
            unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
            assert_eq!((env.calls().last(), env.fb_allocs()), (Some(&EnvCall::Iounmap), 0));
        }
    }

    /// The decision under a hypervisor comes before the carve, so a placebo chunk that then
    /// cannot be had is only remembered: one decision line per session, no second report.
    #[test]
    fn auto_under_a_hypervisor_with_the_carve_control_reports_once_when_the_placebo_fails() {
        use pt_pool::auto_reason::{HYPERVISOR, SKIPPED};
        let mb = 1u64 << 20;
        for reason in [3u64, 5] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(3, 0);
            env.set_carve(true);
            env.set_host(true, STORES * 450, true);
            if reason == 3 {
                // A region smaller than the 16 MiB chunk (inside BAR1, so the carve suits).
                assert!(unsafe { rmapi_node::test_fb_seed(ENV_GPU, 0, 8 * mb - 1) });
            } else {
                env.set_map_ok(false);
            }
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off), "reason {reason}");
            let calls = env.calls();
            assert_eq!(calls[..2], [EnvCall::AutoLog(0, HYPERVISOR | SKIPPED), EnvCall::Resolved(0)]);
            let decisions = calls.iter().filter(|c| matches!(c, EnvCall::AutoLog(..))).count();
            assert_eq!(decisions, 1, "reason {reason}: {calls:?}");
            assert!(!calls.contains(&EnvCall::ProbeLight));
            assert_eq!(env.fb_allocs(), 0, "reason {reason}: no chunk is kept");
            let p = env.slot().expect("slot");
            assert!(p.io.is_null() && p.auto_off && p.mode == PtVidmemMode::Off, "reason {reason}");
            let diags = rmapi_node::test_trace::take_diags();
            assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x8000_0000 | reason)));
            assert_eq!(diags.iter().filter(|d| d.0 == PT_DIAG_PROBE).count(), 1);
            // Later trees of the session: sysmem, quietly.
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
            assert!(rmapi_node::test_trace::take_diags().is_empty());
        }
    }

    /// Drops pool I/O that earlier tests left uncharged, so a test starts from zero.
    fn pt_io_test_reset() {
        let pending = unsafe { &mut *ptr::addr_of_mut!(PT_IO_PENDING) };
        pending.writes_mark = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
        pending.zeroed = 0;
        pending.readbacks = 0;
        pending.drains = 0;
        pending.t0 = 0;
        pending.timed = false;
    }

    fn io_of(t: &SysmemPageTree) -> (u64, u64, u64, u64, u64) {
        let c = t.io.snapshot();
        (c.stores, c.zeroed, c.readbacks, c.drains, t.io.invalidates.get())
    }

    #[test]
    fn pool_io_counters_charge_every_batch_to_its_tree_and_pool_v2_v3() {
        for v3 in [false, true] {
            let levels = if v3 { 6u64 } else { 5 }; // root + directories + the 4 KiB leaf
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            pt_io_test_reset();
            let mut t = make_real_pool_tree(v3, PtVidmemMode::VidmemVolatile);
            let va = high_va(v3);
            // One 4 KiB map: every level zeroed in the pool; one PDE store per directory level
            // below the root, two for the dual PDE0 (BIG half cleared, SMALL half set), one PTE.
            assert!(t.write_pte_4k(va, 0x1001));
            t.flush_tlb();
            let stores = (levels - 2) + 2 + 1;
            assert_eq!(io_of(&t), (stores, levels, 1, 1, 1));
            // 16 more PTEs into the same leaf: 16 stores, one drain.
            assert!(t.write_pte_4k_batch(va + PAGE_4K, &[0x2001u64; 16]));
            t.flush_tlb();
            assert_eq!(io_of(&t), (stores + 16, levels, 2, 2, 2));
            // A 2 MiB leaf over an existing PDE0 whose slot already holds that PTE reads it back.
            let va2 = va + PAGE_2M;
            assert!(t.write_pte_2m(va2, 0x4000_0001) == HugeMapResult::Mapped);
            assert!(t.write_pte_2m(va2, 0x4000_0001) == HugeMapResult::Mapped);
            t.flush_tlb();
            assert_eq!(io_of(&t), (stores + 16 + 2, levels, 4, 3, 3));
            let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
            let total = pools[pool.slot].io_total;
            assert_eq!((total.stores, total.zeroed, total.readbacks, total.drains), (stores + 18, levels, 4, 3));

            // The hybrid: the leaf and its PTE stores are sysmem and not counted; a batch of
            // sysmem PTEs only charges nothing and drains nothing.
            pt_io_test_reset();
            let mut h = make_hybrid_tree(v3, PtVidmemMode::VidmemVolatile);
            assert!(h.write_pte_4k(va, 0x1001));
            h.flush_tlb();
            assert_eq!(io_of(&h), (stores - 1, levels - 1, 1, 1, 1));
            assert!(h.write_pte_4k_batch(va + PAGE_4K, &[0x2001u64; 16]));
            h.flush_tlb();
            assert_eq!(io_of(&h), (stores - 1, levels - 1, 1, 1, 2));
            core::mem::forget(t);
            core::mem::forget(h);
        }
    }

    #[test]
    fn pool_io_lines_at_tree_destroy_and_pool_retire() {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        pt_io_test_reset();
        rmapi_node::test_trace::clear_diags();
        let mut t = make_real_pool_tree(false, PtVidmemMode::VidmemL2Cached);
        let va = high_va(false);
        assert!(t.write_pte_4k(va, 0x1001));
        t.flush_tlb();
        let (stores, zeroed, readbacks, _, inval) = io_of(&t);
        t.unmap_range(va, PAGE_4K);
        t.flush_tlb();
        let after = io_of(&t);
        t.destroy();
        let diags = rmapi_node::test_trace::take_diags();
        let line = diags.iter().find(|d| d.0 == PT_DIAG_TREE_IO).expect("0x00a5 at destroy");
        let a = (u64::from(FAKE_POOL_GPU) << 32) | (u64::from(PtVidmemMode::VidmemL2Cached as u32) << 1);
        assert_eq!(*line, (PT_DIAG_TREE_IO, a, after.0, (after.1 << 32) | after.2, after.4 << 32));
        assert!(after.0 > stores && after.1 == zeroed && after.2 > readbacks && after.4 > inval);
        // A sysmem-only tree prints no 0x00a5 line.
        let mut s = make_real_pool_tree(false, PtVidmemMode::Off);
        assert!(s.write_pte_4k(va, 0x1001));
        s.flush_tlb();
        s.destroy();
        assert!(rmapi_node::test_trace::take_diags().iter().all(|d| d.0 != PT_DIAG_TREE_IO));
        // Retire prints the pool's totals: everything the destroyed tree did.
        let pools = unsafe { &mut *ptr::addr_of_mut!(VID_PT_POOLS) };
        let total = pools[pool.slot].io_total;
        assert_eq!((total.stores, total.zeroed, total.readbacks), (after.0, after.1, after.2));
        unsafe { pt_pool_retire(&mut pools[pool.slot], false) };
        let diags = rmapi_node::test_trace::take_diags();
        let line = diags.iter().find(|d| d.0 == PT_DIAG_POOL_IO).expect("0x00a6 at retire");
        assert_eq!(
            *line,
            (
                PT_DIAG_POOL_IO,
                u64::from(FAKE_POOL_GPU) << 32,
                total.stores,
                (total.zeroed << 32) | total.readbacks,
                total.drains << 32
            )
        );
        // FakePool's drop frees the (now retired) slot.
        pools[pool.slot].gpu_id = FAKE_POOL_GPU;
    }

    #[test]
    fn pool_io_time_is_measured_only_under_gsp_debug() {
        let _g = RealPtGuard::start();
        let _pool = FakePool::install();
        pt_io_test_reset();
        rmapi_node::test_trace::set_clock_step_ns(250);
        let mut t = make_real_pool_tree(false, PtVidmemMode::VidmemVolatile);
        let va = high_va(false);
        // gsp_debug off: no window is timed.
        assert!(t.write_pte_4k(va, 0x1001));
        t.flush_tlb();
        assert!(t.write_pte_4k(va + PAGE_4K, 0x1001));
        t.flush_tlb();
        assert_eq!(t.io.ns.get(), 0);
        // gsp_debug on: the next attribution samples it, the window after that is timed (its
        // first pool store reads the clock once, the sync once more: one 250 ns step).
        rmapi_node::test_trace::set_gsp_debug(true);
        assert!(t.write_pte_4k(va + 2 * PAGE_4K, 0x1001));
        t.flush_tlb();
        assert_eq!(t.io.ns.get(), 0);
        assert!(t.write_pte_4k(va + 3 * PAGE_4K, 0x1001));
        t.flush_tlb();
        rmapi_node::test_trace::set_gsp_debug(false);
        rmapi_node::test_trace::set_clock_step_ns(0);
        assert_eq!(t.io.ns.get(), 250);
        pt_io_test_reset();
        core::mem::forget(t);
    }

    /// Batched VRAM page-table mapping cost: a pool tree's 4 KiB leaf run goes
    /// to `nv_rs_uvm_pt_io_write64_batch` in one call per 2 MiB window, a 64 KiB run in one
    /// call as well, and an MMU v3 unmap clears each window's run with one
    /// `nv_rs_uvm_pt_io_zero_qwords` call; the per-entry helper carries the PDE stores only.
    /// Entries, pool store counts and the freed leaves are what the per-entry path gave (the
    /// placement digests pin every byte as well). The chunk is dirtied first, so a pool page
    /// handed out without its zero shows: every slot the runs left out must read 0.
    #[test]
    fn pool_leaf_runs_take_one_call_per_window_v2_v3() {
        for v3 in [false, true] {
            let levels = if v3 { 6u64 } else { 5 }; // root + directories + the 4 KiB leaf
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            pool.dirty();
            pt_io_test_reset();
            let mut t = make_real_pool_tree(v3, PtVidmemMode::VidmemVolatile);
            let mut s = make_real_pool_tree(v3, PtVidmemMode::Off);
            // From slot 100 of a 2 MiB leaf: windows of 412, 512 and 76 entries, one PDE0 page.
            let base = high_va(v3) + 100 * PAGE_4K;
            let pages = 1000usize;
            let windows = 3u64;
            let phys: std::vec::Vec<u64> =
                (0..pages as u64).map(|i| 0x8_0000_0000 + i * 0x3000).collect();
            let c0 = pt_io_calls();
            let (st, stats) = pa_map(&mut t, base, &phys, 0, pages, false, false, false);
            assert_eq!((st, stats.ptes_4k), (status::OK, pages as u64), "v3 {v3}");
            t.flush_tlb();
            let c1 = pt_io_calls();
            assert_eq!(c1.1 - c0.1, windows, "one batch call per window, v3 {v3}");
            // Per-entry calls: one PDE store per new directory below the root, two per new leaf.
            assert_eq!(c1.0 - c0.0, (levels - 2) + 2 * windows, "v3 {v3}");
            assert_eq!(c1.2 - c0.2, 0, "v3 {v3}");
            // Pool stores and zeroed pages as the per-entry path counted them.
            let stores = pages as u64 + (levels - 2) + 2 * windows;
            assert_eq!(io_of(&t), (stores, (levels - 1) + windows, 1, 1, 1), "v3 {v3}");
            // No pool page kept the dirt, and every leaf slot outside the runs reads 0.
            assert_eq!(assert_no_pool_dirt(&t, v3), (levels - 1 + windows) as usize, "v3 {v3}");
            let leaves: std::vec::Vec<usize> = (0..windows)
                .map(|w| {
                    let pt = walk(&t, (base & !(PAGE_2M - 1)) + w * PAGE_2M)[4].expect("4 KiB leaf");
                    assert!(t.pages.as_slice()[pt].is_video.get());
                    pt
                })
                .collect();
            for (w, &pt) in leaves.iter().enumerate() {
                let run = match w {
                    0 => 100..512usize,
                    1 => 0..512,
                    _ => 0..76,
                };
                for q in (0..512usize).filter(|q| !run.contains(q)) {
                    assert_eq!(page_qword(&t, pt, q), 0, "v3 {v3} window {w} slot {q}");
                }
            }
            // Every entry is a live, non-zero PTE and reads as the sysmem tree's.
            let (st, _) = pa_map(&mut s, base, &phys, 0, pages, false, false, false);
            assert_eq!(st, status::OK);
            for i in 0..pages as u64 {
                let va = base + i * PAGE_4K;
                let got = pa_leaf_at(&t, va);
                assert!(matches!(got, Some((pte, PAGE_4K)) if pte != 0), "v3 {v3} page {i}: {got:?}");
                assert_eq!(got, pa_leaf_at(&s, va), "v3 {v3} page {i}");
            }
            // A 64 KiB run of 20 entries in a 2 MiB slot of its own under the same PDE0: one
            // batch call; the per-entry helper stores the two PDE0 halves; one pool page more.
            let va64 = (base & !(PAGE_2M - 1)) + 4 * PAGE_2M + 3 * PAGE_64K;
            let (io0, c4) = (io_of(&t), pt_io_calls());
            assert!(map_video_64k(&mut t, va64, 20), "v3 {v3}");
            t.flush_tlb();
            let (io1, c5) = (io_of(&t), pt_io_calls());
            assert_eq!((c5.0 - c4.0, c5.1 - c4.1, c5.2 - c4.2), (2, 1, 0), "64 KiB run, v3 {v3}");
            // Stores, zeroed pages, drains, invalidates (the entry reads above are read-backs
            // charged at this sync, so read-backs are left out).
            assert_eq!(
                (io1.0 - io0.0, io1.1 - io0.1, io1.3 - io0.3, io1.4 - io0.4),
                (2 + 20, 1, 1, 1),
                "64 KiB run, v3 {v3}"
            );
            assert!(map_video_64k(&mut s, va64, 20), "v3 {v3}");
            let big_t = walk(&t, va64)[5].expect("64 KiB table");
            let big_s = walk(&s, va64)[5].expect("64 KiB table");
            assert!(t.pages.as_slice()[big_t].is_video.get());
            assert_eq!(assert_no_pool_dirt(&t, v3), (levels + windows) as usize, "v3 {v3}");
            for q in 0..512usize {
                let e = page_qword(&t, big_t, q);
                assert_eq!(e != 0, (3..23).contains(&q), "v3 {v3} 64 KiB slot {q}: {e:#x}");
                if q < mmu_v2::PTE_64K_ENTRIES {
                    assert_eq!(e, page_qword(&s, big_s, q), "v3 {v3} 64 KiB slot {q}");
                }
            }
            // Unmap: on MMU v3 one zero run per window; the leaves go back to the pool zeroed.
            let leaves: std::vec::Vec<usize> =
                leaves.iter().map(|&pt| t.pages.as_slice()[pt].cpu.get() as usize).collect();
            let in_use = pool.in_use();
            let st0 = io_of(&t).0;
            let c2 = pt_io_calls();
            t.unmap_range(base, (pages as u64) * PAGE_4K);
            t.flush_tlb();
            let c3 = pt_io_calls();
            let st1 = io_of(&t).0;
            if v3 {
                assert_eq!(c3.2 - c2.2, windows, "one zero run per window");
                assert_eq!(c3.1 - c2.1, 0);
                assert_eq!(st1 - st0, pages as u64 + (c3.0 - c2.0), "every unmap store counted once");
            } else {
                // MMU v2 unmaps keep the per-entry walker (mmu_v2::unmap_range_break_before_make).
                assert_eq!(c3.2 - c2.2, 0);
                assert!(c3.0 - c2.0 >= pages as u64);
            }
            assert!(pool.in_use() + windows as u32 <= in_use, "v3 {v3}");
            for cpu in leaves {
                for q in 0..512usize {
                    assert_eq!(unsafe { ptr::read_volatile((cpu as *const u64).add(q)) }, 0, "v3 {v3}");
                }
            }
            core::mem::forget(t);
            core::mem::forget(s);
        }
    }

    /// Qword `q` of page `idx` of `t`, read from the page's memory (no read-back counted).
    fn page_qword(t: &SysmemPageTree, idx: usize, q: usize) -> u64 {
        let cpu = t.pages.as_slice()[idx].cpu.get() as *const u64;
        assert!(!cpu.is_null() && q < 512);
        unsafe { ptr::read_volatile(cpu.add(q)) }
    }

    /// Asserts that no qword of a live pool page of `t` holds `POOL_DIRT` (after
    /// `FakePool::dirty`, a page handed out without its zero keeps it); returns the pages.
    fn assert_no_pool_dirt(t: &SysmemPageTree, v3: bool) -> usize {
        let mut pages = 0usize;
        for (i, pg) in t.pages.as_slice().iter().enumerate() {
            if pg.state.get() != PT_STATE_LIVE || !pg.is_video.get() || pg.cpu.get().is_null() {
                continue;
            }
            for q in 0..512usize {
                let v = page_qword(t, i, q);
                assert_ne!(v, POOL_DIRT, "v3 {v3}: dirt in pool page {i} ({:#x}) qword {q}", pg.phys.get());
            }
            pages += 1;
        }
        pages
    }

    /// Maps `n` 64 KiB VIDEO pages at `va` (64 KiB aligned, not 2 MiB aligned) with
    /// `map_contig_range`, which takes its 64 KiB (BIG) path for them.
    fn map_video_64k(t: &mut SysmemPageTree, va: u64, n: u64) -> bool {
        let kind = t.default_pte_kind();
        t.map_contig_range(va, 0x6_0003_0000, n * PAGE_64K, true, PeerPteMode::Local, Protection::ReadWrite, true, kind)
    }

    /// For every live pool page of `t` (a pool tree without the hybrid): no qword keeps the
    /// dirt, and in `log` (the stand-ins' store log) the page was zeroed before any store into
    /// it and, below the root, before the non-zero store of the PDE that publishes it, which
    /// came before any store into the page. Returns the pages checked.
    fn assert_pool_pages_zeroed_published_filled(t: &SysmemPageTree, log: &[(usize, u64, bool)], v3: bool) -> usize {
        let slice = t.pages.as_slice();
        let pages = assert_no_pool_dirt(t, v3);
        let mut checked = 0usize;
        for (i, pg) in slice.iter().enumerate() {
            let cpu = pg.cpu.get() as usize;
            if pg.state.get() != PT_STATE_LIVE || !pg.is_video.get() || cpu == 0 {
                continue;
            }
            let zero = log
                .iter()
                .position(|e| e.2 && e.0 == cpu)
                .unwrap_or_else(|| panic!("v3 {v3}: pool page {i} never zeroed"));
            let first = log.iter().position(|e| !e.2 && e.0 >= cpu && e.0 < cpu + 4096);
            if let Some(f) = first {
                assert!(zero < f, "v3 {v3}: pool page {i} stored at {f} before its zero at {zero}");
            }
            let parent = pg.parent.get();
            if parent != u32::MAX {
                let slot = usize::from(pg.slot.get());
                let off = match pg.level.get() {
                    PT_LEVEL_PTE_4K => slot * 16 + 8,
                    PT_LEVEL_PTE_64K => slot * 16,
                    _ => slot * 8,
                };
                let pde = slice[parent as usize].cpu.get() as usize + off;
                let p = log
                    .iter()
                    .position(|e| !e.2 && e.0 == pde && e.1 != 0)
                    .unwrap_or_else(|| panic!("v3 {v3}: no PDE store for pool page {i}"));
                assert!(zero < p, "v3 {v3}: pool page {i} published at {p} before its zero at {zero}");
                if let Some(f) = first {
                    assert!(p < f, "v3 {v3}: pool page {i} filled at {f} before its PDE at {p}");
                }
            }
            checked += 1;
        }
        assert_eq!(checked, pages, "v3 {v3}");
        checked
    }

    /// Publication ordering invariant for VRAM page-table pool pages: a pool page is zeroed before
    /// the PDE that publishes it is stored, and that PDE before anything goes into the page.
    /// The chunk is dirtied first and the stand-ins log every pool store in program order;
    /// covers the root, every directory, three 4 KiB leaves and a 64 KiB table, MMU v2 and v3.
    #[test]
    fn pool_pages_are_zeroed_then_published_then_filled_v2_v3() {
        for v3 in [false, true] {
            let levels = if v3 { 6usize } else { 5 }; // root + directories + the 4 KiB leaf
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            pool.dirty();
            pt_io_test_reset();
            pt_io_log_start();
            let mut t = make_real_pool_tree(v3, PtVidmemMode::VidmemVolatile);
            let base = high_va(v3) + 100 * PAGE_4K;
            let phys: std::vec::Vec<u64> = (0..1000u64).map(|i| 0x8_0000_0000 + i * 0x3000).collect();
            let (st, _) = pa_map(&mut t, base, &phys, 0, 1000, false, false, false);
            assert_eq!(st, status::OK, "v3 {v3}");
            let va64 = (base & !(PAGE_2M - 1)) + 4 * PAGE_2M + 3 * PAGE_64K;
            assert!(map_video_64k(&mut t, va64, 20), "v3 {v3}");
            t.flush_tlb();
            let log = pt_io_log_stop();
            // The root and the directories, three 4 KiB leaves and one 64 KiB table.
            assert_eq!(assert_pool_pages_zeroed_published_filled(&t, &log, v3), levels - 1 + 4, "v3 {v3}");
            core::mem::forget(t);
        }
    }

    /// The stand-ins' run rule is the C helpers' (`nv_rs_uvm_pt_io_run`): both are held to the
    /// reference "8-byte aligned and offset / 8 + count <= 512", here and in
    /// tests/uvm-pt-io/test.c (tools/check_uvm_pt_io.sh), over every offset to 4200, every count
    /// to 600 and counts whose `count * 8` overflows.
    #[test]
    fn pt_io_run_fits_is_the_c_helpers_rule() {
        let rule = |off: u32, count: u32| off % 8 == 0 && u64::from(off) / 8 + u64::from(count) <= 512;
        for count in (0..=600u32).chain([0x1fff_ffff, 0x2000_0000, 0x2000_0001, 0x8000_0000, u32::MAX]) {
            for off in (0..=4200u32).chain([0xffff_fff8, u32::MAX]) {
                assert_eq!(pt_io_run_fits(off, count), rule(off, count), "offset {off} count {count}");
            }
        }
    }

    /// A pool run the C helpers drop whole (not 8-byte aligned, or past the page) stores nothing,
    /// as in C, and fails the test that made it when the test's `RealPtGuard` goes; a run that
    /// fits is stored and not recorded.
    #[test]
    #[should_panic(expected = "pool runs the C helpers drop whole (offset, count): [(4088, 2), (4, 1), (4096, 1)]")]
    fn a_pool_run_the_c_helpers_drop_fails_the_test_that_made_it() {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let page = pool.buf as *mut c_void;
        let vals = [0x1001u64, 0x2001];
        unsafe {
            nv_rs_uvm_pt_io_write64_batch(page, 511 * 8, vals.as_ptr(), 2);
            nv_rs_uvm_pt_io_write64_batch(page, 4, vals.as_ptr(), 1);
            nv_rs_uvm_pt_io_zero_qwords(page, 4096, 1);
            nv_rs_uvm_pt_io_write64_batch(page, 510 * 8, vals.as_ptr(), 2);
        }
        for (q, want) in [(0usize, 0u64), (1, 0), (509, 0), (510, 0x1001), (511, 0x2001), (512, 0)] {
            assert_eq!(unsafe { ptr::read_volatile((pool.buf as *const u64).add(q)) }, want, "qword {q}");
        }
    }

    /// Controls for the digest test: the hybrid changes the digest of every pool tree (it sees
    /// placement), and leaves a sysmem-only tree (`uvm_pt_vidmem=0`) exactly as it was.
    #[test]
    fn pt_placement_digest_sees_the_hybrid_and_pt0_ignores_it() {
        for v3 in [false, true] {
            let off = placement_digest(v3, PtVidmemMode::Off);
            assert_eq!(placement_digest_hybrid(v3, PtVidmemMode::Off), off);
            for mode in [PtVidmemMode::VidmemVolatile, PtVidmemMode::VidmemL2Cached] {
                let plain = placement_digest(v3, mode);
                let hybrid = placement_digest_hybrid(v3, mode);
                assert_ne!(hybrid, plain, "v3={v3} mode={mode:?}");
                assert_ne!(hybrid, off);
            }
        }
    }

    // ---- Review fixes (N2-PT review round 1) ----

    /// `uvm_pt_4k_sysmem` reaches a tree only through `alloc_tree`, and only a pool tree: the
    /// module parameter (the stand-in reads the fake GPU's value) at 0, 1 and 2 against
    /// `uvm_pt_vidmem` 0, 1 and 2, on real MMU v2 and v3 trees. The registration line (0x00a1)
    /// and the destroy line (0x00a5) carry the flag as bit 3 of a, and 0x00a1 c names the root
    /// alone (a tree is registered before anything is mapped).
    #[test]
    fn alloc_tree_takes_uvm_pt_4k_sysmem_for_pool_trees_only_and_the_diags_carry_it_v2_v3() {
        let mut backend = KernelUvmBackend;
        for v3 in [false, true] {
            for vidmem in [0u32, 1, 2] {
                for raw in [0u32, 1, 2] {
                    let _g = RealPtGuard::start();
                    let env = FakeGpuEnv::start(vidmem, 0);
                    env.set_mmu_v3(v3);
                    env.set_pt_4k_sysmem(raw);
                    pt_io_test_reset();
                    rmapi_node::test_trace::clear_diags();
                    let case = std::format!("v3={v3} uvm_pt_vidmem={vidmem} uvm_pt_4k_sysmem={raw}");
                    let pool_tree = vidmem != 0;
                    let hybrid = pool_tree && raw == 1;
                    let token = 0x4b5f_0000_0000_0000u64
                        | (u64::from(v3) << 8)
                        | (u64::from(vidmem) << 4)
                        | u64::from(raw);
                    let tree = alloc_tree(token, ENV_GPU).expect("tree");
                    assert_eq!(tree.leaf_4k_sysmem(), hybrid, "{case}: tree flag");
                    assert_eq!(
                        (tree.mmu_v3, tree.pt_session != 0, tree.root_is_video()),
                        (v3, pool_tree, pool_tree),
                        "{case}"
                    );
                    assert!(backend.set_page_directory(token).is_ok());
                    let diags = rmapi_node::test_trace::take_diags();
                    let roots: std::vec::Vec<_> =
                        diags.iter().filter(|d| d.0 == PT_DIAG_TREE_ROOT).collect();
                    if pool_tree {
                        assert_eq!(roots.len(), 1, "{case}");
                        let (_, a, b, c, _) = *roots[0];
                        assert_eq!(a >> 32, u64::from(ENV_GPU));
                        assert_eq!(a & 0x8 != 0, hybrid, "{case}: 0x00a1 a bit 3");
                        assert_eq!((a >> 1) & 0x3, u64::from(vidmem), "{case}: 0x00a1 mode");
                        assert_eq!((b, c), (tree.root_phys, 1u64 << 32), "{case}: 0x00a1 b, c");
                    } else {
                        assert!(roots.is_empty(), "{case}");
                    }
                    // A 4 KiB map: its leaf in sysmem exactly in the hybrid, its PDE0 (the
                    // tree's own level numbers) in the pool on every pool tree.
                    let va = high_va(v3);
                    assert!(tree.write_pte_4k(va, 0x1001));
                    tree.flush_tlb();
                    let w = walk(&*tree, va);
                    let (p0, pt4) = (w[3].expect("PDE0"), w[4].expect("4 KiB leaf"));
                    let (_, _, _, _, _, ip) = tree.va_indices(va);
                    let slice = tree.pages.as_slice();
                    assert_eq!((slice[p0].level.get(), slice[pt4].level.get()), (PT_LEVEL_PDE0, PT_LEVEL_PTE_4K));
                    assert_eq!(slice[p0].is_video.get(), pool_tree, "{case}: PDE0");
                    assert_eq!(slice[pt4].is_video.get(), pool_tree && !hybrid, "{case}: leaf");
                    assert_eq!(slice[pt4].read64(u32::from(ip) * 8), 0x1001);
                    tree.destroy();
                    let diags = rmapi_node::test_trace::take_diags();
                    let io: std::vec::Vec<_> =
                        diags.iter().filter(|d| d.0 == PT_DIAG_TREE_IO).collect();
                    if pool_tree {
                        assert_eq!(io.len(), 1, "{case}");
                        assert_eq!(io[0].1 & 0x8 != 0, hybrid, "{case}: 0x00a5 a bit 3");
                        assert_eq!((io[0].1 >> 1) & 0x3, u64::from(vidmem), "{case}: 0x00a5 mode");
                        // The hybrid's leaf and PTE went to sysmem: one pool page fewer zeroed.
                        let levels = if v3 { 6u64 } else { 5 };
                        assert_eq!(io[0].3 >> 32, if hybrid { levels - 1 } else { levels }, "{case}");
                    } else {
                        assert!(io.is_empty(), "{case}");
                    }
                    assert!(!tree.active);
                }
            }
        }
    }

    /// `uvm_pt_vidmem=3` when the session's chunk cannot be carved (reason 3), reached through
    /// BAR1 (4) or mapped (5): a decision of 0 with `NO_PROBE` (and the hypervisor bit), logged,
    /// in 0x00a7 line 4 and in the status, and remembered: the session's later trees neither
    /// carve again nor print again. A new session decides again. A guest carves (and so can
    /// fail) only with `bar1_store_probe=1`.
    #[test]
    fn auto_without_a_chunk_decides_0_once_per_session_and_reports_it() {
        use pt_pool::auto_reason::{HYPERVISOR, NO_PROBE};
        let mb = 1u64 << 20;
        for (reason, hypervisor) in [(3u64, false), (4, false), (5, true)] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(3, u32::from(hypervisor));
            env.set_host(hypervisor, STORES * 5, true);
            match reason {
                // A region smaller than the 16 MiB chunk.
                3 => assert!(unsafe { rmapi_node::test_fb_seed(ENV_GPU, 0, 8 * mb - 1) }),
                4 => env.set_bar1_size(mb),
                _ => env.set_map_ok(false),
            }
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off), "reason {reason}");
            let reasons = NO_PROBE | if hypervisor { HYPERVISOR } else { 0 };
            let calls = env.calls();
            assert!(calls.contains(&EnvCall::AutoLog(0, reasons)), "reason {reason}: {calls:?}");
            assert!(calls.contains(&EnvCall::Resolved(0)));
            assert!(!calls.contains(&EnvCall::ProbeLight));
            assert_eq!(env.fb_allocs(), 0, "reason {reason}: no chunk is kept");
            let p = env.slot().expect("slot");
            assert!(p.io.is_null() && p.auto_off && p.session == ENV_SESSION && p.mode == PtVidmemMode::Off);
            let diags = rmapi_node::test_trace::take_diags();
            assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x8000_0000 | reason)));
            assert!(diags.contains(&(
                PT_DIAG_PROBE,
                (u64::from(ENV_GPU) << 32) | 4,
                0,
                u64::from(hypervisor) << 1,
                u64::from(reasons) << 8
            )));
            // The session's later trees: sysmem, with no carve, log or diag line.
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
            assert!(rmapi_node::test_trace::take_diags().is_empty());
            // A new GSP session that can have its chunk decides again, with the probe.
            assert!(unsafe { rmapi_node::test_fb_seed(ENV_GPU, 0, (4u64 << 30) - 1) });
            env.set_bar1_size(ENV_BAR1_SIZE);
            env.set_map_ok(true);
            env.set_host(false, STORES * 7, true);
            env.set_session(ENV_SESSION + 1);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION + 1, PtVidmemMode::VidmemVolatile));
            assert!(!env.slot().unwrap().auto_off);
            assert_eq!(env.calls().last(), Some(&EnvCall::Resolved(1)));
        }
    }

    /// `uvm_pt_vidmem=4` on bare-metal GA100: the fresh chunk is probed with
    /// `AUTO_MEDIAN_ROUNDS` rounds and the median decides (the plan's {5,6,60}: 6 ns, mode 1);
    /// one log line naming `uvm_pt_vidmem_resolved=1`, diag 0x00a7 line 6, the status, and the
    /// session's later trees get the pool without a new probe.
    #[test]
    fn auto_ga100_on_bare_metal_ga100_keeps_the_pool_in_mode_1_on_the_median() {
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(4, 0);
        env.set_host(false, STORES * 7, true);
        env.set_rounds([5, 60, 6, 5, 70]);
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        let p = env.slot().unwrap();
        let fb = p.fb_base;
        assert!(!p.io.is_null() && p.mode == PtVidmemMode::VidmemVolatile && !p.auto_off);
        assert_eq!(
            env.calls(),
            [
                EnvCall::Ioremap(ENV_BAR1_PHYS + fb),
                EnvCall::ProbeRounds(pt_pool::AUTO_MEDIAN_ROUNDS),
                EnvCall::AutoMedianLog(1, 0, STORES * 6),
                EnvCall::Resolved(1),
            ]
        );
        let diags = rmapi_node::test_trace::take_diags();
        assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 0x201)));
        let d = 1 | (1u64 << 24) | (1u64 << 26);
        assert!(diags.contains(&(PT_DIAG_PROBE, (u64::from(ENV_GPU) << 32) | 6, STORES * 6, STORES * 5, d)));
        assert!(diags.iter().all(|d| !(d.0 == PT_DIAG_PROBE && d.1 & 0xffff == 4)), "no mode-3 line");
        // The session's later trees get the pool without a new probe.
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert_eq!(env.calls().len(), 4);
        unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
        assert_eq!(env.fb_allocs(), 0);
    }

    /// `uvm_pt_vidmem=4` on bare-metal GA100 resolves to 0 when the median round is over 20 ns
    /// per store (the plan's {18,25,26}: 25 ns, though its fastest round, 18 ns, is what mode 3
    /// would take) or the canary fails; the chunk goes back. Exactly 20 ns keeps the pool.
    #[test]
    fn auto_ga100_resolves_0_on_a_slow_median_or_a_failed_canary() {
        use pt_pool::auto_reason::{CANARY, SLOW_STORE};
        for (rounds, canary, reasons, median) in [
            ([18, 25, 26, 25, 18], true, SLOW_STORE, 25),
            ([7, 6, 6, 9, 6], false, CANARY, 6),
            ([5, 21, 6, 21, 21], true, SLOW_STORE, 21),
        ] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(4, 0);
            env.set_host(false, STORES * 5, canary);
            env.set_rounds(rounds);
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off), "{rounds:?}");
            let calls = env.calls();
            assert_eq!(calls[1..3], [EnvCall::ProbeRounds(5), EnvCall::AutoMedianLog(0, reasons, STORES * median)]);
            assert_eq!(calls[3..], [EnvCall::Resolved(0), EnvCall::Iounmap]);
            assert_eq!(env.fb_allocs(), 0, "the chunk goes back");
            let p = env.slot().unwrap();
            assert!(p.io.is_null() && p.auto_off && p.session == ENV_SESSION);
            let diags = rmapi_node::test_trace::take_diags();
            let line = diags.iter().find(|d| d.0 == PT_DIAG_POOL_CREATE).unwrap();
            assert_eq!((line.3, line.4), (0, 0x200 | (u64::from(reasons) << 12)));
            // Later trees of the session: sysmem, quietly, no second probe or chunk.
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
        }
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(4, 0);
        env.set_host(false, STORES * 20, true);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
        assert!(env.calls().contains(&EnvCall::AutoMedianLog(1, 0, STORES * 20)));
    }

    /// `uvm_pt_vidmem=4` on any non-GA100 chip (e.g. GB202 in a VM hiding the hypervisor bit
    /// even when a single round reads under 20 ns) is 0 before any carve: no chunk, no
    /// mapping, no BAR1 store, one decision line per session. With `bar1_store_probe=1` it is
    /// measured all the same and still 0. Under a hypervisor a GA100 is 0 unprobed as well.
    #[test]
    fn auto_ga100_on_gb202_or_a_guest_decides_0_without_a_chunk() {
        use pt_pool::auto_reason::{HYPERVISOR, NOT_GA100, SKIPPED};
        for (family, hypervisor, reasons) in [
            (Some(Family::Gb20x), false, NOT_GA100 | SKIPPED),
            (None, false, NOT_GA100 | SKIPPED),
            (Some(Family::Ga10x), false, NOT_GA100 | SKIPPED),
            (Some(Family::Gb20x), true, HYPERVISOR | NOT_GA100 | SKIPPED),
            (Some(Family::Ga100), true, HYPERVISOR | SKIPPED),
        ] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(4, 0);
            env.set_family(family);
            env.set_host(hypervisor, STORES * 17, true);
            let touched = env.touched_end();
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off), "{family:?}");
            let calls = env.calls();
            assert_eq!(calls, [EnvCall::AutoMedianLog(0, reasons, 0), EnvCall::Resolved(0)], "{family:?}");
            assert_eq!((env.fb_allocs(), env.touched_end()), (0, touched), "nothing was carved");
            let p = env.slot().unwrap();
            assert!(p.io.is_null() && p.auto_off && p.session == ENV_SESSION && p.fb_base == 0);
            let diags = rmapi_node::test_trace::take_diags();
            assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x200 | (u64::from(reasons) << 12))));
            let ga100 = u64::from(family == Some(Family::Ga100));
            let d = (u64::from(reasons) << 8) | (u64::from(hypervisor) << 25) | (ga100 << 26);
            assert!(diags.contains(&(PT_DIAG_PROBE, (u64::from(ENV_GPU) << 32) | 6, 0, 0, d)), "{diags:?}");
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
            assert!(rmapi_node::test_trace::take_diags().is_empty());
        }
        // bar1_store_probe=1 measures a GB202 anyway: carved, probed, still 0, the chunk goes.
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(4, 1);
        env.set_family(Some(Family::Gb20x));
        env.set_host(false, STORES * 17, true);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let calls = env.calls();
        assert!(matches!(calls[..2], [EnvCall::ProbeUc(a), EnvCall::Ioremap(b)] if a == b));
        assert_eq!(
            calls[2..],
            [
                EnvCall::ProbeWc(true),
                EnvCall::ProbeRounds(5),
                EnvCall::AutoMedianLog(0, NOT_GA100, STORES * 17),
                EnvCall::Resolved(0),
                EnvCall::Iounmap
            ]
        );
        assert_eq!(env.fb_allocs(), 0);
    }

    /// `uvm_pt_vidmem=4` when the session's chunk cannot be had (reason 3, 4 or 5): 0 with
    /// `NO_PROBE`, logged once and remembered for the session, as with `3`.
    #[test]
    fn auto_ga100_without_a_chunk_decides_0_once_per_session() {
        use pt_pool::auto_reason::NO_PROBE;
        let mb = 1u64 << 20;
        for reason in [3u64, 4, 5] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(4, 0);
            env.set_host(false, STORES * 5, true);
            match reason {
                3 => assert!(unsafe { rmapi_node::test_fb_seed(ENV_GPU, 0, 8 * mb - 1) }),
                4 => env.set_bar1_size(mb),
                _ => env.set_map_ok(false),
            }
            rmapi_node::test_trace::clear_diags();
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off), "reason {reason}");
            let calls = env.calls();
            assert!(calls.ends_with(&[EnvCall::AutoMedianLog(0, NO_PROBE, 0), EnvCall::Resolved(0)]), "{calls:?}");
            assert!(!calls.contains(&EnvCall::ProbeRounds(5)) && !calls.contains(&EnvCall::ProbeLight));
            assert_eq!(env.fb_allocs(), 0);
            let p = env.slot().expect("slot");
            assert!(p.io.is_null() && p.auto_off);
            let diags = rmapi_node::test_trace::take_diags();
            assert!(diags.contains(&(PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), 0, 0, 0x8000_0000 | reason)));
            assert_eq!(diags.iter().filter(|d| d.0 == PT_DIAG_PROBE).count(), 1);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert_eq!(env.calls().len(), calls.len());
        }
    }

    /// `uvm_pt_vidmem=4` resolved to 0 on GA100 with `fb_carve_top_down=1` keeps the chunk as
    /// the placebo (0x10 | 0x200 | reasons << 12), like `3` does.
    #[test]
    fn auto_ga100_resolved_to_0_with_the_carve_control_keeps_the_placebo() {
        use pt_pool::auto_reason::SLOW_STORE;
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(4, 0);
        env.set_carve(true);
        env.set_host(false, STORES * 30, true);
        rmapi_node::test_trace::clear_diags();
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let p = env.slot().unwrap();
        assert!(!p.io.is_null() && p.mode == PtVidmemMode::Off && !p.auto_off);
        let fb = p.fb_base;
        assert_eq!(fb, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES);
        let diags = rmapi_node::test_trace::take_diags();
        let line = diags.iter().find(|d| d.0 == PT_DIAG_POOL_CREATE).unwrap();
        assert_eq!(*line, (PT_DIAG_POOL_CREATE, u64::from(ENV_GPU), fb, pt_pool::PT_POOL_BYTES, 0x10 | 0x200 | (u64::from(SLOW_STORE) << 12)));
        unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
        assert_eq!((env.calls().last(), env.fb_allocs()), (Some(&EnvCall::Iounmap), 0));
    }

    /// `fb_carve_top_down` applies only to a GPU with the copy-engine scrubber whose FB region
    /// lies inside BAR1. Elsewhere the kernel chunks stay bottom up (so does the unload walk's
    /// bound), no placebo is made at `uvm_pt_vidmem=0`, the pool chunk of `uvm_pt_vidmem=1` is
    /// carved bottom up, and one line is logged for the load however many chunks were refused.
    #[test]
    fn carve_top_down_is_refused_without_a_ce_scrubber_or_with_fb_outside_bar1() {
        use crate::rmapi_node::{chan_pool_fb_alloc, chan_pool_fb_free};
        let mb = 1u64 << 20;
        let gb202 = (true, Some(Family::Gb20x), CarveScrubber::Pending);
        let ga100_ce_off = (false, Some(Family::Ga100), CarveScrubber::Pending);
        let ga100_down = (true, Some(Family::Ga100), CarveScrubber::Down);
        // NO_CE_SCRUBBER (GB202, whose opt-in scrubber the rule does not cover, or GA100 with
        // vram_scrub_ce=0), SCRUBBER_DOWN, OUTSIDE_BAR1.
        for (ce, bar1, why) in [
            (gb202, ENV_BAR1_SIZE, 1u32),
            (ga100_ce_off, ENV_BAR1_SIZE, 1),
            (ga100_down, ENV_BAR1_SIZE, 3),
            (ENV_CARVE_SCRUBBER, 2u64 << 30, 2),
        ] {
            let _g = RealPtGuard::start();
            let env = FakeGpuEnv::start(0, 0);
            env.set_carve(true);
            env.set_carve_scrubber(ce.0, ce.1, ce.2);
            env.set_bar1_size(bar1);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
            assert!(env.slot().is_none(), "no placebo");
            assert_eq!(env.fb_allocs(), 0);
            let slab = unsafe { chan_pool_fb_alloc(ENV_GPU, 2 * mb, 2 * mb) }.unwrap();
            assert_eq!(slab, 2 * mb, "the slab chunk stays bottom up");
            let chunk = unsafe { chan_pool_fb_alloc(ENV_GPU, 64 * mb, 2 * mb) }.unwrap();
            assert_eq!(chunk, 4 * mb);
            assert_eq!(env.touched_end(), chunk + 64 * mb, "the unload walk stays at the bottom");
            assert!(unsafe { chan_pool_fb_free(ENV_GPU, chunk) });
            assert!(unsafe { chan_pool_fb_free(ENV_GPU, slab) });
            assert_eq!(env.calls(), [EnvCall::CarveRefused(why)], "one line per load");
            drop(env);
            let env = FakeGpuEnv::start(1, 0);
            env.set_carve(true);
            env.set_carve_scrubber(ce.0, ce.1, ce.2);
            env.set_bar1_size(bar1);
            assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
            assert_eq!(env.slot().unwrap().fb_base, 2 * mb, "the pool chunk stays bottom up");
            assert!(env.calls().contains(&EnvCall::CarveRefused(why)));
        }
        // The same fake GPU with the scrubber and all of FB inside BAR1 carves top down.
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(0, 0);
        env.set_carve(true);
        env.set_bar1_size(ENV_REGION_TOP);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!(env.slot().expect("placebo").fb_base, ENV_REGION_TOP - pt_pool::PT_POOL_BYTES);
        assert!(!env.calls().iter().any(|c| matches!(c, EnvCall::CarveRefused(_))));
        unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
    }

    /// The `fb_carve_top_down` rule as a function of its inputs alone: GA100 GSP-RM with
    /// `vram_scrub_ce` (no other chip, GB202 included, and no unknown session), a scrubber that
    /// is not down, and an FB region inside BAR1.
    #[test]
    fn fb_carve_refusal_needs_ga100_with_vram_scrub_ce_a_live_scrubber_and_fb_inside_bar1() {
        use crate::rmapi_node::carve_refusal::{NO_CE_SCRUBBER, OUTSIDE_BAR1, SCRUBBER_DOWN};
        use CarveScrubber::{Down, Pending, Ready};
        let (end, bar1) = (ENV_REGION_TOP, ENV_BAR1_SIZE);
        let not_ga100 = [
            None,
            Some(Family::Null),
            Some(Family::Tu10x),
            Some(Family::Ga10x),
            Some(Family::Ad10x),
            Some(Family::Gh100),
            Some(Family::Gb10x),
            Some(Family::Gb20x),
            Some(Family::Gb20y),
        ];
        for state in [Pending, Ready, Down] {
            for ce in [false, true] {
                for family in not_ga100 {
                    for (e, b) in [(end, bar1), (0, 0), (bar1 + 1, bar1)] {
                        assert_eq!(
                            fb_carve_refusal(ce, family, state, e, b),
                            Some(NO_CE_SCRUBBER),
                            "family {} ce {ce} {state:?}",
                            family.map_or(-1, |f| f as i32)
                        );
                    }
                }
            }
            // GA100 with vram_scrub_ce=0 runs no scrubber either.
            assert_eq!(fb_carve_refusal(false, Some(Family::Ga100), state, end, bar1), Some(NO_CE_SCRUBBER));
        }
        let ga100 = Some(Family::Ga100);
        // A scrubber that failed, lost its lanes or was retired: no more top-down chunks.
        assert_eq!(fb_carve_refusal(true, ga100, Down, end, bar1), Some(SCRUBBER_DOWN));
        assert_eq!(fb_carve_refusal(true, ga100, Down, 0, 0), Some(SCRUBBER_DOWN));
        // What ce_scrub::settled says, as the rule reads it.
        assert_eq!(CarveScrubber::from_settled(None), Pending, "init_gpu has not settled it");
        assert_eq!(CarveScrubber::from_settled(Some(true)), Ready);
        assert_eq!(CarveScrubber::from_settled(Some(false)), Down);
        // Not settled yet (init_gpu carving its own chunks) or ready: inside BAR1 only.
        for state in [Pending, Ready] {
            assert_eq!(fb_carve_refusal(true, ga100, state, end, bar1), None, "{state:?}");
            assert_eq!(fb_carve_refusal(true, ga100, state, bar1, bar1), None, "ends at BAR1's end");
            assert_eq!(fb_carve_refusal(true, ga100, state, bar1 + 1, bar1), Some(OUTSIDE_BAR1));
            assert_eq!(fb_carve_refusal(true, ga100, state, end, 0), Some(OUTSIDE_BAR1), "BAR1 unknown");
            assert_eq!(fb_carve_refusal(true, ga100, state, 0, bar1), Some(OUTSIDE_BAR1), "no FB region");
        }
    }

    /// The carve follows the scrubber through a session: chunks go top down while
    /// `ce_scrub::init_gpu` has not settled it (its own lane buffers and self-test chunks), and
    /// once it is down later chunks go bottom up, no placebo is made, and SCRUBBER_DOWN logs one
    /// line. Each refusal reason logs its own first line in a load, once.
    #[test]
    fn carve_top_down_stops_once_the_ce_scrubber_is_down_and_each_reason_logs_once() {
        use crate::rmapi_node::{chan_pool_fb_alloc, chan_pool_fb_free};
        let mb = 1u64 << 20;
        let _g = RealPtGuard::start();
        let env = FakeGpuEnv::start(0, 0);
        env.set_carve(true);
        // init_gpu running: the scrubber's lane buffer goes top down, and so does the walk bound.
        env.set_carve_scrubber(true, Some(Family::Ga100), CarveScrubber::Pending);
        let lane_buf = unsafe { chan_pool_fb_alloc(ENV_GPU, 2 * mb, 2 * mb) }.unwrap();
        assert_eq!(lane_buf, ENV_REGION_TOP - 2 * mb);
        assert_eq!(env.touched_end(), ENV_REGION_TOP);
        // Its self-test failed: the first VA space gets no placebo, later chunks go bottom up.
        env.set_carve_scrubber(true, Some(Family::Ga100), CarveScrubber::Down);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert!(env.slot().is_none(), "no placebo");
        let slab = unsafe { chan_pool_fb_alloc(ENV_GPU, 2 * mb, 2 * mb) }.unwrap();
        assert_eq!(slab, 2 * mb, "bottom up once the scrubber is down");
        assert_eq!(env.calls(), [EnvCall::CarveRefused(3)], "one line for the reason");
        // Another reason later in the load logs its own line once; SCRUBBER_DOWN does not repeat.
        env.set_carve_scrubber(true, Some(Family::Gb20x), CarveScrubber::Pending);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        env.set_carve_scrubber(true, Some(Family::Ga100), CarveScrubber::Down);
        let chunk = unsafe { chan_pool_fb_alloc(ENV_GPU, 64 * mb, 2 * mb) }.unwrap();
        assert_eq!(chunk, 4 * mb);
        assert_eq!(env.calls(), [EnvCall::CarveRefused(3), EnvCall::CarveRefused(1)]);
        // A ready scrubber carves top down again (a later session that built one).
        env.set_carve_scrubber(true, Some(Family::Ga100), CarveScrubber::Ready);
        assert_eq!(unsafe { pt_pool_ensure(ENV_GPU) }, (0, PtVidmemMode::Off));
        let p = env.slot().expect("placebo");
        assert_eq!(p.fb_base, ENV_REGION_TOP - 2 * mb - pt_pool::PT_POOL_BYTES);
        unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
        for c in [chunk, slab, lane_buf] {
            assert!(unsafe { chan_pool_fb_free(ENV_GPU, c) });
        }
        let refusals: std::vec::Vec<_> =
            env.calls().into_iter().filter(|c| matches!(c, EnvCall::CarveRefused(_))).collect();
        assert_eq!(refusals, [EnvCall::CarveRefused(3), EnvCall::CarveRefused(1)]);
    }

    /// The C module retires pools at GSP teardown only where `pt_pool::pool_possible` holds
    /// (`nv_rs_uvm_pt_pool_shutdown` returns early elsewhere; kernel-open/nvidia/uvm_pt_mode.h,
    /// held against the same rule by tests/uvm-pt-mode). Pool creation must never leave a chunk
    /// where it does not hold, and does make one (a pool or the placebo) where it holds.
    #[test]
    fn pool_creation_happens_only_where_the_c_teardown_gate_retires_it() {
        for raw in [0u32, 1, 2, pt_pool::PT_VIDMEM_AUTO, pt_pool::PT_VIDMEM_AUTO_GA100, 5, 9, u32::MAX] {
            for carve in [false, true] {
                let _g = RealPtGuard::start();
                let env = FakeGpuEnv::start(raw, 0);
                env.set_carve(carve);
                // Bare metal with fast stores: auto keeps its chunk too.
                env.set_host(false, STORES * 7, true);
                let _ = unsafe { pt_pool_ensure(ENV_GPU) };
                let live = env.slot().is_some_and(|p| !p.io.is_null());
                assert_eq!(live, pt_pool::pool_possible(raw, carve), "raw {raw} carve {carve}");
                assert_eq!(env.fb_allocs(), usize::from(live));
                if live {
                    unsafe { nv_rs_uvm_pt_pool_shutdown_locked(ENV_GPU) };
                    assert_eq!(env.fb_allocs(), 0, "raw {raw} carve {carve}: retired");
                }
            }
        }
    }

    /// Channel resource mapping validation: on a GSP GPU (a Turing+ tree, or a GPU with a GSP
    /// session) a descriptor not recorded for the VA space's GPU is refused with INVALID_STATE
    /// and warn code 11 (gpu, descriptor, size), and no PTE is written, also when another GPU
    /// recorded the same value. A recorded descriptor maps with its own aperture, and a GPU
    /// without GSP-RM (GV100) maps its raw descriptor as VRAM as before, ignoring another GPU's
    /// record of the same value. A GSP-tagged descriptor (bit 62 sysmem, bit 63 synthetic) is
    /// never a GV100 FB offset, so a GV100 tree refuses it, and a tree of no GPU
    /// (gpu_id 0) refuses whatever has a GSP session (table test).
    #[test]
    fn an_unrecorded_descriptor_is_never_mapped_as_vram_on_a_gsp_gpu() {
        use rmapi_node::{GSP_CTX_DESC_SYNTHETIC, GSP_CTX_DESC_SYSMEM, GSP_CTX_DESC_TAGS};
        const GPU: u32 = 0x5d20;
        const OTHER_GPU: u32 = 0x5d21;
        const VA: u64 = 0x2_0560_0000;
        const DESC: u64 = 0x7_6543_2000;
        const SIZE: u64 = 0x2000;
        // Expected outcome: None = refused, Some(true) = mapped as VRAM, Some(false) = as sysmem.
        struct Case {
            what: &'static str,
            gpu: u32,
            turing_plus: bool,
            session: bool,
            desc: u64,
            record: Option<(u32, bool)>,
            expect: Option<bool>,
        }
        let cases = [
            Case {
                what: "GSP tree, unrecorded",
                gpu: GPU,
                turing_plus: true,
                session: false,
                desc: DESC,
                record: None,
                expect: None,
            },
            Case {
                what: "GSP tree, another GPU's VRAM record",
                gpu: GPU,
                turing_plus: true,
                session: false,
                desc: DESC,
                record: Some((OTHER_GPU, true)),
                expect: None,
            },
            Case {
                what: "GSP session only, unrecorded",
                gpu: GPU,
                turing_plus: false,
                session: true,
                desc: DESC,
                record: None,
                expect: None,
            },
            Case {
                what: "GSP tree, own sysmem record",
                gpu: GPU,
                turing_plus: true,
                session: false,
                desc: DESC | GSP_CTX_DESC_SYSMEM,
                record: Some((GPU, false)),
                expect: Some(false),
            },
            Case {
                what: "GSP tree, own VRAM record",
                gpu: GPU,
                turing_plus: true,
                session: false,
                desc: DESC,
                record: Some((GPU, true)),
                expect: Some(true),
            },
            Case {
                what: "GV100, raw VRAM descriptor",
                gpu: GPU,
                turing_plus: false,
                session: false,
                desc: DESC,
                record: None,
                expect: Some(true),
            },
            Case {
                what: "GV100, another GPU's untagged record",
                gpu: GPU,
                turing_plus: false,
                session: false,
                desc: DESC,
                record: Some((OTHER_GPU, true)),
                expect: Some(true),
            },
            Case {
                what: "GV100, another GPU's sysmem record",
                gpu: GPU,
                turing_plus: false,
                session: false,
                desc: DESC | GSP_CTX_DESC_SYSMEM,
                record: Some((OTHER_GPU, false)),
                expect: None,
            },
            Case {
                what: "GV100, a synthetic GSP descriptor",
                gpu: GPU,
                turing_plus: false,
                session: false,
                desc: GSP_CTX_DESC_SYNTHETIC | (1 << 32) | 0x5c00_5d20,
                record: None,
                expect: None,
            },
            Case {
                what: "tree of no GPU, GSP session elsewhere",
                gpu: 0,
                turing_plus: false,
                session: true,
                desc: DESC,
                record: None,
                expect: None,
            },
            Case {
                what: "tree of no GPU, no session",
                gpu: 0,
                turing_plus: false,
                session: false,
                desc: DESC,
                record: None,
                expect: None,
            },
        ];
        for c in &cases {
            let resource = ChannelResource {
                id: 0,
                descriptor: c.desc,
                alignment: PAGE_4K,
                size: SIZE,
                page_size: PAGE_4K,
            };
            let (mut t, _g) = make_real_v2_tree();
            t.gpu_id = c.gpu;
            t.is_turing_plus = c.turing_plus;
            t.owner = current_owner();
            let token = t.token;
            unsafe {
                rmapi_node::test_clear_ctx_bufs();
                if let Some((gpu, is_video)) = c.record {
                    assert!(rmapi_node::test_record_ctx_buf(
                        gpu,
                        0xc1d0_5d20,
                        0x5c00_5d20,
                        0,
                        c.desc,
                        c.desc & !GSP_CTX_DESC_TAGS,
                        SIZE,
                        is_video
                    ));
                }
            }
            if c.session {
                crate::gsp_bringup::test_activate_dummy_session(GPU);
            }
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let pos = trees.push(t).expect("register tree");
            let _ = rmapi_node::test_trace::take_warns();
            let st = KernelUvmBackend.map_channel_resource(token, &resource, VA).unwrap();
            if c.session {
                crate::gsp_bringup::test_deactivate_dummy_session(GPU);
            }
            let warns = rmapi_node::test_trace::take_warns();
            let tree = &trees.as_slice()[pos];
            match c.expect {
                None => {
                    assert_eq!(st, status::INVALID_STATE, "{}", c.what);
                    assert!(!tree.has_live_ptes_or_ext_maps(), "{}: a PTE was written", c.what);
                    // 11: UVM_CHANNEL_RESOURCE_UNRECORDED (rmapi_node.rs warn_code).
                    assert_eq!(warns, [(11, u64::from(c.gpu), c.desc, SIZE)], "{}", c.what);
                }
                Some(video) => {
                    assert_eq!(st, status::OK, "{}", c.what);
                    assert!(warns.is_empty(), "{}: {warns:x?}", c.what);
                    let pt4 = walk_v2(tree, VA)[3].expect("4K table");
                    let ip = mmu_v2::va_indices_4k(VA).4;
                    let pte = tree.pages.as_slice()[pt4].read64(u32::from(ip) * 8);
                    assert_ne!(pte & mmu_v2::PTE_VALID_TRUE, 0, "{}", c.what);
                    let aperture = pte & (3 << 1);
                    if video {
                        assert_eq!(aperture, mmu_v2::PTE_APERTURE_VIDEO_MEMORY, "{}: {pte:#x}", c.what);
                    } else {
                        assert_ne!(aperture, mmu_v2::PTE_APERTURE_VIDEO_MEMORY, "{}: {pte:#x}", c.what);
                        assert_ne!(aperture, mmu_v2::PTE_APERTURE_PEER_MEMORY, "{}: {pte:#x}", c.what);
                    }
                }
            }
            let parked = core::mem::replace(&mut trees.as_mut_slice()[pos], SysmemPageTree::new());
            core::mem::forget(parked);
            unsafe { rmapi_node::test_clear_ctx_bufs() };
        }
    }

    /// GPU VA space isolation: a GPU VA space and the channels registered
    /// in it stay on one GPU, and a retain the context-buffer table cannot hold registers
    /// nothing. GSP GPUs A (minor 0) and X (minor 1), each with a VA space object, and a GR
    /// channel on each whose TSG has client-managed buffers.
    /// - A GPU VA space for UVM GPU A over X's VA space object (review probe P2) is refused
    ///   with OTHER_DEVICE_FOUND before any tree exists; a UVM GPU id that names no GPU is
    ///   refused with INVALID_DEVICE; A over A's object gets A's tree.
    /// - X's channel registered against A's tree is refused with OTHER_DEVICE_FOUND before
    ///   anything is retained or recorded; an unknown channel gets INVALID_CHANNEL; A's channel
    ///   retains its ten buffers, recorded under its TSG.
    /// - With GSP_CTX_BUFS full, a channel of another TSG on A gets NO_MEMORY back from
    ///   retain_channel_into (so UVM_REGISTER_CHANNEL fails before any range, map or bind),
    ///   with no token, no resources and no record.
    #[test]
    fn a_gpu_va_space_and_its_channels_stay_on_one_gpu() {
        const A: u32 = 0x5e20;
        const X: u32 = 0x5e21;
        const DEV_A: u32 = 0x5e00_0080;
        const VAS_A: u32 = 0x5e00_90f1;
        const DEV_X: u32 = 0x5e01_0080;
        const VAS_X: u32 = 0x5e01_90f1;
        const CH_A: u32 = 0x5c00_5e01;
        const TSG_A: u32 = 0xa06c_5e01;
        const CH_A2: u32 = 0x5c00_5e02;
        const TSG_A2: u32 = 0xa06c_5e02;
        const CH_X: u32 = 0x5c00_5e11;
        const TSG_X: u32 = 0xa06c_5e11;
        let _g = RealPtGuard::start();
        unsafe {
            let (_node, prev, client) = rmapi_node::test_uvm_node_setup(&[A, X], 0x5d31);
            rmapi_node::test_clear_ctx_bufs();
            rmapi_node::test_route_vaspace(client, DEV_A, VAS_A, A);
            rmapi_node::test_route_vaspace(client, DEV_X, VAS_X, X);
            let bufs = |base: u64| [base, base + 0x10_0000, base + 0x20_0000];
            rmapi_node::test_route_gr_channel(client, CH_A, TSG_A, A, bufs(0x100_0000));
            rmapi_node::test_route_gr_channel(client, CH_A2, TSG_A2, A, bufs(0x400_0000));
            rmapi_node::test_route_gr_channel(client, CH_X, TSG_X, X, bufs(0x100_0000));
            let rm = |object: u32| RmUserObject { control_fd: 77, client, object };
            let token = |vas: u32| (u64::from(client) << 32) | u64::from(vas);

            // GPU VA spaces.
            assert_eq!(
                KernelUvmBackend.create_gpu_va_space(0, &rm(VAS_X)).unwrap(),
                Err(status::OTHER_DEVICE_FOUND)
            );
            assert!(find_tree(token(VAS_X)).is_none());
            assert_eq!(
                KernelUvmBackend.create_gpu_va_space(2, &rm(VAS_A)).unwrap(),
                Err(status::INVALID_DEVICE)
            );
            assert!(find_tree(token(VAS_A)).is_none());
            let tok_a = KernelUvmBackend.create_gpu_va_space(0, &rm(VAS_A)).unwrap().unwrap();
            assert_eq!(tok_a, token(VAS_A));
            assert_eq!(find_tree(tok_a).map(|t| t.gpu_id), Some(A));
            let tok_x = KernelUvmBackend.create_gpu_va_space(1, &rm(VAS_X)).unwrap().unwrap();
            assert_eq!(find_tree(tok_x).map(|t| t.gpu_id), Some(X));

            // Channels.
            let empty = ChannelInfo {
                token: 0,
                runlist_id: 0,
                tsg: None,
                resources: [ChannelResource::default(); 16],
                resource_count: 0,
            };
            let mut info = empty;
            assert_eq!(
                KernelUvmBackend.retain_channel_into(tok_a, &rm(CH_X), &mut info).unwrap(),
                status::OTHER_DEVICE_FOUND
            );
            assert_eq!(info, empty);
            assert_eq!(rmapi_node::test_ctx_buf_records(client), 0);
            assert_eq!(
                KernelUvmBackend.retain_channel_into(tok_a, &rm(0x5c00_5eff), &mut info).unwrap(),
                status::INVALID_CHANNEL
            );
            assert_eq!(
                KernelUvmBackend.retain_channel_into(tok_x, &rm(CH_A), &mut info).unwrap(),
                status::OTHER_DEVICE_FOUND
            );
            assert_eq!((info, rmapi_node::test_ctx_buf_records(client)), (empty, 0));
            assert_eq!(KernelUvmBackend.retain_channel_into(tok_a, &rm(CH_A), &mut info).unwrap(), status::OK);
            assert_eq!(
                (info.token, info.runlist_id, info.tsg, info.resource_count),
                ((u64::from(client) << 32) | u64::from(CH_A), 0x0b, Some(TSG_A), 10)
            );
            assert_eq!(rmapi_node::test_ctx_buf_records(client), 10);
            let mut info_x = empty;
            assert_eq!(KernelUvmBackend.retain_channel_into(tok_x, &rm(CH_X), &mut info_x).unwrap(), status::OK);
            assert_eq!(info_x.resource_count, 10);
            assert_eq!(rmapi_node::test_ctx_buf_records(client), 20);

            // A retain the table cannot hold.
            rmapi_node::test_fill_ctx_bufs(9);
            let _ = rmapi_node::test_trace::take_warns();
            let mut info2 = empty;
            assert_eq!(
                KernelUvmBackend.retain_channel_into(tok_a, &rm(CH_A2), &mut info2).unwrap(),
                status::NO_MEMORY
            );
            assert_eq!((info2.token, info2.resource_count, info2.tsg), (0, 0, None));
            assert_eq!(rmapi_node::test_ctx_buf_records(client), 20);
            // 10: GSP_CTX_BUF_TABLE_FULL (rmapi_node.rs warn_code).
            assert_eq!(
                rmapi_node::test_trace::take_warns(),
                [(10, u64::from(A), u64::from(client), u64::from(CH_A2))]
            );

            for tok in [tok_a, tok_x] {
                if let Some(t) = find_tree_mut(tok) {
                    t.destroy();
                }
            }
            rmapi_node::test_uvm_node_teardown(&[A, X], prev);
        }
    }

    /// `nv_rs_uvm_open` (`uvm_node.c`) refuses a file whose state is above 4 MiB. The VA space
    /// holds `MAX_RANGES` slots per table, the range group range table among them.
    #[test]
    fn uvm_file_state_fits_the_open_limit() {
        let size = nv_rs_uvm_file_size();
        assert!(size <= 4 * 1024 * 1024, "UvmFile is {size} bytes");
    }

    // ---- Plan 2.3 (uvm_pt_ce_write) end-to-end kernel host tests ----

    #[test]
    fn ce_pt_disabled_by_default_zero_doorbells() {
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, core::sync::atomic::Ordering::SeqCst);
        crate::ce_pt::test_hooks::reset_stats();

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9001, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = true;

        let mut stats = SysmemMapStats::default();
        let st = tree.map_sysmem_windows(
            0x2000_0000,
            4 * PAGE_2M,
            Protection::ReadWriteAtomic,
            false,
            mmu_v3::PTE_KIND_GENERIC_MEMORY,
            false,
            false,
            |first, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x1_0000_0000 + (first + i as u64) * PAGE_4K;
                }
                true
            },
            &mut stats,
        );
        assert_eq!(st, status::OK);
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 0);
        assert_eq!(stats.ptes_4k, 4 * 512);
        tree.destroy();
        drop(pool);
    }

    #[test]
    fn ce_pt_threshold_boundary_63_bar1_vs_64_ce() {
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
            FAKE_POOL_GPU,
            FAKE_POOL_SESSION,
            CePtChipProfile::gb202(),
            FAKE_POOL_FB_BASE,
            pool.buf,
            pt_pool::PT_POOL_BYTES,
        );

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9002, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = true;

        // 63 PTEs (< 64 threshold): MUST stay on CPU BAR1 (0 CE doorbells)
        let mut ptes63 = [0u64; 63];
        for (i, p) in ptes63.iter_mut().enumerate() {
            *p = tree.encode_pte_4k(
                0x1_1000_0000 + (i as u64) * PAGE_4K,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
            );
        }
        assert!(tree.write_pte_4k_batch(0x4000_0000, &ptes63));
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 0);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 0);

        // 64 PTEs (== 64 threshold) in a brand-new 2 MiB slot: MUST use CE DMA (1 doorbell, 1 copy)
        let mut ptes64 = [0u64; 64];
        for (i, p) in ptes64.iter_mut().enumerate() {
            *p = tree.encode_pte_4k(
                0x1_2000_0000 + (i as u64) * PAGE_4K,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
            );
        }
        assert!(tree.write_pte_4k_batch(0x4020_0000 + 16 * PAGE_4K, &ptes64));
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 1);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 1);

        // Verify bit-exact VRAM page contents: slots [0..16] zero, [16..80] ptes64, [80..512] zero
        let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x4020_0000);
        let p3 = tree.find_pde3(i4).unwrap();
        let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
        let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
        let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
        let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
        let pt_page = &tree.pages.as_slice()[pt];
        assert!(pt_page.is_video.get());
        for s in 0..512usize {
            let got = pt_page.read64((s as u32) * 8);
            let want = if s >= 16 && s < 80 { ptes64[s - 16] } else { 0 };
            assert_eq!(got, want, "slot {s} mismatch");
        }

        tree.destroy();
    }

    #[test]
    fn ce_pt_64mib_sysmem_map_single_doorbell_and_bulk_unmap_gb202_mmu_v3() {
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
            FAKE_POOL_GPU,
            FAKE_POOL_SESSION,
            CePtChipProfile::gb202(),
            FAKE_POOL_FB_BASE,
            pool.buf,
            pt_pool::PT_POOL_BYTES,
        );

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9003, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = true;

        let base_va = 0x1_0000_0000u64;
        let map_len = 32 * PAGE_2M; // 64 MiB = 32 leaves = 16,384 PTEs
        let writes_before = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
        let mut stats = SysmemMapStats::default();
        let st = tree.map_sysmem_windows(
            base_va,
            map_len,
            Protection::ReadWriteAtomic,
            false,
            mmu_v3::PTE_KIND_GENERIC_MEMORY,
            false,
            false,
            |first, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x2_0000_0000 + (first + i as u64) * PAGE_4K;
                }
                true
            },
            &mut stats,
        );
        assert_eq!(st, status::OK);
        assert_eq!(stats.ptes_4k, 16_384);
        // Entire 64 MiB map (32 leaves = 128 KiB) executed in ONE CE doorbell!
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 1);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 32);
        let (ops, bytes, _ns, fb) = crate::ce_pt::telemetry_snapshot();
        assert_eq!(ops, 32);
        assert_eq!(bytes, 32 * 4096);
        assert_eq!(fb, 0);

        // Verify massive BAR1 store reduction: instead of 32,768 leaf BAR1 stores (16,384 zero +
        // 16,384 PTEs), we only wrote upper directory zeroes/PDEs + 32 PDE0 links!
        let writes_after = unsafe { *ptr::addr_of!(PT_POOL_WRITES) };
        let bar1_stores = writes_after.wrapping_sub(writes_before);
        assert!(bar1_stores < 3000, "too many BAR1 stores ({bar1_stores}); leaf writes leaked to BAR1!");

        // Bit-exact verification of all 32 leaves x 512 PTEs directly in VRAM buffer
        for w in 0..32u64 {
            let va = base_va + w * PAGE_2M;
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(va);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let pt_page = &tree.pages.as_slice()[pt];
            for s in 0..512usize {
                let page_idx = w * 512 + s as u64;
                let want = tree.encode_pte_4k(
                    0x2_0000_0000 + page_idx * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v3::PTE_KIND_GENERIC_MEMORY,
                );
                assert_eq!(pt_page.read64((s as u32) * 8), want, "win {w} slot {s}");
            }
        }

        // Capture leaf VRAM pointers before unmap to verify CE zeroed them before reclamation
        let mut leaf_ptrs = [ptr::null_mut::<c_void>(); 32];
        for w in 0..32usize {
            let va = base_va + (w as u64) * PAGE_2M;
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(va);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            leaf_ptrs[w] = tree.pages.as_slice()[pt].cpu.get();
        }

        // Unmap all 64 MiB: MUST use ONE CE doorbell using the permanent 4 KiB zero page!
        tree.unmap_range(base_va, map_len);
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 2);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 64);
        for (w, &io_ptr) in leaf_ptrs.iter().enumerate() {
            for s in [0u32, 255, 511] {
                assert_eq!(test_pt_io_read64(io_ptr, s * 8), 0, "unmap zero win {w} slot {s}");
            }
        }
        tree.flush_tlb();
        // Root + upper directories remain; all 32 leaf pages + PDE0 reclaimed!
        tree.destroy();
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn ce_pt_ga100_mmu_v2_map_and_bulk_unmap() {
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
            FAKE_POOL_GPU,
            FAKE_POOL_SESSION,
            CePtChipProfile::ga100(),
            FAKE_POOL_FB_BASE,
            pool.buf,
            pt_pool::PT_POOL_BYTES,
        );

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9004, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = false;

        let base_va = 0x8000_0000u64;
        let map_len = 8 * PAGE_2M; // 16 MiB = 8 leaves
        let mut stats = SysmemMapStats::default();
        let st = tree.map_sysmem_windows(
            base_va,
            map_len,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
            false,
            false,
            |first, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x3_0000_0000 + (first + i as u64) * PAGE_4K;
                }
                true
            },
            &mut stats,
        );
        assert_eq!(st, status::OK);
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 1);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 8);
        // M5: verify bit-exact GA100 MMU V2 PTE readback directly from VRAM leaf pages
        for w in 0..8u64 {
            let va = base_va + w * PAGE_2M;
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(va);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let pt_page = &tree.pages.as_slice()[pt];
            for slot in [0usize, 17, 255, 511] {
                let page_idx = w * 512 + slot as u64;
                let want = tree.encode_pte_4k(
                    0x3_0000_0000 + page_idx * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
                );
                assert_eq!(pt_page.read64((slot as u32) * 8), want, "GA100 w={w} slot={slot}");
            }
        }

        // Bulk unmap through mmu_v2::unmap_range_break_before_make -> PageTableOps::zero_entries_4k
        assert_eq!(tree.unmap_range_opts(base_va, map_len, false), mmu_v2::UnmapResult::Ok);
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 2);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 16);
        tree.flush_tlb();
        tree.destroy();
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn ce_pt_staging_chunking_over_256kib_splits_cleanly() {
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
            FAKE_POOL_GPU,
            FAKE_POOL_SESSION,
            CePtChipProfile::gb202(),
            FAKE_POOL_FB_BASE,
            pool.buf,
            pt_pool::PT_POOL_BYTES,
        );

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9005, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = true;

        // 144 MiB = 72 x 4 KiB leaves = 288 KiB > 256 KiB staging -> MUST split into 64 + 8 = 2 doorbells!
        let base_va = 0x2_0000_0000u64;
        let map_len = 72 * PAGE_2M;
        let mut stats = SysmemMapStats::default();
        let st = tree.map_sysmem_windows(
            base_va,
            map_len,
            Protection::ReadWriteAtomic,
            false,
            mmu_v3::PTE_KIND_GENERIC_MEMORY,
            false,
            false,
            |first, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x5_0000_0000 + (first + i as u64) * PAGE_4K;
                }
                true
            },
            &mut stats,
        );
        assert_eq!(st, status::OK);
        assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 2);
        assert_eq!(crate::ce_pt::test_hooks::copy_count(), 72);

        // Verify leaf 0, leaf 63 (last of chunk 1), leaf 64 (first of chunk 2), and leaf 71 (last)
        for w in [0u64, 63, 64, 71] {
            let va = base_va + w * PAGE_2M;
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(va);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let pt_page = &tree.pages.as_slice()[pt];
            for s in [0usize, 255, 511] {
                let page_idx = w * 512 + s as u64;
                let want = tree.encode_pte_4k(
                    0x5_0000_0000 + page_idx * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v3::PTE_KIND_GENERIC_MEMORY,
                );
                assert_eq!(pt_page.read64((s as u32) * 8), want, "chunked win {w} slot {s}");
            }
        }
        tree.destroy();
    }

    #[test]
    fn ce_pt_fallback_on_doorbell_refuse_timeout_and_rc_isolation() {
        use nv_rs_core::gpu::ce_pt_channel::{pt_copy_engine_type, CePtChipProfile};
        let _g = RealPtGuard::start();
        let pool = FakePool::install();

        // 1) Doorbell refusal (SIM_MODE=2) -> seamless BAR1 fallback + fallback telemetry
        {
            let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            crate::ce_pt::test_hooks::set_sim_mode(2);
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9006, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;

            let mut stats = SysmemMapStats::default();
            let st = tree.map_sysmem_windows(
                0x3_0000_0000,
                2 * PAGE_2M,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
                false,
                false,
                |first, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0x6_0000_0000 + (first + i as u64) * PAGE_4K;
                    }
                    true
                },
                &mut stats,
            );
            assert_eq!(st, status::OK);
            assert!(!crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));
            let (_ops, _bytes, _ns, fb) = crate::ce_pt::telemetry_snapshot();
            assert_eq!(fb, 1);
            // Bit-exact verification that fallback wrote every PTE via BAR1 and linked PDE0!
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x3_0000_0000);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let pt_page = &tree.pages.as_slice()[pt];
            let want0 = tree.encode_pte_4k(
                0x6_0000_0000,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
            );
            assert_eq!(pt_page.read64(0), want0);
            tree.destroy();
        }

        // 2) Hardware timeout (SIM_MODE=3) -> bounded timeout fallback to BAR1
        {
            let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::ga100(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            crate::ce_pt::test_hooks::set_sim_mode(3);
            crate::ce_pt::test_hooks::set_timeout_ns(1_000); // 1 us for instant test
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9007, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = false;
            let mut ptes = [0u64; 128];
            for (i, p) in ptes.iter_mut().enumerate() {
                *p = tree.encode_pte_4k(
                    0x7_0000_0000 + (i as u64) * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
                );
            }
            assert!(tree.write_pte_4k_batch(0x4_0000_0000, &ptes));
            assert!(!crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));
            let (_ops, _bytes, _ns, fb) = crate::ce_pt::telemetry_snapshot();
            assert_eq!(fb, 1);
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x4_0000_0000);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            assert_eq!(tree.pages.as_slice()[pt].read64(127 * 8), ptes[127]);
            tree.destroy();
        }

        // 3) Row 5 per-runlist RC isolation (GB202) + instant RC fallback (SIM_MODE=4)
        {
            let _ce = crate::ce_pt::test_hooks::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            // User GR channel on same ChID 7 but DIFFERENT engine_type (GR=1) must NOT match CE PT!
            assert!(!crate::ce_pt::note_rc(FAKE_POOL_GPU, 7, 1, 31));
            assert!(crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));

            // L5: ROBUST_CHANNEL_FAST_PATH_ERROR is NOT a channel kill (matches ce_scrub::note_rc)
            assert!(!crate::ce_pt::note_rc(
                FAKE_POOL_GPU,
                7,
                pt_copy_engine_type(5),
                nv_rs_core::gpu::gsp_cuda_mem_580::ROBUST_CHANNEL_FAST_PATH_ERROR,
            ));
            assert!(crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));

            // Internal CE PT channel RC on COPY5 (engine_type=14) MUST match & suppress user RC delivery
            assert!(crate::ce_pt::note_rc(FAKE_POOL_GPU, 7, pt_copy_engine_type(5), 31));
            assert!(!crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));
        }
    }

    /// H1 + L4 + M5c regression suite:
    /// 1) Confirmed stop+free on doorbell refusal restores USERD GP_PUT, runs STOP_CHANNEL+rm_free,
    ///    writes BAR1 fallback + pt_pool_sync strictly BEFORE linking PDE0 (kills M5c).
    /// 2) Late completion during STOP_CHANNEL re-reads CE semaphore and skips BAR1 fallback cleanly.
    /// 3) Unconfirmed stop/free on new-leaf map fails closed (returns INVALID_STATE, links ZERO PDE0s,
    ///    quarantines VRAM pool pages out of VidPtPool so a second VA space never receives them and
    ///    replaying the stale queued batch cannot corrupt active PTEs).
    /// 4) Unconfirmed stop/free on unmap quarantines the emptied leaf out of VidPtPool across flush_tlb.
    /// 5) Runtime watchdog tolerates GP_GET progress before timing out cleanly once stalled.
    #[test]
    fn ce_pt_h1_fail_closed_late_complete_and_quarantine() {
        use crate::ce_pt::test_hooks::{self as th, OrderEvent};
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;

        let _g = RealPtGuard::start();
        let pool = FakePool::install();

        // 1) Refused doorbell with confirmed STOP_CHANNEL + rm_free -> restores GP_PUT, syncs before PDE0
        {
            let ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_mode(2); // doorbell refused
            th::set_sim_stop_free_ok(true, true);
            th::start_order_trace();

            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9101, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let mut ptes = [0u64; 128];
            for (i, slot) in ptes.iter_mut().enumerate() {
                *slot = tree.encode_pte_4k(
                    0x6_1000_0000 + (i as u64) * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v3::PTE_KIND_GENERIC_MEMORY,
                );
            }
            assert!(tree.write_pte_4k_batch(0x3_1000_0000, &ptes));
            let trace = th::stop_order_trace();

            assert_eq!(ce.userd_gp_put(), 0);
            assert_eq!(th::stop_calls(), 1);
            assert_eq!(th::free_calls(), 1);
            assert!(!crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));

            // M5c: fallback BAR1 writes -> PtPoolSync -> Pde0Write
            let idx_db = trace.iter().position(|e| matches!(e, OrderEvent::Doorbell(_))).unwrap();
            let idx_pde0 = trace.iter().position(|e| matches!(e, OrderEvent::Pde0Write(_))).unwrap();
            let last_bar1_before_pde0 = trace[idx_db..idx_pde0]
                .iter()
                .rposition(|e| matches!(e, OrderEvent::Bar1Write(v) if *v == ptes[127]))
                .map(|r| idx_db + r)
                .expect("fallback BAR1 writes before PDE0");
            let sync_after_fb = trace[idx_db..idx_pde0]
                .iter()
                .rposition(|e| matches!(e, OrderEvent::PtPoolSync))
                .map(|r| idx_db + r)
                .expect("M5c: PtPoolSync must run after BAR1 fallback before PDE0 link");
            assert!(sync_after_fb > last_bar1_before_pde0 && sync_after_fb < idx_pde0);
            tree.destroy();
        }

        // 2) Late completion during STOP_CHANNEL: CE_SEMA reaches ticket -> Done, zero BAR1 fallback
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_mode(3);
            th::set_timeout_ns(1_000);
            th::set_sim_stop_free_ok(true, true);
            th::set_sim_late_complete_on_stop(true);
            th::start_order_trace();

            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9102, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let mut ptes = [0u64; 128];
            for (i, slot) in ptes.iter_mut().enumerate() {
                *slot = tree.encode_pte_4k(
                    0x6_2000_0000 + (i as u64) * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v3::PTE_KIND_GENERIC_MEMORY,
                );
            }
            assert!(tree.write_pte_4k_batch(0x3_2000_0000, &ptes));
            let trace = th::stop_order_trace();
            assert_eq!(th::stop_calls(), 1);
            assert_eq!(th::copy_count(), 1);
            let idx_db = trace.iter().position(|e| matches!(e, OrderEvent::Doorbell(_))).unwrap();
            let idx_pde0 = trace.iter().position(|e| matches!(e, OrderEvent::Pde0Write(_))).unwrap();
            let body_bar1 = trace[idx_db..idx_pde0]
                .iter()
                .filter(|e| matches!(e, OrderEvent::Bar1Write(v) if *v == ptes[0]))
                .count();
            assert_eq!(body_bar1, 0, "late completion must not rewrite PTEs over BAR1");
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x3_2000_0000);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            assert_eq!(tree.pages.as_slice()[pt].read64(0), ptes[0]);
            assert_eq!(tree.pages.as_slice()[pt].read64(127 * 8), ptes[127]);
            tree.destroy();
        }

        // 3) Unconfirmed stop/free on new-leaf map -> fail closed, quarantine pages, safe against replay
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_mode(3);
            th::set_timeout_ns(1_000);
            th::set_sim_stop_free_ok(false, false);

            let in_use_before = pt_pool_in_use(FAKE_POOL_GPU, FAKE_POOL_SESSION);
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9103, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let mut stats = SysmemMapStats::default();
            let st = tree.map_sysmem_windows(
                0x3_3000_0000,
                2 * PAGE_2M,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
                false,
                false,
                |first, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0x6_3000_0000 + (first + i as u64) * PAGE_4K;
                    }
                    true
                },
                &mut stats,
            );
            assert_eq!(st, status::INVALID_STATE, "unconfirmed stop must fail the map");
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x3_3000_0000);
            if let Some(p3) = tree.find_pde3(i4) {
                if let Some(p2) = tree.find_child(p3, i3, PT_LEVEL_PDE2) {
                    if let Some(p1) = tree.find_child(p2, i2, PT_LEVEL_PDE1) {
                        if let Some(p0) = tree.find_child(p1, i1, PT_LEVEL_PDE0) {
                            assert!(tree.find_child(p0, i0, PT_LEVEL_PTE_4K).is_none());
                        }
                    }
                }
            }
            tree.destroy();
            let in_use_after_destroy = pt_pool_in_use(FAKE_POOL_GPU, FAKE_POOL_SESSION);
            assert_eq!(in_use_after_destroy, in_use_before + 2);

            let mut tree2 = SysmemPageTree::new();
            assert!(tree2.init(0x9104, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree2.mmu_v3 = true;
            let mut stats2 = SysmemMapStats::default();
            let st2 = tree2.map_sysmem_windows(
                0x3_3000_0000,
                PAGE_2M,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
                false,
                false,
                |first, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0x8_8000_0000 + (first + i as u64) * PAGE_4K;
                    }
                    true
                },
                &mut stats2,
            );
            assert_eq!(st2, status::OK);
            let want2 = tree2.encode_pte_4k(
                0x8_8000_0000,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
            );
            assert!(unsafe { th::replay_pending_batch_now() });
            let (i4, i3, i2, i1, i0, _) = tree2.va_indices(0x3_3000_0000);
            let p3 = tree2.find_pde3(i4).unwrap();
            let p2 = tree2.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree2.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree2.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt2 = tree2.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            assert_eq!(
                tree2.pages.as_slice()[pt2].read64(0),
                want2,
                "H1: late replay of quarantined batch must never touch another VA space"
            );
            tree2.destroy();
        }

        // 4) Unconfirmed stop/free on existing-leaf unmap -> leaf stays quarantined across flush_tlb
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            let in_use_base = pt_pool_in_use(FAKE_POOL_GPU, FAKE_POOL_SESSION);
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9105, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let mut ptes = [0u64; 512];
            for (i, slot) in ptes.iter_mut().enumerate() {
                *slot = tree.encode_pte_4k(
                    0x6_4000_0000 + (i as u64) * PAGE_4K,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v3::PTE_KIND_GENERIC_MEMORY,
                );
            }
            assert!(tree.write_pte_4k_batch(0x3_4000_0000, &ptes));
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x3_4000_0000);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let quarantined_phys = tree.pages.as_slice()[pt].phys.get();

            th::set_sim_mode(3);
            th::set_timeout_ns(1_000);
            th::set_sim_stop_free_ok(false, false);
            tree.unmap_range(0x3_4000_0000, PAGE_2M);
            tree.flush_tlb();
            tree.destroy();

            assert_eq!(pt_pool_in_use(FAKE_POOL_GPU, FAKE_POOL_SESSION), in_use_base + 1);
            let (next_fb, _) = pt_pool_alloc_unzeroed(FAKE_POOL_GPU, FAKE_POOL_SESSION).unwrap();
            assert_ne!(next_fb, quarantined_phys);
            pt_pool_free(FAKE_POOL_GPU, FAKE_POOL_SESSION, next_fb);
        }

        // 5) Runtime watchdog tolerates GP_GET progress before declaring timeout once stalled
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_mode(3);
            th::set_timeout_ns(5_000);
            th::set_sim_progress_polls(3);
            th::set_sim_stop_free_ok(true, true);
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9106, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let ptes = [0x9001u64; 64];
            assert!(tree.write_pte_4k_batch(0x3_5000_0000, &ptes));
            assert_eq!(th::stop_calls(), 1);
            assert_eq!(th::free_calls(), 1);
            tree.destroy();
        }
    }

    /// M2: stepped simulated CE completes AFTER poll 3 (releasing HOST_SEMA at poll 1 BEFORE
    /// copying, verifying staging snapshot immutability on poll 3, then executing copy and
    /// releasing CE_SEMA). Asserts exact monotonic order:
    /// Doorbell -> HostSema -> CopyDone -> CeSema -> CeSemaObserved -> Pde0Write -> PtPoolSync -> FlushTlb.
    /// Kills mutations M1b, M2a, M2b.
    #[test]
    fn ce_pt_m2_strict_ordering_and_staging_immutability() {
        use crate::ce_pt::test_hooks::{self as th, OrderEvent};
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;

        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        let _ce = th::FakeCePtGuard::install(
            FAKE_POOL_GPU,
            FAKE_POOL_SESSION,
            CePtChipProfile::gb202(),
            FAKE_POOL_FB_BASE,
            pool.buf,
            pt_pool::PT_POOL_BYTES,
        );

        let mut tree = SysmemPageTree::new();
        assert!(tree.init(0x9201, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
        tree.mmu_v3 = true;

        th::start_order_trace();
        let mut ptes = [0u64; 512];
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = tree.encode_pte_4k(
                0x2_5000_0000 + (i as u64) * PAGE_4K,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v3::PTE_KIND_GENERIC_MEMORY,
            );
        }
        assert!(tree.write_pte_4k_batch(0x1_8000_0000, &ptes));
        tree.flush_tlb();
        let trace = th::stop_order_trace();

        let pos = |pred: fn(&OrderEvent) -> bool, name: &str| -> usize {
            trace.iter().position(pred).unwrap_or_else(|| panic!("missing {name} in {trace:?}"))
        };
        let i_db = pos(|e| matches!(e, OrderEvent::Doorbell(1)), "Doorbell(1)");
        let i_host = pos(|e| matches!(e, OrderEvent::HostSema(1)), "HostSema(1)");
        let i_copy = pos(|e| matches!(e, OrderEvent::CopyDone(1)), "CopyDone(1)");
        let i_ce = pos(|e| matches!(e, OrderEvent::CeSema(1)), "CeSema(1)");
        let i_obs = pos(|e| matches!(e, OrderEvent::CeSemaObserved(1)), "CeSemaObserved(1)");
        let i_pde0 = pos(|e| matches!(e, OrderEvent::Pde0Write(_)), "Pde0Write");
        let i_tlb = pos(|e| matches!(e, OrderEvent::FlushTlb(..)), "FlushTlb");
        let i_sync_after_pde0 = trace[i_pde0..i_tlb]
            .iter()
            .position(|e| matches!(e, OrderEvent::PtPoolSync))
            .map(|r| i_pde0 + r)
            .expect("M2a: PtPoolSync must precede FlushTlb");

        assert!(i_db < i_host, "Doorbell before HostSema");
        assert!(i_host < i_copy, "HostSema before CopyDone (kills M1b)");
        assert!(i_copy < i_ce, "CopyDone before CeSema");
        assert!(i_ce < i_obs, "CeSema before CeSemaObserved (kills M1b)");
        assert!(i_obs < i_pde0, "CeSemaObserved before Pde0Write (kills M2b)");
        assert!(i_pde0 < i_sync_after_pde0, "Pde0Write before sync_pt_writes");
        assert!(i_sync_after_pde0 < i_tlb, "sync_pt_writes before FlushTlb (kills M2a)");

        let (i4, i3, i2, i1, i0, _) = tree.va_indices(0x1_8000_0000);
        let p3 = tree.find_pde3(i4).unwrap();
        let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
        let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
        let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
        let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
        assert_eq!(tree.pages.as_slice()[pt].read64(0), ptes[0]);
        assert_eq!(tree.pages.as_slice()[pt].read64(511 * 8), ptes[511]);
        tree.destroy();
    }

    /// M3: pins default-off (`uvm_pt_ce_write=N`) identity at `pt_pool_ensure` (zero slot claimed,
    /// zero `pt_pool_alloc_unzeroed`, zero `forward_escape`, zero CE PT diag `0x00a8..=0x00aa`,
    /// zero doorbells, `staging_buffer == None`), plus a positive twin at `PARAM_ENABLED=true`.
    /// Kills mutation M9a.
    #[test]
    fn ce_pt_m3_default_off_pool_creation_and_positive_twin() {
        use core::sync::atomic::{AtomicU64, Ordering};
        static ESCAPES: AtomicU64 = AtomicU64::new(0);
        fn count_escape(
            _gpu_id: u32,
            _escape: u32,
            _top: &mut [u8],
            _params: &mut [u8],
        ) -> Option<nv_rs_abi::NvStatus> {
            ESCAPES.fetch_add(1, Ordering::SeqCst);
            Some(status::NOT_SUPPORTED)
        }

        // Negative arm: default PARAM_ENABLED=false
        {
            let _g = RealPtGuard::start();
            let _env = FakeGpuEnv::start(1, 0);
            crate::ce_pt::test_hooks::clear_all_for_test(ENV_GPU);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
            crate::ce_pt::test_hooks::reset_stats();
            TEST_PT_POOL_UNZEROED_ALLOCS.store(0, Ordering::SeqCst);
            ESCAPES.store(0, Ordering::SeqCst);
            crate::gsp_bringup::test_set_forward_escape_hook(Some(count_escape));
            rmapi_node::test_trace::clear_diags();

            let got = unsafe { pt_pool_ensure(ENV_GPU) };
            crate::gsp_bringup::test_set_forward_escape_hook(None);
            assert_eq!(got, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
            assert_eq!(TEST_PT_POOL_UNZEROED_ALLOCS.load(Ordering::SeqCst), 0, "M9a: unzeroed alloc at N");
            assert!(!crate::ce_pt::test_hooks::slot_exists(ENV_GPU), "M9a: slot claimed at N");
            assert_eq!(ESCAPES.load(Ordering::SeqCst), 0, "M9a: forward_escape called at N");
            assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 0);
            assert!(unsafe { crate::ce_pt::staging_buffer(ENV_GPU, ENV_SESSION).is_none() });
            let diags = rmapi_node::test_trace::take_diags();
            assert!(
                !diags.iter().any(|d| matches!(d.0, 0x00a8..=0x00aa)),
                "M9a: CE PT diag emitted at N: {diags:?}"
            );
        }

        // Positive twin: PARAM_ENABLED=true enters pt_pool_alloc_unzeroed + init_for_pool + 0x00a8 diag
        {
            let _g = RealPtGuard::start();
            let _env = FakeGpuEnv::start(1, 0);
            crate::ce_pt::test_hooks::clear_all_for_test(ENV_GPU);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
            TEST_PT_POOL_UNZEROED_ALLOCS.store(0, Ordering::SeqCst);
            rmapi_node::test_trace::clear_diags();

            let got = unsafe { pt_pool_ensure(ENV_GPU) };
            assert_eq!(got, (ENV_SESSION, PtVidmemMode::VidmemVolatile));
            assert_eq!(TEST_PT_POOL_UNZEROED_ALLOCS.load(Ordering::SeqCst), 1);
            assert!(crate::ce_pt::test_hooks::slot_exists(ENV_GPU));
            let diags = rmapi_node::test_trace::take_diags();
            assert!(diags.iter().any(|d| d.0 == 0x00a8), "expected 0x00a8 init diag at Y");

            crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
            crate::ce_pt::test_hooks::clear_all_for_test(ENV_GPU);
        }
    }

    /// M4 + L2 + L3 + M1: drives the REAL `ce_pt::init_for_pool` -> `setup_inner` -> 2-batch
    /// `run_selftest` and `teardown_for_pool` -> `destroy_channel` through
    /// `gsp_bringup::test_set_forward_escape_hook` for BOTH GA100 and GB202.
    #[test]
    fn ce_pt_m4_m1_l2_l3_real_init_selftest_and_fatal_teardown() {
        use core::sync::atomic::{AtomicBool, Ordering};
        use nv_rs_core::gpu::ce_pt_channel as pt;
        use nv_rs_core::gpu::ce_scrub_channel as scrub;
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        use nv_rs_core::gpu::gsp_cuda_mem_580::{
            ctrl_cmd, NV_VASPACE_ALLOC_PARAMS_BYTES, SET_PAGE_DIR_CTRL_BYTES,
            TSG_PROMOTE_FAULT_BUF_BYTES,
        };
        use std::sync::Mutex;

        static RPCS: Mutex<std::vec::Vec<(u32, u32, usize)>> = Mutex::new(std::vec::Vec::new());
        static IS_GB202: AtomicBool = AtomicBool::new(false);
        static FAIL_RM_FREE: AtomicBool = AtomicBool::new(false);

        fn mock_escape(
            gpu_id: u32,
            escape: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<nv_rs_abi::NvStatus> {
            let key = match escape {
                0x2b => u32::from_le_bytes(top[0x0c..0x10].try_into().unwrap()),
                0x2a => u32::from_le_bytes(top[0x08..0x0c].try_into().unwrap()),
                0x27 => u32::from_le_bytes(top[0x0c..0x10].try_into().unwrap()),
                0x29 => u32::from_le_bytes(top[0x08..0x0c].try_into().unwrap()),
                _ => 0,
            };
            RPCS.lock().unwrap().push((escape, key, params.len()));
            let gb = IS_GB202.load(Ordering::SeqCst);
            if escape == 0x29 && FAIL_RM_FREE.load(Ordering::SeqCst) {
                return Some(status::INVALID_STATE);
            }
            if escape == 0x2a {
                if key == scrub::CMD_CE_GET_ALL_CAPS || key == nv_rs_core::rmapi::gsp_route::CMD_CE_GET_ALL_PHYSICAL_CAPS {
                    params.fill(0);
                    if gb {
                        let present: u64 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5);
                        params[128..136].copy_from_slice(&present.to_le_bytes());
                        params[0] = scrub::CE_CAPS_GRCE;
                        params[2] = scrub::CE_CAPS_GRCE;
                        params[8] = 0x04;
                        params[10] = 0x04;
                    } else {
                        let present: u64 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3);
                        params[128..136].copy_from_slice(&present.to_le_bytes());
                        params[0] = scrub::CE_CAPS_GRCE;
                        params[2] = scrub::CE_CAPS_GRCE;
                        params[4] = 0x04;
                        params[6] = 0x04;
                    }
                } else if key == scrub::CMD_CE_GET_CE_PCE_MASK {
                    let eng = u32::from_le_bytes(params[0..4].try_into().unwrap());
                    let ce = eng.saturating_sub(scrub::NV2080_ENGINE_TYPE_COPY0);
                    let mask: u32 = if gb {
                        match ce {
                            4 => 0x03,
                            5 => 0x0c,
                            _ => 0,
                        }
                    } else {
                        match ce {
                            2 => 0x01,
                            3 => 0x02,
                            _ => 0,
                        }
                    };
                    params[4..8].copy_from_slice(&mask.to_le_bytes());
                } else if key == ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN {
                    let tok = if gb {
                        let rl = if crate::ce_scrub::active_pce_and_ce_masks(gpu_id).0 == 0x0c {
                            0x0du32
                        } else {
                            0x0eu32
                        };
                        pt::GB202_DOORBELL_TOKEN_BIT30 | (rl << 16) | 5
                    } else {
                        (5u32 << 16) | 9
                    };
                    params[0..4].copy_from_slice(&tok.to_le_bytes());
                }
            }
            Some(nv_rs_abi::NvStatus::OK)
        }

        const GPU_GA: u32 = 0x00fe_7101;
        const GPU_GB: u32 = 0x00fe_7102;
        const SESS: u64 = 0x7100;
        const GB202_BOOT42: u32 = 0x1b2a_1000;

        // 1) GA100 full init_for_pool + 2-batch self-test + exact RM param size assertions
        {
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            crate::ce_pt::test_hooks::clear_all_for_test(0);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            crate::ce_pt::test_hooks::enable_mock_dma(FAKE_POOL_FB_BASE, pool.buf, pt_pool::PT_POOL_BYTES);
            crate::ce_pt::test_hooks::reset_stats();
            IS_GB202.store(false, Ordering::SeqCst);
            FAIL_RM_FREE.store(false, Ordering::SeqCst);
            RPCS.lock().unwrap().clear();

            let (ss, pci) = crate::gsp_bringup::tests::test_install_fake_session_full(
                GPU_GA,
                SESS,
                GspFirmwareChipFamily::Ga100,
                ArchFamily::Ampere,
                0,
                &[],
            );
            unsafe {
                rmapi_node::test_set_gpu_mmu_v3_override(Some(false));
                rmapi_node::test_setup_ce_pt_gpu_meta(
                    GPU_GA,
                    0x2000,
                    0,
                    &[(2, 0x01), (3, 0x02)],
                    &[(11, 4), (12, 5)],
                );
                crate::gsp_bringup::test_set_forward_escape_hook(Some(mock_escape));
            }

            let test_io = pool.buf as *mut c_void;
            let res = unsafe { crate::ce_pt::init_for_pool(GPU_GA, SESS, FAKE_POOL_FB_BASE, test_io) };
            assert_eq!(res, crate::ce_pt::InitOutcome::Ready, "GA100 real init_for_pool must pass");
            assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 2, "2-batch self-test");
            assert_eq!(crate::ce_pt::test_hooks::copy_count(), 3, "2 ops batch1 + 1 op batch2");
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GA), Some((3, 0x02)));
            for q in [0u32, 64, 320, 448, 511] {
                assert_eq!(test_pt_io_read64(test_io, q * 8), 0);
            }
            let rpcs = RPCS.lock().unwrap().clone();
            assert!(rpcs.contains(&(0x2b, scrub::NV01_ROOT, 0)));
            assert!(rpcs.contains(&(0x2b, scrub::NV01_DEVICE_0, 0x38)));
            assert!(rpcs.contains(&(0x2b, scrub::NV20_SUBDEVICE_0, 4)));
            assert!(rpcs.contains(&(0x2a, scrub::CMD_CE_GET_ALL_CAPS, 136)));
            assert!(rpcs.contains(&(0x2a, scrub::CMD_CE_GET_CE_PCE_MASK, 8)));
            assert!(rpcs.contains(&(0x2b, scrub::FERMI_VASPACE_A, NV_VASPACE_ALLOC_PARAMS_BYTES)));
            assert!(rpcs.contains(&(0x2a, ctrl_cmd::DMA_SET_PAGE_DIRECTORY, SET_PAGE_DIR_CTRL_BYTES)));
            assert!(rpcs.contains(&(0x2b, scrub::KEPLER_CHANNEL_GROUP_A, 0x14)));
            assert!(rpcs.contains(&(0x2a, ctrl_cmd::TSG_PROMOTE_FAULT_METHOD_BUFFERS, TSG_PROMOTE_FAULT_BUF_BYTES)));
            assert!(rpcs.contains(&(0x2b, scrub::AMPERE_CHANNEL_GPFIFO_A, 0x170)));
            assert!(rpcs.contains(&(0x2b, scrub::AMPERE_DMA_COPY_A, 8)));
            assert!(rpcs.contains(&(0x2a, scrub::CMD_GPFIFO_SCHEDULE, 3)));
            assert!(rpcs.contains(&(0x2a, ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN, 4)));

            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GA, SESS) });
            assert_eq!(crate::ce_pt::test_hooks::mock_dma_live_count(), 0);

            crate::gsp_bringup::test_set_forward_escape_hook(None);
            rmapi_node::test_set_gpu_mmu_v3_override(None);
            unsafe { rmapi_node::test_setup_ce_pt_gpu_meta(0, 0, 0, &[], &[]) };
            crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss, pci);
            assert_eq!(crate::ce_pt::test_hooks::disable_and_free_mock_dma(), 0);
            crate::ce_pt::test_hooks::clear_all_for_test(0);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
        }

        // 2) GB202 full init_for_pool + L3 disjoint PCE + M4 fault injection + L2 unconfirmed + M1 fatal teardown
        {
            let _g = RealPtGuard::start();
            let pool = FakePool::install();
            crate::ce_pt::test_hooks::clear_all_for_test(0);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            crate::ce_pt::test_hooks::enable_mock_dma(FAKE_POOL_FB_BASE, pool.buf, pt_pool::PT_POOL_BYTES);
            IS_GB202.store(true, Ordering::SeqCst);
            FAIL_RM_FREE.store(false, Ordering::SeqCst);

            let (ss, pci) = crate::gsp_bringup::tests::test_install_fake_session_full(
                GPU_GB,
                SESS,
                GspFirmwareChipFamily::Gb20x,
                ArchFamily::Blackwell2,
                GB202_BOOT42,
                &[],
            );
            unsafe {
                rmapi_node::test_set_gpu_mmu_v3_override(Some(true));
                rmapi_node::test_setup_ce_pt_gpu_meta(
                    GPU_GB,
                    0x2000,
                    0xce,
                    &[(4, 0x03), (5, 0x0c)],
                    &[(13, 0x0d), (14, 0x0e)],
                );
                crate::gsp_bringup::test_set_forward_escape_hook(Some(mock_escape));
            }
            let test_io = pool.buf as *mut c_void;

            // M4 self-test fault injection (kills M7a & M7b)
            for fault in [1u32, 2, 3] {
                crate::ce_pt::test_hooks::set_sim_mode(1);
                crate::ce_pt::test_hooks::reset_stats();
                crate::ce_pt::test_hooks::set_sim_selftest_fault(fault);
                let res = unsafe { crate::ce_pt::init_for_pool(GPU_GB, SESS, FAKE_POOL_FB_BASE, test_io) };
                assert_eq!(res, crate::ce_pt::InitOutcome::FailedConfirmed, "fault={fault} must fail confirmed");
                assert_eq!(crate::ce_pt::test_hooks::doorbell_count(), 1, "fault={fault} must reach selftest batch 1");
                assert_eq!(test_pt_io_read64(test_io, 0), 0);
                assert_eq!(crate::ce_pt::test_hooks::mock_dma_live_count(), 0);
                crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB);
            }

            // L2: self-test failure + unconfirmed rm_free -> FailedUnconfirmed, test_io NOT zeroed, bit 0 clear
            FAIL_RM_FREE.store(true, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            crate::ce_pt::test_hooks::set_sim_selftest_fault(3);
            let res_unc = unsafe { crate::ce_pt::init_for_pool(GPU_GB, SESS, FAKE_POOL_FB_BASE, test_io) };
            assert_eq!(res_unc, crate::ce_pt::InitOutcome::FailedUnconfirmed);
            assert_ne!(test_pt_io_read64(test_io, 0), 0, "L2: unconfirmed fail must not zero test_io");
            for q in 0..512u32 {
                assert_eq!(
                    test_pt_io_read64(test_io, q * 8) & 1,
                    0,
                    "L2: self-test qword {q} must have bit 0 (PTE VALID) clear"
                );
            }
            assert!(crate::ce_pt::test_hooks::tree_kept(GPU_GB));
            assert!(unsafe { build_ce_pt_page_tree(0, GPU_GB, pt::CE_PT_VA_BASE, 0x10000, pt::CE_PT_RING_BYTES).is_none() });

            // Clean up L2 state before testing L3 + M1 fatal teardown
            FAIL_RM_FREE.store(false, Ordering::SeqCst);
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB);
            let _ = crate::ce_pt::test_hooks::disable_and_free_mock_dma();
            crate::ce_pt::test_hooks::enable_mock_dma(FAKE_POOL_FB_BASE, pool.buf, pt_pool::PT_POOL_BYTES);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            crate::ce_pt::test_hooks::reset_stats();

            // L3: scrubber holds COPY5 (pce_mask 0x0c) -> GB202 CE PT writer MUST pick disjoint COPY4 (0x03)
            crate::ce_scrub::test_set_active_masks(0, GPU_GB, 0x0c, 1 << 5);
            RPCS.lock().unwrap().clear();
            let res_gb = unsafe { crate::ce_pt::init_for_pool(GPU_GB, SESS, FAKE_POOL_FB_BASE, test_io) };
            assert_eq!(res_gb, crate::ce_pt::InitOutcome::Ready);
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB), Some((4, 0x03)), "L3: must pick disjoint COPY4");
            let rpcs = RPCS.lock().unwrap().clone();
            assert!(rpcs.contains(&(0x2a, nv_rs_core::rmapi::gsp_route::CMD_CE_GET_ALL_PHYSICAL_CAPS, 136)));
            assert!(rpcs.contains(&(0x2b, pt::BLACKWELL_CHANNEL_GPFIFO_B, 0x170)));
            assert!(rpcs.contains(&(0x2b, pt::BLACKWELL_DMA_COPY_B, 8)));

            // M1: mark session FATAL -> teardown_for_pool MUST send 0 RM escapes, return false,
            // keep tree + DMA + RC mailbox armed
            crate::gsp_bringup::tests::test_set_session_fatal(ss, true);
            RPCS.lock().unwrap().clear();
            let confirmed = unsafe { crate::ce_pt::teardown_for_pool(GPU_GB, SESS) };
            assert!(!confirmed, "M1: fatal-session teardown must report unconfirmed");
            assert!(RPCS.lock().unwrap().is_empty(), "M1: 0 RM escapes on fatal teardown");
            assert!(crate::ce_pt::test_hooks::tree_kept(GPU_GB), "M1: page tree must be kept");
            assert!(crate::ce_pt::test_hooks::tree_live(GPU_GB));
            assert!(crate::ce_pt::test_hooks::rc_armed(GPU_GB), "M1: RC mailbox must stay armed");
            assert_eq!(crate::ce_pt::test_hooks::mock_dma_live_count(), 5, "M1: session DMA kept");
            assert!(unsafe { ce_pt_page_tree_root(0).is_some() });

            // M1: abandon_tree_of_unstopped_gpu (gsp_end_session path) abandons kept tree with 0 frees
            let rec = rmapi_node::test_trace::TraceRecording::start_locked();
            unsafe { crate::ce_pt::abandon_tree_of_unstopped_gpu(GPU_GB) };
            let freed_pt_pages = rec
                .take()
                .iter()
                .filter(|e| matches!(e, rmapi_node::test_trace::TraceEvent::FreePtPage(_)))
                .count();
            assert_eq!(freed_pt_pages, 0, "M1: abandon must NOT free any sysmem PT page");
            assert!(unsafe { ce_pt_page_tree_root(0).is_none() });
            assert!(!crate::ce_pt::test_hooks::tree_live(GPU_GB));

            crate::ce_scrub::test_set_active_masks(0, 0, 0, 0);
            crate::gsp_bringup::test_set_forward_escape_hook(None);
            rmapi_node::test_set_gpu_mmu_v3_override(None);
            unsafe { rmapi_node::test_setup_ce_pt_gpu_meta(0, 0, 0, &[], &[]) };
            crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss, pci);
            let _ = crate::ce_pt::test_hooks::disable_and_free_mock_dma();
            crate::ce_pt::test_hooks::clear_all_for_test(0);
            crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
        }
    }

    /// M5: closes ALL hot-path coverage gaps at `uvm_pt_ce_write=Y`:
    /// 1) Existing-leaf rewrite of 2 already-linked leaves in ONE batch with a prior posted BAR1
    ///    write -> verifies distinct staging offsets (kills M3b) and BAR1 drain before CE doorbell (kills M13).
    /// 2) Partial non-zero-start 4K unmaps (start=100, count=128) + 63-PTE BAR1 unmap (kills M4c, M6c)
    ///    on BOTH GB202 (MMU V3) and GA100 (MMU V2).
    /// 3) Bulk unmap BAR1 fallback on both doorbell refusal (SIM_MODE=2) and timeout (SIM_MODE=3) (kills M5b).
    /// 4) Real mid-wait RC hit inside poll loop (SIM_MODE=4 -> diag reason == RC_HIT) (kills M10).
    #[test]
    fn ce_pt_m5_existing_leaf_rewrite_partial_unmap_fallback_and_rc() {
        use crate::ce_pt::test_hooks::{self as th, OrderEvent};
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;

        let _g = RealPtGuard::start();
        let pool = FakePool::install();

        // 1) Existing-leaf rewrite of 2 linked leaves in ONE batch (kills M3b & M13)
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9501, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let va0 = 0x5_0000_0000u64;
            let va1 = 0x5_0020_0000u64;
            let sentinel0 = tree.encode_pte_4k(0x9_0000_0000, false, Protection::ReadWriteAtomic, false, 0);
            let sentinel1 = tree.encode_pte_4k(0x9_0010_0000, false, Protection::ReadWriteAtomic, false, 0);
            assert!(tree.write_pte_4k(va0 + 511 * PAGE_4K, sentinel0));
            assert!(tree.write_pte_4k(va1 + 511 * PAGE_4K, sentinel1));

            let mut ptes0 = [0u64; 128];
            let mut ptes1 = [0u64; 128];
            for i in 0..128usize {
                ptes0[i] = tree.encode_pte_4k(0x9_1000_0000 + (i as u64) * PAGE_4K, false, Protection::ReadWriteAtomic, false, 0);
                ptes1[i] = tree.encode_pte_4k(0x9_2000_0000 + (i as u64) * PAGE_4K, false, Protection::ReadWriteAtomic, false, 0);
            }
            th::start_order_trace();
            assert!(tree.write_pte_4k(va0 + 510 * PAGE_4K, sentinel0));
            assert!(tree.write_pte_4k_batch_inner(va0, &ptes0, true));
            assert!(tree.write_pte_4k_batch_inner(va1, &ptes1, true));
            assert!(tree.flush_ce_pt_batch());
            let trace = th::stop_order_trace();

            assert_eq!(th::doorbell_count(), 1, "both existing-leaf ops in ONE doorbell");
            assert_eq!(th::copy_count(), 2);
            let i_bar1 = trace.iter().position(|e| matches!(e, OrderEvent::Bar1Write(v) if *v == sentinel0)).unwrap();
            let i_db = trace.iter().position(|e| matches!(e, OrderEvent::Doorbell(1))).unwrap();
            assert!(
                trace[i_bar1..i_db].iter().any(|e| matches!(e, OrderEvent::PtPoolSync)),
                "M13: BAR1 drain must run before CE doorbell on existing leaves"
            );
            for (va, want) in [(va0, &ptes0), (va1, &ptes1)] {
                let (i4, i3, i2, i1, i0, _) = tree.va_indices(va);
                let p3 = tree.find_pde3(i4).unwrap();
                let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
                let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
                let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
                let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
                let page = &tree.pages.as_slice()[pt];
                assert_eq!(page.read64(0), want[0]);
                assert_eq!(page.read64(127 * 8), want[127]);
            }
            tree.destroy();
        }

        // 2) Partial non-zero-start 4K unmaps + 63-PTE BAR1 unmap on BOTH GB202 and GA100 (kills M4c, M6c)
        for (is_gb, profile) in [(true, CePtChipProfile::gb202()), (false, CePtChipProfile::ga100())] {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                profile,
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9502 + u64::from(is_gb), FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = is_gb;
            let base = 0x5_1000_0000u64;
            let mut ptes = [0u64; 512];
            for (i, slot) in ptes.iter_mut().enumerate() {
                *slot = tree.encode_pte_4k(0x9_3000_0000 + (i as u64) * PAGE_4K, false, Protection::ReadWriteAtomic, false, 0);
            }
            assert!(tree.write_pte_4k_batch(base, &ptes));
            let db_after_map = th::doorbell_count();

            tree.unmap_range(base + 100 * PAGE_4K, 128 * PAGE_4K);
            assert_eq!(th::doorbell_count(), db_after_map + 1);
            let (i4, i3, i2, i1, i0, _) = tree.va_indices(base);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let page = &tree.pages.as_slice()[pt];
            assert_eq!(page.read64(0), ptes[0], "slot 0 before unmap start must stay live");
            assert_eq!(page.read64(99 * 8), ptes[99], "slot 99 before unmap start must stay live");
            assert_eq!(page.read64(100 * 8), 0, "slot 100 must be zeroed");
            assert_eq!(page.read64(227 * 8), 0, "slot 227 must be zeroed");
            assert_eq!(page.read64(228 * 8), ptes[228], "slot 228 after unmap end must stay live");

            let db_before_63 = th::doorbell_count();
            tree.unmap_range(base + 228 * PAGE_4K, 63 * PAGE_4K);
            assert_eq!(th::doorbell_count(), db_before_63, "M6c: 63-PTE unmap must stay on BAR1");
            let page = &tree.pages.as_slice()[pt];
            assert_eq!(page.read64(228 * 8), 0);
            assert_eq!(page.read64(290 * 8), 0);
            assert_eq!(page.read64(291 * 8), ptes[291]);
            tree.destroy();
        }

        // 3) Bulk unmap BAR1 fallback on both refusal (SIM_MODE=2) and timeout (SIM_MODE=3) (kills M5b)
        for fail_mode in [2u32, 3] {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9510 + u64::from(fail_mode), FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let base = 0x5_2000_0000u64;
            let mut ptes = [0u64; 512];
            for (i, slot) in ptes.iter_mut().enumerate() {
                *slot = tree.encode_pte_4k(0x9_4000_0000 + (i as u64) * PAGE_4K, false, Protection::ReadWriteAtomic, false, 0);
            }
            assert!(tree.write_pte_4k_batch(base, &ptes));

            th::set_sim_mode(fail_mode);
            th::set_timeout_ns(1_000);
            th::set_sim_stop_free_ok(true, true);
            tree.unmap_range(base + 64 * PAGE_4K, 192 * PAGE_4K);
            assert!(!crate::ce_pt::is_ready(FAKE_POOL_GPU, FAKE_POOL_SESSION));
            let (_, _, _, fb) = crate::ce_pt::telemetry_snapshot();
            assert_eq!(fb, 1);

            let (i4, i3, i2, i1, i0, _) = tree.va_indices(base);
            let p3 = tree.find_pde3(i4).unwrap();
            let p2 = tree.find_child(p3, i3, PT_LEVEL_PDE2).unwrap();
            let p1 = tree.find_child(p2, i2, PT_LEVEL_PDE1).unwrap();
            let p0 = tree.find_child(p1, i1, PT_LEVEL_PDE0).unwrap();
            let pt = tree.find_child(p0, i0, PT_LEVEL_PTE_4K).unwrap();
            let page = &tree.pages.as_slice()[pt];
            assert_eq!(page.read64(63 * 8), ptes[63]);
            assert_eq!(page.read64(64 * 8), 0, "M5b: unmap BAR1 fallback must zero slot 64 (mode={fail_mode})");
            assert_eq!(page.read64(255 * 8), 0, "M5b: unmap BAR1 fallback must zero slot 255 (mode={fail_mode})");
            assert_eq!(page.read64(256 * 8), ptes[256]);
            tree.destroy();
        }

        // 4) Real mid-wait RC hit inside submit poll loop (SIM_MODE=4 -> kills M10)
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_mode(4);
            th::set_timeout_ns(5_000_000);
            th::set_sim_stop_free_ok(true, true);
            rmapi_node::test_trace::clear_diags();

            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9520, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let ptes = [0x9991u64; 128];
            assert!(tree.write_pte_4k_batch(0x5_3000_0000, &ptes));
            let diags = rmapi_node::test_trace::take_diags();
            let rc_diag = diags.iter().find(|d| d.0 == 0x00a9).expect("0x00a9 fallback diag");
            assert_eq!(
                rc_diag.1 & 0xffff,
                crate::ce_pt::fallback_reason::RC_HIT,
                "M10: wait loop must exit on RC_HIT (not TIMEOUT)"
            );
            assert_eq!(rc_diag.2, 31, "Xid 31 recorded");
            assert_eq!(th::stop_calls(), 1);
            assert_eq!(th::free_calls(), 1);
            tree.destroy();
        }
    }

    /// L1 + L6:
    /// - L1a: PCI `.shutdown` arriving mid-wait keeps CE_PT_IN_FLIGHT set and polls CE semaphore
    ///   until completion within CE_PT_SHUTDOWN_QUIESCE_NS (zero BAR1 fallback).
    /// - L1b: PCI `.shutdown` when DMA does not complete within quiesce window returns
    ///   UnconfirmedQuarantine (skips BAR1 fallback on shutting-down GPU, quarantines page).
    /// - L6: CE_PT_BATCH records owning SysmemPageTree; flushing from a second tree refuses
    ///   without corrupting the second tree's PDE0s.
    #[test]
    fn ce_pt_l1_shutdown_quiesce_and_l6_owner_tree_guard() {
        use crate::ce_pt::test_hooks::{self as th, OrderEvent};
        use nv_rs_core::gpu::ce_pt_channel::CePtChipProfile;

        let _g = RealPtGuard::start();
        let pool = FakePool::install();

        // L1a: shutdown on poll 2, hardware completes on poll 4 -> Done, zero BAR1 fallback
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_shutdown_on_poll(2, 4);
            th::set_shutdown_quiesce_ns(50_000);
            th::start_order_trace();

            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9601, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let ptes = [0xa1a1u64; 128];
            assert!(tree.write_pte_4k_batch(0x5_4000_0000, &ptes));
            let trace = th::stop_order_trace();
            assert_eq!(th::copy_count(), 1);
            let idx_db = trace.iter().position(|e| matches!(e, OrderEvent::Doorbell(1))).unwrap();
            let idx_pde0 = trace.iter().position(|e| matches!(e, OrderEvent::Pde0Write(_))).unwrap();
            assert_eq!(
                trace[idx_db..idx_pde0].iter().filter(|e| matches!(e, OrderEvent::Bar1Write(0xa1a1))).count(),
                0,
                "L1a: completed shutdown quiesce must not run BAR1 fallback"
            );
            crate::gsp_bringup::tests::test_set_gpu_shutdown_flag(FAKE_POOL_GPU, false);
            tree.destroy();
        }

        // L1b: shutdown on poll 2, never completes -> UnconfirmedQuarantine, ZERO BAR1 fallback
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            th::set_sim_shutdown_on_poll(2, 0);
            th::set_shutdown_quiesce_ns(5_000);
            th::start_order_trace();

            let mut tree = SysmemPageTree::new();
            assert!(tree.init(0x9602, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree.mmu_v3 = true;
            let ptes = [0xb2b2u64; 128];
            assert!(!tree.write_pte_4k_batch(0x5_5000_0000, &ptes));
            let trace = th::stop_order_trace();
            let idx_db = trace.iter().position(|e| matches!(e, OrderEvent::Doorbell(1))).unwrap();
            assert_eq!(
                trace[idx_db..].iter().filter(|e| matches!(e, OrderEvent::Bar1Write(0xb2b2))).count(),
                0,
                "L1b: shutdown timeout must skip BAR1 fallback"
            );
            assert!(
                !trace[idx_db..].iter().any(|e| matches!(e, OrderEvent::Pde0Write(_))),
                "L1b: shutdown timeout must not link PDE0"
            );
            crate::gsp_bringup::tests::test_set_gpu_shutdown_flag(FAKE_POOL_GPU, false);
            tree.destroy();
        }

        // L6: global batch owned by tree_a refuses flush from tree_b without touching tree_b
        {
            let _ce = th::FakeCePtGuard::install(
                FAKE_POOL_GPU,
                FAKE_POOL_SESSION,
                CePtChipProfile::gb202(),
                FAKE_POOL_FB_BASE,
                pool.buf,
                pt_pool::PT_POOL_BYTES,
            );
            let mut tree_a = SysmemPageTree::new();
            let mut tree_b = SysmemPageTree::new();
            assert!(tree_a.init(0x9603, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            assert!(tree_b.init(0x9604, FAKE_POOL_GPU, FAKE_POOL_SESSION, PtVidmemMode::VidmemVolatile));
            tree_a.mmu_v3 = true;
            tree_b.mmu_v3 = true;

            let ptes = [0xc3c3u64; 128];
            assert!(tree_a.write_pte_4k_batch_inner(0x5_6000_0000, &ptes, true));
            assert!(!tree_b.flush_ce_pt_batch(), "L6: mismatched owner tree must be refused");
            assert_eq!(th::doorbell_count(), 0);
            assert!(tree_a.flush_ce_pt_batch());
            assert_eq!(th::doorbell_count(), 1);
            tree_a.destroy();
            tree_b.destroy();
        }
    }

    /// D2 (MEDIUM): failed `flush_gpu_l2_sysmem` on GB202 teardown MUST quarantine all 5 session
    /// DMA buffers AND abandon (not destroy) `CE_PT_PAGE_TREES[slot]` with 0 `FreePtPage` events.
    #[test]
    fn ce_pt_d2_failed_l2_evict_quarantines_dma_and_abandons_tree() {
        use core::sync::atomic::Ordering;
        use nv_rs_core::gpu::ce_pt_channel as pt;
        use nv_rs_core::gpu::ce_scrub_channel as scrub;
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        use nv_rs_core::gpu::gsp_cuda_mem_580::ctrl_cmd;
        use nv_rs_core::rmapi::gsp_route::CMD_CE_GET_ALL_PHYSICAL_CAPS;

        fn gb_ok_escape(
            _gpu_id: u32,
            escape: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<nv_rs_abi::NvStatus> {
            if escape == 0x2a {
                let cmd = u32::from_le_bytes(top[0x08..0x0c].try_into().unwrap());
                if cmd == CMD_CE_GET_ALL_PHYSICAL_CAPS {
                    params.fill(0);
                    let present: u64 = (1 << 0) | (1 << 4) | (1 << 5);
                    params[128..136].copy_from_slice(&present.to_le_bytes());
                    params[0] = scrub::CE_CAPS_GRCE;
                    params[8] = 0x04;
                    params[10] = 0x04;
                } else if cmd == scrub::CMD_CE_GET_CE_PCE_MASK {
                    let ce = u32::from_le_bytes(params[0..4].try_into().unwrap())
                        .saturating_sub(scrub::NV2080_ENGINE_TYPE_COPY0);
                    let mask: u32 = match ce { 4 => 0x03, 5 => 0x0c, _ => 0 };
                    params[4..8].copy_from_slice(&mask.to_le_bytes());
                } else if cmd == ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN {
                    let tok = pt::GB202_DOORBELL_TOKEN_BIT30 | (0x0eu32 << 16) | 5;
                    params[0..4].copy_from_slice(&tok.to_le_bytes());
                }
            }
            Some(nv_rs_abi::NvStatus::OK)
        }

        const GPU: u32 = 0x00fe_7201;
        const SESS: u64 = 0x7201;
        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        crate::ce_pt::test_hooks::clear_all_for_test(0);
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
        crate::ce_pt::test_hooks::set_sim_mode(1);
        crate::ce_pt::test_hooks::enable_mock_dma(FAKE_POOL_FB_BASE, pool.buf, pt_pool::PT_POOL_BYTES);
        let (ss, pci) = crate::gsp_bringup::tests::test_install_fake_session_full(
            GPU,
            SESS,
            GspFirmwareChipFamily::Gb20x,
            ArchFamily::Blackwell2,
            0x1b2a_1000,
            &[],
        );
        unsafe {
            rmapi_node::test_set_gpu_mmu_v3_override(Some(true));
            rmapi_node::test_setup_ce_pt_gpu_meta(
                GPU,
                0x2000,
                0xce,
                &[(4, 0x03), (5, 0x0c)],
                &[(13, 0x0d), (14, 0x0e)],
            );
            crate::gsp_bringup::test_set_forward_escape_hook(Some(gb_ok_escape));
        }

        let res = unsafe {
            crate::ce_pt::init_for_pool(GPU, SESS, FAKE_POOL_FB_BASE, pool.buf as *mut c_void)
        };
        assert_eq!(res, crate::ce_pt::InitOutcome::Ready);
        assert_eq!(crate::ce_pt::test_hooks::mock_dma_live_count(), 5);

        let rec = rmapi_node::test_trace::TraceRecording::start_locked();
        rmapi_node::test_trace::set_evict_fail(true);
        let confirmed = unsafe { crate::ce_pt::teardown_for_pool(GPU, SESS) };
        rmapi_node::test_trace::set_evict_fail(false);
        assert!(confirmed, "STOP_CHANNEL + rm_free succeeded");

        let evs = rec.take();
        assert!(
            evs.iter().any(|e| matches!(e, rmapi_node::test_trace::TraceEvent::FlushL2Sysmem(g) if *g == GPU)),
            "D2: teardown must attempt FlushL2Sysmem on GB202"
        );
        let freed_pt_pages = evs
            .iter()
            .filter(|e| matches!(e, rmapi_node::test_trace::TraceEvent::FreePtPage(_)))
            .count();
        assert_eq!(freed_pt_pages, 0, "D2: failed L2 evict must abandon (never free) CE PT page tree");
        assert_eq!(
            crate::ce_pt::test_hooks::mock_dma_live_count(),
            5,
            "D2: failed L2 evict must quarantine all 5 session DMA buffers"
        );
        assert!(unsafe { ce_pt_page_tree_root(0).is_none() });

        crate::gsp_bringup::test_set_forward_escape_hook(None);
        rmapi_node::test_set_gpu_mmu_v3_override(None);
        unsafe { rmapi_node::test_setup_ce_pt_gpu_meta(0, 0, 0, &[], &[]) };
        crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss, pci);
        let _ = crate::ce_pt::test_hooks::disable_and_free_mock_dma();
        crate::ce_pt::test_hooks::clear_all_for_test(0);
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
    }

    /// D3 (LOW, extends M4): catches EVERY D3 mutant in `setup_inner` / `query_pce_mask` /
    /// `ce_pt_all_caps`:
    /// - NV01_ROOT 0-byte alloc retries ONLY on INSERT_DUPLICATE_NAME (0x19), stops immediately on
    ///   any other error (`detail == 0`), and passes `0xc1e0_7000 + slot*8 + attempt`.
    /// - NV01_DEVICE_0 sends exact 0x38 bytes with `deviceId=0` at [0..4] and `hClientShare` at [4..8].
    /// - GA100 on ABI 615 sends TSG 0x1c & channel 0x178 + exact 0x2a0a 136-byte top block; GB202 on
    ///   ABI 615 is refused at PROFILE with 0 RPCs.
    /// - GB202 PCE discovery: failed live 0x2a02 uses cached plan; live/plan mismatch fails LCE closed;
    ///   live 0 stays 0 (no cache fallback); all-stubbed/all-mismatch fails closed (never COPY2);
    ///   missing meta / ce_init_failed fails closed with 0 caps RPCs; 2 GB202 GPU IDs stay isolated.
    #[test]
    fn ce_pt_d3_setup_wire_retry_caps_cache_and_multi_gpu() {
        use core::sync::atomic::{AtomicU32, Ordering};
        use nv_rs_core::gpu::ce_pt_channel as pt;
        use nv_rs_core::gpu::ce_scrub_channel as scrub;
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        use nv_rs_core::gpu::gsp_boot::GspFirmwareChipFamily;
        use nv_rs_core::gpu::gsp_cuda_mem_580::ctrl_cmd;
        use nv_rs_core::rmapi::gsp_route::CMD_CE_GET_ALL_PHYSICAL_CAPS;
        use std::sync::Mutex;

        /// 0=normal, 1=root duplicate on attempt 0 then OK, 2=root INVALID_ARGUMENT (must NOT retry),
        /// 3=GB202 live 0x2a02 error (must use cache), 4=GB202 COPY5 mismatch (must pick COPY4),
        /// 5=GB202 COPY5 live 0 (must stay 0, pick COPY4), 6=GB202 both mismatch (must fail closed).
        static SCENARIO: AtomicU32 = AtomicU32::new(0);
        static ROOT_CALLS: AtomicU32 = AtomicU32::new(0);
        static RPCS: Mutex<std::vec::Vec<(u32, u32, std::vec::Vec<u8>, std::vec::Vec<u8>)>> =
            Mutex::new(std::vec::Vec::new());

        const GPU_GA: u32 = 0x00fe_7301;
        const GPU_GB1: u32 = 0x00fe_7302;
        const GPU_GB2: u32 = 0x00fe_7303;
        const SESS: u64 = 0x7300;

        fn d3_escape(
            gpu_id: u32,
            escape: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<nv_rs_abi::NvStatus> {
            let key = match escape {
                0x2b | 0x27 => u32::from_le_bytes(top[0x0c..0x10].try_into().unwrap()),
                0x2a | 0x29 => u32::from_le_bytes(top[0x08..0x0c].try_into().unwrap()),
                _ => 0,
            };
            RPCS.lock().unwrap().push((escape, key, top.to_vec(), params.to_vec()));
            let sc = SCENARIO.load(Ordering::SeqCst);
            if escape == 0x2b && key == scrub::NV01_ROOT {
                let n = ROOT_CALLS.fetch_add(1, Ordering::SeqCst);
                if sc == 1 && n == 0 {
                    return Some(nv_rs_core::rmapi::status::INSERT_DUPLICATE_NAME);
                }
                if sc == 2 {
                    return Some(status::INVALID_ARGUMENT);
                }
                return Some(nv_rs_abi::NvStatus::OK);
            }
            if escape == 0x2a {
                if key == scrub::CMD_CE_GET_ALL_CAPS {
                    params.fill(0);
                    let present: u64 = (1 << 0) | (1 << 2) | (1 << 3);
                    params[128..136].copy_from_slice(&present.to_le_bytes());
                    params[0] = scrub::CE_CAPS_GRCE;
                    params[4] = 0x04;
                    params[6] = 0x04;
                } else if key == CMD_CE_GET_ALL_PHYSICAL_CAPS {
                    params.fill(0);
                    let present: u64 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5);
                    params[128..136].copy_from_slice(&present.to_le_bytes());
                    params[0] = scrub::CE_CAPS_GRCE;
                    params[4] = 0x04;
                    params[8] = 0x04;
                    params[10] = 0x04;
                } else if key == scrub::CMD_CE_GET_CE_PCE_MASK {
                    let ce = u32::from_le_bytes(params[0..4].try_into().unwrap())
                        .saturating_sub(scrub::NV2080_ENGINE_TYPE_COPY0);
                    if sc == 3 {
                        return Some(status::NOT_SUPPORTED);
                    }
                    let mask: u32 = if gpu_id == GPU_GA {
                        match ce { 2 => 0x01, 3 => 0x02, _ => 0 }
                    } else if sc == 4 {
                        match ce { 4 => 0x03, 5 => 0x0f, _ => 0 } // COPY5 mismatches plan 0x0c
                    } else if sc == 5 {
                        match ce { 4 => 0x03, 5 => 0x00, _ => 0 } // COPY5 live 0 must stay 0
                    } else if sc == 6 {
                        match ce { 4 => 0x07, 5 => 0x0f, _ => 0 } // both mismatch -> fail closed
                    } else if gpu_id == GPU_GB1 {
                        match ce { 4 => 0x03, _ => 0 }
                    } else {
                        match ce { 5 => 0x0c, _ => 0 }
                    };
                    params[4..8].copy_from_slice(&mask.to_le_bytes());
                } else if key == ctrl_cmd::GPFIFO_GET_WORK_SUBMIT_TOKEN {
                    let tok = if gpu_id == GPU_GA {
                        (5u32 << 16) | 9
                    } else if gpu_id == GPU_GB1 || sc == 4 || sc == 5 {
                        pt::GB202_DOORBELL_TOKEN_BIT30 | (0x0du32 << 16) | 4
                    } else {
                        pt::GB202_DOORBELL_TOKEN_BIT30 | (0x0eu32 << 16) | 5
                    };
                    params[0..4].copy_from_slice(&tok.to_le_bytes());
                }
            }
            Some(nv_rs_abi::NvStatus::OK)
        }

        let _g = RealPtGuard::start();
        let pool = FakePool::install();
        crate::ce_pt::test_hooks::clear_all_for_test(0);
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
        crate::ce_pt::test_hooks::enable_mock_dma(FAKE_POOL_FB_BASE, pool.buf, pt_pool::PT_POOL_BYTES);
        let test_io = pool.buf as *mut c_void;

        // 1) GA100 on ABI 615 + root duplicate retry (0x19 -> attempt 1) + exact NV0080 bytes + 0x2a0a top
        {
            let (ss, pci) = crate::gsp_bringup::tests::test_install_fake_session_full(
                GPU_GA,
                SESS,
                GspFirmwareChipFamily::Ga100,
                ArchFamily::Ampere,
                0,
                &[],
            );
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(615);
            unsafe {
                rmapi_node::test_set_gpu_mmu_v3_override(Some(false));
                rmapi_node::test_setup_ce_pt_gpu_meta(GPU_GA, 0x2000, 0, &[], &[(11, 4), (12, 5)]);
                crate::gsp_bringup::test_set_forward_escape_hook(Some(d3_escape));
            }
            crate::ce_pt::test_hooks::set_sim_mode(1);
            SCENARIO.store(1, Ordering::SeqCst);
            ROOT_CALLS.store(0, Ordering::SeqCst);
            RPCS.lock().unwrap().clear();

            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GA, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(ROOT_CALLS.load(Ordering::SeqCst), 2, "must retry once on INSERT_DUPLICATE_NAME");
            let rpcs = RPCS.lock().unwrap().clone();
            // Verify root attempt 0 & attempt 1 handles and 0-byte params
            let roots: std::vec::Vec<_> = rpcs.iter().filter(|r| r.0 == 0x2b && r.1 == scrub::NV01_ROOT).collect();
            assert_eq!(roots.len(), 2);
            assert_eq!(roots[0].3.len(), 0);
            assert_eq!(roots[1].3.len(), 0);
            let h0 = u32::from_le_bytes(roots[0].2[0..4].try_into().unwrap());
            let h1 = u32::from_le_bytes(roots[1].2[0..4].try_into().unwrap());
            assert_eq!(h1, h0 + 1);
            // Verify NV01_DEVICE_0 0x38 bytes, deviceId=0 at [0..4], hClientShare=h1 at [4..8]
            let dev = rpcs.iter().find(|r| r.0 == 0x2b && r.1 == scrub::NV01_DEVICE_0).unwrap();
            assert_eq!(dev.3.len(), 0x38);
            assert_eq!(u32::from_le_bytes(dev.3[0..4].try_into().unwrap()), 0);
            assert_eq!(u32::from_le_bytes(dev.3[4..8].try_into().unwrap()), h1);
            // Verify GA100 sends 0x2a0a (NOT 0x2a0b) with 136-byte control top block
            let caps_call = rpcs.iter().find(|r| r.0 == 0x2a && r.1 == scrub::CMD_CE_GET_ALL_CAPS).unwrap();
            assert_eq!(u32::from_le_bytes(caps_call.2[0x18..0x1c].try_into().unwrap()), 136);
            assert!(!rpcs.iter().any(|r| r.0 == 0x2a && r.1 == CMD_CE_GET_ALL_PHYSICAL_CAPS));
            // Verify ABI 615 TSG (0x1c) and Channel (0x178) sizes
            assert_eq!(rpcs.iter().find(|r| r.0 == 0x2b && r.1 == scrub::KEPLER_CHANNEL_GROUP_A).unwrap().3.len(), 0x1c);
            assert_eq!(rpcs.iter().find(|r| r.0 == 0x2b && r.1 == scrub::AMPERE_CHANNEL_GPFIFO_A).unwrap().3.len(), 0x178);

            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GA, SESS) });

            // Non-0x19 root error must stop immediately after 1 attempt (NO retry loop)
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GA);
            SCENARIO.store(2, Ordering::SeqCst);
            ROOT_CALLS.store(0, Ordering::SeqCst);
            rmapi_node::test_trace::clear_diags();
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GA, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::FailedConfirmed
            );
            assert_eq!(ROOT_CALLS.load(Ordering::SeqCst), 1, "non-0x19 root error must not retry");
            let d = rmapi_node::test_trace::take_diags().into_iter().find(|x| x.0 == 0x00a8).unwrap();
            assert_eq!(d.3, 0, "detail == attempt == 0");

            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
            crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss, pci);
            crate::ce_pt::test_hooks::clear_all_for_test(0);
        }

        // 2) GB202 on ABI 615 refused at PROFILE with 0 RPCs; GB202 cached fallback, live mismatch,
        //    live 0, all-mismatch fail-closed, ce_init_failed, and 2-GPU isolation!
        {
            let (ss1, pci1) = crate::gsp_bringup::tests::test_install_fake_session_full(
                GPU_GB1,
                SESS,
                GspFirmwareChipFamily::Gb20x,
                ArchFamily::Blackwell2,
                0x1b2a_1000,
                &[],
            );
            let (ss2, pci2) = crate::gsp_bringup::tests::test_install_fake_session_full(
                GPU_GB2,
                SESS,
                GspFirmwareChipFamily::Gb20x,
                ArchFamily::Blackwell2,
                0x1b2a_1000,
                &[],
            );
            rmapi_node::test_set_gpu_mmu_v3_override(Some(true));
            crate::gsp_bringup::test_set_forward_escape_hook(Some(d3_escape));

            // GB202 on ABI 615 -> refused at PROFILE with 0 RPCs
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(615);
            RPCS.lock().unwrap().clear();
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB1, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::FailedConfirmed
            );
            assert!(RPCS.lock().unwrap().is_empty(), "GB202 on ABI 615 must send 0 RPCs");
            crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
            crate::ce_pt::test_hooks::clear_all_for_test(0);

            // Install GB202 meta for GPU_GB2 with COPY4=0x03, COPY5=0x0c
            unsafe {
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(
                    1,
                    GPU_GB2,
                    0x2000,
                    0xce,
                    false,
                    &[(4, 0x03), (5, 0x0c)],
                    &[(13, 0x0d), (14, 0x0e)],
                );
            }

            // 2a) Live 0x2a02 fails -> cached fallback selects COPY5 (0x0c)
            SCENARIO.store(3, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB2), Some((5, 0x0c)));
            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GB2, SESS) });
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB2);

            // 2b) Live 0x2a02 mismatches plan on COPY5 -> rejects COPY5, picks COPY4 (0x03)
            SCENARIO.store(4, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB2), Some((4, 0x03)));
            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GB2, SESS) });
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB2);

            // 2c) Live 0x2a02 returns OK with 0 on COPY5 -> stays 0 (no cache fallback), picks COPY4 (0x03)
            SCENARIO.store(5, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB2), Some((4, 0x03)));
            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GB2, SESS) });
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB2);

            // 2d) Both COPY4 & COPY5 mismatch -> fails closed at CE_SELECT (never COPY2)
            SCENARIO.store(6, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::FailedConfirmed
            );
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB2);

            // 2e) ce_init_failed=true fails closed with 0 caps RPCs
            unsafe {
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(
                    1,
                    GPU_GB2,
                    0x2000,
                    0xce,
                    true,
                    &[(4, 0x03), (5, 0x0c)],
                    &[(13, 0x0d), (14, 0x0e)],
                );
            }
            SCENARIO.store(0, Ordering::SeqCst);
            RPCS.lock().unwrap().clear();
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::FailedConfirmed
            );
            assert!(
                !RPCS.lock().unwrap().iter().any(|r| r.0 == 0x2a && r.1 == CMD_CE_GET_ALL_PHYSICAL_CAPS),
                "ce_init_failed must skip 0x2a0b RPC"
            );
            crate::ce_pt::test_hooks::clear_all_for_test(GPU_GB2);

            // 2f) Multi-GPU isolation: GPU_GB1 has COPY4=0x03 only, GPU_GB2 has COPY5=0x0c only
            unsafe {
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(
                    0,
                    GPU_GB1,
                    0x2000,
                    0xee, // COPY5 stubbed on GPU_GB1, COPY4 live
                    false,
                    &[(4, 0x03)],
                    &[(13, 0x0d)],
                );
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(
                    1,
                    GPU_GB2,
                    0x2000,
                    0xde, // COPY4 stubbed on GPU_GB2, COPY5 live
                    false,
                    &[(5, 0x0c)],
                    &[(14, 0x0e)],
                );
            }
            SCENARIO.store(0, Ordering::SeqCst);
            crate::ce_pt::test_hooks::set_sim_mode(1);
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB1, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(
                unsafe { crate::ce_pt::init_for_pool(GPU_GB2, SESS, FAKE_POOL_FB_BASE, test_io) },
                crate::ce_pt::InitOutcome::Ready
            );
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB1), Some((4, 0x03)));
            assert_eq!(crate::ce_pt::test_hooks::engine_ce(GPU_GB2), Some((5, 0x0c)));
            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GB1, SESS) });
            assert!(unsafe { crate::ce_pt::teardown_for_pool(GPU_GB2, SESS) });

            crate::gsp_bringup::test_set_forward_escape_hook(None);
            rmapi_node::test_set_gpu_mmu_v3_override(None);
            unsafe {
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(0, 0, 0, 0, false, &[], &[]);
                rmapi_node::test_setup_ce_pt_gpu_meta_slot(1, 0, 0, 0, false, &[], &[]);
            }
            crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss1, pci1);
            crate::gsp_bringup::tests::test_retire_fake_ga100_session(ss2, pci2);
        }

        let _ = crate::ce_pt::test_hooks::disable_and_free_mock_dma();
        crate::ce_pt::test_hooks::clear_all_for_test(0);
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
    }

    #[test]
    fn mmu_v3_bar1_p2p_maps_512m_2m_64k_4k_sys_coh_ptes() {
        let _g = RealPtGuard::start();
        let mut t = SysmemPageTree::new();
        assert!(t.init(0x77b2, 0x0100, 1, PtVidmemMode::Off));
        t.mmu_v3 = true;
        t.supports_512m = true;
        let peer_bar1 = 0x1f80_0000_0000u64;
        let kind = mmu_v3::PTE_KIND_GENERIC_MEMORY;

        // 512 MiB leaf
        let va_512m = 0x4_0000_0000u64;
        assert!(t.map_contig_range(
            va_512m,
            peer_bar1,
            PAGE_512M,
            true,
            PeerPteMode::Bar1P2pV3(mmu_v3::Aperture::SystemCoherent),
            Protection::ReadWriteAtomic,
            false,
            kind,
        ));
        assert!(t.has_live_pte_in_range_mmu_v3(va_512m, PAGE_512M));
        let (_, _, _, i1, _, _) = mmu_v3::va_indices_4k(va_512m);
        let pde1_idx = walk_v3(&t, va_512m)[2].expect("PDE1 table");
        assert_eq!(
            t.pages.as_slice()[pde1_idx].read64(u32::from(i1) * 8),
            mmu_v3::make_pte_bar1_p2p_512m_kind(
                peer_bar1,
                mmu_v3::Aperture::SystemCoherent,
                Protection::ReadWriteAtomic,
                kind,
            )
        );

        // 2M + 64K + 4K mixed
        let va_mix = 0x5_0000_0000u64;
        let pa_mix = peer_bar1 + (4u64 << 30);
        assert!(t.map_contig_range(
            va_mix,
            pa_mix,
            PAGE_2M + PAGE_64K + PAGE_4K,
            true,
            PeerPteMode::Bar1P2pV3(mmu_v3::Aperture::SystemCoherent),
            Protection::ReadWrite,
            false,
            kind,
        ));
        let (_, _, _, _, i0_2m, _) = mmu_v3::va_indices_4k(va_mix);
        let pde0_idx = walk_v3(&t, va_mix)[3].expect("PDE0 table");
        assert_eq!(
            t.pages.as_slice()[pde0_idx].read64(u32::from(i0_2m) * 16),
            mmu_v3::make_pte_bar1_p2p_2m_kind(
                pa_mix,
                mmu_v3::Aperture::SystemCoherent,
                Protection::ReadWrite,
                kind,
            )
        );
        t.unmap_range(va_512m, PAGE_512M);
        t.unmap_range(va_mix, PAGE_2M + PAGE_64K + PAGE_4K);
        assert!(!t.has_live_pte_in_range_mmu_v3(va_512m, PAGE_512M));
        assert!(!t.has_live_pte_in_range_mmu_v3(va_mix, PAGE_2M + PAGE_64K + PAGE_4K));
    }
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn test_install_scrub_tree(slot: usize, gpu_id: u32, root_phys: u64, root_cpu: usize) {
    let tree = unsafe { &mut *ptr::addr_of_mut!(SCRUB_PAGE_TREES[slot]) };
    tree.active = true;
    tree.gpu_id = gpu_id;
    tree.root_phys = root_phys;
    let root_page = PtPage::new(root_phys, root_cpu as *mut c_void, u32::MAX, 0, 0, false);
    assert!(tree.pages.push(root_page).is_some());
    assert!(tree.record_ext_map(ExternalMapRef {
        base: 0x40_0000,
        length: 0x1_0000,
        is_video: true,
        gpu_cached: false,
        gpu_id,
        backing: 0xdd01,
    }));
}
