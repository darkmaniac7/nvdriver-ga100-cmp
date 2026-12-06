//! Video-memory page-table pool of the `nvidia_rs.ko` UVM page trees (module parameter
//! `uvm_pt_vidmem=0|1|2`, default `0`).
//!
//! Stock 580.178.04 nvidia-uvm places page tables in vidmem by default and falls back to
//! sysmem per directory when a vidmem allocation fails (`uvm_mmu.c` `page_tree_set_location`,
//! `allocate_directory`), so one tree can mix both apertures; each PDE names its own child's
//! aperture (`uvm_volta_mmu.c` `single_pde_volta`, `small_half_pde_volta`).
//!
//! Mode selection:
//! - `0` ([`PtVidmemMode::Off`]): sysmem page tables only (baseline).
//! - `1` ([`PtVidmemMode::VidmemVolatile`]): VRAM pool with `VOL=1` on vidmem PDEs (matching
//!   stock UVM `single_pde_volta` / `small_half_pde_volta`).
//! - `2` ([`PtVidmemMode::VidmemL2Cached`]): VRAM pool with `VOL=0` (GPU L2-cached) on vidmem
//!   PDEs (matching stock RM `gmmu_walk.c:759` / `memdescGetVolatility`); sysmem fallback PDEs
//!   always retain `VOL=1`.
//! - `3` ([`PtVidmemRequest::Auto`]): one of the above per GPU session, chosen at pool creation
//!   by [`resolve_auto`] (0 under a hypervisor, on a slow BAR1 store or a failed canary). Under
//!   a hypervisor nothing is carved or probed for it unless `bar1_store_probe=1`
//!   ([`auto_probes`]).
//! - `4` ([`PtVidmemRequest::AutoGa100`]): as `3`, chosen by [`resolve_auto_median`]: `1` only on
//!   bare-metal GA100 whose median BAR1 store round is at most [`AUTO_MAX_STORE_NS`] per store,
//!   else `0` (any other chip, GB202 included, even when a hypervisor hides its CPUID bit).
//!   Only GA100 on bare metal is carved and probed unless `bar1_store_probe=1`
//!   ([`auto_median_probes`]).
//!
//! With `uvm_pt_4k_sysmem=1` ([`page_from_pool`]) a pool tree keeps its 4 KiB leaf tables and
//! its split tables (made when a 2 MiB or 512 MiB leaf is split) in sysmem, and only its other
//! directories and its 64 KiB tables in the pool.
//!
//! The kernel side takes ONE contiguous FB chunk per GPU from the CPU-RM FB allocator (it has
//! only 256 slots) and carves it into 4 KiB page-table pages with [`PtPageBitmap`]. This module
//! holds the host-testable bookkeeping only; mapping and CPU access live in the kernel crate.

/// One page-table page (PDE3/PDE2/PDE1/PDE0/PTE tables are all 4 KiB in MMU v2).
pub const PT_PAGE_BYTES: u64 = 0x1000;
/// FB chunk taken per GPU on first use.
pub const PT_POOL_BYTES: u64 = 64 << 20;
/// Alignment requested for the chunk.
pub const PT_POOL_ALIGN: u64 = 2 << 20;
/// Page-table pages in one chunk.
pub const PT_POOL_PAGES: u32 = (PT_POOL_BYTES / PT_PAGE_BYTES) as u32;

const WORDS: usize = (PT_POOL_PAGES as usize) / 64;

/// Runtime mode selected by the `uvm_pt_vidmem` module parameter (`0|1|2`, default `0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PtVidmemMode {
    /// `0`: sysmem page tables only (exact baseline).
    Off = 0,
    /// `1`: VRAM pool with `VOL=1` on vidmem PDEs (stock UVM `single_pde_volta`).
    VidmemVolatile = 1,
    /// `2`: VRAM pool with `VOL=0` (GPU L2-cached) on vidmem PDEs (stock RM `gmmu_walk.c`).
    VidmemL2Cached = 2,
}

impl PtVidmemMode {
    /// Decodes the raw `uint` module parameter. Values outside `0..=2` fall back to `Off`.
    #[inline]
    pub const fn from_param(raw: u32) -> Self {
        match raw {
            1 => Self::VidmemVolatile,
            2 => Self::VidmemL2Cached,
            _ => Self::Off,
        }
    }

    /// `true` for modes that use the per-GPU VRAM page-table pool (`1` or `2`).
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// `VOL` bit to encode on a PDE pointing at a child page (`child_is_video`).
    /// Sysmem children are always `VOL=1` so the GMMU snoops host RAM coherently; vidmem
    /// children are `VOL=0` (GPU L2-cached) in mode `2` and `VOL=1` in mode `1`.
    #[inline]
    pub const fn pde_is_volatile(self, child_is_video: bool) -> bool {
        !child_is_video || !matches!(self, Self::VidmemL2Cached)
    }
}

/// Raw `uvm_pt_vidmem` value of the auto mode.
pub const PT_VIDMEM_AUTO: u32 = 3;

/// Raw `uvm_pt_vidmem` value of the bare-metal GA100 median auto mode.
pub const PT_VIDMEM_AUTO_GA100: u32 = 4;

/// What the `uvm_pt_vidmem` module parameter asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtVidmemRequest {
    /// `0`, `1` or `2`: that mode, exactly as before (values above `4` decode to `Off`).
    Fixed(PtVidmemMode),
    /// `3`: [`resolve_auto`] picks the mode once per GPU session, at pool creation.
    Auto,
    /// `4`: [`resolve_auto_median`] picks the mode once per GPU session, at pool creation.
    AutoGa100,
}

impl PtVidmemRequest {
    #[inline]
    pub const fn from_param(raw: u32) -> Self {
        if raw == PT_VIDMEM_AUTO {
            Self::Auto
        } else if raw == PT_VIDMEM_AUTO_GA100 {
            Self::AutoGa100
        } else {
            Self::Fixed(PtVidmemMode::from_param(raw))
        }
    }

    /// `3` or `4`: the mode is decided at pool creation.
    #[inline]
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto | Self::AutoGa100)
    }
}

/// `uvm_pt_4k_sysmem` (`0|1`, default `0`): `1` keeps 4 KiB leaf tables and split tables in
/// sysmem while the other directories and the 64 KiB tables come from the VRAM pool. Other
/// values are `0`.
#[inline]
pub const fn leaf_4k_sysmem_from_param(raw: u32) -> bool {
    raw == 1
}

/// Whether a page-table page comes from the VRAM pool: the tree draws from one, and the page is
/// not a 4 KiB leaf table kept in sysmem by `uvm_pt_4k_sysmem`. `leaf_4k` must be decided with
/// the tree's own level numbering (the F1 class of bug); a page whose level is not known yet (a
/// split table) counts as a 4 KiB leaf.
#[inline]
pub const fn page_from_pool(tree_on_pool: bool, leaf_4k: bool, leaf_4k_sysmem: bool) -> bool {
    tree_on_pool && !(leaf_4k && leaf_4k_sysmem)
}

/// Whether a page-table sync must drain the write-combining buffers and read the pool mapping
/// back. Without `uvm_pt_4k_sysmem`: always, as before. With it: only when a store reached the
/// pool (`pool_writes`, monotonic) after its last drain (`flushed_at`); stores to sysmem pages
/// need no BAR1 read-back, as with `uvm_pt_vidmem=0`.
#[inline]
pub const fn pool_flush_needed(leaf_4k_sysmem: bool, pool_writes: u64, flushed_at: u64) -> bool {
    !leaf_4k_sysmem || pool_writes != flushed_at
}

/// Qword stores in one timed round of the auto probe (8 pool pages, one `writeq` each).
pub const AUTO_PROBE_STORES: u32 = 4096;
/// Timed rounds of the auto probe; the fastest counts, since a preemption can only slow one.
pub const AUTO_PROBE_ROUNDS: u32 = 3;
/// Above this many ns per BAR1 store the auto mode keeps sysmem page tables. Measured: 6.6-6.9 ns
/// on bare-metal GA100, 410-490 ns in an ESXi hypervisor guest; 20 to 50 separates them.
pub const AUTO_MAX_STORE_NS: u64 = 20;
/// The mode auto picks when nothing rules the pool out: stock-faithful `VOL=1` on bare-metal
/// GA100 (single-GPU Raptor Lake bench).
pub const AUTO_TARGET: PtVidmemMode = PtVidmemMode::VidmemVolatile;

/// The auto mode's BAR1 probe of a fresh pool chunk, through its write-combined mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoProbe {
    /// A chunk was allocated and mapped, and the probe ran on it.
    pub ran: bool,
    /// No chunk was carved because the probe was not wanted ([`auto_probes`]: a hypervisor
    /// without `bar1_store_probe=1`), as opposed to a chunk that could not be had.
    pub skipped: bool,
    /// Stores in each timed round.
    pub stores: u32,
    /// Fastest round in ns, each closed by a write-combining drain and a BAR1 read-back.
    pub best_ns: u64,
    /// A pattern written through the mapping read back unchanged.
    pub canary_ok: bool,
}

impl AutoProbe {
    /// The probe [`auto_probes`] leaves out: nothing carved, written or timed.
    pub const SKIPPED: Self = Self {
        ran: false,
        skipped: true,
        stores: 0,
        best_ns: 0,
        canary_ok: false,
    };
}

/// Why the auto mode resolved to `0` (bits of [`AutoDecision::reasons`]).
pub mod auto_reason {
    /// The CPU reports a hypervisor (e.g., an ESXi guest): BAR1 stores cost 0.4-0.5 us there.
    pub const HYPERVISOR: u32 = 1 << 0;
    /// No probe result: no chunk, no BAR1 window or no mapping.
    pub const NO_PROBE: u32 = 1 << 1;
    /// The canary did not read back through BAR1.
    pub const CANARY: u32 = 1 << 2;
    /// More than [`super::AUTO_MAX_STORE_NS`] ns per store.
    pub const SLOW_STORE: u32 = 1 << 3;
    /// Not probed by design ([`super::AutoProbe::SKIPPED`]): under a hypervisor without
    /// `bar1_store_probe=1` no chunk is carved and no BAR1 store is made for the decision.
    /// With `uvm_pt_vidmem=4`, also on any chip but GA100 ([`super::auto_median_probes`]).
    pub const SKIPPED: u32 = 1 << 4;
    /// `uvm_pt_vidmem=4` only: the GPU's GSP-RM session is not GA100.
    pub const NOT_GA100: u32 = 1 << 5;
}

/// Whether the auto mode carves and probes a chunk before it decides: always on bare metal;
/// under a hypervisor only with `bar1_store_probe=1`. A hypervisor alone already decides `0`, so
/// there a probe would only cost every GSP session a 16 MiB carve and about 16k BAR1 stores
/// (about 7.5 ms at 0.41-0.49 us per store in an ESXi hypervisor guest) under both driver locks.
#[inline]
pub const fn auto_probes(hypervisor: bool, bar1_store_probe: bool) -> bool {
    !hypervisor || bar1_store_probe
}

/// Result of [`resolve_auto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoDecision {
    pub mode: PtVidmemMode,
    /// [`auto_reason`] bits; non-zero exactly when `mode` is `Off`.
    pub reasons: u32,
}

/// Section 1 note 2 of the optimization wave plan: auto resolves to `0` under any hypervisor,
/// without a probe result, when the canary fails, or above [`AUTO_MAX_STORE_NS`] ns per store;
/// otherwise to [`AUTO_TARGET`]. Every reason that applies is reported; a probe left out by
/// design ([`AutoProbe::SKIPPED`]) reads [`auto_reason::SKIPPED`] instead of
/// [`auto_reason::NO_PROBE`].
#[inline]
pub const fn resolve_auto(hypervisor: bool, probe: AutoProbe) -> AutoDecision {
    let mut reasons = 0u32;
    if hypervisor {
        reasons |= auto_reason::HYPERVISOR;
    }
    if !probe.ran || probe.stores == 0 {
        reasons |= if probe.skipped && !probe.ran {
            auto_reason::SKIPPED
        } else {
            auto_reason::NO_PROBE
        };
    } else {
        if !probe.canary_ok {
            reasons |= auto_reason::CANARY;
        }
        if probe.best_ns > AUTO_MAX_STORE_NS * probe.stores as u64 {
            reasons |= auto_reason::SLOW_STORE;
        }
    }
    AutoDecision {
        mode: if reasons == 0 {
            AUTO_TARGET
        } else {
            PtVidmemMode::Off
        },
        reasons,
    }
}

/// Timed rounds of the `uvm_pt_vidmem=4` probe (each [`AUTO_PROBE_STORES`] stores); their
/// median counts ([`median_round_ns`]), so one preempted or one lucky round decides nothing.
pub const AUTO_MEDIAN_ROUNDS: u32 = 5;
/// The mode `uvm_pt_vidmem=4` picks when nothing rules the pool out: stock-faithful `VOL=1`.
pub const AUTO_GA100_TARGET: PtVidmemMode = PtVidmemMode::VidmemVolatile;

/// The `uvm_pt_vidmem=4` BAR1 probe of a fresh pool chunk: every round's time, then the
/// canary of [`AutoProbe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MedianProbe {
    /// A chunk was allocated and mapped, and the probe ran on it.
    pub ran: bool,
    /// Not probed by design ([`auto_median_probes`]), as opposed to no chunk to probe.
    pub skipped: bool,
    /// Stores in each timed round.
    pub stores: u32,
    /// ns of each round, closed by a write-combining drain and a BAR1 read-back; the first
    /// `rounds_run` count.
    pub round_ns: [u64; AUTO_MEDIAN_ROUNDS as usize],
    /// Rounds timed (at most [`AUTO_MEDIAN_ROUNDS`]).
    pub rounds_run: u32,
    /// A pattern written through the mapping read back unchanged.
    pub canary_ok: bool,
}

impl MedianProbe {
    /// The probe [`auto_median_probes`] leaves out: nothing carved, written or timed.
    pub const SKIPPED: Self = Self {
        ran: false,
        skipped: true,
        stores: 0,
        round_ns: [0; AUTO_MEDIAN_ROUNDS as usize],
        rounds_run: 0,
        canary_ok: false,
    };

    /// No probe result: no chunk, no BAR1 window or no mapping.
    pub const NONE: Self = Self { skipped: false, ..Self::SKIPPED };

    /// The rounds that were timed.
    #[inline]
    pub fn rounds(&self) -> &[u64] {
        let n = (self.rounds_run as usize).min(self.round_ns.len());
        &self.round_ns[..n]
    }

    /// Median round in ns ([`median_round_ns`]); 0 without a timed round.
    #[inline]
    pub fn median_ns(&self) -> u64 {
        median_round_ns(self.rounds()).unwrap_or(0)
    }

    /// Fastest round in ns; 0 without a timed round.
    #[inline]
    pub fn best_ns(&self) -> u64 {
        let mut best = None;
        for &ns in self.rounds() {
            best = Some(best.map_or(ns, |b: u64| b.min(ns)));
        }
        best.unwrap_or(0)
    }
}

/// Median of `rounds`, the upper one of an even count (the slower, so the 20 ns line is never
/// met by averaging down); `None` for no rounds. No sort and no indexing: for each value, how
/// many lie below it and how many equal it say whether it holds rank `len / 2`.
#[inline]
pub fn median_round_ns(rounds: &[u64]) -> Option<u64> {
    let rank = rounds.len() / 2;
    for &x in rounds {
        let mut below = 0usize;
        let mut equal = 0usize;
        for &y in rounds {
            if y < x {
                below += 1;
            } else if y == x {
                equal += 1;
            }
        }
        if below <= rank && rank < below + equal {
            return Some(x);
        }
    }
    None
}

/// Whether `uvm_pt_vidmem=4` carves and probes a chunk before it decides: on bare-metal GA100;
/// elsewhere (a hypervisor, or any other chip, which decide `0` anyway) only with
/// `bar1_store_probe=1`, so non-GA100 chips make no 16 MiB carve and no BAR1 store for it.
#[inline]
pub const fn auto_median_probes(ga100: bool, hypervisor: bool, bar1_store_probe: bool) -> bool {
    (ga100 && !hypervisor) || bar1_store_probe
}

/// The `uvm_pt_vidmem=4` rule: [`AUTO_GA100_TARGET`] only on bare-metal
/// GA100 (`ga100`: the GPU's GSP-RM session is GA100) whose canary read back and whose median
/// round ([`median_round_ns`]) is at most [`AUTO_MAX_STORE_NS`] per store; else `Off`. The chip
/// check keeps non-GA100 GPUs at `0` even where a hypervisor bit is hidden and a round reads
/// under 20 ns. Every reason that applies is reported, as by [`resolve_auto`].
#[inline]
pub fn resolve_auto_median(ga100: bool, hypervisor: bool, probe: &MedianProbe) -> AutoDecision {
    let mut reasons = 0u32;
    if hypervisor {
        reasons |= auto_reason::HYPERVISOR;
    }
    if !ga100 {
        reasons |= auto_reason::NOT_GA100;
    }
    match median_round_ns(probe.rounds()) {
        Some(median) if probe.ran && probe.stores != 0 => {
            if !probe.canary_ok {
                reasons |= auto_reason::CANARY;
            }
            if median > AUTO_MAX_STORE_NS * probe.stores as u64 {
                reasons |= auto_reason::SLOW_STORE;
            }
        }
        _ => {
            reasons |= if probe.skipped && !probe.ran {
                auto_reason::SKIPPED
            } else {
                auto_reason::NO_PROBE
            };
        }
    }
    AutoDecision {
        mode: if reasons == 0 {
            AUTO_GA100_TARGET
        } else {
            PtVidmemMode::Off
        },
        reasons,
    }
}

/// `uvm_pt_vidmem_resolved` at module load: the explicit mode (values above `4` read `0`); for
/// auto (`3` or `4`), `0` under a hypervisor (known before any probe), else the raw value
/// ([`PT_VIDMEM_AUTO`] or [`PT_VIDMEM_AUTO_GA100`]) until the first pool decision of the load
/// replaces it (with `4`, the chip is known only then). The module sets that value in C, before
/// any Rust runs (`nv_rs_uvm_pt_resolved_at_load`, kernel-open/nvidia/uvm_pt_mode.h);
/// tests/uvm-pt-mode holds the two rules together.
#[inline]
pub const fn resolved_at_load(raw: u32, hypervisor: bool) -> u32 {
    match PtVidmemRequest::from_param(raw) {
        PtVidmemRequest::Fixed(mode) => mode as u32,
        PtVidmemRequest::Auto | PtVidmemRequest::AutoGa100 => {
            if hypervisor {
                0
            } else {
                raw
            }
        }
    }
}

/// Whether a load with `uvm_pt_vidmem=raw` can hold a page-table pool chunk, so that every GSP
/// teardown path must retire it: a VRAM mode or auto, or the `fb_carve_top_down` placebo at
/// `uvm_pt_vidmem=0` (`carve_top_down`: that parameter is 1). The C module returns early from
/// its pool shutdown where this is `false` (`nv_rs_uvm_pt_pool_possible`,
/// kernel-open/nvidia/uvm_pt_mode.h); tests/uvm-pt-mode holds the two rules together, and the
/// kernel crate's tests hold this one against pool creation.
#[inline]
pub const fn pool_possible(raw: u32, carve_top_down: bool) -> bool {
    carve_top_down
        || !matches!(
            PtVidmemRequest::from_param(raw),
            PtVidmemRequest::Fixed(PtVidmemMode::Off)
        )
}

/// Allocation bitmap of one chunk (`PT_POOL_PAGES` bits, 2048 bytes).
///
/// Kernel callers keep it in a static and use it in place: it is never moved or returned by
/// value (a 0.5 KiB copy would be lowered to `memcpy`).
pub struct PtPageBitmap {
    words: [u64; WORDS],
    in_use: u32,
    /// Word the last allocation came from; the next search starts there.
    next_word: u32,
}

impl PtPageBitmap {
    pub const fn new() -> Self {
        Self {
            words: [0; WORDS],
            in_use: 0,
            next_word: 0,
        }
    }

    /// Marks every page free.
    pub fn reset(&mut self) {
        let mut i = 0usize;
        while i < WORDS {
            // black_box: keep this a word loop rather than a `memset` call in the kernel.
            self.words[i] = core::hint::black_box(0);
            i += 1;
        }
        self.in_use = 0;
        self.next_word = 0;
    }

    /// Takes a free page and returns its index, or `None` when every page is in use.
    pub fn alloc(&mut self) -> Option<u32> {
        if self.in_use >= PT_POOL_PAGES {
            return None;
        }
        let start = (self.next_word as usize) % WORDS;
        let mut n = 0usize;
        while n < WORDS {
            let w = (start + n) % WORDS;
            let word = self.words[w];
            if word != u64::MAX {
                let bit = (!word).trailing_zeros();
                self.words[w] = word | (1u64 << bit);
                self.in_use += 1;
                self.next_word = w as u32;
                return Some((w as u32) * 64 + bit);
            }
            n += 1;
        }
        None
    }

    /// Returns page `index` to the pool. `false` (and no change) for an index outside the
    /// pool or a page that is not allocated.
    pub fn free(&mut self, index: u32) -> bool {
        if index >= PT_POOL_PAGES {
            return false;
        }
        let w = (index / 64) as usize;
        let bit = 1u64 << (index % 64);
        if self.words[w] & bit == 0 {
            return false;
        }
        self.words[w] &= !bit;
        self.in_use -= 1;
        true
    }

    pub fn is_allocated(&self, index: u32) -> bool {
        index < PT_POOL_PAGES && self.words[(index / 64) as usize] & (1u64 << (index % 64)) != 0
    }

    /// Pages currently allocated.
    pub const fn in_use(&self) -> u32 {
        self.in_use
    }
}

impl Default for PtPageBitmap {
    fn default() -> Self {
        Self::new()
    }
}

/// FB address of page `index` of the chunk at `base`.
pub const fn page_addr(base: u64, index: u32) -> u64 {
    base + (index as u64) * PT_PAGE_BYTES
}

/// Index of the page at FB address `addr` in the chunk at `base`; `None` unless `addr` is a
/// page boundary inside the chunk.
pub const fn page_index(base: u64, addr: u64) -> Option<u32> {
    if addr < base || (addr - base) % PT_PAGE_BYTES != 0 {
        return None;
    }
    let index = (addr - base) / PT_PAGE_BYTES;
    if index >= PT_POOL_PAGES as u64 {
        None
    } else {
        Some(index as u32)
    }
}

/// `true` when `[offset, offset + size)` is non-empty and lies inside a BAR1 aperture of
/// `bar1_size` bytes (physical-mode BAR1: BAR1 offset X addresses FB byte X).
pub const fn fits_bar1(offset: u64, size: u64, bar1_size: u64) -> bool {
    match offset.checked_add(size) {
        Some(end) => size != 0 && end <= bar1_size,
        None => false,
    }
}

/// Whether a new UVM page tree draws its page-table pages from the vidmem pool. With the
/// module parameter off (`PtVidmemMode::Off`) this is `false` whatever else holds, and the tree
/// is built exactly as before (sysmem pages, `SYSTEM_COHERENT` PDEs, root registered as
/// `SYSMEM_COH`).
pub const fn tree_uses_vidmem(mode: PtVidmemMode, gpu_id: u32, gsp_session: bool) -> bool {
    mode.is_enabled() && gpu_id != 0 && gsp_session
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry() {
        assert_eq!(PT_POOL_PAGES, 16384);
        assert_eq!(WORDS, 256);
        assert_eq!(core::mem::size_of::<[u64; WORDS]>(), 2048);
        assert_eq!(PT_POOL_BYTES % PT_POOL_ALIGN, 0);
    }

    #[test]
    fn mode_decode_and_pde_volatility() {
        assert_eq!(PtVidmemMode::from_param(0), PtVidmemMode::Off);
        assert_eq!(PtVidmemMode::from_param(1), PtVidmemMode::VidmemVolatile);
        assert_eq!(PtVidmemMode::from_param(2), PtVidmemMode::VidmemL2Cached);
        assert_eq!(PtVidmemMode::from_param(3), PtVidmemMode::Off);
        assert_eq!(PtVidmemMode::from_param(u32::MAX), PtVidmemMode::Off);

        assert!(!PtVidmemMode::Off.is_enabled());
        assert!(PtVidmemMode::VidmemVolatile.is_enabled());
        assert!(PtVidmemMode::VidmemL2Cached.is_enabled());

        // Sysmem fallback children always stay VOL=1 in every mode.
        assert!(PtVidmemMode::Off.pde_is_volatile(false));
        assert!(PtVidmemMode::VidmemVolatile.pde_is_volatile(false));
        assert!(PtVidmemMode::VidmemL2Cached.pde_is_volatile(false));
        // Vidmem children are VOL=1 in mode 1 and VOL=0 (L2-cached) in mode 2.
        assert!(PtVidmemMode::Off.pde_is_volatile(true));
        assert!(PtVidmemMode::VidmemVolatile.pde_is_volatile(true));
        assert!(!PtVidmemMode::VidmemL2Cached.pde_is_volatile(true));
    }

    #[test]
    fn alloc_hands_out_every_page_once_then_exhausts() {
        let mut bm = PtPageBitmap::new();
        let mut seen = [false; PT_POOL_PAGES as usize];
        for n in 0..PT_POOL_PAGES {
            let i = bm.alloc().expect("page");
            assert!(i < PT_POOL_PAGES);
            assert!(!seen[i as usize], "page {i} handed out twice");
            seen[i as usize] = true;
            assert!(bm.is_allocated(i));
            assert_eq!(bm.in_use(), n + 1);
        }
        assert_eq!(bm.alloc(), None);
        assert_eq!(bm.in_use(), PT_POOL_PAGES);
    }

    #[test]
    fn free_validates_and_pages_come_back() {
        let mut bm = PtPageBitmap::new();
        while bm.alloc().is_some() {}
        assert!(bm.free(5));
        assert!(!bm.free(5), "double free");
        assert!(!bm.free(PT_POOL_PAGES), "out of range");
        assert!(!bm.free(u32::MAX));
        assert_eq!(bm.in_use(), PT_POOL_PAGES - 1);
        assert!(!bm.is_allocated(5));
        assert_eq!(bm.alloc(), Some(5));
        assert_eq!(bm.alloc(), None);
        assert!(bm.free(4095));
        assert!(bm.free(64));
        let a = bm.alloc().unwrap();
        let b = bm.alloc().unwrap();
        assert!((a == 64 && b == 4095) || (a == 4095 && b == 64));
    }

    #[test]
    fn free_on_empty_pool_is_refused() {
        let mut bm = PtPageBitmap::new();
        assert!(!bm.free(0));
        assert_eq!(bm.in_use(), 0);
        assert_eq!(bm.alloc(), Some(0));
        assert_eq!(bm.alloc(), Some(1));
        assert!(bm.free(0));
        assert_eq!(bm.alloc(), Some(0));
    }

    #[test]
    fn reset_frees_everything() {
        let mut bm = PtPageBitmap::new();
        for _ in 0..1000 {
            bm.alloc().unwrap();
        }
        bm.reset();
        assert_eq!(bm.in_use(), 0);
        assert!(!bm.is_allocated(0));
        assert!(!bm.is_allocated(999));
        assert_eq!(bm.alloc(), Some(0));
    }

    #[test]
    fn page_addresses_round_trip() {
        let base = 0x4_0020_0000u64;
        assert_eq!(page_addr(base, 0), base);
        assert_eq!(page_addr(base, PT_POOL_PAGES - 1), base + PT_POOL_BYTES - PT_PAGE_BYTES);
        for i in [0u32, 1, 63, 64, 2048, 4095, 8192, PT_POOL_PAGES - 1] {
            assert_eq!(page_index(base, page_addr(base, i)), Some(i));
        }
        assert_eq!(page_index(base, base - PT_PAGE_BYTES), None);
        assert_eq!(page_index(base, base + 8), None);
        assert_eq!(page_index(base, base + PT_POOL_BYTES), None);
        assert_eq!(page_index(base, u64::MAX & !0xfff), None);
    }

    #[test]
    fn bar1_window_check() {
        let bar1 = 32u64 << 30;
        assert!(fits_bar1(0x20_0000, PT_POOL_BYTES, bar1));
        assert!(fits_bar1(bar1 - PT_POOL_BYTES, PT_POOL_BYTES, bar1));
        assert!(!fits_bar1(bar1 - PT_POOL_BYTES + 0x1000, PT_POOL_BYTES, bar1));
        assert!(!fits_bar1(u64::MAX - 0xfff, PT_POOL_BYTES, u64::MAX));
        assert!(!fits_bar1(0, 0, bar1));
        assert!(!fits_bar1(0, PT_POOL_BYTES, 0));
    }

    #[test]
    fn request_decode_keeps_0_1_2_and_adds_auto_at_3() {
        assert_eq!(PtVidmemRequest::from_param(0), PtVidmemRequest::Fixed(PtVidmemMode::Off));
        assert_eq!(
            PtVidmemRequest::from_param(1),
            PtVidmemRequest::Fixed(PtVidmemMode::VidmemVolatile)
        );
        assert_eq!(
            PtVidmemRequest::from_param(2),
            PtVidmemRequest::Fixed(PtVidmemMode::VidmemL2Cached)
        );
        assert_eq!(PtVidmemRequest::from_param(3), PtVidmemRequest::Auto);
        assert_eq!(PtVidmemRequest::from_param(4), PtVidmemRequest::AutoGa100);
        assert_eq!(PT_VIDMEM_AUTO_GA100, 4);
        for raw in [5u32, 7, 0x100, u32::MAX] {
            assert_eq!(PtVidmemRequest::from_param(raw), PtVidmemRequest::Fixed(PtVidmemMode::Off));
        }
        // The plain mode decode is unchanged: 3 and 4 are not modes of their own.
        assert_eq!(PtVidmemMode::from_param(3), PtVidmemMode::Off);
        assert_eq!(PtVidmemMode::from_param(4), PtVidmemMode::Off);
        for raw in [0u32, 1, 2, 5, u32::MAX] {
            assert!(!PtVidmemRequest::from_param(raw).is_auto(), "raw {raw}");
        }
        assert!(PtVidmemRequest::from_param(3).is_auto());
        assert!(PtVidmemRequest::from_param(4).is_auto());
    }

    #[test]
    fn leaf_placement_sends_only_4k_leaves_of_pool_trees_to_sysmem() {
        assert!(!leaf_4k_sysmem_from_param(0));
        assert!(leaf_4k_sysmem_from_param(1));
        assert!(!leaf_4k_sysmem_from_param(2));
        assert!(!leaf_4k_sysmem_from_param(u32::MAX));
        for leaf_4k in [false, true] {
            for hybrid in [false, true] {
                // A sysmem-only tree never takes pool pages.
                assert!(!page_from_pool(false, leaf_4k, hybrid));
            }
            // Parameter off: every page of a pool tree comes from the pool, as before.
            assert!(page_from_pool(true, leaf_4k, false));
        }
        assert!(page_from_pool(true, false, true), "directories stay in the pool");
        assert!(!page_from_pool(true, true, true), "4 KiB leaves go to sysmem");
    }

    #[test]
    fn pool_flush_is_skipped_only_for_leaf_sysmem_trees_with_no_pool_store_since_the_drain() {
        for (w, f) in [(0u64, 0u64), (5, 5), (5, 4), (u64::MAX, 0)] {
            assert!(pool_flush_needed(false, w, f), "parameter off: always flush");
        }
        assert!(!pool_flush_needed(true, 0, 0));
        assert!(!pool_flush_needed(true, 77, 77));
        assert!(pool_flush_needed(true, 78, 77));
        assert!(pool_flush_needed(true, 0, 1), "any difference flushes");
    }

    fn probe(ran: bool, best_ns: u64, canary_ok: bool) -> AutoProbe {
        AutoProbe { ran, skipped: false, stores: AUTO_PROBE_STORES, best_ns, canary_ok }
    }

    #[test]
    fn auto_resolution_follows_the_plan_rule() {
        let s = u64::from(AUTO_PROBE_STORES);
        // Bare-metal GA100 profile: 6.7 ns per store, canary good.
        let ga100 = resolve_auto(false, probe(true, s * 67 / 10, true));
        assert_eq!(ga100, AutoDecision { mode: AUTO_TARGET, reasons: 0 });
        assert_eq!(AUTO_TARGET, PtVidmemMode::VidmemVolatile);
        // ESXi hypervisor guest profile: 450 ns per store; both reasons are reported.
        let guest = resolve_auto(true, probe(true, s * 450, true));
        assert_eq!(guest.mode, PtVidmemMode::Off);
        assert_eq!(guest.reasons, auto_reason::HYPERVISOR | auto_reason::SLOW_STORE);
        // A hypervisor alone resolves to 0 even with a fast probe.
        let hv = resolve_auto(true, probe(true, s * 5, true));
        assert_eq!((hv.mode, hv.reasons), (PtVidmemMode::Off, auto_reason::HYPERVISOR));
        // The 20 ns line: exactly 20 ns per store keeps the pool, anything above does not.
        assert_eq!(resolve_auto(false, probe(true, s * 20, true)).mode, AUTO_TARGET);
        let slow = resolve_auto(false, probe(true, s * 20 + 1, true));
        assert_eq!((slow.mode, slow.reasons), (PtVidmemMode::Off, auto_reason::SLOW_STORE));
        // A failed canary rules the pool out however fast the stores were.
        let bad = resolve_auto(false, probe(true, s * 6, false));
        assert_eq!((bad.mode, bad.reasons), (PtVidmemMode::Off, auto_reason::CANARY));
        // No probe (no chunk, no window, no mapping), or a probe of no stores: 0.
        let none = resolve_auto(false, probe(false, 0, true));
        assert_eq!((none.mode, none.reasons), (PtVidmemMode::Off, auto_reason::NO_PROBE));
        let empty = resolve_auto(false, AutoProbe { ran: true, skipped: false, stores: 0, best_ns: 0, canary_ok: true });
        assert_eq!(empty.reasons, auto_reason::NO_PROBE);
        // A probe left out under a hypervisor reads SKIPPED, not NO_PROBE (nothing failed).
        let guest_unprobed = resolve_auto(true, AutoProbe::SKIPPED);
        assert_eq!(
            (guest_unprobed.mode, guest_unprobed.reasons),
            (PtVidmemMode::Off, auto_reason::HYPERVISOR | auto_reason::SKIPPED)
        );
        assert_eq!(
            AutoProbe::SKIPPED,
            AutoProbe { ran: false, skipped: true, stores: 0, best_ns: 0, canary_ok: false }
        );
        // `skipped` names only a probe that did not run: a probe that ran keeps its own reasons.
        let ran_anyway = resolve_auto(true, AutoProbe { skipped: true, ..probe(true, s * 450, true) });
        assert_eq!(ran_anyway.reasons, auto_reason::HYPERVISOR | auto_reason::SLOW_STORE);
        let ran_empty = resolve_auto(false, AutoProbe { skipped: true, stores: 0, ..probe(true, 0, true) });
        assert_eq!(ran_empty.reasons, auto_reason::NO_PROBE, "ran with no stores: no probe result");
        // reasons is non-zero exactly when the mode is Off.
        for hyp in [false, true] {
            for ran in [false, true] {
                for skipped in [false, true] {
                    for ns in [0u64, s * 20, s * 21, u64::MAX] {
                        for canary in [false, true] {
                            let d = resolve_auto(hyp, AutoProbe { skipped, ..probe(ran, ns, canary) });
                            assert_eq!(d.mode == PtVidmemMode::Off, d.reasons != 0);
                            // Exactly one of NO_PROBE and SKIPPED when the probe did not run.
                            let unprobed = d.reasons & (auto_reason::NO_PROBE | auto_reason::SKIPPED);
                            assert_eq!(unprobed != 0, !ran);
                            assert!(unprobed.count_ones() <= 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn auto_probes_on_bare_metal_and_under_a_hypervisor_only_with_bar1_store_probe() {
        assert!(auto_probes(false, false));
        assert!(auto_probes(false, true));
        assert!(!auto_probes(true, false), "a guest decides 0 without carving or storing");
        assert!(auto_probes(true, true), "bar1_store_probe=1 measures the guest anyway");
    }

    #[test]
    fn a_pool_can_exist_with_a_vram_mode_auto_or_the_carve_placebo() {
        for carve in [false, true] {
            for raw in [1u32, 2, PT_VIDMEM_AUTO, PT_VIDMEM_AUTO_GA100] {
                assert!(pool_possible(raw, carve), "raw {raw} carve {carve}");
            }
        }
        for raw in [0u32, 5, 7, 0x100, u32::MAX] {
            assert!(!pool_possible(raw, false), "raw {raw}: sysmem page tables, no pool");
            assert!(pool_possible(raw, true), "raw {raw}: the fb_carve_top_down placebo");
        }
    }

    #[test]
    fn resolved_status_at_load() {
        for hyp in [false, true] {
            assert_eq!(resolved_at_load(0, hyp), 0);
            assert_eq!(resolved_at_load(1, hyp), 1);
            assert_eq!(resolved_at_load(2, hyp), 2);
            assert_eq!(resolved_at_load(9, hyp), 0);
        }
        assert_eq!(resolved_at_load(3, true), 0, "auto under a hypervisor is known at load");
        assert_eq!(resolved_at_load(3, false), PT_VIDMEM_AUTO, "bare metal waits for the probe");
        assert_eq!(resolved_at_load(4, true), 0, "a hypervisor rules 4 out at load as well");
        assert_eq!(resolved_at_load(4, false), PT_VIDMEM_AUTO_GA100, "the chip is known later");
        for hyp in [false, true] {
            assert_eq!(resolved_at_load(5, hyp), 0);
        }
    }

    /// Per-store ns of each round, scaled to round totals of [`AUTO_PROBE_STORES`] stores.
    fn rounds_of(per_store: &[u64]) -> MedianProbe {
        let s = u64::from(AUTO_PROBE_STORES);
        let mut p = MedianProbe {
            ran: true,
            skipped: false,
            stores: AUTO_PROBE_STORES,
            round_ns: [0; AUTO_MEDIAN_ROUNDS as usize],
            rounds_run: per_store.len() as u32,
            canary_ok: true,
        };
        for (slot, ns) in p.round_ns.iter_mut().zip(per_store) {
            *slot = ns * s;
        }
        p
    }

    #[test]
    fn median_is_the_middle_round_and_the_upper_middle_of_an_even_count() {
        assert_eq!(median_round_ns(&[]), None);
        assert_eq!(median_round_ns(&[9]), Some(9));
        assert_eq!(median_round_ns(&[5, 6, 60]), Some(6));
        assert_eq!(median_round_ns(&[60, 5, 6]), Some(6));
        assert_eq!(median_round_ns(&[18, 25, 26]), Some(25));
        assert_eq!(median_round_ns(&[7, 7, 7]), Some(7));
        assert_eq!(median_round_ns(&[7, 99, 7]), Some(7));
        assert_eq!(median_round_ns(&[99, 7, 99]), Some(99));
        assert_eq!(median_round_ns(&[1, 2, 3, 4]), Some(3), "upper middle of four");
        assert_eq!(median_round_ns(&[4, 3, 2, 1]), Some(3));
        assert_eq!(median_round_ns(&[6, 7, 500, 900, 6]), Some(7), "two slow rounds of five");
        assert_eq!(median_round_ns(&[u64::MAX, 0, u64::MAX]), Some(u64::MAX));
        // Agrees with a sort on every ordering of a few multisets.
        for set in [[1u64, 2, 3, 4, 5], [5, 5, 1, 1, 3], [0, 0, 0, 9, 9], [8, 1, 8, 1, 8]] {
            let mut sorted = set;
            sorted.sort_unstable();
            let mut perm = set;
            for i in 0..set.len() {
                perm.rotate_left(1);
                if i % 2 == 1 {
                    perm.swap(0, 3);
                }
                assert_eq!(median_round_ns(&perm), Some(sorted[2]), "{perm:?}");
            }
        }
    }

    #[test]
    fn auto_ga100_resolves_on_the_median_round() {
        use auto_reason::{CANARY, HYPERVISOR, NOT_GA100, NO_PROBE, SKIPPED, SLOW_STORE};
        // The plan's rounds: {5,6,60} ns per store is median 6: 1. {18,25,26} is median 25: 0.
        let fast = resolve_auto_median(true, false, &rounds_of(&[5, 6, 60]));
        assert_eq!(fast, AutoDecision { mode: PtVidmemMode::VidmemVolatile, reasons: 0 });
        assert_eq!(AUTO_GA100_TARGET, PtVidmemMode::VidmemVolatile);
        let slow = resolve_auto_median(true, false, &rounds_of(&[18, 25, 26]));
        assert_eq!(slow, AutoDecision { mode: PtVidmemMode::Off, reasons: SLOW_STORE });
        // The fastest-round rule of 3 would take {18,25,26} (18 ns): the median does not.
        let s = u64::from(AUTO_PROBE_STORES);
        let best18 = AutoProbe { ran: true, skipped: false, stores: AUTO_PROBE_STORES, best_ns: 18 * s, canary_ok: true };
        assert_eq!(resolve_auto(false, best18).mode, AUTO_TARGET);
        // A canary failure rules the pool out however fast the rounds were.
        let bad = resolve_auto_median(true, false, &MedianProbe { canary_ok: false, ..rounds_of(&[5, 6, 7]) });
        assert_eq!(bad, AutoDecision { mode: PtVidmemMode::Off, reasons: CANARY });
        // A non-GA100 GPU (e.g. GB202) stays 0 however fast, even with hypervisor bit hidden.
        let gb202 = resolve_auto_median(false, false, &rounds_of(&[17, 18, 18]));
        assert_eq!(gb202, AutoDecision { mode: PtVidmemMode::Off, reasons: NOT_GA100 });
        // A hypervisor is 0 as well.
        let hv = resolve_auto_median(true, true, &rounds_of(&[5, 5, 5]));
        assert_eq!((hv.mode, hv.reasons), (PtVidmemMode::Off, HYPERVISOR));
        // The 20 ns line on the median: exactly 20 keeps the pool, above it does not.
        assert_eq!(resolve_auto_median(true, false, &rounds_of(&[1, 20, 99])).mode, AUTO_GA100_TARGET);
        let s = u64::from(AUTO_PROBE_STORES);
        let mut over = rounds_of(&[1, 20, 99]);
        over.round_ns[1] = 20 * s + 1;
        assert_eq!(resolve_auto_median(true, false, &over).reasons, SLOW_STORE);
        // Five rounds, two of them preempted: still the pool.
        assert_eq!(resolve_auto_median(true, false, &rounds_of(&[7, 900, 7, 7, 400])).mode, AUTO_GA100_TARGET);
        // Three of five slow: 0.
        assert_eq!(resolve_auto_median(true, false, &rounds_of(&[7, 900, 21, 7, 400])).reasons, SLOW_STORE);
        // No probe result, a probe of no stores or of no rounds: NO_PROBE. Left out: SKIPPED.
        assert_eq!(resolve_auto_median(true, false, &MedianProbe::NONE).reasons, NO_PROBE);
        assert_eq!(resolve_auto_median(true, false, &MedianProbe { stores: 0, ..rounds_of(&[5]) }).reasons, NO_PROBE);
        assert_eq!(resolve_auto_median(true, false, &rounds_of(&[])).reasons, NO_PROBE);
        let gb202_unprobed = resolve_auto_median(false, false, &MedianProbe::SKIPPED);
        assert_eq!(gb202_unprobed, AutoDecision { mode: PtVidmemMode::Off, reasons: NOT_GA100 | SKIPPED });
        assert_eq!(
            resolve_auto_median(true, true, &MedianProbe::SKIPPED).reasons,
            HYPERVISOR | SKIPPED
        );
        // reasons is non-zero exactly when the mode is Off, and at most one of NO_PROBE and
        // SKIPPED, exactly when nothing was timed.
        for ga100 in [false, true] {
            for hyp in [false, true] {
                for ran in [false, true] {
                    for skipped in [false, true] {
                        for canary in [false, true] {
                            for per in [[5u64, 6, 60], [18, 25, 26], [0, 0, 0]] {
                                let p = MedianProbe { ran, skipped, canary_ok: canary, ..rounds_of(&per) };
                                let d = resolve_auto_median(ga100, hyp, &p);
                                assert_eq!(d.mode == PtVidmemMode::Off, d.reasons != 0);
                                let unprobed = d.reasons & (NO_PROBE | SKIPPED);
                                assert_eq!(unprobed != 0, !ran);
                                assert!(unprobed.count_ones() <= 1);
                                assert_eq!(d.reasons & NOT_GA100 != 0, !ga100);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn median_probe_reports_median_best_and_only_rounds_run() {
        let p = rounds_of(&[9, 6, 60]);
        let s = u64::from(AUTO_PROBE_STORES);
        assert_eq!((p.median_ns(), p.best_ns()), (9 * s, 6 * s));
        assert_eq!(p.rounds().len(), 3);
        // rounds_run past the array reads the array only.
        let wide = MedianProbe { rounds_run: 99, ..rounds_of(&[1, 2, 3, 4, 5]) };
        assert_eq!(wide.rounds().len(), AUTO_MEDIAN_ROUNDS as usize);
        assert_eq!((MedianProbe::SKIPPED.median_ns(), MedianProbe::SKIPPED.best_ns()), (0, 0));
        assert!(MedianProbe::SKIPPED.skipped && !MedianProbe::NONE.skipped);
        assert_eq!(MedianProbe { skipped: true, ..MedianProbe::NONE }, MedianProbe::SKIPPED);
    }

    #[test]
    fn auto_ga100_probes_only_bare_metal_ga100_unless_bar1_store_probe() {
        assert!(auto_median_probes(true, false, false));
        assert!(!auto_median_probes(true, true, false), "a guest decides 0 unprobed");
        assert!(!auto_median_probes(false, false, false), "GB202 decides 0 unprobed");
        assert!(!auto_median_probes(false, true, false));
        for ga100 in [false, true] {
            for hyp in [false, true] {
                assert!(auto_median_probes(ga100, hyp, true), "bar1_store_probe=1 measures");
            }
        }
    }

    #[test]
    fn parameter_off_never_uses_vidmem() {
        for gpu_id in [0u32, 1, 0x0001_0400] {
            for gsp in [false, true] {
                assert!(!tree_uses_vidmem(PtVidmemMode::Off, gpu_id, gsp));
            }
        }
        for mode in [PtVidmemMode::VidmemVolatile, PtVidmemMode::VidmemL2Cached] {
            assert!(!tree_uses_vidmem(mode, 0, true));
            assert!(!tree_uses_vidmem(mode, 0x0001_0400, false));
            assert!(tree_uses_vidmem(mode, 0x0001_0400, true));
        }
    }
}
