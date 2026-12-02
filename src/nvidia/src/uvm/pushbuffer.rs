//! 580.178.04 GPFIFO pushbuffer method header, Copy Engine DMA (`C3B5`..`CAB5`),
//! and Host 64-bit Semaphore (`C46F`..`CA6F`) packet encoders.
//!
//! Every subchannel ID, method offset, and `NVB06F_DMA` / `NVC3B5_LAUNCH_DMA` /
//! `NVC46F_SEM_EXECUTE` bitfield is verified bit-for-bit against C-compiled
//! 580.178.04 headers (`cla06fsubch.h`, `clb06f.h`, `clc3b5.h`, `clc46f.h`,
//! `uvm_push_macros.h`) by `tools/mock_gv100_diff.py` (`uvm_pushbuffer_and_ce_method_c_parity`).
//!
//! The physical-mode CE memset block ([`encode_ce_phys_memset`]) is stock
//! `channelFillCePb` + `channelAddHostSema` (`channel_utils.c:802-854, 718-748, 1007-1168`)
//! for a memset of `ADDR_FBMEM` on `AMPERE_DMA_COPY_A` (`clc6b5.h`), checked word for word
//! against the C oracle `tests/oracles/ce-memset.c` (`tools/generate_ce_memset_oracle.py`),
//! which compiles that stock code against the shipped 580.178.04 class headers. The
//! 16-byte-element variant used by the kernel scrubber ([`encode_ce_phys_memset_v16`] on GA100
//! and [`encode_ce_phys_memset_v16_sem5c`] on GB202) is checked the same way against C blocks
//! built from `clc6b5.h` / `clc56f.h` and `clcab5.h` / `clc8b5.h` / `clc7b5.h` / `clca6f.h`
//! field macros.

pub const SUBCH_HOST: u32 = 0;
/// `RM_SUBCHANNEL` of stock CeUtils (`channel_utils.h:61`): the CE class is bound to
/// subchannel 0 with `SET_OBJECT` at the start of every block.
pub const SUBCH_RM: u32 = 0;
pub const SUBCH_3D: u32 = 0;
pub const SUBCH_COMPUTE: u32 = 1;
pub const SUBCH_COPY_ENGINE: u32 = 4;
pub const SUBCH_SW: u32 = 5;

pub const DMA_SEC_OP_INC_METHOD: u32 = 1 << 29;
pub const DMA_SEC_OP_NON_INC_METHOD: u32 = 3 << 29;
pub const DMA_SEC_OP_IMMD_DATA_METHOD: u32 = 4 << 29;
pub const DMA_SEC_OP_ONE_INC: u32 = 5 << 29;

/// `UVM_METHOD_INC(subch, address, count)` from `uvm_push_macros.h` / `clb06f.h`.
pub const fn method_inc(subch: u32, address: u32, count: u32) -> u32 {
    DMA_SEC_OP_INC_METHOD
        | ((count & 0x1fff) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0fff)
}

/// `UVM_METHOD_NONINC(subch, address, count)` from `uvm_push_macros.h` / `clb06f.h`.
pub const fn method_noninc(subch: u32, address: u32, count: u32) -> u32 {
    DMA_SEC_OP_NON_INC_METHOD
        | ((count & 0x1fff) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0fff)
}

/// `NVB06F_DMA_SEC_OP_IMMD_DATA_METHOD` inline immediate-data method header.
pub const fn method_immd(subch: u32, address: u32, immd_val: u32) -> u32 {
    DMA_SEC_OP_IMMD_DATA_METHOD
        | ((immd_val & 0x1fff) << 16)
        | ((subch & 0x7) << 13)
        | ((address >> 2) & 0x0fff)
}

// Copy Engine DMA methods (`clc3b5.h` / `clc5b5.h` / `clc6b5.h` / `clc8b5.h` / `clc9b5.h`).
pub const CE_LAUNCH_DMA: u32 = 0x300;
pub const CE_OFFSET_IN_UPPER: u32 = 0x400;
pub const CE_OFFSET_IN_LOWER: u32 = 0x404;
pub const CE_OFFSET_OUT_UPPER: u32 = 0x408;
pub const CE_OFFSET_OUT_LOWER: u32 = 0x40c;
pub const CE_LINE_LENGTH_IN: u32 = 0x418;
pub const CE_SET_REMAP_CONST_A: u32 = 0x700;
pub const CE_SET_REMAP_COMPONENTS: u32 = 0x708;

pub const CE_SET_SEMAPHORE_A: u32 = 0x240;
pub const CE_SET_SEMAPHORE_B: u32 = 0x244;
pub const CE_SET_SEMAPHORE_PAYLOAD: u32 = 0x248;
pub const CE_SET_SRC_PHYS_MODE: u32 = 0x260;
pub const CE_SET_DST_PHYS_MODE: u32 = 0x264;
pub const CE_SET_REMAP_CONST_B: u32 = 0x704;

/// `NVC3B5_LAUNCH_DMA` flags for a pipelined single-line pitch-to-pitch memcopy with flush.
pub const CE_LAUNCH_MEMCOPY_PIPELINED: u32 = 0x0000_0185;
/// `NVC3B5_LAUNCH_DMA` flags for a pipelined pitch memset using `SET_REMAP_CONST_A` into a
/// VIRTUAL destination (UVM style; no semaphore). Physical FB memsets use
/// [`ce_launch_phys_memset`] instead.
pub const CE_LAUNCH_MEMSET_REMAP: u32 = 0x0000_0585;

// `LAUNCH_DMA` fields (`clc6b5.h:65-138`; same positions in `clb0b5.h`, `clc5b5.h`).
/// `DATA_TRANSFER_TYPE_NONE` (1:0 = 0), used for standalone CE semaphore release with flush.
pub const CE_LAUNCH_TRANSFER_NONE: u32 = 0x0;
/// `DATA_TRANSFER_TYPE_PIPELINED` (1:0 = 1).
pub const CE_LAUNCH_TRANSFER_PIPELINED: u32 = 0x1;
/// `DATA_TRANSFER_TYPE_NON_PIPELINED` (1:0 = 2).
pub const CE_LAUNCH_TRANSFER_NON_PIPELINED: u32 = 0x2;
/// `FLUSH_ENABLE_TRUE` (2:2).
pub const CE_LAUNCH_FLUSH_ENABLE: u32 = 1 << 2;
/// `SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE` (4:3 = 1).
pub const CE_LAUNCH_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
/// `SRC_MEMORY_LAYOUT_PITCH` (7:7).
pub const CE_LAUNCH_SRC_PITCH: u32 = 1 << 7;
/// `DST_MEMORY_LAYOUT_PITCH` (8:8).
pub const CE_LAUNCH_DST_PITCH: u32 = 1 << 8;
/// `REMAP_ENABLE_TRUE` (10:10).
pub const CE_LAUNCH_REMAP_ENABLE: u32 = 1 << 10;
/// `SRC_TYPE_PHYSICAL` (12:12).
pub const CE_LAUNCH_SRC_PHYSICAL: u32 = 1 << 12;
/// `DST_TYPE_PHYSICAL` (13:13).
pub const CE_LAUNCH_DST_PHYSICAL: u32 = 1 << 13;
/// `FLUSH_TYPE_SYS` (25:25 = 0): system-scope membar (FB + L2 + PCIe/sysmem).
pub const CE_LAUNCH_FLUSH_TYPE_SYS: u32 = 0 << 25;
/// `DISABLE_PLC_TRUE` (26:26), set by stock for every class after `VOLTA_DMA_COPY_A`.
pub const CE_LAUNCH_DISABLE_PLC: u32 = 1 << 26;

/// `SET_{SRC,DST}_PHYS_MODE_TARGET_LOCAL_FB` (1:0 = 0, `BASIC_KIND` 0).
pub const CE_DST_PHYS_MODE_LOCAL_FB: u32 = 0;
/// `SET_{SRC,DST}_PHYS_MODE_TARGET_COHERENT_SYSMEM` (1:0 = 1, `BASIC_KIND` 0).
pub const CE_SRC_PHYS_MODE_COHERENT_SYSMEM: u32 = 1;
/// Hopper/Blackwell CE physical/virtual address limit (`OFFSET_{IN,OUT}_UPPER` 24:0 = 57 bits).
pub const CE_ADDR_LIMIT_57: u64 = 1 << 57;
/// `SET_REMAP_COMPONENTS`: `DST_X_CONST_A | COMPONENT_SIZE_ONE | NUM_DST_COMPONENTS_ONE`, the
/// 1-byte element memset of stock `channelPushMemoryProperties` (`LINE_LENGTH_IN` = bytes).
pub const CE_REMAP_MEMSET_U8: u32 = 0x0000_0004;
/// `OFFSET_OUT_UPPER` / `SET_SEMAPHORE_A` `UPPER` fields are 16:0: 49-bit addresses.
pub const CE_ADDR_LIMIT: u64 = 1 << 49;
/// Largest line stock CeUtils emits (`CE_MAX_BYTES_PER_LINE`, `ce_utils_sizes.h:34`).
pub const CE_MAX_BYTES_PER_LINE: u64 = 0xffff_ffff;

/// `LAUNCH_DMA` of one physical-mode memset launch, exactly as stock `channelPushMethod`
/// builds it for a memset of local FB on a post-Volta CE class (`channel_utils.c:1102-1168`):
/// `pipelined` selects `PIPELINED` (every launch after the first of one memset) or
/// `NON_PIPELINED`; `finish` (the last launch of the memset) adds `FLUSH_ENABLE` and a
/// one-word semaphore release.
#[inline]
pub const fn ce_launch_phys_memset(pipelined: bool, finish: bool) -> u32 {
    (if pipelined {
        CE_LAUNCH_TRANSFER_PIPELINED
    } else {
        CE_LAUNCH_TRANSFER_NON_PIPELINED
    }) | (if finish {
        CE_LAUNCH_FLUSH_ENABLE | CE_LAUNCH_SEMAPHORE_ONE_WORD
    } else {
        0
    }) | CE_LAUNCH_SRC_PITCH
        | CE_LAUNCH_DST_PITCH
        | CE_LAUNCH_REMAP_ENABLE
        | CE_LAUNCH_DST_PHYSICAL
        | CE_LAUNCH_DISABLE_PLC
}

// Host GPFIFO 64-bit semaphore methods (`clc46f.h` / `clc86f.h` / `clca6f.h`).
pub const HOST_SEM_ADDR_LO: u32 = 0x5c;
pub const HOST_SEM_ADDR_HI: u32 = 0x60;
pub const HOST_SEM_PAYLOAD_LO: u32 = 0x64;
pub const HOST_SEM_PAYLOAD_HI: u32 = 0x68;
pub const HOST_SEM_EXECUTE: u32 = 0x6c;

/// `NVC46F_SEM_EXECUTE`: `OPERATION_RELEASE | RELEASE_WFI_EN | PAYLOAD_SIZE_64BIT | TIMESTAMP_DIS`.
pub const HOST_SEM_RELEASE_WFI_64BIT: u32 = 0x0110_0001;
/// `NVCA6F_SEM_EXECUTE` (`clca6f.h` / `clc86f.h`):
/// `OPERATION_RELEASE | RELEASE_WFI_DIS | PAYLOAD_SIZE_32BIT` (`0x0000_0001`).
/// The Hopper+ host semaphore form used by stock fast scrub (`channelFillPbFastScrub`) and the
/// UVM Hopper host HAL; public `clca6f.h` omits legacy `SEMAPHOREA..D` (though stock
/// `channelAddHostSema` still emits `NV906F_SEMAPHOREA..D` on Blackwell).
pub const HOST_SEM_RELEASE_NOWFI_32BIT: u32 = 0x0000_0001;
/// `NVCA6F_SEM_ADDR_HI_OFFSET` (24:0): 57-bit host semaphore address limit on Hopper/Blackwell.
pub const HOST_SEM_5C_ADDR_LIMIT: u64 = 1 << 57;
pub const HOST_SEM_EXECUTE_RELEASE_32BIT_NOWFI: u32 = 0x0000_0001;

// Host class methods shared by `cl906f.h` and `clc56f.h` (`AMPERE_CHANNEL_GPFIFO_A`).
/// `NV906F_SET_OBJECT` (`NVCLASS` 15:0).
pub const HOST_SET_OBJECT: u32 = 0x0000;
/// `NV906F_SEMAPHOREA` (`OFFSET_UPPER` 7:0).
pub const HOST_SEMAPHORE_A: u32 = 0x0010;
/// `NV906F_SEMAPHOREB` (`OFFSET_LOWER` 31:2).
pub const HOST_SEMAPHORE_B: u32 = 0x0014;
/// `NV906F_SEMAPHOREC` (`PAYLOAD` 31:0).
pub const HOST_SEMAPHORE_C: u32 = 0x0018;
/// `NV906F_SEMAPHORED`.
pub const HOST_SEMAPHORE_D: u32 = 0x001c;
/// `NV906F_SEMAPHORED`: `OPERATION_RELEASE | RELEASE_WFI_DIS | RELEASE_SIZE_4BYTE`, the host
/// semaphore stock `channelAddHostSema` releases after each block (`channel_utils.c:730-746`).
/// Note the WFI polarity differs from `SEM_EXECUTE` (`RELEASE_WFI_EN` = 1 there).
pub const HOST_SEMAPHORED_RELEASE_4B_NOWFI: u32 = 0x0110_0002;
/// Host semaphore addresses are 40-bit (`SEMAPHOREA_OFFSET_UPPER` 7:0).
pub const HOST_SEMA_ADDR_LIMIT: u64 = 1 << 40;

/// Words of the largest block [`encode_ce_phys_memset`] emits (24 dwords = 96 bytes, inside
/// stock `CE_METHOD_SIZE_PER_BLOCK` = 0x64).
pub const CE_PHYS_MEMSET_MAX_WORDS: usize = 24;

/// One physical-mode CE memset launch plus the trailing host semaphore: one stock CeUtils
/// pushbuffer block (`channelFillCePb` for `bCeMemcopy = false`, `dstAddressSpace =
/// ADDR_FBMEM`, no secure copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CePhysMemset {
    /// `SET_OBJECT` data: the CE class (`classEngineID`, `NV906F_SET_OBJECT_NVCLASS`).
    pub class_engine_id: u32,
    /// Local FB physical address (`OFFSET_OUT`).
    pub dst_pa: u64,
    /// `LINE_LENGTH_IN`: bytes, since the remap element is one byte.
    pub bytes: u32,
    /// `SET_REMAP_CONST_A` (only the low byte reaches memory with 1-byte elements).
    pub pattern: u32,
    /// `PIPELINED` instead of `NON_PIPELINED` (all launches but the first of a memset).
    pub pipelined: bool,
    /// Last launch of the memset: `(CE semaphore VA, payload)` released after a flush.
    pub finish: Option<(u64, u32)>,
    /// Host semaphore VA and payload (the block index, `channelAddHostSema`).
    pub host_sema_va: u64,
    pub host_payload: u32,
}

/// Encodes `m` into `out` and returns the number of words written, or `None` when `out` is
/// too short or a field does not fit its method (zero length, a destination or CE semaphore
/// address at or above 2^49, a host semaphore address at or above 2^40, or an unaligned
/// semaphore). Stock truncates such values silently with `DRF_NUM`; refusing them keeps a
/// bad address from ever reaching a physical-mode launch.
#[inline(never)]
pub fn encode_ce_phys_memset(m: &CePhysMemset, out: &mut [u32]) -> Option<usize> {
    let need = if m.finish.is_some() {
        CE_PHYS_MEMSET_MAX_WORDS
    } else {
        CE_PHYS_MEMSET_MAX_WORDS - 4
    };
    if out.len() < need || m.bytes == 0 || m.dst_pa >= CE_ADDR_LIMIT {
        return None;
    }
    if m.host_sema_va >= HOST_SEMA_ADDR_LIMIT || (m.host_sema_va & 3) != 0 {
        return None;
    }
    if let Some((va, _)) = m.finish {
        if va >= CE_ADDR_LIMIT || (va & 3) != 0 {
            return None;
        }
    }
    let mut n = 0usize;
    let mut put = |w: u32| {
        out[n] = w;
        n += 1;
    };
    put(method_inc(SUBCH_RM, HOST_SET_OBJECT, 1));
    put(m.class_engine_id);
    put(method_inc(SUBCH_RM, CE_SET_REMAP_CONST_A, 1));
    put(m.pattern);
    put(method_inc(SUBCH_RM, CE_SET_REMAP_COMPONENTS, 1));
    put(CE_REMAP_MEMSET_U8);
    put(method_inc(SUBCH_RM, CE_SET_DST_PHYS_MODE, 1));
    put(CE_DST_PHYS_MODE_LOCAL_FB);
    put(method_inc(SUBCH_RM, CE_OFFSET_OUT_UPPER, 2));
    put((m.dst_pa >> 32) as u32);
    put(m.dst_pa as u32);
    put(method_inc(SUBCH_RM, CE_LINE_LENGTH_IN, 1));
    put(m.bytes);
    if let Some((va, payload)) = m.finish {
        put(method_inc(SUBCH_RM, CE_SET_SEMAPHORE_A, 3));
        put((va >> 32) as u32);
        put(va as u32);
        put(payload);
    }
    put(method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
    put(ce_launch_phys_memset(m.pipelined, m.finish.is_some()));
    put(method_inc(SUBCH_RM, HOST_SEMAPHORE_A, 4));
    put((m.host_sema_va >> 32) as u32);
    put(m.host_sema_va as u32);
    put(m.host_payload);
    put(HOST_SEMAPHORED_RELEASE_4B_NOWFI);
    Some(n)
}

/// `SET_REMAP_COMPONENTS` of the widest constant memset `AMPERE_DMA_COPY_A` supports
/// (`clc6b5.h:159-206`): `DST_X_CONST_A | DST_Y_CONST_B | DST_Z_CONST_A | DST_W_CONST_B |
/// COMPONENT_SIZE_FOUR | NUM_SRC_COMPONENTS_ONE | NUM_DST_COMPONENTS_FOUR`. One remap element
/// is 16 bytes (`A B A B`, 4-byte components), so `LINE_LENGTH_IN` counts 16-byte elements.
/// It extends UVM's 8-byte memset (`uvm_volta_ce.c` `memset_8`: `DST_X CONST_A, DST_Y CONST_B,
/// COMPONENT_SIZE FOUR, NUM_DST_COMPONENTS TWO`, also used for `AMPERE_DMA_COPY_A`) to all four
/// destination components; every component names a constant, so the source is never read.
pub const CE_REMAP_MEMSET_V16: u32 = 0x0303_5454;
/// Bytes per remap element of [`CE_REMAP_MEMSET_V16`].
pub const CE_MEMSET_V16_ELEMENT_BYTES: u64 = 16;
/// Words of the largest block [`encode_ce_phys_memset_v16`] emits (24 dwords = 96 bytes).
pub const CE_PHYS_MEMSET_V16_MAX_WORDS: usize = 24;
/// Words of the largest block [`encode_ce_phys_memset_v16_sem5c`] emits
/// (25 dwords = 100 bytes, inside a 128-byte scrubber pushbuffer block).
pub const CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS: usize = 25;

/// One physical-mode CE memset launch with 16-byte remap elements plus the trailing host
/// semaphore. The block has the shape of a stock CeUtils block (`channelFillCePb`), with the
/// remap constants and components pushed as one incrementing method as UVM `memset_8` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CePhysMemsetV16 {
    /// `SET_OBJECT` data: the CE class (`classEngineID`).
    pub class_engine_id: u32,
    /// Local FB physical address (`OFFSET_OUT`), 16-byte aligned.
    pub dst_pa: u64,
    /// `LINE_LENGTH_IN`: number of 16-byte elements.
    pub elements: u32,
    /// `SET_REMAP_CONST_A` = low 32 bits, `SET_REMAP_CONST_B` = high 32 bits; every 8 bytes
    /// written are `pattern` in little-endian order.
    pub pattern: u64,
    /// `PIPELINED` instead of `NON_PIPELINED` (all launches but the first of a memset).
    pub pipelined: bool,
    /// Last launch of the memset: `(CE semaphore VA, payload)` released after a flush.
    pub finish: Option<(u64, u32)>,
    /// Host semaphore VA and payload released once the block has been fetched.
    pub host_sema_va: u64,
    pub host_payload: u32,
}

/// Shared encoder for 16-byte-element physical-mode CE memset blocks. Returns `None` when
/// `out` is too short or a field does not fit: zero elements, a destination that is not
/// 16-byte aligned or whose end lies above 2^49, a CE semaphore at or above 2^49 or not
/// 4-byte aligned, or a host semaphore at or above the active host limit (2^40 for
/// `SEMAPHOREA..D`, 2^57 for `SEM_ADDR_LO..SEM_EXECUTE`) or not 4-byte aligned.
#[inline(never)]
fn encode_ce_phys_memset_v16_inner(
    m: &CePhysMemsetV16,
    use_host_sem_5c: bool,
    out: &mut [u32],
) -> Option<usize> {
    let max_words = if use_host_sem_5c {
        CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS
    } else {
        CE_PHYS_MEMSET_V16_MAX_WORDS
    };
    let need = if m.finish.is_some() {
        max_words
    } else {
        max_words - 4
    };
    if out.len() < need || m.elements == 0 || (m.dst_pa & (CE_MEMSET_V16_ELEMENT_BYTES - 1)) != 0 {
        return None;
    }
    let end = m
        .dst_pa
        .checked_add(u64::from(m.elements) * CE_MEMSET_V16_ELEMENT_BYTES)?;
    if end > CE_ADDR_LIMIT {
        return None;
    }
    let host_limit = if use_host_sem_5c {
        HOST_SEM_5C_ADDR_LIMIT
    } else {
        HOST_SEMA_ADDR_LIMIT
    };
    if m.host_sema_va >= host_limit || (m.host_sema_va & 3) != 0 {
        return None;
    }
    if let Some((va, _)) = m.finish {
        if va >= CE_ADDR_LIMIT || (va & 3) != 0 {
            return None;
        }
    }
    let mut n = 0usize;
    let mut put = |w: u32| {
        out[n] = w;
        n += 1;
    };
    put(method_inc(SUBCH_RM, HOST_SET_OBJECT, 1));
    put(m.class_engine_id & 0xffff);
    put(method_inc(SUBCH_RM, CE_SET_REMAP_CONST_A, 3));
    put(m.pattern as u32);
    put((m.pattern >> 32) as u32);
    put(CE_REMAP_MEMSET_V16);
    put(method_inc(SUBCH_RM, CE_SET_DST_PHYS_MODE, 1));
    put(CE_DST_PHYS_MODE_LOCAL_FB);
    put(method_inc(SUBCH_RM, CE_OFFSET_OUT_UPPER, 2));
    put((m.dst_pa >> 32) as u32);
    put(m.dst_pa as u32);
    put(method_inc(SUBCH_RM, CE_LINE_LENGTH_IN, 1));
    put(m.elements);
    if let Some((va, payload)) = m.finish {
        put(method_inc(SUBCH_RM, CE_SET_SEMAPHORE_A, 3));
        put((va >> 32) as u32);
        put(va as u32);
        put(payload);
    }
    put(method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
    put(ce_launch_phys_memset(m.pipelined, m.finish.is_some()));
    if use_host_sem_5c {
        put(method_inc(SUBCH_RM, HOST_SEM_ADDR_LO, 5));
        put(m.host_sema_va as u32);
        put((m.host_sema_va >> 32) as u32);
        put(m.host_payload);
        put(0);
        put(HOST_SEM_RELEASE_NOWFI_32BIT);
    } else {
        put(method_inc(SUBCH_RM, HOST_SEMAPHORE_A, 4));
        put((m.host_sema_va >> 32) as u32);
        put(m.host_sema_va as u32);
        put(m.host_payload);
        put(HOST_SEMAPHORED_RELEASE_4B_NOWFI);
    }
    Some(n)
}

/// Encodes `m` into `out` for `AMPERE_CHANNEL_GPFIFO_A` (`0xc56f`) / `AMPERE_DMA_COPY_A`
/// (`0xc6b5`) with trailing `SEMAPHOREA..D` (`0x10..0x1c`, host semaphore VA < 2^40), returning
/// the number of words written (20 without `finish`, 24 with `finish`), or `None` when `out` is
/// too short or a field does not fit.
#[inline]
pub fn encode_ce_phys_memset_v16(m: &CePhysMemsetV16, out: &mut [u32]) -> Option<usize> {
    encode_ce_phys_memset_v16_inner(m, false, out)
}

/// Encodes `m` for `BLACKWELL_CHANNEL_GPFIFO_B` (`0xca6f`) / `BLACKWELL_DMA_COPY_B` (`0xcab5`),
/// emitting the trailing host semaphore in the Hopper+ `NVCA6F_SEM_ADDR_LO..NVCA6F_SEM_EXECUTE`
/// form (`0x5c..0x6c`, 32-bit NOWFI release, host semaphore VA < 2^57, 21 words without `finish`
/// and 25 words with `finish`), or `None` when `out` is too short or a field does not fit.
#[inline]
pub fn encode_ce_phys_memset_v16_sem5c(m: &CePhysMemsetV16, out: &mut [u32]) -> Option<usize> {
    encode_ce_phys_memset_v16_inner(m, true, out)
}

/// Splits a memset of `[base, base + len)` into launches of at most `max_line` bytes (stock
/// `ceutilsMemset` loop, `ce_utils.c:624-663`) and returns launch `index` as
/// `(dst_pa, bytes, last)`, or `None` past the end or for an empty or overflowing range.
#[inline]
pub fn ce_memset_launch(
    base: u64,
    len: u64,
    max_line: u64,
    index: u64,
) -> Option<(u64, u32, bool)> {
    let max = max_line.min(CE_MAX_BYTES_PER_LINE);
    if len == 0 || max == 0 {
        return None;
    }
    base.checked_add(len - 1)?;
    let off = index.checked_mul(max)?;
    if off >= len {
        return None;
    }
    let bytes = (len - off).min(max);
    Some((base + off, bytes as u32, off + bytes == len))
}

/// Number of launches [`ce_memset_launch`] splits `len` bytes into.
#[inline]
pub const fn ce_memset_launch_count(len: u64, max_line: u64) -> u64 {
    let max = if max_line < CE_MAX_BYTES_PER_LINE {
        max_line
    } else {
        CE_MAX_BYTES_PER_LINE
    };
    if max == 0 {
        0
    } else {
        len.div_ceil(max)
    }
}

/// Wrap-safe check that a 32-bit semaphore `current` has reached `target` (stock widens the
/// payload by wrap detection, `ceutilsUpdateProgress`); exact while fewer than 2^31 payloads
/// are outstanding.
#[inline]
pub const fn sema_reached(current: u32, target: u32) -> bool {
    (current.wrapping_sub(target) as i32) >= 0
}

/// Fixed-capacity `no_std` pushbuffer builder emitting 32-bit GPU command words.
pub struct PushBuffer<const N: usize> {
    words: [u32; N],
    len: usize,
}

impl<const N: usize> Default for PushBuffer<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PushBuffer<N> {
    pub const fn new() -> Self {
        Self {
            words: [0; N],
            len: 0,
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }

    pub fn push_word(&mut self, word: u32) -> bool {
        if self.len >= N {
            return false;
        }
        self.words[self.len] = word;
        self.len += 1;
        true
    }

    /// Emit a contiguous pitch-to-pitch Copy Engine memcopy (`OFFSET_IN`, `OFFSET_OUT`,
    /// `LINE_LENGTH_IN`, `LAUNCH_DMA`). Returns `false` if buffer capacity is insufficient.
    pub fn push_ce_memcopy(&mut self, dst: u64, src: u64, len_bytes: u32) -> bool {
        if self.len + 9 > N {
            return false;
        }
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4));
        self.push_word((src >> 32) as u32);
        self.push_word(src as u32);
        self.push_word((dst >> 32) as u32);
        self.push_word(dst as u32);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1));
        self.push_word(len_bytes);
        self.push_word(method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1));
        self.push_word(CE_LAUNCH_MEMCOPY_PIPELINED);
        true
    }

    /// Emit `SET_OBJECT` binding `class` to `subch` (`NV906F_SET_OBJECT`).
    pub fn push_set_object(&mut self, subch: u32, class: u32) -> bool {
        if self.len + 2 > N {
            return false;
        }
        self.push_word(method_inc(subch, HOST_SET_OBJECT, 1));
        self.push_word(class & 0xffff);
        true
    }

    /// Emit one physical-mode CE memset block ([`encode_ce_phys_memset`]). Returns `false`
    /// (and emits nothing) if capacity is insufficient or a field is out of range.
    pub fn push_ce_phys_memset(&mut self, m: &CePhysMemset) -> bool {
        let start = self.len;
        match encode_ce_phys_memset(m, &mut self.words[start..]) {
            Some(n) => {
                self.len = start + n;
                true
            }
            None => false,
        }
    }

    /// Emit a Host 64-bit WFI semaphore release (`NVC46F_SEM_ADDR_LO..SEM_EXECUTE`).
    pub fn push_host_semaphore_release64(&mut self, gpu_va: u64, payload: u64) -> bool {
        if self.len + 6 > N {
            return false;
        }
        self.push_word(method_inc(SUBCH_HOST, HOST_SEM_ADDR_LO, 5));
        self.push_word(gpu_va as u32);
        self.push_word((gpu_va >> 32) as u32);
        self.push_word(payload as u32);
        self.push_word((payload >> 32) as u32);
        self.push_word(HOST_SEM_RELEASE_WFI_64BIT);
        true
    }
}

/// `LAUNCH_DMA` of one physical-mode sysmem-to-vidmem linear DMA copy (stock
/// `uvm_hal_volta_ce_memcopy` / `channelPushMethod` with `bCeMemcopy = true`,
/// `FLUSH_ENABLE_FALSE`, `SEMAPHORE_TYPE_NONE`): `pipelined` selects `PIPELINED` for copies
/// after the first in a batch; `disable_plc` sets `DISABLE_PLC_TRUE` on `0xc7b5`+ (`0xcab5`
/// Blackwell) and stays `0` on `0xc6b5` (GA100).
#[inline]
pub const fn ce_launch_phys_copy(pipelined: bool, disable_plc: bool) -> u32 {
    (if pipelined {
        CE_LAUNCH_TRANSFER_PIPELINED
    } else {
        CE_LAUNCH_TRANSFER_NON_PIPELINED
    }) | CE_LAUNCH_SRC_PITCH
        | CE_LAUNCH_DST_PITCH
        | CE_LAUNCH_SRC_PHYSICAL
        | CE_LAUNCH_DST_PHYSICAL
        | if disable_plc { CE_LAUNCH_DISABLE_PLC } else { 0 }
}

/// `LAUNCH_DMA` of a trailing CE one-word semaphore release with `FLUSH_ENABLE_TRUE` and
/// `FLUSH_TYPE_SYS` (stock `uvm_hal_volta_ce_semaphore_release` /
/// `uvm_hal_hopper_ce_semaphore_release`). Drains every prior pipelined copy in the batch to
/// FB/L2 with a system-scope membar before writing the 32-bit CE semaphore payload to sysmem.
#[inline]
pub const fn ce_launch_sema_release_sys(disable_plc: bool) -> u32 {
    CE_LAUNCH_TRANSFER_NONE
        | CE_LAUNCH_FLUSH_ENABLE
        | CE_LAUNCH_FLUSH_TYPE_SYS
        | CE_LAUNCH_SEMAPHORE_ONE_WORD
        | if disable_plc { CE_LAUNCH_DISABLE_PLC } else { 0 }
}

/// One physical-mode coherent-sysmem to local-FB linear DMA copy in a CE page-table batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CePhysCopyOp {
    /// Coherent sysmem bus DMA physical address (`OFFSET_IN`), 8-byte aligned.
    pub src_pa: u64,
    /// Local FB physical address (`OFFSET_OUT`), 8-byte aligned.
    pub dst_pa: u64,
    /// Linear byte length (`LINE_LENGTH_IN`), non-zero and 8-byte aligned.
    pub bytes: u32,
}

/// Envelope of a batched physical-mode CE copy pushbuffer block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CePhysCopyBatchSpec {
    /// `SET_OBJECT` class ID (`0xc6b5` GA100 or `0xcab5` GB202).
    pub class_engine_id: u32,
    /// Virtual address of the 32-bit CE completion semaphore in the channel VAS.
    pub ce_sema_va: u64,
    /// 32-bit payload released by CE after `FLUSH_ENABLE_TRUE | FLUSH_TYPE_SYS`.
    pub ce_payload: u32,
    /// Virtual address of the 32-bit host fetch semaphore in the channel VAS.
    pub host_sema_va: u64,
    /// 32-bit payload released by the host GPFIFO fetcher after the block.
    pub host_payload: u32,
    /// `true` on Hopper/Blackwell (`0x5c..0x6c`), `false` on GA100 (`0x10..0x1c`).
    pub use_host_sem_5c: bool,
    /// `true` on `0xc7b5`+ (`0xcab5` GB202), `false` on `0xc6b5` (GA100).
    pub disable_plc: bool,
    /// `true` on Hopper/Blackwell (57-bit CE/host addresses), `false` on GA100 (49/40-bit).
    pub addr_limit_57: bool,
}

/// Exact number of 32-bit pushbuffer words [`encode_ce_phys_copy_batch`] emits for `op_count`
/// copies (returns 0 when `op_count == 0`).
///
/// Layout:
/// - Header: `SET_OBJECT` (2) + `SET_SRC_PHYS_MODE` + `SET_DST_PHYS_MODE` (3) = 5 words
/// - Per copy: `OFFSET_IN_UPPER..OFFSET_OUT_LOWER` (5) + `LINE_LENGTH_IN` (2) + `LAUNCH_DMA` (2)
///   = 9 words
/// - Trailing CE flush + semaphore release: `SET_SEMAPHORE_A..PAYLOAD` (4) + `LAUNCH_DMA` (2)
///   = 6 words
/// - Trailing host semaphore release: 5 words (`0x10..0x1c`) or 6 words (`0x5c..0x6c`)
#[inline]
pub const fn ce_phys_copy_batch_words(op_count: usize, use_host_sem_5c: bool) -> usize {
    if op_count == 0 {
        return 0;
    }
    let host_words = if use_host_sem_5c { 6 } else { 5 };
    5 + op_count * 9 + 6 + host_words
}

/// Encodes a batch of coherent-sysmem -> local-FB physical DMA copies followed by a
/// system-scope CE flush+semaphore release and a host fetch semaphore release into `out`.
///
/// Returns `None` if `ops` is empty, `out` is too short, or any address/length is unaligned,
/// zero, overflowing, or beyond the address limit of the chip.
#[inline(never)]
pub fn encode_ce_phys_copy_batch(
    spec: &CePhysCopyBatchSpec,
    ops: &[CePhysCopyOp],
    out: &mut [u32],
) -> Option<usize> {
    if ops.is_empty() {
        return None;
    }
    let need = ce_phys_copy_batch_words(ops.len(), spec.use_host_sem_5c);
    if out.len() < need {
        return None;
    }
    let ce_limit = if spec.addr_limit_57 {
        CE_ADDR_LIMIT_57
    } else {
        CE_ADDR_LIMIT
    };
    let host_limit = if spec.use_host_sem_5c {
        CE_ADDR_LIMIT_57
    } else {
        HOST_SEMA_ADDR_LIMIT
    };
    if spec.ce_sema_va >= ce_limit || (spec.ce_sema_va & 3) != 0 {
        return None;
    }
    if spec.host_sema_va >= host_limit || (spec.host_sema_va & 3) != 0 {
        return None;
    }
    let mut i = 0usize;
    while i < ops.len() {
        let op = ops[i];
        if op.bytes == 0 || (op.bytes & 7) != 0 || (op.src_pa & 7) != 0 || (op.dst_pa & 7) != 0 {
            return None;
        }
        let src_end = op.src_pa.checked_add(u64::from(op.bytes))?;
        let dst_end = op.dst_pa.checked_add(u64::from(op.bytes))?;
        if src_end > ce_limit || dst_end > ce_limit {
            return None;
        }
        i += 1;
    }

    let mut n = 0usize;
    let mut put = |w: u32| {
        out[n] = w;
        n += 1;
    };
    put(method_inc(SUBCH_RM, HOST_SET_OBJECT, 1));
    put(spec.class_engine_id & 0xffff);
    put(method_inc(SUBCH_RM, CE_SET_SRC_PHYS_MODE, 2));
    put(CE_SRC_PHYS_MODE_COHERENT_SYSMEM);
    put(CE_DST_PHYS_MODE_LOCAL_FB);

    let mut k = 0usize;
    while k < ops.len() {
        let op = ops[k];
        put(method_inc(SUBCH_RM, CE_OFFSET_IN_UPPER, 4));
        put((op.src_pa >> 32) as u32);
        put(op.src_pa as u32);
        put((op.dst_pa >> 32) as u32);
        put(op.dst_pa as u32);
        put(method_inc(SUBCH_RM, CE_LINE_LENGTH_IN, 1));
        put(op.bytes);
        put(method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
        put(ce_launch_phys_copy(k > 0, spec.disable_plc));
        k += 1;
    }

    put(method_inc(SUBCH_RM, CE_SET_SEMAPHORE_A, 3));
    put((spec.ce_sema_va >> 32) as u32);
    put(spec.ce_sema_va as u32);
    put(spec.ce_payload);
    put(method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1));
    put(ce_launch_sema_release_sys(spec.disable_plc));

    if spec.use_host_sem_5c {
        put(method_inc(SUBCH_RM, HOST_SEM_ADDR_LO, 5));
        put(spec.host_sema_va as u32);
        put((spec.host_sema_va >> 32) as u32);
        put(spec.host_payload);
        put(0);
        put(HOST_SEM_EXECUTE_RELEASE_32BIT_NOWFI);
    } else {
        put(method_inc(SUBCH_RM, HOST_SEMAPHORE_A, 4));
        put((spec.host_sema_va >> 32) as u32);
        put(spec.host_sema_va as u32);
        put(spec.host_payload);
        put(HOST_SEMAPHORED_RELEASE_4B_NOWFI);
    }
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn method_headers_match_580_c_headers() {
        assert_eq!(method_inc(SUBCH_COPY_ENGINE, CE_LAUNCH_DMA, 1), 0x2001_80c0);
        assert_eq!(method_noninc(SUBCH_HOST, HOST_SEM_ADDR_LO, 4), 0x6004_0017);
        assert_eq!(method_immd(SUBCH_COMPUTE, 0x0100, 0x42), 0x8042_2040);
    }

    #[test]
    fn phys_memset_launch_values_match_stock_channel_push_method() {
        // Single launch (non-pipelined, flush + one-word semaphore).
        assert_eq!(ce_launch_phys_memset(false, true), 0x0400_258e);
        // First of several, middle, last.
        assert_eq!(ce_launch_phys_memset(false, false), 0x0400_2582);
        assert_eq!(ce_launch_phys_memset(true, false), 0x0400_2581);
        assert_eq!(ce_launch_phys_memset(true, true), 0x0400_258d);
        assert_eq!(HOST_SEMAPHORED_RELEASE_4B_NOWFI, 0x0110_0002);
        assert_eq!(CE_REMAP_MEMSET_U8, 0x4);
    }

    #[test]
    #[rustfmt::skip]
    fn phys_memset_block_encodes_exact_words() {
        let m = CePhysMemset {
            class_engine_id: 0xc6b5,
            dst_pa: 0x1_2345_6000,
            bytes: 0x10_0000,
            pattern: 0,
            pipelined: false,
            finish: Some((0x1_2000_4440, 7)),
            host_sema_va: 0x1_2000_4400,
            host_payload: 5,
        };
        let mut out = [0u32; CE_PHYS_MEMSET_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset(&m, &mut out), Some(24));
        assert_eq!(
            out,
            [
                0x2001_0000, 0x0000_c6b5, // SET_OBJECT
                0x2001_01c0, 0x0000_0000, // SET_REMAP_CONST_A
                0x2001_01c2, 0x0000_0004, // SET_REMAP_COMPONENTS
                0x2001_0099, 0x0000_0000, // SET_DST_PHYS_MODE = LOCAL_FB
                0x2002_0102, 0x0000_0001, 0x2345_6000, // OFFSET_OUT_UPPER/LOWER
                0x2001_0106, 0x0010_0000, // LINE_LENGTH_IN
                0x2003_0090, 0x0000_0001, 0x2000_4440, 0x0000_0007, // SET_SEMAPHORE_A/B/PAYLOAD
                0x2001_00c0, 0x0400_258e, // LAUNCH_DMA
                0x2004_0004, 0x0000_0001, 0x2000_4400, 0x0000_0005, 0x0110_0002, // SEMAPHOREA-D
            ]
        );

        let mid = CePhysMemset {
            pipelined: true,
            finish: None,
            ..m
        };
        let mut out2 = [0u32; CE_PHYS_MEMSET_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset(&mid, &mut out2), Some(20));
        assert_eq!(&out2[..13], &out[..13]);
        assert_eq!(&out2[13..15], &[0x2001_00c0, 0x0400_2581]);
        assert_eq!(&out2[15..20], &out[19..24]);
        assert_eq!(&out2[20..], &[0u32; 4]);

        // A 20-word buffer fits a non-final block only.
        let mut short = [0u32; 20];
        assert_eq!(encode_ce_phys_memset(&mid, &mut short), Some(20));
        assert_eq!(encode_ce_phys_memset(&m, &mut short), None);
    }

    #[test]
    #[rustfmt::skip]
    fn phys_memset_block_refuses_out_of_range_fields() {
        let ok = CePhysMemset {
            class_engine_id: 0xc6b5,
            dst_pa: 0x20_0000,
            bytes: 0x1000,
            pattern: 0,
            pipelined: false,
            finish: Some((0x1_2000_4440, 1)),
            host_sema_va: 0x1_2000_4400,
            host_payload: 0,
        };
        let mut out = [0u32; CE_PHYS_MEMSET_MAX_WORDS];
        assert!(encode_ce_phys_memset(&ok, &mut out).is_some());
        let bad = [
            CePhysMemset { bytes: 0, ..ok },
            CePhysMemset { dst_pa: CE_ADDR_LIMIT, ..ok },
            CePhysMemset { finish: Some((CE_ADDR_LIMIT, 1)), ..ok },
            CePhysMemset { finish: Some((0x1_2000_4442, 1)), ..ok },
            CePhysMemset { host_sema_va: HOST_SEMA_ADDR_LIMIT, ..ok },
            CePhysMemset { host_sema_va: 0x1_2000_4401, ..ok },
        ];
        for b in bad.iter() {
            let mut o = [0x5a5a_5a5au32; CE_PHYS_MEMSET_MAX_WORDS];
            assert_eq!(encode_ce_phys_memset(b, &mut o), None);
            assert_eq!(o, [0x5a5a_5a5au32; CE_PHYS_MEMSET_MAX_WORDS]);
        }
    }

    #[test]
    fn v16_remap_components_decode_to_four_constant_components() {
        // DST_X 2:0, DST_Y 6:4, DST_Z 10:8, DST_W 14:12, COMPONENT_SIZE 17:16,
        // NUM_SRC_COMPONENTS 21:20, NUM_DST_COMPONENTS 25:24 (clc6b5.h:159-206).
        let v = CE_REMAP_MEMSET_V16;
        assert_eq!(v & 0x7, 4); // CONST_A
        assert_eq!((v >> 4) & 0x7, 5); // CONST_B
        assert_eq!((v >> 8) & 0x7, 4); // CONST_A
        assert_eq!((v >> 12) & 0x7, 5); // CONST_B
        assert_eq!((v >> 16) & 0x3, 3); // COMPONENT_SIZE_FOUR
        assert_eq!((v >> 20) & 0x3, 0); // NUM_SRC_COMPONENTS_ONE
        assert_eq!((v >> 24) & 0x3, 3); // NUM_DST_COMPONENTS_FOUR
        assert_eq!(v & !0x0333_7777, 0);
        // Element = component size (4) * destination components (4).
        assert_eq!(CE_MEMSET_V16_ELEMENT_BYTES, 4 * 4);
    }

    #[test]
    #[rustfmt::skip]
    fn v16_phys_memset_block_encodes_exact_words() {
        let m = CePhysMemsetV16 {
            class_engine_id: 0xc6b5,
            dst_pa: 0x1_2345_6000,
            elements: 0x1_0000,
            pattern: 0,
            pipelined: false,
            finish: Some((0x1_2000_4400, 7)),
            host_sema_va: 0x1_2000_4410,
            host_payload: 7,
        };
        let mut out = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset_v16(&m, &mut out), Some(24));
        assert_eq!(
            out,
            [
                0x2001_0000, 0x0000_c6b5, // SET_OBJECT AMPERE_DMA_COPY_A
                0x2003_01c0, 0x0000_0000, 0x0000_0000, 0x0303_5454, // CONST_A, CONST_B, COMPONENTS
                0x2001_0099, 0x0000_0000, // SET_DST_PHYS_MODE LOCAL_FB
                0x2002_0102, 0x0000_0001, 0x2345_6000, // OFFSET_OUT_UPPER/LOWER
                0x2001_0106, 0x0001_0000, // LINE_LENGTH_IN = 1 MiB / 16
                0x2003_0090, 0x0000_0001, 0x2000_4400, 0x0000_0007, // SET_SEMAPHORE_A/B/PAYLOAD
                0x2001_00c0, 0x0400_258e, // LAUNCH_DMA physical, flush, one-word semaphore
                0x2004_0004, 0x0000_0001, 0x2000_4410, 0x0000_0007, 0x0110_0002, // SEMAPHOREA-D
            ]
        );

        let mid = CePhysMemsetV16 {
            pattern: 0x0123_4567_89ab_cdef,
            pipelined: true,
            finish: None,
            ..m
        };
        let mut out2 = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset_v16(&mid, &mut out2), Some(20));
        assert_eq!(&out2[..3], &out[..3]);
        assert_eq!(&out2[3..6], &[0x89ab_cdef, 0x0123_4567, 0x0303_5454]);
        assert_eq!(&out2[6..13], &out[6..13]);
        assert_eq!(&out2[13..15], &[0x2001_00c0, 0x0400_2581]);
        assert_eq!(&out2[15..20], &out[19..24]);
        assert_eq!(&out2[20..], &[0u32; 4]);

        // A 20-word buffer fits a non-final block only.
        let mut short = [0u32; 20];
        assert_eq!(encode_ce_phys_memset_v16(&mid, &mut short), Some(20));
        assert_eq!(encode_ce_phys_memset_v16(&m, &mut short), None);
    }

    #[test]
    #[rustfmt::skip]
    fn v16_phys_memset_block_refuses_out_of_range_fields() {
        let ok = CePhysMemsetV16 {
            class_engine_id: 0xc6b5,
            dst_pa: 0x20_0000,
            elements: 0x100,
            pattern: 0,
            pipelined: false,
            finish: Some((0x1_2000_4400, 1)),
            host_sema_va: 0x1_2000_4410,
            host_payload: 1,
        };
        let mut out = [0u32; CE_PHYS_MEMSET_V16_MAX_WORDS];
        assert!(encode_ce_phys_memset_v16(&ok, &mut out).is_some());
        // The last element may end exactly at 2^49.
        let top = CePhysMemsetV16 {
            dst_pa: CE_ADDR_LIMIT - 0x1000,
            ..ok
        };
        assert!(encode_ce_phys_memset_v16(&top, &mut out).is_some());
        let bad = [
            CePhysMemsetV16 { elements: 0, ..ok },
            CePhysMemsetV16 { dst_pa: 0x20_0008, ..ok },
            CePhysMemsetV16 { dst_pa: CE_ADDR_LIMIT - 0xff0, ..ok },
            CePhysMemsetV16 { dst_pa: CE_ADDR_LIMIT, ..ok },
            CePhysMemsetV16 { dst_pa: u64::MAX - 0xf, ..ok },
            CePhysMemsetV16 { finish: Some((CE_ADDR_LIMIT, 1)), ..ok },
            CePhysMemsetV16 { finish: Some((0x1_2000_4402, 1)), ..ok },
            CePhysMemsetV16 { host_sema_va: HOST_SEMA_ADDR_LIMIT, ..ok },
            CePhysMemsetV16 { host_sema_va: 0x1_2000_4411, ..ok },
        ];
        for b in bad.iter() {
            let mut o = [0x5a5a_5a5au32; CE_PHYS_MEMSET_V16_MAX_WORDS];
            assert_eq!(encode_ce_phys_memset_v16(b, &mut o), None, "{b:?}");
            assert_eq!(o, [0x5a5a_5a5au32; CE_PHYS_MEMSET_V16_MAX_WORDS]);
        }
    }

    #[test]
    fn v16_sem5c_block_matches_clca6f_and_refuses_bad_fields() {
        let m = CePhysMemsetV16 {
            class_engine_id: 0xcab5,
            dst_pa: 0x1_2345_6000,
            elements: 0x1_0000,
            pattern: 0,
            pipelined: false,
            finish: Some((0x1_2000_4400, 7)),
            host_sema_va: 0x1_2000_4410,
            host_payload: 7,
        };
        let mut out = [0u32; CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset_v16_sem5c(&m, &mut out), Some(25));
        assert_eq!(
            out,
            [
                0x2001_0000, 0x0000_cab5, // SET_OBJECT BLACKWELL_DMA_COPY_B
                0x2003_01c0, 0x0000_0000, 0x0000_0000, 0x0303_5454,
                0x2001_0099, 0x0000_0000,
                0x2002_0102, 0x0000_0001, 0x2345_6000,
                0x2001_0106, 0x0001_0000,
                0x2003_0090, 0x0000_0001, 0x2000_4400, 0x0000_0007,
                0x2001_00c0, 0x0400_258e,
                0x2005_0017, 0x2000_4410, 0x0000_0001, 0x0000_0007, 0x0000_0000, 0x0000_0001,
            ]
        );

        let mid = CePhysMemsetV16 {
            pipelined: true,
            finish: None,
            ..m
        };
        let mut out2 = [0u32; CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset_v16_sem5c(&mid, &mut out2), Some(21));
        assert_eq!(&out2[15..21], &out[19..25]);

        // 24 words fits legacy GA100 only, not a finish sem5c block (needs 25).
        let mut short24 = [0x5a5a_5a5au32; 24];
        assert_eq!(encode_ce_phys_memset_v16_sem5c(&m, &mut short24), None);
        assert_eq!(short24, [0x5a5a_5a5au32; 24]);

        // 20 words is too short even for non-finish sem5c (needs 21).
        let mut short20 = [0x5a5a_5a5au32; 20];
        assert_eq!(encode_ce_phys_memset_v16_sem5c(&mid, &mut short20), None);
        assert_eq!(short20, [0x5a5a_5a5au32; 20]);

        // 57-bit host semaphore VA accepted, >= 2^57 or unaligned refused without touching out.
        let hi57 = CePhysMemsetV16 {
            host_sema_va: HOST_SEM_5C_ADDR_LIMIT - 4,
            ..m
        };
        assert_eq!(encode_ce_phys_memset_v16_sem5c(&hi57, &mut out), Some(25));
        assert_eq!(out[20], 0xffff_fffc);
        assert_eq!(out[21], 0x01ff_ffff);

        for bad_va in [HOST_SEM_5C_ADDR_LIMIT, 0x1_2000_4412] {
            let mut o = [0x5a5a_5a5au32; CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS];
            let bad = CePhysMemsetV16 {
                host_sema_va: bad_va,
                ..m
            };
            assert_eq!(encode_ce_phys_memset_v16_sem5c(&bad, &mut o), None);
            assert_eq!(o, [0x5a5a_5a5au32; CE_PHYS_MEMSET_V16_SEM5C_MAX_WORDS]);
        }
    }

    #[test]
    fn memset_launch_split_matches_ceutils_loop() {
        const GIB: u64 = 1 << 30;
        assert_eq!(
            ce_memset_launch(0x20_0000, 0x10_0000, GIB, 0),
            Some((0x20_0000, 0x10_0000, true))
        );
        assert_eq!(ce_memset_launch(0x20_0000, 0x10_0000, GIB, 1), None);
        assert_eq!(
            ce_memset_launch(0x20_0000, GIB, GIB, 0),
            Some((0x20_0000, 0x4000_0000, true))
        );
        let len = 2 * GIB + GIB / 2;
        assert_eq!(ce_memset_launch_count(len, GIB), 3);
        assert_eq!(
            ce_memset_launch(0x20_0000, len, GIB, 0),
            Some((0x20_0000, 0x4000_0000, false))
        );
        assert_eq!(
            ce_memset_launch(0x20_0000, len, GIB, 1),
            Some((0x4020_0000, 0x4000_0000, false))
        );
        assert_eq!(
            ce_memset_launch(0x20_0000, len, GIB, 2),
            Some((0x8020_0000, 0x2000_0000, true))
        );
        assert_eq!(ce_memset_launch(0x20_0000, len, GIB, 3), None);
        // Lines never exceed CE_MAX_BYTES_PER_LINE, whatever the cap asked for.
        assert_eq!(
            ce_memset_launch(0, 1 << 33, u64::MAX, 0),
            Some((0, 0xffff_ffff, false))
        );
        assert_eq!(ce_memset_launch_count(1 << 33, u64::MAX), 3);
        assert_eq!(ce_memset_launch(0, 0, GIB, 0), None);
        assert_eq!(ce_memset_launch(u64::MAX - 0xfff, 0x2000, GIB, 0), None);
        assert_eq!(ce_memset_launch_count(0, GIB), 0);
        assert_eq!(ce_memset_launch_count(1, 0), 0);
    }

    #[test]
    fn semaphore_compare_is_wrap_safe() {
        assert!(sema_reached(5, 5));
        assert!(sema_reached(6, 5));
        assert!(!sema_reached(4, 5));
        assert!(sema_reached(0, 0xffff_ffff));
        assert!(sema_reached(3, 0xffff_fffe));
        assert!(!sema_reached(0xffff_ffff, 0));
        assert!(!sema_reached(0xffff_fffe, 3));
    }

    #[test]
    fn pushbuffer_emits_set_object_and_phys_memset() {
        let m = CePhysMemset {
            class_engine_id: 0xc6b5,
            dst_pa: 0x40_0000,
            bytes: 0x2000,
            pattern: 0,
            pipelined: true,
            finish: Some((0x1_2000_4440, 9)),
            host_sema_va: 0x1_2000_4400,
            host_payload: 1,
        };
        let mut pb: PushBuffer<32> = PushBuffer::new();
        assert!(pb.push_ce_phys_memset(&m));
        let mut want = [0u32; CE_PHYS_MEMSET_MAX_WORDS];
        assert_eq!(encode_ce_phys_memset(&m, &mut want), Some(24));
        assert_eq!(pb.as_slice(), &want[..]);
        assert!(pb.push_set_object(SUBCH_RM, 0x1_c6b5));
        assert_eq!(&pb.as_slice()[24..], &[0x2001_0000, 0xc6b5]);
        // No room for another full block: nothing is emitted.
        assert!(!pb.push_ce_phys_memset(&m));
        assert_eq!(pb.as_slice().len(), 26);
    }

    #[test]
    fn push_ce_memcopy_and_host_semaphore_encode_exact_words() {
        let mut pb: PushBuffer<16> = PushBuffer::new();
        assert!(pb.push_ce_memcopy(0x0000_0001_2000_0000, 0x0000_0002_3000_0000, 0x1000));
        assert!(pb.push_host_semaphore_release64(0x0000_0007_0000_1000, 0x0000_0000_0000_002a));
        assert_eq!(
            pb.as_slice(),
            &[
                method_inc(SUBCH_COPY_ENGINE, CE_OFFSET_IN_UPPER, 4),
                0x2,
                0x3000_0000,
                0x1,
                0x2000_0000,
                method_inc(SUBCH_COPY_ENGINE, CE_LINE_LENGTH_IN, 1),
                0x1000,
                0x2001_80c0,
                0x0000_0185,
                method_inc(SUBCH_HOST, HOST_SEM_ADDR_LO, 5),
                0x0000_1000,
                0x7,
                0x2a,
                0x0,
                0x0110_0001,
            ]
        );
    }

    #[test]
    fn ce_phys_copy_batch_ga100_and_gb202_exact_words() {
        let ga_spec = CePhysCopyBatchSpec {
            class_engine_id: 0xc6b5,
            ce_sema_va: 0x1_3001_0400,
            ce_payload: 7,
            host_sema_va: 0x1_3001_0410,
            host_payload: 7,
            use_host_sem_5c: false,
            disable_plc: false,
            addr_limit_57: false,
        };
        let ops1 = [CePhysCopyOp {
            src_pa: 0x2_0010_0000,
            dst_pa: 0x4_0000_2000,
            bytes: 4096,
        }];
        let mut out = [0u32; 64];
        let n = encode_ce_phys_copy_batch(&ga_spec, &ops1, &mut out).unwrap();
        assert_eq!(n, ce_phys_copy_batch_words(1, false));
        assert_eq!(n, 25);
        assert_eq!(
            &out[..n],
            &[
                method_inc(SUBCH_RM, HOST_SET_OBJECT, 1),
                0xc6b5,
                method_inc(SUBCH_RM, CE_SET_SRC_PHYS_MODE, 2),
                1,
                0,
                method_inc(SUBCH_RM, CE_OFFSET_IN_UPPER, 4),
                0x2,
                0x0010_0000,
                0x4,
                0x0000_2000,
                method_inc(SUBCH_RM, CE_LINE_LENGTH_IN, 1),
                4096,
                method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1),
                0x0000_3182,
                method_inc(SUBCH_RM, CE_SET_SEMAPHORE_A, 3),
                0x1,
                0x3001_0400,
                7,
                method_inc(SUBCH_RM, CE_LAUNCH_DMA, 1),
                0x0000_000c,
                method_inc(SUBCH_RM, HOST_SEMAPHORE_A, 4),
                0x1,
                0x3001_0410,
                7,
                HOST_SEMAPHORED_RELEASE_4B_NOWFI,
            ]
        );

        let gb_spec = CePhysCopyBatchSpec {
            class_engine_id: 0xcab5,
            ce_sema_va: 0x1_3001_0400,
            ce_payload: 42,
            host_sema_va: 0x1_3001_0410,
            host_payload: 42,
            use_host_sem_5c: true,
            disable_plc: true,
            addr_limit_57: true,
        };
        let ops2 = [
            CePhysCopyOp {
                src_pa: 0x3_0000_0000,
                dst_pa: 0x8_0000_0000,
                bytes: 4096,
            },
            CePhysCopyOp {
                src_pa: 0x3_0000_1000,
                dst_pa: 0x8_0000_5000,
                bytes: 512,
            },
        ];
        let n2 = encode_ce_phys_copy_batch(&gb_spec, &ops2, &mut out).unwrap();
        assert_eq!(n2, ce_phys_copy_batch_words(2, true));
        assert_eq!(n2, 35);
        assert_eq!(out[13], 0x0400_3182);
        assert_eq!(out[22], 0x0400_3181);
        assert_eq!(out[28], 0x0400_000c);
        assert_eq!(
            &out[29..35],
            &[
                method_inc(SUBCH_RM, HOST_SEM_ADDR_LO, 5),
                0x3001_0410,
                0x1,
                42,
                0,
                HOST_SEM_EXECUTE_RELEASE_32BIT_NOWFI,
            ]
        );

        assert_eq!(ce_phys_copy_batch_words(64, true), 593);
        assert_eq!(ce_phys_copy_batch_words(64, false), 592);
    }

    #[test]
    fn ce_phys_copy_batch_validation_rejects_bad_inputs() {
        let spec = CePhysCopyBatchSpec {
            class_engine_id: 0xc6b5,
            ce_sema_va: 0x1_3001_0400,
            ce_payload: 1,
            host_sema_va: 0x1_3001_0410,
            host_payload: 1,
            use_host_sem_5c: false,
            disable_plc: false,
            addr_limit_57: false,
        };
        let good = [CePhysCopyOp {
            src_pa: 0x1000,
            dst_pa: 0x2000,
            bytes: 512,
        }];
        let mut out = [0u32; 32];
        assert!(encode_ce_phys_copy_batch(&spec, &[], &mut out).is_none());
        assert!(encode_ce_phys_copy_batch(&spec, &good, &mut out[..24]).is_none());
        assert!(encode_ce_phys_copy_batch(
            &spec,
            &[CePhysCopyOp { src_pa: 0x1004, dst_pa: 0x2000, bytes: 512 }],
            &mut out
        )
        .is_none());
        assert!(encode_ce_phys_copy_batch(
            &spec,
            &[CePhysCopyOp { src_pa: 0x1000, dst_pa: 0x2004, bytes: 512 }],
            &mut out
        )
        .is_none());
        assert!(encode_ce_phys_copy_batch(
            &spec,
            &[CePhysCopyOp { src_pa: 0x1000, dst_pa: 0x2000, bytes: 0 }],
            &mut out
        )
        .is_none());
        assert!(encode_ce_phys_copy_batch(
            &spec,
            &[CePhysCopyOp { src_pa: 0x1000, dst_pa: 0x2000, bytes: 516 }],
            &mut out
        )
        .is_none());
        let high = [CePhysCopyOp {
            src_pa: CE_ADDR_LIMIT,
            dst_pa: 0x2000,
            bytes: 512,
        }];
        assert!(encode_ce_phys_copy_batch(&spec, &high, &mut out).is_none());
        let mut gb = spec;
        gb.use_host_sem_5c = true;
        gb.addr_limit_57 = true;
        assert!(encode_ce_phys_copy_batch(&gb, &high, &mut out).is_some());
    }
}
