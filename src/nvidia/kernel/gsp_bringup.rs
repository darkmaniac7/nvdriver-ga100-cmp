//! Live-ready Turing-Blackwell GSP-RM firmware loader, boot handshake driver,
//! and persistent RPC forwarding bridge (`GspRpcSession`).
//!
//! Pre-GSP architectures (Maxwell, Pascal, Volta) remain on the pre-GSP first-open
//! path in `adapter_start.rs`. Turing (`TU10x`/`TU11x`), Ampere (`GA10x`),
//! Ada (`AD10x`), Hopper (`GH100`), and Blackwell (`GB10x`/`GB20x`) route here via
//! `BootId::from_pmc_boot(pmc_boot_0, pmc_boot_42)`.
//!
//! REA symbols wired from `nv-kernel.o_binary` (580.178.04):
//! - `_nv054965rm` / `_nv054967rm`: `rpc_message_header_v` init
//! - `_nv000343rm` / `_nv000342rm`: `GspMsgQueueSendCommand` / `ReceiveStatusMessage`
//! - `_nv013893rm`: `CONTINUATION_RECORD` (`0x47`) fragmentation & reassembly
//! - `_nv041450rm`: `kgspWaitForRmInitDone` (`GSP_INIT_DONE` `0x1001`, `GSP_RUN_CPU_SEQUENCER` `0x1002`, `GSP_POST_NOCAT_RECORD` `0x1020`)
//! - `_nv054434rm`: `ALLOC_ROOT` (`0x02`)
//! - `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`)
//! - `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`)
//! - `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`)
//! - `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`)
//! - `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`)
//! - `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`)
use crate::{
    dma::{LinuxDma, Radix3Buffer},
    gpu::{GpuLease, LockedGpuRegisters},
};
use core::{
    ffi::c_void,
    mem, ptr,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::{Backend, Backing, DeviceMapping},
    gpu::{
        chip_arch::{ArchFamily, BootId},
        fsp_cot,
        ga100_intr,
        gsp_boot::{
            encode_gsp_system_info_580, init_shared_msgq_580, init_shared_msgq_615,
            msgq_580_rx_pop, write_libos_log_header_pages, GspArgumentsCached580,
            GspArgumentsCached615, GspBootstrapClass, select_gsp_boot_route_for_chip,
            validate_gsp_bringup_level, GspBootRoute, GspFirmwareChipFamily, GspFwWprMeta,
            GspSystemInfo580Inputs, LibosMemoryRegionInitArgument, LibosMemoryRegionKind,
            LibosMemoryRegionLoc, Msgq615RxPop, GSP_ARGUMENTS_CACHED_580_BYTES,
            GSP_ARGUMENTS_CACHED_615_BYTES, GSP_PCI_CONFIG_MIRROR_BASE_GH100,
            GSP_PCI_CONFIG_MIRROR_SIZE_GH100, MSGQ_580_SHARED_BYTES, MSGQ_615_HDR_BYTES_NO_ENC,
            MSGQ_615_SHARED_BYTES, NV_PGSP_MSGQ_HEAD_0, NV_PGSP_MSGQ_TAIL_0,
        },
        gsp_booter_ga100,
        gsp_falcon_hs::{self, BooterError, Tu102Context},
        gsp_image,
        gsp_rpc::{
            event, func, ContinuationAssembler, DupObjectPayload, FreePayload, GspAbiVersion,
            GspPostNocatRecord, MapMemoryDmaPayload, RmAllocHeader, RmControlHeader,
            unpack_message, ContinuationSplitter, RpcHeader,
            UnloadingGuestDriverPayload, ALLOC_ROOT_PAYLOAD_BYTES, DEFAULT_GSP_ABI,
            DUP_OBJECT_PAYLOAD_BYTES, FREE_PAYLOAD_BYTES, MAP_MEMORY_DMA_PAYLOAD_BYTES,
            MSG_ELEM_HEADER_BYTES, MSG_ELEM_HDR_620_NO_ENC, MSG_PAGE_BYTES,
            gmcapi_cmd, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC, NV_PGSP_QUEUE_HEAD_0,
            RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES, RPC_HEADER_BYTES,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        },
        gsp_rpc_580::{
            DupObjectParams580, Gsp580Host, Gsp580RpcClient, GspStaticConfigInfo580,
            GspStaticConfigSummary580, MapMemoryDmaParams580, UnmapMemoryDmaParams580,
            NVOS54_FLAGS_FINN_SERIALIZED, NVOS64_FLAGS_FINN_SERIALIZED, RMAPI_RPC_FLAGS_NONE,
            RMAPI_RPC_FLAGS_SERIALIZED, RPC_WAIT_TIMEOUT_US, RpcHealth,
        },
        gsp_rpc_615::{
            encode_gsp_system_info_615, GmcApiHeader, Gsp615Host, Gsp615RpcClient,
            GspLoadExecGenericBootloaderParams, GspStaticConfigExt615, MapMemoryDmaParams615,
            RcTriggeredHeader615, UnmapMemoryDmaParams615, GMCAPI_HEADER_BYTES,
        },
        gsp_sequencer::SequencerHost,
        gsp_transport::{self, GspBootConfig, RingIndices, PRIMARY_QUEUE_ID},
        registers::RegisterIo,
    },
};

const GSP_RING_PAGES: u32 = 4;
const GSP_RING_BYTES: usize = (GSP_RING_PAGES as usize) * MSG_PAGE_BYTES;
const GSP_SCRATCH_BYTES: usize = 2 * MSG_PAGE_BYTES;
/// Largest 580 status-queue element: 16 pages (`GSP_MSG_QUEUE_ELEMENT_SIZE_MAX`).
const GSP_580_RX_FRAME_BYTES: usize = 16 * MSG_PAGE_BYTES;
/// Maximum payload bytes buffered in the heap-allocated `GspWorkspace` per RPC call.
pub const GSP_MAX_RPC_PAYLOAD: usize = 4 * MSG_PAGE_BYTES;
/// Per-packet RPC chunk cap (`MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES = 0xfd0`) so
/// every packet fits in one 4 KiB ring slot and larger payloads exercise `CONTINUATION_RECORD`.
pub const GSP_PACKET_MAX_RPC_BYTES: usize = MSG_PAGE_BYTES - MSG_ELEM_HEADER_BYTES;
const GSP_WPR_META_DMA_BYTES: u64 = 0x1000;
const GSP_DEFAULT_FB_SIZE: u64 = 16u64 << 30;
const GSP_BOOT_POLL_ITERS: u32 = 750;
/// Bound on the wait for `GSP_INIT_DONE` on the Turing-class path. Stock waits
/// `GPU_TIMEOUT_DEFAULT` (4 s on Linux); the extra margin only matters when the boot fails.
const GSP_TU102_INIT_DONE_TIMEOUT_MS: u32 = 10_000;
/// Bound on the wait for GSP-RM to suspend after `UNLOADING_GUEST_DRIVER`.
const GSP_TU102_SUSPEND_TIMEOUT_US: u32 = 4_000_000;
/// ~5 seconds max per hung RPC (200 x 10 us + 4800 x 1 ms); healthy RPCs reply in <2 ms.
const GSP_RPC_POLL_ITERS: u32 = 5_000;
const REG_PFB_CSTATUS: u32 = 0x0010_0ce0;
const MAX_GSP_SESSIONS: usize = 8;

const NOTE_GSP_STAGE: u32 = 0x4753_0001;
const NOTE_GSP_FAMILY: u32 = 0x4753_0002;
const NOTE_GSP_FW_STATUS: u32 = 0x4753_0003;
const NOTE_GSP_SEQ_CMDS: u32 = 0x4753_0004;
const NOTE_GSP_UNLOAD: u32 = 0x4753_0005;
const NOTE_GSP_RADIX3_OK: u32 = 0x4753_0006;
const NOTE_GSP_BOOTER_STATUS: u32 = 0x4753_0007;
const NOTE_GSP_FB_MB: u32 = 0x4753_0008;
const NOTE_GSP_MSGQ_OK: u32 = 0x4753_0009;
// Turing-class (GA100) Booter path. Values are raw register contents unless noted.
/// `check_ready_to_boot` status (0 = GFW boot complete, WPR2 down, RISC-V present).
const NOTE_GSP_READY: u32 = 0x4753_000a;
/// `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` as read after GFW boot.
const NOTE_GSP_LMR: u32 = 0x4753_000b;
/// SEC2 `MAILBOX0` after Booter Load (0 = success, otherwise Booter's error code).
const NOTE_GSP_SEC2_MBOX0: u32 = 0x4753_000c;
const NOTE_GSP_WPR2_LO: u32 = 0x4753_000d;
const NOTE_GSP_WPR2_HI: u32 = 0x4753_000e;
/// GSP `MAILBOX0` (libos status; `0x8000_0000` = processor suspended).
const NOTE_GSP_MBOX0: u32 = 0x4753_000f;
/// `NV_PRISCV_RISCV_CORE_SWITCH_RISCV_STATUS` (bit 0 = RISC-V core active).
const NOTE_GSP_RISCV: u32 = 0x4753_0010;
/// Booter Unload: SEC2 `MAILBOX0` (0 = WPR2 torn down), `0x8000_0000 | status` on failure,
/// `0xffff_ffff` when it was skipped because WPR2 was not up.
const NOTE_GSP_UNLOAD_SEC2: u32 = 0x4753_0011;
/// Stop check after teardown (0 = the GSP engine reset completed, the GSP RISC-V core reads
/// back inactive and its Falcon core halted, and SEC2 reads back halted; DMA is only freed in
/// that case). Otherwise the first failure, the GSP's before SEC2's: a reset's own error,
/// `0x42` for a PRI-error or all-ones readback, `0x62` for a core still running.
const NOTE_GSP_QUIESCE: u32 = 0x4753_0012;
/// `GspFwWprMeta.gspFwWprStart >> 12` and `gspFwWprEnd >> 12` as handed to Booter.
const NOTE_GSP_META_WPR_START: u32 = 0x4753_0013;
const NOTE_GSP_META_WPR_END: u32 = 0x4753_0014;
/// Low 32 bits of the LOGINIT put pointer (non-zero = libos started logging).
const NOTE_GSP_LOGINIT_PUT: u32 = 0x4753_0015;
/// Status of the wait for `GSP_INIT_DONE` (0 = received).
const NOTE_GSP_INIT_WAIT: u32 = 0x4753_0016;
/// Status of the wait for GSP-RM to suspend after `UNLOADING_GUEST_DRIVER` (0 = suspended).
const NOTE_GSP_SUSPEND: u32 = 0x4753_0017;
const NOTE_GSP_MBOX1: u32 = 0x4753_0018;
/// 615.71.09 teardown: the status-queue drain of the suspend wait stopped on an error before
/// GSP-RM suspended (`0x8000_0000 | status`; 0x25 for an undecodable frame or a failed
/// `EXEC_*` request). The teardown then polled `MAILBOX0` alone, and `NOTE_GSP_SUSPEND` carries
/// that poll's result ([`unload_615_for_teardown`]).
const NOTE_GSP_SUSPEND_DRAIN: u32 = 0x4753_001c;
/// `NV_PGC6_BSI_SECURE_SCRATCH_14` (boot-stage handoff bits).
const NOTE_GSP_SCRATCH14: u32 = 0x4753_0019;
/// GSP `FALCON_IRQSTAT`.
const NOTE_GSP_IRQSTAT: u32 = 0x4753_001a;
/// Low 32 bits of the LOGRM put pointer.
const NOTE_GSP_LOGRM_PUT: u32 = 0x4753_001b;
/// `NV_PGSP_MAILBOX(0..3)` (`kgspDumpMailbox_TU102`): `0x4753_0020 + i`.
const NOTE_GSP_PGSP_MAILBOX: u32 = 0x4753_0020;
/// 580.178.04 post-`GSP_INIT_DONE` handshake (`SET_GUEST_SYSTEM_INFO` + `_EXT` + `GET_GSP_STATIC_INFO`).
const NOTE_GSP_STATIC_INFO_STATUS: u32 = 0x4753_0024;
/// `GspStaticConfigInfo.fb_length >> 20` (MiB).
const NOTE_GSP_STATIC_INFO_FB_MB: u32 = 0x4753_0025;
/// `GspStaticConfigInfo.fbRegionInfoParams.numFBRegions`.
const NOTE_GSP_STATIC_INFO_REGIONS: u32 = 0x4753_0026;
/// Low 32 bits of `GspStaticConfigInfo.fbp_mask`.
const NOTE_GSP_STATIC_INFO_FBP_MASK: u32 = 0x4753_0027;
/// Static BAR1 1:1 2 MiB identity page-table setup status (`UPDATE_BAR_PDE` + `INVALIDATE_TLB`).
const NOTE_GSP_BAR1_PDE: u32 = 0x4753_0028;
/// One line per message received from GSP-RM while waiting for `GSP_INIT_DONE`:
/// its function/event code, its `rpc.length`, and its `rpc_result`.
const NOTE_GSP_EVENT: u32 = 0x4753_0030;
const NOTE_GSP_EVENT_LEN: u32 = 0x4753_0031;
const NOTE_GSP_EVENT_RESULT: u32 = 0x4753_0032;
/// `OS_ERROR_LOG` from GSP-RM: `exceptType` (the Xid); the text follows as a "bringup text" line.
const NOTE_GSP_OS_ERROR: u32 = 0x4753_0033;
/// A `GSP_RUN_CPU_SEQUENCER` buffer failed: status, then `bufferSizeDWord`, `cmdIndex`, and
/// the number of commands that had run.
const NOTE_GSP_SEQ_FAIL: u32 = 0x4753_0034;
const NOTE_GSP_SEQ_SIZE: u32 = 0x4753_0035;
const NOTE_GSP_SEQ_INDEX: u32 = 0x4753_0036;
/// The REG_POLL that failed a `GSP_RUN_CPU_SEQUENCER` buffer (stock prints the same command):
/// `+0` its ordinal in the buffer (0 = the first command; a command count, not a dword offset
/// like `NOTE_GSP_SEQ_INDEX`), `+1` addr, `+2` mask, `+3` val, `+4` timeout (us, 0 = the default
/// timeout), `+5` error field, `+6` last value read, `+7` reads, `+8` us waited after the first
/// read.
const NOTE_GSP_SEQ_POLL_FAIL: u32 = 0x4753_0060;
/// `tmrSetCurrentTime` result (0 = PTIMER loaded with wall-clock time).
const NOTE_GSP_PTIMER: u32 = 0x4753_0037;
/// `NV_PFB_NISO_FLUSH_SYSMEM_ADDR` after programming the sysmem flush buffer.
const NOTE_GSP_FLUSH_ADDR: u32 = 0x4753_0038;
/// `0x2080_0a5c` decoded table length (upper 16) + `gsp_msgq_vector` (lower 16), or `0x8000_0000 | status`.
const NOTE_GSP_INTR_TABLE: u32 = 0x4753_0039;
/// Decoded `nonstall_leaf_masks[0]` from `0x2080_0a5c`.
const NOTE_GSP_INTR_NONSTALL: u32 = 0x4753_003a;
/// GA100 MSI IRQ arm result: mode (`1`=MSIX, `2`=MSI, `4`=INTx) or `0x8000_0000 | (-errno)`.
const NOTE_GSP_IRQ_ARM: u32 = 0x4753_003b;
/// Bitmask of CPU-tree leaves holding enabled vectors this driver does not own; they are
/// masked, never acknowledged (logged once per IRQ context).
const NOTE_GSP_IRQ_FOREIGN: u32 = 0x4753_003c;
/// The RPC session turned fatal: value = consecutive timeouts | 0x8000_0000 if the status
/// queue is corrupt. Later escapes fail fast with `NV_ERR_TIMEOUT` until teardown.
const NOTE_GSP_RPC_FATAL: u32 = 0x4753_003d;
/// The GSP vector made no progress for `GSP_IRQ_STORM_PASSES` consecutive passes and stays
/// masked (value = vector). GSP events are then drained only by RPC waiters.
const NOTE_GSP_IRQ_STORM: u32 = 0x4753_003e;
/// `EMPTY_MSI_STORM_PASSES` consecutive MSIs found nothing pending (value = count).
const NOTE_GSP_IRQ_EMPTY_MSI: u32 = 0x4753_003f;
/// The top half found `NV_PMC_BOOT_0` all-ones: the GPU fell off the bus (logged once).
const NOTE_GSP_IRQ_GPU_LOST: u32 = 0x4753_0040;
/// GB202 FSP pre-boot (BAR firewall disengage, secure boot, clock boost) status.
const NOTE_GSP_FSP_BOOT: u32 = 0x4753_0041;
/// GB202 FSP COT v2 send/response status.
const NOTE_GSP_FSP_COT: u32 = 0x4753_0042;
/// GB202 FSP target mask / priv lockdown / FMC handoff status.
const NOTE_GSP_FSP_LOCKDOWN: u32 = 0x4753_0043;
/// GB202 teardown (RISC-V halt) status.
const NOTE_GSP_GB202_TEARDOWN: u32 = 0x4753_0044;
/// GB202 staged first-load probe (`fsp_probe_only=1`) status: 0/1 = OK (boost off/on), bit 31 = error.
const NOTE_GSP_FSP_PROBE: u32 = 0x4753_0045;
/// Raw `PMC_BOOT_42` (`0x0000_0A00`) read during GB202 pre-boot / probe check.
const NOTE_GSP_BOOT42: u32 = 0x4753_0046;
/// B1 pre-boot busy/unhealthy bitmask (bit0=boot42, bit1=WPR2, bit2=RISCV, bit3=live session).
const NOTE_GSP_PRECHECK_BUSY: u32 = 0x4753_0047;
/// Problem #13: Dedicated note code for FSP ucode version in `note_gb202_fsp_state`
/// (distinct from `NOTE_GSP_RISCV = 0x4753_0010`).
const NOTE_GSP_FSP_UCODE_VER: u32 = 0x4753_0048;
/// Problem #12: Distinct `NOTE_GSP_STAGE` value for read-only `fsp_probe_only=1` completion
/// (distinct from `3`, which denotes GSP-RM booted).
const GSP_STAGE_FSP_PROBE_OK: u32 = 4;
/// GSP-RM could not be verified stopped (`0x47530012` non-zero), a runtime GB202 `CORE_RESET`
/// was refused, or a session's GSP-RM did not return `NV_OK` for `UNLOADING_GUEST_DRIVER`
/// (`0x47530005` non-zero): its DMA set is kept and GSP boots on this device are refused.
/// On Hopper+, the per-BDF `needs_flr` mark pins `THIS_MODULE` and clears ONLY after a
/// driver-performed Hopper+ FLR returns 0 and passes the full post-FLR wait + BAR0 gate
/// (`reset_done` is log-only and never clears it). On pre-Hopper (GA100), no driver FLR runs:
/// a pre-Hopper `needs_flr` mark does not pin `THIS_MODULE`, clears only when the module unloads,
/// and requires an external PCI FLR before every `insmod`.
/// Value: the latched errno. Also noted for each refused boot.
const NOTE_GSP_BOOT_DEAD: u32 = 0x4753_0050;
/// GSP Falcon `CPUCTL` (bit 4 = halted; it also reads 0x10 while GSP-RM runs on RISC-V).
const NOTE_GSP_CPUCTL: u32 = 0x4753_0051;
/// SEC2 Falcon `CPUCTL` (bit 4 = halted).
const NOTE_GSP_SEC2_CPUCTL: u32 = 0x4753_0052;
/// SEC2 part of the stop check after teardown (0 = SEC2 reads back halted, after Booter Unload
/// or, when that was skipped, after its own reset). Otherwise as for `NOTE_GSP_QUIESCE`.
const NOTE_GSP_QUIESCE_SEC2: u32 = 0x4753_0053;
/// The debug fuse read that picks the Booter images was refused (a PRI error or all ones, or
/// the register path failed): `0x8000_0000 | status`. A boot then fails before any engine is
/// started; a teardown runs the production Booter Unload image.
const NOTE_GSP_DEBUG_FUSE: u32 = 0x4753_0054;
/// errno latched by [`retire_gsp_boot`] (`EIO`).
const GSP_BOOT_DEAD_ERRNO: i32 = -5;
const GSP_LOG_RING_BYTES: u64 = 0x1_0000; // 64 KiB per LIBOS log buffer

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawPciSysinfo {
    bar0_phys: u64,
    bar0_bytes: u64,
    bar1_phys: u64,
    bar1_bytes: u64,
    bar2_phys: u64,
    bar2_bytes: u64,
    domain: u32,
    bus: u32,
    slot: u32,
    function: u32,
    vendor: u16,
    device: u16,
    subvendor: u16,
    subdevice: u16,
    revision: u8,
    is_primary: u8,
    bar0_64bit: u8,
    flr_supported: u8,
    link_cap: u32,
    total_vfs: u32,
    first_vf_offset: u32,
    vf_bar0: u64,
    vf_bar1: u64,
    vf_bar2: u64,
    max_user_va: u64,
    vf_bar1_64bit: u8,
    vf_bar2_64bit: u8,
    upstream_valid: u8,
    behind_bridge: u8,
    upstream_l0s_unsupported: u8,
    upstream_l1_unsupported: u8,
    hypervisor_type: u8,
    is_passthru: u8,
}
const _: () = assert!(core::mem::size_of::<RawPciSysinfo>() == 128);

static mut GSP_ABI: GspAbiVersion = DEFAULT_GSP_ABI;

/// Sets the active GSP-RM wire protocol ABI (`620` -> `R620` MCTP+NVDM, `580` -> `R580` legacy).
pub fn set_gsp_abi(abi: GspAbiVersion) {
    unsafe {
        *ptr::addr_of_mut!(GSP_ABI) = abi;
    }
}

/// Returns the active GSP-RM wire protocol ABI (default: `GspAbiVersion::R620` = `620.70.06`).
pub fn gsp_abi() -> GspAbiVersion {
    unsafe { *ptr::addr_of!(GSP_ABI) }
}

extern "C" {
    fn nv_rs_firmware_request(
        pci: *mut c_void,
        name: *const u8,
        data: *mut *const u8,
        size: *mut usize,
        handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_bringup_note_ratelimited(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_bringup_text(pci: *mut c_void, text: *const u8, len: u32);
    fn nv_rs_bringup_qwords(pci: *mut c_void, tag: u32, index: u32, data: *const u8, len: u32);
    fn nv_rs_bringup_dump(pci: *mut c_void, tag: *const u8, data: *const u8, len: u32);
    fn nv_rs_gsp_boot_dump() -> bool;
    fn nv_rs_clock_system_time(seconds: *mut u32, microseconds: *mut u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_sleep_us(microseconds: u32);
    fn nv_rs_os_sleep_range_us(min_us: u32, max_us: u32);
    fn nv_rs_clock_ktime_ns() -> u64;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
    fn nv_rs_pci_get(pci: *mut c_void) -> bool;
    fn nv_rs_pci_put(pci: *mut c_void);
    fn nv_rs_pci_is_removed(pci: *mut c_void) -> bool;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_hbm_slot_register(gpu_id: u32) -> i32;
    fn nv_rs_hbm_slot_lock(gpu_id: u32) -> i32;
    fn nv_rs_hbm_slot_unlock(slot: i32);
    fn nv_rs_hbm_slot_release(gpu_id: u32);
    fn nv_rs_hbm_slot_release_all();
    fn nv_rs_ga100_hbm_schedule_backoff(gpu_id: u32);
    fn nv_rs_ga100_hbm_cancel_backoff(gpu_id: u32);
    fn nv_rs_ga100_hbm_cancel_all_backoffs();
    fn nv_rs_unlock_ada_tensor() -> bool;
    fn nv_rs_ada_tensor_unlock_log(gpu_id: u32, status: u8, plm: u32, ss0: u32, ss1: u32);
    fn nv_rs_dyn_bar1_p2p() -> bool;
    fn nv_rs_unpriv_profiling() -> bool;
    fn nv_rs_disable_ecc() -> bool;
    fn nv_rs_registry_msi_options(
        global: *mut *const core::ffi::c_char,
        per_device: *mut *const core::ffi::c_char,
    ) -> u32;
    fn nv_rs_pci_gsp_sysinfo(pci: *mut c_void, out: *mut RawPciSysinfo) -> i32;
    fn nv_rs_pci_lease_p2p_topology(
        pci: *mut c_void,
        out: *mut crate::ga100_platform_hooks::RawP2pTopo,
    ) -> i32;
    fn nv_rs_pci_self_read_config32(pci: *mut c_void, offset: u32, value: *mut u32) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
    fn nv_rs_pci_mark_boot_dead(pci: *mut c_void, err: i32);
    fn nv_rs_pci_boot_dead_err(pci: *mut c_void) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_uvm_pt_ce_write() -> bool;
    fn nv_rs_fsp_probe_only() -> bool;
    fn nv_rs_runtime_engines() -> bool;
    fn nv_rs_gsp_rpc_lock();
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_gsp_rpc_trylock() -> i32;
    fn nv_rs_gsp_rpc_unlock();
    fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
    fn nv_rs_gsp_os_error_log(
        pci: *mut c_void,
        xid: u32,
        chid: u32,
        runlist: u32,
        msg: *const u8,
        msg_len: u32,
    );
    fn nv_rs_gsp_rc_error_log(
        pci: *mut c_void,
        xid: u32,
        chid: u32,
        engine_type: u32,
        scope: u32,
        level: u32,
        fault_addr: u64,
        fault_type: u32,
    );
    fn nv_rs_l2_sysmem_evict_enabled() -> bool;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_vram_scrub_ce_gb202() -> bool;
    fn nv_rs_mc_service_nonstall_drain_enabled() -> bool;
    fn nv_rs_uvm_destroy_tlb_flush_enabled() -> bool;
    fn nv_rs_gsp_l2_evict_warn(
        pci: *mut c_void,
        gpu_id: u32,
        status_code: u32,
        reg: u32,
        last_val: u32,
        elapsed_ns: u64,
    );
    fn nv_rs_gsp_l2_evict_latch_warn(
        pci: *mut c_void,
        gpu_id: u32,
        status_code: u32,
        reg: u32,
        last_val: u32,
        timeouts: u32,
        faults: u32,
    );
    fn nv_rs_gsp_l2_quarantine_log(
        pci: *mut c_void,
        gpu_id: u32,
        pages: u64,
        total_pages: u64,
        total_events: u32,
        on_teardown: bool,
    );
    fn nv_rs_live_pci_irq() -> bool;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_irq_cold_capabilities(
        pci: *mut c_void,
        query_msix: bool,
        msix_vectors: *mut u32,
        msi_capable: *mut bool,
        legacy_irq_present: *mut bool,
    ) -> i32;
    fn nv_rs_irq_prepare_driver_pci(
        pci: *mut c_void,
        msi_config: u32,
        admitted_msix_vectors: u32,
        msi_capable: bool,
        legacy_irq_present: bool,
        ops: *const crate::irq::IrqCallbacks,
        context: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_close(irq: *mut c_void) -> i32;
    fn nv_rs_irq_mode(irq: *const c_void) -> u32;
    fn nv_rs_irq_msi_enabled(irq: *const c_void) -> bool;
    fn nv_rs_irq_wake_thread(irq: *mut c_void, index: u32);
}

/// RAII mutex guard serializing all `GSP_SESSIONS` mutations, `SWAP_RX` RPC traffic,
/// and session teardowns across `rmapi_node`, `uvm_iface`, and PCI `remove`.
struct GspRpcGuard;

impl GspRpcGuard {
    #[inline]
    fn lock() -> Self {
        unsafe { nv_rs_gsp_rpc_lock() };
        Self
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[inline(never)]
    fn try_lock_timeout(timeout_ns: u64) -> Option<Self> {
        if unsafe { nv_rs_gsp_rpc_trylock() } != 0 {
            return Some(Self);
        }
        let t0 = unsafe { nv_rs_clock_ktime_ns() };
        let deadline = t0.saturating_add(timeout_ns);
        let mut spins = 0u32;
        loop {
            if unsafe { nv_rs_gsp_rpc_trylock() } != 0 {
                return Some(Self);
            }
            spins = spins.wrapping_add(1);
            let now = unsafe { nv_rs_clock_ktime_ns() };
            let elapsed_done = if t0 == 0 && now == 0 {
                spins >= 32
            } else {
                now >= deadline
            };
            if elapsed_done || spins >= 200_000 {
                return None;
            }
            if spins < 16 {
                core::hint::spin_loop();
            } else {
                unsafe { nv_rs_os_sleep_range_us(20, 50) };
            }
        }
    }
}

impl Drop for GspRpcGuard {
    #[inline]
    fn drop(&mut self) {
        unsafe { nv_rs_gsp_rpc_unlock() };
    }
}

#[inline]
fn zero_bytes_novec(dst: &mut [u8]) {
    let (chunks, rem) = dst.as_chunks_mut::<8>();
    for c in chunks {
        *c = core::hint::black_box(0u64).to_ne_bytes();
    }
    for b in rem {
        *b = core::hint::black_box(0);
    }
}

#[inline]
fn copy_bytes_novec(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<8>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<8>();
    for (d, s) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        *d = core::hint::black_box(u64::from_ne_bytes(*s)).to_ne_bytes();
    }
    for (d, s) in d_rem.iter_mut().zip(s_rem.iter()) {
        *d = core::hint::black_box(*s);
    }
}

#[inline]
fn rd_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn rd_u64_le(buf: &[u8], off: usize) -> u64 {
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
fn wr_u32_le(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
fn wr_u64_le(buf: &mut [u8], off: usize, val: u64) {
    let b = val.to_le_bytes();
    let mut i = 0usize;
    while i < 8 {
        buf[off + i] = b[i];
        i += 1;
    }
}

struct LoadedGspFirmware {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedGspFirmware {
    unsafe fn request(pci: *mut c_void, family: GspFirmwareChipFamily) -> Result<Self, i32> {
        let name = gsp_image::firmware_filename_cstr_for_abi(family, gsp_abi()).ok_or(-95)?;
        let mut data = ptr::null();
        let mut size = 0usize;
        let mut handle = ptr::null_mut();
        let err = nv_rs_firmware_request(pci, name.as_ptr(), &mut data, &mut size, &mut handle);
        if err != 0 {
            return Err(err);
        }
        let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
        else {
            if !handle.is_null() {
                nv_rs_firmware_release(handle);
            }
            return Err(-5);
        };
        Ok(Self { handle, data, size })
    }

    unsafe fn request_ucodes(pci: *mut c_void, family: GspFirmwareChipFamily) -> Result<Self, i32> {
        let name = gsp_image::ucodes_filename_cstr_for_abi(family, gsp_abi()).ok_or(-95)?;
        let mut data = ptr::null();
        let mut size = 0usize;
        let mut handle = ptr::null_mut();
        let err = nv_rs_firmware_request(pci, name.as_ptr(), &mut data, &mut size, &mut handle);
        if err != 0 {
            return Err(err);
        }
        let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
        else {
            if !handle.is_null() {
                nv_rs_firmware_release(handle);
            }
            return Err(-5);
        };
        Ok(Self { handle, data, size })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }
}

impl Drop for LoadedGspFirmware {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}

/// Heap-allocated workspace keeping kernel stack frames well below 1,024 bytes.
pub(crate) struct GspWorkspace {
    wpr_meta: GspFwWprMeta,
    wpr_bytes: [u8; 256],
    cmdq: [u8; GSP_RING_BYTES],
    msgq: [u8; GSP_RING_BYTES],
    scratch: [u8; GSP_SCRATCH_BYTES],
    tx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    rx_payload: [u8; GSP_MAX_RPC_PAYLOAD],
    /// Receive buffer for one whole 580 status-queue element during boot and runtime RPCs.
    rx_frame: [u8; GSP_580_RX_FRAME_BYTES],
    /// Live 580.178.04 `SWAP_RX` synchronous RPC client state (heap-resident, zero stack copy).
    rpc_580: Gsp580RpcClient,
    /// Live 615.71.09 MSGQ v2.0 + MCTP/NVDM synchronous RPC/GMCAPI client state.
    rpc_615: Gsp615RpcClient,
    /// Cached 580.178.04 `GspStaticConfigInfo` (also populated from 615 NVKV static config).
    static_info_580: GspStaticConfigInfo580,
    /// Additional 615.71.09 static config fields returned by `GMCAPI_CMD_GSP_INIT`.
    static_ext_615: GspStaticConfigExt615,
    static_info_valid: bool,
    /// Decoded GA100 interrupt vector table from `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`).
    intr_table: ga100_intr::Ga100IntrVectorTable,
    intr_table_valid: bool,
    /// Authoritative GSP-RM FBPA HBM2e ECC state from `NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG`
    /// (`0x2080_0a1c`, `bEnabledEccFBPA`). Defaults to `false` (fail closed).
    fb_ecc_enabled: bool,
    /// True only once Static BAR1 1:1 VRAM access is active (physical ReBAR mode or static PTEs).
    static_bar1_ready: bool,
    /// Original `BAR1_BLOCK` (low word on Hopper/Blackwell `0x00B8_0F60`, single word on GA100 `0x00B8_0F40`)
    /// saved when switching BAR1 to physical ReBAR mode, restored prior to `UNLOADING_GUEST_DRIVER` teardown.
    saved_bar1_block: u32,
    /// Saved `BAR1_BLOCK_HIGH_ADDR` (`0x00B8_0F64`) on Hopper/Blackwell; 0 on GA100.
    saved_bar1_block_hi: u32,
    /// True only when `(saved_bar1_block, saved_bar1_block_hi)` holds a valid BAR1 snapshot
    /// (including `(0, 0)` for physical VIDMEM mode).
    saved_bar1_block_valid: bool,
    /// True when BAR1 uses Hopper/Blackwell split `0x00B8_0F60`/`0x00B8_0F64` registers.
    bar1_split_reg: bool,
    /// True only while BAR1 runs in physical mode (`BAR1_BLOCK` read back 0 after
    /// [`setup_580_static_bar1`] wrote it): BAR1 offset X then addresses FB byte X. Cleared by
    /// [`restore_saved_bar1_block`]. Required by both `chan_vram_pool` and the UVM PT pool.
    bar1_physical: bool,
    /// PCI BAR1 physical base GPA and length captured when physical BAR1 mode is armed.
    bar1_phys: u64,
    bar1_bytes: u64,
    /// PCI BDF captured in `populate_580_boot_queues` for `SET_GUEST_SYSTEM_INFO_EXT`.
    pci_domain: u32,
    pci_bus: u16,
    pci_slot: u16,
    /// Boot-time GA100 memory geometry (`LOCAL_MEMORY_RANGE`, 12-bit `LOWER_MAG`).
    ga100_boot_geom: Option<nv_rs_core::gpu::ga100_platform::Ga100MemoryGeometry>,
    /// Boot-time GA100 WPR2 top-of-VRAM bounds (populated in place).
    ga100_wpr2_bounds: nv_rs_core::gpu::ga100_platform::Ga100Wpr2Bounds,
    /// Post-`GET_GSP_STATIC_INFO` extended FB / late-PMA reconciliation plan (populated in place).
    ga100_ext_fb_plan: nv_rs_core::gpu::ga100_platform::Ga100ExtendedFbPlan,
    /// Live GA100 HBM2 MCLK PLL controller (initialized post-GSP, restored on teardown).
    ga100_hbm_ctrl: Option<nv_rs_core::gpu::ga100_platform::Ga100HbmRuntimeController>,
    /// Per-GPU opt-in GA100 HBM2e auto-backoff state (kept in heap workspace, outside 24B ctrl).
    ga100_hbm_backoff: Option<nv_rs_core::gpu::hbm_clock::Ga100HbmAutoBackoff>,
}

struct HeapWorkspace(NonNull<GspWorkspace>);

impl HeapWorkspace {
    fn allocate() -> Result<Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<GspWorkspace>()) }
            .cast::<GspWorkspace>();
        let Some(nn) = NonNull::new(raw) else {
            return Err(-12);
        };
        unsafe {
            // Initialize Option fields in place (zero stack struct copy) before first &mut access.
            let rpc = ptr::addr_of_mut!((*raw).rpc_580);
            ptr::write(ptr::addr_of_mut!((*rpc).last_nocat), None);
            ptr::write(ptr::addr_of_mut!((*rpc).last_os_error), None);
            let rpc615 = ptr::addr_of_mut!((*raw).rpc_615);
            ptr::write(ptr::addr_of_mut!((*rpc615).last_nocat), None);
            ptr::write(ptr::addr_of_mut!((*rpc615).last_os_error), None);
            (*rpc615).reset_in_place(RPC_WAIT_TIMEOUT_US);
            (*ptr::addr_of_mut!((*raw).static_ext_615)).reset_in_place();
            ptr::write(ptr::addr_of_mut!((*raw).static_info_valid), false);
            ptr::write(ptr::addr_of_mut!((*raw).intr_table_valid), false);
            ptr::write(ptr::addr_of_mut!((*raw).fb_ecc_enabled), false);
            (*ptr::addr_of_mut!((*raw).intr_table)).reset_in_place();
            ptr::write(ptr::addr_of_mut!((*raw).static_bar1_ready), false);
            ptr::write(ptr::addr_of_mut!((*raw).saved_bar1_block), 0);
            ptr::write(ptr::addr_of_mut!((*raw).saved_bar1_block_hi), 0);
            ptr::write(ptr::addr_of_mut!((*raw).saved_bar1_block_valid), false);
            ptr::write(ptr::addr_of_mut!((*raw).bar1_split_reg), false);
            ptr::write(ptr::addr_of_mut!((*raw).bar1_physical), false);
            ptr::write(ptr::addr_of_mut!((*raw).bar1_phys), 0);
            ptr::write(ptr::addr_of_mut!((*raw).bar1_bytes), 0);
            ptr::write(ptr::addr_of_mut!((*raw).ga100_boot_geom), None);
            ptr::write(
                ptr::addr_of_mut!((*raw).ga100_ext_fb_plan.extended_late_pma_pool),
                None,
            );
            ptr::write(ptr::addr_of_mut!((*raw).ga100_hbm_ctrl), None);
            ptr::write(ptr::addr_of_mut!((*raw).ga100_hbm_backoff), None);
            (*rpc).reset_in_place(0, 0, 0, RPC_WAIT_TIMEOUT_US);
        }
        Ok(Self(nn))
    }

    fn as_ref(&self) -> &GspWorkspace {
        unsafe { self.0.as_ref() }
    }

    fn as_mut(&mut self) -> &mut GspWorkspace {
        unsafe { self.0.as_mut() }
    }

    fn into_raw(self) -> *mut GspWorkspace {
        let ptr = self.0.as_ptr();
        mem::forget(self);
        ptr
    }
}

impl Drop for HeapWorkspace {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.0.as_ptr().cast()) };
    }
}

pub(crate) struct DmaBuffer {
    backing: Backing,
    mapping: DeviceMapping,
}

impl DmaBuffer {
    fn allocate(dma: &mut LinuxDma, bytes: u64) -> Result<Self, i32> {
        let backing = dma.allocate(bytes, 0x1000).map_err(|e| e.0)?;
        let mapping = match dma.map(&backing) {
            Ok(m) => m,
            Err(e) => {
                let _ = dma.release(&backing);
                return Err(e.0);
            }
        };
        Ok(Self { backing, mapping })
    }

    fn release(self, dma: &mut LinuxDma) {
        let _ = dma.unmap(&self.backing, &self.mapping);
        let _ = dma.release(&self.backing);
    }
}

/// Delays of this length or more sleep instead of spinning; both hosts only run in
/// sleepable process context (first open under the register mutex, fd release, module exit).
const GSP_SLEEP_THRESHOLD_US: u32 = 200;

#[inline]
fn gsp_delay_us(us: u32) {
    if us >= GSP_SLEEP_THRESHOLD_US {
        unsafe { nv_rs_os_sleep_us(us) };
    } else {
        unsafe { nv_rs_os_busy_us(us) };
    }
}

/// Short sleep for RPC waits (`usleep_range(min, min + min / 4 + 1)`); same process-context
/// rule as [`gsp_delay_us`]. `max_us` only bounds the requested range.
#[inline]
fn gsp_sleep_us(min_us: u32, max_us: u32) {
    let lo = min_us.max(1);
    let hi = max_us.max(lo);
    unsafe { nv_rs_os_sleep_range_us(lo, hi) };
}

/// Clock of the sequencer's REG_POLL deadlines: `ktime_get_ns`, as for the RPC waits. The host
/// unit-test build links no C adapter (and some lines stub `ktime` with a constant): its polls
/// count the delays they request instead.
#[inline]
fn gsp_poll_time_ns() -> Option<u64> {
    #[cfg(not(feature = "host"))]
    {
        Some(unsafe { nv_rs_clock_ktime_ns() })
    }
    #[cfg(feature = "host")]
    {
        None
    }
}

/// One jiffy in ns (`jiffies_to_usecs(1) * NSEC_PER_USEC`, as stock's
/// `os_get_monotonic_tick_resolution_ns`): the REG_POLL padding. The host unit-test build uses
/// the 1 ms fallback.
#[inline]
fn gsp_os_tick_ns() -> u64 {
    #[cfg(not(feature = "host"))]
    {
        crate::clock::LinuxClock.tick_resolution_ns()
    }
    #[cfg(feature = "host")]
    {
        nv_rs_core::gpu::gsp_sequencer::REG_POLL_FALLBACK_TICK_NS
    }
}

struct KernelSequencerHost<'a> {
    pci: *mut c_void,
    regs: &'a mut LockedGpuRegisters,
    reg_save_area: [u32; 8],
    /// Set on the Turing-class Booter path: enables the sequencer core opcodes.
    tu102: Option<Tu102Context>,
    /// Set on the GB202 FSP path: enables stock 580 sequencer core opcodes (`CORE_RESET/START/HALT`).
    gb202_chip_id0: Option<u32>,
}

impl RegisterIo for KernelSequencerHost<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.regs.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.regs.write32(offset, value)
    }
}

impl SequencerHost for KernelSequencerHost<'_> {
    fn delay_us(&mut self, us: u32) {
        gsp_delay_us(us);
    }
    fn poll_time_ns(&mut self) -> Option<u64> {
        gsp_poll_time_ns()
    }
    fn os_tick_ns(&mut self) -> u64 {
        gsp_os_tick_ns()
    }
    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }
    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        if let Some(ctx) = self.tu102 {
            gsp_falcon_hs::sequencer_core_op(self, &ctx, op)
        } else if let Some(chip_id0) = self.gb202_chip_id0 {
            fsp_cot::sequencer_core_op_gb202(self, chip_id0, GSP_TU102_SUSPEND_TIMEOUT_US, op)
        } else {
            Ok(())
        }
    }
}

/// Live PCI BAR0 + sequencer host used by `GspRpcSession` under `nv_rs_rmapi_lock`.
pub(crate) struct GspPciHost {
    pci: *mut c_void,
    reg_save_area: [u32; 8],
    tu102: Option<Tu102Context>,
    gb202_chip_id0: Option<u32>,
}

impl RegisterIo for GspPciHost {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(NvStatus(0x40))
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(NvStatus(0x40));
        }
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(NvStatus(0x40))
        }
    }
}

/// BAR0 of a live GA100 session for the replayable fault servicer ([`with_ga100_regs`]).
impl nv_rs_core::uvm::gsp_replayable::VfRegs for GspPciHost {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        RegisterIo::read32(self, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        RegisterIo::write32(self, offset, value)
    }
    fn delay_us(&mut self, us: u32) {
        gsp_delay_us(us);
    }
}

impl SequencerHost for GspPciHost {
    fn delay_us(&mut self, us: u32) {
        gsp_delay_us(us);
    }

    fn poll_time_ns(&mut self) -> Option<u64> {
        gsp_poll_time_ns()
    }

    fn os_tick_ns(&mut self) -> u64 {
        gsp_os_tick_ns()
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        let slot = self
            .reg_save_area
            .get_mut(index as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *slot = value;
        Ok(())
    }

    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        if let Some(ctx) = self.tu102 {
            gsp_falcon_hs::sequencer_core_op(self, &ctx, op)
        } else if let Some(chip_id0) = self.gb202_chip_id0 {
            let res =
                fsp_cot::sequencer_core_op_gb202(self, chip_id0, GSP_TU102_SUSPEND_TIMEOUT_US, op);
            if let Err(st) = res {
                if op == nv_rs_core::gpu::gsp_sequencer::opcode::CORE_RESET && !self.pci.is_null() {
                    note(self.pci, NOTE_GSP_SEQ_FAIL, st.0);
                    retire_gsp_boot(self.pci);
                }
            }
            res
        } else {
            Ok(())
        }
    }
}

/// Static-dispatch 580.178.04 `Gsp580Host` backed by boot-time `KernelSequencerHost` + DMA flush.
struct KernelGsp580Host<'a, 'b> {
    inner: &'a mut KernelSequencerHost<'b>,
    dma: &'a LinuxDma,
    mq: &'a DmaBuffer,
}

impl RegisterIo for KernelGsp580Host<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.inner.read32(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.inner.write32(offset, value)
    }
}

impl SequencerHost for KernelGsp580Host<'_, '_> {
    fn delay_us(&mut self, us: u32) {
        self.inner.delay_us(us);
    }

    fn poll_time_ns(&mut self) -> Option<u64> {
        self.inner.poll_time_ns()
    }

    fn os_tick_ns(&mut self) -> u64 {
        self.inner.os_tick_ns()
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        self.inner.store_reg(index, value)
    }

    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        self.inner.core_op(op)
    }
}

/// Logs unsolicited 580 async events and queues opt-in GA100 HBM auto-backoff when a new
/// deduplicated memory-integrity Xid incident arrives. `nv_rs_ga100_hbm_schedule_backoff` uses
/// non-blocking `queue_delayed_work` (safe from both IRQ drain and sync RPC wait paths; the
/// backoff worker itself runs in process context outside IRQ and outside `GspRpcGuard`).
/// Single kernel gate for GA100 HBM memory-integrity incidents (`OS_ERROR_LOG` and
/// `RC_TRIGGERED`), delegating event decode to `nv_rs_core::gpu::hbm_clock::hbm_incident_from_gsp_event`.
#[inline]
fn maybe_record_gsp_hbm_incident(gpu_id: u32, function: u32, payload: &[u8]) -> bool {
    if !has_hbm_snapshot(gpu_id) {
        return false;
    }
    if nv_rs_core::gpu::hbm_clock::hbm_incident_from_gsp_event(function, payload).is_none() {
        return false;
    }
    let now_ns = unsafe { nv_rs_clock_ktime_ns() };
    crate::rmapi_node::record_gpu_hbm_event(gpu_id, function, payload, now_ns).is_some()
}

#[inline(never)]
fn log_gsp_580_async_event(pci: *mut c_void, gpu_id: u32, function: u32, payload: &[u8]) {
    if function == nv_rs_core::gpu::gsp_rpc::event::OS_ERROR_LOG
        && payload.len() >= nv_rs_core::gpu::hbm_clock::GSP_OS_ERROR_LOG_MIN_LEN
    {
        let xid = rd_u32_le(payload, 0x00);
        let runlist = rd_u32_le(payload, 0x08);
        let chid = rd_u32_le(payload, 0x0c);
        let msg = &payload[0x10..];
        unsafe {
            nv_rs_gsp_os_error_log(pci, xid, chid, runlist, msg.as_ptr(), msg.len() as u32);
        }
        if maybe_record_gsp_hbm_incident(gpu_id, function, payload) {
            unsafe { nv_rs_ga100_hbm_schedule_backoff(gpu_id) };
        }
    } else if function != nv_rs_core::gpu::gsp_rpc::event::GSP_RUN_CPU_SEQUENCER
        && function != nv_rs_core::gpu::gsp_rpc::event::GSP_POST_NOCAT_RECORD
    {
        let w0 = if payload.len() >= 8 { rd_u64_le(payload, 0) } else { 0 };
        let w1 = if payload.len() >= 16 { rd_u64_le(payload, 8) } else { 0 };
        unsafe {
            nv_rs_gsp_diag(0x0f20, u64::from(function), payload.len() as u64, w0, w1);
        }
    }
}

impl Gsp580Host for KernelGsp580Host<'_, '_> {
    fn flush_shared_mq(&mut self) {
        let _ = self.dma.flush_backing(&self.mq.backing);
    }

    fn monotonic_ns(&mut self) -> Option<u64> {
        Some(unsafe { nv_rs_clock_ktime_ns() })
    }

    fn sleep_us(&mut self, min_us: u32, max_us: u32) {
        gsp_sleep_us(min_us, max_us);
    }

    fn on_async_event(&mut self, function: u32, payload: &[u8]) {
        log_gsp_580_async_event(self.inner.pci, 0, function, payload);
    }
}

impl Gsp615Host for KernelGsp580Host<'_, '_> {
    fn exec_generic_bootloader(
        &mut self,
        params: &GspLoadExecGenericBootloaderParams,
    ) -> Result<(), NvStatus> {
        let ctx = self.inner.tu102.ok_or(NvStatus::NOT_SUPPORTED)?;
        if params.dmem_desc_size as usize != gsp_falcon_hs::RM_FLCN_BL_DMEM_DESC_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        gsp_falcon_hs::load_and_execute_generic_bootloader(
            self.inner,
            &ctx,
            gsp_booter_ga100::generic_bl_tu102(),
            &params.dmem_desc,
            params.addr_space,
            params.cpu_cache_attrib,
            gsp_booter_ga100::GSP_RM_BOOT.desc.app_version,
        )
    }

    fn on_gmcapi_event(&mut self, command: u32, payload: &[u8]) {
        if command != gmcapi_cmd::MMU_FAULT_QUEUED {
            let w0 = if payload.len() >= 8 { rd_u64_le(payload, 0) } else { 0 };
            let w1 = if payload.len() >= 16 { rd_u64_le(payload, 8) } else { 0 };
            unsafe {
                nv_rs_gsp_diag(0x0f26, u64::from(command), payload.len() as u64, w0, w1);
            }
        }
    }
}

/// Static-dispatch 580.178.04 `Gsp580Host` backed by runtime `GspPciHost` + DMA flush.
struct PciGsp580Host<'a> {
    inner: &'a mut GspPciHost,
    dma: &'a LinuxDma,
    mq: &'a DmaBuffer,
}

impl RegisterIo for PciGsp580Host<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.inner.read32(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.inner.write32(offset, value)
    }
}

impl SequencerHost for PciGsp580Host<'_> {
    fn delay_us(&mut self, us: u32) {
        self.inner.delay_us(us);
    }

    fn poll_time_ns(&mut self) -> Option<u64> {
        self.inner.poll_time_ns()
    }

    fn os_tick_ns(&mut self) -> u64 {
        self.inner.os_tick_ns()
    }

    fn store_reg(&mut self, index: u32, value: u32) -> Result<(), NvStatus> {
        self.inner.store_reg(index, value)
    }

    fn core_op(&mut self, op: u32) -> Result<(), NvStatus> {
        self.inner.core_op(op)
    }
}

impl Gsp580Host for PciGsp580Host<'_> {
    fn flush_shared_mq(&mut self) {
        let _ = self.dma.flush_backing(&self.mq.backing);
    }

    fn monotonic_ns(&mut self) -> Option<u64> {
        Some(unsafe { nv_rs_clock_ktime_ns() })
    }

    fn sleep_us(&mut self, min_us: u32, max_us: u32) {
        gsp_sleep_us(min_us, max_us);
    }

    fn on_async_event(&mut self, function: u32, payload: &[u8]) {
        // A pure delegation (S6): the S6 call-site test calls this method and compares the
        // effects of an RC record here with those of the IRQ drains.
        handle_rpc_wait_async_event(self.inner.pci, function, payload);
    }
}

/// An unsolicited record a 580 or 615 RPC wait (`PciGsp580Host::on_async_event`) hands back:
/// logged, a `POST_EVENT` dispatched at once, an `RC_TRIGGERED` record through the one RC
/// handler with direct delivery (S6). Out of line, with the PCI adapter as its only host
/// input, so host tests drive this call site itself.
#[inline(never)]
fn handle_rpc_wait_async_event(pci: *mut c_void, function: u32, payload: &[u8]) {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    log_gsp_580_async_event(pci, gpu_id, function, payload);
    if function == ga100_intr::gsp_event_func::POST_EVENT {
        if let Ok(hdr) = ga100_intr::PostEventHeader::decode(payload) {
            crate::rmapi_node::dispatch_gsp_post_event(gpu_id, &hdr);
        }
    } else if function == ga100_intr::gsp_event_func::RC_TRIGGERED {
        if let Some(rch) = decode_rc_triggered(payload) {
            handle_rc_record(pci, gpu_id, function, payload, &rch, RcDeliveryMode::Direct);
        }
    }
}

/// Delivery mode for [`handle_rc_record`]: either synchronous RPC wait (`on_async_event`) or
/// threaded IRQ drain (`ga100_irq_drain_round`).
enum RcDeliveryMode<'a> {
    /// Inside a synchronous RPC wait: deliver immediately and schedule HBM backoff directly.
    Direct,
    /// Inside the threaded IRQ drain: enqueue into the RC ring (or append a deferred wakeup
    /// entry carrying `partitionAttributionId`) and signal `schedule_hbm_backoff` for the caller
    /// to schedule outside `GspRpcGuard`.
    IrqBatch {
        batch: &'a mut [core::mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
        batch_len: &'a mut usize,
        schedule_hbm_backoff: &'a mut bool,
    },
}

/// Unified RC_TRIGGERED record handler (S6) shared by `on_async_event` and the 580 IRQ drain
/// (and 615 IRQ drain once merged). Runs every hook in canonical order:
/// 1. bringup note (`NOTE_GSP_OS_ERROR`)
/// 2. one Xid line (`nv_rs_gsp_rc_error_log`)
/// 3. `ce_scrub::note_rc` (Row 5: returns `true` when the RC belongs to an armed internal CE
///    scrub lane) + `gsp_fault::note_rc` (skipped for internal CE scrub lanes)
/// 4. HBM event record and backoff trigger
/// 5. `log_rc_triggered` (0x0f40 / 0x0f43)
/// 6. `deliver_gsp_rc_event` or `queue_gsp_rc_record` (falling back to a deferred wakeup with
///    `partitionAttributionId`), skipped when step 3 matched an internal CE scrub lane so
///    per-runlist ChID collisions on GB202 never notify user channels
///
/// A lane's record therefore reaches no user. Stock wakes the Subdevice RC_ERROR listeners
/// for internal channels too (`kernel_gsp.c:613-626`, `703-711`), so NVML and DCGM Xid
/// consumers would see a lane RC there; here only the Xid line (step 2) and diag 0x0f40
/// (step 5) log it. On GA100 (one ChID space, each lane's ChID reserved in CPU-RM's pool) no
/// user channel can share a lane's ChID, so there the skip guards against nothing and only
/// changes who is woken. This difference is intentional on GA100 so scrub-lane faults stay isolated from user channels.
#[inline(never)]
fn handle_rc_record(
    pci: *mut c_void,
    gpu_id: u32,
    function: u32,
    payload: &[u8],
    rch: &ga100_intr::RcTriggeredHeader,
    mode: RcDeliveryMode<'_>,
) {
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_OS_ERROR, rch.except_type);
        nv_rs_gsp_rc_error_log(
            pci,
            rch.except_type,
            rch.chid,
            rch.nv2080_engine_type,
            rch.scope,
            rch.except_level,
            rch.mmu_fault_addr,
            rch.mmu_fault_type,
        );
    }
    #[cfg(not(nv_rs_edu_guest))]
    let scrub_rc =
        crate::ce_scrub::note_rc(gpu_id, rch.chid, rch.nv2080_engine_type, rch.except_type);
    #[cfg(nv_rs_edu_guest)]
    let scrub_rc = false;
    #[cfg(not(nv_rs_edu_guest))]
    let ce_pt_internal_rc =
        crate::ce_pt::note_rc(gpu_id, rch.chid, rch.nv2080_engine_type, rch.except_type);
    #[cfg(nv_rs_edu_guest)]
    let ce_pt_internal_rc = false;
    #[cfg(not(nv_rs_edu_guest))]
    if !scrub_rc && !ce_pt_internal_rc {
        crate::gsp_fault::note_rc(gpu_id, rch.chid, rch.except_type);
    }
    let want_hbm_backoff = maybe_record_gsp_hbm_incident(gpu_id, function, payload);
    log_rc_triggered(gpu_id, rch);
    if ce_pt_internal_rc {
        // Internal CE PT channel RC: never forward into user-channel rc_notify_targets.
        if want_hbm_backoff {
            match mode {
                RcDeliveryMode::Direct => unsafe { nv_rs_ga100_hbm_schedule_backoff(gpu_id) },
                RcDeliveryMode::IrqBatch { schedule_hbm_backoff, .. } => {
                    *schedule_hbm_backoff = true;
                }
            }
        }
        return;
    }
    match mode {
        RcDeliveryMode::Direct => {
            if want_hbm_backoff {
                unsafe { nv_rs_ga100_hbm_schedule_backoff(gpu_id) };
            }
            if !scrub_rc {
                crate::rmapi_node::deliver_gsp_rc_event(gpu_id, rch);
            }
        }
        RcDeliveryMode::IrqBatch {
            batch,
            batch_len,
            schedule_hbm_backoff,
        } => {
            if want_hbm_backoff {
                *schedule_hbm_backoff = true;
            }
            // Into the RC notifier queue (rc_notifier_cpu_write) while still under
            // GspRpcGuard, so every record GSP-RM sent before the reply to an RPC is
            // queued by the time that RPC returns; a channel free then applies the
            // records naming the channel before its ChID can be reused. Internal CE
            // scrub lanes are handled by ce_scrub::note_rc and never forwarded to user
            // RC delivery.
            if !scrub_rc && !crate::rmapi_node::queue_gsp_rc_record(gpu_id, rch) {
                batch[*batch_len].write(PendingGspWakeup {
                    is_rc: true,
                    b_notify_list: false,
                    info16: rch.partition_attribution_id,
                    h_client: 0,
                    h_event: 0,
                    notify_index: 0,
                    data_or_xid: rch.except_type,
                    event_data_size: 0,
                });
                *batch_len += 1;
            }
        }
    }
}

/// Runs of RC_TRIGGERED records per `gpu_id << 32 | chid`, for [`log_rc_triggered`].
static RC_TRIGGERED_DIAG_RUNS: ga100_intr::DiagRunLimiter = ga100_intr::DiagRunLimiter::new();

/// gsp_debug record of a decoded `NV_VGPU_MSG_EVENT_RC_TRIGGERED` (`rpc_rc_triggered_v17_02`).
/// A trapped channel draws thousands of records, so only the first
/// [`ga100_intr::DIAG_RUN_FULL`] of a run on one `(gpu, chid)` are logged in full, as diag
/// 0x0f40: a = chid << 32 | nv2080EngineType, b = exceptType << 32 | exceptLevel,
/// c = scope << 32 | gfid, d = partitionAttributionId << 32 | rcJournalBufferSize. After that,
/// diag 0x0f43 gives the run's record count at each power of two, and its final count when a
/// record for another `(gpu, chid)` arrives: a = gpu << 32 | chid, b = count, c = 1 for the
/// final count, else 0.
#[inline(never)]
fn log_rc_triggered(gpu_id: u32, rch: &ga100_intr::RcTriggeredHeader) {
    let key = (u64::from(gpu_id) << 32) | u64::from(rch.chid);
    let note = RC_TRIGGERED_DIAG_RUNS.note(key);
    unsafe {
        if let Some((ended_key, total)) = note.ended {
            nv_rs_gsp_diag(0x0f43, ended_key, u64::from(total), 1, 0);
        }
        if note.full {
            nv_rs_gsp_diag(
                0x0f40,
                (u64::from(rch.chid) << 32) | u64::from(rch.nv2080_engine_type),
                (u64::from(rch.except_type) << 32) | u64::from(rch.except_level),
                (u64::from(rch.scope) << 32) | u64::from(rch.gfid),
                (u64::from(rch.partition_attribution_id) << 32)
                    | u64::from(rch.rc_journal_buffer_size),
            );
        } else if note.count {
            nv_rs_gsp_diag(0x0f43, key, u64::from(note.run), 0, 0);
        }
    }
}

/// `NV_VGPU_MSG_EVENT_RC_TRIGGERED` (`rpc_rc_triggered_v17_02`) of the given GSP-RM ABI as the
/// header [`handle_rc_record`] takes. 615.71.09 sends a 64-byte head ([`RcTriggeredHeader615`])
/// and 580.178.04 a 0x30-byte one; both carry the same fields up to `mmuFaultType` (+0x24), and
/// 615 moves `rcJournalBufferSize` from +0x2c to +0x3c.
#[inline(never)]
fn decode_rc_triggered_for_abi(
    payload: &[u8],
    abi: GspAbiVersion,
) -> Option<ga100_intr::RcTriggeredHeader> {
    if abi == GspAbiVersion::R615 {
        let r = RcTriggeredHeader615::decode(payload).ok()?;
        Some(ga100_intr::RcTriggeredHeader {
            nv2080_engine_type: r.nv2080_engine_type,
            chid: r.chid,
            gfid: r.gfid,
            except_level: r.except_level,
            except_type: r.except_type,
            scope: r.scope,
            partition_attribution_id: r.partition_attribution_id,
            b_callback_needed: r.b_callback_needed,
            mmu_fault_addr: r.mmu_fault_addr,
            mmu_fault_type: r.mmu_fault_type,
            rc_journal_buffer_size: r.rc_journal_buffer_size,
        })
    } else {
        ga100_intr::RcTriggeredHeader::decode(payload).ok()
    }
}

/// [`decode_rc_triggered_for_abi`] for the active `gsp_abi`, so `on_async_event` (580 and 615
/// RPC waits) and both IRQ drains feed the one RC handler (S6).
#[inline]
fn decode_rc_triggered(payload: &[u8]) -> Option<ga100_intr::RcTriggeredHeader> {
    decode_rc_triggered_for_abi(payload, gsp_abi())
}

impl Gsp615Host for PciGsp580Host<'_> {
    fn exec_generic_bootloader(
        &mut self,
        params: &GspLoadExecGenericBootloaderParams,
    ) -> Result<(), NvStatus> {
        let ctx = self.inner.tu102.ok_or(NvStatus::NOT_SUPPORTED)?;
        if params.dmem_desc_size as usize != gsp_falcon_hs::RM_FLCN_BL_DMEM_DESC_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        gsp_falcon_hs::load_and_execute_generic_bootloader(
            self.inner,
            &ctx,
            gsp_booter_ga100::generic_bl_tu102(),
            &params.dmem_desc,
            params.addr_space,
            params.cpu_cache_attrib,
            gsp_booter_ga100::GSP_RM_BOOT.desc.app_version,
        )
    }

    fn on_gmcapi_event(&mut self, command: u32, payload: &[u8]) {
        if command != gmcapi_cmd::MMU_FAULT_QUEUED {
            let w0 = if payload.len() >= 8 { rd_u64_le(payload, 0) } else { 0 };
            let w1 = if payload.len() >= 16 { rd_u64_le(payload, 8) } else { 0 };
            unsafe {
                nv_rs_gsp_diag(0x0f26, u64::from(command), payload.len() as u64, w0, w1);
            }
        }
    }
}

/// Pure, transport-agnostic GSP-RM RPC client engine operating on any `SequencerHost`
/// (`GspPciHost` in live kernel mode, or a synthetic GSP-RM responder in unit tests).
///
/// Mirrors the exact 580.178.04 RPC dispatch sequence (`_nv013008rm` / `_nv013890rm` /
/// `_nv013893rm` `CONTINUATION_RECORD` fragmentation & reassembly) and handles async
/// `GSP_RUN_CPU_SEQUENCER` (`0x1002`) and `GSP_POST_NOCAT_RECORD` (`0x1020`) events
/// arriving on the status queue while waiting for a synchronous RPC reply.
pub struct GspRpcEngine {
    pub indices: RingIndices,
    pub max_poll_iters: u32,
    pub sequencer_cmds_executed: u32,
    pub nocat_records_seen: u32,
    pub last_nocat: Option<GspPostNocatRecord>,
}

impl GspRpcEngine {
    pub const fn new(indices: RingIndices, max_poll_iters: u32) -> Self {
        Self {
            indices,
            max_poll_iters,
            sequencer_cmds_executed: 0,
            nocat_records_seen: 0,
            last_nocat: None,
        }
    }

    /// Sends `(function, tx_payload)` with automatic `CONTINUATION_RECORD` (`0x47`)
    /// fragmentation and waits for the matching response (reassembling any response
    /// `CONTINUATION_RECORD`s into `rx_out`), while servicing intervening async events
    /// (`GSP_RUN_CPU_SEQUENCER`, `GSP_POST_NOCAT_RECORD`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
    ) -> Result<(NvStatus, usize), NvStatus> {
        self.rpc_call_with_abi(
            host,
            cmdq,
            msgq,
            scratch,
            function,
            tx_payload,
            rx_out,
            expected_rx_len,
            GspAbiVersion::R580,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call_with_abi<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        function: u32,
        tx_payload: &[u8],
        rx_out: &mut [u8],
        expected_rx_len: usize,
        abi: GspAbiVersion,
    ) -> Result<(NvStatus, usize), NvStatus> {
        let (start_seq, _packets) = match abi {
            GspAbiVersion::R615 | GspAbiVersion::R620 => gsp_transport::send_rpc_fragmented_620(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                MSG_PAGE_BYTES - MSG_ELEM_HDR_620_NO_ENC,
            )?,
            GspAbiVersion::R580 => gsp_transport::send_rpc_fragmented(
                host,
                &mut self.indices,
                PRIMARY_QUEUE_ID,
                cmdq,
                scratch,
                function,
                tx_payload,
                0,
                GSP_PACKET_MAX_RPC_BYTES,
            )?,
        };
        let cap = expected_rx_len.min(rx_out.len());
        let mut asm = ContinuationAssembler::new(function, start_seq, cap);
        let polls = self.max_poll_iters.max(1);
        let pstart = match abi {
            GspAbiVersion::R615 | GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES,
            GspAbiVersion::R580 => MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES,
        };
        for _ in 0..polls {
            let received = match abi {
                GspAbiVersion::R615 | GspAbiVersion::R620 => gsp_transport::recv_rpc_620(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
                GspAbiVersion::R580 => gsp_transport::recv_rpc(
                    host,
                    &mut self.indices,
                    PRIMARY_QUEUE_ID,
                    msgq,
                    scratch,
                )?
                .map(|(_, rpc, plen)| (rpc, plen)),
            };
            match received {
                Some((rpc, plen)) => {
                    if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                        let ran = gsp_transport::dispatch_sequencer_event(
                            host,
                            &rpc,
                            &scratch[pstart..pstart + plen],
                        )?;
                        self.sequencer_cmds_executed =
                            self.sequencer_cmds_executed.saturating_add(ran);
                        continue;
                    }
                    if rpc.function == event::GSP_POST_NOCAT_RECORD {
                        if let Ok(rec) =
                            GspPostNocatRecord::decode(&scratch[pstart..pstart + plen])
                        {
                            self.last_nocat = Some(rec);
                        }
                        self.nocat_records_seen = self.nocat_records_seen.saturating_add(1);
                        continue;
                    }
                    if rpc.function >= event::FIRST_EVENT {
                        // Other async GSP notification events (e.g. POST_EVENT, UCODE_LIBOS_PRINT)
                        continue;
                    }
                    let done = asm
                        .push(&rpc, &scratch[pstart..pstart + plen], &mut rx_out[..cap])
                        .map_err(|_| NvStatus(0x25))?;
                    if done {
                        return Ok((asm.primary_status(), asm.received_bytes()));
                    }
                }
                None => host.delay_us(10),
            }
        }
        Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
    }

    /// `_nv054434rm`: `ALLOC_ROOT` (`0x02`, 108-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_root<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        process_id: u32,
        name: &[u8],
    ) -> Result<NvStatus, NvStatus> {
        if tx_buf.len() < ALLOC_ROOT_PAYLOAD_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, process_id);
        let copy_len = name.len().min(99);
        copy_bytes_novec(&mut tx_buf[0x08..0x08 + copy_len], &name[..copy_len]);
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::ALLOC_ROOT,
            &tx_buf[..ALLOC_ROOT_PAYLOAD_BYTES],
            rx_buf,
            ALLOC_ROOT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054869rm`: `rpcRmApiControl` (`GSP_RM_CONTROL` `0x4c`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_CONTROL_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, object);
        wr_u32_le(tx_buf, 0x08, cmd);
        wr_u32_le(tx_buf, 0x0c, 0);
        wr_u32_le(tx_buf, 0x10, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_CONTROL_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_CONTROL,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_CONTROL_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmControlHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    /// `_nv054866rm`: `rpcRmApiAlloc` (`GSP_RM_ALLOC` `0x67`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        params: &mut [u8],
    ) -> Result<NvStatus, NvStatus> {
        let total = RM_ALLOC_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if total > tx_buf.len() || total > rx_buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        zero_bytes_novec(&mut tx_buf[..RM_ALLOC_HEADER_BYTES]);
        wr_u32_le(tx_buf, 0x00, client);
        wr_u32_le(tx_buf, 0x04, parent);
        wr_u32_le(tx_buf, 0x08, object);
        wr_u32_le(tx_buf, 0x0c, class);
        wr_u32_le(tx_buf, 0x10, 0);
        wr_u32_le(tx_buf, 0x14, params.len() as u32);
        copy_bytes_novec(&mut tx_buf[RM_ALLOC_HEADER_BYTES..total], params);
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::GSP_RM_ALLOC,
            &tx_buf[..total],
            rx_buf,
            total,
        )?;
        if rx_len >= RM_ALLOC_HEADER_BYTES {
            if let Ok((_out_hdr, out_params)) = RmAllocHeader::decode(&rx_buf[..rx_len]) {
                copy_bytes_novec(params, out_params);
            }
        }
        Ok(st)
    }

    /// `_nv054889rm`: `rpcRmApiFree` (`FREE` `0x0a`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_free<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        client: u32,
        object: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = FreePayload {
            client,
            parent: 0,
            object,
            status: 0,
        };
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::FREE,
            &tx_buf[..n],
            rx_buf,
            FREE_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054887rm`: `rpcRmApiDupObject` (`DUP_OBJECT` `0x15`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn rm_dup_object<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: DupObjectPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::DUP_OBJECT,
            &tx_buf[..n],
            rx_buf,
            DUP_OBJECT_PAYLOAD_BYTES,
        )?;
        Ok(st)
    }

    /// `_nv054844rm`: `rpcMapMemoryDma` (`MAP_MEMORY_DMA` `0x0e`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_memory_dma<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        payload: &mut MapMemoryDmaPayload,
    ) -> Result<NvStatus, NvStatus> {
        let n = payload
            .encode(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, rx_len) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::MAP_MEMORY_DMA,
            &tx_buf[..n],
            rx_buf,
            MAP_MEMORY_DMA_PAYLOAD_BYTES,
        )?;
        if st == NvStatus::OK && rx_len >= MAP_MEMORY_DMA_PAYLOAD_BYTES {
            if let Ok(decoded) = MapMemoryDmaPayload::decode(&rx_buf[..rx_len]) {
                payload.dma_offset = decoded.dma_offset;
            }
        }
        Ok(st)
    }

    /// `_nv054924rm`: `UNLOADING_GUEST_DRIVER` v1 (`0x2f`, 8-byte payload).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn unloading_guest_driver<H: SequencerHost>(
        &mut self,
        host: &mut H,
        cmdq: &mut [u8],
        msgq: &[u8],
        scratch: &mut [u8],
        tx_buf: &mut [u8],
        rx_buf: &mut [u8],
        in_pm_transition: bool,
        gc6_entering: bool,
        new_level: u32,
    ) -> Result<NvStatus, NvStatus> {
        let payload = UnloadingGuestDriverPayload {
            in_pm_transition,
            gc6_entering,
            new_level,
        };
        let n = payload
            .encode_v1(tx_buf)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let (st, _) = self.rpc_call(
            host,
            cmdq,
            msgq,
            scratch,
            func::UNLOADING_GUEST_DRIVER,
            &tx_buf[..n],
            rx_buf,
            UNLOADING_GUEST_DRIVER_V1_BYTES,
        )?;
        Ok(st)
    }
}

/// Persistent live GSP-RM RPC session for one Turing-Blackwell GPU.
/// All DMA buffers owned by a live physical Turing-Blackwell GSP-RM boot session (heap-allocated).
pub(crate) struct GspBootDmaSet {
    pub wpr_dma: Option<DmaBuffer>,
    pub sig_dma: Option<DmaBuffer>,
    pub crash_dma: Option<DmaBuffer>,
    pub libos_args_dma: Option<DmaBuffer>,
    pub gsp_args_dma: Option<DmaBuffer>,
    pub log_init_dma: Option<DmaBuffer>,
    pub log_intr_dma: Option<DmaBuffer>,
    pub log_rm_dma: Option<DmaBuffer>,
    /// Additional LIBOS 3 log rings (GB202 bare-metal: MNOC/DBG/KRNL 64 KiB, ROOT 4 KiB).
    pub log_mnoc_dma: Option<DmaBuffer>,
    pub log_dbg_dma: Option<DmaBuffer>,
    pub log_root_dma: Option<DmaBuffer>,
    pub log_krnl_dma: Option<DmaBuffer>,
    pub shared_mq_dma: Option<DmaBuffer>,
    pub shared_mq_ptr: *mut u8,
    pub radix3_elf: Option<Radix3Buffer>,
    /// 615.71.09 external bindata (`ucodes_tu10x.bin`) mapped raw via Radix3; freed right after `GSP_INIT`.
    pub radix3_ucodes: Option<Radix3Buffer>,
    /// GSP-RM boot binary (`pGspRmBootUcodeMemdesc`) Booter/FSP copies to `bootBinOffset`.
    pub boot_bin_dma: Option<DmaBuffer>,
    /// GB202 GSP-FMC signed firmware image DMA buffer (`gspFmcSysmemOffset` in COT v2).
    pub fsp_fmc_dma: Option<DmaBuffer>,
    /// GB202 88-byte `GSP_FMC_BOOT_PARAMS` DMA page (`gspBootArgsSysmemOffset` in COT v2).
    pub fsp_boot_params_dma: Option<DmaBuffer>,
    /// `NotifyOpSharedSurface` page (`_kgspAllocNotifyOpSharedSurface`), zeroed.
    pub notify_op_dma: Option<DmaBuffer>,
    /// Sysmem flush buffer (`kmemsysInitFlushSysmemBuffer_GA100`): the FB hub writes here on
    /// every sysmem flush, so it lives as long as the GPU may run.
    pub flush_dma: Option<DmaBuffer>,
    /// Static BAR1 1:1 2 MiB identity GMMU V2 page tables (PDE2 + PDE1 + PDE0[..]).
    pub bar1_pt_dma: Option<DmaBuffer>,
    /// Heap-allocated runtime DMA pool for channel/TSG backing buffers (freed on channel/TSG free
    /// and unconditionally drained on `release_and_free`).
    pub runtime_dma: *mut RuntimeDmaTable,
}

const MAX_RUNTIME_DMA_BUFS: usize = 512;

struct RuntimeDmaSlot {
    id: u64,
    buf: Option<DmaBuffer>,
}

pub(crate) struct RuntimeDmaTable {
    next_id: u64,
    slots: [RuntimeDmaSlot; MAX_RUNTIME_DMA_BUFS],
}

impl RuntimeDmaTable {
    #[inline(never)]
    unsafe fn alloc_heap() -> *mut Self {
        let raw = nv_rs_clock_store_alloc(mem::size_of::<Self>()).cast::<Self>();
        if raw.is_null() {
            return ptr::null_mut();
        }
        ptr::write(ptr::addr_of_mut!((*raw).next_id), 1);
        let slots_ptr = ptr::addr_of_mut!((*raw).slots).cast::<RuntimeDmaSlot>();
        let mut i = 0usize;
        while i < MAX_RUNTIME_DMA_BUFS {
            ptr::write(slots_ptr.add(i), RuntimeDmaSlot { id: 0, buf: None });
            i += 1;
        }
        raw
    }

    #[inline(never)]
    unsafe fn release_all(raw: *mut Self, dma: &mut LinuxDma) {
        if raw.is_null() {
            return;
        }
        let tbl = &mut *raw;
        let mut i = 0usize;
        while i < MAX_RUNTIME_DMA_BUFS {
            if let Some(b) = tbl.slots[i].buf.take() {
                b.release(dma);
            }
            tbl.slots[i].id = 0;
            i += 1;
        }
        let _ = nv_rs_clock_store_free(raw.cast());
    }
}

impl GspBootDmaSet {
    #[inline(never)]
    fn alloc_heap() -> Result<*mut Self, i32> {
        let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<Self>()) }.cast::<Self>();
        if raw.is_null() {
            return Err(-12);
        }
        // Initialize fields in place to avoid building GspBootDmaSet on the kernel stack.
        unsafe {
            ptr::write(ptr::addr_of_mut!((*raw).wpr_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).sig_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).crash_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).libos_args_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).gsp_args_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_init_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_intr_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_rm_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_mnoc_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_dbg_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_root_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).log_krnl_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).shared_mq_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).shared_mq_ptr), ptr::null_mut());
            ptr::write(ptr::addr_of_mut!((*raw).radix3_elf), None);
            ptr::write(ptr::addr_of_mut!((*raw).radix3_ucodes), None);
            ptr::write(ptr::addr_of_mut!((*raw).boot_bin_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).fsp_fmc_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).fsp_boot_params_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).notify_op_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).flush_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).bar1_pt_dma), None);
            ptr::write(ptr::addr_of_mut!((*raw).runtime_dma), ptr::null_mut());
        }
        Ok(raw)
    }

    #[inline(never)]
    unsafe fn release_and_free(raw: *mut Self, dma: &mut LinuxDma) {
        if raw.is_null() {
            return;
        }
        let bd = &mut *raw;
        if !bd.runtime_dma.is_null() {
            let rt = bd.runtime_dma;
            bd.runtime_dma = ptr::null_mut();
            RuntimeDmaTable::release_all(rt, dma);
        }
        if let Some(r3) = bd.radix3_ucodes.take() {
            dma.free_radix3(r3);
        }
        if let Some(r3) = bd.radix3_elf.take() {
            dma.free_radix3(r3);
        }
        if let Some(b) = bd.fsp_boot_params_dma.take() { b.release(dma); }
        if let Some(b) = bd.fsp_fmc_dma.take() { b.release(dma); }
        if let Some(b) = bd.boot_bin_dma.take() { b.release(dma); }
        if let Some(b) = bd.bar1_pt_dma.take() { b.release(dma); }
        if let Some(b) = bd.notify_op_dma.take() { b.release(dma); }
        if let Some(b) = bd.flush_dma.take() { b.release(dma); }
        if let Some(b) = bd.shared_mq_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_krnl_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_root_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_dbg_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_mnoc_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_rm_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_intr_dma.take() { b.release(dma); }
        if let Some(b) = bd.log_init_dma.take() { b.release(dma); }
        if let Some(b) = bd.gsp_args_dma.take() { b.release(dma); }
        if let Some(b) = bd.libos_args_dma.take() { b.release(dma); }
        if let Some(b) = bd.crash_dma.take() { b.release(dma); }
        if let Some(b) = bd.sig_dma.take() { b.release(dma); }
        if let Some(b) = bd.wpr_dma.take() { b.release(dma); }
        let _ = nv_rs_clock_store_free(raw.cast());
    }
}

/// Clean handoff package from Radix3/DMA/WPR2/msgq/GspSystemInfo setup to SEC2 booter_load.
#[allow(dead_code)]
pub struct GspBooterHandoff {
    pub boot_id: BootId,
    pub fw_family: GspFirmwareChipFamily,
    pub fb_size: u64,
    pub wpr_meta_dma: u64,
    pub libos_args_dma: u64,
    pub radix3_elf_dma: u64,
    pub radix3_elf_bytes: u64,
    pub signature_dma: u64,
    pub signature_bytes: u64,
}

/// Decodes `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`0x100ce0`) into usable VRAM bytes
/// via `Ga100MemoryGeometry` (12-bit `LOWER_MAG` with zero/all-ones/PRI/overflow guards).
#[inline]
pub fn decode_local_memory_range(lmr: u32) -> Option<u64> {
    nv_rs_core::gpu::ga100_platform::Ga100MemoryGeometry::from_local_memory_range(lmr)
        .ok()
        .map(|g| g.usable_fb_bytes)
}

/// Enqueues a 580.178.04 RPC into the coherent shared `cmdQueue` (with `CONTINUATION_RECORD` splitting),
/// flushes sysmem, and optionally rings `NV_PGSP_QUEUE_HEAD_0`.
#[inline(never)]
fn enqueue_580_shared_rpc<H: SequencerHost>(
    host: Option<&mut H>,
    dma: &LinuxDma,
    shared_mq_dma: &DmaBuffer,
    shared_mq: &mut [u8],
    scratch: &mut [u8],
    next_seq: &mut u32,
    function: u32,
    payload: &[u8],
    ring_doorbell: bool,
) -> Result<u32, NvStatus> {
    // Stock framing: one queue element per record, records split only above
    // pRpc->maxRpcSize = GSP_MSG_QUEUE_RPC_SIZE_MAX (0xffd0), elements built in place (no staging
    // copy, so the 8 KiB workspace scratch does not limit message size). `next_seq` is the queue
    // element seqNum (pMQI->txSeqNum); the async boot RPCs carry rpc.sequence = 0 like
    // _kgspRpcSendMessage(pSequence == NULL).
    let _ = scratch;
    let start_seq = *next_seq;
    let mut split = ContinuationSplitter::new(
        function,
        payload,
        start_seq,
        0,
        nv_rs_core::gpu::gsp_boot::MSGQ_580_RPC_MAX_BYTES,
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let async_single = nv_rs_core::gpu::gsp_rpc::rpc_580_is_async_boot_rpc(function)
        && split.packet_count() == 1;
    while let Some((mut hdr, chunk)) = split.next_chunk() {
        if async_single {
            hdr.sequence = 0;
        }
        let mut hdr_bytes = [0u8; RPC_HEADER_BYTES];
        hdr.encode(&mut hdr_bytes)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        nv_rs_core::gpu::gsp_boot::msgq_580_tx_push_rpc(shared_mq, *next_seq, &hdr_bytes, chunk)
            .ok_or(NvStatus(0x28))?;
        *next_seq = next_seq.wrapping_add(1);
    }
    let _ = dma.flush_backing(&shared_mq_dma.backing);
    if ring_doorbell {
        if let Some(h) = host {
            h.write32(NV_PGSP_QUEUE_HEAD_0, 0)?;
        }
    }
    Ok(start_seq)
}

/// Polls coherent shared `statQueue` (`MSGQ_FLAGS_SWAP_RX`) for one framed 580.178.04 message.
#[inline(never)]
fn recv_580_shared_rpc(
    dma: &LinuxDma,
    shared_mq_dma: &DmaBuffer,
    shared_mq: &mut [u8],
    scratch: &mut [u8],
) -> Result<Option<(u32, RpcHeader, usize)>, NvStatus> {
    let _ = dma.flush_backing(&shared_mq_dma.backing);
    let Some(bytes) = msgq_580_rx_pop(shared_mq, scratch).map_err(|_| NvStatus(0x25))? else {
        return Ok(None);
    };
    let (elem_seq, rpc, payload_slice) =
        unpack_message(&scratch[..bytes]).map_err(|_| NvStatus(0x25))?;
    let plen = payload_slice.len();
    let _ = dma.flush_backing(&shared_mq_dma.backing);
    Ok(Some((elem_seq, rpc, plen)))
}

/// Lockless BAR0 MMIO adapter for hardirq top-half and threaded IRQ bottom-half
/// (never takes sleeping `nv_rs_pci->access`). `nv_rs_irq`'s PCI lease keeps the adapter alive,
/// not BAR0: remove unmaps it whatever leases remain, after which every access fails with
/// `-ENODEV` (each access is one RCU read-side section and the unmap waits for a grace period).
struct PciIrqIo(*mut c_void);

impl ga100_intr::RegisterIo for PciIrqIo {
    #[inline]
    fn read32(&mut self, offset: u32) -> Result<u32, ga100_intr::IntrError> {
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut val) };
        if rc == 0 {
            Ok(val)
        } else {
            Err(ga100_intr::IntrError::IoFailed(rc))
        }
    }

    #[inline]
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), ga100_intr::IntrError> {
        let rc = unsafe { nv_rs_pci_write32_irq(self.0, u64::from(offset), value) };
        if rc == 0 {
            Ok(())
        } else {
            Err(ga100_intr::IntrError::IoFailed(rc))
        }
    }
}

/// Heap-allocated GA100 MSI interrupt context shared between hardirq top-half and
/// threaded IRQ bottom-half. Allocated via `nv_rs_clock_store_alloc` so its address
/// remains stable across `LiveGspSession` moves; freed only after `nv_rs_irq_close`
/// completes `synchronize_irq()` + `free_irq()`.
struct Ga100IrqContext {
    gpu_id: u32,
    pci: *mut c_void,
    profile: ga100_intr::IntrTreeProfile,
    irq_handle: AtomicPtr<c_void>,
    is_msi: AtomicBool,
    is_msix: AtomicBool,
    /// Set by the mask callback (quiesce, failed arm) before it masks the tree, cleared by
    /// unmask (arm): handlers must not re-enable sources or re-arm MSI while it is set.
    quiescing: AtomicBool,
    gsp_vector: u32,
    nonstall_leaf_masks: [u32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT],
    armed_subtree_mask: u32,
    /// Vectors the top half masked at `LEAF_EN` for the threaded handler.
    pending_leaves: [AtomicU32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT],
    /// Consecutive MSIs that found nothing pending (logged once at `EMPTY_MSI_STORM_PASSES`).
    storm_count: AtomicU32,
    /// Consecutive GSP-vector passes without progress (no SWGEN0/HALT, nothing popped).
    gsp_idle_passes: AtomicU32,
    /// The storm guard masked the GSP vector for the rest of this IRQ context.
    gsp_storm_masked: AtomicBool,
    /// `MMU_FAULT_QUEUED` (`0x1005`) notifications seen. GSP-RM owns the non-replayable fault
    /// buffer on a GSP client; the event is a wake-up for UVM only (`_kgspRpcMMUFaultQueued`).
    mmu_fault_queued_events: AtomicU32,
    /// Set once an enabled CPU-tree vector we do not own was found pending and masked.
    foreign_vector_logged: AtomicBool,
    /// Set once the top half saw the GPU off the bus.
    gpu_lost_logged: AtomicBool,
    notification_count: u8,
    notification_truncated: bool,
    notification_vectors: [ga100_intr::NotificationVector; ga100_intr::MAX_NOTIFICATION_VECTORS],
}

const MAX_GSP_IRQ_BATCH: usize = 16;

/// One queued GSP event wakeup: a POST_EVENT, or the listener wakeup of an RC_TRIGGERED
/// (`is_rc`, exceptType in `data_or_xid`, partitionAttributionId in `info16`) that the RC
/// notifier queue did not take.
#[derive(Clone, Copy)]
struct PendingGspWakeup {
    is_rc: bool,
    b_notify_list: bool,
    info16: u16,
    h_client: u32,
    h_event: u32,
    notify_index: u32,
    data_or_xid: u32,
    event_data_size: u32,
}

#[inline]
fn leaf_vec_pending(taken: &[u32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT], vector: u32) -> bool {
    if vector >= ga100_intr::MAX_CPU_INTR_VECTORS {
        return false;
    }
    let leaf = ga100_intr::leaf_index(vector) as usize;
    (taken[leaf] & (1u32 << ga100_intr::leaf_bit(vector))) != 0
}

#[inline]
fn ga100_irq_rearm_if_needed(ctx: &Ga100IrqContext, io: &mut PciIrqIo) {
    if ctx.is_msix.load(Ordering::Acquire) {
        let _ = ga100_intr::retrigger_top_level_for_profile(
            io,
            ctx.profile,
            ctx.armed_subtree_mask,
        );
    } else if ctx.is_msi.load(Ordering::Acquire) {
        let _ = ga100_intr::rearm_msi_for_profile(io, ctx.profile, ctx.armed_subtree_mask);
    }
}

#[inline(never)]
fn alloc_ga100_irq_context(
    gpu_id: u32,
    pci: *mut c_void,
    family: ArchFamily,
    table: &ga100_intr::Ga100IntrVectorTable,
) -> *mut Ga100IrqContext {
    let raw = unsafe { nv_rs_clock_store_alloc(mem::size_of::<Ga100IrqContext>()) }
        .cast::<Ga100IrqContext>();
    if raw.is_null() {
        return ptr::null_mut();
    }
    let profile = ga100_intr::IntrTreeProfile::for_arch(family);
    let subtrees = table.armed_subtree_mask(profile);
    unsafe {
        ptr::write(ptr::addr_of_mut!((*raw).gpu_id), gpu_id);
        ptr::write(ptr::addr_of_mut!((*raw).pci), pci);
        ptr::write(ptr::addr_of_mut!((*raw).profile), profile);
        ptr::write(ptr::addr_of_mut!((*raw).irq_handle), AtomicPtr::new(ptr::null_mut()));
        ptr::write(ptr::addr_of_mut!((*raw).is_msi), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*raw).is_msix), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*raw).quiescing), AtomicBool::new(true));
        ptr::write(ptr::addr_of_mut!((*raw).gsp_vector), table.gsp_msgq_vector);
        // The top half acknowledges non-stall bits itself; never let it treat the GSP vector as one.
        let ns_ptr = ptr::addr_of_mut!((*raw).nonstall_leaf_masks).cast::<u32>();
        let mut l = 0usize;
        while l < ga100_intr::MAX_CPU_INTR_LEAF_COUNT {
            let mut mask = if l < profile.leaf_count {
                table.nonstall_leaf_masks[l]
            } else {
                0
            };
            if table.gsp_msgq_vector < profile.max_vectors
                && ga100_intr::leaf_index(table.gsp_msgq_vector) as usize == l
            {
                mask &= !(1u32 << ga100_intr::leaf_bit(table.gsp_msgq_vector));
            }
            ptr::write(ns_ptr.add(l), mask);
            l += 1;
        }
        ptr::write(ptr::addr_of_mut!((*raw).armed_subtree_mask), subtrees);
        let leaves_ptr = ptr::addr_of_mut!((*raw).pending_leaves).cast::<AtomicU32>();
        let mut i = 0usize;
        while i < ga100_intr::MAX_CPU_INTR_LEAF_COUNT {
            ptr::write(leaves_ptr.add(i), AtomicU32::new(0));
            i += 1;
        }
        ptr::write(ptr::addr_of_mut!((*raw).storm_count), AtomicU32::new(0));
        ptr::write(ptr::addr_of_mut!((*raw).gsp_idle_passes), AtomicU32::new(0));
        ptr::write(ptr::addr_of_mut!((*raw).gsp_storm_masked), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*raw).mmu_fault_queued_events), AtomicU32::new(0));
        ptr::write(ptr::addr_of_mut!((*raw).foreign_vector_logged), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*raw).gpu_lost_logged), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*raw).notification_count), table.notification_count);
        ptr::write(
            ptr::addr_of_mut!((*raw).notification_truncated),
            table.notification_truncated,
        );
        let nv_ptr = ptr::addr_of_mut!((*raw).notification_vectors)
            .cast::<ga100_intr::NotificationVector>();
        let mut n = 0usize;
        while n < ga100_intr::MAX_NOTIFICATION_VECTORS {
            ptr::write(nv_ptr.add(n), table.notification_vectors[n]);
            n += 1;
        }
    }
    raw
}

#[inline(never)]
fn free_ga100_irq_context(ctx: *mut Ga100IrqContext) {
    if !ctx.is_null() {
        let _ = unsafe { nv_rs_clock_store_free(ctx.cast()) };
    }
}

unsafe extern "C" fn ga100_irq_mask(raw_ctx: *mut c_void) -> i32 {
    if raw_ctx.is_null() {
        return -22;
    }
    let ctx = &*raw_ctx.cast::<Ga100IrqContext>();
    // Before masking: a handler still running must not undo the mask (it checks this flag
    // right before re-enabling; nv_rs_irq_quiesce masks again after synchronize_irq to close
    // the remaining check-then-write window).
    ctx.quiescing.store(true, Ordering::SeqCst);
    let mut io = PciIrqIo(ctx.pci);
    match ga100_intr::mask_all_interrupts_for_profile(&mut io, ctx.profile) {
        Ok(()) => 0,
        Err(ga100_intr::IntrError::IoFailed(-19)) => 0, // PCI removed; treat as quiescent
        Err(ga100_intr::IntrError::IoFailed(rc)) => rc,
        Err(_) => -5,
    }
}

unsafe extern "C" fn ga100_irq_unmask(raw_ctx: *mut c_void) -> i32 {
    if raw_ctx.is_null() {
        return -22;
    }
    let ctx = &*raw_ctx.cast::<Ga100IrqContext>();
    ctx.quiescing.store(false, Ordering::SeqCst);
    let mut io = PciIrqIo(ctx.pci);
    if let Err(err) = ga100_intr::mask_all_interrupts_for_profile(&mut io, ctx.profile) {
        return match err {
            ga100_intr::IntrError::IoFailed(rc) => rc,
            _ => -5,
        };
    }
    if let Err(err) = ga100_intr::enable_vector_for_profile(&mut io, ctx.profile, ctx.gsp_vector) {
        return match err {
            ga100_intr::IntrError::IoFailed(rc) => rc,
            _ => -5,
        };
    }
    let mut l = 0usize;
    while l < ctx.profile.leaf_count {
        let mask = ctx.nonstall_leaf_masks[l];
        if mask != 0 {
            if let Ok(reg) = ga100_intr::leaf_en_set_reg_for_profile(ctx.profile, l as u32) {
                let _ = ga100_intr::RegisterIo::write32(&mut io, reg, mask);
            }
        }
        l += 1;
    }
    let _ = ga100_intr::enable_top_subtrees_for_profile(
        &mut io,
        ctx.profile,
        ctx.armed_subtree_mask,
    );
    ga100_irq_rearm_if_needed(ctx, &mut io);
    0
}

/// Hardirq top half (stock `osIsr`, `unix_intr.c`): strictly non-sleeping, lockless `PciIrqIo`
/// only. Non-stall notifications across any active leaf (leaves 0..1 on GA100; leaves 0..1 and
/// runlist notification leaves 10..11 on Hopper/Blackwell) are acknowledged and their waiters
/// woken right here (irqsave spinlocks only, no allocation), so `poll()` wakeups never wait for
/// an RPC holding `GspRpcGuard`. Only the GSP vector (and any vector we do not own) goes to the
/// thread, masked at `LEAF_EN` meanwhile. Edge MSI is re-armed on every pass via `0x0008_8704`
/// (Turing/Ampere/Ada) or top-level retrigger `0x00B8_1610 -> 0x00B8_1608` (Hopper/Blackwell).
unsafe extern "C" fn ga100_irq_top(raw_ctx: *mut c_void, _vector: u32) -> u32 {
    if raw_ctx.is_null() {
        return crate::irq::NONE;
    }
    let ctx = &*raw_ctx.cast::<Ga100IrqContext>();
    let mut io = PciIrqIo(ctx.pci);
    // A GPU that fell off the bus reads all-ones (every leaf would look pending, and a shared
    // INTx line would be claimed forever): touch nothing else and let the kernel see IRQ_NONE.
    if !ga100_intr::gpu_responds(&mut io) {
        if !ctx.gpu_lost_logged.swap(true, Ordering::Relaxed) {
            nv_rs_bringup_note_ratelimited(ctx.pci, NOTE_GSP_IRQ_GPU_LOST, 0xffff_ffff);
        }
        return crate::irq::NONE;
    }
    let edge_irq = ctx.is_msi.load(Ordering::Acquire) || ctx.is_msix.load(Ordering::Acquire);
    let mut pass = ga100_intr::TopHalfPass::EMPTY;
    let svc_err = ga100_intr::service_top_half_for_profile(
        &mut io,
        ctx.profile,
        &ctx.nonstall_leaf_masks,
        &mut pass,
    )
    .is_err();
    if svc_err && !pass.any_pending() {
        return crate::irq::NONE;
    }
    if !pass.any_pending() {
        if edge_irq {
            // Nothing to mask here; keep re-arming like stock (stopping would lose every
            // later interrupt) but report a sustained empty-MSI storm once.
            let n = ctx.storm_count.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if n == EMPTY_MSI_STORM_PASSES {
                nv_rs_bringup_note(ctx.pci, NOTE_GSP_IRQ_EMPTY_MSI, n);
            }
            if !ctx.quiescing.load(Ordering::SeqCst) {
                ga100_irq_rearm_if_needed(ctx, &mut io);
            }
            return crate::irq::HANDLED;
        }
        return crate::irq::NONE;
    }
    ctx.storm_count.store(0, Ordering::Relaxed);

    // Deferred bits are masked at LEAF_EN; publish them before the thread can run.
    let deferred = pass.any_deferred();
    if deferred {
        let mut i = 0usize;
        while i < ctx.profile.leaf_count {
            if pass.deferred[i] != 0 {
                ctx.pending_leaves[i].fetch_or(pass.deferred[i], Ordering::Release);
            }
            i += 1;
        }
    }

    // Non-stall notifications: latched bits were cleared above; wake the waiters now.
    let mut l = 0usize;
    while l < ctx.profile.leaf_count {
        if pass.nonstall[l] != 0 {
            ga100_irq_dispatch_nonstall(ctx, l as u32, pass.nonstall[l]);
        }
        l += 1;
    }

    if !svc_err && edge_irq && !ctx.quiescing.load(Ordering::SeqCst) {
        ga100_irq_rearm_if_needed(ctx, &mut io);
    }
    if deferred {
        crate::irq::WAKE_THREAD
    } else {
        crate::irq::HANDLED
    }
}

/// Host non-stall notification wakeup, called from the hardirq top half: zero GSP RPC, zero
/// `GspRpcGuard`, zero `nv_rs_rmapi_lock`. `notify_nonstall_engine` only takes the event
/// mirror, file-list and per-file event spinlocks (all `spin_lock_irqsave`) and calls
/// `wake_up_interruptible`; it never sleeps or allocates.
#[inline(never)]
fn ga100_irq_dispatch_nonstall(ctx: &Ga100IrqContext, leaf: u32, mut mask: u32) {
    let ncount = (ctx.notification_count as usize).min(ga100_intr::MAX_NOTIFICATION_VECTORS);
    while mask != 0 {
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        let vec = leaf * 32 + bit;
        let mut matched_any = false;
        let mut i = 0usize;
        while i < ncount {
            if u32::from(ctx.notification_vectors[i].vector) == vec {
                let eng = ctx.notification_vectors[i].engine_idx;
                let notifier = ga100_intr::notifier_index_for_mc_engine(eng);
                crate::rmapi_node::notify_nonstall_engine(ctx.gpu_id, notifier);
                matched_any = true;
            }
            i += 1;
        }
        if !matched_any {
            // Truncated/unrecognized notification vector: wake all non-stall listeners on GPU.
            crate::rmapi_node::notify_nonstall_engine(ctx.gpu_id, None);
        }
    }
}

/// Records popped per `GspRpcGuard` hold. Between rounds the wakeup batch is delivered and the
/// guard dropped so RPC callers are not starved (a full statQueue holds 63 elements).
const GSP_DRAIN_ROUND_MAX: u32 = 64;
/// Drain rounds per threaded-handler pass. A backlog that outlasts them re-runs the handler
/// (`nv_rs_irq_wake_thread`) instead of waiting for an unrelated interrupt.
const GSP_DRAIN_MAX_ROUNDS: u32 = 32;

/// Result of one bounded drain round.
#[derive(Clone, Copy)]
struct GspDrainRound {
    /// A live session owned the queue.
    session: bool,
    /// Records popped this round.
    popped: u32,
    /// The round stopped on a bound (wakeup batch full or `GSP_DRAIN_ROUND_MAX`), not on an
    /// empty queue.
    more: bool,
    /// A deduplicated memory-integrity `RC_TRIGGERED` incident was observed this round;
    /// queue the opt-in GA100 HBM backoff workqueue after finishing wakeup delivery.
    schedule_hbm_backoff: bool,
}

/// One unsolicited GSP-RM RPC record (`NVDM_TYPE_RM_RPC`) popped by the 615.71.09 IRQ drain,
/// handled as the 580 drain handles its records: `POST_EVENT` into the wakeup batch,
/// `RC_TRIGGERED` through the shared RC handler (S6), decoded as the 64-byte 615 head
/// ([`decode_rc_triggered_for_abi`]), and `MMU_FAULT_QUEUED` counted. The caller leaves room for
/// one wakeup in `batch`. Returns `false` for any other function, which the caller hands to the
/// 615 client.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_615_rpc_event(
    pci: *mut c_void,
    gpu_id: u32,
    mmu_fault_queued_events: &AtomicU32,
    function: u32,
    payload: &[u8],
    batch: &mut [mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
    batch_len: &mut usize,
    schedule_hbm_backoff: &mut bool,
) -> bool {
    match function {
        ga100_intr::gsp_event_func::POST_EVENT => {
            if let Ok(hdr) = ga100_intr::PostEventHeader::decode(payload) {
                batch[*batch_len].write(PendingGspWakeup {
                    is_rc: false,
                    b_notify_list: hdr.b_notify_list,
                    info16: hdr.info16,
                    h_client: hdr.h_client,
                    h_event: hdr.h_event,
                    notify_index: hdr.notify_index,
                    data_or_xid: hdr.data,
                    event_data_size: hdr.event_data_size,
                });
                *batch_len += 1;
            }
        }
        ga100_intr::gsp_event_func::RC_TRIGGERED => {
            // S6: the RC handler of the 580 drain and on_async_event.
            if let Some(rch) = decode_rc_triggered_for_abi(payload, GspAbiVersion::R615) {
                handle_rc_record(
                    pci,
                    gpu_id,
                    function,
                    payload,
                    &rch,
                    RcDeliveryMode::IrqBatch {
                        batch,
                        batch_len,
                        schedule_hbm_backoff,
                    },
                );
            }
        }
        ga100_intr::gsp_event_func::MMU_FAULT_QUEUED => {
            mmu_fault_queued_events.fetch_add(1, Ordering::Relaxed);
        }
        _ => return false,
    }
    true
}

/// One frame body (`nt`: `NVDM_TYPE_GMCAPI` or `NVDM_TYPE_RM_RPC`) the 615.71.09 IRQ drain
/// popped. GMCAPI `MMU_FAULT_QUEUED` is counted, the RM RPC records of
/// [`drain_615_rpc_event`] are handled there, and every other command or record goes to the
/// 615 client. A failure of the client's handler is an `EXEC_GENERIC_BOOTLOADER` or
/// `EXEC_HS_BINARY` request (GMCAPI or RM RPC) GSP-RM made and now waits on, which never ran:
/// as the 580 drain does for a failed CPU sequencer op, the session is marked fatal (no RPC is
/// sent to it any more, and the teardown sends nothing), `NOTE_GSP_SEQ_FAIL` names the status
/// and the device is retired (its boot DMA set is kept). Only the first failure is noted.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_615_frame<H: Gsp615Host>(
    rpc_615: &mut Gsp615RpcClient,
    host: &mut H,
    health: &mut RpcHealth,
    pci: *mut c_void,
    gpu_id: u32,
    mmu_fault_queued_events: &AtomicU32,
    nt: u8,
    body: &[u8],
    batch: &mut [mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
    batch_len: &mut usize,
    schedule_hbm_backoff: &mut bool,
) {
    let handled = if nt == NVDM_TYPE_GMCAPI {
        let Ok(gh) = GmcApiHeader::decode(body) else {
            return;
        };
        let plen = gh.size as usize;
        if GMCAPI_HEADER_BYTES + plen > body.len() || gh.is_response() {
            return;
        }
        if gh.command_id() == gmcapi_cmd::MMU_FAULT_QUEUED {
            mmu_fault_queued_events.fetch_add(1, Ordering::Relaxed);
            rpc_615.mmu_faults_seen = rpc_615.mmu_faults_seen.saturating_add(1);
            return;
        }
        rpc_615.handle_gmcapi_event(host, &gh, &body[GMCAPI_HEADER_BYTES..GMCAPI_HEADER_BYTES + plen])
    } else if nt == NVDM_TYPE_RM_RPC {
        let Ok(rpc) = RpcHeader::decode(body) else {
            return;
        };
        let rpc_len = rpc.length as usize;
        if rpc_len < RPC_HEADER_BYTES || rpc_len > body.len() {
            return;
        }
        let payload = &body[RPC_HEADER_BYTES..rpc_len];
        if drain_615_rpc_event(
            pci,
            gpu_id,
            mmu_fault_queued_events,
            rpc.function,
            payload,
            batch,
            batch_len,
            schedule_hbm_backoff,
        ) {
            return;
        }
        rpc_615.handle_async_rpc_event(host, &rpc, payload)
    } else {
        return;
    };
    if let Err(st) = handled {
        if !health.fatal {
            health.mark_fatal();
            note(pci, NOTE_GSP_SEQ_FAIL, st.0);
            retire_gsp_boot(pci);
        }
    }
}

/// One drain round under `GspRpcGuard`. Every popped record is handled in place or queued in
/// `batch`; the round stops BEFORE popping once `batch` is full, so no popped event is ever
/// dropped (stock `_kgspRpcDrainEvents` delivers every event).
#[inline(never)]
fn ga100_irq_drain_round(
    ctx: &Ga100IrqContext,
    batch: &mut [mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
    batch_len: &mut usize,
) -> GspDrainRound {
    let mut out = GspDrainRound {
        session: false,
        popped: 0,
        more: false,
        schedule_hbm_backoff: false,
    };
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(ctx.gpu_id) else {
        return out;
    };
    if !session.is_active()
        || session.is_shutdown()
        || session.pci.is_null()
        || session.workspace.is_null()
        || session.boot_dma.is_null()
    {
        return out;
    }
    out.session = true;
    let ws = unsafe { &mut *session.workspace };
    let bd = unsafe { &*session.boot_dma };
    let (Some(dma), Some(mq)) = (session.dma.as_ref(), bd.shared_mq_dma.as_ref()) else {
        return out;
    };
    if bd.shared_mq_ptr.is_null() {
        return out;
    }
    let shared = unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    let mut pci_host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        tu102: session.tu102,
        gb202_chip_id0: session.gb202_chip_id0,
    };
    if gsp_abi() == GspAbiVersion::R615 {
        let mut host_615 = PciGsp580Host {
            inner: &mut pci_host,
            dma,
            mq,
        };
        loop {
            if out.popped >= GSP_DRAIN_ROUND_MAX || *batch_len >= MAX_GSP_IRQ_BATCH {
                out.more = true;
                break;
            }
            let Ok(rx_head) = host_615.read32(NV_PGSP_MSGQ_HEAD_0) else {
                break;
            };
            host_615.flush_shared_mq();
            match ws.rpc_615.mq.rx_pop_frame(shared, rx_head, &mut ws.rx_frame) {
                Ok(Msgq615RxPop::Empty) => break,
                Ok(Msgq615RxPop::Stale { new_rx_tail }) => {
                    let _ = host_615.write32(NV_PGSP_MSGQ_TAIL_0, new_rx_tail);
                    continue;
                }
                Ok(Msgq615RxPop::Frame {
                    nvdm_type: nt,
                    payload_len,
                    new_rx_tail,
                    ..
                }) => {
                    host_615.flush_shared_mq();
                    let _ = host_615.write32(NV_PGSP_MSGQ_TAIL_0, new_rx_tail);
                    out.popped += 1;
                    let bstart = MSGQ_615_HDR_BYTES_NO_ENC;
                    let bend = bstart + payload_len;
                    let pci = session.pci;
                    drain_615_frame(
                        &mut ws.rpc_615,
                        &mut host_615,
                        &mut session.health,
                        pci,
                        ctx.gpu_id,
                        &ctx.mmu_fault_queued_events,
                        nt,
                        &ws.rx_frame[bstart..bend],
                        batch,
                        batch_len,
                        &mut out.schedule_hbm_backoff,
                    );
                }
                Err(()) => {
                    ws.rpc_615.queue_corrupt = true;
                    break;
                }
            }
        }
        return out;
    }
    let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
    loop {
        if out.popped >= GSP_DRAIN_ROUND_MAX || *batch_len >= MAX_GSP_IRQ_BATCH {
            out.more = true;
            break;
        }
        let Ok(Some((elem_seq, rpc, plen))) =
            recv_580_shared_rpc(dma, mq, shared, &mut ws.rx_frame)
        else {
            break;
        };
        out.popped += 1;
        ws.rpc_580.rx_elem_seq = elem_seq.wrapping_add(1);
        let payload = &ws.rx_frame[pstart..pstart + plen];
        // The records the drain handles in place go to drain_580_rpc_event and nowhere else
        // (S6): the S6 call-site test runs this round on a session's status queue and compares
        // their effects with those of the RPC waits.
        if drain_580_rpc_event(
            session.pci,
            ctx.gpu_id,
            &ctx.mmu_fault_queued_events,
            rpc.function,
            payload,
            batch,
            batch_len,
            &mut out.schedule_hbm_backoff,
        ) {
            continue;
        }
        let mut host_580 = PciGsp580Host {
            inner: &mut pci_host,
            dma,
            mq,
        };
        let ev_res = ws.rpc_580.handle_async_event(&mut host_580, &rpc, payload);
        let seq_err = ws.rpc_580.take_last_seq_error().or_else(|| {
            if rpc.function == nv_rs_core::gpu::gsp_rpc::event::GSP_RUN_CPU_SEQUENCER {
                ev_res.err()
            } else {
                None
            }
        });
        if let Some(st) = seq_err {
            session.health.mark_fatal();
            note(session.pci, NOTE_GSP_SEQ_FAIL, st.0);
            retire_gsp_boot(session.pci);
        }
    }
    out
}

/// One unsolicited GSP-RM record the 580 IRQ drain popped ([`ga100_irq_drain_round`]), for
/// the functions the drain handles in place: `POST_EVENT` into the wakeup batch, `RC_TRIGGERED`
/// (the 580 head) through the one RC handler in batch mode (S6), `MMU_FAULT_QUEUED` counted.
/// Returns `false` for any other function, which the caller hands to the 580 client. The 580
/// twin of [`drain_615_rpc_event`]; out of line so host tests drive this call site itself.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn drain_580_rpc_event(
    pci: *mut c_void,
    gpu_id: u32,
    mmu_fault_queued_events: &AtomicU32,
    function: u32,
    payload: &[u8],
    batch: &mut [mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
    batch_len: &mut usize,
    schedule_hbm_backoff: &mut bool,
) -> bool {
    match function {
        ga100_intr::gsp_event_func::POST_EVENT => {
            if let Ok(hdr) = ga100_intr::PostEventHeader::decode(payload) {
                batch[*batch_len].write(PendingGspWakeup {
                    is_rc: false,
                    b_notify_list: hdr.b_notify_list,
                    info16: hdr.info16,
                    h_client: hdr.h_client,
                    h_event: hdr.h_event,
                    notify_index: hdr.notify_index,
                    data_or_xid: hdr.data,
                    event_data_size: hdr.event_data_size,
                });
                *batch_len += 1;
            }
        }
        ga100_intr::gsp_event_func::RC_TRIGGERED => {
            if let Ok(rch) = ga100_intr::RcTriggeredHeader::decode(payload) {
                handle_rc_record(
                    pci,
                    gpu_id,
                    function,
                    payload,
                    &rch,
                    RcDeliveryMode::IrqBatch {
                        batch,
                        batch_len,
                        schedule_hbm_backoff,
                    },
                );
            }
        }
        ga100_intr::gsp_event_func::MMU_FAULT_QUEUED => {
            // Notify-only (`_kgspRpcMMUFaultQueued` just schedules the UVM ISR). GSP-RM owns the
            // non-replayable buffer and its GET/PUT; the CPU never touches them on a GSP client.
            mmu_fault_queued_events.fetch_add(1, Ordering::Relaxed);
        }
        _ => return false,
    }
    true
}

/// Delivers queued OS-event wakeups OUTSIDE `GspRpcGuard` (takes only irqsave spinlocks).
#[inline(never)]
fn ga100_irq_deliver_gsp_wakeups(
    ctx: &Ga100IrqContext,
    batch: &[mem::MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH],
    batch_len: usize,
) {
    let mut i = 0usize;
    while i < batch_len.min(MAX_GSP_IRQ_BATCH) {
        let item = unsafe { batch[i].assume_init_ref() };
        if item.is_rc {
            crate::rmapi_node::dispatch_gsp_rc_wake(ctx.gpu_id, item.data_or_xid, item.info16);
        } else {
            let hdr = ga100_intr::PostEventHeader {
                h_client: item.h_client,
                h_event: item.h_event,
                notify_index: item.notify_index,
                data: item.data_or_xid,
                info16: item.info16,
                b_notify_list: item.b_notify_list,
                status: 0,
                event_data_size: item.event_data_size,
            };
            crate::rmapi_node::dispatch_gsp_post_event(ctx.gpu_id, &hdr);
        }
        i += 1;
    }
}

/// Puts the GSP vector back on the pending set and re-runs this threaded handler, so a
/// backlog left by the round bound is drained without waiting for another interrupt.
#[inline(never)]
fn ga100_irq_requeue_gsp(ctx: &Ga100IrqContext, vector: u32) {
    if ctx.gsp_vector < ctx.profile.max_vectors {
        let gl = ga100_intr::leaf_index(ctx.gsp_vector) as usize;
        ctx.pending_leaves[gl]
            .fetch_or(1u32 << ga100_intr::leaf_bit(ctx.gsp_vector), Ordering::Release);
    }
    let handle = ctx.irq_handle.load(Ordering::Acquire);
    if !handle.is_null() {
        unsafe { nv_rs_irq_wake_thread(handle, vector) };
    }
}

/// Drains unsolicited GSP-RM `statQueue` records until the queue is empty (stock
/// `_kgspRpcDrainEvents` loops until `NV_WARN_NOTHING_TO_DO`), in bounded rounds under
/// `GspRpcGuard`; wakeups are delivered OUTSIDE the guard after every round (ABBA-safe).
/// Returns the number of records popped.
#[inline(never)]
fn ga100_irq_drain_gsp_events(ctx: &Ga100IrqContext, vector: u32) -> u32 {
    let mut batch = [const { mem::MaybeUninit::<PendingGspWakeup>::uninit() }; MAX_GSP_IRQ_BATCH];
    let mut total = 0u32;
    let mut had_session = false;
    let mut schedule_hbm_backoff = false;
    let mut rounds = 0u32;
    loop {
        let mut batch_len = 0usize;
        let round = ga100_irq_drain_round(ctx, &mut batch, &mut batch_len);
        had_session |= round.session;
        schedule_hbm_backoff |= round.schedule_hbm_backoff;
        total = total.saturating_add(round.popped);
        ga100_irq_deliver_gsp_wakeups(ctx, &batch, batch_len);
        rounds += 1;
        if !round.more {
            break;
        }
        if rounds >= GSP_DRAIN_MAX_ROUNDS {
            ga100_irq_requeue_gsp(ctx, vector);
            break;
        }
    }
    if schedule_hbm_backoff {
        unsafe { nv_rs_ga100_hbm_schedule_backoff(ctx.gpu_id) };
    }
    if had_session {
        // `kflcnIntrRetrigger_GA100`: re-signal anything GSP raised while we drained.
        let mut io = PciIrqIo(ctx.pci);
        let _ = ga100_intr::retrigger_gsp_falcon_intr(&mut io);
    }
    total
}

/// Consecutive GSP-vector passes without progress before the vector is left masked.
const GSP_IRQ_STORM_PASSES: u32 = 64;
/// Consecutive empty MSIs reported once by the top half.
const EMPTY_MSI_STORM_PASSES: u32 = 1 << 16;

/// Services one GSP-vector pass in stock order (`intrServiceStall` clears the latched leaf,
/// then `kgspService_TU102` clears HALT and SWGEN0 before draining). The CPU leaf and the
/// falcon bits are acknowledged whether or not a session exists, so a GSP interrupt without a
/// session cannot ping-pong between hardirq and thread. Returns whether the pass made
/// progress (SWGEN0 or HALT was pending, or a record was popped).
#[inline(never)]
fn ga100_irq_service_gsp(ctx: &Ga100IrqContext, vector: u32) -> bool {
    let mut io = PciIrqIo(ctx.pci);
    let irqstat = ga100_intr::ack_gsp_interrupt(&mut io, ctx.gsp_vector).unwrap_or(0);
    if (irqstat & ga100_intr::GA100_FALCON_IRQ_HALT_BIT) != 0 {
        unsafe { nv_rs_bringup_note_ratelimited(ctx.pci, NOTE_GSP_IRQSTAT, irqstat) };
    }
    let popped = ga100_irq_drain_gsp_events(ctx, vector);
    let seen = ga100_intr::GA100_FALCON_IRQ_SWGEN0_BIT | ga100_intr::GA100_FALCON_IRQ_HALT_BIT;
    popped != 0 || (irqstat & seen) != 0
}

/// Storm guard for the GSP vector: after `GSP_IRQ_STORM_PASSES` consecutive passes without
/// progress the vector stays masked (`LEAF_EN_CLEAR`) and this is logged once. Returns `true`
/// while the vector must stay masked.
#[inline(never)]
fn ga100_irq_gsp_storm_guard(ctx: &Ga100IrqContext, progress: bool) -> bool {
    if ctx.gsp_storm_masked.load(Ordering::Relaxed) {
        return true;
    }
    // Only the threaded handler of this vector runs this, one pass at a time.
    let (idle, mask) = ga100_intr::storm_guard_step(
        ctx.gsp_idle_passes.load(Ordering::Relaxed),
        progress,
        GSP_IRQ_STORM_PASSES,
    );
    ctx.gsp_idle_passes.store(idle, Ordering::Relaxed);
    if !mask {
        return false;
    }
    ctx.gsp_storm_masked.store(true, Ordering::Relaxed);
    let mut io = PciIrqIo(ctx.pci);
    let _ = ga100_intr::disable_vector(&mut io, ctx.gsp_vector);
    unsafe { nv_rs_bringup_note(ctx.pci, NOTE_GSP_IRQ_STORM, ctx.gsp_vector) };
    true
}

/// Masks (never acknowledges) enabled CPU-tree vectors this driver does not own, e.g. a fault
/// vector some other agent enabled: acknowledging a fault vector from the CPU would discard
/// faults that GSP-RM or UVM own (`kern_gmmu.c` registers them only when not a GSP client).
#[inline(never)]
fn ga100_irq_mask_foreign(
    ctx: &Ga100IrqContext,
    foreign: &[u32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT],
) {
    let mut io = PciIrqIo(ctx.pci);
    let mut any = 0u32;
    let mut l = 0usize;
    while l < ctx.profile.leaf_count {
        if foreign[l] != 0 {
            if let Ok(reg) = ga100_intr::leaf_en_clear_reg_for_profile(ctx.profile, l as u32) {
                let _ = ga100_intr::RegisterIo::write32(&mut io, reg, foreign[l]);
            }
            any |= 1u32 << l;
        }
        l += 1;
    }
    if any != 0 && !ctx.foreign_vector_logged.swap(true, Ordering::Relaxed) {
        unsafe { nv_rs_bringup_note(ctx.pci, NOTE_GSP_IRQ_FOREIGN, any) };
    }
}

/// Threaded IRQ bottom half: services what the top half deferred (the GSP status queue),
/// then re-enables the vectors it owns and re-arms edge MSI. NEVER acquires `nv_rs_rmapi_lock`.
unsafe extern "C" fn ga100_irq_thread(raw_ctx: *mut c_void, vector: u32) {
    if raw_ctx.is_null() {
        return;
    }
    let ctx = &*raw_ctx.cast::<Ga100IrqContext>();
    let mut taken = [0u32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT];
    let mut i = 0usize;
    while i < ctx.profile.leaf_count {
        taken[i] = ctx.pending_leaves[i].swap(0, Ordering::AcqRel);
        i += 1;
    }
    let mut reenable = [0u32; ga100_intr::MAX_CPU_INTR_LEAF_COUNT];

    // 1. Unsolicited GSP-RM statQueue drain under GspRpcGuard (only when GSP vector fired).
    //    MMU_FAULT_QUEUED (0x1005) is notify-only; no fault-buffer register is touched here.
    if leaf_vec_pending(&taken, ctx.gsp_vector) {
        let gl = ga100_intr::leaf_index(ctx.gsp_vector) as usize;
        let gbit = 1u32 << ga100_intr::leaf_bit(ctx.gsp_vector);
        taken[gl] &= !gbit;
        let progress = ga100_irq_service_gsp(ctx, vector);
        if !ga100_irq_gsp_storm_guard(ctx, progress) {
            reenable[gl] |= gbit;
        }
    }

    // 2. Any remaining bit is an enabled vector we do not own (we only enable the GSP vector
    //    and the non-stall notification leaves). The top half masked it; keep it masked and
    //    never acknowledge it: it may be a fault vector whose buffer GSP-RM or UVM owns.
    let mut any_foreign = false;
    let mut f = 0usize;
    while f < ctx.profile.leaf_count {
        if taken[f] != 0 {
            any_foreign = true;
            break;
        }
        f += 1;
    }
    if any_foreign {
        ga100_irq_mask_foreign(ctx, &taken);
    }

    // 3. Re-enable what was serviced and re-arm edge MSI so a source that latched meanwhile
    //    interrupts again (0x0008_8704 on Turing/Ampere/Ada; TOP_EN_CLEAR -> TOP_EN_SET on
    //    Hopper/Blackwell). Once quiesce has started (its mask callback set `quiescing` before
    //    masking the whole tree) re-enable nothing, so the next driver starts from a clean tree.
    if ctx.quiescing.load(Ordering::SeqCst) {
        return;
    }
    let mut io = PciIrqIo(ctx.pci);
    let mut any_reenable = false;
    let mut r = 0usize;
    while r < ctx.profile.leaf_count {
        if reenable[r] != 0 {
            any_reenable = true;
            break;
        }
        r += 1;
    }
    if any_reenable {
        let _ = ga100_intr::reenable_leaf_bits_for_profile(&mut io, ctx.profile, &reenable);
    }
    ga100_irq_rearm_if_needed(ctx, &mut io);
}

static GA100_GSP_IRQ_OPS: crate::irq::IrqCallbacks = crate::irq::IrqCallbacks {
    mask: ga100_irq_mask,
    unmask: ga100_irq_unmask,
    top: ga100_irq_top,
    thread: ga100_irq_thread,
};

#[inline(never)]
fn arm_ga100_irq(pci: *mut c_void, irq_ctx: *mut Ga100IrqContext) -> Option<*mut c_void> {
    let mut msix_vecs = 0u32;
    let mut msi_cap = false;
    let mut intx = false;
    let cap_rc = unsafe {
        nv_rs_irq_cold_capabilities(
            pci,
            false, // MSI first, matching stock GA100
            &mut msix_vecs,
            &mut msi_cap,
            &mut intx,
        )
    };
    if cap_rc != 0 {
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_IRQ_ARM, 0x8000_0000 | (-cap_rc) as u32) };
        return None;
    }
    let mut irq_handle: *mut c_void = ptr::null_mut();
    let prep_rc = unsafe {
        nv_rs_irq_prepare_driver_pci(
            pci,
            1,
            0,
            msi_cap,
            intx,
            &GA100_GSP_IRQ_OPS,
            irq_ctx.cast(),
            &mut irq_handle,
        )
    };
    if prep_rc != 0 || irq_handle.is_null() {
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_IRQ_ARM, 0x8000_0000 | (-prep_rc) as u32) };
        return None;
    }
    let mode = unsafe { nv_rs_irq_mode(irq_handle) };
    let msi_enabled = unsafe { nv_rs_irq_msi_enabled(irq_handle) };
    unsafe {
        (*irq_ctx).irq_handle.store(irq_handle, Ordering::Release);
        (*irq_ctx)
            .is_msi
            .store(mode == crate::irq::MSI || msi_enabled, Ordering::Release);
        (*irq_ctx)
            .is_msix
            .store(mode == crate::irq::MSIX, Ordering::Release);
    }
    let arm_rc = unsafe { nv_rs_irq_arm(irq_handle) };
    if arm_rc != 0 {
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_IRQ_ARM, 0x8000_0000 | (-arm_rc) as u32);
            let _ = nv_rs_irq_close(irq_handle);
        }
        return None;
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_GSP_IRQ_ARM, mode) };
    Some(irq_handle)
}

#[inline(never)]
fn close_ga100_irq(pair: (*mut c_void, *mut Ga100IrqContext)) {
    let (irq_handle, irq_ctx) = pair;
    let mut closed = true;
    if !irq_handle.is_null() {
        closed = unsafe { nv_rs_irq_close(irq_handle) } == 0;
    }
    if closed {
        free_ga100_irq_context(irq_ctx);
    }
}

struct LiveGspSession {
    active: AtomicBool,
    shutdown: AtomicBool,
    gpu_id: AtomicU32,
    /// Consecutive RPC timeouts and the fatal flag (`RpcHealth::fatal`): a fatal session
    /// fails escapes fast and skips `UNLOADING_GUEST_DRIVER` at teardown.
    health: RpcHealth,
    pci: *mut c_void,
    family: ArchFamily,
    /// GSP firmware chip family the session booted (`ga100`, `ga10x`, ...; [`session_family`]).
    chip: GspFirmwareChipFamily,
    engine: GspRpcEngine,
    next_client_handle: u32,
    next_object_handle: u32,
    workspace: *mut GspWorkspace,
    dma: Option<LinuxDma>,
    boot_dma: *mut GspBootDmaSet,
    /// Set when GSP-RM was booted through the Turing-class Booter path.
    tu102: Option<Tu102Context>,
    /// Set when GSP-RM was booted through the GB202 FSP COT v2 + GSP-FMC path.
    gb202_fsp: bool,
    /// Chip `NV_PMC_BOOT_0` captured for GB202 sequencer `CORE_RESET` (`NV_PGSP_FALCON_RM`).
    gb202_chip_id0: Option<u32>,
    /// Set when FSP clock boost was enabled during GB202 boot (disabled on teardown).
    fsp_clock_boost: bool,
    /// Armed GA100 MSI IRQ handle & heap context (extracted and closed OUTSIDE `GspRpcGuard`
    /// prior to `UNLOADING_GUEST_DRIVER` teardown so `synchronize_irq()` can never deadlock).
    irq_handle: *mut c_void,
    irq_ctx: *mut Ga100IrqContext,
    /// Distinct non-zero session generation assigned on install (`GSP_SESSION_GENERATION`),
    /// read via [`physical_bar1_session`] by the channel VRAM slab and UVM page-table pool.
    /// Written under `GspRpcGuard` (before `active` is set, and 0 at teardown); atomic so that
    /// [`live_session_generation`] can read it without the guard.
    generation: AtomicU64,
    /// Probed `(PMC_BOOT_0, PMC_BOOT_42)` recorded at bringup for L-2 chip identity verification.
    probed_boot0: u32,
    probed_boot42: u32,
    /// GB202 doorbells that hit a `0xbad*` `TIME_0` wrap and were confirmed live via `PMC_BOOT_42`.
    doorbell_t0_disambig: AtomicU64,
    /// Per-session L2 sysmem evict sequence, outcome, and timeout-latch state.
    /// Once `l2_evict_degraded` latches, clearing it requires a device rebind or `rmmod`.
    l2_evict_seq: u32,
    l2_evict_ok: u32,
    l2_evict_disabled: u32,
    l2_evict_timeout: u32,
    l2_evict_badf: u32,
    l2_evict_skip: u32,
    l2_evict_latched_skip: u32,
    l2_evict_consec_timeout: u32,
    l2_evict_degraded: bool,
    /// F5: latched after first 0xc8 MMU invalidate failure on a fatal session so teardown fails fast.
    mmu_inv_failed_on_fatal: bool,
    l2_quarantined_pages: u64,
    l2_quarantined_events: u32,
    /// Per-session `MC_SERVICE_INTERRUPTS` (`0x2080_1702`) call and nonstall-drain counts.
    mc_service_calls: u32,
    mc_service_drains: u32,
    #[cfg(test)]
    test_bar1_p2p: (u64, u64, u64, u64),
}

/// Monotonic source of [`LiveGspSession::generation`] (serialized by `GspRpcGuard`).
static mut GSP_SESSION_GENERATION: u64 = 0;

impl LiveGspSession {
    const fn empty() -> Self {
        Self {
            generation: AtomicU64::new(0),
            active: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            gpu_id: AtomicU32::new(0),
            health: RpcHealth::new(),
            pci: ptr::null_mut(),
            family: ArchFamily::Turing,
            chip: GspFirmwareChipFamily::Null,
            engine: GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), GSP_RPC_POLL_ITERS),
            next_client_handle: 0xc1d0_0001,
            next_object_handle: 0xbeef_0001,
            workspace: ptr::null_mut(),
            dma: None,
            boot_dma: ptr::null_mut(),
            tu102: None,
            gb202_fsp: false,
            gb202_chip_id0: None,
            fsp_clock_boost: false,
            irq_handle: ptr::null_mut(),
            irq_ctx: ptr::null_mut(),
            probed_boot0: 0,
            probed_boot42: 0,
            doorbell_t0_disambig: AtomicU64::new(0),
            l2_evict_seq: 0,
            l2_evict_ok: 0,
            l2_evict_disabled: 0,
            l2_evict_timeout: 0,
            l2_evict_badf: 0,
            l2_evict_skip: 0,
            l2_evict_latched_skip: 0,
            l2_evict_consec_timeout: 0,
            l2_evict_degraded: false,
            mmu_inv_failed_on_fatal: false,
            l2_quarantined_pages: 0,
            l2_quarantined_events: 0,
            mc_service_calls: 0,
            mc_service_drains: 0,
            #[cfg(test)]
            test_bar1_p2p: (0, 0, 0, 0),
        }
    }

    #[inline]
    fn take_irq(&mut self) -> (*mut c_void, *mut Ga100IrqContext) {
        let handle = self.irq_handle;
        let ctx = self.irq_ctx;
        self.irq_handle = ptr::null_mut();
        self.irq_ctx = ptr::null_mut();
        (handle, ctx)
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    #[inline]
    fn gpu(&self) -> u32 {
        self.gpu_id.load(Ordering::Relaxed)
    }

    #[inline]
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline(never)]
    fn sync_cmdq_to_dma(&mut self) {
        if let Some(dma) = self.dma.as_ref() {
            if !self.boot_dma.is_null() {
                let bd = unsafe { &*self.boot_dma };
                if let Some(mq) = bd.shared_mq_dma.as_ref() {
                    let _ = dma.flush_backing(&mq.backing);
                }
            }
        }
    }

    /// Ends the session. Returns whether GSP-RM, and every engine it ran, is verifiably stopped
    /// (or there was nothing to stop), i.e. whether the DMA set was freed. `false`: the set is
    /// kept and the device retired, and the caller keeps everything else GSP-RM or those engines
    /// could still write (channel USERD and notifier pins, a CE scrubber page tree).
    #[inline(never)]
    fn teardown(&mut self) -> bool {
        // GSP-RM keeps writing to its queues and log buffers until its core is reset, so the
        // DMA set is only freed once that reset is verified and GSP-RM acknowledged its unload
        // (`quiesce_live_gsp_for_teardown`).
        let mut dma_safe = true;
        if self.is_active() && !self.pci.is_null() && !self.workspace.is_null() {
            let ws = unsafe { &mut *self.workspace };
            dma_safe = quiesce_live_gsp_for_teardown(
                gsp_abi(),
                self.pci,
                self.gpu(),
                ws,
                self.dma.as_ref(),
                self.boot_dma,
                self.tu102,
                self.gb202_fsp,
                self.gb202_chip_id0,
                self.fsp_clock_boost,
                self.health.fatal,
                self.is_shutdown(),
                Some(&mut self.engine),
                None,
            );
        }
        if let Some(mut dma) = self.dma.take() {
            let bd = self.boot_dma;
            self.boot_dma = ptr::null_mut();
            if dma_safe {
                unsafe { GspBootDmaSet::release_and_free(bd, &mut dma) };
                let _ = dma.close_in_place();
            }
            // Otherwise `dma` drops open: its allocations stay (and are reported) rather
            // than being handed back to the kernel while GSP-RM may still write to them.
        }
        if !self.workspace.is_null() {
            let raw = self.workspace;
            self.workspace = ptr::null_mut();
            let _ = unsafe { nv_rs_clock_store_free(raw.cast()) };
        }
        if self.l2_quarantined_events > 0 || self.l2_quarantined_pages > 0 {
            unsafe {
                nv_rs_gsp_l2_quarantine_log(
                    self.pci,
                    self.gpu(),
                    0,
                    self.l2_quarantined_pages,
                    self.l2_quarantined_events,
                    true,
                );
            }
        }
        self.active.store(false, Ordering::Release);
        self.gpu_id.store(0, Ordering::Relaxed);
        self.health.reset();
        self.pci = ptr::null_mut();
        self.probed_boot0 = 0;
        self.probed_boot42 = 0;
        self.doorbell_t0_disambig.store(0, Ordering::Relaxed);
        self.l2_evict_latched_skip = 0;
        self.l2_quarantined_pages = 0;
        self.l2_quarantined_events = 0;
        self.next_client_handle = 0xc1d0_0001;
        self.next_object_handle = 0xbeef_0001;
        self.tu102 = None;
        self.gb202_fsp = false;
        self.gb202_chip_id0 = None;
        self.fsp_clock_boost = false;
        self.irq_handle = ptr::null_mut();
        self.irq_ctx = ptr::null_mut();
        self.generation.store(0, Ordering::Release);
        dma_safe
    }
}

/// Restores BAR1 block register(s) saved by [`setup_580_static_bar1`] (`0x00B8_0F60`/`64` in
/// low-then-high order on Hopper/Blackwell; `0x00B8_0F40` on Turing/Ampere/Ada) and waits for
/// the bind to settle. No-op if nothing was saved.
#[inline(never)]
fn restore_saved_bar1_block<H: RegisterIo>(host: &mut H, ws: &mut GspWorkspace) {
    // Every caller retires physical-mode BAR1 CPU mappings (chan_vram_pool and
    // uvm_node::pt_pool_shutdown) before reaching restore_saved_bar1_block.
    ws.bar1_physical = false;
    ws.static_bar1_ready = false;
    ws.bar1_phys = 0;
    ws.bar1_bytes = 0;
    let saved = ws
        .saved_bar1_block_valid
        .then_some((ws.saved_bar1_block, ws.saved_bar1_block_hi));
    let split = ws.bar1_split_reg;
    ws.saved_bar1_block = 0;
    ws.saved_bar1_block_hi = 0;
    ws.saved_bar1_block_valid = false;
    nv_rs_core::gpu::chip_arch::bar1_block_restore(host, split, saved);
}

/// The unload request a teardown sends GSP-RM before the route quiesce, by `gsp_abi` and
/// session state ([`teardown_unload_route`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TeardownUnloadRoute {
    /// A fatal session (back-to-back RPC timeouts, a corrupt status queue, a failed runtime
    /// sequencer op) or a GPU past `.shutdown`: nothing is sent, so no RPC timeout is stacked
    /// before the quiesce.
    Skip,
    /// 615.71.09: GMCAPI `GSP_SUSPEND`, then the stock suspend wait ([`unload_615_for_teardown`]).
    Suspend615,
    /// 580.178.04: `UNLOADING_GUEST_DRIVER` over the shared message queue.
    Unload580,
    /// The direct-ring engine: `UNLOADING_GUEST_DRIVER`.
    UnloadDirect,
}

/// Picks the teardown's unload request (S4, S11): a fatal or shut-down session sends nothing on
/// any ABI.
const fn teardown_unload_route(
    abi: GspAbiVersion,
    fatal: bool,
    is_shutdown: bool,
) -> TeardownUnloadRoute {
    if fatal || is_shutdown {
        return TeardownUnloadRoute::Skip;
    }
    match abi {
        GspAbiVersion::R615 => TeardownUnloadRoute::Suspend615,
        GspAbiVersion::R580 => TeardownUnloadRoute::Unload580,
        GspAbiVersion::R620 => TeardownUnloadRoute::UnloadDirect,
    }
}

/// What the teardown's unload request got from GSP-RM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TeardownUnload {
    /// The unload reply (580, direct ring) or, under 615, the `GSP_SUSPEND` send status
    /// (`Ok(NvStatus::OK)` once queued). `Err` when nothing reached GSP-RM.
    st: Result<NvStatus, NvStatus>,
    /// 615: the suspend wait already ran, with the status-queue drain, so the route quiesce
    /// must not wait again.
    waited_for_suspend: bool,
    /// 615: GSP-RM reached the suspended state. `GSP_SUSPEND` is fire-and-forget (stock 615
    /// `kgspUnloadRm`), so this is the 615 counterpart of an NV_OK unload reply. Always true on
    /// the other routes, where the reply status alone decides.
    suspend_confirmed: bool,
}

impl TeardownUnload {
    /// A 580 or direct-ring unload reply, or the transport failure that stands in for one.
    const fn reply(st: Result<NvStatus, NvStatus>) -> Self {
        Self {
            st,
            waited_for_suspend: false,
            suspend_confirmed: true,
        }
    }

    /// `(wait_for_suspend, unload_ok)` for the route quiesce (S4, N4): wait for the suspend
    /// after any reply the 615 path has not already waited on, and treat the engines as idle
    /// (free the boot DMA set) only on an NV_OK reply and, under 615, a confirmed suspend.
    const fn verdict(self) -> (bool, bool) {
        let (replied, unload_ok) = unload_reply_verdict(self.st);
        (
            replied && !self.waited_for_suspend,
            unload_ok && self.suspend_confirmed,
        )
    }
}

/// The GSP-RM side of the 615.71.09 teardown unload, so [`unload_615_for_teardown`] runs on a
/// host-test transport as well as on a session's live queue ([`LiveSuspend615`]).
trait Suspend615Transport {
    /// Queues GMCAPI `GSP_SUSPEND` (`flags` 0: a regular unload).
    fn send_gsp_suspend(&mut self) -> Result<(), NvStatus>;
    /// Stock 615 `kgspWaitForProcessorSuspend_TU102(..., bProcessRpcs = NV_TRUE)`: polls
    /// `mailbox0` for the suspended state while draining incoming status-queue messages, so
    /// GSP-RM cannot stall on a full ring before halting.
    fn wait_for_processor_suspend(&mut self, mailbox0: u32, timeout_us: u32)
        -> Result<u32, NvStatus>;
    /// The suspend wait without the drain: polls the GSP `MAILBOX0` alone, as the 580 quiesce
    /// does (`gsp_falcon_hs::wait_for_processor_suspend`, bounded by `ctx.timeout_us`).
    fn poll_processor_suspend(&mut self, ctx: &Tu102Context) -> Result<(), NvStatus>;
}

/// The 615.71.09 message queue of a session being torn down.
struct LiveSuspend615<'a, 'h> {
    rpc: &'a mut Gsp615RpcClient,
    host: PciGsp580Host<'h>,
    shared: &'a mut [u8],
    rx_frame: &'a mut [u8],
}

impl Suspend615Transport for LiveSuspend615<'_, '_> {
    fn send_gsp_suspend(&mut self) -> Result<(), NvStatus> {
        self.rpc.gsp_suspend(&mut self.host, self.shared, 0)
    }

    fn wait_for_processor_suspend(
        &mut self,
        mailbox0: u32,
        timeout_us: u32,
    ) -> Result<u32, NvStatus> {
        self.rpc.wait_for_processor_suspend(
            &mut self.host,
            self.shared,
            self.rx_frame,
            mailbox0,
            timeout_us,
        )
    }

    fn poll_processor_suspend(&mut self, ctx: &Tu102Context) -> Result<(), NvStatus> {
        gsp_falcon_hs::wait_for_processor_suspend(&mut self.host, ctx)
    }
}

/// 615.71.09 teardown unload (S4): GMCAPI `GSP_SUSPEND`, then, on the Turing-class route, the
/// stock suspend wait on the GSP `MAILBOX0` with the status-queue drain (note `NOTE_GSP_SUSPEND`).
/// That wait replaces `quiesce_tu102`'s own, and only the suspended state it observes confirms
/// the unload: a suspend that is not sent, not waited on, or not reached keeps the DMA set.
/// A drain that stopped on an error before the suspend (not a timeout) is noted
/// (`NOTE_GSP_SUSPEND_DRAIN`) and followed by a `MAILBOX0` poll alone, whose result decides:
/// stock `_kgspRpcDrainOneEvent` logs a failed event and keeps waiting (`kernel_gsp.c:2006-2010`),
/// so such an error alone must not retire the device.
#[inline(never)]
fn unload_615_for_teardown<T: Suspend615Transport>(
    transport: &mut T,
    pci: *mut c_void,
    tu102: Option<Tu102Context>,
) -> TeardownUnload {
    let st = transport.send_gsp_suspend().map(|()| NvStatus::OK);
    let mut out = TeardownUnload {
        st,
        waited_for_suspend: false,
        suspend_confirmed: false,
    };
    if st.is_ok() {
        if let Some(ctx) = tu102 {
            let mbox0 = ctx.gsp.base + gsp_falcon_hs::flcn::MAILBOX0;
            let mut suspended = transport
                .wait_for_processor_suspend(mbox0, GSP_TU102_SUSPEND_TIMEOUT_US)
                .map(|_| ());
            if let Err(e) = suspended {
                if e != NvStatus(0x65) {
                    note(pci, NOTE_GSP_SUSPEND_DRAIN, 0x8000_0000 | e.0);
                    suspended = transport.poll_processor_suspend(&ctx);
                }
            }
            note(pci, NOTE_GSP_SUSPEND, status_note(suspended));
            out.waited_for_suspend = true;
            out.suspend_confirmed = suspended.is_ok();
        }
    }
    out
}

/// Shared hardware teardown helper for both [`LiveGspSession::teardown`] and
/// [`cleanup_failed_install`]: restores GA100 HBM (S11) and the saved BAR1 block, sends the
/// unload request of `abi` ([`teardown_unload_route`]: `UNLOADING_GUEST_DRIVER` under 580 and
/// the direct ring, `GSP_SUSPEND` under 615.71.09, nothing for a fatal or shut-down session),
/// and runs the route-specific quiesce ([`quiesce_teardown_route`]).
///
/// Returns `true` only when GSP-RM and its engines are verifiably stopped and the boot
/// DMA set may be freed; otherwise retires the device via [`retire_gsp_boot`] and returns
/// `false` so the caller keeps the DMA allocations pinned.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn quiesce_live_gsp_for_teardown(
    abi: GspAbiVersion,
    pci: *mut c_void,
    gpu_id: u32,
    ws: &mut GspWorkspace,
    dma: Option<&LinuxDma>,
    boot_dma: *mut GspBootDmaSet,
    tu102: Option<Tu102Context>,
    gb202_fsp: bool,
    gb202_chip_id0: Option<u32>,
    fsp_clock_boost: bool,
    fatal: bool,
    is_shutdown: bool,
    engine: Option<&mut GspRpcEngine>,
    force_latch_err: Option<i32>,
) -> bool {
    let mut host = GspPciHost {
        pci,
        reg_save_area: [0; 8],
        tu102,
        gb202_chip_id0,
    };
    // S11: Restore HBM PLL only when the session is neither shutting down nor fatal, then
    // always clear per-workspace HBM state, the lock-free snapshot, and the fault table.
    if !is_shutdown && !fatal {
        crate::ga100_platform_hooks::restore_ga100_hbm_on_teardown(pci, &mut ws.ga100_hbm_ctrl);
    }
    ws.ga100_hbm_ctrl = None;
    ws.ga100_hbm_backoff = None;
    if gpu_id != 0 {
        clear_hbm_snapshot(gpu_id);
        crate::rmapi_node::clear_gpu_hbm_fault(gpu_id);
        crate::rmapi_node::rc_notifier_disarm_gpu(gpu_id);
    }
    // Static BAR1 switched BAR1_BLOCK to physical mode; give the saved block back on
    // every teardown path, including a fatal session that skips the unload RPC.
    restore_saved_bar1_block(&mut host, ws);
    let route = teardown_unload_route(abi, fatal, is_shutdown);
    let unload = match route {
        // GSP-RM stopped answering (back-to-back timeouts), its status queue is corrupt, or a
        // runtime sequencer op failed; do not stack another RPC timeout before quiescing.
        TeardownUnloadRoute::Skip => TeardownUnload::reply(Err(NvStatus(0x65))),
        TeardownUnloadRoute::Suspend615 => {
            // Without the session's 615 queue nothing is sent and nothing is confirmed.
            let mut unload = TeardownUnload {
                st: Err(NvStatus(0x40)),
                waited_for_suspend: false,
                suspend_confirmed: false,
            };
            if let Some(dma_ref) = dma {
                if !boot_dma.is_null() {
                    let bd = unsafe { &*boot_dma };
                    if let Some(mq) = bd.shared_mq_dma.as_ref() {
                        if !bd.shared_mq_ptr.is_null() {
                            let shared = unsafe {
                                core::slice::from_raw_parts_mut(
                                    bd.shared_mq_ptr,
                                    MSGQ_615_SHARED_BYTES,
                                )
                            };
                            let mut live = LiveSuspend615 {
                                rpc: &mut ws.rpc_615,
                                host: PciGsp580Host {
                                    inner: &mut host,
                                    dma: dma_ref,
                                    mq,
                                },
                                shared,
                                rx_frame: &mut ws.rx_frame,
                            };
                            unload = unload_615_for_teardown(&mut live, pci, tu102);
                        }
                    }
                }
            }
            unload
        }
        TeardownUnloadRoute::Unload580 => TeardownUnload::reply(if let Some(dma_ref) = dma {
            if !boot_dma.is_null() {
                let bd = unsafe { &*boot_dma };
                if let Some(mq) = bd.shared_mq_dma.as_ref() {
                    if !bd.shared_mq_ptr.is_null() {
                        let shared = unsafe {
                            core::slice::from_raw_parts_mut(
                                bd.shared_mq_ptr,
                                MSGQ_580_SHARED_BYTES,
                            )
                        };
                        let mut host_580 = PciGsp580Host {
                            inner: &mut host,
                            dma: dma_ref,
                            mq,
                        };
                        ws.rpc_580.unloading_guest_driver(
                            &mut host_580,
                            shared,
                            &mut ws.rx_frame,
                            false,
                            false,
                            0,
                        )
                    } else {
                        Err(NvStatus(0x40))
                    }
                } else {
                    Err(NvStatus(0x40))
                }
            } else {
                Err(NvStatus(0x40))
            }
        } else {
            Err(NvStatus(0x40))
        }),
        TeardownUnloadRoute::UnloadDirect => TeardownUnload::reply(if let Some(eng) = engine {
            eng.unloading_guest_driver(
                &mut host,
                &mut ws.cmdq,
                &ws.msgq,
                &mut ws.scratch,
                &mut ws.tx_payload,
                &mut ws.rx_payload,
                false,
                false,
                0,
            )
        } else {
            Err(NvStatus(0x40))
        }),
    };
    #[cfg(test)]
    let unload = test_unload_reply_for(route, unload);
    let note_val = match unload.st {
        Ok(s) => s.0,
        Err(s) => 0x8000_0000 | s.0,
    };
    unsafe { nv_rs_bringup_note(pci, NOTE_GSP_UNLOAD, note_val) };
    quiesce_teardown_route(
        &mut host,
        pci,
        &mut ws.rx_frame,
        unload,
        tu102,
        gb202_fsp,
        fsp_clock_boost,
        force_latch_err,
    )
}

/// The route-specific quiesce of a teardown (`Tu102`, `Gb202Fsp`, or `LegacyDirect`) after its
/// unload request, deciding from `unload` ([`TeardownUnload::verdict`]) whether the boot DMA set
/// may be freed. Returns `true` only when GSP-RM and its engines are verifiably stopped;
/// otherwise the device is retired ([`retire_gsp_boot`]) and the caller keeps the set.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn quiesce_teardown_route<H: SequencerHost>(
    host: &mut H,
    pci: *mut c_void,
    rx_frame: &mut [u8],
    unload: TeardownUnload,
    tu102: Option<Tu102Context>,
    gb202_fsp: bool,
    fsp_clock_boost: bool,
    force_latch_err: Option<i32>,
) -> bool {
    // N4: Wait for suspend on any transport reply (Ok(_)) the 615 path has not already waited
    // on, but treat engines as idle and allow DMA release ONLY when GSP-RM returned NV_OK
    // (Ok(NvStatus::OK)) and, under 615, confirmed the suspend.
    let (wait_for_suspend, unload_ok) = unload.verdict();
    if let Some(ctx) = tu102 {
        // Without an NV_OK reply from GSP-RM (fatal session, transport error, or non-zero
        // rpc_result), or under 615 without a confirmed suspend, the channels, copy engines, GR
        // and FECS it ran may still be using this session's runtime buffers (instance blocks,
        // USERD, method buffers, FECS_EVENT).
        quiesce_tu102_for_release(host, pci, &ctx, wait_for_suspend, unload_ok)
    } else if gb202_fsp {
        let safe = quiesce_gb202(
            host,
            pci,
            wait_for_suspend,
            unload_ok,
            fsp_clock_boost,
            rx_frame,
        );
        if !safe {
            retire_gsp_boot(pci);
        } else if let Some(err) = force_latch_err {
            unsafe { nv_rs_pci_mark_boot_dead(pci, err) };
            note(pci, NOTE_GSP_BOOT_DEAD, err as u32);
        }
        safe
    } else {
        // LegacyDirect route: clear bus mastering and retire on non-OK unload or failed
        // session install so DMA is never freed while GSP-RM may still run.
        let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
        let safe = unload_ok && force_latch_err.is_none();
        if !safe {
            retire_gsp_boot(pci);
        }
        safe
    }
}

/// N4: Separates transport reply (`wait_for_suspend`: GSP-RM answered, so wait for suspend)
/// from clean unload acknowledgement (`unload_ok`: `rpc_result == NV_OK` only, gating
/// `engines_idle` and DMA release on all routes).
pub(crate) const fn unload_reply_verdict(st: Result<NvStatus, NvStatus>) -> (bool, bool) {
    match st {
        Ok(NvStatus::OK) => (true, true),
        Ok(_) => (true, false),
        Err(_) => (false, false),
    }
}

struct GspSessionPool {
    sessions: [LiveGspSession; MAX_GSP_SESSIONS],
}

impl GspSessionPool {
    const fn new() -> Self {
        Self {
            sessions: [const { LiveGspSession::empty() }; MAX_GSP_SESSIONS],
        }
    }

    fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveGspSession> {
        if gpu_id == 0 {
            self.sessions.iter_mut().find(|s| s.is_active())
        } else {
            self.sessions
                .iter_mut()
                .find(|s| s.is_active() && s.gpu() == gpu_id)
        }
    }

    #[allow(dead_code)]
    fn by_gpu(&self, gpu_id: u32) -> Option<&LiveGspSession> {
        if gpu_id == 0 {
            self.sessions.iter().find(|s| s.is_active())
        } else {
            self.sessions
                .iter()
                .find(|s| s.is_active() && s.gpu() == gpu_id)
        }
    }

    fn any_active(&self) -> bool {
        self.sessions.iter().any(|s| s.is_active())
    }

    fn has_active(&self, gpu_id: u32) -> bool {
        self.sessions
            .iter()
            .any(|s| s.is_active() && (gpu_id == 0 || s.gpu() == gpu_id))
    }

    /// Problem #6: Pre-check session slot availability before touching hardware.
    fn check_slot_available(&self, gpu_id: u32, hopper_plus: bool) -> Result<(), i32> {
        if self
            .sessions
            .iter()
            .any(|s| s.is_active() && s.gpu() == gpu_id)
        {
            return if hopper_plus { Err(-16) } else { Ok(()) };
        }
        if self.sessions.iter().any(|s| !s.is_active()) {
            Ok(())
        } else {
            Err(-12)
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn install(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        family: ArchFamily,
        chip: GspFirmwareChipFamily,
        indices: RingIndices,
        workspace: HeapWorkspace,
        dma: LinuxDma,
        boot_dma: *mut GspBootDmaSet,
        tu102: Option<Tu102Context>,
        gb202_fsp: bool,
        gb202_chip_id0: Option<u32>,
        fsp_clock_boost: bool,
        probed_boot0: u32,
        probed_boot42: u32,
    ) -> Result<(), (i32, HeapWorkspace, LinuxDma)> {
        if is_gpu_shutdown(gpu_id) {
            return Err((-19, workspace, dma));
        }
        let hopper_plus = matches!(
            family,
            ArchFamily::Hopper | ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
        );
        if let Some(existing) = self
            .sessions
            .iter_mut()
            .find(|s| s.is_active() && s.gpu() == gpu_id)
        {
            if hopper_plus || gb202_fsp {
                return Err((-16, workspace, dma)); // B1: never boot over a live Hopper/Blackwell session
            }
            let _ = existing.teardown();
        }
        let Some(slot) = self.sessions.iter_mut().find(|s| !s.is_active()) else {
            return Err((-12, workspace, dma));
        };
        slot.health.reset();
        slot.l2_evict_seq = 0;
        slot.l2_evict_ok = 0;
        slot.l2_evict_disabled = 0;
        slot.l2_evict_timeout = 0;
        slot.l2_evict_badf = 0;
        slot.l2_evict_skip = 0;
        slot.l2_evict_latched_skip = 0;
        slot.l2_evict_consec_timeout = 0;
        slot.l2_evict_degraded = false;
        slot.mmu_inv_failed_on_fatal = false;
        slot.l2_quarantined_pages = 0;
        slot.l2_quarantined_events = 0;
        slot.mc_service_calls = 0;
        slot.mc_service_drains = 0;
        slot.probed_boot0 = probed_boot0;
        slot.probed_boot42 = probed_boot42;
        slot.doorbell_t0_disambig.store(0, Ordering::Relaxed);
        slot.pci = pci;
        slot.family = family;
        slot.chip = chip;
        slot.engine = GspRpcEngine::new(indices, GSP_RPC_POLL_ITERS);
        slot.next_client_handle = 0xc1d0_0001;
        slot.next_object_handle = 0xbeef_0001;
        slot.workspace = workspace.into_raw();
        slot.dma = Some(dma);
        slot.boot_dma = boot_dma;
        slot.tu102 = tu102;
        slot.gb202_fsp = gb202_fsp;
        slot.gb202_chip_id0 = gb202_chip_id0;
        slot.fsp_clock_boost = fsp_clock_boost;
        slot.irq_handle = ptr::null_mut();
        slot.irq_ctx = ptr::null_mut();
        // Caller holds GspRpcGuard, which serializes the counter.
        let generation = unsafe {
            let g = ptr::addr_of_mut!(GSP_SESSION_GENERATION);
            *g = (*g).wrapping_add(1).max(1);
            *g
        };
        slot.generation.store(generation, Ordering::Release);
        slot.shutdown.store(false, Ordering::Release);
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.active.store(true, Ordering::Release);
        Ok(())
    }
}

static mut GSP_SESSIONS: GspSessionPool = GspSessionPool::new();

/// Sticky per-GPU shutdown set populated by PCI `.shutdown` and never cleared by `install()`.
/// Guarantees `boot_gsp_rm` and `install()` cannot re-start GSP-RM or re-enable BME after shutdown.
static SHUTDOWN_GPUS: [AtomicU32; MAX_GSP_SESSIONS] =
    [const { AtomicU32::new(0) }; MAX_GSP_SESSIONS];
static SHUTDOWN_ALL: AtomicBool = AtomicBool::new(false);

pub(crate) fn is_gpu_shutdown(gpu_id: u32) -> bool {
    if SHUTDOWN_ALL.load(Ordering::Acquire) {
        return true;
    }
    if gpu_id == 0 || gpu_id == u32::MAX {
        return false;
    }
    for slot in SHUTDOWN_GPUS.iter() {
        if slot.load(Ordering::Acquire) == gpu_id {
            return true;
        }
    }
    false
}

/// Marks `gpu_id` (and any active GSP-RM session for it) as shut down (lock-free, safe in PCI
/// `.shutdown` context). Subsequent boots, GSP RPCs, and HBM sysfs calls refuse immediately.
#[no_mangle]
pub extern "C" fn nv_rs_gsp_mark_shutdown(gpu_id: u32) {
    if gpu_id == 0 {
        SHUTDOWN_ALL.store(true, Ordering::Release);
    } else if gpu_id != u32::MAX {
        for slot in SHUTDOWN_GPUS.iter() {
            let cur = slot.load(Ordering::Acquire);
            if cur == gpu_id {
                break;
            }
            if cur == 0
                && slot
                    .compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                break;
            }
        }
    }
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    for slot in pool.sessions.iter() {
        if slot.is_active() && (gpu_id == 0 || slot.gpu() == gpu_id) {
            slot.shutdown.store(true, Ordering::Release);
        }
    }
    #[cfg(not(nv_rs_edu_guest))]
    crate::ce_pt::quiesce_shutdown_wait(gpu_id);
}

/// Returns `true` if `gpu_id` (or any GPU when `gpu_id == 0`) has an active live GSP-RM RPC session.
pub fn has_active_session(gpu_id: u32) -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).has_active(gpu_id) }
}

/// Returns `true` when `gpu_id`'s active GSP-RM session has turned fatal (`RpcHealth::fatal`:
/// back-to-back RPC timeouts or a corrupt status queue). Teardown work that needs a healthy
/// GPU, such as the unload VRAM scrub, skips such a session.
#[inline(never)]
pub fn session_is_fatal(gpu_id: u32) -> bool {
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.by_gpu(gpu_id)
        .is_some_and(|session| session.is_active() && session.health.fatal)
}

#[cfg(test)]
pub(crate) fn test_deactivate_dummy_session(gpu_id: u32) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for s in pool.sessions.iter_mut() {
        if s.is_active() && s.gpu_id.load(Ordering::Relaxed) == gpu_id {
            s.active.store(false, Ordering::Release);
            s.gpu_id.store(0, Ordering::Relaxed);
            s.pci = ptr::null_mut();
            s.workspace = ptr::null_mut();
            s.irq_ctx = ptr::null_mut();
        }
    }
}

#[cfg(test)]
pub(crate) fn test_activate_dummy_session(gpu_id: u32) {
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    if pool.has_active(gpu_id) {
        return;
    }
    for s in pool.sessions.iter_mut() {
        if !s.is_active() {
            s.pci = ptr::null_mut();
            s.workspace = ptr::null_mut();
            s.gpu_id.store(gpu_id, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
            return;
        }
    }
    panic!("no free dummy GSP session slot");
}

/// Returns `true` if any Turing-Blackwell GPU has an active live GSP-RM RPC session.
pub fn any_active_session() -> bool {
    unsafe { (*ptr::addr_of!(GSP_SESSIONS)).any_active() }
}

/// Reason codes emitted in diag `0x0064` for L2 sysmem evicts (with `caller_tag` semantics, L-4).
pub mod evict_reason {
    /// RM memory/channel `NV_ESC_RM_FREE` (`caller_tag` = RM object handle).
    pub const RM_FREE: u32 = 1;
    /// UVM external-map unmap (`caller_tag` = low 32 bits of backing OS token).
    pub const UVM_UNMAP: u32 = 2;
    /// UVM VA space destroy (`caller_tag` = low 32 bits of backing OS token).
    pub const UVM_DESTROY: u32 = 3;
    /// Duped handle free (`caller_tag` = client handle, duped handle, or `gpu_id` on GPU quiesce).
    pub const DUP_FREE: u32 = 4;
    /// Deferred channel pin final unpin past `RM_FREE` (USERD or error/ECC notifier), once per
    /// GPU per release batch (`gsp_pin_batch_finish`). `caller_tag` = the handle whose free
    /// released the batch: the channel, the TSG or Device that took its channels with it, or
    /// the client at a client free; `gpu_id` at a session-end quiesce.
    pub const DEFERRED_UNPIN: u32 = 5;
    /// Kernel CE scrubber teardown freeing cached lane sysmem on GB202 (`caller_tag` = scrubber
    /// client RM handle).
    pub const CE_SCRUB_FREE: u32 = 6;
}

/// Tri-state outcome for [`flush_gpu_l2_sysmem`] (Low #17): distinguishes a GSP-owned GPU
/// (even when fatal, boot-dead, quiescing, or opted out) from a non-GSP legacy GPU so a dead
/// GSP session never falls back to pre-Turing `LIVE_ENGINES` BAR0 writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspEvictOutcome {
    GspHandled(nv_rs_core::gpu::chip_arch::EvictStatus),
    NotGspGpu,
}

/// Dedicated diag tag for L2 sysmem evict observability (distinct from FSP EMEM error `0x005f`).
///
/// Field layout:
/// - `a`: `(gpu_id << 32) | seq` (or `l2_evict_disabled` count on Disabled lines)
/// - `b`: `(sub_flags << 24) | (arch_path << 16) | (reason << 8) | status_code`
///   - `status_code`: `0=Ok`, `1=Disabled`, `2=Timeout`, `3=HardwareFault`
///   - `arch_path`: `0=pre-arch`, `1=Hopper+`, `2=Turing..Ada`, `3=pre-Turing`
///   - `sub_flags`: bit 0 (`0x01`) = unhealthy skip, bit 1 (`0x02`) = latched degraded skip,
///     bit 2 (`0x04`) = `BOOT_0`/`BOOT_42` still alive so `mark_fatal()` was withheld (L3)
/// - `c`: `(caller_tag << 32) | elapsed_us` (`caller_tag`: per `evict_reason` doc)
/// - `d`: `(l2_evict_ok << 32) | (l2_evict_timeout + l2_evict_badf + l2_evict_skip + l2_evict_latched_skip)`
const DIAG_L2_SYSMEM_EVICT: u32 = 0x0064;
/// Dedicated diag tag for `MC_SERVICE_INTERRUPTS` (`0x2080_1702`) call/drain observability.
const DIAG_MC_SERVICE_INTR: u32 = 0x0065;
/// Consecutive L2 evict timeouts before latching the session evict-degraded (L2).
/// Once latched, clearing `l2_evict_degraded` requires a device rebind or `rmmod`.
const L2_EVICT_TIMEOUT_LATCH_THRESHOLD: u32 = 4;

const EVICT_SUBFLAG_UNHEALTHY_SKIP: u64 = 1 << 24;
const EVICT_SUBFLAG_LATCHED_DEGRADED: u64 = 1 << 25;
const EVICT_SUBFLAG_BOOT_ALIVE_NONFATAL: u64 = 1 << 26;

static L2_QUARANTINED_PAGES_TOTAL: AtomicU64 = AtomicU64::new(0);
static L2_QUARANTINED_EVENTS_TOTAL: AtomicU32 = AtomicU32::new(0);

/// Returns whether the `l2_sysmem_evict` module parameter (`0444`, default on) is enabled.
#[inline]
pub(crate) fn l2_sysmem_evict_enabled() -> bool {
    unsafe { nv_rs_l2_sysmem_evict_enabled() }
}

/// Returns whether `uvm_destroy_tlb_flush` (`0444`, default on) is enabled.
#[inline]
pub(crate) fn uvm_destroy_tlb_flush_enabled() -> bool {
    unsafe { nv_rs_uvm_destroy_tlb_flush_enabled() }
}

#[inline]
fn evict_pack_c(caller_tag: u32, elapsed_ns: u64) -> u64 {
    let elapsed_us = (elapsed_ns / 1_000).min(u64::from(u32::MAX));
    (u64::from(caller_tag) << 32) | elapsed_us
}

#[inline]
fn evict_total_fails(s: &LiveGspSession) -> u32 {
    s.l2_evict_timeout
        .saturating_add(s.l2_evict_badf)
        .saturating_add(s.l2_evict_skip)
        .saturating_add(s.l2_evict_latched_skip)
}

/// Latches `session.l2_evict_degraded` on the `false -> true` transition and emits ONE
/// non-ratelimited error log explaining that clearing requires rebind or `rmmod` (L-1).
#[inline(never)]
fn latch_l2_evict_degraded(
    session: &mut LiveGspSession,
    gpu_id: u32,
    status_code: u32,
    reg: u32,
    last_val: u32,
) {
    if !session.l2_evict_degraded {
        session.l2_evict_degraded = true;
        unsafe {
            nv_rs_gsp_l2_evict_latch_warn(
                session.pci,
                gpu_id,
                status_code,
                reg,
                last_val,
                session.l2_evict_timeout,
                session.l2_evict_badf,
            );
        }
    }
}

/// Records `pages` 4 KiB pages quarantined after an L2 sysmem evict failure on `gpu_id` (L-1).
/// Takes `GspRpcGuard` briefly to update per-session counters and fetch `pci`, then logs.
#[inline(never)]
pub fn record_l2_quarantined_pages(gpu_id: u32, pages: u64) {
    let add_pages = pages.max(1);
    let global_pages = L2_QUARANTINED_PAGES_TOTAL.fetch_add(add_pages, Ordering::Relaxed)
        .saturating_add(add_pages);
    let global_events = L2_QUARANTINED_EVENTS_TOTAL.fetch_add(1, Ordering::Relaxed)
        .saturating_add(1);
    let (pci, total_pages, total_events) = if gpu_id != 0 {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if let Some(session) = pool
            .sessions
            .iter_mut()
            .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
        {
            session.l2_quarantined_pages =
                session.l2_quarantined_pages.saturating_add(add_pages);
            session.l2_quarantined_events = session.l2_quarantined_events.saturating_add(1);
            (
                session.pci,
                session.l2_quarantined_pages,
                session.l2_quarantined_events,
            )
        } else {
            (ptr::null_mut(), global_pages, global_events)
        }
    } else {
        (ptr::null_mut(), global_pages, global_events)
    };
    unsafe {
        nv_rs_gsp_l2_quarantine_log(pci, gpu_id, add_pages, total_pages, total_events, false);
    }
}

/// Returns global quarantined `(pages, events)` counters for host tests.
#[cfg(test)]
pub(crate) fn test_l2_quarantined_totals() -> (u64, u32) {
    (
        L2_QUARANTINED_PAGES_TOTAL.load(Ordering::SeqCst),
        L2_QUARANTINED_EVENTS_TOTAL.load(Ordering::SeqCst),
    )
}

/// Probes `NV_PMC_BOOT_0` (`0x0000_0000`) and `NV_PMC_BOOT_42` (`0x0000_0a00`) against the
/// session's probed `(expected_boot0, expected_boot42)` via [`crate::adapter_start::verify_boot_alive`]
/// so a GPU in reset or returning a mismatched chip ID triggers `mark_fatal()` instead of being
/// treated as alive (L-2).
#[inline(never)]
fn evict_probe_boot_alive(pci: *mut c_void, expected_boot0: u32, expected_boot42: u32) -> bool {
    use nv_rs_core::gpu::chip_arch::is_bad_bar0_val;
    if pci.is_null() {
        return false;
    }
    let mut observed_boot0 = 0u32;
    if unsafe { nv_rs_pci_read32(pci, 0x0000_0000, &mut observed_boot0) } != 0
        || is_bad_bar0_val(observed_boot0)
    {
        return false;
    }
    let mut observed_boot42 = 0u32;
    if expected_boot42 != 0 || expected_boot0 == 0 {
        if unsafe { nv_rs_pci_read32(pci, 0x0000_0a00, &mut observed_boot42) } != 0
            || is_bad_bar0_val(observed_boot42)
        {
            return false;
        }
    }
    crate::adapter_start::verify_boot_alive(
        expected_boot0,
        expected_boot42,
        observed_boot0,
        observed_boot42,
    )
    .is_ok()
}

/// Returns `true` when `gpu_id` is safe for MMIO (non-zero, and if owned by a GSP session,
/// active with non-null PCI, `!fatal`, and `boot_dead == 0`).
pub fn gpu_mmio_healthy(gpu_id: u32) -> bool {
    if gpu_id == 0 || is_gpu_shutdown(gpu_id) {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter()
        .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
    else {
        return true;
    };
    session.is_active()
        && !session.is_shutdown()
        && !session.pci.is_null()
        && !session.health.fatal
        && unsafe { nv_rs_pci_boot_dead_err(session.pci) == 0 }
}

/// Issues stock-faithful sysmembar + L2 dirty flush + sysmem invalidate on a GSP GPU BAR0
/// (`kmemsysCacheOp_GH100` + `kbusSendSysmembarSingle_GH100` on Hopper/Blackwell;
/// `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` + `kmemsysCacheOp_GM200` on
/// Turing/Ampere/Ada). Gated by `l2_sysmem_evict` (`0444`, default `true`).
#[inline(never)]
pub fn flush_gpu_l2_sysmem(
    gpu_id: u32,
    reason: u32,
    caller_tag: u32,
    h_int_client: u32,
    h_int_subdev: u32,
) -> GspEvictOutcome {
    use nv_rs_core::gpu::chip_arch::{
        uflush_l2_sysmem_evict_timed, EvictStatus, L2_SYSMEM_EVICT_TIMEOUT_NS,
    };
    if gpu_id == 0 {
        return GspEvictOutcome::NotGspGpu;
    }
    let (is_hopper_plus, is_turing_plus) = {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let Some(session) = pool
            .sessions
            .iter_mut()
            .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
        else {
            return GspEvictOutcome::NotGspGpu;
        };
        if !unsafe { nv_rs_l2_sysmem_evict_enabled() } {
            session.l2_evict_disabled = session.l2_evict_disabled.saturating_add(1);
            let n = session.l2_evict_disabled;
            if n == 1 || (n & (n - 1)) == 0 || (n % 1024) == 0 {
                let fail_cnt = evict_total_fails(session);
                unsafe {
                    nv_rs_gsp_diag(
                        DIAG_L2_SYSMEM_EVICT,
                        (u64::from(gpu_id) << 32) | u64::from(n),
                        u64::from(EvictStatus::Disabled.code()) | (u64::from(reason & 0xff) << 8),
                        evict_pack_c(caller_tag, 0),
                        (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
                    );
                }
            }
            return GspEvictOutcome::GspHandled(EvictStatus::Disabled);
        }
        if !session.is_active()
            || session.is_shutdown()
            || session.pci.is_null()
            || session.health.fatal
            || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 }
        {
            session.l2_evict_seq = session.l2_evict_seq.wrapping_add(1);
            session.l2_evict_skip = session.l2_evict_skip.saturating_add(1);
            let fail_cnt = evict_total_fails(session);
            let st = EvictStatus::HardwareFault {
                reg: 0,
                last_val: 0,
            };
            unsafe {
                nv_rs_gsp_diag(
                    DIAG_L2_SYSMEM_EVICT,
                    (u64::from(gpu_id) << 32) | u64::from(session.l2_evict_seq),
                    u64::from(st.code())
                        | (u64::from(reason & 0xff) << 8)
                        | EVICT_SUBFLAG_UNHEALTHY_SKIP,
                    evict_pack_c(caller_tag, 0),
                    (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
                );
            }
            return GspEvictOutcome::GspHandled(st);
        }
        let is_hopper = session.family.uses_split_bar1_and_xal_pramin();
        let is_turing = session.family.uses_gsp_rm();
        if session.l2_evict_degraded {
            let arch_path: u64 = if is_hopper {
                1
            } else if is_turing {
                2
            } else {
                3
            };
            session.l2_evict_seq = session.l2_evict_seq.wrapping_add(1);
            session.l2_evict_latched_skip = session.l2_evict_latched_skip.saturating_add(1);
            let fail_cnt = evict_total_fails(session);
            let st = EvictStatus::Timeout {
                reg: 0,
                last_val: 0,
            };
            let pci = session.pci;
            unsafe {
                nv_rs_gsp_l2_evict_warn(pci, gpu_id, st.code(), 0, 0, 0);
                nv_rs_gsp_diag(
                    DIAG_L2_SYSMEM_EVICT,
                    (u64::from(gpu_id) << 32) | u64::from(session.l2_evict_seq),
                    u64::from(st.code())
                        | (u64::from(reason & 0xff) << 8)
                        | (arch_path << 16)
                        | EVICT_SUBFLAG_LATCHED_DEGRADED,
                    evict_pack_c(caller_tag, 0),
                    (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
                );
            }
            return GspEvictOutcome::GspHandled(st);
        }
        (is_hopper, is_turing)
    };

    let arch_path: u64 = if is_hopper_plus {
        1
    } else if is_turing_plus {
        2
    } else {
        3
    };

    // Stock Turing/Ampere/Ada sysmembar (`kbusSendSysmembarSingle_KERNEL`, `kern_bus.c:420-433`):
    // send `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` (`0x2080_0a70`, 0 bytes) outside
    // `GspRpcGuard` so `forward_escape` cannot deadlock.
    let t0_ns = unsafe { nv_rs_clock_ktime_ns() };
    if !is_hopper_plus && is_turing_plus {
        let rpc_st = if h_int_client == 0 || h_int_subdev == 0 {
            nv_rs_core::rmapi::status::INVALID_STATE
        } else {
            let mut ctrl_top = [0u8; 0x20];
            wr_u32_le(&mut ctrl_top, 0x00, h_int_client);
            wr_u32_le(&mut ctrl_top, 0x04, h_int_subdev);
            wr_u32_le(
                &mut ctrl_top,
                0x08,
                nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
            );
            wr_u32_le(&mut ctrl_top, 0x0c, 0);
            wr_u32_le(&mut ctrl_top, 0x18, 0);
            forward_escape(gpu_id, 0x2a, &mut ctrl_top, &mut [])
                .unwrap_or(nv_rs_core::rmapi::status::INVALID_STATE)
        };
        if rpc_st != NvStatus::OK {
            let elapsed_ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(t0_ns);
            let _guard = GspRpcGuard::lock();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let (st, pci) = if let Some(session) = pool
                .sessions
                .iter_mut()
                .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
            {
                let session_unhealthy = !session.is_active()
                    || session.is_shutdown()
                    || session.pci.is_null()
                    || session.health.fatal
                    || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 };
                // Distinguish a fatal/unhealthy session's 0x65 from a true RPC timeout (L4).
                let is_timeout = matches!(rpc_st.0, 0x65 | 0x66) && !session_unhealthy;
                let mut sub_flags = 0u64;
                let st = if is_timeout {
                    session.l2_evict_timeout = session.l2_evict_timeout.saturating_add(1);
                    session.l2_evict_consec_timeout =
                        session.l2_evict_consec_timeout.saturating_add(1);
                    let st = EvictStatus::Timeout {
                        reg: nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                        last_val: rpc_st.0,
                    };
                    if session.l2_evict_consec_timeout >= L2_EVICT_TIMEOUT_LATCH_THRESHOLD {
                        latch_l2_evict_degraded(
                            session,
                            gpu_id,
                            st.code(),
                            nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                            rpc_st.0,
                        );
                        sub_flags |= EVICT_SUBFLAG_LATCHED_DEGRADED;
                    }
                    st
                } else {
                    if session_unhealthy {
                        session.l2_evict_skip = session.l2_evict_skip.saturating_add(1);
                        sub_flags |= EVICT_SUBFLAG_UNHEALTHY_SKIP;
                    } else {
                        session.l2_evict_badf = session.l2_evict_badf.saturating_add(1);
                    }
                    EvictStatus::HardwareFault {
                        reg: nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                        last_val: rpc_st.0,
                    }
                };
                session.l2_evict_seq = session.l2_evict_seq.wrapping_add(1);
                let fail_cnt = evict_total_fails(session);
                unsafe {
                    nv_rs_gsp_diag(
                        DIAG_L2_SYSMEM_EVICT,
                        (u64::from(gpu_id) << 32) | u64::from(session.l2_evict_seq),
                        u64::from(st.code())
                            | (u64::from(reason & 0xff) << 8)
                            | (arch_path << 16)
                            | sub_flags,
                        evict_pack_c(caller_tag, elapsed_ns),
                        (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
                    );
                }
                (st, session.pci)
            } else {
                let st = EvictStatus::HardwareFault {
                    reg: nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                    last_val: rpc_st.0,
                };
                (st, ptr::null_mut())
            };
            unsafe {
                nv_rs_gsp_l2_evict_warn(
                    pci,
                    gpu_id,
                    st.code(),
                    nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                    rpc_st.0,
                    elapsed_ns,
                );
            }
            return GspEvictOutcome::GspHandled(st);
        }
    }

    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter_mut()
        .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
    else {
        return GspEvictOutcome::NotGspGpu;
    };
    if !session.is_active()
        || session.is_shutdown()
        || is_gpu_shutdown(gpu_id)
        || session.pci.is_null()
        || session.health.fatal
        || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 }
    {
        session.l2_evict_seq = session.l2_evict_seq.wrapping_add(1);
        session.l2_evict_skip = session.l2_evict_skip.saturating_add(1);
        let fail_cnt = evict_total_fails(session);
        let elapsed_ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(t0_ns);
        let st = EvictStatus::HardwareFault {
            reg: 0,
            last_val: 0,
        };
        unsafe {
            nv_rs_gsp_diag(
                DIAG_L2_SYSMEM_EVICT,
                (u64::from(gpu_id) << 32) | u64::from(session.l2_evict_seq),
                u64::from(st.code())
                    | (u64::from(reason & 0xff) << 8)
                    | (arch_path << 16)
                    | EVICT_SUBFLAG_UNHEALTHY_SKIP,
                evict_pack_c(caller_tag, elapsed_ns),
                (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
            );
        }
        return GspEvictOutcome::GspHandled(st);
    }

    let pci = session.pci;
    let mut host = GspPciHost {
        pci,
        reg_save_area: [0; 8],
        tu102: session.tu102,
        gb202_chip_id0: session.gb202_chip_id0,
    };
    let st = uflush_l2_sysmem_evict_timed(
        &mut host,
        session.probed_boot42,
        is_hopper_plus,
        is_turing_plus,
        L2_SYSMEM_EVICT_TIMEOUT_NS,
        &mut || unsafe { nv_rs_clock_ktime_ns() },
    );
    let elapsed_ns = unsafe { nv_rs_clock_ktime_ns() }.saturating_sub(t0_ns);
    session.l2_evict_seq = session.l2_evict_seq.wrapping_add(1);
    let mut sub_flags = 0u64;
    match st {
        EvictStatus::Ok | EvictStatus::Disabled => {
            session.l2_evict_ok = session.l2_evict_ok.saturating_add(1);
            session.l2_evict_consec_timeout = 0;
        }
        EvictStatus::Timeout { reg, last_val } => {
            session.l2_evict_timeout = session.l2_evict_timeout.saturating_add(1);
            session.l2_evict_consec_timeout = session.l2_evict_consec_timeout.saturating_add(1);
            if session.l2_evict_consec_timeout >= L2_EVICT_TIMEOUT_LATCH_THRESHOLD {
                latch_l2_evict_degraded(session, gpu_id, st.code(), reg, last_val);
                sub_flags |= EVICT_SUBFLAG_LATCHED_DEGRADED;
            }
            unsafe {
                nv_rs_gsp_l2_evict_warn(pci, gpu_id, st.code(), reg, last_val, elapsed_ns);
            }
        }
        EvictStatus::HardwareFault { reg, last_val } => {
            session.l2_evict_badf = session.l2_evict_badf.saturating_add(1);
            latch_l2_evict_degraded(session, gpu_id, st.code(), reg, last_val);
            // L3 + L-2: check probed (BOOT_0, BOOT_42) chip identity before calling mark_fatal()
            // so a localized PRI fault on the verified live chip quarantines pages and latches
            // evict-degraded without forcing a dirty teardown, while a wrong ID or lost GPU is fatal.
            if evict_probe_boot_alive(pci, session.probed_boot0, session.probed_boot42) {
                sub_flags |= EVICT_SUBFLAG_BOOT_ALIVE_NONFATAL;
            } else {
                session.health.mark_fatal();
            }
            unsafe {
                nv_rs_gsp_l2_evict_warn(pci, gpu_id, st.code(), reg, last_val, elapsed_ns);
            }
        }
    }
    let fail_cnt = evict_total_fails(session);
    unsafe {
        nv_rs_gsp_diag(
            DIAG_L2_SYSMEM_EVICT,
            (u64::from(gpu_id) << 32) | u64::from(session.l2_evict_seq),
            u64::from(st.code())
                | (u64::from(reason & 0xff) << 8)
                | (arch_path << 16)
                | sub_flags,
            evict_pack_c(caller_tag, elapsed_ns),
            (u64::from(session.l2_evict_ok) << 32) | u64::from(fail_cnt),
        );
    }
    GspEvictOutcome::GspHandled(st)
}

/// Records an `MC_SERVICE_INTERRUPTS` (`0x2080_1702`) call on `gpu_id` and optionally drains
/// CPU-owned non-stall interrupt leaves ONLY when `mc_service_nonstall_drain=1` (default off).
#[inline(never)]
pub fn handle_mc_service_interrupts(gpu_id: u32, engines: u32) {
    if gpu_id == 0 {
        return;
    }
    let drain = engines != 0 && unsafe { nv_rs_mc_service_nonstall_drain_enabled() };
    let (calls, drains) = {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if let Some(session) = pool.by_gpu_mut(gpu_id) {
            session.mc_service_calls = session.mc_service_calls.saturating_add(1);
            if drain {
                session.mc_service_drains = session.mc_service_drains.saturating_add(1);
            }
            (session.mc_service_calls, session.mc_service_drains)
        } else {
            (0, 0)
        }
    };
    if calls == 1 || (calls > 0 && ((calls & (calls - 1)) == 0 || (calls % 1024) == 0)) {
        unsafe {
            nv_rs_gsp_diag(
                DIAG_MC_SERVICE_INTR,
                (u64::from(gpu_id) << 32) | u64::from(calls),
                u64::from(drains),
                u64::from(engines),
                u64::from(drain as u32),
            );
        }
    }
    if drain {
        service_nonstall_interrupts(gpu_id);
    }
}

/// Drains pending CPU-owned non-stall interrupt leaves on a live GSP GPU (called by
/// `NV2080_CTRL_CMD_MC_SERVICE_INTERRUPTS` `0x2080_1702`) and wakes matching OS event
/// listeners outside `GspRpcGuard`. Never touches `LEAF_EN` or deferred/GSP vectors so it
/// cannot race the hardirq top half or threaded bottom half.
#[inline(never)]
pub fn service_nonstall_interrupts(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    let mut notifier_mask = 0u64;
    let mut wake_all = false;
    {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
        let Some(session) = pool.by_gpu(gpu_id) else {
            return;
        };
        if !session.is_active()
            || session.is_shutdown()
            || session.pci.is_null()
            || session.health.fatal
            || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 }
        {
            return;
        }
        let (profile, nonstall_masks, ncount, nvectors) = if !session.irq_ctx.is_null() {
            let ctx = unsafe { &*session.irq_ctx };
            if ctx.quiescing.load(Ordering::Acquire) {
                return;
            }
            (
                ctx.profile,
                &ctx.nonstall_leaf_masks,
                (ctx.notification_count as usize).min(ga100_intr::MAX_NOTIFICATION_VECTORS),
                &ctx.notification_vectors,
            )
        } else if !session.workspace.is_null() {
            let ws = unsafe { &*session.workspace };
            if !ws.intr_table_valid {
                return;
            }
            (
                ga100_intr::IntrTreeProfile::for_arch(session.family),
                &ws.intr_table.nonstall_leaf_masks,
                (ws.intr_table.notification_count as usize)
                    .min(ga100_intr::MAX_NOTIFICATION_VECTORS),
                &ws.intr_table.notification_vectors,
            )
        } else {
            return;
        };
        struct SafePciIntrIo(*mut c_void);
        impl ga100_intr::RegisterIo for SafePciIntrIo {
            fn read32(&mut self, offset: u32) -> Result<u32, ga100_intr::IntrError> {
                let mut val = 0u32;
                let rc = unsafe { nv_rs_pci_read32(self.0, u64::from(offset), &mut val) };
                if rc == 0 {
                    Ok(val)
                } else {
                    Err(ga100_intr::IntrError::IoFailed(rc))
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), ga100_intr::IntrError> {
                let rc = unsafe { nv_rs_pci_write32(self.0, u64::from(offset), value) };
                if rc == 0 {
                    Ok(())
                } else {
                    Err(ga100_intr::IntrError::IoFailed(rc))
                }
            }
        }
        let mut host = SafePciIntrIo(session.pci);
        if !ga100_intr::gpu_responds(&mut host) {
            return;
        }
        let Ok(acked) =
            ga100_intr::service_nonstall_leaves_for_profile(&mut host, profile, nonstall_masks)
        else {
            return;
        };
        let mut l = 0usize;
        while l < profile.leaf_count {
            let mut mask = acked[l];
            while mask != 0 {
                let bit = mask.trailing_zeros();
                mask &= mask - 1;
                let vec = (l as u32) * 32 + bit;
                let mut matched_any = false;
                let mut i = 0usize;
                while i < ncount {
                    if u32::from(nvectors[i].vector) == vec {
                        matched_any = true;
                        match ga100_intr::notifier_index_for_mc_engine(nvectors[i].engine_idx) {
                            Some(idx) if idx < 64 => notifier_mask |= 1u64 << idx,
                            _ => wake_all = true,
                        }
                    }
                    i += 1;
                }
                if !matched_any {
                    wake_all = true;
                }
            }
            l += 1;
        }
    }
    if wake_all {
        crate::rmapi_node::notify_nonstall_engine(gpu_id, None);
    } else {
        while notifier_mask != 0 {
            let idx = notifier_mask.trailing_zeros();
            notifier_mask &= notifier_mask - 1;
            crate::rmapi_node::notify_nonstall_engine(gpu_id, Some(idx));
        }
    }
}

/// Returns the active GA100 session's reconciled usable FB bytes (preferring extended/late-PMA
/// geometry, then `GET_GSP_STATIC_INFO.fb_length`, then boot LMR decode; never `bar1_size`).
#[inline(never)]
pub fn session_usable_fb_bytes(gpu_id: u32) -> Option<u64> {
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &*session.workspace };
    if ws.ga100_ext_fb_plan.effective_usable_fb_bytes != 0 {
        return Some(ws.ga100_ext_fb_plan.effective_usable_fb_bytes);
    }
    if ws.static_info_valid && ws.static_info_580.fb_length != 0 {
        return Some(ws.static_info_580.fb_length);
    }
    ws.ga100_boot_geom.map(|g| g.usable_fb_bytes)
}

/// C-compatible per-GPU HBM auto-backoff status mirroring `struct nv_rs_hbm_backoff_status`.
#[repr(C)]
pub struct RawHbmBackoffStatus {
    pub enabled: u32,
    pub locked_out: u32,
    pub requested_ndiv: u32,
    pub active_ndiv: u32,
    pub active_mhz: u32,
    pub floor_ndiv: u32,
    pub attempts: u32,
    pub successes: u32,
    pub failures: u32,
    pub faults: u32,
    pub last_xid: u32,
}

/// Lock-free atomic snapshot of one GA100 GPU's HBM controller and auto-backoff counters.
/// Readers (`hbm_ndiv_show`, `hbm_backoff_show`) never take `GspRpcGuard` or per-GPU mutexes.
struct AtomicHbmSnapshot {
    gpu_id: AtomicU32,
    valid: AtomicBool,
    locked_out: AtomicBool,
    requested_ndiv: AtomicU32,
    active_ndiv: AtomicU32,
    active_mhz: AtomicU32,
    floor_ndiv: AtomicU32,
    attempts: AtomicU32,
    successes: AtomicU32,
    failures: AtomicU32,
    last_xid: AtomicU32,
}

impl AtomicHbmSnapshot {
    const fn empty() -> Self {
        Self {
            gpu_id: AtomicU32::new(0),
            valid: AtomicBool::new(false),
            locked_out: AtomicBool::new(false),
            requested_ndiv: AtomicU32::new(0),
            active_ndiv: AtomicU32::new(0),
            active_mhz: AtomicU32::new(0),
            floor_ndiv: AtomicU32::new(0),
            attempts: AtomicU32::new(0),
            successes: AtomicU32::new(0),
            failures: AtomicU32::new(0),
            last_xid: AtomicU32::new(0),
        }
    }
}

static HBM_BACKOFF_SNAPSHOTS: [AtomicHbmSnapshot; MAX_GSP_SESSIONS] =
    [const { AtomicHbmSnapshot::empty() }; MAX_GSP_SESSIONS];

fn publish_hbm_snapshot(
    gpu_id: u32,
    ctrl: &nv_rs_core::gpu::ga100_platform::Ga100HbmRuntimeController,
    backoff: Option<&nv_rs_core::gpu::hbm_clock::Ga100HbmAutoBackoff>,
) {
    if gpu_id == 0 {
        return;
    }
    let mut target_idx = None;
    for (i, slot) in HBM_BACKOFF_SNAPSHOTS.iter().enumerate() {
        if slot.gpu_id.load(Ordering::Relaxed) == gpu_id {
            target_idx = Some(i);
            break;
        }
        if target_idx.is_none() && !slot.valid.load(Ordering::Relaxed) {
            target_idx = Some(i);
        }
    }
    let Some(idx) = target_idx else {
        return;
    };
    let slot = &HBM_BACKOFF_SNAPSHOTS[idx];
    slot.gpu_id.store(gpu_id, Ordering::Relaxed);
    slot.active_ndiv.store(u32::from(ctrl.current_ndiv()), Ordering::Relaxed);
    slot.active_mhz.store(ctrl.current_mhz(), Ordering::Relaxed);
    slot.floor_ndiv.store(u32::from(ctrl.backoff_floor_ndiv()), Ordering::Relaxed);
    if let Some(bk) = backoff {
        slot.locked_out.store(bk.locked_out, Ordering::Relaxed);
        slot.requested_ndiv.store(u32::from(bk.requested_ndiv), Ordering::Relaxed);
        slot.attempts.store(bk.attempts, Ordering::Relaxed);
        slot.successes.store(bk.successes, Ordering::Relaxed);
        slot.failures.store(bk.failures, Ordering::Relaxed);
        slot.last_xid.store(bk.last_xid, Ordering::Relaxed);
    } else {
        slot.locked_out.store(false, Ordering::Relaxed);
        slot.requested_ndiv.store(0, Ordering::Relaxed);
        slot.attempts.store(0, Ordering::Relaxed);
        slot.successes.store(0, Ordering::Relaxed);
        slot.failures.store(0, Ordering::Relaxed);
        slot.last_xid.store(0, Ordering::Relaxed);
    }
    slot.valid.store(true, Ordering::Release);
}

fn has_hbm_snapshot(gpu_id: u32) -> bool {
    if gpu_id == 0 {
        return false;
    }
    for slot in HBM_BACKOFF_SNAPSHOTS.iter() {
        if slot.valid.load(Ordering::Acquire) && slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            return true;
        }
    }
    false
}

fn clear_hbm_snapshot(gpu_id: u32) {
    if gpu_id == 0 {
        return;
    }
    for slot in HBM_BACKOFF_SNAPSHOTS.iter() {
        if slot.gpu_id.load(Ordering::Relaxed) == gpu_id {
            slot.valid.store(false, Ordering::Release);
            slot.gpu_id.store(0, Ordering::Release);
        }
    }
}

/// Host tests: gives `gpu_id` an HBM backoff snapshot, as `publish_hbm_snapshot` does once
/// the GPU's HBM controller is up (so a memory-integrity RC record may schedule a backoff), or
/// takes it away.
#[cfg(test)]
pub(crate) fn test_set_hbm_snapshot(gpu_id: u32, on: bool) {
    clear_hbm_snapshot(gpu_id);
    if on {
        let slot = HBM_BACKOFF_SNAPSHOTS
            .iter()
            .find(|s| !s.valid.load(Ordering::Acquire))
            .expect("a free HBM snapshot slot");
        slot.gpu_id.store(gpu_id, Ordering::Relaxed);
        slot.valid.store(true, Ordering::Release);
    }
}

fn session_is_shutdown_lockfree(gpu_id: u32) -> bool {
    if is_gpu_shutdown(gpu_id) {
        return true;
    }
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    for slot in pool.sessions.iter() {
        if slot.is_active() && slot.gpu() == gpu_id {
            return slot.is_shutdown();
        }
    }
    false
}

/// Applies `requested_ndiv` (`0` = restore SKU stock/boot, `36..=57` = tune MCLK) across all
/// active GA100 GSP sessions. BAR0 PLL programming runs per GPU under its per-GPU HBM lock,
/// completely OUTSIDE `GspRpcGuard`.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga100_hbm_apply_all(requested_ndiv: u32) -> i32 {
    if let Err(err) = nv_rs_core::gpu::ga100_platform::Ga100HbmPllPlan::validate_ndiv_with_ceiling(
        requested_ndiv,
        crate::ga100_platform_hooks::nv_rs_ga100_hbm_ddll(),
        true,
        nv_rs_core::gpu::ga100_platform::GA100_HBM2E_NDIV_MAX,
    ) {
        return err.to_errno();
    }
    let mut gpu_ids = [0u32; MAX_GSP_SESSIONS];
    let mut prev_ndivs = [0u32; MAX_GSP_SESSIONS];
    let mut count = 0usize;
    let mut precheck_err = 0i32;
    {
        let _guard = GspRpcGuard::lock();
        let pool = &*ptr::addr_of!(GSP_SESSIONS);
        for s in pool.sessions.iter() {
            if s.is_active() && !s.is_shutdown() && !s.pci.is_null() && !s.workspace.is_null() {
                let ws = &*s.workspace;
                if let Some(ctrl) = ws.ga100_hbm_ctrl {
                    if let Err(err) = nv_rs_core::gpu::ga100_platform::Ga100HbmPllPlan::validate_ndiv_with_ceiling(
                        requested_ndiv,
                        ctrl.ddll_enabled,
                        ctrl.ecc_enabled,
                        ctrl.max_ddll_ndiv(),
                    ) {
                        if precheck_err == 0 {
                            precheck_err = err.to_errno();
                        }
                    }
                    if count < MAX_GSP_SESSIONS {
                        gpu_ids[count] = s.gpu();
                        prev_ndivs[count] = u32::from(ctrl.current_ndiv());
                        count += 1;
                    }
                }
            }
        }
    }
    if count == 0 {
        return nv_rs_core::gpu::ga100_platform::ENODEV;
    }
    // Validate every participating GPU before programming any hardware so a rejected global
    // target (e.g. one GPU with ECC off) never leaves another GPU partially updated.
    if precheck_err != 0 {
        return precheck_err;
    }
    let enodev = nv_rs_core::gpu::ga100_platform::ENODEV;
    let mut applied = [false; MAX_GSP_SESSIONS];
    let mut applied_count = 0usize;
    let mut hard_err = 0i32;
    let mut i = 0usize;
    while i < count {
        let rc = nv_rs_ga100_hbm_apply_gpu(gpu_ids[i], requested_ndiv);
        if rc == 0 {
            applied[i] = true;
            applied_count += 1;
        } else if rc != enodev && hard_err == 0 {
            hard_err = rc;
            break;
        }
        i += 1;
    }
    if hard_err != 0 {
        // Roll back any earlier GPUs updated before the failing GPU.
        let mut j = 0usize;
        while j < i {
            if applied[j] {
                let _ = nv_rs_ga100_hbm_apply_gpu(gpu_ids[j], prev_ndivs[j]);
            }
            j += 1;
        }
        return hard_err;
    }
    if applied_count == 0 {
        return enodev;
    }
    0
}

/// Applies `requested_ndiv` (`0` = restore SKU stock/boot, `36..=57` = tune MCLK) to one GA100 GPU.
/// Lock order: per-GPU HBM slot mutex -> brief `GspRpcGuard` snapshot/commit; BAR0 PLL
/// programming runs OUTSIDE `GspRpcGuard` with a retained PCI lease. Fatal sessions are skipped
/// and locked out; clearing a prior lockout requires live COEFF verification across all channels.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga100_hbm_apply_gpu(gpu_id: u32, requested_ndiv: u32) -> i32 {
    if let Err(err) = nv_rs_core::gpu::ga100_platform::Ga100HbmPllPlan::validate_ndiv_with_ceiling(
        requested_ndiv,
        crate::ga100_platform_hooks::nv_rs_ga100_hbm_ddll(),
        true,
        nv_rs_core::gpu::ga100_platform::GA100_HBM2E_NDIV_MAX,
    ) {
        return err.to_errno();
    }
    let hbm_slot = nv_rs_hbm_slot_lock(gpu_id);
    if hbm_slot < 0 {
        return nv_rs_core::gpu::ga100_platform::ENODEV;
    }
    let snapshot = {
        let _guard = GspRpcGuard::lock();
        let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
        if let Some(s) = pool.by_gpu_mut(gpu_id) {
            if !s.is_shutdown() && !s.pci.is_null() && !s.workspace.is_null() {
                let ws = &mut *s.workspace;
                if s.health.fatal {
                    if let (Some(ctrl), Some(bk)) = (ws.ga100_hbm_ctrl.as_ref(), ws.ga100_hbm_backoff.as_mut()) {
                        bk.locked_out = true;
                        publish_hbm_snapshot(gpu_id, ctrl, Some(bk));
                    }
                    None
                } else if let Some(ctrl) = ws.ga100_hbm_ctrl {
                    let was_locked_out = ws.ga100_hbm_backoff.as_ref().is_some_and(|bk| bk.locked_out);
                    if nv_rs_pci_get(s.pci) {
                        Some((s.pci, s.generation(), ctrl, was_locked_out))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };
    let Some((pci, generation, mut ctrl_copy, was_locked_out)) = snapshot else {
        nv_rs_hbm_slot_unlock(hbm_slot);
        return nv_rs_core::gpu::ga100_platform::ENODEV;
    };

    let apply_res = if nv_rs_pci_is_removed(pci) || session_is_shutdown_lockfree(gpu_id) {
        Err((nv_rs_core::gpu::ga100_platform::ENODEV, false))
    } else {
        crate::ga100_platform_hooks::apply_ga100_hbm_on_session(
            pci,
            &mut ctrl_copy,
            requested_ndiv,
            was_locked_out,
        )
    };
    let cur_epoch = crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id);
    {
        let _guard = GspRpcGuard::lock();
        let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
        if let Some(s) = pool.by_gpu_mut(gpu_id) {
            if s.is_active()
                && !s.is_shutdown()
                && !s.health.fatal
                && s.generation() == generation
                && !s.workspace.is_null()
            {
                let ws = &mut *s.workspace;
                match apply_res {
                    Ok(_) => {
                        ws.ga100_hbm_ctrl = Some(ctrl_copy);
                        if let Some(bk) = ws.ga100_hbm_backoff.as_mut() {
                            bk.record_manual_apply(
                                requested_ndiv.min(255) as u8,
                                ctrl_copy.current_ndiv(),
                                cur_epoch,
                            );
                        }
                        publish_hbm_snapshot(gpu_id, &ctrl_copy, ws.ga100_hbm_backoff.as_ref());
                    }
                    Err((_, wrote_hw)) => {
                        if wrote_hw {
                            ws.ga100_hbm_ctrl = Some(ctrl_copy);
                            if let Some(bk) = ws.ga100_hbm_backoff.as_mut() {
                                bk.sync_active_after_manual_error(ctrl_copy.current_ndiv());
                            }
                            publish_hbm_snapshot(gpu_id, &ctrl_copy, ws.ga100_hbm_backoff.as_ref());
                        }
                    }
                }
            }
        }
    }
    nv_rs_pci_put(pci);
    nv_rs_hbm_slot_unlock(hbm_slot);
    match apply_res {
        Ok(_) => 0,
        Err((errno, _)) => errno,
    }
}

/// Workqueue entrypoint (`nvidia_rs_hbm`, process context) executing at most one opt-in
/// automatic GA100 HBM backoff step for `gpu_id` completely OUTSIDE IRQ context and OUTSIDE
/// `GspRpcGuard`. Fatal or shut-down sessions are skipped and locked out without MMIO.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga100_hbm_backoff_worker(gpu_id: u32) {
    if gpu_id == 0 || !crate::ga100_platform_hooks::nv_rs_hbm_auto_backoff() {
        return;
    }
    let hbm_slot = nv_rs_hbm_slot_lock(gpu_id);
    if hbm_slot < 0 {
        return;
    }
    let cur_epoch = crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id);
    let trigger_xid = crate::rmapi_node::gpu_hbm_fault_last_xid(gpu_id);
    let now_ns = nv_rs_clock_ktime_ns();

    let work_item = {
        let _guard = GspRpcGuard::lock();
        let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
        if let Some(s) = pool.by_gpu_mut(gpu_id) {
            if s.is_active() && !s.is_shutdown() && !s.pci.is_null() && !s.workspace.is_null() {
                let ws = &mut *s.workspace;
                if let (Some(ctrl), Some(bk)) = (ws.ga100_hbm_ctrl, ws.ga100_hbm_backoff.as_mut()) {
                    if s.health.fatal {
                        bk.locked_out = true;
                        publish_hbm_snapshot(gpu_id, &ctrl, Some(bk));
                        None
                    } else {
                        let mut preview = *bk;
                        if preview.plan_backoff(true, cur_epoch, now_ns).is_some() {
                            if nv_rs_pci_get(s.pci) {
                                Some((s.pci, s.generation(), ctrl, *bk))
                            } else {
                                None
                            }
                        } else {
                            *bk = preview;
                            publish_hbm_snapshot(gpu_id, &ctrl, Some(bk));
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };

    let Some((pci, generation, mut ctrl_copy, mut backoff_copy)) = work_item else {
        nv_rs_hbm_slot_unlock(hbm_slot);
        return;
    };

    if !nv_rs_pci_is_removed(pci)
        && !session_is_shutdown_lockfree(gpu_id)
        && crate::ga100_platform_hooks::nv_rs_hbm_auto_backoff()
    {
        let _ = crate::ga100_platform_hooks::run_ga100_hbm_backoff_step(
            gpu_id,
            pci,
            &mut ctrl_copy,
            &mut backoff_copy,
            true,
            cur_epoch,
            trigger_xid,
            now_ns,
        );
        let _guard = GspRpcGuard::lock();
        let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
        if let Some(s) = pool.by_gpu_mut(gpu_id) {
            if s.is_active() && !s.is_shutdown() && s.generation() == generation && !s.workspace.is_null() {
                let ws = &mut *s.workspace;
                ws.ga100_hbm_ctrl = Some(ctrl_copy);
                ws.ga100_hbm_backoff = Some(backoff_copy);
                publish_hbm_snapshot(gpu_id, &ctrl_copy, ws.ga100_hbm_backoff.as_ref());
            }
        }
    }

    nv_rs_pci_put(pci);
    nv_rs_hbm_slot_unlock(hbm_slot);
}

/// Lock-free read of the current GA100 HBM2 MCLK PLL `(ndiv, mhz)` for one active GA100 GPU.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga100_hbm_read_gpu(
    gpu_id: u32,
    out_ndiv: *mut u32,
    out_mhz: *mut u32,
) -> i32 {
    if out_ndiv.is_null() || out_mhz.is_null() {
        return nv_rs_core::gpu::ga100_platform::EINVAL;
    }
    if gpu_id == 0 || session_is_shutdown_lockfree(gpu_id) {
        return nv_rs_core::gpu::ga100_platform::ENODEV;
    }
    for slot in HBM_BACKOFF_SNAPSHOTS.iter() {
        if slot.valid.load(Ordering::Acquire) && slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            ptr::write(out_ndiv, slot.active_ndiv.load(Ordering::Relaxed));
            ptr::write(out_mhz, slot.active_mhz.load(Ordering::Relaxed));
            return 0;
        }
    }
    nv_rs_core::gpu::ga100_platform::ENODEV
}

/// Lock-free read of per-GPU GA100 HBM auto-backoff status for root-only `hbm_backoff` sysfs.
/// Never acquires `GspRpcGuard` or per-GPU HBM mutexes.
#[no_mangle]
#[inline(never)]
pub unsafe extern "C" fn nv_rs_ga100_hbm_backoff_status(
    gpu_id: u32,
    out: *mut RawHbmBackoffStatus,
) -> i32 {
    if out.is_null() {
        return nv_rs_core::gpu::ga100_platform::EINVAL;
    }
    if gpu_id == 0 || session_is_shutdown_lockfree(gpu_id) {
        return nv_rs_core::gpu::ga100_platform::ENODEV;
    }
    for slot in HBM_BACKOFF_SNAPSHOTS.iter() {
        if slot.valid.load(Ordering::Acquire) && slot.gpu_id.load(Ordering::Acquire) == gpu_id {
            let fault_xid = crate::rmapi_node::gpu_hbm_fault_last_xid(gpu_id);
            let snap_xid = slot.last_xid.load(Ordering::Relaxed);
            ptr::write(
                out,
                RawHbmBackoffStatus {
                    enabled: if crate::ga100_platform_hooks::nv_rs_hbm_auto_backoff() { 1 } else { 0 },
                    locked_out: if slot.locked_out.load(Ordering::Relaxed) { 1 } else { 0 },
                    requested_ndiv: slot.requested_ndiv.load(Ordering::Relaxed),
                    active_ndiv: slot.active_ndiv.load(Ordering::Relaxed),
                    active_mhz: slot.active_mhz.load(Ordering::Relaxed),
                    floor_ndiv: slot.floor_ndiv.load(Ordering::Relaxed),
                    attempts: slot.attempts.load(Ordering::Relaxed),
                    successes: slot.successes.load(Ordering::Relaxed),
                    failures: slot.failures.load(Ordering::Relaxed),
                    faults: crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id),
                    last_xid: if fault_xid != 0 { fault_xid } else { snap_xid },
                },
            );
            return 0;
        }
    }
    nv_rs_core::gpu::ga100_platform::ENODEV
}

/// Populates `out` with the cached 580.178.04 `GspStaticConfigInfo` summary for `gpu_id`
/// (or the first active GPU when `gpu_id == 0`), returning `true` if `GET_GSP_STATIC_INFO`
/// succeeded during boot.
#[allow(dead_code)]
#[inline(never)]
pub fn session_static_info_580(gpu_id: u32, out: &mut GspStaticConfigSummary580) -> bool {
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return false;
    };
    if !session.is_active() || session.workspace.is_null() {
        return false;
    }
    let ws = unsafe { &*session.workspace };
    if !ws.static_info_valid {
        return false;
    }
    ws.static_info_580.fill_summary(out);
    true
}

/// Host tests: a GPU whose static BAR1 counts as committed without a session workspace
/// (0: none), so `NV_ESC_RM_MAP_MEMORY` can be driven to its BAR1 mapping.
#[cfg(test)]
static TEST_STATIC_BAR1_GPU: AtomicU32 = AtomicU32::new(0);

#[cfg(test)]
pub(crate) fn test_set_static_bar1_gpu(gpu_id: u32) {
    TEST_STATIC_BAR1_GPU.store(gpu_id, Ordering::SeqCst);
}

/// Returns `true` when Static BAR1 1:1 VRAM mappings were committed for `gpu_id`.
#[inline(never)]
pub fn has_static_bar1(gpu_id: u32) -> bool {
    #[cfg(test)]
    if gpu_id != 0 && TEST_STATIC_BAR1_GPU.load(Ordering::SeqCst) == gpu_id {
        return true;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return false;
    };
    if !session.is_active() {
        return false;
    }
    #[cfg(test)]
    if session.workspace.is_null() {
        return session.test_bar1_p2p.0 != 0;
    }
    if session.workspace.is_null() {
        return false;
    }
    unsafe { (*session.workspace).static_bar1_ready }
}

/// Returns `(bar1_phys, bar1_bytes, usable_fb_base, bar1_reachable_fb_end, family)` when `gpu_id`
/// has an active GSP session with 1:1 physical Static BAR1 ready and a valid WPR2-bounded usable
/// FB region from `GET_GSP_STATIC_INFO`. On `>BAR1` cards (e.g. 80 GiB CMP 170HX with 64 GiB BAR1),
/// clamps `bar1_reachable_fb_end = usable_fb_end.min(bar1_bytes)`. Fails closed (`None`) if static
/// info has no usable non-reserved/non-protected region (never guesses WPR2 size).
#[inline(never)]
pub fn bar1_p2p_info(gpu_id: u32) -> Option<(u64, u64, u64, u64, ArchFamily)> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if !session.is_active() || session.is_shutdown() {
        return None;
    }
    // U4: GA100 MMU V2 peer/sysmem PFN physical reach is 47 bits (128 TiB);
    // Hopper/Blackwell MMU V3 supports full 52-bit peer BAR1 GPAs.
    let pa_limit: u64 =
        if session.family.mmu_format() == nv_rs_core::gpu::chip_arch::MmuFormat::Ver3 {
            1u64 << 52
        } else {
            1u64 << 47
        };
    if session.workspace.is_null() {
        #[cfg(test)]
        {
            let (phys, bytes, usable_base, usable_end) = session.test_bar1_p2p;
            if phys == 0 || phys >= pa_limit || bytes == 0 {
                return None;
            }
            let reachable_end = usable_end.min(bytes).min(pa_limit - phys);
            if reachable_end > usable_base {
                return Some((phys, bytes, usable_base, reachable_end, session.family));
            }
        }
        return None;
    }
    let ws = unsafe { &*session.workspace };
    if !ws.static_bar1_ready
        || !ws.bar1_physical
        || ws.bar1_phys == 0
        || ws.bar1_phys >= pa_limit
        || ws.bar1_bytes == 0
    {
        return None;
    }
    if !ws.static_info_valid {
        return None;
    }
    let (usable_fb_base, usable_limit) = ws.static_info_580.largest_usable_fb_region()?;
    if usable_limit < usable_fb_base {
        return None;
    }
    let usable_fb_end = usable_limit.checked_add(1)?;
    let reachable_end = usable_fb_end
        .min(ws.bar1_bytes)
        .min(pa_limit - ws.bar1_phys);
    if reachable_end <= usable_fb_base {
        return None;
    }
    Some((
        ws.bar1_phys,
        ws.bar1_bytes,
        usable_fb_base,
        reachable_end,
        session.family,
    ))
}

#[cfg(test)]
pub(crate) unsafe fn test_install_bar1_p2p_session(
    slot: usize,
    gpu_id: u32,
    family: ArchFamily,
    bar1_phys: u64,
    bar1_bytes: u64,
    usable_fb_end: u64,
) {
    test_install_bar1_p2p_session_range(slot, gpu_id, family, bar1_phys, bar1_bytes, 0, usable_fb_end);
}

#[cfg(test)]
pub(crate) unsafe fn test_install_bar1_p2p_session_range(
    slot: usize,
    gpu_id: u32,
    family: ArchFamily,
    bar1_phys: u64,
    bar1_bytes: u64,
    usable_fb_base: u64,
    usable_fb_end: u64,
) {
    let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
    let s = &mut pool.sessions[slot];
    s.gpu_id.store(gpu_id, Ordering::Relaxed);
    s.family = family;
    s.workspace = ptr::null_mut();
    s.test_bar1_p2p = (bar1_phys, bar1_bytes, usable_fb_base, usable_fb_end);
    s.shutdown.store(false, Ordering::Release);
    s.generation.store(if gpu_id != 0 { 1 } else { 0 }, Ordering::Release);
    s.active.store(gpu_id != 0, Ordering::Release);
}

/// Returns the non-zero session generation of `gpu_id` while BAR1 is active in ReBAR direct
/// physical mode (BAR1 offset X == FB byte X, `kern_bus_tu102.c:276`). Returns `None` for
/// virtual static-PTE BAR1 or once teardown has restored the saved `BAR1_BLOCK`.
#[inline(never)]
pub fn physical_bar1_session(gpu_id: u32) -> Option<u64> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if !session.is_active() || session.workspace.is_null() {
        return None;
    }
    let ws = unsafe { &*session.workspace };
    let generation = session.generation();
    (ws.static_bar1_ready && ws.bar1_physical && generation != 0).then_some(generation)
}

/// Returns `(session generation, physical)` while `gpu_id` has a Static BAR1 1:1 window, in
/// either mode: ReBAR direct physical mode, or the virtual identity page table
/// (`setup_580_static_bar1`: 2 MiB PTEs map BAR1 offset X to FB byte X for X below the FB
/// size). In both, FB offset X is reachable at BAR1 offset X while X lies inside the BAR1
/// aperture, which the virtual mode makes smaller than FB. `None` without a static window or
/// once teardown has begun restoring it.
#[inline(never)]
pub fn static_bar1_session(gpu_id: u32) -> Option<(u64, bool)> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    let generation = session.generation();
    if !session.is_active() || session.workspace.is_null() || generation == 0 {
        return None;
    }
    let ws = unsafe { &*session.workspace };
    ws.static_bar1_ready
        .then_some((generation, ws.bar1_physical))
}

/// Whether the GPU of `gpu_id`'s live session still answers MMIO (`NV_PMC_BOOT_0` reads
/// something other than all-ones; stock `gpuSanityCheckRegisterAccess`). `false` without a
/// live session. Work that would otherwise write a lost device for seconds (the unload VRAM
/// scrub) checks this first.
#[inline(never)]
pub fn gpu_responds(gpu_id: u32) -> bool {
    const NV_PMC_BOOT_0: u64 = 0x0000_0000;
    if gpu_id == 0 {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return false;
    };
    if !session.is_active() || session.pci.is_null() {
        return false;
    }
    let mut boot0 = 0u32;
    let rc = unsafe { nv_rs_pci_read32(session.pci, NV_PMC_BOOT_0, &mut boot0) };
    rc == 0 && boot0 != u32::MAX
}

/// Writes every dirty GPU L2 line back to FB and completes an FB flush, so CPU writes that went
/// through BAR1 (the unload VRAM scrub) are in FB before GSP-RM unloads and the GPU is reset.
/// Turing, Ampere and Ada write `NV_UFLUSH_L2_FLUSH_DIRTY` then `NV_UFLUSH_FB_FLUSH` (GM200
/// `dev_flush.h`, the sequence `setup_580_static_bar1` uses; stock `kmemsysCacheOp_GM200` /
/// `kbusFlush`). Hopper and Blackwell have no `NV_UFLUSH` registers (stock binds
/// `kmemsysCacheOp_GH100` and, on GB20x, `kbusSendSysmembarSingle_GH100`): there each operation
/// is a read-triggered `NV_XAL_EP_UFLUSH` token, polled for at most
/// `L2_SYSMEM_EVICT_TIMEOUT_NS`. The `NV_XAL_EP_UFLUSH_FB_FLUSH` sysmembar comes first, as
/// stock `kmemsysCacheOp_GH100` sends it before any L2 operation (BAR1 writes still on their
/// way reach L2 before it is written back), then the same two operations as above,
/// `NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY` and `NV_XAL_EP_UFLUSH_FB_FLUSH` (`uflush_l2_and_fb` with
/// split registers).
///
/// Returns `true` when every operation completed in time. `false`:
/// - without a live session, for a fatal one, or once the device was retired (`boot_dead`):
///   the guard of the other direct BAR0 work (`flush_gpu_l2_sysmem`, `gpu_mmio_healthy`);
/// - once PCI `.shutdown` reached the GPU (bus mastering goes off there: nothing touches it
///   after, as in stock `nv_pci_shutdown`). The mark takes no lock, so it is checked again
///   before each operation: one that lands while an operation polls stops the next;
/// - when an operation did not drain in time (the next one still runs);
/// - at the first all-ones or PRI-error readback (`is_bad_bar0_val`), which ends it. On the
///   `NV_XAL_EP` path a `0xbad*` `_COMPLETED` value near the start token is a legal `BUSY`
///   token once `NV_PMC_BOOT_42` still reads `probed_boot42` (`xal_ep_uflush_one_timed`).
#[inline(never)]
pub fn flush_l2_dirty_and_fb(gpu_id: u32) -> bool {
    use nv_rs_core::gpu::chip_arch::{
        is_bad_bar0_val, xal_ep_uflush_one_timed, EvictStatus, L2_SYSMEM_EVICT_TIMEOUT_NS,
        NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
        NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
    };
    const NV_UFLUSH_FB_FLUSH: u64 = 0x0007_0000;
    const NV_UFLUSH_L2_FLUSH_DIRTY: u64 = 0x0007_0010;
    // PENDING (bit 0) and OUTSTANDING (bit 1) of both registers (dev_flush.h).
    const BUSY: u32 = 0x3;
    const POLLS: u32 = 10_000;
    // (trigger, completed) of each XAL_EP operation: sysmembar, L2 write-back, FB flush.
    const XAL_EP_OPS: [(u32, u32); 3] = [
        (NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED),
        (NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED),
        (NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED),
    ];
    if gpu_id == 0 {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return false;
    };
    let shut_down = || session.is_shutdown() || is_gpu_shutdown(gpu_id);
    if !session.is_active()
        || shut_down()
        || session.pci.is_null()
        || session.health.fatal
        || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 }
    {
        return false;
    }
    let pci = session.pci;
    let mut drained = 0u32;
    if session.family.uses_split_bar1_and_xal_pramin() {
        let mut host = GspPciHost {
            pci,
            reg_save_area: [0; 8],
            tu102: session.tu102,
            gb202_chip_id0: session.gb202_chip_id0,
        };
        let mut now_ns = || unsafe { nv_rs_clock_ktime_ns() };
        for (reg, completed) in XAL_EP_OPS {
            if shut_down() {
                return false;
            }
            let st = xal_ep_uflush_one_timed(
                &mut host,
                session.probed_boot42,
                reg,
                completed,
                L2_SYSMEM_EVICT_TIMEOUT_NS,
                &mut now_ns,
            );
            match st {
                EvictStatus::Ok => drained += 1,
                EvictStatus::HardwareFault { .. } => return false,
                _ => {}
            }
        }
        return drained == XAL_EP_OPS.len() as u32;
    }
    for reg in [NV_UFLUSH_L2_FLUSH_DIRTY, NV_UFLUSH_FB_FLUSH] {
        if shut_down() {
            return false;
        }
        if unsafe { nv_rs_pci_write32(pci, reg, 1) } != 0 {
            return false;
        }
        let mut polls = 0u32;
        while polls < POLLS {
            let mut v = 0u32;
            if unsafe { nv_rs_pci_read32(pci, reg, &mut v) } != 0 || is_bad_bar0_val(v) {
                return false;
            }
            if v & BUSY == 0 {
                drained += 1;
                break;
            }
            polls += 1;
        }
    }
    drained == 2
}

/// Allocates a zero-initialized coherent DMA buffer backed by the live GSP session's `LinuxDma`
/// (for channel `instanceMem`/`userdMem`/`mthdbufMem` and TSG fault method buffers).
/// Returns `Some((handle_id, dma_phys_addr))`.
#[inline(never)]
pub fn alloc_session_dma(gpu_id: u32, size: usize) -> Option<(u64, u64)> {
    alloc_session_dma_gen(gpu_id, None, size)
}

/// [`alloc_session_dma`] only while the live session of `gpu_id` is still `generation` (checked
/// under the same `GspRpcGuard` hold as the allocation).
#[inline(never)]
pub fn alloc_session_dma_in(gpu_id: u32, generation: u64, size: usize) -> Option<(u64, u64)> {
    alloc_session_dma_gen(gpu_id, Some(generation), size)
}

#[inline(always)]
fn alloc_session_dma_gen(gpu_id: u32, generation: Option<u64>, size: usize) -> Option<(u64, u64)> {
    if size == 0 {
        return None;
    }
    let aligned = (size.saturating_add(0xfff)) & !0xfff;
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.is_active() || session.boot_dma.is_null() || session.workspace.is_null() {
        return None;
    }
    if generation.is_some_and(|g| session.generation() != g) {
        return None;
    }
    let dma = session.dma.as_mut()?;
    let bd = unsafe { &mut *session.boot_dma };
    if bd.runtime_dma.is_null() {
        bd.runtime_dma = unsafe { RuntimeDmaTable::alloc_heap() };
        if bd.runtime_dma.is_null() {
            return None;
        }
    }
    let tbl = unsafe { &mut *bd.runtime_dma };
    let mut free_slot: Option<usize> = None;
    let mut i = 0usize;
    while i < MAX_RUNTIME_DMA_BUFS {
        if tbl.slots[i].buf.is_none() {
            free_slot = Some(i);
            break;
        }
        i += 1;
    }
    let slot_idx = free_slot?;
    let buf = DmaBuffer::allocate(dma, aligned as u64).ok()?;
    let ws = unsafe { &mut *session.workspace };
    let zero_page = &mut ws.scratch[..0x1000];
    zero_bytes_novec(zero_page);
    let mut off = 0u64;
    while off < aligned as u64 {
        if unsafe { dma.write_backing(&buf.backing, off, zero_page) }.is_err() {
            buf.release(dma);
            return None;
        }
        off += 0x1000;
    }
    let _ = dma.flush_backing(&buf.backing);
    let phys = buf.mapping.address;
    let id = tbl.next_id;
    tbl.next_id = tbl.next_id.wrapping_add(1).max(1);
    tbl.slots[slot_idx].id = id;
    tbl.slots[slot_idx].buf = Some(buf);
    Some((id, phys))
}

/// Reads a 32-bit BAR0 register from an active GSP session's PCI device.
#[inline(never)]
pub fn read_session_bar0(gpu_id: u32, offset: u32) -> Option<u32> {
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.is_active() || session.pci.is_null() {
        return None;
    }
    let mut val = 0u32;
    if unsafe { nv_rs_pci_read32(session.pci, u64::from(offset), &mut val) } == 0 {
        Some(val)
    } else {
        None
    }
}

/// Reads bytes from a runtime DMA buffer previously allocated by [`alloc_session_dma`].
#[inline(never)]
pub fn read_session_dma(gpu_id: u32, handle_id: u64, offset: u64, out: &mut [u8]) -> bool {
    if handle_id == 0 || out.is_empty() {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    if !session.is_active() || session.boot_dma.is_null() {
        return false;
    }
    let Some(dma) = session.dma.as_mut() else {
        return false;
    };
    let bd = unsafe { &mut *session.boot_dma };
    if bd.runtime_dma.is_null() {
        return false;
    }
    let tbl = unsafe { &mut *bd.runtime_dma };
    let mut i = 0usize;
    while i < MAX_RUNTIME_DMA_BUFS {
        if tbl.slots[i].id == handle_id {
            if let Some(b) = tbl.slots[i].buf.as_ref() {
                return unsafe { dma.read_backing(&b.backing, offset, out) }.is_ok();
            }
            return false;
        }
        i += 1;
    }
    false
}

/// Writes bytes into a runtime DMA buffer previously allocated by [`alloc_session_dma`].
#[inline(never)]
pub fn write_session_dma(gpu_id: u32, handle_id: u64, offset: u64, data: &[u8]) -> bool {
    if handle_id == 0 || data.is_empty() {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    if !session.is_active() || session.boot_dma.is_null() {
        return false;
    }
    let Some(dma) = session.dma.as_mut() else {
        return false;
    };
    let bd = unsafe { &mut *session.boot_dma };
    if bd.runtime_dma.is_null() {
        return false;
    }
    let tbl = unsafe { &mut *bd.runtime_dma };
    let mut i = 0usize;
    while i < MAX_RUNTIME_DMA_BUFS {
        if tbl.slots[i].id == handle_id {
            if let Some(b) = tbl.slots[i].buf.as_ref() {
                return unsafe { dma.write_backing(&b.backing, offset, data) }.is_ok();
            }
            return false;
        }
        i += 1;
    }
    false
}

/// Dumps the GSP-RM `log_rm` put pointer and last 24 u64 words via `nv_rs_gsp_diag`.
#[inline(never)]
pub fn dump_log_rm_tail(gpu_id: u32) {
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return;
    };
    if !session.is_active() || session.boot_dma.is_null() {
        return;
    }
    let Some(dma) = session.dma.as_mut() else {
        return;
    };
    let bd = unsafe { &mut *session.boot_dma };
    if let Some(log_rm) = bd.log_rm_dma.as_ref() {
        let mut qbuf = [0u8; 8];
        if unsafe { dma.read_backing(&log_rm.backing, 0, &mut qbuf) }.is_ok() {
            let put = rd_u64_le(&qbuf, 0);
            let ring_qwords = (GSP_LOG_RING_BYTES - 8) / 8;
            unsafe { nv_rs_gsp_diag(0x0f02, put, ring_qwords, 0, 0) };
            if put > 0 && ring_qwords > 0 {
                let count = put.min(24);
                let start = put - count;
                let mut line = 0u64;
                while line * 4 < count {
                    let mut w = [0u64; 4];
                    let mut k = 0u64;
                    while k < 4 && (line * 4 + k) < count {
                        let idx = start + line * 4 + k;
                        let off = 8 + (idx % ring_qwords) * 8;
                        if unsafe { dma.read_backing(&log_rm.backing, off, &mut qbuf) }.is_ok() {
                            w[k as usize] = rd_u64_le(&qbuf, 0);
                        }
                        k += 1;
                    }
                    unsafe {
                        nv_rs_gsp_diag(0x0f10 + (line as u32), w[0], w[1], w[2], w[3]);
                    }
                    line += 1;
                }
            }
        }
    }
}

/// Releases a runtime DMA buffer previously allocated by [`alloc_session_dma`].
#[inline(never)]
pub fn free_session_dma(gpu_id: u32, handle_id: u64) {
    let _ = free_session_dma_gen(gpu_id, None, handle_id);
}

/// [`free_session_dma`] only while the live session of `gpu_id` is still `generation`: runtime
/// DMA handle ids restart in every session, so a handle of an ended session must never free a
/// buffer of its successor. Returns whether a buffer was released.
#[inline(never)]
pub fn free_session_dma_in(gpu_id: u32, generation: u64, handle_id: u64) -> bool {
    free_session_dma_gen(gpu_id, Some(generation), handle_id)
}

#[inline(always)]
fn free_session_dma_gen(gpu_id: u32, generation: Option<u64>, handle_id: u64) -> bool {
    if handle_id == 0 {
        return false;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu_mut(gpu_id) else {
        return false;
    };
    if !session.is_active() || session.boot_dma.is_null() {
        return false;
    }
    if generation.is_some_and(|g| session.generation() != g) {
        return false;
    }
    let Some(dma) = session.dma.as_mut() else {
        return false;
    };
    let bd = unsafe { &mut *session.boot_dma };
    if bd.runtime_dma.is_null() {
        return false;
    }
    let tbl = unsafe { &mut *bd.runtime_dma };
    let mut i = 0usize;
    while i < MAX_RUNTIME_DMA_BUFS {
        if tbl.slots[i].id == handle_id {
            let released = if let Some(b) = tbl.slots[i].buf.take() {
                b.release(dma);
                true
            } else {
                false
            };
            tbl.slots[i].id = 0;
            return released;
        }
        i += 1;
    }
    false
}

/// GSP firmware chip family (`GspFirmwareChipFamily::Ga100` on a GA100) of `gpu_id`'s live
/// GSP-RM session, `None` without one. Work tied to one chip's classes or doorbell (the kernel
/// CE scrubber: `AMPERE_DMA_COPY_A`, the GA100 usermode doorbell) checks it first.
#[inline(never)]
pub fn session_family(gpu_id: u32) -> Option<GspFirmwareChipFamily> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    (session.is_active() && session.generation() != 0).then_some(session.chip)
}

/// Returns the hardware [`ArchFamily`] of `gpu_id`'s live GSP-RM session, matching the
/// family checked by [`ring_usermode_doorbell`].
#[inline(never)]
pub fn session_arch_family(gpu_id: u32) -> Option<ArchFamily> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    (session.is_active() && session.generation() != 0).then_some(session.family)
}

/// Returns the `NV_PMC_BOOT_42` chip implementation ID (e.g. `0x2` for GB202) recorded when
/// `gpu_id`'s live GSP-RM session was probed, or `None` when no live session exists or
/// `probed_boot42` was not populated.
#[inline(never)]
pub fn session_chip_implementation(gpu_id: u32) -> Option<u32> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if !session.is_active() || session.generation() == 0 || session.probed_boot42 == 0 {
        return None;
    }
    Some(BootId::from_pmc_boot(session.probed_boot0, session.probed_boot42).implementation)
}

/// Returns the non-zero generation of the live GSP-RM session of `gpu_id` (whatever its BAR1
/// mode; [`physical_bar1_session`] returns the same value only in physical mode).
#[inline(never)]
pub fn session_generation(gpu_id: u32) -> Option<u64> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    let generation = session.generation();
    (session.is_active() && generation != 0).then_some(generation)
}

/// [`session_generation`] without `GspRpcGuard` (atomics only), for lock-free callers: the
/// answer can be stale by the time it is used, so it may only decide to give up early, never
/// to touch memory of the session. Callers that act on the session use [`session_generation`].
#[inline(never)]
pub fn live_session_generation(gpu_id: u32) -> Option<u64> {
    if gpu_id == 0 {
        return None;
    }
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let mut i = 0usize;
    while i < MAX_GSP_SESSIONS {
        let session = &pool.sessions[i];
        if session.is_active() && session.gpu() == gpu_id {
            let generation = session.generation();
            return (generation != 0).then_some(generation);
        }
        i += 1;
    }
    None
}

/// Returns the kernel virtual address and length of a runtime DMA buffer allocated by
/// [`alloc_session_dma`] (coherent memory, `LinuxDma::cpu_ptr`). The pointer stays valid until
/// [`free_session_dma`] of `handle_id` or the session's teardown, whichever comes first.
#[inline(never)]
pub fn session_dma_cpu_ptr(gpu_id: u32, handle_id: u64) -> Option<(*mut u8, usize)> {
    if handle_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.is_active() || session.boot_dma.is_null() {
        return None;
    }
    let dma = session.dma.as_ref()?;
    let bd = unsafe { &*session.boot_dma };
    if bd.runtime_dma.is_null() {
        return None;
    }
    let tbl = unsafe { &*bd.runtime_dma };
    let mut i = 0usize;
    while i < MAX_RUNTIME_DMA_BUFS {
        if tbl.slots[i].id == handle_id {
            let b = tbl.slots[i].buf.as_ref()?;
            return unsafe { dma.cpu_ptr(&b.backing) }.ok();
        }
        i += 1;
    }
    None
}

/// Generation of `gpu_id`'s live, non-fatal GA100 session (Ampere booted through the GA100
/// Booter path, the only one whose virtual-function register layout the replayable fault
/// servicer knows: `turing/tu102/dev_vm.h`, `ampere/ga100/dev_vm.h`).
#[inline(never)]
pub fn ga100_session_generation(gpu_id: u32) -> Option<u64> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    let generation = session.generation();
    (session.is_active()
        && !session.pci.is_null()
        && !session.health.fatal
        && generation != 0
        && matches!(session.family, ArchFamily::Ampere)
        && session.tu102.is_some())
    .then_some(generation)
}

/// Runs `f` on BAR0 of `gpu_id`'s live GA100 session under `GspRpcGuard`, only while that
/// session is active, not fatal, not reached by PCI `.shutdown` ([`nv_rs_gsp_mark_shutdown`]:
/// nothing touches the GPU after it, as in stock `nv_pci_shutdown`) and still `generation`:
/// the replayable fault servicer's `GET`/`PUT` and `MMU_INVALIDATE` accesses, serialized with
/// every other CPU-side invalidate (the `0xc8` escape). `f` must not call anything that takes
/// `GspRpcGuard`.
#[inline(never)]
pub(crate) fn with_ga100_regs<R>(
    gpu_id: u32,
    generation: u64,
    f: impl FnOnce(&mut GspPciHost) -> R,
) -> Option<R> {
    if gpu_id == 0 || generation == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if !session.is_active()
        || session.is_shutdown()
        || session.pci.is_null()
        || session.health.fatal
        || session.generation() != generation
        || !matches!(session.family, ArchFamily::Ampere)
        || session.tu102.is_none()
    {
        return None;
    }
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        tu102: session.tu102,
        gb202_chip_id0: session.gb202_chip_id0,
    };
    Some(f(&mut host))
}

#[inline]
fn vram_scrub_ce_gb202_enabled() -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        unsafe { nv_rs_vram_scrub_ce_gb202() }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// Returns how many GB202 usermode doorbells in `gpu_id`'s current GSP-RM session hit a
/// `0xbad*` `TIME_0` counter wrap and were confirmed live via static `NV_PMC_BOOT_42`.
#[inline(never)]
pub fn session_doorbell_t0_disambig(gpu_id: u32) -> u64 {
    if gpu_id == 0 {
        return 0;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    pool.sessions
        .iter()
        .find(|s| s.gpu() == gpu_id && (s.is_active() || !s.pci.is_null() || s.health.fatal))
        .map_or(0, |s| s.doorbell_t0_disambig.load(Ordering::Relaxed))
}

/// Rings the usermode doorbell of a kernel channel and returns `Ok(())` or a non-zero
/// `ce_scrub_channel::doorbell_refuse::*` reason code.
///
/// Writes `token` (`RUNLIST_ID 22:16 | CHID 11:0`, plus bit 30 `RUNLIST_DOORBELL_ENABLE` on
/// GB202) to `NV_VIRTUAL_FUNCTION_DOORBELL`, BAR0 `0x00bb_0090` = `GA100_USERMODE_BAR0_OFFSET +
/// NVC361_NOTIFY_CHANNEL_PENDING` (`kfifoUpdateUsermodeDoorbell_GA100`, `dev_vm.h:131`, unchanged
/// on `BLACKWELL_USERMODE_A` `0xc761`). GA100 keeps its single BAR0 write. On `Blackwell2`
/// (strictly GB202 impl `0x2`), the doorbell is admitted only when `vram_scrub_ce_gb202` is
/// enabled and `boot_dead == 0`, and performs a BAR0 liveness read of
/// `NV_VIRTUAL_FUNCTION_TIME_0` (`0x00bb_0080`) before posting the doorbell write (`wmb` orders
/// the ring and USERD publication; this read only gates the doorbell write on BAR0 liveness):
/// PCI read errors, `0xffff_ffff`, and unaligned `0xbad0_0000..=0xbadf_ffff` PRI values (bits
/// `[4:0]` non-zero) refuse immediately, while a 32 ns aligned `0xbad0_0000..=0xbadf_ffe0` value
/// (which `TIME_0` legally sweeps for 1.05 ms every 4.295 s) is disambiguated against static
/// `NV_PMC_BOOT_42` (`0x0000_0a00`) == `session.probed_boot42` before refusing (incrementing
/// `session_doorbell_t0_disambig` when confirmed live). Writes nothing unless the session of
/// `gpu_id` is the live, non-fatal session `generation` and PCI `.shutdown` has not reached it.
#[inline(never)]
pub fn ring_usermode_doorbell_checked(gpu_id: u32, generation: u64, token: u32) -> Result<(), u32> {
    use nv_rs_core::gpu::ce_scrub_channel::{
        classify_doorbell_time0, doorbell_boot42_confirms_live, doorbell_refuse as r,
        DoorbellTime0Verdict, GB202_CHIP_IMPLEMENTATION,
    };
    const NVC361_TIME_0: u64 = 0x80;
    const NVC361_NOTIFY_CHANNEL_PENDING: u64 = 0x90;
    const NV_PMC_BOOT_42: u64 = 0x0000_0a00;
    if gpu_id == 0 || generation == 0 {
        return Err(r::INVALID_ARGS);
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return Err(r::NO_SESSION);
    };
    if !session.is_active() || session.is_shutdown() || is_gpu_shutdown(gpu_id) || session.pci.is_null() {
        return Err(r::INACTIVE_OR_SHUTDOWN);
    }
    if session.generation() != generation {
        return Err(r::GENERATION_MISMATCH);
    }
    if session.health.fatal {
        return Err(r::FATAL_SESSION);
    }
    let base = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET;
    match session.family {
        ArchFamily::Ampere => {
            if unsafe { nv_rs_pci_write32(session.pci, base + NVC361_NOTIFY_CHANNEL_PENDING, token) }
                == 0
            {
                Ok(())
            } else {
                Err(r::WRITE_ERR)
            }
        }
        ArchFamily::Blackwell2 => {
            if !vram_scrub_ce_gb202_enabled() {
                return Err(r::GB202_OPT_IN_OFF);
            }
            if session.probed_boot42 == 0
                || BootId::from_pmc_boot(session.probed_boot0, session.probed_boot42)
                    .implementation
                    != GB202_CHIP_IMPLEMENTATION
            {
                return Err(r::CHIP_IMPL_MISMATCH);
            }
            if unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 } {
                return Err(r::BOOT_DEAD);
            }
            let mut time0 = 0u32;
            let rc = unsafe { nv_rs_pci_read32(session.pci, base + NVC361_TIME_0, &mut time0) };
            let mut disambiguated = false;
            match classify_doorbell_time0(rc, time0) {
                DoorbellTime0Verdict::Live => {}
                DoorbellTime0Verdict::Dead => {
                    return Err(if rc != 0 {
                        r::TIME0_READ_ERR
                    } else if time0 == u32::MAX {
                        r::TIME0_ALL_ONES
                    } else {
                        r::TIME0_BAD_PRI
                    });
                }
                DoorbellTime0Verdict::VerifyBoot42 => {
                    let mut boot42 = 0u32;
                    let b_rc =
                        unsafe { nv_rs_pci_read32(session.pci, NV_PMC_BOOT_42, &mut boot42) };
                    if !doorbell_boot42_confirms_live(b_rc, boot42, session.probed_boot42) {
                        return Err(if b_rc != 0 {
                            r::BOOT42_READ_ERR
                        } else {
                            r::BOOT42_MISMATCH
                        });
                    }
                    disambiguated = true;
                }
            }
            if unsafe { nv_rs_pci_write32(session.pci, base + NVC361_NOTIFY_CHANNEL_PENDING, token) }
                == 0
            {
                if disambiguated {
                    session.doorbell_t0_disambig.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            } else {
                Err(r::WRITE_ERR)
            }
        }
        _ => Err(r::UNSUPPORTED_FAMILY),
    }
}

/// Boolean wrapper around [`ring_usermode_doorbell_checked`].
#[cfg(test)]
#[inline]
pub fn ring_usermode_doorbell(gpu_id: u32, generation: u64, token: u32) -> bool {
    ring_usermode_doorbell_checked(gpu_id, generation, token).is_ok()
}

/// Returns `(chip_family, arch_family, chip_impl)` of `gpu_id`'s live GSP-RM session, or
/// `None` without an active session. `chip_impl` is `Some(impl)` when `probed_boot42 != 0`.
#[inline(never)]
pub fn session_identity(gpu_id: u32) -> Option<(GspFirmwareChipFamily, ArchFamily, Option<u32>)> {
    if gpu_id == 0 {
        return None;
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let session = pool.by_gpu(gpu_id)?;
    if !session.is_active() || session.generation() == 0 {
        return None;
    }
    let chip_impl = (session.probed_boot42 != 0).then(|| {
        BootId::from_pmc_boot(session.probed_boot0, session.probed_boot42).implementation
    });
    Some((session.chip, session.family, chip_impl))
}

#[inline]
fn uvm_pt_ce_write_enabled() -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        unsafe { nv_rs_uvm_pt_ce_write() }
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// Rings the usermode doorbell for the kernel CE page-table writer (`uvm_pt_ce_write=1`).
///
/// Strictly gated on `uvm_pt_ce_write=1` for both GA100 (`ArchFamily::Ampere`) and discrete
/// GB202 (`ArchFamily::Blackwell2`, `PMC_BOOT_42` impl `0x2`, `boot_dead == 0`). Acquires
/// `GspRpcGuard` with a bounded wait (`CE_PT_DOORBELL_WAIT_NS = 50 ms`) so a busy RPC never
/// steals the CE completion timeout budget. On GB202, probes `NV_VIRTUAL_FUNCTION_TIME_0`
/// (`0x00bb_0080`) before posting the write and disambiguates aligned `0xbad0_0000..=0xbadf_ffe0`
/// wraps against static `NV_PMC_BOOT_42` (`0x0000_0a00`). Leaves `ring_usermode_doorbell`
/// untouched for all existing callers.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub fn ring_usermode_doorbell_for_ce_pt(
    gpu_id: u32,
    generation: u64,
    token: u32,
) -> Result<(), u32> {
    use nv_rs_core::gpu::ce_pt_channel::{
        classify_doorbell_time0, doorbell_boot42_confirms_live, doorbell_refuse as r,
        DoorbellTime0Verdict, CE_PT_DOORBELL_WAIT_NS, GB202_CHIP_IMPLEMENTATION,
    };
    const NVC361_TIME_0: u64 = 0x80;
    const NVC361_NOTIFY_CHANNEL_PENDING: u64 = 0x90;
    const NV_PMC_BOOT_42: u64 = 0x0000_0a00;
    if gpu_id == 0 || generation == 0 {
        return Err(r::INVALID_ARGS);
    }
    if !uvm_pt_ce_write_enabled() {
        return Err(r::PARAM_DISABLED);
    }
    let Some(_guard) = GspRpcGuard::try_lock_timeout(CE_PT_DOORBELL_WAIT_NS) else {
        return Err(r::RPC_LOCK_TIMEOUT);
    };
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool.by_gpu(gpu_id) else {
        return Err(r::NO_SESSION);
    };
    if !session.is_active()
        || session.is_shutdown()
        || is_gpu_shutdown(gpu_id)
        || session.pci.is_null()
    {
        return Err(r::INACTIVE_OR_SHUTDOWN);
    }
    if session.generation() != generation {
        return Err(r::GENERATION_MISMATCH);
    }
    if session.health.fatal {
        return Err(r::FATAL_SESSION);
    }
    let base = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET;
    match session.family {
        ArchFamily::Ampere => {
            if unsafe { nv_rs_pci_write32(session.pci, base + NVC361_NOTIFY_CHANNEL_PENDING, token) }
                == 0
            {
                Ok(())
            } else {
                Err(r::WRITE_FAILED)
            }
        }
        ArchFamily::Blackwell2 => {
            if session.probed_boot42 == 0
                || BootId::from_pmc_boot(session.probed_boot0, session.probed_boot42)
                    .implementation
                    != GB202_CHIP_IMPLEMENTATION
            {
                return Err(r::UNSUPPORTED_FAMILY);
            }
            if unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 } {
                return Err(r::BOOT_DEAD);
            }
            let mut time0 = 0u32;
            let rc = unsafe { nv_rs_pci_read32(session.pci, base + NVC361_TIME_0, &mut time0) };
            match classify_doorbell_time0(rc, time0) {
                DoorbellTime0Verdict::Live => {}
                DoorbellTime0Verdict::Dead => return Err(r::BAD_TIME0),
                DoorbellTime0Verdict::NeedsBoot42Confirm => {
                    let mut boot42 = 0u32;
                    let b_rc =
                        unsafe { nv_rs_pci_read32(session.pci, NV_PMC_BOOT_42, &mut boot42) };
                    if !doorbell_boot42_confirms_live(b_rc, boot42, session.probed_boot42) {
                        return Err(r::BAD_BOOT42);
                    }
                }
            }
            if unsafe { nv_rs_pci_write32(session.pci, base + NVC361_NOTIFY_CHANNEL_PENDING, token) }
                == 0
            {
                Ok(())
            } else {
                Err(r::WRITE_FAILED)
            }
        }
        _ => Err(r::UNSUPPORTED_FAMILY),
    }
}

#[inline(never)]
fn restore_one_gpu_hbm_outside_guard(gpu_id: u32) {
    let hbm_slot = unsafe { nv_rs_hbm_slot_lock(gpu_id) };
    let hbm_restore = {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        if let Some(session) = pool.by_gpu_mut(gpu_id) {
            if session.is_active()
                && !session.is_shutdown()
                && !session.health.fatal
                && !session.pci.is_null()
                && !session.workspace.is_null()
            {
                let ws = unsafe { &mut *session.workspace };
                if let Some(ctrl) = ws.ga100_hbm_ctrl.take() {
                    if unsafe { nv_rs_pci_get(session.pci) } {
                        Some((session.pci, ctrl))
                    } else {
                        ws.ga100_hbm_ctrl = Some(ctrl);
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some((pci, ctrl)) = hbm_restore {
        let mut opt = Some(ctrl);
        crate::ga100_platform_hooks::restore_ga100_hbm_on_teardown(pci, &mut opt);
        unsafe { nv_rs_pci_put(pci) };
    }
    unsafe { nv_rs_hbm_slot_unlock(hbm_slot) };
}

/// Sends `UNLOADING_GUEST_DRIVER` (`0x2f`) and tears down the live GSP-RM session for `gpu_id`.
/// Extracts and closes the GA100 MSI IRQ handle OUTSIDE `GspRpcGuard` first so
/// `synchronize_irq()` cannot deadlock against an in-flight threaded IRQ bottom-half.
/// Returns whether GSP-RM is verifiably stopped (`true` too when `gpu_id` has no session).
/// `false`: the teardown could not verify the stop, kept the session's DMA set and retired the
/// device ([`quiesce_tu102_for_release`]), and the caller must keep whatever else GSP-RM or an
/// engine it ran could still write.
#[inline(never)]
#[must_use]
pub fn teardown_gsp_rm(gpu_id: u32) -> bool {
    let irq_pair = {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        pool.by_gpu_mut(gpu_id).map(|session| session.take_irq())
    };
    if let Some(pair) = irq_pair {
        close_ga100_irq(pair);
    }
    // Drain any queued/in-flight HBM backoff work OUTSIDE GspRpcGuard and per-GPU HBM lock.
    unsafe { nv_rs_ga100_hbm_cancel_backoff(gpu_id) };
    // Restore HBM floor OUTSIDE GspRpcGuard so other GPUs are never blocked on PLL lock polls.
    restore_one_gpu_hbm_outside_guard(gpu_id);

    let hbm_slot = unsafe { nv_rs_hbm_slot_lock(gpu_id) };
    let stopped = {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        pool.by_gpu_mut(gpu_id).is_none_or(|session| session.teardown())
    };
    unsafe { nv_rs_hbm_slot_unlock(hbm_slot) };
    unsafe { nv_rs_hbm_slot_release(gpu_id) };
    stopped
}

/// Tears down all live GSP-RM sessions (sending `UNLOADING_GUEST_DRIVER` on each) during exit.
/// Closes IRQs, cancels HBM backoff work, and restores each GA100 HBM controller one at a time
/// OUTSIDE `GspRpcGuard` (avoiding both global-mutex stalls and lockdep nested-mutex warnings).
#[inline(never)]
pub fn teardown_all_gsp_sessions() {
    let mut pairs = [(ptr::null_mut::<c_void>(), ptr::null_mut::<Ga100IrqContext>()); MAX_GSP_SESSIONS];
    let mut hbm_gpus = [0u32; MAX_GSP_SESSIONS];
    let mut hbm_count = 0usize;
    let mut z = 0usize;
    while z < MAX_GSP_SESSIONS {
        pairs[z] = core::hint::black_box((ptr::null_mut(), ptr::null_mut()));
        z += 1;
    }
    {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let mut i = 0usize;
        while i < MAX_GSP_SESSIONS {
            if pool.sessions[i].is_active() {
                pairs[i] = pool.sessions[i].take_irq();
                if !pool.sessions[i].is_shutdown()
                    && !pool.sessions[i].health.fatal
                    && !pool.sessions[i].workspace.is_null()
                {
                    let ws = unsafe { &*pool.sessions[i].workspace };
                    if ws.ga100_hbm_ctrl.is_some() && hbm_count < MAX_GSP_SESSIONS {
                        hbm_gpus[hbm_count] = pool.sessions[i].gpu();
                        hbm_count += 1;
                    }
                }
            }
            i += 1;
        }
    }
    let mut i = 0usize;
    while i < MAX_GSP_SESSIONS {
        close_ga100_irq(pairs[i]);
        i += 1;
    }
    unsafe { nv_rs_ga100_hbm_cancel_all_backoffs() };

    let mut h = 0usize;
    while h < hbm_count {
        restore_one_gpu_hbm_outside_guard(hbm_gpus[h]);
        h += 1;
    }

    {
        // Node exit: the routes and their pins were dropped unreleased before this (kept for good),
        // so nothing depends on whether each stop was verified.
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        for session in pool.sessions.iter_mut() {
            if session.is_active() {
                let _ = session.teardown();
            }
        }
    }
    unsafe { nv_rs_hbm_slot_release_all() };
}

#[inline]
fn next_handle(counter: &mut u32, base: u32) -> u32 {
    let h = *counter;
    *counter = h.wrapping_add(1);
    if *counter == 0 {
        *counter = base;
    }
    h
}

/// Forwards an RM ioctl escape over a live 580.178.04 `SWAP_RX` shared message queue session:
/// `FREE` (`0x29`), `CONTROL` (`0x2a`), `ALLOC` (`0x2b`, routing `0x0000`/`0x0001`/`0x0041`
/// to `ALLOC_ROOT` `0x02` and all other classes to `GSP_RM_ALLOC` `0x67`), `DUP_OBJECT` (`0x34`),
/// `MAP_MEMORY_DMA` (`0x57`, `NVOS46_PARAMETERS.dmaOffset` at `+0x30`), and `UNMAP_MEMORY_DMA`
/// (`0x58`, `NVOS47_PARAMETERS.dmaOffset` at `+0x18`).
#[inline]
fn write_escape_580_status(escape: u32, top: &mut [u8], st: NvStatus) {
    let off = match escape {
        0x29 if top.len() >= 0x10 => Some(0x0c),
        0x2a if top.len() >= 0x20 => Some(0x1c),
        0x2b if top.len() >= 0x30 => Some(0x28),
        0x2b if top.len() >= 0x20 => Some(0x1c),
        0x34 if top.len() >= 0x1c => Some(0x18),
        0x57 if top.len() >= 0x40 => Some(0x38),
        0x58 if top.len() >= 0x30 => Some(0x28),
        0x27 if top.len() >= 0x30 => Some(0x2c),
        _ => None,
    };
    if let Some(o) = off {
        wr_u32_le(top, o, st.0);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn note_gsp_rpc_fault(
    pci: *mut c_void,
    family: ArchFamily,
    tu102: Option<Tu102Context>,
    dma: &mut LinuxDma,
    bd: &GspBootDmaSet,
    escape: u32,
    cmd_or_cls: u32,
    err: NvStatus,
) {
    if err == NvStatus(0x65) || err == NvStatus(0x28) {
        let mbox_reg = match tu102 {
            Some(ctx) => ctx.gsp.base + gsp_falcon_hs::flcn::MAILBOX0,
            None => 0x0011_0040,
        };
        let mut mbox0 = 0u32;
        if unsafe { nv_rs_pci_read32(pci, u64::from(mbox_reg), &mut mbox0) } == 0 {
            note(pci, NOTE_GSP_MBOX0, mbox0);
        }
        let mut pfb_mmu_fault = 0xffff_ffffu32;
        let mut vf_mmu_fault = 0xffff_ffffu32;
        let mut pgraph_status = 0xffff_ffffu32;
        let mut fecs_ctxsw1 = 0xffff_ffffu32;
        unsafe {
            let vf_fault_reg = if family.uses_split_bar1_and_xal_pramin() {
                0x00b8_3094
            } else {
                0x00b8_3000
            };
            if !family.uses_split_bar1_and_xal_pramin() {
                let _ = nv_rs_pci_read32(pci, 0x0010_0e00, &mut pfb_mmu_fault);
            }
            let _ = nv_rs_pci_read32(pci, vf_fault_reg, &mut vf_mmu_fault);
            let _ = nv_rs_pci_read32(pci, 0x0040_0700, &mut pgraph_status);
            let _ = nv_rs_pci_read32(pci, 0x0040_9400, &mut fecs_ctxsw1);
            nv_rs_gsp_diag(
                0x0f00,
                u64::from(escape),
                u64::from(cmd_or_cls),
                u64::from(err.0),
                u64::from(mbox0),
            );
            nv_rs_gsp_diag(
                0x0f01,
                u64::from(pfb_mmu_fault),
                u64::from(vf_mmu_fault),
                u64::from(pgraph_status),
                u64::from(fecs_ctxsw1),
            );
        }
        // Dump log_rm put pointer + last 16 u64 words preceding put (liblogdecode.c ring layout:
        // qword[0] = put, ring data at +8 with capacity (GSP_LOG_RING_BYTES - 8) / 8 qwords).
        if let Some(log_rm) = bd.log_rm_dma.as_ref() {
            let mut qbuf = [0u8; 8];
            if unsafe { dma.read_backing(&log_rm.backing, 0, &mut qbuf) }.is_ok() {
                let put = rd_u64_le(&qbuf, 0);
                let ring_qwords = (GSP_LOG_RING_BYTES - 8) / 8;
                unsafe { nv_rs_gsp_diag(0x0f02, put, ring_qwords, 0, 0) };
                if put > 0 && ring_qwords > 0 {
                    let count = put.min(16);
                    let start = put - count;
                    let mut line = 0u64;
                    while line * 4 < count {
                        let mut w = [0u64; 4];
                        let mut k = 0u64;
                        while k < 4 && (line * 4 + k) < count {
                            let idx = start + line * 4 + k;
                            let off = 8 + (idx % ring_qwords) * 8;
                            if unsafe { dma.read_backing(&log_rm.backing, off, &mut qbuf) }.is_ok() {
                                w[k as usize] = rd_u64_le(&qbuf, 0);
                            }
                            k += 1;
                        }
                        unsafe {
                            nv_rs_gsp_diag(0x0f10 + (line as u32), w[0], w[1], w[2], w[3]);
                        }
                        line += 1;
                    }
                }
            }
        }
    }
}

#[inline(never)]
fn exec_mmio_invalidate_tlb_0xc8(
    session: &mut LiveGspSession,
    top: &mut [u8],
    params: &[u8],
) -> Option<NvStatus> {
    if params.len() < nv_rs_core::gpu::gsp_cuda_mem_580::RPC_INVALIDATE_TLB_V23_03_BYTES {
        return None;
    }
    if session.is_shutdown()
        || session.pci.is_null()
        || (session.health.fatal && session.mmu_inv_failed_on_fatal)
        || unsafe { nv_rs_pci_boot_dead_err(session.pci) != 0 }
    {
        let st = NvStatus(0x65);
        write_escape_580_status(0xc8, top, st);
        return Some(st);
    }
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        tu102: session.tu102,
        gb202_chip_id0: session.gb202_chip_id0,
    };
    let pdb_phys = rd_u64_le(params, 0);
    let in_reg = rd_u32_le(params, 8);
    let is_video = !top.is_empty() && top[0] != 0;
    let r = nv_rs_core::gpu::gsp_cuda_mem_580::ga100_mmio_invalidate_pdb(
        &mut host,
        pdb_phys,
        is_video,
        in_reg,
    );
    Some(match r {
        Ok(st) => st,
        Err(err) => {
            if session.health.fatal {
                session.mmu_inv_failed_on_fatal = true;
            }
            write_escape_580_status(0xc8, top, err);
            err
        }
    })
}

#[inline(never)]
fn forward_escape_580(
    session: &mut LiveGspSession,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    // R5: INVALIDATE_TLB (0xc8) is a local BAR0 MMIO flush, not a GSP RPC. Allow it even
    // when GSP-RM is fatal so peer VRAM teardown can still invalidate accessor TLBs while
    // BAR0 is alive (never touching BAR0 after shutdown or boot_dead).
    if escape == 0xc8 {
        return exec_mmio_invalidate_tlb_0xc8(session, top, params);
    }
    if session.health.fatal {
        let st = NvStatus(0x65);
        write_escape_580_status(escape, top, st);
        return Some(st);
    }
    let dma = session.dma.as_mut()?;
    if session.boot_dma.is_null() {
        return None;
    }
    let bd = unsafe { &*session.boot_dma };
    let mq = bd.shared_mq_dma.as_ref()?;
    if bd.shared_mq_ptr.is_null() {
        return None;
    }
    let shared =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    let ws = unsafe { &mut *session.workspace };
    let pci = session.pci;
    let tu102 = session.tu102;
    let gb202_chip_id0 = session.gb202_chip_id0;
    let res: Option<Result<NvStatus, NvStatus>> = {
        let mut host = GspPciHost {
            pci,
            reg_save_area: [0; 8],
            tu102,
            gb202_chip_id0,
        };
        let mut host_580 = PciGsp580Host {
            inner: &mut host,
            dma: &*dma,
            mq,
        };
        match escape {
        // NV_ESC_RM_ALLOC_MEMORY (0x27 -> ALLOC_MEMORY RPC 4 with CONTINUATION_RECORD 71)
        0x27 if params.len()
            >= nv_rs_core::gpu::gsp_cuda_mem_580::ALLOC_MEMORY_V13_01_FIXED_BYTES =>
        {
            let r = ws
                .rpc_580
                .alloc_memory(&mut host_580, shared, &mut ws.rx_frame, params);
            if let Ok(st) = r {
                if top.len() >= 0x30 {
                    wr_u32_le(top, 0x2c, st.0);
                }
            }
            Some(r)
        }
        // NV_ESC_RM_FREE (0x29, NVOS00_PARAMETERS, 0x10 bytes: hRoot, hObjectParent, hObjectOld, status)
        0x29 if top.len() >= 0x10 => {
            let h_root = rd_u32_le(top, 0x00);
            let h_parent = rd_u32_le(top, 0x04);
            let h_old = rd_u32_le(top, 0x08);
            let r = ws
                .rpc_580
                .free(&mut host_580, shared, &mut ws.rx_frame, h_root, h_parent, h_old);
            let st = r.unwrap_or_else(|e| e);
            wr_u32_le(top, 0x0c, st.0);
            Some(r)
        }
        // NV_ESC_RM_CONTROL (0x2a, NVOS54_PARAMETERS, 0x20 bytes: hClient, hObject, cmd, flags, params, paramsSize, status)
        0x2a if top.len() >= 0x20 => {
            let h_client = rd_u32_le(top, 0x00);
            let h_object = rd_u32_le(top, 0x04);
            let cmd = rd_u32_le(top, 0x08);
            let nvos54_flags = rd_u32_le(top, 0x0c);
            let rpc_flags = if (nvos54_flags & NVOS54_FLAGS_FINN_SERIALIZED) != 0 {
                RMAPI_RPC_FLAGS_SERIALIZED
            } else {
                RMAPI_RPC_FLAGS_NONE
            };
            let r = ws.rpc_580.gsp_rm_control(
                &mut host_580,
                shared,
                &mut ws.rx_frame,
                h_client,
                h_object,
                cmd,
                rpc_flags,
                params,
            );
            let st = r.unwrap_or_else(|e| e);
            wr_u32_le(top, 0x1c, st.0);
            Some(r)
        }
        // NV_ESC_RM_ALLOC (0x2b, NVOS21 0x20 bytes or NVOS64 0x30 bytes)
        0x2b if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0x00);
            let parent = rd_u32_le(top, 0x04);
            let object = rd_u32_le(top, 0x08);
            let class = rd_u32_le(top, 0x0c);
            let is_nvos64 = top.len() >= 0x30;
            let status_off = if is_nvos64 { 0x28 } else { 0x1c };
            let r = if class == 0x0000 || class == 0x0001 || class == 0x0041 {
                let h_client = if client != 0 {
                    client
                } else if object != 0 {
                    object
                } else {
                    next_handle(&mut session.next_client_handle, 0xc1d0_0001)
                };
                // 580.178.04 GSP-RM (NV_RM_RPC_ALLOC_SHARE_DEVICE_FWCLIENT, rpc.h:85-87):
                // bare-metal GSP-RM allocates NV01_ROOT via GSP_RM_ALLOC (0x67) with 120-byte
                // NV0000_ALLOC_PARAMETERS (hClient@0, processID@4, processName[100]@8, pOsPidInfo@112),
                // NOT vGPU-only ALLOC_ROOT (0x02) which GSP-RM rejects with NV_ERR_INVALID_FUNCTION (0x2a).
                let root_params = &mut ws.tx_payload[..0x78];
                zero_bytes_novec(root_params);
                wr_u32_le(root_params, 0x00, h_client);
                wr_u32_le(root_params, 0x04, 0xffff_ffff);
                let pname = b"nvidia-rs";
                let mut i = 0usize;
                while i < pname.len() {
                    root_params[0x08 + i] = pname[i];
                    i += 1;
                }
                let r = ws.rpc_580.gsp_rm_alloc(
                    &mut host_580,
                    shared,
                    &mut ws.rx_frame,
                    h_client,
                    0,
                    0,
                    0x0000,
                    RMAPI_RPC_FLAGS_NONE,
                    root_params,
                );
                if r == Ok(NvStatus::OK) {
                    wr_u32_le(top, 0x00, h_client);
                    wr_u32_le(top, 0x08, h_client);
                    if params.len() >= 4 {
                        wr_u32_le(params, 0x00, h_client);
                    }
                }
                r
            } else {
                let h_object = if object != 0 {
                    object
                } else {
                    next_handle(&mut session.next_object_handle, 0xbeef_0001)
                };
                let nvos64_flags = if is_nvos64 { rd_u32_le(top, 0x24) } else { 0 };
                let rpc_flags = if (nvos64_flags & NVOS64_FLAGS_FINN_SERIALIZED) != 0 {
                    RMAPI_RPC_FLAGS_SERIALIZED
                } else {
                    RMAPI_RPC_FLAGS_NONE
                };
                let r = ws.rpc_580.gsp_rm_alloc(
                    &mut host_580,
                    shared,
                    &mut ws.rx_frame,
                    client,
                    parent,
                    h_object,
                    class,
                    rpc_flags,
                    params,
                );
                if r == Ok(NvStatus::OK) && object == 0 {
                    wr_u32_le(top, 0x08, h_object);
                }
                r
            };
            let st = r.unwrap_or_else(|e| e);
            wr_u32_le(top, status_off, st.0);
            Some(r)
        }
        // NV_ESC_RM_DUP_OBJECT (0x34, NVOS55_PARAMETERS, 0x1c bytes)
        0x34 if top.len() >= 0x1c => {
            let req = DupObjectParams580 {
                h_client: rd_u32_le(top, 0x00),
                h_parent: rd_u32_le(top, 0x04),
                h_object: rd_u32_le(top, 0x08),
                h_client_src: rd_u32_le(top, 0x0c),
                h_object_src: rd_u32_le(top, 0x10),
                flags: rd_u32_le(top, 0x14),
                status: 0,
            };
            let r = ws
                .rpc_580
                .dup_object(&mut host_580, shared, &mut ws.rx_frame, &req);
            let st = r.unwrap_or_else(|e| e);
            wr_u32_le(top, 0x18, st.0);
            Some(r)
        }
        // NV_ESC_RM_MAP_MEMORY_DMA (0x57, NVOS46_PARAMETERS, 0x40 bytes:
        // flags@0x20, flags2@0x24, kindOverride@0x28, dmaOffset@0x30, status@0x38)
        0x57 if top.len() >= 0x40 => {
            let mut req = MapMemoryDmaParams580 {
                h_client: rd_u32_le(top, 0x00),
                h_device: rd_u32_le(top, 0x04),
                h_dma: rd_u32_le(top, 0x08),
                h_memory: rd_u32_le(top, 0x0c),
                offset: rd_u64_le(top, 0x10),
                length: rd_u64_le(top, 0x18),
                flags: rd_u32_le(top, 0x20),
                dma_offset: rd_u64_le(top, 0x30),
                status: 0,
            };
            let r = ws
                .rpc_580
                .map_memory_dma(&mut host_580, shared, &mut ws.rx_frame, &mut req);
            let st = r.unwrap_or_else(|e| e);
            if st == NvStatus::OK {
                wr_u64_le(top, 0x30, req.dma_offset);
            }
            wr_u32_le(top, 0x38, st.0);
            Some(r)
        }
        // NV_ESC_RM_UNMAP_MEMORY_DMA (0x58, NVOS47_PARAMETERS, 0x30 bytes:
        // hClient@0x00, hDevice@0x04, hDma@0x08, hMemory@0x0c, flags@0x10, dmaOffset@0x18, size@0x20, status@0x28)
        0x58 if top.len() >= 0x30 => {
            let req = UnmapMemoryDmaParams580 {
                h_client: rd_u32_le(top, 0x00),
                h_device: rd_u32_le(top, 0x04),
                h_dma: rd_u32_le(top, 0x08),
                h_memory: rd_u32_le(top, 0x0c),
                flags: rd_u32_le(top, 0x10),
                dma_offset: rd_u64_le(top, 0x18),
                status: 0,
            };
            let r = ws
                .rpc_580
                .unmap_memory_dma(&mut host_580, shared, &mut ws.rx_frame, &req);
            let st = r.unwrap_or_else(|e| e);
            wr_u32_le(top, 0x28, st.0);
            Some(r)
        }
        // INVALIDATE_TLB (0xc8): bare-metal GA100 MMU TLB flush via BAR0 0x00B8_30A0/30A4/30B0
        // (RPC 200 is vGPU-only and returns 0x2a on bare-metal GSP-RM 580.178.04).
        // `top[0]` carries `pdb_is_video` (1 = VID_MEM, 0 = SYS_MEM) for targeted single-PDB flush.
        0xc8 if params.len()
            >= nv_rs_core::gpu::gsp_cuda_mem_580::RPC_INVALIDATE_TLB_V23_03_BYTES =>
        {
            let pdb_phys = rd_u64_le(params, 0);
            let in_reg = rd_u32_le(params, 8);
            let is_video = !top.is_empty() && top[0] != 0;
            let r = nv_rs_core::gpu::gsp_cuda_mem_580::ga100_mmio_invalidate_pdb(
                host_580.inner,
                pdb_phys,
                is_video,
                in_reg,
            );
            Some(r)
        }
        _ => None,
        }
    };
    // 0xc8 is a local MMIO TLB flush, not an RPC: it neither counts nor resets timeouts.
    if escape != 0xc8 {
        if let Some(seq_err) = ws.rpc_580.take_last_seq_error() {
            session.health.mark_fatal();
            note(pci, NOTE_GSP_SEQ_FAIL, seq_err.0);
            retire_gsp_boot(pci);
        }
        if let Some(outcome) = res {
            if session.health.record(outcome, ws.rpc_580.queue_corrupt) {
                let corrupt = if ws.rpc_580.queue_corrupt { 0x8000_0000 } else { 0 };
                note(pci, NOTE_GSP_RPC_FATAL, corrupt | session.health.consecutive_timeouts);
            }
        }
    }
    match res {
        Some(Ok(st)) => Some(st),
        Some(Err(err)) => {
            if escape != 0xc8 {
                let cmd_or_cls = if escape == 0x2a && top.len() >= 12 {
                    rd_u32_le(top, 8)
                } else if escape == 0x2b && top.len() >= 16 {
                    rd_u32_le(top, 12)
                } else {
                    0
                };
                note_gsp_rpc_fault(pci, session.family, tu102, dma, bd, escape, cmd_or_cls, err);
            }
            write_escape_580_status(escape, top, err);
            Some(err)
        }
        None => None,
    }
}

#[cfg(test)]
type TestForwardEscapeHook = fn(u32, u32, &mut [u8], &mut [u8]) -> Option<NvStatus>;
#[cfg(test)]
static TEST_FORWARD_ESCAPE_HOOK: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());

#[cfg(test)]
pub(crate) fn test_set_forward_escape_hook(hook: Option<TestForwardEscapeHook>) {
    let ptr = hook.map_or(ptr::null_mut(), |f| f as *mut ());
    TEST_FORWARD_ESCAPE_HOOK.store(ptr, Ordering::SeqCst);
}

/// Host tests: the reply the next teardown on a reply route (580 `UNLOADING_GUEST_DRIVER`, the
/// direct ring) gets from GSP-RM, standing in for the exchange: 0 for none, else
/// `1 << 32 | status` for `Ok(status)` and `2 << 32 | status` for `Err(status)`. Taken once.
#[cfg(test)]
static TEST_UNLOAD_REPLY: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn test_set_unload_reply(reply: Option<Result<NvStatus, NvStatus>>) {
    let v = match reply {
        None => 0,
        Some(Ok(st)) => (1u64 << 32) | u64::from(st.0),
        Some(Err(st)) => (2u64 << 32) | u64::from(st.0),
    };
    TEST_UNLOAD_REPLY.store(v, Ordering::SeqCst);
}

/// `unload` with the reply [`test_set_unload_reply`] set, when `route` is a reply route.
#[cfg(test)]
fn test_unload_reply_for(route: TeardownUnloadRoute, unload: TeardownUnload) -> TeardownUnload {
    if !matches!(route, TeardownUnloadRoute::Unload580 | TeardownUnloadRoute::UnloadDirect) {
        return unload;
    }
    match TEST_UNLOAD_REPLY.swap(0, Ordering::SeqCst) {
        0 => unload,
        v if v >> 32 == 1 => TeardownUnload::reply(Ok(NvStatus(v as u32))),
        v => TeardownUnload::reply(Err(NvStatus(v as u32))),
    }
}

/// Host tests: which route quiesces a session that [`test_activate_teardown_session`] makes
/// ([`quiesce_teardown_route`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TestTeardownShape {
    /// No Booter or FSP context: the LegacyDirect quiesce.
    LegacyDirect,
    /// The GA100 Booter context of a bare-metal GA100 session: `quiesce_tu102_for_release`.
    Ga100Booter,
    /// The FSP route of a GB202 session: `quiesce_gb202`.
    Gb202Fsp,
}

/// Host tests: makes a free session slot the active session of `gpu_id` on `pci`, with a heap
/// workspace, no DMA set or IRQ, and the Booter or FSP context of `shape`, as
/// `teardown_gsp_rm` finds a session. For the GA100 and GB202 routes to verify the stop, the
/// FakePci behind `pci` reads back a stopped GSP (`FakePci::seed_stopped_gsp`).
#[cfg(test)]
pub(crate) fn test_activate_teardown_session(gpu_id: u32, pci: *mut c_void, shape: TestTeardownShape) {
    let ws = HeapWorkspace::allocate().expect("GSP workspace").into_raw();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    for s in pool.sessions.iter_mut() {
        if !s.is_active() {
            s.pci = pci;
            s.workspace = ws;
            s.boot_dma = ptr::null_mut();
            s.tu102 = (shape == TestTeardownShape::Ga100Booter).then(|| {
                let mut ctx = Tu102Context::ga100(0x1700_00a1, 0x1_2345_6000);
                ctx.timeout_us = 2_000;
                ctx
            });
            s.gb202_fsp = shape == TestTeardownShape::Gb202Fsp;
            s.gb202_chip_id0 = (shape == TestTeardownShape::Gb202Fsp).then_some(0x1b2a_1000);
            s.fsp_clock_boost = false;
            s.gpu_id.store(gpu_id, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
            return;
        }
    }
    panic!("no free GSP session slot");
}

/// Host tests: puts back, when dropped, the global state the F3 call-site tests change:
/// `gsp_abi` (the source default, 620), the `forward_escape` hook, the next teardown's unload
/// reply and the GPU id every PCI adapter reports. Make it after taking `test_lock`, so it
/// runs before the lock is let go, also when an assertion fails.
#[cfg(test)]
pub(crate) struct TestGlobalsRestore;

#[cfg(test)]
impl Drop for TestGlobalsRestore {
    fn drop(&mut self) {
        crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
        test_set_forward_escape_hook(None);
        test_set_unload_reply(None);
        crate::rmapi_node::test_set_pci_gpu_id(0);
    }
}

/// Forwards an RM ioctl escape over the live 615.71.09 MSGQ v2.0 + MCTP/NVDM channel.
#[inline(never)]
fn forward_escape_615(
    session: &mut LiveGspSession,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    if escape == 0xc8 {
        return exec_mmio_invalidate_tlb_0xc8(session, top, params);
    }
    if session.health.fatal {
        let st = NvStatus(0x65);
        write_escape_580_status(escape, top, st);
        return Some(st);
    }
    let dma = session.dma.as_mut()?;
    if session.boot_dma.is_null() {
        return None;
    }
    let bd = unsafe { &*session.boot_dma };
    let mq = bd.shared_mq_dma.as_ref()?;
    if bd.shared_mq_ptr.is_null() {
        return None;
    }
    let shared =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_615_SHARED_BYTES) };
    let ws = unsafe { &mut *session.workspace };
    let pci = session.pci;
    let tu102 = session.tu102;
    let res: Option<Result<NvStatus, NvStatus>> = {
        let mut host = GspPciHost {
            pci,
            reg_save_area: [0; 8],
            tu102,
            gb202_chip_id0: session.gb202_chip_id0,
        };
        let mut host_615 = PciGsp580Host {
            inner: &mut host,
            dma: &*dma,
            mq,
        };
        match escape {
            0x27 if params.len()
                >= nv_rs_core::gpu::gsp_cuda_mem_580::ALLOC_MEMORY_V13_01_FIXED_BYTES =>
            {
                let r = ws
                    .rpc_615
                    .alloc_memory(&mut host_615, shared, &mut ws.rx_frame, params);
                if let Ok(st) = r {
                    if top.len() >= 0x30 {
                        wr_u32_le(top, 0x2c, st.0);
                    }
                }
                Some(r)
            }
            0x29 if top.len() >= 0x10 => {
                let h_root = rd_u32_le(top, 0x00);
                let h_parent = rd_u32_le(top, 0x04);
                let h_old = rd_u32_le(top, 0x08);
                let r = ws.rpc_615.free(
                    &mut host_615,
                    shared,
                    &mut ws.rx_frame,
                    h_root,
                    h_parent,
                    h_old,
                );
                let st = r.unwrap_or_else(|e| e);
                wr_u32_le(top, 0x0c, st.0);
                Some(r)
            }
            0x2a if top.len() >= 0x20 => {
                let h_client = rd_u32_le(top, 0x00);
                let h_object = rd_u32_le(top, 0x04);
                let cmd = rd_u32_le(top, 0x08);
                let nvos54_flags = rd_u32_le(top, 0x0c);
                let rpc_flags = if (nvos54_flags & NVOS54_FLAGS_FINN_SERIALIZED) != 0 {
                    RMAPI_RPC_FLAGS_SERIALIZED
                } else {
                    RMAPI_RPC_FLAGS_NONE
                };
                let r = ws.rpc_615.gsp_rm_control(
                    &mut host_615,
                    shared,
                    &mut ws.rx_frame,
                    h_client,
                    h_object,
                    cmd,
                    rpc_flags,
                    params,
                );
                let st = r.unwrap_or_else(|e| e);
                if ws.rpc_615.last_records_sent > 1 || ws.rpc_615.last_records_received > 1 {
                    unsafe {
                        nv_rs_gsp_diag(
                            0x0615,
                            u64::from(cmd),
                            params.len() as u64,
                            ((ws.rpc_615.last_records_sent as u64) << 32)
                                | u64::from(ws.rpc_615.last_records_received),
                            u64::from(st.0),
                        );
                    }
                }
                wr_u32_le(top, 0x1c, st.0);
                Some(r)
            }
            0x2b if top.len() >= 0x20 => {
                let is_nvos64 = top.len() >= 0x30;
                let status_off = if is_nvos64 { 0x28 } else { 0x1c };
                let client = rd_u32_le(top, 0x00);
                let parent = rd_u32_le(top, 0x04);
                let object = rd_u32_le(top, 0x08);
                let class = rd_u32_le(top, 0x0c);
                let r = if class == 0x0000 || class == 0x0001 || class == 0x0041 {
                    let h_client = if client != 0 {
                        client
                    } else if object != 0 {
                        object
                    } else {
                        next_handle(&mut session.next_client_handle, 0xc1d0_0001)
                    };
                    let root_params = &mut ws.tx_payload[..0x78];
                    zero_bytes_novec(root_params);
                    wr_u32_le(root_params, 0x00, h_client);
                    wr_u32_le(root_params, 0x04, 0xffff_ffff);
                    let pname = b"nvidia-rs";
                    let mut i = 0usize;
                    while i < pname.len() {
                        root_params[0x08 + i] = pname[i];
                        i += 1;
                    }
                    let r = ws.rpc_615.gsp_rm_alloc(
                        &mut host_615,
                        shared,
                        &mut ws.rx_frame,
                        h_client,
                        0,
                        0,
                        0x0000,
                        RMAPI_RPC_FLAGS_NONE,
                        root_params,
                    );
                    if r == Ok(NvStatus::OK) {
                        wr_u32_le(top, 0x00, h_client);
                        wr_u32_le(top, 0x08, h_client);
                        if params.len() >= 4 {
                            wr_u32_le(params, 0x00, h_client);
                        }
                    }
                    r
                } else {
                    let h_object = if object != 0 {
                        object
                    } else {
                        next_handle(&mut session.next_object_handle, 0xbeef_0001)
                    };
                    let nvos64_flags = if is_nvos64 { rd_u32_le(top, 0x24) } else { 0 };
                    let rpc_flags = if (nvos64_flags & NVOS64_FLAGS_FINN_SERIALIZED) != 0 {
                        RMAPI_RPC_FLAGS_SERIALIZED
                    } else {
                        RMAPI_RPC_FLAGS_NONE
                    };
                    let r = ws.rpc_615.gsp_rm_alloc(
                        &mut host_615,
                        shared,
                        &mut ws.rx_frame,
                        client,
                        parent,
                        h_object,
                        class,
                        rpc_flags,
                        params,
                    );
                    if r == Ok(NvStatus::OK) && object == 0 {
                        wr_u32_le(top, 0x08, h_object);
                    }
                    r
                };
                let st = r.unwrap_or_else(|e| e);
                wr_u32_le(top, status_off, st.0);
                Some(r)
            }
            0x34 if top.len() >= 0x1c => {
                let req = DupObjectParams580 {
                    h_client: rd_u32_le(top, 0x00),
                    h_parent: rd_u32_le(top, 0x04),
                    h_object: rd_u32_le(top, 0x08),
                    h_client_src: rd_u32_le(top, 0x0c),
                    h_object_src: rd_u32_le(top, 0x10),
                    flags: rd_u32_le(top, 0x14),
                    status: 0,
                };
                let r = ws
                    .rpc_615
                    .dup_object(&mut host_615, shared, &mut ws.rx_frame, &req);
                let st = r.unwrap_or_else(|e| e);
                wr_u32_le(top, 0x18, st.0);
                Some(r)
            }
            0x57 if top.len() >= 0x40 => {
                let mut req = MapMemoryDmaParams615 {
                    h_client: rd_u32_le(top, 0x00),
                    h_device: rd_u32_le(top, 0x04),
                    h_dma: rd_u32_le(top, 0x08),
                    h_memory: rd_u32_le(top, 0x0c),
                    offset: rd_u64_le(top, 0x10),
                    length: rd_u64_le(top, 0x18),
                    flags: rd_u32_le(top, 0x20),
                    kind_override: rd_u32_le(top, 0x28),
                    dma_offset: rd_u64_le(top, 0x30),
                    status: 0,
                };
                let r =
                    ws.rpc_615
                        .map_memory_dma(&mut host_615, shared, &mut ws.rx_frame, &mut req);
                let st = r.unwrap_or_else(|e| e);
                if st == NvStatus::OK {
                    wr_u64_le(top, 0x30, req.dma_offset);
                }
                wr_u32_le(top, 0x38, st.0);
                Some(r)
            }
            0x58 if top.len() >= 0x30 => {
                let mut req = UnmapMemoryDmaParams615 {
                    h_client: rd_u32_le(top, 0x00),
                    h_device: rd_u32_le(top, 0x04),
                    h_dma: rd_u32_le(top, 0x08),
                    h_memory: rd_u32_le(top, 0x0c),
                    flags: rd_u32_le(top, 0x10),
                    dma_offset: rd_u64_le(top, 0x18),
                    size: rd_u64_le(top, 0x20),
                    status: 0,
                };
                let r = ws.rpc_615.unmap_memory_dma(
                    &mut host_615,
                    shared,
                    &mut ws.rx_frame,
                    &mut req,
                );
                let st = r.unwrap_or_else(|e| e);
                wr_u32_le(top, 0x28, st.0);
                Some(r)
            }
            0xc8 if params.len()
                >= nv_rs_core::gpu::gsp_cuda_mem_580::RPC_INVALIDATE_TLB_V23_03_BYTES =>
            {
                let pdb_phys = rd_u64_le(params, 0);
                let in_reg = rd_u32_le(params, 8);
                let is_video = !top.is_empty() && top[0] != 0;
                let r = nv_rs_core::gpu::gsp_cuda_mem_580::ga100_mmio_invalidate_pdb(
                    host_615.inner,
                    pdb_phys,
                    is_video,
                    in_reg,
                );
                Some(r)
            }
            _ => None,
        }
    };
    if escape != 0xc8 {
        if let Some(outcome) = res {
            if session.health.record(outcome, ws.rpc_615.queue_corrupt) {
                let corrupt = if ws.rpc_615.queue_corrupt { 0x8000_0000 } else { 0 };
                note(pci, NOTE_GSP_RPC_FATAL, corrupt | session.health.consecutive_timeouts);
            }
        }
    }
    match res {
        Some(Ok(st)) => Some(st),
        Some(Err(err)) => {
            if escape != 0xc8 {
                let cmd_or_cls = if escape == 0x2a && top.len() >= 12 {
                    rd_u32_le(top, 8)
                } else if escape == 0x2b && top.len() >= 16 {
                    rd_u32_le(top, 12)
                } else {
                    0
                };
                note_gsp_rpc_fault(pci, session.family, tu102, dma, bd, escape, cmd_or_cls, err);
            }
            write_escape_580_status(escape, top, err);
            Some(err)
        }
        None => None,
    }
}

/// Forwards an RM ioctl escape (`ALLOC` `0x2b`, `CONTROL` `0x2a`, `FREE` `0x29`,
/// `DUP_OBJECT` `0x34`, `MAP_MEMORY_DMA` `0x57`, `UNMAP_MEMORY_DMA` `0x58`) over the live
/// GSP-RM RPC command queue for `gpu_id`.
///
/// Returns `Some(status)` when forwarded to GSP-RM (with `top` status word and `params`
/// updated in-place), or `None` when no GSP-RM session owns `gpu_id` or the escape is
/// handled locally.
#[inline(never)]
pub fn forward_escape(
    gpu_id: u32,
    escape: u32,
    top: &mut [u8],
    params: &mut [u8],
) -> Option<NvStatus> {
    #[cfg(test)]
    {
        let raw = TEST_FORWARD_ESCAPE_HOOK.load(Ordering::SeqCst);
        if !raw.is_null() {
            let hook: TestForwardEscapeHook = unsafe { core::mem::transmute(raw) };
            return hook(gpu_id, escape, top, params);
        }
    }
    let _guard = GspRpcGuard::lock();
    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
    let session = pool.by_gpu_mut(gpu_id)?;
    if !session.is_active() {
        return None;
    }
    #[cfg(test)]
    if escape == 0xc8 && session.pci.is_null() && session.test_bar1_p2p.0 != 0 {
        if session.is_shutdown() {
            return Some(NvStatus(0x0f));
        }
        return Some(NvStatus::OK);
    }
    if session.pci.is_null() || (escape != 0xc8 && session.workspace.is_null()) {
        return None;
    }
    if session.is_shutdown() {
        let st = NvStatus(0x0f); // NV_ERR_GPU_IS_LOST
        write_escape_580_status(escape, top, st);
        return Some(st);
    }
    if gsp_abi() == GspAbiVersion::R580 {
        return forward_escape_580(session, escape, top, params);
    }
    if gsp_abi() == GspAbiVersion::R615 {
        return forward_escape_615(session, escape, top, params);
    }
    if session.workspace.is_null() {
        return None;
    }
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        tu102: session.tu102,
        gb202_chip_id0: session.gb202_chip_id0,
    };
    let ws = unsafe { &mut *session.workspace };
    let status = match escape {
        // NV_ESC_RM_FREE (0x29, 0x10 bytes: hRoot, hObjectParent, hObjectOld, status)
        0x29 if top.len() >= 0x10 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 8);
            let st = session
                .engine
                .rm_free(
                    &mut host,
                    &mut ws.cmdq,
                    &ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    client,
                    object,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 12, st.0);
            Some(st)
        }
        // NV_ESC_RM_CONTROL (0x2a, 0x20 bytes: hClient, hObject, cmd, flags, params_ptr, params_size, status)
        0x2a if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0);
            let object = rd_u32_le(top, 4);
            let cmd = rd_u32_le(top, 8);
            let st = session
                .engine
                .rm_control(
                    &mut host,
                    &mut ws.cmdq,
                    &ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    client,
                    object,
                    cmd,
                    params,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 28, st.0);
            Some(st)
        }
        // NV_ESC_RM_ALLOC (0x2b, 0x20 or 0x30 bytes: hRoot, hObjectParent, hObjectNew, hClass, ...)
        0x2b if top.len() >= 0x20 => {
            let client = rd_u32_le(top, 0);
            let parent = rd_u32_le(top, 4);
            let object = rd_u32_le(top, 8);
            let class = rd_u32_le(top, 12);
            let status_off = if top.len() >= 0x30 { 40 } else { 28 };
            let st = if class == 0x0000 || class == 0x0001 || class == 0x0041 {
                session
                    .engine
                    .alloc_root(
                        &mut host,
                        &mut ws.cmdq,
                        &ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        0,
                        b"nvidia-rs",
                    )
                    .unwrap_or_else(|e| e)
            } else {
                session
                    .engine
                    .rm_alloc(
                        &mut host,
                        &mut ws.cmdq,
                        &ws.msgq,
                        &mut ws.scratch,
                        &mut ws.tx_payload,
                        &mut ws.rx_payload,
                        client,
                        parent,
                        object,
                        class,
                        params,
                    )
                    .unwrap_or_else(|e| e)
            };
            wr_u32_le(top, status_off, st.0);
            Some(st)
        }
        // NV_ESC_RM_DUP_OBJECT (0x34, 0x1c bytes)
        0x34 if top.len() >= 0x1c => {
            let payload = DupObjectPayload {
                client: rd_u32_le(top, 0),
                parent: rd_u32_le(top, 4),
                object: rd_u32_le(top, 8),
                client_src: rd_u32_le(top, 12),
                object_src: rd_u32_le(top, 16),
                flags: rd_u32_le(top, 20),
                status: 0,
            };
            let st = session
                .engine
                .rm_dup_object(
                    &mut host,
                    &mut ws.cmdq,
                    &ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    payload,
                )
                .unwrap_or_else(|e| e);
            wr_u32_le(top, 24, st.0);
            Some(st)
        }
        // NV_ESC_RM_MAP_MEMORY_DMA (0x57, NVOS46_PARAMETERS, 0x40 bytes: dmaOffset@0x30, status@0x38)
        0x57 if top.len() >= 0x40 => {
            let mut payload = MapMemoryDmaPayload {
                client: rd_u32_le(top, 0x00),
                device: rd_u32_le(top, 0x04),
                dma: rd_u32_le(top, 0x08),
                memory: rd_u32_le(top, 0x0c),
                offset: rd_u64_le(top, 0x10),
                length: rd_u64_le(top, 0x18),
                flags: rd_u32_le(top, 0x20),
                dma_offset: rd_u64_le(top, 0x30),
            };
            let st = session
                .engine
                .map_memory_dma(
                    &mut host,
                    &mut ws.cmdq,
                    &ws.msgq,
                    &mut ws.scratch,
                    &mut ws.tx_payload,
                    &mut ws.rx_payload,
                    &mut payload,
                )
                .unwrap_or_else(|e| e);
            if st == NvStatus::OK {
                wr_u64_le(top, 0x30, payload.dma_offset);
            }
            wr_u32_le(top, 0x38, st.0);
            Some(st)
        }
        _ => None,
    };
    if status.is_some() {
        session.sync_cmdq_to_dma();
    }
    status
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus::OK => 0,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus(0x65) => -110, // ETIMEDOUT
        _ => -5,
    }
}

/// Returns `true` when `boot_id` identifies a Turing-Blackwell GSP-RM architecture.
pub const fn is_gsp_rm_arch(boot_id: &BootId) -> bool {
    match boot_id.arch_family() {
        Some(family) => family.uses_gsp_rm(),
        None => false,
    }
}

/// Executes the Turing-Blackwell GSP-RM firmware loader and boot handshake pipeline:
/// 1. Resolves architecture family & firmware filename (`gsp_tu10x.bin` / `gsp_ga10x.bin`).
/// 2. Requests firmware via the Linux `request_firmware` C bridge (outside the register lock).
/// 3. Validates ELF64 sections & `"580.178.04"` `.fwversion`, computes `GspRadix3Layout`,
///    and builds architecture-exact 256-byte `GspFwWprMeta`.
/// 4. Allocates DMA-coherent WPR2 metadata and `cmdq`/`msgq` page rings.
/// 5. Writes `NV_PGSP_QUEUE_HEAD/TAIL` + `NV_PGSP_FALCON_MAILBOX0/1` and runs the
///    `GSP_RUN_CPU_SEQUENCER` (`0x1002`) + `GSP_INIT_DONE` (`0x1001`) RPC handshake loop.
/// 6. When `level >= 9` (runtime mode), installs a persistent live `GspRpcSession` so
///    RM ioctls forward over the GSP command queue until teardown sends `UNLOADING_GUEST_DRIVER`.
/// Allocates all coherent + Radix3 DMA surfaces on the heap (zero large stack copies).
#[inline(never)]
fn allocate_gsp_boot_dma(
    dma: &mut LinuxDma,
    fwimage: &[u8],
    signature: &[u8],
    boot_bin: Option<&[u8]>,
    fsp_fmc_bin: Option<&[u8]>,
    ucodes_bin: Option<&[u8]>,
) -> Result<*mut GspBootDmaSet, i32> {
    let raw = GspBootDmaSet::alloc_heap()?;
    let res: Result<(), i32> = (|| {
        let bd = unsafe { &mut *raw };
        bd.wpr_dma = Some(DmaBuffer::allocate(dma, GSP_WPR_META_DMA_BYTES)?);
        let sig_len = (signature.len() as u64).max(0x1000).next_multiple_of(0x1000);
        let sig_buf = DmaBuffer::allocate(dma, sig_len)?;
        unsafe { dma.write_backing(&sig_buf.backing, 0, signature) }.map_err(|e| e.0)?;
        let _ = dma.flush_backing(&sig_buf.backing);
        bd.sig_dma = Some(sig_buf);
        bd.crash_dma = Some(DmaBuffer::allocate(dma, 0x1000)?);
        bd.libos_args_dma = Some(DmaBuffer::allocate(dma, 0x1000)?);
        bd.gsp_args_dma = Some(DmaBuffer::allocate(dma, 0x1000)?);
        let notify = DmaBuffer::allocate(dma, 0x1000)?;
        let zero = [0u8; 64];
        let mut off = 0u64;
        while off < 0x1000 {
            unsafe { dma.write_backing(&notify.backing, off, &zero) }.map_err(|e| e.0)?;
            off += zero.len() as u64;
        }
        let _ = dma.flush_backing(&notify.backing);
        bd.notify_op_dma = Some(notify);
        bd.flush_dma = Some(DmaBuffer::allocate(dma, 0x1000)?);
        // LIBOS2 (TU10x/GA100) registers only LOGINIT and LOGRM (64 KiB each).
        // LIBOS3 (GB202 bare-metal) additionally registers LOGINTR/LOGMNOC/LOGDBG/LOGKRNL (64 KiB)
        // and LOGROOT (4 KiB), plus the signed GSP-FMC image and 88-byte boot params page.
        bd.log_init_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
        bd.log_rm_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
        if fsp_fmc_bin.is_some() {
            bd.log_intr_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
            bd.log_mnoc_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
            bd.log_dbg_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
            bd.log_root_dma = Some(DmaBuffer::allocate(dma, fsp_cot::LIBOS3_LOG_SPECS[5].bytes)?);
            bd.log_krnl_dma = Some(DmaBuffer::allocate(dma, GSP_LOG_RING_BYTES)?);
            bd.fsp_boot_params_dma = Some(DmaBuffer::allocate(dma, 0x1000)?);
        }
        let mq_buf = DmaBuffer::allocate(dma, MSGQ_580_SHARED_BYTES as u64)?;
        let (ptr, len) = unsafe { dma.cpu_ptr(&mq_buf.backing) }.map_err(|e| e.0)?;
        if len < MSGQ_580_SHARED_BYTES {
            mq_buf.release(dma);
            return Err(-22);
        }
        bd.shared_mq_ptr = ptr;
        bd.shared_mq_dma = Some(mq_buf);
        bd.radix3_elf = Some(dma.alloc_radix3(fwimage).map_err(|e| e.0)?);
        if let Some(uc) = ucodes_bin {
            bd.radix3_ucodes = Some(dma.alloc_radix3(uc).map_err(|e| e.0)?);
        }
        if let Some(image) = boot_bin {
            // `kgspPrepareBootBinaryImage`: page-aligned sysmem copy of the boot binary.
            let len = (image.len() as u64).max(0x1000).next_multiple_of(0x1000);
            let buf = DmaBuffer::allocate(dma, len)?;
            unsafe { dma.write_backing(&buf.backing, 0, image) }.map_err(|e| e.0)?;
            let _ = dma.flush_backing(&buf.backing);
            bd.boot_bin_dma = Some(buf);
        }
        if let Some(fmc) = fsp_fmc_bin {
            let len = (fmc.len() as u64).max(0x1000).next_multiple_of(0x1000);
            let buf = DmaBuffer::allocate(dma, len)?;
            unsafe { dma.write_backing(&buf.backing, 0, fmc) }.map_err(|e| e.0)?;
            let _ = dma.flush_backing(&buf.backing);
            bd.fsp_fmc_dma = Some(buf);
        }
        Ok(())
    })();
    if let Err(e) = res {
        unsafe { GspBootDmaSet::release_and_free(raw, dma) };
        return Err(e);
    }
    Ok(raw)
}

/// Per-architecture queue / LIBOS / `GspSystemInfo` parameters for `populate_580_boot_queues`.
#[derive(Clone, Copy)]
struct BootQueueProfile {
    libos3: bool,
    pci_config_mirror_base: u32,
    pci_config_mirror_size: u32,
    clock_boost_supported: bool,
    sys_timer_offset_ns: u64,
    /// `SET_REGISTRY` may carry the BAR1 P2P keys when the host-bridge policy admits them
    /// (`ga100_platform_hooks::boot_p2p_registry`): the pre-Hopper GSP boots (GA100), whose
    /// policy this is. GB202 has no reviewed BAR1 P2P path, so its boot never sends them.
    bar1_p2p_registry: bool,
}

impl BootQueueProfile {
    const fn ga100_libos2() -> Self {
        Self {
            libos3: false,
            pci_config_mirror_base: 0x0008_8000,
            pci_config_mirror_size: 0x0000_1000,
            clock_boost_supported: false,
            sys_timer_offset_ns: 0,
            bar1_p2p_registry: true,
        }
    }

    const fn gb202_libos3(clock_boost_supported: bool, sys_timer_offset_ns: u64) -> Self {
        Self {
            libos3: true,
            pci_config_mirror_base: GSP_PCI_CONFIG_MIRROR_BASE_GH100,
            pci_config_mirror_size: GSP_PCI_CONFIG_MIRROR_SIZE_GH100,
            clock_boost_supported,
            sys_timer_offset_ns,
            bar1_p2p_registry: false,
        }
    }
}

#[inline(never)]
fn populate_580_boot_queues(
    pci: *mut c_void,
    dma: &mut LinuxDma,
    bd: &GspBootDmaSet,
    ws: &mut GspWorkspace,
    next_seq: &mut u32,
    qprof: BootQueueProfile,
    family: ArchFamily,
) -> Result<(), i32> {
    use nv_rs_core::gpu::gsp_boot::{
        write_libos2_log_header, GSP_ARGUMENTS_580_REGION_BYTES, LIBOS2_LOG_BUFFER_BYTES,
    };
    let mq = bd.shared_mq_dma.as_ref().ok_or(-22)?;
    let gsp_args_buf = bd.gsp_args_dma.as_ref().ok_or(-22)?;
    let libos_args_buf = bd.libos_args_dma.as_ref().ok_or(-22)?;
    let log_init = bd.log_init_dma.as_ref().ok_or(-22)?;
    let log_rm = bd.log_rm_dma.as_ref().ok_or(-22)?;

    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    if !init_shared_msgq_580(shared_slice, mq.mapping.address) {
        return Err(-22);
    }

    // kgspPopulateGspRmInitArgs(pGpu, pKernelGsp, NULL): bDmemStack = TRUE by default.
    let gsp_args = GspArgumentsCached580::stock_normal_boot(mq.mapping.address, 0);
    let args_len = gsp_args.write_le_bytes(&mut ws.scratch).ok_or(-22)?;
    if args_len != GSP_ARGUMENTS_CACHED_580_BYTES {
        return Err(-22);
    }
    unsafe { dma.write_backing(&gsp_args_buf.backing, 0, &ws.scratch[..args_len]) }
        .map_err(|e| e.0)?;
    let _ = dma.flush_backing(&gsp_args_buf.backing);

    if qprof.libos3 {
        // GB202 LIBOS 3: 7 bare-metal log rings (LOGINIT, LOGINTR, LOGRM, LOGMNOC, LOGDBG,
        // LOGROOT=4K, LOGKRNL) + RMARGS + zero terminator (288 B, zero-padded to 512 B).
        let log_intr = bd.log_intr_dma.as_ref().ok_or(-22)?;
        let log_mnoc = bd.log_mnoc_dma.as_ref().ok_or(-22)?;
        let log_dbg = bd.log_dbg_dma.as_ref().ok_or(-22)?;
        let log_root = bd.log_root_dma.as_ref().ok_or(-22)?;
        let log_krnl = bd.log_krnl_dma.as_ref().ok_or(-22)?;
        let logs: [(&DmaBuffer, u64); 7] = [
            (log_init, GSP_LOG_RING_BYTES),
            (log_intr, GSP_LOG_RING_BYTES),
            (log_rm, GSP_LOG_RING_BYTES),
            (log_mnoc, GSP_LOG_RING_BYTES),
            (log_dbg, GSP_LOG_RING_BYTES),
            (log_root, fsp_cot::LIBOS3_LOG_SPECS[5].bytes),
            (log_krnl, GSP_LOG_RING_BYTES),
        ];
        let mut log_pas = [0u64; fsp_cot::LIBOS3_LOG_COUNT];
        for (i, (log, sz)) in logs.iter().enumerate() {
            let n = write_libos_log_header_pages(&mut ws.scratch, log.mapping.address, *sz)
                .ok_or(-22)?;
            unsafe { dma.write_backing(&log.backing, 0, &ws.scratch[..n]) }.map_err(|e| e.0)?;
            let _ = dma.flush_backing(&log.backing);
            log_pas[i] = log.mapping.address;
        }
        zero_bytes_novec(&mut ws.scratch[..512]);
        let args_table_len = fsp_cot::encode_libos3_init_args(
            &log_pas,
            gsp_args_buf.mapping.address,
            &mut ws.scratch[..512],
        )
        .ok_or(-22)?;
        if args_table_len != fsp_cot::LIBOS3_INIT_ARGS_BYTES {
            return Err(-22);
        }
        unsafe { dma.write_backing(&libos_args_buf.backing, 0, &ws.scratch[..512]) }
            .map_err(|e| e.0)?;
        let _ = dma.flush_backing(&libos_args_buf.backing);
    } else {
        // _setupLogBufferBaremetal: put pointer + PTE array at the start of each log buffer; the init-arg
        // pa is PTE[0] (= buffer base for these contiguous buffers).
        for log in [log_init, log_rm] {
            let n = write_libos2_log_header(&mut ws.scratch, log.mapping.address).ok_or(-22)?;
            unsafe { dma.write_backing(&log.backing, 0, &ws.scratch[..n]) }.map_err(|e| e.0)?;
            let _ = dma.flush_backing(&log.backing);
        }

        // kgspSetupLibosInitArgs on a LIBOS2 chip: LOGINIT, LOGRM, then RMARGS (size of the 4 KiB
        // pGspArgumentsDescriptor).
        let entries = [
            LibosMemoryRegionInitArgument::new(
                *b"LOGINIT\0",
                log_init.mapping.address,
                LIBOS2_LOG_BUFFER_BYTES,
                LibosMemoryRegionKind::Contiguous,
                LibosMemoryRegionLoc::Sysmem,
            ),
            LibosMemoryRegionInitArgument::new(
                *b"LOGRM\0\0\0",
                log_rm.mapping.address,
                LIBOS2_LOG_BUFFER_BYTES,
                LibosMemoryRegionKind::Contiguous,
                LibosMemoryRegionLoc::Sysmem,
            ),
            LibosMemoryRegionInitArgument::new(
                *b"RMARGS\0\0",
                gsp_args_buf.mapping.address,
                GSP_ARGUMENTS_580_REGION_BYTES,
                LibosMemoryRegionKind::Contiguous,
                LibosMemoryRegionLoc::Sysmem,
            ),
        ];
        zero_bytes_novec(&mut ws.scratch[..256]);
        for (i, e) in entries.iter().enumerate() {
            let base = i * 32;
            wr_u64_le(&mut ws.scratch, base, e.id8);
            wr_u64_le(&mut ws.scratch, base + 8, e.pa);
            wr_u64_le(&mut ws.scratch, base + 16, e.size);
            ws.scratch[base + 24] = core::hint::black_box(e.kind);
            ws.scratch[base + 25] = core::hint::black_box(e.loc);
        }
        unsafe { dma.write_backing(&libos_args_buf.backing, 0, &ws.scratch[..256]) }
            .map_err(|e| e.0)?;
        let _ = dma.flush_backing(&libos_args_buf.backing);
    }

    let mut raw_pci = RawPciSysinfo::default();
    let sysinfo_ok = unsafe { nv_rs_pci_gsp_sysinfo(pci, &mut raw_pci) } == 0;
    let (pcie_link_speed, force_enable_gen2) = lookup_pcie_registry_overrides(&raw_pci);
    let (fhb_vendor, fhb_device) = lookup_fhb_vendor_device(pci);
    ws.pci_domain = raw_pci.domain;
    ws.pci_bus = raw_pci.bus as u16;
    ws.pci_slot = raw_pci.slot as u16;
    let sys_inputs = GspSystemInfo580Inputs {
        bar0_phys: raw_pci.bar0_phys,
        bar1_phys: raw_pci.bar1_phys,
        bar2_phys: raw_pci.bar2_phys,
        domain: raw_pci.domain,
        bus: raw_pci.bus,
        slot: raw_pci.slot,
        vendor: raw_pci.vendor,
        device: raw_pci.device,
        subvendor: raw_pci.subvendor,
        subdevice: raw_pci.subdevice,
        revision: raw_pci.revision,
        is_primary: raw_pci.is_primary != 0,
        bar0_64bit: raw_pci.bar0_64bit != 0,
        flr_supported: raw_pci.flr_supported != 0,
        link_cap: raw_pci.link_cap,
        pci_config_mirror_base: qprof.pci_config_mirror_base,
        pci_config_mirror_size: qprof.pci_config_mirror_size,
        max_user_va: raw_pci.max_user_va,
        upstream_address_valid: raw_pci.upstream_valid != 0,
        gpu_behind_bridge: raw_pci.behind_bridge != 0,
        upstream_l0s_unsupported: raw_pci.upstream_l0s_unsupported != 0,
        upstream_l1_unsupported: raw_pci.upstream_l1_unsupported != 0,
        total_vfs: raw_pci.total_vfs,
        first_vf_offset: raw_pci.first_vf_offset,
        vf_bar0: raw_pci.vf_bar0,
        vf_bar1: raw_pci.vf_bar1,
        vf_bar2: raw_pci.vf_bar2,
        vf_bar1_64bit: raw_pci.vf_bar1_64bit != 0,
        vf_bar2_64bit: raw_pci.vf_bar2_64bit != 0,
        notify_op_surface_pa: bd.notify_op_dma.as_ref().map_or(0, |b| b.mapping.address),
        sys_timer_offset_ns: qprof.sys_timer_offset_ns,
        clock_boost_supported: qprof.clock_boost_supported,
        hypervisor_type: if sysinfo_ok {
            Some(u32::from(raw_pci.hypervisor_type))
        } else {
            None
        },
        is_passthru: sysinfo_ok && raw_pci.is_passthru != 0,
        fhb_vendor,
        fhb_device,
        cl_force_gen2_enable: force_enable_gen2 == Some(1),
    };
    let sys_len = encode_gsp_system_info_580(&sys_inputs, &mut ws.tx_payload).ok_or(-22)?;
    enqueue_580_shared_rpc::<KernelSequencerHost<'_>>(
        None,
        dma,
        mq,
        shared_slice,
        &mut ws.scratch,
        next_seq,
        func::GSP_SET_SYSTEM_INFO,
        &ws.tx_payload[..sys_len],
        false,
    )
    .map_err(status_errno)?;

    let p2p_dyn_bar1 = crate::ga100_platform_hooks::evaluate_boot_p2p_and_log(
        pci,
        unsafe { nv_rs_dyn_bar1_p2p() },
        qprof.bar1_p2p_registry,
        family,
    );
    let reg_cfg = nv_rs_core::gpu::gsp_rpc::GspUnlockRegistryConfig {
        enable_resizable_bar: unsafe { crate::ga100_platform_hooks::nv_rs_enable_resizable_bar() },
        enable_dyn_bar1_p2p: p2p_dyn_bar1,
        unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
        disable_ecc: unsafe { nv_rs_disable_ecc() },
        pcie_link_speed,
        force_enable_gen2,
    };
    if let Ok(reg_len) =
        nv_rs_core::gpu::gsp_rpc::pack_unlock_registry(reg_cfg, &mut ws.tx_payload)
    {
        enqueue_580_shared_rpc::<KernelSequencerHost<'_>>(
            None,
            dma,
            mq,
            shared_slice,
            &mut ws.scratch,
            next_seq,
            func::SET_REGISTRY,
            &ws.tx_payload[..reg_len],
            false,
        )
        .map_err(status_errno)?;
    }

    let _ = dma.flush_backing(&mq.backing);
    Ok(())
}

/// Populates 615.71.09 MSGQ v2.0 shared memory, 184-byte `GSP_ARGUMENTS_CACHED` (with
/// `bindataArgs` pointing to `ucodes_tu10x.bin` Radix3), LIBOS2 log/args buffers, resets
/// `NV_PGSP_QUEUE_HEAD_0 = 0`, and encodes NVKV `SystemInfo` + unlock registry into `ws.tx_payload`.
#[inline(never)]
fn populate_615_boot_queues(
    pci: *mut c_void,
    host: &mut KernelSequencerHost<'_>,
    dma: &mut LinuxDma,
    bd: &GspBootDmaSet,
    ws: &mut GspWorkspace,
) -> Result<usize, i32> {
    use nv_rs_core::gpu::gsp_boot::{
        write_libos2_log_header, GSP_ARGUMENTS_580_REGION_BYTES, LIBOS2_LOG_BUFFER_BYTES,
    };
    let mq = bd.shared_mq_dma.as_ref().ok_or(-22)?;
    let gsp_args_buf = bd.gsp_args_dma.as_ref().ok_or(-22)?;
    let libos_args_buf = bd.libos_args_dma.as_ref().ok_or(-22)?;
    let log_init = bd.log_init_dma.as_ref().ok_or(-22)?;
    let log_rm = bd.log_rm_dma.as_ref().ok_or(-22)?;
    let r3_ucodes = bd.radix3_ucodes.as_ref().ok_or(-22)?;

    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_615_SHARED_BYTES) };
    if !init_shared_msgq_615(shared_slice, mq.mapping.address) {
        return Err(-22);
    }
    let _ = dma.flush_backing(&mq.backing);
    core::sync::atomic::fence(Ordering::Release);
    host.write32(NV_PGSP_QUEUE_HEAD_0, 0).map_err(status_errno)?;

    let gsp_args = GspArgumentsCached615::stock_normal_boot(
        mq.mapping.address,
        0,
        r3_ucodes.root_dma(),
        r3_ucodes.data_bytes(),
    );
    let args_len = gsp_args.write_le_bytes(&mut ws.scratch).ok_or(-22)?;
    if args_len != GSP_ARGUMENTS_CACHED_615_BYTES {
        return Err(-22);
    }
    unsafe { dma.write_backing(&gsp_args_buf.backing, 0, &ws.scratch[..args_len]) }
        .map_err(|e| e.0)?;
    let _ = dma.flush_backing(&gsp_args_buf.backing);

    for log in [log_init, log_rm] {
        let n = write_libos2_log_header(&mut ws.scratch, log.mapping.address).ok_or(-22)?;
        unsafe { dma.write_backing(&log.backing, 0, &ws.scratch[..n]) }.map_err(|e| e.0)?;
        let _ = dma.flush_backing(&log.backing);
    }

    let entries = [
        LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            log_init.mapping.address,
            LIBOS2_LOG_BUFFER_BYTES,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"LOGRM\0\0\0",
            log_rm.mapping.address,
            LIBOS2_LOG_BUFFER_BYTES,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
        LibosMemoryRegionInitArgument::new(
            *b"RMARGS\0\0",
            gsp_args_buf.mapping.address,
            GSP_ARGUMENTS_580_REGION_BYTES,
            LibosMemoryRegionKind::Contiguous,
            LibosMemoryRegionLoc::Sysmem,
        ),
    ];
    zero_bytes_novec(&mut ws.scratch[..256]);
    for (i, e) in entries.iter().enumerate() {
        let base = i * 32;
        wr_u64_le(&mut ws.scratch, base, e.id8);
        wr_u64_le(&mut ws.scratch, base + 8, e.pa);
        wr_u64_le(&mut ws.scratch, base + 16, e.size);
        ws.scratch[base + 24] = core::hint::black_box(e.kind);
        ws.scratch[base + 25] = core::hint::black_box(e.loc);
    }
    unsafe { dma.write_backing(&libos_args_buf.backing, 0, &ws.scratch[..256]) }
        .map_err(|e| e.0)?;
    let _ = dma.flush_backing(&libos_args_buf.backing);

    let mut raw_pci = RawPciSysinfo::default();
    let sysinfo_ok = unsafe { nv_rs_pci_gsp_sysinfo(pci, &mut raw_pci) } == 0;
    let (pcie_link_speed, force_enable_gen2) = lookup_pcie_registry_overrides(&raw_pci);
    let (fhb_vendor, fhb_device) = lookup_fhb_vendor_device(pci);
    ws.pci_domain = raw_pci.domain;
    ws.pci_bus = raw_pci.bus as u16;
    ws.pci_slot = raw_pci.slot as u16;
    let sys_inputs = GspSystemInfo580Inputs {
        bar0_phys: raw_pci.bar0_phys,
        bar1_phys: raw_pci.bar1_phys,
        bar2_phys: raw_pci.bar2_phys,
        domain: raw_pci.domain,
        bus: raw_pci.bus,
        slot: raw_pci.slot,
        vendor: raw_pci.vendor,
        device: raw_pci.device,
        subvendor: raw_pci.subvendor,
        subdevice: raw_pci.subdevice,
        revision: raw_pci.revision,
        is_primary: raw_pci.is_primary != 0,
        bar0_64bit: raw_pci.bar0_64bit != 0,
        flr_supported: raw_pci.flr_supported != 0,
        link_cap: raw_pci.link_cap,
        pci_config_mirror_base: 0x0008_8000,
        pci_config_mirror_size: 0x0000_1000,
        max_user_va: raw_pci.max_user_va,
        upstream_address_valid: raw_pci.upstream_valid != 0,
        gpu_behind_bridge: raw_pci.behind_bridge != 0,
        upstream_l0s_unsupported: raw_pci.upstream_l0s_unsupported != 0,
        upstream_l1_unsupported: raw_pci.upstream_l1_unsupported != 0,
        total_vfs: raw_pci.total_vfs,
        first_vf_offset: raw_pci.first_vf_offset,
        vf_bar0: raw_pci.vf_bar0,
        vf_bar1: raw_pci.vf_bar1,
        vf_bar2: raw_pci.vf_bar2,
        vf_bar1_64bit: raw_pci.vf_bar1_64bit != 0,
        vf_bar2_64bit: raw_pci.vf_bar2_64bit != 0,
        notify_op_surface_pa: bd.notify_op_dma.as_ref().map_or(0, |b| b.mapping.address),
        // 580-only GspSystemInfo fields that encode_gsp_system_info_615 does not read.
        sys_timer_offset_ns: 0,
        clock_boost_supported: false,
        hypervisor_type: if sysinfo_ok {
            Some(u32::from(raw_pci.hypervisor_type))
        } else {
            None
        },
        is_passthru: sysinfo_ok && raw_pci.is_passthru != 0,
        fhb_vendor,
        fhb_device,
        cl_force_gen2_enable: force_enable_gen2 == Some(1),
    };
    // 615.71.09 boots only GA100 (boot_tu102_ga100), whose BAR1 P2P registry path the
    // host-bridge policy covers.
    let p2p_dyn_bar1 = crate::ga100_platform_hooks::evaluate_boot_p2p_and_log(
        pci,
        unsafe { nv_rs_dyn_bar1_p2p() },
        BootQueueProfile::ga100_libos2().bar1_p2p_registry,
        ArchFamily::Ampere,
    );
    let reg_cfg = nv_rs_core::gpu::gsp_rpc::GspUnlockRegistryConfig {
        enable_resizable_bar: unsafe { crate::ga100_platform_hooks::nv_rs_enable_resizable_bar() },
        enable_dyn_bar1_p2p: p2p_dyn_bar1,
        unpriv_profiling: unsafe { nv_rs_unpriv_profiling() },
        disable_ecc: unsafe { nv_rs_disable_ecc() },
        pcie_link_speed,
        force_enable_gen2,
    };
    let nvkv_len = encode_gsp_system_info_615(&sys_inputs, reg_cfg, &mut ws.tx_payload)
        .map_err(|_| -22)?;
    Ok(nvkv_len)
}

#[inline(never)]
fn lookup_fhb_vendor_device(pci: *mut c_void) -> (u16, u16) {
    let mut topo = crate::ga100_platform_hooks::RawP2pTopo::default();
    if unsafe { nv_rs_pci_lease_p2p_topology(pci, &mut topo) } == 0 {
        (topo.host_vendor, topo.host_device)
    } else {
        (0, 0)
    }
}

#[inline(never)]
fn lookup_pcie_registry_overrides(raw_pci: &RawPciSysinfo) -> (Option<u32>, Option<u32>) {
    let mut global = core::ptr::null();
    let mut per_device = core::ptr::null();
    let _ = unsafe { nv_rs_registry_msi_options(&mut global, &mut per_device) };
    let global = if global.is_null() {
        &[][..]
    } else {
        unsafe { core::ffi::CStr::from_ptr(global).to_bytes() }
    };
    let per_device = if per_device.is_null() {
        &[][..]
    } else {
        unsafe { core::ffi::CStr::from_ptr(per_device).to_bytes() }
    };
    let dev = nv_rs_core::gpu::gv100::load::access::PciAddress {
        domain: raw_pci.domain,
        bus: raw_pci.bus as u8,
        slot: raw_pci.slot as u8,
        function: 0,
    };
    (
        nv_rs_core::gpu::msix::lookup_registry_dword(b"rmpcielinkspeed", global, per_device, dev),
        nv_rs_core::gpu::msix::lookup_registry_dword(b"rmforceenablegen2", global, per_device, dev),
    )
}

#[inline(never)]
fn query_615_intr_kernel_table<H: Gsp615Host>(
    host_615: &mut H,
    shared_slice: &mut [u8],
    ws: &mut GspWorkspace,
) {
    let h_client = ws.static_info_580.h_internal_client;
    let h_subdev = ws.static_info_580.h_internal_subdevice;
    if h_client == 0 || h_subdev == 0 {
        return;
    }
    let Ok(len) = ga100_intr::encode_get_kernel_table_request(&mut ws.tx_payload) else {
        return;
    };
    let ctrl_res = ws.rpc_615.gsp_rm_control(
        host_615,
        shared_slice,
        &mut ws.rx_frame,
        h_client,
        h_subdev,
        ga100_intr::NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE,
        RMAPI_RPC_FLAGS_NONE,
        &mut ws.tx_payload[..len],
    );
    match ctrl_res {
        Ok(NvStatus::OK) => {
            if ga100_intr::decode_get_kernel_table_reply_into(
                &ws.tx_payload[..len],
                &mut ws.intr_table,
            )
            .is_ok()
            {
                ws.intr_table_valid = true;
            }
        }
        Ok(_) | Err(_) => {
            ws.intr_table_valid = false;
        }
    }
}

/// Executes the 615.71.09 GA100 post-Booter handshake: links the MSGQ v2.0 status queue,
/// runs synchronous `GMCAPI_CMD_GSP_INIT` (servicing any `EXEC_GENERIC_BOOTLOADER` requests),
/// frees `radix3_ucodes`, and queries `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE`.
#[inline(never)]
fn wait_615_init_and_handshake(
    host: &mut KernelSequencerHost<'_>,
    dma: &mut LinuxDma,
    bd: &mut GspBootDmaSet,
    ws: &mut GspWorkspace,
    nvkv_req_len: usize,
    timeout_ms: u32,
) -> Result<RingIndices, NvStatus> {
    let mq = bd.shared_mq_dma.as_ref().ok_or(NvStatus::INVALID_ARGUMENT)?;
    if bd.shared_mq_ptr.is_null() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_615_SHARED_BYTES) };
    let timeout_us = timeout_ms.saturating_mul(1000);
    ws.rpc_615.reset_in_place(timeout_us);
    {
        let mut host_615 = KernelGsp580Host {
            inner: host,
            dma: &*dma,
            mq,
        };
        ws.rpc_615
            .link_status_queue(&mut host_615, shared_slice, 4_000_000)?;
        ws.rpc_615.gsp_init(
            &mut host_615,
            shared_slice,
            &mut ws.rx_frame,
            &ws.tx_payload[..nvkv_req_len],
            &mut ws.static_info_580,
            &mut ws.static_ext_615,
        )?;
        ws.static_info_valid = true;
        ws.rpc_615.timeout_us = RPC_WAIT_TIMEOUT_US;
        query_615_intr_kernel_table(&mut host_615, shared_slice, ws);
        query_615_memsys_ecc_enabled(&mut host_615, shared_slice, ws);
    }
    if let Some(r3) = bd.radix3_ucodes.take() {
        dma.free_radix3(r3);
    }
    let mut idx = RingIndices::new(GSP_RING_PAGES);
    idx.next_seq = ws.rpc_615.rpc_seq;
    Ok(idx)
}

/// Executes the stock 580.178.04 post-`GSP_INIT_DONE` RPC sequence (`kernel_gsp.c:4262-4276`):
/// `SET_GUEST_SYSTEM_INFO` (`0x01`), `SET_GUEST_SYSTEM_INFO_EXT` (`0x40`), and
/// `GET_GSP_STATIC_INFO` (`0x41`, `0x700` bytes into `ws.static_info_580`).
///
/// Does not send `GSP_INIT_POST_OBJGPU` (`0x4a`), which is deprecated and unused in 580.178.04.
#[inline(never)]
fn run_580_post_init_handshake(
    host: &mut KernelSequencerHost<'_>,
    dma: &LinuxDma,
    bd: &GspBootDmaSet,
    ws: &mut GspWorkspace,
    next_seq: &mut u32,
) -> Result<(), NvStatus> {
    let mq = bd.shared_mq_dma.as_ref().ok_or(NvStatus::INVALID_ARGUMENT)?;
    if bd.shared_mq_ptr.is_null() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    let mut host_580 = KernelGsp580Host {
        inner: host,
        dma,
        mq,
    };
    ws.rpc_580.post_init_handshake(
        &mut host_580,
        shared_slice,
        &mut ws.rx_frame,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        ws.pci_domain,
        ws.pci_bus,
        ws.pci_slot,
        &mut ws.static_info_580,
    )?;
    ws.static_info_valid = true;
    query_580_intr_kernel_table(&mut host_580, shared_slice, ws);
    query_580_memsys_ecc_enabled(&mut host_580, shared_slice, ws);
    *next_seq = ws.rpc_580.tx_elem_seq;
    Ok(())
}

/// Queries `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`) after
/// `GET_GSP_STATIC_INFO` using `(hInternalClient, hInternalSubdevice)` and decodes the
/// dynamic GA100 stall/non-stall interrupt vector table in place into `ws.intr_table`.
#[inline(never)]
fn query_580_intr_kernel_table<H: Gsp580Host>(
    host_580: &mut H,
    shared_slice: &mut [u8],
    ws: &mut GspWorkspace,
) {
    let h_client = ws.static_info_580.h_internal_client;
    let h_subdev = ws.static_info_580.h_internal_subdevice;
    if h_client == 0 || h_subdev == 0 {
        return;
    }
    let Ok(len) = ga100_intr::encode_get_kernel_table_request(&mut ws.tx_payload) else {
        return;
    };
    let ctrl_res = ws.rpc_580.gsp_rm_control(
        host_580,
        shared_slice,
        &mut ws.rx_frame,
        h_client,
        h_subdev,
        ga100_intr::NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE,
        RMAPI_RPC_FLAGS_NONE,
        &mut ws.tx_payload[..len],
    );
    match ctrl_res {
        Ok(NvStatus::OK) => {
            if ga100_intr::decode_get_kernel_table_reply_into(
                &ws.tx_payload[..len],
                &mut ws.intr_table,
            )
            .is_ok()
            {
                ws.intr_table_valid = true;
            }
        }
        Ok(_) | Err(_) => {
            ws.intr_table_valid = false;
        }
    }
}

/// Queries `NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG` (`0x2080_0a1c`, 40 bytes)
/// on GA100 (580 ABI) to record GSP-RM `bEnabledEccFBPA` into `ws.fb_ecc_enabled`.
/// Fails closed (`false`) on non-GA100 GPUs or any RPC error.
#[inline(never)]
fn query_580_memsys_ecc_enabled<H: Gsp580Host>(
    host_580: &mut H,
    shared_slice: &mut [u8],
    ws: &mut GspWorkspace,
) {
    use nv_rs_core::gpu::ga100_platform::{
        decode_memsys_static_config_fbpa_ecc, is_ga100_boot0,
        NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG,
        NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES, NV_PMC_BOOT_0,
    };
    ws.fb_ecc_enabled = false;
    let boot0 = host_580.read32(NV_PMC_BOOT_0).unwrap_or(0);
    if !is_ga100_boot0(boot0) {
        return;
    }
    let h_client = ws.static_info_580.h_internal_client;
    let h_subdev = ws.static_info_580.h_internal_subdevice;
    let len = NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES;
    if h_client == 0 || h_subdev == 0 || ws.tx_payload.len() < len {
        return;
    }
    let mut i = 0usize;
    while i < len {
        ws.tx_payload[i] = core::hint::black_box(0u8);
        i += 1;
    }
    let ctrl_res = ws.rpc_580.gsp_rm_control(
        host_580,
        shared_slice,
        &mut ws.rx_frame,
        h_client,
        h_subdev,
        NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG,
        RMAPI_RPC_FLAGS_NONE,
        &mut ws.tx_payload[..len],
    );
    if let Ok(NvStatus::OK) = ctrl_res {
        ws.fb_ecc_enabled = decode_memsys_static_config_fbpa_ecc(&ws.tx_payload[..len]);
    }
}

/// Queries `NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG` (`0x2080_0a1c`, 40 bytes)
/// on GA100 (615 ABI) to record GSP-RM `bEnabledEccFBPA` into `ws.fb_ecc_enabled`.
/// Fails closed (`false`) on non-GA100 GPUs or any RPC error.
#[inline(never)]
fn query_615_memsys_ecc_enabled<H: Gsp615Host>(
    host_615: &mut H,
    shared_slice: &mut [u8],
    ws: &mut GspWorkspace,
) {
    use nv_rs_core::gpu::ga100_platform::{
        decode_memsys_static_config_fbpa_ecc, is_ga100_boot0,
        NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG,
        NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES, NV_PMC_BOOT_0,
    };
    ws.fb_ecc_enabled = false;
    let boot0 = host_615.read32(NV_PMC_BOOT_0).unwrap_or(0);
    if !is_ga100_boot0(boot0) {
        return;
    }
    let h_client = ws.static_info_580.h_internal_client;
    let h_subdev = ws.static_info_580.h_internal_subdevice;
    let len = NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_BYTES;
    if h_client == 0 || h_subdev == 0 || ws.tx_payload.len() < len {
        return;
    }
    let mut i = 0usize;
    while i < len {
        ws.tx_payload[i] = core::hint::black_box(0u8);
        i += 1;
    }
    let ctrl_res = ws.rpc_615.gsp_rm_control(
        host_615,
        shared_slice,
        &mut ws.rx_frame,
        h_client,
        h_subdev,
        NV2080_CTRL_CMD_INTERNAL_MEMSYS_GET_STATIC_CONFIG,
        RMAPI_RPC_FLAGS_NONE,
        &mut ws.tx_payload[..len],
    );
    if let Ok(NvStatus::OK) = ctrl_res {
        ws.fb_ecc_enabled = decode_memsys_static_config_fbpa_ecc(&ws.tx_payload[..len]);
    }
}

/// Programs a Static BAR1 1:1 2 MiB identity GMMU V2 page table (`PTE_KIND = 0x06`, covering
/// `[0, fb_length)` capped at 128 GiB) in DMA memory stored inside `GspBootDmaSet::bar1_pt_dma`,
/// publishes its root PDE3[0] entry via `UPDATE_BAR_PDE` (`70`, `Bar1`, shift `47`), and flushes
/// BAR1 HUBTLB via `INVALIDATE_TLB` (`200`).
/// Returns whether direct 1:1 physical BAR1 mode should be bound during Static BAR1 setup.
///
/// Full-VRAM ReBAR (`bar1_bytes >= fb_bytes`) always uses physical mode. On GA100 (`!split_bar1`),
/// 80 GiB SKUs with a 64 GiB BAR1 (e.g. CMP 170HX 80 GiB `0x20c2`) also bind physical 1:1 BAR1
/// for `[0, 64 GiB)`: CPU BAR1 accesses stay clamped to `bar1_bytes`, while `bar1_physical = true`
/// lets the CE scrubber initialize and scrub the full 80 GiB VRAM.
#[inline]
pub(crate) fn should_bind_physical_bar1(split_bar1: bool, bar1_bytes: u64, fb_bytes: u64) -> bool {
    bar1_bytes > 0 && (bar1_bytes >= fb_bytes || (!split_bar1 && bar1_bytes >= (64u64 << 30)))
}

#[inline(never)]
fn setup_580_static_bar1(
    pci: *mut c_void,
    host: &mut KernelSequencerHost<'_>,
    dma: &mut LinuxDma,
    bd: &mut GspBootDmaSet,
    ws: &mut GspWorkspace,
    next_seq: &mut u32,
) {
    use nv_rs_core::gpu::gsp_cuda_mem_580::{
        ga100_mmio_invalidate_tlb, UpdateBarPdeType, MMU_INVALIDATE_BAR1_HUBTLB,
    };
    use nv_rs_core::uvm::{mmu_v2, va_space::Protection};

    const PAGE_4K: u64 = 0x1000;
    const PAGE_2M: u64 = 0x20_0000;
    const MAX_STATIC_BAR1_FB: u64 = 128u64 << 30;

    use nv_rs_core::gpu::chip_arch::{
        self, bar1_block_bind_physical, bar1_block_read, bar1_block_restore,
        pramin_write_u64_verified, uflush_l2_and_fb, ArchFamily,
    };

    const NV_XVE_RESIZE_BAR1_CTRL: u32 = 0x0008_8bc0;

    let fb_bytes = ws.static_info_580.fb_length.max(ws.ga100_ext_fb_plan.effective_usable_fb_bytes).min(MAX_STATIC_BAR1_FB);
    if fb_bytes == 0 || bd.shared_mq_ptr.is_null() || bd.shared_mq_dma.is_none() {
        return;
    }
    let boot0 = host.read32(0x0000_0000).unwrap_or(0);
    let boot42 = host.read32(0x0000_0a00).unwrap_or(0);
    let family = BootId::decode(boot0, boot42)
        .arch_family()
        .or_else(|| ArchFamily::from_boot42_arch(((boot0 >> 3) & 0x20) | ((boot0 >> 24) & 0x1f)));
    let split_bar1 = family.is_some_and(ArchFamily::uses_split_bar1_and_xal_pramin);

    ws.static_bar1_ready = false;
    ws.saved_bar1_block = 0;
    ws.saved_bar1_block_hi = 0;
    ws.saved_bar1_block_valid = false;
    ws.bar1_split_reg = split_bar1;
    ws.bar1_physical = false;

    let mut sysinfo = RawPciSysinfo::default();
    let _ = unsafe { nv_rs_pci_gsp_sysinfo(pci, &mut sysinfo) };
    // GA100/AD10x Bug 3249028 WAR (kern_bus_ga100.c:1487): verify XVE_RESIZE_BAR1_CTRL matches
    // Linux BAR1. Skip on Hopper/Blackwell where NV_XVE (0x0008_8BC0) is removed.
    let (xve_before, mut xve_after) = if split_bar1 {
        (0u32, 0u32)
    } else {
        let xb = host.read32(NV_XVE_RESIZE_BAR1_CTRL).unwrap_or(0);
        let mut xa = xb;
        if sysinfo.bar1_bytes >= (64u64 << 20) && sysinfo.bar1_bytes.is_power_of_two() {
            let want_idx = (sysinfo.bar1_bytes >> 20).trailing_zeros();
            if (6..=19).contains(&want_idx) && ((xb >> 8) & 0x1f) != want_idx {
                let fixed = (xb & !(0x1f << 8)) | (want_idx << 8);
                let _ = host.write32(NV_XVE_RESIZE_BAR1_CTRL, fixed);
                xa = host.read32(NV_XVE_RESIZE_BAR1_CTRL).unwrap_or(fixed);
            }
        }
        (xb, xa)
    };
    let _ = &mut xve_after;

    // ReBAR direct physical mode (kern_bus_tu102.c:276 / kern_bus_gh100.c:2787-2855): bind 1:1
    // physical VIDMEM mode when BAR1 covers all of VRAM, or on GA100 (!split_bar1) when BAR1 is
    // at least 64 GiB (e.g. 80 GiB CMP 170HX 0x20c2 with a 64 GiB BAR1): CPU BAR1 accesses stay
    // clamped to bar1_bytes while bar1_physical lets CE scrub cover all 80 GiB.
    let vf_bar1_saved = bar1_block_read(host, split_bar1);
    let vf_bar1_blk = vf_bar1_saved.map_or(0, |(lo, _)| lo);
    if let Some((saved_lo, saved_hi)) = vf_bar1_saved {
        if should_bind_physical_bar1(split_bar1, sysinfo.bar1_bytes, fb_bytes) {
            let (phys_ok, bar1_blk_after, _bar1_blk_hi_after) =
                bar1_block_bind_physical(host, split_bar1);
            if phys_ok {
                let _ = ga100_mmio_invalidate_tlb(host, MMU_INVALIDATE_BAR1_HUBTLB);
                ws.saved_bar1_block = saved_lo;
                ws.saved_bar1_block_hi = saved_hi;
                ws.saved_bar1_block_valid = true;
                ws.static_bar1_ready = true;
                ws.bar1_physical = true;
                ws.bar1_phys = sysinfo.bar1_phys;
                ws.bar1_bytes = sysinfo.bar1_bytes;
                extern "C" {
                    fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
                }
                unsafe {
                    nv_rs_gsp_diag(
                        0x0070,
                        (2u64 << 32) | u64::from(xve_before),
                        ws.static_info_580.bar1_pde_base,
                        (u64::from(saved_lo) << 32) | u64::from(bar1_blk_after),
                        sysinfo.bar1_bytes,
                    );
                }
                note(pci, NOTE_GSP_BAR1_PDE, 0);
                return;
            }
            // Hardware did not accept physical mode; restore prior BAR1 block and fall back to virtual.
            bar1_block_restore(host, split_bar1, vf_bar1_saved);
        }
    }

    // Virtual fallback below builds a 5-level MMU V2 PDE3/PDE2/PDE1/PDE0 table (shift 47);
    // never program V2 page tables into a Hopper/Blackwell 6-level MMU V3 BAR1 instance block.
    if split_bar1 {
        note(pci, NOTE_GSP_BAR1_PDE, 0x8000_0056);
        return;
    }

    let num_2m = fb_bytes.div_ceil(PAGE_2M);
    let num_pde0 = num_2m.div_ceil(256);
    let total_pages = 2u64.saturating_add(num_pde0);
    let total_bytes = total_pages.saturating_mul(PAGE_4K);
    let buf = match DmaBuffer::allocate(dma, total_bytes) {
        Ok(b) => b,
        Err(_) => {
            note(pci, NOTE_GSP_BAR1_PDE, 0x8000_0051);
            return;
        }
    };
    let base_dma = buf.mapping.address;
    let pde2_dma = base_dma;
    let pde1_dma = base_dma + PAGE_4K;

    // Build PDE2, PDE1, and PDE0 tables using heap-resident ws.tx_payload[..4096] (zero stack).
    let page = &mut ws.tx_payload[..0x1000];
    // Page 0: PDE2 (entry 0 covers [0, 256 GiB) -> PDE1)
    zero_bytes_novec(page);
    wr_u64_le(page, 0, mmu_v2::make_single_pde(pde1_dma, false));
    if unsafe { dma.write_backing(&buf.backing, 0, page) }.is_err() {
        buf.release(dma);
        note(pci, NOTE_GSP_BAR1_PDE, 0x8000_001e);
        return;
    }

    // Page 1: PDE1 (entry i covers [i*512 MiB, (i+1)*512 MiB) -> PDE0[i])
    zero_bytes_novec(page);
    let mut i = 0u64;
    while i < num_pde0 {
        let pde0_dma = base_dma + (2 + i) * PAGE_4K;
        wr_u64_le(page, (i as usize) * 8, mmu_v2::make_single_pde(pde0_dma, false));
        i += 1;
    }
    if unsafe { dma.write_backing(&buf.backing, PAGE_4K, page) }.is_err() {
        buf.release(dma);
        note(pci, NOTE_GSP_BAR1_PDE, 0x8000_001e);
        return;
    }

    // Pages 2..2+num_pde0: PDE0 tables (256 x 16B Dual-PDE slots; low 8B = 2 MiB huge-page PTE)
    let mut i = 0u64;
    while i < num_pde0 {
        zero_bytes_novec(page);
        let mut j = 0u64;
        while j < 256 {
            let idx_2m = i * 256 + j;
            if idx_2m >= num_2m {
                break;
            }
            let phys = idx_2m * PAGE_2M;
            let pte = mmu_v2::make_pte_4k_kind(
                phys,
                true,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_MEMORY_TURING,
            );
            wr_u64_le(page, (j as usize) * 16, pte);
            j += 1;
        }
        if unsafe { dma.write_backing(&buf.backing, (2 + i) * PAGE_4K, page) }.is_err() {
            buf.release(dma);
            note(pci, NOTE_GSP_BAR1_PDE, 0x8000_001e);
            return;
        }
        i += 1;
    }
    let _ = dma.flush_backing(&buf.backing);

    let pde3_entry = mmu_v2::make_single_pde(pde2_dma, false);
    let bar1_pdb = ws.static_info_580.bar1_pde_base;
    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    let mq = match bd.shared_mq_dma.as_ref() {
        Some(m) => m,
        None => {
            buf.release(dma);
            return;
        }
    };
    let mut host_580 = KernelGsp580Host {
        inner: host,
        dma,
        mq,
    };
    ws.static_bar1_ready = false;
    let upd_res = if gsp_abi() == GspAbiVersion::R615 {
        ws.rpc_615.update_bar_pde(
            &mut host_580,
            shared_slice,
            &mut ws.rx_frame,
            UpdateBarPdeType::Bar1,
            pde3_entry,
            47,
        )
    } else {
        ws.rpc_580.update_bar_pde(
            &mut host_580,
            shared_slice,
            &mut ws.rx_frame,
            UpdateBarPdeType::Bar1,
            pde3_entry,
            47,
        )
    };
    let mut patched_ok = matches!(upd_res, Ok(NvStatus::OK));
    if !patched_ok && chip_arch::encode_pramin_bar0_window(family, bar1_pdb).is_some() {
        // P0-8: Patch pGSCI->bar1PdeBase directly in FB via architecture PRAMIN BAR0 window
        // (NV_XAL_EP_BAR0_WINDOW 0x0010_FD40 on Hopper/Blackwell; NV_PBUS_BAR0_WINDOW 0x1700 on GA100/Ada).
        patched_ok = pramin_write_u64_verified(host_580.inner, family, bar1_pdb, pde3_entry);
    }

    if patched_ok {
        // Flush L2 dirty + FB flush so PRAMIN PDE3[0] write is globally visible before bind/TLB.
        let flush_res = uflush_l2_and_fb(host_580.inner, boot42, split_bar1);
        // Re-bind BAR1 instance block so HOST/PBUS re-fetches BAR1 VAS state.
        bar1_block_restore(host_580.inner, split_bar1, vf_bar1_saved);
        // Bare-metal GA100 invalidates both full MMU TLB and BAR1 HUBTLB via BAR0 0x00B8_30B0.
        let _ = ga100_mmio_invalidate_tlb(
            host_580.inner,
            nv_rs_core::gpu::gsp_cuda_mem_580::MMU_INVALIDATE_ALL_TLB,
        );
        let tlb_res = ga100_mmio_invalidate_tlb(host_580.inner, MMU_INVALIDATE_BAR1_HUBTLB);
        extern "C" {
            fn nv_rs_gsp_diag(tag: u32, a: u64, b: u64, c: u64, d: u64);
        }
        unsafe {
            nv_rs_gsp_diag(
                0x0070,
                (u64::from(matches!(upd_res, Ok(NvStatus::OK)) as u32) << 32) | u64::from(xve_before),
                bar1_pdb,
                (u64::from(vf_bar1_blk) << 32) | u64::from(xve_after),
                pde2_dma,
            );
        }
        *next_seq = ws.rpc_580.tx_elem_seq;
        if flush_res == chip_arch::EvictStatus::Ok && matches!(tlb_res, Ok(NvStatus::OK)) {
            ws.static_bar1_ready = true;
            bd.bar1_pt_dma = Some(buf);
            note(pci, NOTE_GSP_BAR1_PDE, 0);
        } else {
            buf.release(dma);
            let note_val = match tlb_res {
                Ok(s) => 0x4000_0000 | s.0,
                Err(e) => 0x8000_0000 | e.0,
            };
            note(pci, NOTE_GSP_BAR1_PDE, note_val);
        }
    } else {
        *next_seq = ws.rpc_580.tx_elem_seq;
        buf.release(dma);
        let note_val = match upd_res {
            Ok(st) => st.0,
            Err(e) => 0x8000_0000 | e.0,
        };
        note(pci, NOTE_GSP_BAR1_PDE, note_val);
    }
}

#[inline(never)]
fn wait_580_init_and_handshake(
    pci: *mut c_void,
    host: &mut KernelSequencerHost<'_>,
    dma: &mut LinuxDma,
    bd: &mut GspBootDmaSet,
    ws: &mut GspWorkspace,
    next_seq: &mut u32,
    max_poll_iters: u32,
    post_init_rpcs: bool,
) -> Result<(RingIndices, u32), NvStatus> {
    let mq = bd.shared_mq_dma.as_ref().ok_or(NvStatus::INVALID_ARGUMENT)?;
    if bd.shared_mq_ptr.is_null() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let shared_slice =
        unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    ws.rpc_580.reset_in_place(*next_seq, 0, 0, RPC_WAIT_TIMEOUT_US);
    ws.static_info_valid = false;
    ws.static_bar1_ready = false;
    ws.bar1_physical = false;
    let mut init_done = false;
    let pstart = MSG_ELEM_HEADER_BYTES + RPC_HEADER_BYTES;
    for iter in 0..max_poll_iters {
        match recv_580_shared_rpc(dma, mq, shared_slice, &mut ws.rx_frame)? {
            Some((elem_seq, rpc, plen)) => {
                ws.rpc_580.rx_elem_seq = elem_seq.wrapping_add(1);
                let payload = &ws.rx_frame[pstart..pstart + plen];
                note(pci, NOTE_GSP_EVENT, rpc.function);
                note(pci, NOTE_GSP_EVENT_LEN, rpc.length);
                note(pci, NOTE_GSP_EVENT_RESULT, rpc.rpc_result);
                if rpc.function == event::GSP_RUN_CPU_SEQUENCER {
                    let mut failed_poll = None;
                    let ran = nv_rs_core::gpu::gsp_sequencer::execute_rpc_sequencer_observed(
                        host,
                        payload,
                        &mut |_, poll| {
                            if poll.status != NvStatus::OK {
                                failed_poll = Some(*poll);
                            }
                        },
                    );
                    match ran {
                        Ok(ran) => {
                            ws.rpc_580.sequencer_cmds_executed =
                                ws.rpc_580.sequencer_cmds_executed.saturating_add(ran);
                        }
                        Err(st) => {
                            note(pci, NOTE_GSP_SEQ_FAIL, st.0);
                            if payload.len() >= 8 {
                                note(pci, NOTE_GSP_SEQ_SIZE, rd_u32_le(payload, 0));
                                note(pci, NOTE_GSP_SEQ_INDEX, rd_u32_le(payload, 4));
                            }
                            note(pci, NOTE_GSP_SEQ_CMDS, ws.rpc_580.sequencer_cmds_executed);
                            if let Some(poll) = failed_poll {
                                note_seq_poll_fail(pci, &poll);
                            }
                            return Err(st);
                        }
                    }
                } else if rpc.function == event::GSP_POST_NOCAT_RECORD {
                    if let Ok(rec) = GspPostNocatRecord::decode(payload) {
                        ws.rpc_580.last_nocat = Some(rec);
                    }
                    ws.rpc_580.nocat_records_seen =
                        ws.rpc_580.nocat_records_seen.saturating_add(1);
                } else if rpc.function == event::OS_ERROR_LOG {
                    if payload.len() >= 0x11 {
                        note(pci, NOTE_GSP_OS_ERROR, rd_u32_le(payload, 0));
                        let text = &payload[0x10..payload.len().min(0x110)];
                        unsafe { nv_rs_bringup_text(pci, text.as_ptr(), text.len() as u32) };
                    }
                    if let Ok(err) = nv_rs_core::gpu::gsp_rpc_580::OsErrorLog580::decode(payload) {
                        ws.rpc_580.last_os_error = Some(err);
                    }
                    ws.rpc_580.os_error_logs_seen =
                        ws.rpc_580.os_error_logs_seen.saturating_add(1);
                } else if rpc.function == event::GSP_INIT_DONE {
                    // `kgspWaitForRmInitDone`: the event carries GSP-RM's init status.
                    if rpc.rpc_result != 0 {
                        return Err(NvStatus(rpc.rpc_result));
                    }
                    init_done = true;
                    break;
                }
            }
            None => {
                // 200 quick polls, then one per millisecond (the host sleeps for those).
                host.delay_us(if iter < 200 { 10 } else { 1_000 });
            }
        }
    }
    if !init_done {
        return Err(NvStatus(0x65));
    }
    if post_init_rpcs {
        run_580_post_init_handshake(host, dma, bd, ws, next_seq)?;
        setup_580_static_bar1(pci, host, dma, bd, ws, next_seq);
    }
    let mut idx = RingIndices::new(GSP_RING_PAGES);
    idx.next_seq = *next_seq;
    Ok((idx, ws.rpc_580.sequencer_cmds_executed))
}

/// Generic early RISC-V bootstrap for the families that do not boot through SEC2 Booter here.
#[inline(never)]
fn launch_gsp_booter_hook(
    host: &mut KernelSequencerHost<'_>,
    handoff: &GspBooterHandoff,
) -> Result<(), NvStatus> {
    if matches!(
        handoff.boot_id.arch_family(),
        Some(ArchFamily::Hopper | ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin)
    ) {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let boot_class = nv_rs_core::gpu::gsp_boot::GspBootstrapClass::from_fw_family(handoff.fw_family)
        .ok_or(NvStatus::NOT_SUPPORTED)?;
    let boot_args = nv_rs_core::gpu::gsp_boot::GspRiscvBootstrapArgs {
        class: boot_class,
        wpr_meta_dma: handoff.wpr_meta_dma,
        libos_args_dma: handoff.libos_args_dma,
        bootloader_dma: handoff.wpr_meta_dma,
        bootloader_code_offset: 0,
        bootloader_data_offset: 0,
        bootloader_manifest_offset: 0,
        os_version: 0,
        cc_scratch_val: 0,
    };
    nv_rs_core::gpu::gsp_boot::bootstrap_riscv_os_early(host, &boot_args)
}

#[inline]
fn note(pci: *mut c_void, code: u32, value: u32) {
    unsafe { nv_rs_bringup_note(pci, code, value) };
}

#[inline]
fn status_note(result: Result<(), NvStatus>) -> u32 {
    match result {
        Ok(()) => 0,
        Err(s) => 0x8000_0000 | s.0,
    }
}

/// Notes the REG_POLL that failed a sequencer buffer (`NOTE_GSP_SEQ_POLL_FAIL`).
#[inline(never)]
fn note_seq_poll_fail(pci: *mut c_void, p: &nv_rs_core::gpu::gsp_sequencer::RegPollReport) {
    let fields = [
        p.cmd_ordinal,
        p.addr,
        p.mask,
        p.val,
        p.timeout_us,
        p.error,
        p.last,
        p.reads,
        p.waited_us,
    ];
    for (i, v) in fields.iter().enumerate() {
        note(pci, NOTE_GSP_SEQ_POLL_FAIL + i as u32, *v);
    }
}

/// Logs the registers that say how far a Turing-class boot or unload got.
#[inline(never)]
fn note_tu102_state<H: SequencerHost>(host: &mut H, pci: *mut c_void, ctx: &Tu102Context) {
    use gsp_falcon_hs::{flcn, reg};
    let pairs = [
        (NOTE_GSP_SEC2_MBOX0, ctx.sec2.base + flcn::MAILBOX0),
        (NOTE_GSP_WPR2_LO, reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO),
        (NOTE_GSP_WPR2_HI, reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI),
        (NOTE_GSP_MBOX0, ctx.gsp.base + flcn::MAILBOX0),
        (NOTE_GSP_MBOX1, ctx.gsp.base + flcn::MAILBOX1),
        (NOTE_GSP_RISCV, ctx.gsp.riscv_base + flcn::RISCV_CORE_SWITCH_RISCV_STATUS),
        (NOTE_GSP_CPUCTL, ctx.gsp.base + flcn::CPUCTL),
        (NOTE_GSP_SEC2_CPUCTL, ctx.sec2.base + flcn::CPUCTL),
        (NOTE_GSP_SCRATCH14, reg::NV_PGC6_BSI_SECURE_SCRATCH_14),
        (NOTE_GSP_IRQSTAT, ctx.gsp.base + 0x008),
        (NOTE_GSP_PGSP_MAILBOX, ctx.gsp.base + 0x804),
        (NOTE_GSP_PGSP_MAILBOX + 1, ctx.gsp.base + 0x808),
        (NOTE_GSP_PGSP_MAILBOX + 2, ctx.gsp.base + 0x80c),
        (NOTE_GSP_PGSP_MAILBOX + 3, ctx.gsp.base + 0x810),
    ];
    for (code, offset) in pairs {
        note(pci, code, host.read32(offset).unwrap_or(0xdead_dead));
    }
}

/// `kgspUnloadRm` after `UNLOADING_GUEST_DRIVER` on the Turing-class path: optionally wait
/// for GSP-RM to suspend, then `kgspTeardown_TU102` (reset the GSP engine, Booter Unload or,
/// when WPR2 is not up, a SEC2 reset, then read GSP and SEC2 back). Bus mastering, enabled for
/// the boot, is switched off again afterwards, as defence in depth only: `pci_clear_master`
/// cannot fail, and an engine that is still running resumes DMA as soon as mastering is
/// enabled again.
/// Returns whether GSP and SEC2 are verifiably stopped (the engine resets completed, the GSP
/// RISC-V core reads back inactive and both Falcon cores halted), i.e. whether the DMA buffers
/// GSP-RM was booted with may be freed. When it returns false the caller keeps the DMA set and
/// retires the device ([`retire_gsp_boot`]).
#[inline(never)]
fn quiesce_tu102<H: SequencerHost>(
    host: &mut H,
    pci: *mut c_void,
    ctx: &Tu102Context,
    wait_for_suspend: bool,
) -> bool {
    if wait_for_suspend {
        let mut wait_ctx = *ctx;
        wait_ctx.timeout_us = GSP_TU102_SUSPEND_TIMEOUT_US;
        let suspended = gsp_falcon_hs::wait_for_processor_suspend(host, &wait_ctx);
        note(pci, NOTE_GSP_SUSPEND, status_note(suspended));
    }
    // A refused fuse read is never decoded (0xBADF_5040 would pick the debug image); every
    // GA100 this driver runs on is a production board.
    let debug = match gsp_falcon_hs::is_debug_mode_ga100(host) {
        Ok(debug) => debug,
        Err(s) => {
            note(pci, NOTE_GSP_DEBUG_FUSE, status_note(Err(s)));
            false
        }
    };
    let td = gsp_falcon_hs::teardown_gsp_rm(host, ctx, gsp_booter_ga100::booter_unload(debug));
    note(pci, NOTE_GSP_QUIESCE, status_note(td.verdict()));
    note(pci, NOTE_GSP_QUIESCE_SEC2, status_note(td.sec2_stopped));
    let unload_note = match td.unload {
        Ok(Some(out)) => out.mailbox0,
        Ok(None) => 0xffff_ffff,
        Err(e) => 0x8000_0000 | e.status().0,
    };
    note(pci, NOTE_GSP_UNLOAD_SEC2, unload_note);
    note_tu102_state(host, pci, ctx);
    let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
    td.dma_safe()
}

/// GSP-RM on `pci` (or an engine it ran) could not be verified stopped, so its DMA set is being
/// kept: latch the device so that no later boot hands GSP-RM fresh buffers or runs Booter/COT
/// over a GSP that may still be running. The latch lives in the PCI adapter AND is recorded in
/// the module-global per-BDF `needs_flr` table (see `pci_adapter.h`). On Hopper+, the mark pins
/// `THIS_MODULE` and clears ONLY after a driver-performed Hopper+ FLR returns 0 and passes the
/// full post-FLR wait + BAR0 gate (`reset_done` is log-only and never clears it). On pre-Hopper
/// (GA100), no driver FLR runs in probe or remove: a pre-Hopper `needs_flr` mark does not pin
/// `THIS_MODULE`, clears only when the module unloads, and requires an external PCI FLR before
/// every `insmod`.
#[inline(never)]
fn retire_gsp_boot(pci: *mut c_void) {
    unsafe { nv_rs_pci_mark_boot_dead(pci, GSP_BOOT_DEAD_ERRNO) };
    note(pci, NOTE_GSP_BOOT_DEAD, GSP_BOOT_DEAD_ERRNO as u32);
}

/// Quiesces a Turing-class GSP that no session will use any more ([`quiesce_tu102`]) and decides
/// what happens to its boot DMA set, for both callers (session teardown and the boot failure
/// path). `engines_idle` says nothing GSP-RM ran can still be using the set: GSP-RM acknowledged
/// `UNLOADING_GUEST_DRIVER` (handling it stops the channels, copy engines, GR and FECS it ran,
/// which a GSP reset does not), or there was never a session with client work (the boot path).
/// Returns whether the set may be freed: only when GSP and SEC2 are verifiably stopped and the
/// engines idle. Otherwise the device has been retired ([`retire_gsp_boot`]) and the caller must
/// keep the whole set allocated.
#[inline(never)]
fn quiesce_tu102_for_release<H: SequencerHost>(
    host: &mut H,
    pci: *mut c_void,
    ctx: &Tu102Context,
    wait_for_suspend: bool,
    engines_idle: bool,
) -> bool {
    let free = quiesce_tu102(host, pci, ctx, wait_for_suspend) && engines_idle;
    if !free {
        retire_gsp_boot(pci);
    }
    free
}

/// Refuses a GSP boot on a device that [`retire_gsp_boot`] (or the per-BDF `needs_flr` mark)
/// latched: its DMA set is still allocated and GSP-RM may still be running, so the boot must
/// not touch the GSP or SEC2 or hand GSP-RM fresh buffers. Notes and returns the latched errno;
/// `Ok(())` while the latch is clear.
#[inline(never)]
fn refuse_retired_gsp_boot(pci: *mut c_void) -> Result<(), i32> {
    let dead = unsafe { nv_rs_pci_boot_dead_err(pci) };
    if dead != 0 {
        note(pci, NOTE_GSP_BOOT_DEAD, dead as u32);
        return Err(dead);
    }
    Ok(())
}

/// Prints the exact GSP-RM boot inputs as "M1BDIFF" lines, in the format of the patched stock
/// 580.178.04 open-gpu-kernel-modules reference driver so the two can be compared.
#[inline(never)]
fn dump_boot_inputs(pci: *mut c_void, dma: &mut LinuxDma, bd: &GspBootDmaSet, ws: &mut GspWorkspace) {
    let dump = |tag: &[u8], data: &[u8]| unsafe {
        nv_rs_bringup_dump(pci, tag.as_ptr(), data.as_ptr(), data.len() as u32)
    };
    dump(b"WPRMETA\0", &ws.wpr_bytes);
    if let Some(b) = bd.libos_args_dma.as_ref() {
        if unsafe { dma.read_backing(&b.backing, 0, &mut ws.rx_frame[..0x80]) }.is_ok() {
            dump(b"LIBOSARGS\0", &ws.rx_frame[..0x80]);
        }
    }
    if let Some(b) = bd.gsp_args_dma.as_ref() {
        if unsafe { dma.read_backing(&b.backing, 0, &mut ws.rx_frame[..0x60]) }.is_ok() {
            dump(b"GSPARGS\0", &ws.rx_frame[..0x60]);
        }
    }
    if !bd.shared_mq_ptr.is_null() {
        let shared = unsafe { core::slice::from_raw_parts(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
        dump(b"CMDQHDR\0", &shared[0x1000..0x1040]);
    }
}

/// Prints BAR0 register ranges as "M1BDIFF R<base>" lines (same ranges and format as the stock
/// reference driver), for comparing GPU state at Booter Load.
#[inline(never)]
fn dump_boot_registers<H: SequencerHost>(pci: *mut c_void, host: &mut H, ws: &mut GspWorkspace) {
    static RANGES: [(u32, u32, &[u8]); 8] = [
        (0x00_0000, 0x1000, b"R000000\0"),
        (0x00_1000, 0x1000, b"R001000\0"),
        (0x00_9400, 0x100, b"R009400\0"),
        (0x08_8000, 0x800, b"R088000\0"),
        (0x10_0c00, 0x200, b"R100c00\0"),
        (0x11_8000, 0x400, b"R118000\0"),
        (0x11_0000, 0x400, b"R110000\0"),
        (0x84_0000, 0x400, b"R840000\0"),
    ];
    for &(base, len, tag) in RANGES.iter() {
        let mut o = 0u32;
        while o < len {
            let v = host.read32(base + o).unwrap_or(0xdead_dead);
            wr_u32_le(&mut ws.rx_frame, o as usize, v);
            o += 4;
        }
        unsafe { nv_rs_bringup_dump(pci, tag.as_ptr(), ws.rx_frame.as_ptr(), len) };
    }
}

/// Dumps the raw LIBOS log rings (`put` qword, page table, then records) as "bringup log"
/// lines, for offline decoding against the firmware image. Tag 1 = LOGINIT, 2 = LOGRM.
#[inline(never)]
fn dump_libos_logs(pci: *mut c_void, dma: &mut LinuxDma, bd: &GspBootDmaSet, ws: &mut GspWorkspace) {
    let logs = [(1u32, bd.log_init_dma.as_ref()), (2u32, bd.log_rm_dma.as_ref())];
    for (tag, log) in logs {
        let Some(log) = log else { continue };
        let buf = &mut ws.rx_frame[..];
        if unsafe { dma.read_backing(&log.backing, 0, buf) }.is_err() {
            continue;
        }
        // Records start after put (1 qword) + 16 PTEs; stop at the put pointer.
        let put = rd_u64_le(buf, 0) as usize;
        let entries = (buf.len() / 8) - 1;
        let used = put.min(entries - 16);
        let total_qwords = 1 + 16 + used;
        let mut q = 0usize;
        while q < total_qwords {
            let n = (total_qwords - q).min(4);
            let chunk = &buf[q * 8..(q + n) * 8];
            unsafe { nv_rs_bringup_qwords(pci, tag, q as u32, chunk.as_ptr(), chunk.len() as u32) };
            q += n;
        }
    }
}

/// GA100 GSP-RM boot in the order of 580.178.04 `kgspInitRm` / `_kgspBootGspRm` /
/// `kgspBootstrap_TU102`: wait for GFW boot, refuse an existing WPR2, lay WPR2 out from the
/// FB size, stage the queues and init RPCs, run Booter Load on SEC2, then wait for
/// `GSP_INIT_DONE` while executing the CPU sequencer.
///
/// `tu102_out` is set as soon as the Falcon context exists; `hw_touched` once the GSP or
/// SEC2 engines may have been started, after which the caller must quiesce them before
/// freeing any of the DMA set.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn boot_tu102_ga100(
    pci: *mut c_void,
    guard: &mut LockedGpuRegisters,
    dma: &mut LinuxDma,
    bd: &mut GspBootDmaSet,
    state: &mut GspWorkspace,
    fw_bytes: &[u8],
    boot_id: BootId,
    next_seq: &mut u32,
    tu102_out: &mut Option<Tu102Context>,
    hw_touched: &mut bool,
) -> Result<RingIndices, i32> {
    use gsp_falcon_hs::reg;
    let wpr_buf = bd.wpr_dma.as_ref().ok_or(-22)?;
    let sig_buf = bd.sig_dma.as_ref().ok_or(-22)?;
    let libos_buf = bd.libos_args_dma.as_ref().ok_or(-22)?;
    let boot_buf = bd.boot_bin_dma.as_ref().ok_or(-22)?;
    let r3 = bd.radix3_elf.as_ref().ok_or(-22)?;
    let boot_bin = &gsp_booter_ga100::GSP_RM_BOOT;

    let chip_id0 = guard.read(reg::NV_PMC_BOOT_0)?;
    let ctx = Tu102Context::ga100(chip_id0, libos_buf.mapping.address);
    *tu102_out = Some(ctx);
    let mut host = KernelSequencerHost {
        pci,
        regs: guard,
        reg_save_area: [0; 8],
        tu102: Some(ctx),
        gb202_chip_id0: None,
    };

    // GFW boot complete, WPR2 down, RISC-V present. The FB size is only valid after this.
    let ready = gsp_falcon_hs::check_ready_to_boot(&mut host, &ctx);
    note(pci, NOTE_GSP_READY, status_note(ready));
    if let Err(st) = ready {
        note_tu102_state(&mut host, pci, &ctx);
        return Err(status_errno(st));
    }

    // `kgspInitRm`: after GFW boot, before Booter, load the GPU timer with wall-clock time.
    // Stock ignores a failure here; it is noted so a locked PLM is visible.
    let (mut secs, mut usecs) = (0u32, 0u32);
    unsafe { nv_rs_clock_system_time(&mut secs, &mut usecs) };
    let timer = gsp_falcon_hs::set_current_time_gv100(
        &mut host,
        gsp_falcon_hs::wall_clock_ns(secs, usecs),
    );
    note(pci, NOTE_GSP_PTIMER, status_note(timer));

    // `kmemsysInitFlushSysmemBuffer_GA100`, which CPU-RM runs before GSP-RM boots.
    let flush = bd.flush_dma.as_ref().ok_or(-22)?;
    gsp_falcon_hs::program_sysmem_flush_buffer_ga100(&mut host, flush.mapping.address)
        .map_err(status_errno)?;
    note(pci, NOTE_GSP_FLUSH_ADDR, host.read32(reg::NV_PFB_NISO_FLUSH_SYSMEM_ADDR).unwrap_or(0));
    gsp_falcon_hs::sysmem_flush_buffer_valid(&mut host).map_err(status_errno)?;

    let lmr = host.read32(reg::NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE).map_err(status_errno)?;
    note(pci, NOTE_GSP_LMR, lmr);
    let boot_geom =
        nv_rs_core::gpu::ga100_platform::Ga100MemoryGeometry::from_local_memory_range(lmr)
            .map_err(|e| e.to_errno())?;
    let fb_size = boot_geom.usable_fb_bytes;
    note(pci, NOTE_GSP_FB_MB, (fb_size >> 20) as u32);
    let mmu_lock =
        gsp_falcon_hs::read_mmu_lock_ga100_checked(&mut host, fb_size).map_err(status_errno)?;

    let cfg = GspBootConfig {
        boot_id,
        fb_size,
        wpr_meta_dma: wpr_buf.mapping.address,
        radix3_elf_dma: r3.root_dma(),
        bootloader_dma: boot_buf.mapping.address,
        bootloader_size: boot_bin.image.len() as u64,
        bootloader_code_offset: u64::from(boot_bin.desc.monitor_code_offset),
        bootloader_data_offset: u64::from(boot_bin.desc.monitor_data_offset),
        bootloader_manifest_offset: u64::from(boot_bin.desc.manifest_offset),
        signature_dma: sig_buf.mapping.address,
        crash_report_dma: 0,
        crash_report_size: 0,
        mmu_lock_lo: mmu_lock.map(|l| l.lo),
        ring_pages: GSP_RING_PAGES,
        max_poll_iters: GSP_BOOT_POLL_ITERS,
        confidential_compute: false,
    };
    gsp_transport::prepare_gsp_boot_for_abi(fw_bytes, &cfg, gsp_abi(), &mut state.wpr_meta).map_err(status_errno)?;
    state.ga100_boot_geom = Some(boot_geom);
    crate::ga100_platform_hooks::compute_boot_wpr2_bounds_into(
        &boot_geom,
        state.wpr_meta.size_of_radix3_elf,
        boot_bin.image.len() as u64,
        mmu_lock.map(|l| l.lo),
        (state.wpr_meta.gsp_fw_heap_size >> 20) as u32,
        &mut state.ga100_wpr2_bounds,
    );
    note(pci, NOTE_GSP_META_WPR_START, (state.wpr_meta.gsp_fw_wpr_start >> 12) as u32);
    note(pci, NOTE_GSP_META_WPR_END, (state.wpr_meta.gsp_fw_wpr_end >> 12) as u32);
    state.wpr_meta.write_le_bytes(&mut state.wpr_bytes).ok_or(-22)?;
    unsafe { dma.write_backing(&wpr_buf.backing, 0, &state.wpr_bytes) }.map_err(|e| e.0)?;
    dma.flush_backing(&wpr_buf.backing).map_err(|e| e.0)?;
    note(pci, NOTE_GSP_STAGE, 2);

    let is_615 = gsp_abi() == GspAbiVersion::R615;
    let nvkv_req_len_615 = if is_615 {
        let n = populate_615_boot_queues(pci, &mut host, dma, bd, state)?;
        note(pci, NOTE_GSP_MSGQ_OK, n as u32);
        n
    } else {
        populate_580_boot_queues(
            pci,
            dma,
            bd,
            state,
            next_seq,
            BootQueueProfile::ga100_libos2(),
            boot_id.arch_family().unwrap_or(ArchFamily::Turing),
        )?;
        note(pci, NOTE_GSP_MSGQ_OK, *next_seq);
        0
    };

    let boot_dump = unsafe { nv_rs_gsp_boot_dump() };
    if boot_dump {
        dump_boot_inputs(pci, dma, bd, state);
    }
    let debug = gsp_falcon_hs::is_debug_mode_ga100(&mut host).map_err(|s| {
        note(pci, NOTE_GSP_DEBUG_FUSE, status_note(Err(s)));
        status_errno(s)
    })?;
    // Booter on SEC2 and GSP-RM reach the WPR metadata, the firmware image, the queues and
    // the log buffers by DMA; the probe path leaves bus mastering off.
    if is_gpu_shutdown(unsafe { nv_rs_pci_gpu_id(pci) }) {
        return Err(-19);
    }
    let master = unsafe { nv_rs_pci_bus_master(pci, true) };
    if master != 0 {
        return Err(master);
    }
    *hw_touched = true;
    if boot_dump {
        dump_boot_registers(pci, &mut host, state);
    }
    let booted = gsp_falcon_hs::bootstrap_gsp_rm(
        &mut host,
        &ctx,
        gsp_booter_ga100::booter_load(debug),
        wpr_buf.mapping.address,
        boot_bin.desc.app_version,
    );
    note_tu102_state(&mut host, pci, &ctx);
    if let Err(e) = booted {
        if let BooterError::Timeout(_) | BooterError::Failed(_) | BooterError::Wpr2(_) = e {
            note(pci, NOTE_GSP_SEC2_MBOX0, e.mailbox0());
        }
        note(pci, NOTE_GSP_BOOTER_STATUS, e.status().0);
        return Err(status_errno(e.status()));
    }
    note(pci, NOTE_GSP_BOOTER_STATUS, 0);

    let waited = if is_615 {
        wait_615_init_and_handshake(
            &mut host,
            dma,
            bd,
            state,
            nvkv_req_len_615,
            200 + GSP_TU102_INIT_DONE_TIMEOUT_MS,
        )
        .map(|idx| (idx, state.rpc_615.generic_bl_executed))
    } else {
        wait_580_init_and_handshake(
            pci,
            &mut host,
            dma,
            bd,
            state,
            next_seq,
            200 + GSP_TU102_INIT_DONE_TIMEOUT_MS,
            false,
        )
    };
    note(pci, NOTE_GSP_INIT_WAIT, status_note(waited.as_ref().map(|_| ()).map_err(|s| *s)));
    for (code, log) in [
        (NOTE_GSP_LOGINIT_PUT, bd.log_init_dma.as_ref()),
        (NOTE_GSP_LOGRM_PUT, bd.log_rm_dma.as_ref()),
    ] {
        let mut put = [0u8; 8];
        if let Some(log) = log {
            if unsafe { dma.read_backing(&log.backing, 0, &mut put) }.is_ok() {
                note(pci, code, rd_u32_le(&put, 0));
            }
        }
    }
    if waited.is_err() {
        dump_libos_logs(pci, dma, bd, state);
    }
    match waited {
        Ok((mut indices, _seq_cmds)) => {
            let post_res = if is_615 {
                Ok(())
            } else {
                run_580_post_init_handshake(&mut host, dma, bd, state, next_seq)
            };
            note(pci, NOTE_GSP_STATIC_INFO_STATUS, status_note(post_res));
            if let Err(st) = post_res {
                note_tu102_state(&mut host, pci, &ctx);
                return Err(status_errno(st));
            }
            if let Some(bg) = state.ga100_boot_geom {
                let mut sysinfo = RawPciSysinfo::default();
                let _ = unsafe { nv_rs_pci_gsp_sysinfo(pci, &mut sysinfo) };
                crate::ga100_platform_hooks::reconcile_post_init_fb(
                    &mut host,
                    &bg,
                    &state.ga100_wpr2_bounds,
                    sysinfo.bar1_bytes,
                    &mut state.ga100_ext_fb_plan,
                );
            }
            setup_580_static_bar1(pci, &mut host, dma, bd, state, next_seq);
            indices.next_seq = *next_seq;
            note(pci, NOTE_GSP_STATIC_INFO_FB_MB, (state.static_info_580.fb_length >> 20) as u32);
            note(pci, NOTE_GSP_STATIC_INFO_REGIONS, state.static_info_580.num_fb_regions);
            note(pci, NOTE_GSP_STATIC_INFO_FBP_MASK, state.static_info_580.fbp_mask as u32);
            note(
                pci,
                NOTE_GSP_SEQ_CMDS,
                if is_615 {
                    state.rpc_615.generic_bl_executed
                } else {
                    state.rpc_580.sequencer_cmds_executed
                },
            );
            note(pci, NOTE_GSP_STAGE, 3);
            if nv_rs_core::gpu::ga100_platform::is_ga100_boot0(chip_id0) {
                let disable_ecc = unsafe { nv_rs_disable_ecc() };
                crate::ga100_platform_hooks::init_ga100_hbm_post_gsp(
                    pci,
                    &mut host,
                    state.fb_ecc_enabled,
                    disable_ecc,
                    &mut state.ga100_hbm_ctrl,
                    &mut state.ga100_hbm_backoff,
                );
            }
            Ok(indices)
        }
        Err(st) => {
            note_tu102_state(&mut host, pci, &ctx);
            Err(status_errno(st))
        }
    }
}

/// Logs GB202 FSP + GSP diagnostic state on boot failure or teardown.
#[inline(never)]
fn note_gb202_fsp_state<H: SequencerHost>(host: &mut H, pci: *mut c_void) {
    let snap = fsp_cot::read_fsp_debug_snapshot(host);
    note(pci, NOTE_GSP_MBOX0, snap.gsp_mailbox0);
    note(pci, NOTE_GSP_MBOX1, snap.gsp_mailbox1);
    note(pci, NOTE_GSP_PGSP_MAILBOX, snap.pgsp_mailbox[0]);
    note(pci, NOTE_GSP_PGSP_MAILBOX + 1, snap.pgsp_mailbox[1]);
    note(pci, NOTE_GSP_PGSP_MAILBOX + 2, snap.pgsp_mailbox[2]);
    note(pci, NOTE_GSP_PGSP_MAILBOX + 3, snap.pgsp_mailbox[3]);
    note(pci, NOTE_GSP_FSP_BOOT, snap.therm_i2cs_scratch);
    note(pci, NOTE_GSP_FSP_UCODE_VER, snap.fsp_ucode_version);
}

/// GB202 teardown (`kgspTeardown_GH100` + `kfspStateUnload` clock-boost disable + bus master off):
/// wait for GSP-RM suspend (if unload RPC succeeded) -> RISC-V halt -> disable FSP clock boost -> clear BME.
/// Matches stock `kgspTeardown_GH100`: NEVER writes `NV_PGSP_FALCON_ENGINE` (`0x0011_03C0`).
/// H1 + N4: Returns true ONLY when `UNLOADING_GUEST_DRIVER` returned `NV_OK` (`unload_ok`)
/// AND both suspend and RISC-V halt succeeded. Still waits for suspend on any transport reply.
#[inline(never)]
fn quiesce_gb202<H: SequencerHost>(
    host: &mut H,
    pci: *mut c_void,
    wait_for_suspend: bool,
    unload_ok: bool,
    fsp_clock_boost: bool,
    rx_scratch: &mut [u8],
) -> bool {
    let report = fsp_cot::teardown_gsp_gb202(
        host,
        wait_for_suspend,
        GSP_TU102_SUSPEND_TIMEOUT_US,
    );
    note(
        pci,
        NOTE_GSP_SUSPEND,
        status_note(report.suspend.map_err(|e| e.to_nv_status())),
    );
    let td_note = match report.riscv_halt {
        Ok(()) => 0,
        Err(e) => 0x8000_0000 | e.to_nv_status().0,
    };
    note(pci, NOTE_GSP_GB202_TEARDOWN, td_note);
    let dma_safe = report.is_dma_safe(wait_for_suspend) && unload_ok;
    let quiesce_note = if dma_safe {
        0
    } else if let Err(e) = report.riscv_halt {
        0x8000_0000 | e.to_nv_status().0
    } else if let Err(e) = report.suspend {
        0x8000_0000 | e.to_nv_status().0
    } else {
        0x8000_0040
    };
    note(pci, NOTE_GSP_QUIESCE, quiesce_note);
    if fsp_clock_boost {
        let _ = fsp_cot::fsp_send_clock_boost(
            host,
            false,
            rx_scratch,
            fsp_cot::FSP_RPC_TIMEOUT_US,
        );
    }
    note_gb202_fsp_state(host, pci);
    let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
    dma_safe
}

/// Sends `UNLOADING_GUEST_DRIVER` over the active 580 shared MSGQ during boot-time teardown
/// after `GSP_INIT_DONE` (H2: post-init handshake failure, BAR1 failure, or `level < 9`).
#[inline(never)]
fn send_580_unloading_guest_driver(
    host: &mut KernelSequencerHost<'_>,
    dma: &LinuxDma,
    bd: &GspBootDmaSet,
    ws: &mut GspWorkspace,
) -> Result<NvStatus, NvStatus> {
    let Some(mq) = bd.shared_mq_dma.as_ref() else {
        return Err(NvStatus(0x40));
    };
    if bd.shared_mq_ptr.is_null() {
        return Err(NvStatus(0x40));
    }
    let shared = unsafe { core::slice::from_raw_parts_mut(bd.shared_mq_ptr, MSGQ_580_SHARED_BYTES) };
    let mut host_580 = KernelGsp580Host {
        inner: host,
        dma,
        mq,
    };
    ws.rpc_580.unloading_guest_driver(
        &mut host_580,
        shared,
        &mut ws.rx_frame,
        false,
        false,
        0,
    )
}

/// Staged GB202 first-load probe (`fsp_probe_only=1`):
/// 1. Poll BAR firewall disengage (PCI config `0x2B8` bit 24 == 0).
/// 2. Poll FSP boot-done (`NV_THERM_I2CS_SCRATCH` `0x00AD_00BC == 0xFF`).
/// 3. Run B1 idle pre-checks (`PMC_BOOT_42`, `WPR2_HI == 0`, `RISCV_CPUCTL` inactive).
/// 4. Send read-only FSP capability query (`NVDM_TYPE_CAPS_QUERY` for `NVDM_TYPE_CLOCK_BOOST`).
/// Sends ZERO COT v2, enables ZERO clock boost, enables ZERO bus mastering, touches ZERO WPR2.
#[inline(never)]
fn probe_gb202_fsp_only(lease: &GpuLease, pci: *mut c_void) -> Result<(), i32> {
    let mut guard = unsafe { lease.lock_register_io() }?;
    let fw_res = fsp_cot::poll_bar_firewall_disengage_gb202(
        |off| {
            let mut val = 0u32;
            let rc = unsafe { nv_rs_pci_self_read_config32(pci, off, &mut val) };
            if rc == 0 {
                Ok(val)
            } else {
                Err(NvStatus(0x40))
            }
        },
        |us| unsafe { nv_rs_os_sleep_us(us) },
        fsp_cot::BAR_FIREWALL_TIMEOUT_US,
    );
    if let Err(e) = fw_res {
        let st = e.to_nv_status();
        note(pci, NOTE_GSP_FSP_BOOT, 0x8000_0000 | st.0);
        note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0000 | st.0);
        unsafe { nv_rs_pci_mark_boot_dead(pci, status_errno(st)) };
        return Err(status_errno(st));
    }

    let mut host = KernelSequencerHost {
        pci,
        regs: &mut guard,
        reg_save_area: [0; 8],
        tu102: None,
        gb202_chip_id0: None,
    };
    let sb_res =
        fsp_cot::wait_for_secure_boot_gb202(&mut host, fsp_cot::FSP_SECURE_BOOT_TIMEOUT_US);
    note(
        pci,
        NOTE_GSP_READY,
        status_note(sb_res.map_err(|e| e.to_nv_status())),
    );
    let idle = fsp_cot::check_gb202_idle_for_boot(&mut host);
    if let Ok(chk) = idle {
        note(pci, NOTE_GSP_BOOT42, chk.boot42);
        note(pci, NOTE_GSP_WPR2_HI, chk.wpr2_hi);
        note(pci, NOTE_GSP_RISCV, chk.riscv_cpuctl);
        note(pci, NOTE_GSP_FSP_BOOT, chk.therm_i2cs_scratch);
    }
    if let Err(e) = sb_res {
        let st = e.to_nv_status();
        note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0000 | st.0);
        note_gb202_fsp_state(&mut host, pci);
        unsafe { nv_rs_pci_mark_boot_dead(pci, status_errno(st)) };
        return Err(status_errno(st));
    }
    match idle {
        Ok(chk) if chk.is_idle() => {}
        Ok(chk) => {
            note(pci, NOTE_GSP_PRECHECK_BUSY, chk.busy_mask);
            note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0040);
            unsafe { nv_rs_pci_mark_boot_dead(pci, -16) };
            return Err(-16); // -EBUSY
        }
        Err(e) => {
            let st = e.to_nv_status();
            note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0000 | st.0);
            unsafe { nv_rs_pci_mark_boot_dead(pci, status_errno(st)) };
            return Err(status_errno(st));
        }
    }

    // Finding #7: Read-only pre-CAPS_QUERY FSP EMEM queue idle poll (head == tail up to
    // FSP_RPC_TIMEOUT_US, matching stock kfspPollForCanSend_IMPL). Zero writes; latches only
    // on timeout or PRI/bus error and logs raw head/tail values via diag 0x005f.
    if let Err((e, snap)) =
        fsp_cot::poll_fsp_queues_idle_gb202(&mut host, fsp_cot::FSP_RPC_TIMEOUT_US)
    {
        let st = e.to_nv_status();
        let err = status_errno(st);
        unsafe {
            nv_rs_gsp_diag(
                0x005f,
                u64::from(snap.cmd_head),
                u64::from(snap.cmd_tail),
                u64::from(snap.msg_head),
                u64::from(snap.msg_tail),
            );
        }
        note(pci, NOTE_GSP_PRECHECK_BUSY, fsp_cot::BUSY_FSP_QUEUE);
        note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0000 | st.0);
        note_gb202_fsp_state(&mut host, pci);
        unsafe { nv_rs_pci_mark_boot_dead(pci, err) };
        note(pci, NOTE_GSP_BOOT_DEAD, err as u32);
        return Err(err);
    }

    let raw = unsafe { nv_rs_clock_store_alloc(fsp_cot::FSP_EMEM_CHANNEL_RM_SIZE) };
    if raw.is_null() {
        note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0051);
        return Err(-12);
    }
    let rx_buf = unsafe {
        core::slice::from_raw_parts_mut(raw.cast::<u8>(), fsp_cot::FSP_EMEM_CHANNEL_RM_SIZE)
    };
    let caps_res = fsp_cot::fsp_query_caps_gb202(&mut host, rx_buf, fsp_cot::FSP_RPC_TIMEOUT_US);
    let _ = unsafe { nv_rs_clock_store_free(raw) };

    match caps_res {
        Ok(_) => {
            note(pci, NOTE_GSP_FSP_PROBE, 1);
            note(pci, NOTE_GSP_STAGE, GSP_STAGE_FSP_PROBE_OK);
            Ok(())
        }
        Err(fsp_cot::FspError::FspCommandFailed {
            error_code: fsp_cot::FSP_ERR_IFS_ERR_NOT_SUPPORTED,
            ..
        }) => {
            note(pci, NOTE_GSP_FSP_PROBE, 0);
            note(pci, NOTE_GSP_STAGE, GSP_STAGE_FSP_PROBE_OK);
            Ok(())
        }
        Err(e) => {
            let st = e.to_nv_status();
            note(pci, NOTE_GSP_FSP_PROBE, 0x8000_0000 | st.0);
            note_gb202_fsp_state(&mut host, pci);
            unsafe { nv_rs_pci_mark_boot_dead(pci, status_errno(st)) };
            Err(status_errno(st))
        }
    }
}

/// GB202 FSP COT v2 + GSP-FMC + LIBOS 3 boot path (`kernel_bif_gb202.c` + `kern_fsp_gh100.c`
/// + `kern_fsp_gb202.c` + `kernel_gsp_gh100.c` + `kernel_gsp_gb202.c`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn boot_gb202_fsp(
    pci: *mut c_void,
    guard: &mut LockedGpuRegisters,
    dma: &mut LinuxDma,
    bd: &mut GspBootDmaSet,
    state: &mut GspWorkspace,
    family: ArchFamily,
    signature_bytes: u64,
    next_seq: &mut u32,
    hw_touched: &mut bool,
    cot_sent: &mut bool,
    gsp_init_done: &mut bool,
    clock_boost_out: &mut bool,
    chip_id0_out: &mut Option<u32>,
) -> Result<RingIndices, i32> {
    let wpr_buf = bd.wpr_dma.as_ref().ok_or(-22)?;
    let sig_buf = bd.sig_dma.as_ref().ok_or(-22)?;
    let libos_buf = bd.libos_args_dma.as_ref().ok_or(-22)?;
    let boot_buf = bd.boot_bin_dma.as_ref().ok_or(-22)?;
    let fmc_buf = bd.fsp_fmc_dma.as_ref().ok_or(-22)?;
    let boot_params_buf = bd.fsp_boot_params_dma.as_ref().ok_or(-22)?;
    let flush = bd.flush_dma.as_ref().ok_or(-22)?;
    let r3 = bd.radix3_elf.as_ref().ok_or(-22)?;

    // 1. kbifPollBarFirewallDisengage_GB202: PCI config 0x2B8 bit 24 must clear before BAR0 writes.
    let fw_res = fsp_cot::poll_bar_firewall_disengage_gb202(
        |off| {
            let mut val = 0u32;
            let rc = unsafe { nv_rs_pci_self_read_config32(pci, off, &mut val) };
            if rc == 0 {
                Ok(val)
            } else {
                Err(NvStatus(0x40))
            }
        },
        |us| unsafe { nv_rs_os_sleep_us(us) },
        fsp_cot::BAR_FIREWALL_TIMEOUT_US,
    );
    if let Err(e) = fw_res {
        note(pci, NOTE_GSP_FSP_BOOT, 0x8000_0000 | e.to_nv_status().0);
        return Err(status_errno(e.to_nv_status()));
    }

    let chip_id0 = guard.read(gsp_falcon_hs::reg::NV_PMC_BOOT_0).unwrap_or(0);
    *chip_id0_out = Some(chip_id0);
    let mut host = KernelSequencerHost {
        pci,
        regs: guard,
        reg_save_area: [0; 8],
        tu102: None,
        gb202_chip_id0: Some(chip_id0),
    };

    // 2. kfspWaitForSecureBoot_GB202: poll NV_THERM_I2CS_SCRATCH (0x00AD_00BC == 0xFF).
    let sb_res = fsp_cot::wait_for_secure_boot_gb202(&mut host, fsp_cot::FSP_SECURE_BOOT_TIMEOUT_US);
    note(
        pci,
        NOTE_GSP_READY,
        status_note(sb_res.map_err(|e| e.to_nv_status())),
    );
    if let Err(e) = sb_res {
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(e.to_nv_status()));
    }

    // 2b. B1: Refuse BEFORE any FSP EMEM traffic or bus master enable if PMC_BOOT_42 is bad,
    // WPR2_HI (0x001F_A828) is up, or GSP RISC-V core is already active.
    let idle_chk = fsp_cot::check_gb202_idle_for_boot(&mut host).map_err(|e| {
        let st = e.to_nv_status();
        note(pci, NOTE_GSP_READY, 0x8000_0000 | st.0);
        status_errno(st)
    })?;
    note(pci, NOTE_GSP_BOOT42, idle_chk.boot42);
    note(pci, NOTE_GSP_WPR2_HI, idle_chk.wpr2_hi);
    note(pci, NOTE_GSP_RISCV, idle_chk.riscv_cpuctl);
    if !idle_chk.is_idle() {
        note(pci, NOTE_GSP_PRECHECK_BUSY, idle_chk.busy_mask);
        note(pci, NOTE_GSP_READY, 0x8000_0040);
        note_gb202_fsp_state(&mut host, pci);
        return Err(-16); // -EBUSY
    }
    // 2c. Finding #7: Read-only pre-CAPS_QUERY FSP EMEM queue idle poll (head == tail up to
    // FSP_RPC_TIMEOUT_US, matching stock kfspPollForCanSend_IMPL). Zero writes; logs raw
    // head/tail values via diag 0x005f on timeout or PRI/bus error.
    if let Err((e, snap)) =
        fsp_cot::poll_fsp_queues_idle_gb202(&mut host, fsp_cot::FSP_RPC_TIMEOUT_US)
    {
        let st = e.to_nv_status();
        unsafe {
            nv_rs_gsp_diag(
                0x005f,
                u64::from(snap.cmd_head),
                u64::from(snap.cmd_tail),
                u64::from(snap.msg_head),
                u64::from(snap.msg_tail),
            );
        }
        note(pci, NOTE_GSP_PRECHECK_BUSY, fsp_cot::BUSY_FSP_QUEUE);
        note(pci, NOTE_GSP_READY, 0x8000_0000 | st.0);
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(st));
    }

    // 3. tmrSetCurrentTime_GH100: compute sysTimerOffsetNs from NV_PGC6_SCI_SEC_TIMER_TIME_0/1
    // and trigger NV_PGC6_SCI_SYS_TIMER_OFFSET_0/1 (also forwarded in GspSystemInfo +0x350).
    let (mut secs, mut usecs) = (0u32, 0u32);
    unsafe { nv_rs_clock_system_time(&mut secs, &mut usecs) };
    let sys_timer_offset_ns = match fsp_cot::set_current_time_gh100(
        &mut host,
        gsp_falcon_hs::wall_clock_ns(secs, usecs),
    ) {
        Ok(off) => {
            note(pci, NOTE_GSP_PTIMER, 0);
            off
        }
        Err(st) => {
            note(pci, NOTE_GSP_PTIMER, 0x8000_0000 | st.0);
            0
        }
    };

    // 4. kmemsysInitFlushSysmemBuffer_GB10B: unshifted 52-bit PA (HI 0x8A1D5C then LO 0x8A1D58).
    fsp_cot::program_sysmem_flush_buffer_gb202(&mut host, flush.mapping.address)
        .map_err(status_errno)?;
    note(
        pci,
        NOTE_GSP_FLUSH_ADDR,
        host.read32(fsp_cot::reg::NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO)
            .unwrap_or(0),
    );
    fsp_cot::assert_sysmem_flush_buffer_valid_gb202(&mut host).map_err(status_errno)?;

    // 5. kmemsysGetUsableFbSize_GB100: NV_USABLE_FB_SIZE_IN_MB (0x0011_83A4 << 20).
    let fb_size = fsp_cot::read_usable_fb_size_gb202(&mut host).map_err(status_errno)?;
    note(pci, NOTE_GSP_FB_MB, (fb_size >> 20) as u32);

    // 6. kfspCheckForClockBoostCapability_GB100 + kfspSendClockBoostRpc_GB100(ENABLE).
    let clock_boost_supported = fsp_cot::fsp_check_clock_boost_capability(
        &mut host,
        &mut state.rx_frame,
        fsp_cot::FSP_RPC_TIMEOUT_US,
    );
    if clock_boost_supported {
        if let Err(e) = fsp_cot::fsp_send_clock_boost(
            &mut host,
            true,
            &mut state.rx_frame,
            fsp_cot::FSP_RPC_TIMEOUT_US,
        ) {
            note(pci, NOTE_GSP_FSP_BOOT, 0x8000_0000 | e.to_nv_status().0);
            note_gb202_fsp_state(&mut host, pci);
            return Err(status_errno(e.to_nv_status()));
        }
        *clock_boost_out = true;
    }
    note(pci, NOTE_GSP_FSP_BOOT, u32::from(clock_boost_supported));

    // 7. Populate sizes-only GB202 GspFwWprMeta (flags = 0, LIBOS 3 heap, PMU 0x192_0000, FRTS 1M).
    let sig_aligned = signature_bytes.next_multiple_of(256);
    fsp_cot::write_wpr_meta_gb202_prod(
        &mut state.wpr_meta,
        fb_size,
        r3.root_dma(),
        r3.data_bytes(),
        boot_buf.mapping.address,
        sig_buf.mapping.address,
        sig_aligned,
        0,
        0,
    );
    state
        .wpr_meta
        .write_le_bytes(&mut state.wpr_bytes)
        .ok_or(-22)?;
    unsafe { dma.write_backing(&wpr_buf.backing, 0, &state.wpr_bytes) }.map_err(|e| e.0)?;
    dma.flush_backing(&wpr_buf.backing).map_err(|e| e.0)?;
    note(pci, NOTE_GSP_STAGE, 2);

    // 8. Stage LIBOS 3 logs (7 rings + RMARGS), shared msgq, GSP_SET_SYSTEM_INFO, SET_REGISTRY.
    populate_580_boot_queues(
        pci,
        dma,
        bd,
        state,
        next_seq,
        BootQueueProfile::gb202_libos3(clock_boost_supported, sys_timer_offset_ns),
        family,
    )?;
    note(pci, NOTE_GSP_MSGQ_OK, *next_seq);

    // 9. Stage 88-byte C-aligned GSP_FMC_BOOT_PARAMS in sysmem.
    let fmc_params =
        fsp_cot::GspFmcBootParams::normal_boot(wpr_buf.mapping.address, libos_buf.mapping.address);
    let fmc_params_len = fmc_params.encode_le_bytes(&mut state.scratch).ok_or(-22)?;
    if fmc_params_len != fsp_cot::GSP_FMC_BOOT_PARAMS_BYTES {
        return Err(-22);
    }
    unsafe { dma.write_backing(&boot_params_buf.backing, 0, &state.scratch[..fmc_params_len]) }
        .map_err(|e| e.0)?;
    dma.flush_backing(&boot_params_buf.backing).map_err(|e| e.0)?;

    let boot_dump = unsafe { nv_rs_gsp_boot_dump() };
    if boot_dump {
        dump_boot_inputs(pci, dma, bd, state);
    }

    // 10. Enable PCI bus mastering right before FSP COT v2 triggers FSP/GSP-FMC sysmem DMA.
    let master = unsafe { nv_rs_pci_bus_master(pci, true) };
    if master != 0 {
        return Err(master);
    }
    *hw_touched = true;

    // 11. Send FSP COT v2 over EMEM channel 0 and validate FSP command response.
    let cot = fsp_cot::NvdmPayloadCotInputs::gb202_prod(
        fmc_buf.mapping.address,
        boot_params_buf.mapping.address,
        0,
    );
    // H1: Mark cot_sent before handing sysmem PAs to FSP so any error or timeout at or after
    // COT transmission leaks DMA until FLR rather than returning pages while FSP/GSP may DMA.
    *cot_sent = true;
    let cot_res = fsp_cot::fsp_send_cot_v2(
        &mut host,
        &cot,
        &mut state.tx_payload,
        &mut state.rx_frame,
        fsp_cot::FSP_RPC_TIMEOUT_US,
    );
    if let Err(e) = cot_res {
        note(pci, NOTE_GSP_FSP_COT, 0x8000_0000 | e.to_nv_status().0);
        note(pci, NOTE_GSP_BOOTER_STATUS, e.to_nv_status().0);
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(e.to_nv_status()));
    }
    note(pci, NOTE_GSP_FSP_COT, 0);

    // 12. Wait for FSP target mask release -> GSP priv lockdown release -> NV_PGSP_FALCON_OS handoff.
    if let Err(e) =
        fsp_cot::wait_for_gsp_target_mask_released(&mut host, fsp_cot::GSP_TARGET_MASK_TIMEOUT_US)
    {
        note(pci, NOTE_GSP_FSP_LOCKDOWN, 0x8000_0000 | e.to_nv_status().0);
        note(pci, NOTE_GSP_BOOTER_STATUS, e.to_nv_status().0);
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(e.to_nv_status()));
    }
    if let Err(e) = fsp_cot::wait_for_lockdown_released_or_fmc_error(
        &mut host,
        boot_params_buf.mapping.address,
        fsp_cot::GSP_LOCKDOWN_TIMEOUT_US,
    ) {
        note(pci, NOTE_GSP_FSP_LOCKDOWN, 0x8000_0000 | e.to_nv_status().0);
        note(pci, NOTE_GSP_BOOTER_STATUS, e.to_nv_status().0);
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(e.to_nv_status()));
    }
    if let Err(e) = fsp_cot::finish_gsp_fmc_handoff(
        &mut host,
        fsp_cot::GSP_RM_BOOT_GB202_PROD.desc.app_version,
    ) {
        note(pci, NOTE_GSP_FSP_LOCKDOWN, 0x8000_0000 | e.to_nv_status().0);
        note(pci, NOTE_GSP_BOOTER_STATUS, e.to_nv_status().0);
        note_gb202_fsp_state(&mut host, pci);
        return Err(status_errno(e.to_nv_status()));
    }
    note(pci, NOTE_GSP_FSP_LOCKDOWN, 0);
    note(pci, NOTE_GSP_BOOTER_STATUS, 0);

    // 13. Wait for LIBOS 3 STATQ link + GSP_INIT_DONE, then run post-init RPCs and static BAR1.
    let waited = wait_580_init_and_handshake(
        pci,
        &mut host,
        dma,
        bd,
        state,
        next_seq,
        200 + GSP_TU102_INIT_DONE_TIMEOUT_MS,
        false,
    );
    note(
        pci,
        NOTE_GSP_INIT_WAIT,
        status_note(waited.as_ref().map(|_| ()).map_err(|s| *s)),
    );
    for (code, log) in [
        (NOTE_GSP_LOGINIT_PUT, bd.log_init_dma.as_ref()),
        (NOTE_GSP_LOGRM_PUT, bd.log_rm_dma.as_ref()),
    ] {
        let mut put = [0u8; 8];
        if let Some(log) = log {
            if unsafe { dma.read_backing(&log.backing, 0, &mut put) }.is_ok() {
                note(pci, code, rd_u32_le(&put, 0));
            }
        }
    }
    if waited.is_err() {
        dump_libos_logs(pci, dma, bd, state);
    }
    match waited {
        Ok((mut indices, _seq_cmds)) => {
            // H2: GSP-RM is now live; any failure from here on MUST send UNLOADING_GUEST_DRIVER first.
            *gsp_init_done = true;
            let post_res = run_580_post_init_handshake(&mut host, dma, bd, state, next_seq);
            note(pci, NOTE_GSP_STATIC_INFO_STATUS, status_note(post_res));
            if let Err(st) = post_res {
                note_gb202_fsp_state(&mut host, pci);
                return Err(status_errno(st));
            }
            // Merge point for Track BW-4 split-BAR1 physical mode / PRAMIN mapping.
            setup_580_static_bar1(pci, &mut host, dma, bd, state, next_seq);
            if !state.static_bar1_ready {
                note_gb202_fsp_state(&mut host, pci);
                return Err(-95);
            }
            indices.next_seq = *next_seq;
            note(
                pci,
                NOTE_GSP_STATIC_INFO_FB_MB,
                (state.static_info_580.fb_length >> 20) as u32,
            );
            note(
                pci,
                NOTE_GSP_STATIC_INFO_REGIONS,
                state.static_info_580.num_fb_regions,
            );
            note(
                pci,
                NOTE_GSP_STATIC_INFO_FBP_MASK,
                state.static_info_580.fbp_mask as u32,
            );
            note(pci, NOTE_GSP_SEQ_CMDS, state.rpc_580.sequencer_cmds_executed);
            note(pci, NOTE_GSP_STAGE, 3);
            Ok(indices)
        }
        Err(st) => {
            note_gb202_fsp_state(&mut host, pci);
            Err(status_errno(st))
        }
    }
}

/// Problem #6 + Finding #10: Full H2 teardown when `GspSessionPool::install()` fails after a
/// level-9 boot. Shares [`quiesce_live_gsp_for_teardown`] with [`LiveGspSession::teardown`],
/// covering GA100 HBM restore, BAR1 restore, `UNLOADING_GUEST_DRIVER`, route-specific quiesce
/// (`Tu102`, `Gb202Fsp`, and `LegacyDirect` BME-clear + latch), and conditional DMA release.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn cleanup_failed_install(
    pci: *mut c_void,
    mut ws: HeapWorkspace,
    mut dma: LinuxDma,
    boot_dma_ptr: *mut GspBootDmaSet,
    tu102_ctx: Option<Tu102Context>,
    gb202_fsp: bool,
    gb202_chip_id0: Option<u32>,
    fsp_clock_boost: bool,
    install_err: i32,
) {
    let dma_safe = if !pci.is_null() {
        let raw_gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
        let gpu_id = if raw_gpu_id == u32::MAX { 0 } else { raw_gpu_id };
        let shutdown = gpu_id != 0 && is_gpu_shutdown(gpu_id);
        quiesce_live_gsp_for_teardown(
            gsp_abi(),
            pci,
            gpu_id,
            ws.as_mut(),
            Some(&dma),
            boot_dma_ptr,
            tu102_ctx,
            gb202_fsp,
            gb202_chip_id0,
            fsp_clock_boost,
            false,
            shutdown,
            None,
            Some(install_err),
        )
    } else {
        false
    };
    if dma_safe {
        unsafe { GspBootDmaSet::release_and_free(boot_dma_ptr, &mut dma) };
        let _ = dma.close_in_place();
    }
    // If !dma_safe, drop `dma` open so allocations and PCI ref remain safely pinned.
}

#[inline(never)]
pub fn boot_gsp_rm(lease: &GpuLease, boot_id: BootId, level: u32) -> Result<(), i32> {
    let family = boot_id.arch_family().ok_or(-95)?;
    if !family.uses_gsp_rm() {
        return Err(-95);
    }
    let fw_family = GspFirmwareChipFamily::from_boot_id(&boot_id);
    if fw_family == GspFirmwareChipFamily::Null {
        return Err(-95);
    }
    let pci = lease.pci_token();
    // A teardown or prior fault on this device latched boot_dead / needs_flr: never boot
    // over a GSP that may still be running; check before touching firmware or hardware.
    refuse_retired_gsp_boot(pci)?;
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_FAMILY, fw_family as u32);
        nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 1);
    }
    let hopper_plus = matches!(
        family,
        ArchFamily::Hopper | ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    );
    // M2: Validate boot route (including exact GB202 implementation) before touching sessions,
    // firmware, or DMA.
    let route = select_gsp_boot_route_for_chip(family, boot_id.implementation, fw_family, gsp_abi())?;
    let tu102 = route == GspBootRoute::Tu102Ga100Booter;
    let gb202_fsp = route == GspBootRoute::Gb202FspCot;
    let fsp_probe_only = unsafe { nv_rs_fsp_probe_only() };
    if fsp_probe_only && unsafe { nv_rs_runtime_engines() } {
        return Err(-22); // Problem #12: fsp_probe_only=1 is invalid with runtime_engines=1
    }
    // B1: Refuse level 0 always, and refuse partial levels 1..=8 on Hopper/Blackwell/Rubin
    // (unless running the read-only GB202 FSP probe) so an owner-node open cannot boot and
    // reset a live FSP/GSP without an unload / FLR cycle.
    validate_gsp_bringup_level(hopper_plus, gb202_fsp, fsp_probe_only, level)?;

    // B1 + Problem #6: Refuse to boot over an already-live session on Hopper/Blackwell/Rubin
    // or Turing/GA100 WPR2 Booter GPUs, reject shutdown GPUs, and pre-check session pool
    // capacity before touching hardware or firmware.
    {
        let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
        if gpu_id != u32::MAX && is_gpu_shutdown(gpu_id) {
            return Err(-19);
        }
        if gpu_id != u32::MAX {
            let slot_res = {
                let _guard = GspRpcGuard::lock();
                let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
                pool.check_slot_available(gpu_id, hopper_plus)
            };
            if let Err(err) = slot_res {
                if err == -16 {
                    note(pci, NOTE_GSP_PRECHECK_BUSY, fsp_cot::BUSY_LIVE_SESSION);
                }
                return Err(err);
            }
        }
        // On Turing/GA100 WPR2 Booter GPUs, a live session already owns WPR2 and a second boot
        // cannot pass the WPR2-down check; refuse BEFORE retiring the live session's VRAM/PT pools.
        if matches!(
            GspBootstrapClass::from_fw_family(fw_family),
            Some(GspBootstrapClass::Tu10xGa100)
        ) && gpu_id != u32::MAX
            && has_active_session(gpu_id)
        {
            return Err(-16);
        }
        // A boot over a live session ends with `install` tearing that session down, which restores
        // its saved BAR1_BLOCK; retire both physical-mode BAR1 pools (channel VRAM slab and UVM
        // page-table pool) before this boot touches the GPU. Neither driver lock is held here.
        // This runs only for the families without the WPR2 guard above: on Turing and GA100 that
        // guard has already returned -16, and the live session keeps its CE scrubber lanes,
        // background scrubber and replayable buffer.
        if gpu_id != u32::MAX && has_active_session(gpu_id) {
            if hopper_plus {
                note(pci, NOTE_GSP_PRECHECK_BUSY, fsp_cot::BUSY_LIVE_SESSION);
                return Err(-16); // -EBUSY
            }
            // The background scrubber stops first and its rounds in flight are waited for (no
            // SCRUB tag is left); then the CE scrubber lanes go: they write VRAM and their DMA
            // must be released while the session that owns it is still live. The slot stays
            // retired for that session, so an RM open before `install` builds no new channel
            // in it, and the background scrubber stays stopped for it.
            #[cfg(not(nv_rs_edu_guest))]
            crate::rmapi_node::fb_bg_stop_unlocked(gpu_id);
            #[cfg(not(nv_rs_edu_guest))]
            unsafe { crate::ce_scrub::teardown_gpu_unlocked(gpu_id) };
            // The replayable fault buffer (gsp_replayable_faults) is unregistered from the old
            // session while it still answers.
            #[cfg(not(nv_rs_edu_guest))]
            crate::gsp_fault::teardown_gpu_unlocked(gpu_id);
            // The old session keeps serving until `install` replaces it, and this boot can
            // still fail before then: zero nothing of it now. Fence it against BAR1 scrubs and
            // carry everything it dirtied to the next teardown of this GPU.
            #[cfg(not(nv_rs_edu_guest))]
            crate::rmapi_node::fb_session_carry_unlocked(gpu_id);
            #[cfg(not(nv_rs_edu_guest))]
            unsafe { crate::chan_vram_pool::shutdown_unlocked(gpu_id) };
            #[cfg(not(nv_rs_edu_guest))]
            crate::uvm_node::pt_pool_shutdown_unlocked(gpu_id);
            #[cfg(not(nv_rs_edu_guest))]
            crate::rmapi_node::purge_ctrl_cache_unlocked(gpu_id);
        }
    }

    // Staged first load (`fsp_probe_only=1`): run read-only prechecks + FSP caps query and return.
    if gb202_fsp && fsp_probe_only {
        return probe_gb202_fsp_only(lease, pci);
    }

    let loaded = match unsafe { LoadedGspFirmware::request(pci, fw_family) } {
        Ok(fw) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, fw.size as u32) };
            fw
        }
        Err(err) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FW_STATUS, err as u32) };
            return Err(err);
        }
    };

    let profile = boot_id.profile().ok_or(-95)?;
    let fw = gsp_image::GspFirmware::parse(loaded.bytes()).map_err(|_| -22)?;
    let fwimage = fw.fwimage().ok_or(-22)?;
    let signature = fw.signature_for(&profile, false).ok_or(-22)?;

    // GA100 boots GSP-RM through SEC2 Booter with 580.178.04 (single-blob SWAP_RX) or 615.71.09
    // (dual-blob gsp_tu10x.bin + ucodes_tu10x.bin, MSGQ v2.0); select_gsp_boot_route above
    // refused every other Turing-class family and ABI pair.
    let abi = gsp_abi();
    if abi == GspAbiVersion::R615
        && !fw.validate_version(gsp_image::expected_fw_version(abi))
    {
        return Err(-22);
    }
    let loaded_ucodes = if abi == GspAbiVersion::R615 {
        let uc = unsafe { LoadedGspFirmware::request_ucodes(pci, fw_family) }?;
        gsp_image::UcodesBinHeader::parse(uc.bytes()).map_err(|_| -22)?;
        Some(uc)
    } else {
        None
    };

    let mut ws = HeapWorkspace::allocate()?;
    // Hopper/Blackwell support 52-bit sysmem DMA addressing; GA100/pre-Hopper stay at 47-bit.
    let mut dma = if hopper_plus {
        unsafe { LinuxDma::from_owned_pci(pci, 52) }
            .or_else(|_| unsafe { LinuxDma::from_owned_pci(pci, 47) })
            .or_else(|_| unsafe { LinuxDma::from_owned_pci(pci, 40) })
            .or_else(|_| unsafe { LinuxDma::from_owned_pci(pci, 32) })
    } else {
        unsafe { LinuxDma::from_owned_pci(pci, 47) }
            .or_else(|_| unsafe { LinuxDma::from_owned_pci(pci, 40) })
            .or_else(|_| unsafe { LinuxDma::from_owned_pci(pci, 32) })
    }
    .map_err(|e| e.0)?;

    let boot_bin = if tu102 {
        Some(gsp_booter_ga100::GSP_RM_BOOT.image)
    } else if gb202_fsp {
        Some(fsp_cot::GSP_RM_BOOT_GB202_PROD.image)
    } else {
        None
    };
    let fsp_fmc_bin = if gb202_fsp {
        Some(fsp_cot::GSP_FMC_GFW_PROD_GB202.image)
    } else {
        None
    };
    let ucodes_slice = loaded_ucodes.as_ref().map(|u| u.bytes());
    let boot_dma_ptr = match allocate_gsp_boot_dma(
        &mut dma,
        fwimage,
        signature,
        boot_bin,
        fsp_fmc_bin,
        ucodes_slice,
    ) {
        Ok(bd) => bd,
        Err(e) => {
            let _ = dma.close_in_place();
            return Err(e);
        }
    };
    let bd_ref = unsafe { &mut *boot_dma_ptr };
    let (r3_root_dma, r3_data_bytes) = {
        let r3 = bd_ref.radix3_elf.as_ref().ok_or(-22)?;
        (r3.root_dma(), r3.data_bytes())
    };
    unsafe {
        nv_rs_bringup_note(pci, NOTE_GSP_RADIX3_OK, r3_data_bytes as u32);
    }

    let mut next_seq_580 = 0u32;
    let mut tu102_ctx: Option<Tu102Context> = None;
    let mut gb202_chip_id0: Option<u32> = None;
    let mut fsp_clock_boost = false;
    // Cleared when GSP-RM may still be running and could not be stopped.
    let mut dma_safe = true;
    let outcome_res = (|| {
        let mut guard = unsafe { lease.lock_register_io() }?;
        if unsafe { nv_rs_unlock_ada_tensor() } {
            use nv_rs_core::gpu::ada_tensor_unlock::{try_unlock_ada_tensor, AdaUnlockStatus};
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            match try_unlock_ada_tensor(&mut guard) {
                AdaUnlockStatus::Unlocked { ss0_after, ss1_after, .. } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 1, 0, ss0_after, ss1_after);
                },
                AdaUnlockStatus::AlreadyUnlocked => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 2, 0, 0, 0);
                },
                AdaUnlockStatus::PlmLocked { plm } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 3, plm, 0, 0);
                },
                AdaUnlockStatus::UnsupportedArch { arch } => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 4, arch, 0, 0);
                },
                AdaUnlockStatus::BusError => unsafe {
                    nv_rs_ada_tensor_unlock_log(gpu_id, 5, 0, 0, 0);
                },
            }
        }

        if tu102 {
            let mut hw_touched = false;
            let res = boot_tu102_ga100(
                pci,
                &mut guard,
                &mut dma,
                bd_ref,
                ws.as_mut(),
                loaded.bytes(),
                boot_id,
                &mut next_seq_580,
                &mut tu102_ctx,
                &mut hw_touched,
            );
            // Without a session to own it (failed boot, or a level that does not keep
            // GSP-RM), stop GSP-RM and take WPR2 down before any of its memory is freed.
            if hw_touched && (res.is_err() || level < 9) {
                if let Some(ctx) = tu102_ctx {
                    let mut host = KernelSequencerHost {
                        pci,
                        regs: &mut guard,
                        reg_save_area: [0; 8],
                        tu102: Some(ctx),
                        gb202_chip_id0: None,
                    };
                    restore_saved_bar1_block(&mut host, ws.as_mut());
                    dma_safe = quiesce_tu102_for_release(&mut host, pci, &ctx, false, true);
                }
            }
            return res;
        }

        if gb202_fsp {
            let mut hw_touched = false;
            let mut cot_sent = false;
            let mut gsp_init_done = false;
            let res = boot_gb202_fsp(
                pci,
                &mut guard,
                &mut dma,
                bd_ref,
                ws.as_mut(),
                family,
                signature.len() as u64,
                &mut next_seq_580,
                &mut hw_touched,
                &mut cot_sent,
                &mut gsp_init_done,
                &mut fsp_clock_boost,
                &mut gb202_chip_id0,
            );
            if res.is_err() || level < 9 {
                let mut host = KernelSequencerHost {
                    pci,
                    regs: &mut guard,
                    reg_save_area: [0; 8],
                    tu102: None,
                    gb202_chip_id0,
                };
                if gsp_init_done {
                    // H2: GSP-RM reached GSP_INIT_DONE -> restore BAR1, send UNLOADING_GUEST_DRIVER,
                    // then wait for suspend + RISC-V halt (NEVER reset GSP engine 0x1103c0).
                    restore_saved_bar1_block(&mut host, ws.as_mut());
                    let unload_st =
                        send_580_unloading_guest_driver(&mut host, &dma, bd_ref, ws.as_mut());
                    let note_val = match unload_st {
                        Ok(s) => s.0,
                        Err(s) => 0x8000_0000 | s.0,
                    };
                    note(pci, NOTE_GSP_UNLOAD, note_val);
                    let (replied, unload_ok) = unload_reply_verdict(unload_st);
                    dma_safe = quiesce_gb202(
                        &mut host,
                        pci,
                        replied,
                        unload_ok,
                        fsp_clock_boost,
                        &mut ws.as_mut().rx_frame,
                    );
                    if res.is_err() || !dma_safe {
                        let err = res.as_ref().err().copied().unwrap_or(GSP_BOOT_DEAD_ERRNO);
                        unsafe { nv_rs_pci_mark_boot_dead(pci, err) };
                        note(pci, NOTE_GSP_BOOT_DEAD, err as u32);
                    }
                } else if cot_sent {
                    // B2 + H1: Boot failed BEFORE GSP_INIT_DONE after COT v2 was sent.
                    // NEVER write NV_PGSP_FALCON_ENGINE (0x1103c0) or poll RESET_PRIV_LEVEL_MASK.
                    // Dump FSP/GSP state, disable clock boost if enabled, clear BME, latch
                    // boot_dead, and LEAK DMA (dma_safe = false) so a live FSP/GSP cannot DMA
                    // into freed kernel pages.
                    note_gb202_fsp_state(&mut host, pci);
                    if fsp_clock_boost {
                        let _ = fsp_cot::fsp_send_clock_boost(
                            &mut host,
                            false,
                            &mut ws.as_mut().rx_frame,
                            fsp_cot::FSP_RPC_TIMEOUT_US,
                        );
                    }
                    if hw_touched {
                        let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
                    }
                    note(pci, NOTE_GSP_GB202_TEARDOWN, 0x8000_0040);
                    note(pci, NOTE_GSP_QUIESCE, 0x8000_0040);
                    let err = res.as_ref().err().copied().unwrap_or(GSP_BOOT_DEAD_ERRNO);
                    unsafe { nv_rs_pci_mark_boot_dead(pci, err) };
                    note(pci, NOTE_GSP_BOOT_DEAD, err as u32);
                    dma_safe = false;
                } else {
                    // Failed BEFORE COT v2 was sent (e.g. B1 precheck busy / firewall / secure boot).
                    if fsp_clock_boost {
                        let _ = fsp_cot::fsp_send_clock_boost(
                            &mut host,
                            false,
                            &mut ws.as_mut().rx_frame,
                            fsp_cot::FSP_RPC_TIMEOUT_US,
                        );
                    }
                    if hw_touched {
                        let _ = unsafe { nv_rs_pci_bus_master(pci, false) };
                    }
                    if let Err(err) = res {
                        unsafe { nv_rs_pci_mark_boot_dead(pci, err) };
                        note(pci, NOTE_GSP_BOOT_DEAD, err as u32);
                    }
                    dma_safe = true;
                }
            }
            return res;
        }

        // M2 defense in depth: Hopper/Blackwell/Rubin must never reach legacy direct RISC-V boot.
        if hopper_plus {
            return Err(-95);
        }

        let wpr_buf = bd_ref.wpr_dma.as_ref().ok_or(-22)?;
        let sig_buf = bd_ref.sig_dma.as_ref().ok_or(-22)?;
        let crash_buf = bd_ref.crash_dma.as_ref().ok_or(-22)?;
        let libos_buf = bd_ref.libos_args_dma.as_ref().ok_or(-22)?;
        let lmr = guard.read(REG_PFB_CSTATUS).unwrap_or(0);
        let fb_size = decode_local_memory_range(lmr).unwrap_or(GSP_DEFAULT_FB_SIZE);
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_FB_MB, (fb_size >> 20) as u32) };
        let cfg = GspBootConfig {
            boot_id,
            fb_size,
            wpr_meta_dma: wpr_buf.mapping.address,
            radix3_elf_dma: r3_root_dma,
            bootloader_dma: wpr_buf.mapping.address,
            bootloader_size: 0x1_0000,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0,
            bootloader_manifest_offset: 0,
            signature_dma: sig_buf.mapping.address,
            crash_report_dma: crash_buf.mapping.address,
            crash_report_size: 0x1000,
            mmu_lock_lo: None,
            ring_pages: GSP_RING_PAGES,
            max_poll_iters: GSP_BOOT_POLL_ITERS,
            confidential_compute: false,
        };
        let state = ws.as_mut();
        let _plan = gsp_transport::prepare_gsp_boot_for_abi(loaded.bytes(), &cfg, gsp_abi(), &mut state.wpr_meta)
            .map_err(status_errno)?;
        state.wpr_meta.write_le_bytes(&mut state.wpr_bytes).ok_or(-22)?;
        unsafe { dma.write_backing(&wpr_buf.backing, 0, &state.wpr_bytes) }.map_err(|e| e.0)?;
        dma.flush_backing(&wpr_buf.backing).map_err(|e| e.0)?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 2) };

        populate_580_boot_queues(pci, &mut dma, bd_ref, state, &mut next_seq_580, BootQueueProfile::ga100_libos2(), family)?;
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_MSGQ_OK, next_seq_580) };

        let handoff = GspBooterHandoff {
            boot_id,
            fw_family,
            fb_size,
            wpr_meta_dma: wpr_buf.mapping.address,
            libos_args_dma: libos_buf.mapping.address,
            radix3_elf_dma: r3_root_dma,
            radix3_elf_bytes: r3_data_bytes,
            signature_dma: sig_buf.mapping.address,
            signature_bytes: signature.len() as u64,
        };

        let mut host = KernelSequencerHost {
            pci,
            regs: &mut guard,
            reg_save_area: [0; 8],
            tu102: None,
            gb202_chip_id0: None,
        };
        if let Err(st) = launch_gsp_booter_hook(&mut host, &handoff) {
            unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BOOTER_STATUS, st.0) };
            return Err(status_errno(st));
        }
        unsafe { nv_rs_bringup_note(pci, NOTE_GSP_BOOTER_STATUS, 0) };

        let (indices, seq_cmds) = wait_580_init_and_handshake(
            pci,
            &mut host,
            &mut dma,
            bd_ref,
            state,
            &mut next_seq_580,
            GSP_BOOT_POLL_ITERS,
            true,
        )
        .map_err(status_errno)?;
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GSP_SEQ_CMDS, seq_cmds);
            nv_rs_bringup_note(pci, NOTE_GSP_STAGE, 3);
        }
        Ok(indices)
    })();

    match outcome_res {
        Ok(indices) if level >= 9 => {
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            // Extract and close any prior session's IRQ OUTSIDE GspRpcGuard before replacing.
            let old_irq = {
                let _guard = GspRpcGuard::lock();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                pool.by_gpu_mut(gpu_id).map(|s| s.take_irq())
            };
            if let Some(pair) = old_irq {
                close_ga100_irq(pair);
            }
            unsafe { nv_rs_ga100_hbm_cancel_backoff(gpu_id) };

            let intr_valid = ws.as_ref().intr_table_valid;
            let gsp_vec = ws.as_ref().intr_table.gsp_msgq_vector;
            let table_len = ws.as_ref().intr_table.table_len;
            let ns0_mask = ws.as_ref().intr_table.nonstall_leaf_masks[0];
            if intr_valid {
                unsafe {
                    nv_rs_bringup_note(
                        pci,
                        NOTE_GSP_INTR_TABLE,
                        (u32::from(table_len) << 16) | (gsp_vec & 0xffff),
                    );
                    nv_rs_bringup_note(pci, NOTE_GSP_INTR_NONSTALL, ns0_mask);
                }
            }
            let intr_profile = ga100_intr::IntrTreeProfile::for_arch(family);
            let irq_ctx_ptr = if unsafe { nv_rs_live_pci_irq() }
                && intr_valid
                && ws.as_ref().intr_table.has_valid_gsp_vector_for(intr_profile)
            {
                alloc_ga100_irq_context(gpu_id, pci, family, &ws.as_ref().intr_table)
            } else {
                ptr::null_mut()
            };

            let has_ga100_hbm = ws.as_ref().ga100_hbm_ctrl.is_some();
            if has_ga100_hbm {
                let _ = unsafe { nv_rs_hbm_slot_register(gpu_id) };
            }
            let hbm_slot = if has_ga100_hbm {
                unsafe { nv_rs_hbm_slot_lock(gpu_id) }
            } else {
                -1
            };
            let (probed_boot0, probed_boot42) = lease
                .boot()
                .map(|b| (b.boot0, b.boot42))
                .unwrap_or((0, gb202_chip_id0.unwrap_or(0)));
            {
                let _guard = GspRpcGuard::lock();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                if let Err((e, ws, dma)) = pool.install(
                    gpu_id,
                    pci,
                    family,
                    fw_family,
                    indices,
                    ws,
                    dma,
                    boot_dma_ptr,
                    tu102_ctx,
                    gb202_fsp,
                    gb202_chip_id0,
                    fsp_clock_boost,
                    probed_boot0,
                    probed_boot42,
                ) {
                    drop(_guard);
                    unsafe { nv_rs_hbm_slot_unlock(hbm_slot) };
                    if has_ga100_hbm {
                        unsafe { nv_rs_hbm_slot_release(gpu_id) };
                    }
                    free_ga100_irq_context(irq_ctx_ptr);
                    cleanup_failed_install(
                        pci,
                        ws,
                        dma,
                        boot_dma_ptr,
                        tu102_ctx,
                        gb202_fsp,
                        gb202_chip_id0,
                        fsp_clock_boost,
                        e,
                    );
                    return Err(e);
                }
                if has_ga100_hbm {
                    if let Some(session) = pool.by_gpu(gpu_id) {
                        if !session.workspace.is_null() {
                            let installed_ws = unsafe { &*session.workspace };
                            if let Some(ctrl) = installed_ws.ga100_hbm_ctrl.as_ref() {
                                publish_hbm_snapshot(
                                    gpu_id,
                                    ctrl,
                                    installed_ws.ga100_hbm_backoff.as_ref(),
                                );
                            }
                        }
                    }
                }
            }
            unsafe { nv_rs_hbm_slot_unlock(hbm_slot) };

            // Arm GA100 0xB81000 MSI IRQ OUTSIDE GspRpcGuard so IRQ enable/top/bh cannot
            // contend with install.
            if !irq_ctx_ptr.is_null() {
                if let Some(irq_handle) = arm_ga100_irq(pci, irq_ctx_ptr) {
                    let _guard = GspRpcGuard::lock();
                    let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                    if let Some(session) = pool.by_gpu_mut(gpu_id) {
                        session.irq_handle = irq_handle;
                        session.irq_ctx = irq_ctx_ptr;
                    } else {
                        drop(_guard);
                        close_ga100_irq((irq_handle, irq_ctx_ptr));
                    }
                } else {
                    free_ga100_irq_context(irq_ctx_ptr);
                }
            }
            Ok(())
        }
        res => {
            if dma_safe {
                unsafe { GspBootDmaSet::release_and_free(boot_dma_ptr, &mut dma) };
                let _ = dma.close_in_place();
                return res.map(|_| ());
            }
            // Otherwise `dma` drops open and keeps (and reports) its allocations: GSP-RM
            // could not be verified stopped, so it may still write to them, and the device
            // has been retired for GSP boots. A level < 9 boot that got as far as it was asked
            // to is reported as failed as well, so the opener is not told that a device it can
            // no longer boot is usable.
            match res {
                Ok(_) => Err(GSP_BOOT_DEAD_ERRNO),
                Err(e) => Err(e),
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use nv_rs_core::gpu::gsp_rpc::{
        cmdq_head_reg, msgq_head_reg, pack_message, unpack_message, AllocRootPayload,
        ContinuationSplitter, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
    };

    /// Pure mock BAR0 + sequencer host for unit-testing `GspRpcEngine` round-trips.
    struct MockGspHost {
        regs: [u32; 64],
    }

    impl MockGspHost {
        fn new() -> Self {
            Self { regs: [0; 64] }
        }

        fn idx(offset: u32) -> usize {
            ((offset >> 2) & 63) as usize
        }

        fn set_reg(&mut self, offset: u32, val: u32) {
            self.regs[Self::idx(offset)] = val;
        }
    }

    impl RegisterIo for MockGspHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs[Self::idx(offset)])
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs[Self::idx(offset)] = value;
            Ok(())
        }
    }

    impl SequencerHost for MockGspHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    fn push_gsp_reply(
        host: &mut MockGspHost,
        msgq: &mut [u8],
        msgq_head: &mut u32,
        func_id: u32,
        start_seq: u32,
        status: u32,
        payload: &[u8],
    ) {
        let mut split = ContinuationSplitter::new(
            func_id,
            payload,
            start_seq,
            0,
            GSP_PACKET_MAX_RPC_BYTES,
        )
        .unwrap();
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let mut first = true;
        while let Some((mut hdr, chunk)) = split.next_chunk() {
            hdr.rpc_result = if first { status } else { 0 };
            hdr.rpc_result_private = 0;
            first = false;
            let (len, _) = pack_message(&mut frame, hdr.sequence, &hdr, chunk).unwrap();
            *msgq_head = gsp_transport::write_ring_pages(
                msgq,
                GSP_RING_PAGES,
                *msgq_head,
                &frame[..len],
            )
            .unwrap();
            host.set_reg(msgq_head_reg(0).unwrap(), *msgq_head);
        }
    }

    #[test]
    fn gsp_rpc_engine_end_to_end_and_continuation_roundtrip() {
        let mut host = MockGspHost::new();
        let mut eng = GspRpcEngine::new(RingIndices::new(GSP_RING_PAGES), 16);
        let mut cmdq = [0u8; GSP_RING_BYTES];
        let mut msgq = [0u8; GSP_RING_BYTES];
        let mut scratch = [0u8; GSP_SCRATCH_BYTES];
        let mut tx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut rx_buf = [0u8; GSP_MAX_RPC_PAYLOAD];
        let mut msgq_head = 0u32;

        // 1. ALLOC_ROOT (0x02): pre-queue synthetic GSP reply at seq 0
        let root_reply = [0u8; ALLOC_ROOT_PAYLOAD_BYTES];
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::ALLOC_ROOT,
            0,
            0,
            &root_reply,
        );
        let st = eng
            .alloc_root(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                4242,
                b"cuda",
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(host.regs[MockGspHost::idx(cmdq_head_reg(0).unwrap())], 1);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 1);

        // Verify TX frame in cmdq[0..MSG_PAGE_BYTES]
        let (_seq, tx_rpc, tx_body) = unpack_message(&cmdq[..MSG_PAGE_BYTES]).unwrap();
        assert_eq!(tx_rpc.function, func::ALLOC_ROOT);
        assert_eq!(AllocRootPayload::decode(tx_body).unwrap().client, 0xc1d0_0001);

        // 2. MAP_MEMORY_DMA (0x0e): synthetic GSP assigns GPU VA 0x7f00_1000_0000
        let mut mdma = MapMemoryDmaPayload {
            client: 0xc1d0_0001,
            device: 0x0001_0001,
            dma: 0x0002_0001,
            memory: 0x0003_0001,
            offset: 0,
            length: 0x10000,
            flags: 0,
            dma_offset: 0,
        };
        let mut mdma_reply = [0u8; MAP_MEMORY_DMA_PAYLOAD_BYTES];
        let mut mdma_out = mdma;
        mdma_out.dma_offset = 0x0000_7f00_1000_0000;
        mdma_out.encode(&mut mdma_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::MAP_MEMORY_DMA,
            1,
            0,
            &mdma_reply,
        );
        let st = eng
            .map_memory_dma(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                &mut mdma,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(mdma.dma_offset, 0x0000_7f00_1000_0000);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, 2);

        // 3. Multi-page CONTINUATION_RECORD (0x47) GSP_RM_CONTROL (0x4c) round-trip (6000B payload)
        let mut big_params = [0u8; 6000];
        for (i, b) in big_params.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }
        let mut reply_params = big_params;
        reply_params[0] ^= 0xff;
        let hdr = RmControlHeader {
            client: 0xc1d0_0001,
            object: 0x0002_0001,
            cmd: 0x2080_0102,
            status: 0,
            params_size: big_params.len() as u32,
        };
        let mut ctrl_reply = [0u8; RM_CONTROL_HEADER_BYTES + 6000];
        let total = hdr.encode(&reply_params, &mut ctrl_reply).unwrap();
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::GSP_RM_CONTROL,
            2,
            0,
            &ctrl_reply[..total],
        );
        let st = eng
            .rm_control(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                0xc1d0_0001,
                0x0002_0001,
                0x2080_0102,
                &mut big_params,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        assert_eq!(big_params, reply_params);
        host.set_reg(NV_PGSP_CMDQ_TAIL_0, eng.indices.tx_head);

        // 4. UNLOADING_GUEST_DRIVER v1 (0x2f)
        let unload_reply = [0u8; UNLOADING_GUEST_DRIVER_V1_BYTES];
        let unload_seq = eng.indices.next_seq;
        push_gsp_reply(
            &mut host,
            &mut msgq,
            &mut msgq_head,
            func::UNLOADING_GUEST_DRIVER,
            unload_seq,
            0,
            &unload_reply,
        );
        let st = eng
            .unloading_guest_driver(
                &mut host,
                &mut cmdq,
                &msgq,
                &mut scratch,
                &mut tx_buf,
                &mut rx_buf,
                false,
                false,
                0,
            )
            .unwrap();
        assert_eq!(st, NvStatus::OK);
        let _ = NV_PGSP_MSGQ_TAIL_0;
    }

    #[test]
    fn decode_local_memory_range_ga100_cases() {
        // 48 GiB (mag=0x30, scale=0xa => 48 * 1 GiB)
        assert_eq!(decode_local_memory_range(0x0000_030a), Some(48u64 << 30));
        // 40 GiB (mag=0x28, scale=0xa => 40 * 1 GiB)
        assert_eq!(decode_local_memory_range(0x0000_028a), Some(40u64 << 30));
        // 48 GiB with ECC bit 30 set => 15/16 = 45 GiB
        assert_eq!(decode_local_memory_range(0x4000_030a), Some(45u64 << 30));
        assert_eq!(decode_local_memory_range(0x0000_050a), Some(80u64 << 30));
        assert_eq!(decode_local_memory_range(0x0000_028b), Some(80u64 << 30));
        assert_eq!(decode_local_memory_range(0xbadf_0000), None);
        assert_eq!(decode_local_memory_range(u32::MAX), None);
        assert_eq!(decode_local_memory_range(0), None);
    }

    #[test]
    fn m2_select_gsp_boot_route_hard_refuses_hopper_blackwell_on_non_fsp_paths() {
        use nv_rs_core::gpu::gsp_boot::select_gsp_boot_route;
        // GB202 with 580 ABI -> FSP COT route.
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Blackwell2,
                GspFirmwareChipFamily::Gb20x,
                GspAbiVersion::R580
            ),
            Ok(GspBootRoute::Gb202FspCot)
        );
        // GB202 with default 620 ABI -> hard-refused (-EOPNOTSUPP = -95).
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Blackwell2,
                GspFirmwareChipFamily::Gb20x,
                GspAbiVersion::R620
            ),
            Err(-95)
        );
        // Hopper, Blackwell1 (GB100), and Rubin hard-refused for both 580 and 620 ABIs.
        for (fam, fw) in [
            (ArchFamily::Hopper, GspFirmwareChipFamily::Gh100),
            (ArchFamily::Blackwell1, GspFirmwareChipFamily::Gb10x),
            (ArchFamily::Rubin, GspFirmwareChipFamily::Gb20x),
        ] {
            assert_eq!(select_gsp_boot_route(fam, fw, GspAbiVersion::R580), Err(-95));
            assert_eq!(select_gsp_boot_route(fam, fw, GspAbiVersion::R620), Err(-95));
        }
        // GA100 with 580 or 615 ABI routes to Tu102Ga100Booter; 620 ABI refused.
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Ampere,
                GspFirmwareChipFamily::Ga100,
                GspAbiVersion::R580
            ),
            Ok(GspBootRoute::Tu102Ga100Booter)
        );
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Ampere,
                GspFirmwareChipFamily::Ga100,
                GspAbiVersion::R615
            ),
            Ok(GspBootRoute::Tu102Ga100Booter)
        );
        // 615.71.09 is a GA100 ABI here: GB202 under 615 is refused.
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Blackwell2,
                GspFirmwareChipFamily::Gb20x,
                GspAbiVersion::R615
            ),
            Err(-95)
        );
        assert_eq!(
            select_gsp_boot_route(
                ArchFamily::Ampere,
                GspFirmwareChipFamily::Ga100,
                GspAbiVersion::R620
            ),
            Err(-95)
        );
    }

    #[test]
    fn b1_hopper_plus_refuses_partial_bringup_levels() {
        // Level 0 is always refused.
        assert_eq!(validate_gsp_bringup_level(false, false, false, 0), Err(-95));
        assert_eq!(validate_gsp_bringup_level(true, true, false, 0), Err(-95));
        assert_eq!(validate_gsp_bringup_level(true, true, true, 0), Err(-95));
        // GA100 (pre-Hopper) still permits partial bringup levels 1..=9.
        for lvl in 1..=9 {
            assert_eq!(validate_gsp_bringup_level(false, false, false, lvl), Ok(()));
        }
        // Hopper/Blackwell/Rubin refuse partial levels 1..=8 unless GB202 fsp_probe_only=1.
        for lvl in 1..=8 {
            assert_eq!(validate_gsp_bringup_level(true, true, false, lvl), Err(-95));
            assert_eq!(validate_gsp_bringup_level(true, false, false, lvl), Err(-95));
            assert_eq!(validate_gsp_bringup_level(true, false, true, lvl), Err(-95));
            assert_eq!(validate_gsp_bringup_level(true, true, true, lvl), Ok(()));
        }
        // Level 9 is allowed for Hopper/Blackwell/Rubin.
        assert_eq!(validate_gsp_bringup_level(true, true, false, 9), Ok(()));
        assert_eq!(validate_gsp_bringup_level(true, true, true, 9), Ok(()));
    }

    // The C functions the teardown and sequencer wiring call, as stand-ins for this host test
    // build (pci_adapter.c and gpu_owner.c are not linked into it): `pci` points at a FakePci.

    /// What the C side records for one PCI adapter: bringup notes, bus mastering, BAR0 writes,
    /// and the boot latch (first errno sticks, a non-negative one becomes `-EIO`, as in
    /// pci_adapter.c).
    #[derive(Default)]
    pub(crate) struct FakePci {
        notes: Vec<(u32, u32)>,
        master: bool,
        pub(crate) boot_dead: i32,
        pub(crate) bar0_reads: Vec<u64>,
        /// BAR0 writes, `(offset, value)` (`nv_rs_pci_write32`).
        pub(crate) bar0_writes: Vec<(u64, u32)>,
        pub(crate) bar0_reg_values: std::collections::HashMap<u64, u32>,
        /// `(offset, gpu_id)`: a BAR0 read of `offset` runs PCI `.shutdown` for `gpu_id`
        /// (`nv_rs_gsp_mark_shutdown`, which takes no lock) before it returns.
        shutdown_on_read: Option<(u64, u32)>,
        /// `(offset, errno)`: fail `nv_rs_pci_read32` at `offset` with `errno`.
        pub(crate) fail_read_offset: Option<(u64, i32)>,
        /// `(offset, errno)`: fail `nv_rs_pci_write32` at `offset` with `errno`.
        pub(crate) fail_write_offset: Option<(u64, i32)>,
    }

    impl FakePci {
        pub(crate) fn token(&mut self) -> *mut c_void {
            (self as *mut Self).cast()
        }

        fn note(&self, code: u32) -> Option<u32> {
            self.notes.iter().rev().find(|n| n.0 == code).map(|n| n.1)
        }

        /// The last NOTE_GSP_UNLOAD (a teardown's unload reply) noted on this adapter.
        pub(crate) fn unload_note(&self) -> Option<u32> {
            self.note(NOTE_GSP_UNLOAD)
        }

        /// Whether the device was retired ([`retire_gsp_boot`]).
        pub(crate) fn retired(&self) -> bool {
            self.boot_dead != 0
        }

        /// The last NOTE_GSP_QUIESCE (the GA100 or GB202 route's stop verdict) noted.
        pub(crate) fn quiesce_note(&self) -> Option<u32> {
            self.note(NOTE_GSP_QUIESCE)
        }

        /// BAR0 reads back what the teardown route of `shape` reads from a GSP that its unload
        /// stopped: GSP-RM suspended (MAILBOX0); on GA100 the RISC-V core inactive, the GSP and
        /// SEC2 Falcon cores halted, WPR2 down and a production debug fuse (as
        /// `TeardownHost::running(false)` reads after its resets); on GB202 the RISC-V core
        /// halted. Anything else reads 0.
        pub(crate) fn seed_stopped_gsp(&mut self, shape: TestTeardownShape) {
            use nv_rs_core::gpu::gsp_falcon_hs::{flcn, reg, GSP_GA100, SEC2_GA100};
            let regs: &[(u32, u32)] = match shape {
                TestTeardownShape::LegacyDirect => &[],
                TestTeardownShape::Ga100Booter => &[
                    (GSP_GA100.base + flcn::MAILBOX0, gsp_falcon_hs::GSP_PROCESSOR_SUSPENDED),
                    (GSP_GA100.riscv_base + flcn::RISCV_CORE_SWITCH_RISCV_STATUS, 0),
                    (GSP_GA100.base + flcn::CPUCTL, 0x10),
                    (SEC2_GA100.base + flcn::CPUCTL, 0x10),
                    (reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI, 0),
                    (reg::NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS_GA100, 1),
                ],
                TestTeardownShape::Gb202Fsp => &[
                    (fsp_cot::reg::NV_PGSP_FALCON_MAILBOX0, fsp_cot::reg::GSP_PROCESSOR_SUSPENDED_MAILBOX0),
                    (fsp_cot::reg::NV_PGSP_RISCV_CPUCTL, fsp_cot::reg::RISCV_CPUCTL_HALTED_BIT),
                ],
            };
            for &(offset, value) in regs {
                self.bar0_reg_values.insert(u64::from(offset), value);
            }
        }
    }

    unsafe fn fake_pci<'a>(pci: *mut c_void) -> Option<&'a mut FakePci> {
        pci.cast::<FakePci>().as_mut()
    }

    #[no_mangle]
    extern "C" fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32) {
        if let Some(p) = unsafe { fake_pci(pci) } {
            p.notes.push((code, value));
        }
    }

    #[no_mangle]
    extern "C" fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32 {
        match unsafe { fake_pci(pci) } {
            Some(p) => {
                p.master = enabled;
                0
            }
            None => -22,
        }
    }

    #[no_mangle]
    extern "C" fn nv_rs_pci_mark_boot_dead(pci: *mut c_void, err: i32) {
        if let Some(p) = unsafe { fake_pci(pci) } {
            if p.boot_dead == 0 {
                p.boot_dead = if err < 0 { err } else { -5 };
            }
        }
    }

    #[no_mangle]
    extern "C" fn nv_rs_pci_boot_dead_err(pci: *mut c_void) -> i32 {
        unsafe { fake_pci(pci) }.map_or(-19, |p| p.boot_dead)
    }

    #[no_mangle]
    extern "C" fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32 {
        let (v, shutdown, fail_err) = if let Some(p) = unsafe { fake_pci(pci) } {
            p.bar0_reads.push(offset);
            (
                *p.bar0_reg_values.get(&offset).unwrap_or(&0),
                p.shutdown_on_read.filter(|&(reg, _)| reg == offset),
                p.fail_read_offset.filter(|&(reg, _)| reg == offset).map(|(_, e)| e),
            )
        } else {
            return -22;
        };
        if let Some((_, gpu_id)) = shutdown {
            nv_rs_gsp_mark_shutdown(gpu_id);
        }
        if let Some(err) = fail_err {
            return err;
        }
        if value.is_null() {
            return -22;
        }
        unsafe { *value = v };
        0
    }

    #[no_mangle]
    extern "C" fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32 {
        match unsafe { fake_pci(pci) } {
            Some(p) => {
                if let Some((_, err)) = p.fail_write_offset.filter(|&(reg, _)| reg == offset) {
                    return err;
                }
                p.bar0_writes.push((offset, value));
                0
            }
            None => -22,
        }
    }

    #[no_mangle]
    extern "C" fn nv_rs_os_sleep_us(_us: u32) {}

    #[no_mangle]
    extern "C" fn nv_rs_os_busy_us(_us: u32) {}

    pub(crate) static TEST_L2_EVICT_ENABLED: AtomicBool = AtomicBool::new(true);
    pub(crate) static TEST_MC_NONSTALL_DRAIN_ENABLED: AtomicBool = AtomicBool::new(false);
    pub(crate) static TEST_UVM_DESTROY_TLB_FLUSH: AtomicBool = AtomicBool::new(true);
    pub(crate) static TEST_L2_WARN_CALLS: AtomicU32 = AtomicU32::new(0);
    pub(crate) static TEST_L2_LATCH_WARN_CALLS: AtomicU32 = AtomicU32::new(0);
    pub(crate) static TEST_L2_QUARANTINE_LOGS: AtomicU32 = AtomicU32::new(0);
    pub(crate) static TEST_L2_QUARANTINE_TEARDOWN_LOGS: AtomicU32 = AtomicU32::new(0);

    #[no_mangle]
    extern "C" fn nv_rs_l2_sysmem_evict_enabled() -> bool {
        TEST_L2_EVICT_ENABLED.load(Ordering::SeqCst)
    }

    #[no_mangle]
    extern "C" fn nv_rs_mc_service_nonstall_drain_enabled() -> bool {
        TEST_MC_NONSTALL_DRAIN_ENABLED.load(Ordering::SeqCst)
    }

    #[no_mangle]
    extern "C" fn nv_rs_uvm_destroy_tlb_flush_enabled() -> bool {
        TEST_UVM_DESTROY_TLB_FLUSH.load(Ordering::SeqCst)
    }

    #[no_mangle]
    extern "C" fn nv_rs_gsp_l2_evict_warn(
        _pci: *mut c_void,
        _gpu_id: u32,
        _status_code: u32,
        _reg: u32,
        _last_val: u32,
        _elapsed_ns: u64,
    ) {
        TEST_L2_WARN_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    #[no_mangle]
    extern "C" fn nv_rs_gsp_l2_evict_latch_warn(
        _pci: *mut c_void,
        _gpu_id: u32,
        _status_code: u32,
        _reg: u32,
        _last_val: u32,
        _timeouts: u32,
        _faults: u32,
    ) {
        TEST_L2_LATCH_WARN_CALLS.fetch_add(1, Ordering::SeqCst);
    }

    #[no_mangle]
    extern "C" fn nv_rs_gsp_l2_quarantine_log(
        _pci: *mut c_void,
        _gpu_id: u32,
        _pages: u64,
        _total_pages: u64,
        _total_events: u32,
        on_teardown: bool,
    ) {
        if on_teardown {
            TEST_L2_QUARANTINE_TEARDOWN_LOGS.fetch_add(1, Ordering::SeqCst);
        } else {
            TEST_L2_QUARANTINE_LOGS.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A live session of `family` for `gpu_id` in the global pool, generation `generation`,
    /// with BAR0 on `pci`: what the direct BAR0 helpers read of a session `install` left (they
    /// use no workspace or DMA; a GA100 one also has its Booter context). Returns its pool slot.
    pub(crate) fn install_fake_session(
        gpu_id: u32,
        generation: u64,
        pci: *mut c_void,
        family: ArchFamily,
    ) -> usize {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let i = pool
            .sessions
            .iter()
            .position(|s| !s.is_active())
            .expect("a free session");
        let s = &mut pool.sessions[i];
        s.health.reset();
        s.pci = pci;
        s.family = family;
        s.chip = match family {
            ArchFamily::Turing => GspFirmwareChipFamily::Tu10x,
            ArchFamily::Ampere => GspFirmwareChipFamily::Ga100,
            ArchFamily::Ada => GspFirmwareChipFamily::Ad10x,
            ArchFamily::Hopper => GspFirmwareChipFamily::Gh100,
            ArchFamily::Blackwell1 => GspFirmwareChipFamily::Gb10x,
            ArchFamily::Blackwell2 | ArchFamily::Rubin => GspFirmwareChipFamily::Gb20x,
            _ => GspFirmwareChipFamily::Null,
        };
        s.tu102 = matches!(family, ArchFamily::Ampere).then(teardown_ctx);
        (s.probed_boot0, s.probed_boot42) = match family {
            ArchFamily::Ampere => (0x1700_00a1, 0),
            ArchFamily::Blackwell2 => (0, 0x1b2a_1000),
            _ => (0, 0),
        };
        s.doorbell_t0_disambig.store(0, Ordering::Relaxed);
        s.generation.store(generation, Ordering::Release);
        s.shutdown.store(false, Ordering::Release);
        s.gpu_id.store(gpu_id, Ordering::Relaxed);
        s.active.store(true, Ordering::Release);
        i
    }

    pub(crate) fn set_fake_session_boot(i: usize, boot0: u32, boot42: u32) {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        pool.sessions[i].probed_boot0 = boot0;
        pool.sessions[i].probed_boot42 = boot42;
    }

    pub(crate) fn retire_fake_session(i: usize) {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let s = &mut pool.sessions[i];
        s.active.store(false, Ordering::Release);
        s.gpu_id.store(0, Ordering::Relaxed);
        s.generation.store(0, Ordering::Release);
        s.probed_boot0 = 0;
        s.probed_boot42 = 0;
        s.doorbell_t0_disambig.store(0, Ordering::Relaxed);
        s.shutdown.store(false, Ordering::Release);
        s.health.reset();
        s.pci = ptr::null_mut();
        s.tu102 = None;
        s.chip = GspFirmwareChipFamily::Null;
    }

    pub(crate) fn set_fake_session_fatal(i: usize, fatal: bool) {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        pool.sessions[i].health.fatal = fatal;
    }

    /// For tests outside this module: a live GA100 session for `gpu_id` whose BAR0 reads
    /// ([`read_session_bar0`]) return `regs` (any other offset reads 0). Returns its pool slot
    /// and the fake device, which [`test_retire_fake_ga100_session`] takes back.
    pub(crate) fn test_install_fake_ga100_session(
        gpu_id: u32,
        regs: &[(u64, u32)],
    ) -> (usize, *mut c_void) {
        let pci: *mut FakePci = Box::into_raw(Box::default());
        for &(offset, value) in regs {
            unsafe { (*pci).bar0_reg_values.insert(offset, value) };
        }
        (install_fake_session(gpu_id, 0x6d6d, pci.cast(), ArchFamily::Ampere), pci.cast())
    }

    pub(crate) fn test_retire_fake_ga100_session(slot: usize, pci: *mut c_void) {
        retire_fake_session(slot);
        drop(unsafe { Box::from_raw(pci.cast::<FakePci>()) });
    }

    /// Installs a fake session with explicit `(chip, family, probed_boot42, generation)` for
    /// cross-module tests (e.g. `ce_pt` init/self-test/teardown on both GA100 and GB202).
    pub(crate) fn test_install_fake_session_full(
        gpu_id: u32,
        generation: u64,
        chip: GspFirmwareChipFamily,
        family: ArchFamily,
        probed_boot42: u32,
        regs: &[(u64, u32)],
    ) -> (usize, *mut c_void) {
        let pci: *mut FakePci = Box::into_raw(Box::default());
        for &(offset, value) in regs {
            unsafe { (*pci).bar0_reg_values.insert(offset, value) };
        }
        let slot = install_fake_session(gpu_id, generation, pci.cast(), family);
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].chip = chip;
            pool.sessions[slot].probed_boot42 = probed_boot42;
        }
        (slot, pci.cast())
    }

    pub(crate) fn test_set_session_fatal(slot: usize, fatal: bool) {
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].health.fatal = fatal;
        }
    }

    pub(crate) fn test_set_gpu_shutdown_flag(gpu_id: u32, down: bool) {
        if down {
            for s in SHUTDOWN_GPUS.iter() {
                let cur = s.load(Ordering::Acquire);
                if cur == gpu_id {
                    break;
                }
                if cur == 0
                    && s.compare_exchange(0, gpu_id, Ordering::AcqRel, Ordering::Acquire).is_ok()
                {
                    break;
                }
            }
        } else {
            for s in SHUTDOWN_GPUS.iter() {
                if s.load(Ordering::Acquire) == gpu_id {
                    let _ = s.compare_exchange(gpu_id, 0, Ordering::AcqRel, Ordering::Acquire);
                }
            }
        }
    }

    /// gems' `.shutdown` contract covers the direct BAR0 work outside the RPC path too
    /// (merge-train S10): once `nv_rs_gsp_mark_shutdown` ran for a GPU, the CE scrubber's
    /// doorbell, the replayable fault registers, the L2 flushes, and nonstall drain leave it
    /// alone, as `forward_escape` and the IRQ drain already did. On GB202 the live L2 flush
    /// takes only the `NV_XAL_EP_UFLUSH` token registers, never GM200's `NV_UFLUSH`.
    #[test]
    fn a_shut_down_gpu_takes_no_doorbell_or_direct_register_access() {
        let _lock = crate::test_lock::lock();
        // A GPU id no other test uses: the shutdown mark is sticky for the process.
        const GPU: u32 = 0x00fe_5d00;
        const TOKEN: u32 = (5 << 16) | 0x1d;
        let doorbell = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x90;
        let pci: *mut FakePci = Box::into_raw(Box::default());
        let writes = || unsafe { (*pci).bar0_writes.clone() };
        let generation = 0x5d5d;
        let slot = install_fake_session(GPU, generation, pci.cast(), ArchFamily::Ampere);

        assert!(ring_usermode_doorbell(GPU, generation, TOKEN));
        assert!(
            !ring_usermode_doorbell(GPU, generation + 1, TOKEN),
            "another session"
        );
        assert_eq!(with_ga100_regs(GPU, generation, |_| 7), Some(7));
        assert!(flush_l2_dirty_and_fb(GPU));
        assert!(gpu_mmio_healthy(GPU));
        assert_eq!(
            writes(),
            [(doorbell, TOKEN), (0x0007_0010, 1), (0x0007_0000, 1)]
        );

        nv_rs_gsp_mark_shutdown(GPU);
        assert!(is_gpu_shutdown(GPU));
        assert!(!gpu_mmio_healthy(GPU));
        assert!(!ring_usermode_doorbell(GPU, generation, TOKEN));
        assert_eq!(with_ga100_regs(GPU, generation, |_| 7), None);
        assert!(!flush_l2_dirty_and_fb(GPU));
        let reads_before = unsafe { (*pci).bar0_reads.len() };
        assert_eq!(
            flush_gpu_l2_sysmem(GPU, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::GspHandled(nv_rs_core::gpu::chip_arch::EvictStatus::HardwareFault {
                reg: 0,
                last_val: 0,
            })
        );
        service_nonstall_interrupts(GPU);
        assert_eq!(unsafe { (*pci).bar0_reads.len() }, reads_before, "no BAR0 read after .shutdown");
        assert_eq!(writes().len(), 3, "no BAR0 write after .shutdown");

        retire_fake_session(slot);
        drop(unsafe { Box::from_raw(pci) });

        // GB202 at default param 0 (vram_scrub_ce_gb202=0): no doorbell (zero BAR0 reads/writes),
        // no GA100 window, and the live flush reads only the 3 XAL_EP token pairs (no BAR0 write
        // to 0x70010 / 0x70000). After .shutdown, neither doorbell nor flushes touch BAR0.
        const GB202: u32 = 0x00fe_5d01;
        const GB202_TOKEN: u32 = 0x400d_0003;
        let pci: *mut FakePci = Box::into_raw(Box::default());
        let reads = || unsafe { (*pci).bar0_reads.clone() };
        let gb_writes = || unsafe { (*pci).bar0_writes.clone() };
        let slot = install_fake_session(GB202, generation, pci.cast(), ArchFamily::Blackwell2);
        let xal_ep: [u64; 6] = [
            0x0010_f800, 0x0010_f804, 0x0010_f810, 0x0010_f814, 0x0010_f800, 0x0010_f804,
        ];
        assert!(!ring_usermode_doorbell(GB202, generation, GB202_TOKEN));
        assert!(reads().is_empty(), "no BAR0 read when vram_scrub_ce_gb202=0");
        assert!(gb_writes().is_empty(), "no BAR0 write when vram_scrub_ce_gb202=0");
        assert_eq!(with_ga100_regs(GB202, generation, |_| 7), None);
        assert!(flush_l2_dirty_and_fb(GB202));
        assert!(gpu_mmio_healthy(GB202));
        assert_eq!(reads(), xal_ep);
        assert!(gb_writes().is_empty());

        nv_rs_gsp_mark_shutdown(GB202);
        assert!(is_gpu_shutdown(GB202));
        assert!(!gpu_mmio_healthy(GB202));
        assert!(!ring_usermode_doorbell(GB202, generation, GB202_TOKEN));
        assert!(!flush_l2_dirty_and_fb(GB202));
        assert_eq!(
            flush_gpu_l2_sysmem(GB202, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::GspHandled(nv_rs_core::gpu::chip_arch::EvictStatus::HardwareFault {
                reg: 0,
                last_val: 0,
            })
        );
        service_nonstall_interrupts(GB202);
        assert_eq!(reads(), xal_ep, "no BAR0 read after .shutdown");
        assert!(gb_writes().is_empty(), "no BAR0 write after .shutdown");

        retire_fake_session(slot);
        drop(unsafe { Box::from_raw(pci) });
    }

    /// GB202 `ring_usermode_doorbell` gates Blackwell2 on `vram_scrub_ce_gb202=1` and impl 0x2,
    /// rejects `boot_dead != 0` and bad `TIME_0` (`0xffff_ffff` / PRI error) before writing
    /// `0x00bb_0090`, refuses fatal / shutdown / wrong-generation sessions with zero BAR0 traffic,
    /// keeps GA100 on its single BAR0 write, and refuses unsupported families (Ada, Rubin).
    #[test]
    fn gb202_doorbell_orders_flush_and_refuses_fatal_or_unsupported() {
        struct ResetGb202Param;
        impl Drop for ResetGb202Param {
            fn drop(&mut self) {
                crate::rmapi_node::test_set_vram_scrub_ce(false, false);
            }
        }
        let _lock = crate::test_lock::lock();
        let _reset = ResetGb202Param;
        const GPU: u32 = 0x00fe_5d09;
        const GPU_SD: u32 = 0x00fe_5d0a;
        const TOKEN: u32 = 0x400e_0001;
        let time0 = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x80;
        let doorbell = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x90;

        let mut pci = FakePci::default();
        let slot = install_fake_session(GPU, 0x5d09, pci.token(), ArchFamily::Blackwell2);
        assert_eq!(session_family(GPU), Some(GspFirmwareChipFamily::Gb20x));
        assert_eq!(session_arch_family(GPU), Some(ArchFamily::Blackwell2));
        assert_eq!(session_chip_implementation(GPU), Some(0x2));

        use nv_rs_core::gpu::ce_scrub_channel::doorbell_refuse as r;
        // Code 1 (INVALID_ARGS) and Code 2 (NO_SESSION): zero BAR0 access.
        assert_eq!(ring_usermode_doorbell_checked(0, 0x5d09, TOKEN), Err(r::INVALID_ARGS));
        assert_eq!(ring_usermode_doorbell_checked(GPU, 0, TOKEN), Err(r::INVALID_ARGS));
        assert_eq!(
            ring_usermode_doorbell_checked(0x00fe_5dff, 0x5d09, TOKEN),
            Err(r::NO_SESSION)
        );

        // Code 7 (GB202_OPT_IN_OFF): param 0 refused with zero BAR0 reads and writes (Row 12).
        crate::rmapi_node::test_set_vram_scrub_ce(true, false);
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::GB202_OPT_IN_OFF)
        );
        assert!(pci.bar0_reads.is_empty());
        assert!(pci.bar0_writes.is_empty());
        assert_eq!(session_doorbell_t0_disambig(GPU), 0);

        // Positive control (vram_scrub_ce_gb202=1): TIME_0 read then doorbell write with bit-30
        // token preserved; normal TIME_0 does not increment t0_disambig.
        crate::rmapi_node::test_set_vram_scrub_ce(true, true);
        assert_eq!(ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN), Ok(()));
        assert_eq!(pci.bar0_reads, [time0]);
        assert_eq!(pci.bar0_writes, [(doorbell, TOKEN)]);
        assert_eq!(session_doorbell_t0_disambig(GPU), 0);

        // Code 9 (BOOT_DEAD): boot_dead != 0 refused with zero additional BAR0 reads or writes.
        pci.boot_dead = -5;
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::BOOT_DEAD)
        );
        assert_eq!(pci.bar0_reads.len(), 1);
        assert_eq!(pci.bar0_writes.len(), 1);
        pci.boot_dead = 0;

        const BOOT42_REG: u64 = 0x0000_0a00;
        const GB202_BOOT42: u32 = 0x1b2a_1000;

        // Code 10 (TIME0_READ_ERR): PCI read error on TIME_0 refuses immediately.
        pci.fail_read_offset = Some((time0, -5));
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::TIME0_READ_ERR)
        );
        assert_eq!(pci.bar0_reads, [time0, time0]);
        assert_eq!(pci.bar0_writes.len(), 1);
        pci.fail_read_offset = None;

        // Code 11 (TIME0_ALL_ONES): TIME_0 == 0xffff_ffff refuses without reading PMC_BOOT_42.
        pci.bar0_reg_values.insert(time0, 0xffff_ffff);
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::TIME0_ALL_ONES)
        );
        assert_eq!(pci.bar0_reads, [time0, time0, time0]);
        assert_eq!(pci.bar0_writes.len(), 1);
        assert_eq!(session_doorbell_t0_disambig(GPU), 0);

        // Code 15 (TIME0_BAD_PRI, L6): unaligned 0xbad* with low bits [4:0] set refuses
        // immediately without reading PMC_BOOT_42, ringing doorbell, or bumping t0_disambig.
        pci.bar0_reg_values.insert(BOOT42_REG, GB202_BOOT42);
        for bad_pri in [0xbadf_ffffu32, 0xbadf_1234, 0xbad0_0001, 0xbad0_0010] {
            let reads_before = pci.bar0_reads.len();
            pci.bar0_reg_values.insert(time0, bad_pri);
            assert_eq!(
                ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
                Err(r::TIME0_BAD_PRI),
                "bad_pri={bad_pri:#010x}"
            );
            assert_eq!(&pci.bar0_reads[reads_before..], &[time0]);
            assert_eq!(pci.bar0_writes.len(), 1);
        }
        assert_eq!(session_doorbell_t0_disambig(GPU), 0);

        // Aligned 32 ns wrap 0xbad0_1200 with matching PMC_BOOT_42: disambiguated as live,
        // doorbell write succeeds, and t0_disambig increments.
        let reads_before = pci.bar0_reads.len();
        pci.bar0_reg_values.insert(time0, 0xbad0_1200);
        assert_eq!(ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN), Ok(()));
        assert_eq!(&pci.bar0_reads[reads_before..], &[time0, BOOT42_REG]);
        assert_eq!(pci.bar0_writes, [(doorbell, TOKEN), (doorbell, TOKEN)]);
        assert_eq!(session_doorbell_t0_disambig(GPU), 1);

        // Code 12 (BOOT42_READ_ERR): PCI read error on PMC_BOOT_42 refuses without incrementing.
        pci.fail_read_offset = Some((BOOT42_REG, -5));
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::BOOT42_READ_ERR)
        );
        assert_eq!(pci.bar0_writes.len(), 2);
        assert_eq!(session_doorbell_t0_disambig(GPU), 1);
        pci.fail_read_offset = None;

        // Code 14 (WRITE_ERR) on GB202 even after a confirmed 0xbad* wrap: refuses and does NOT
        // increment t0_disambig.
        pci.fail_write_offset = Some((doorbell, -5));
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::WRITE_ERR)
        );
        assert_eq!(pci.bar0_writes.len(), 2);
        assert_eq!(session_doorbell_t0_disambig(GPU), 1);
        pci.fail_write_offset = None;

        // Code 13 (BOOT42_MISMATCH): aligned 0xbadf_1220 with bad PMC_BOOT_42 (PRI fault,
        // all-ones, zero, or mismatched chip): refused before doorbell write.
        pci.bar0_reg_values.insert(time0, 0xbadf_1220);
        for bad_boot42 in [0xbadf_5678u32, u32::MAX, 0x0000_0000, 0x1b3a_1000] {
            let reads_before = pci.bar0_reads.len();
            pci.bar0_reg_values.insert(BOOT42_REG, bad_boot42);
            assert_eq!(
                ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
                Err(r::BOOT42_MISMATCH),
                "bad_boot42={bad_boot42:#010x}"
            );
            assert_eq!(&pci.bar0_reads[reads_before..], &[time0, BOOT42_REG]);
            assert_eq!(pci.bar0_writes.len(), 2);
        }
        assert_eq!(session_doorbell_t0_disambig(GPU), 1);
        pci.bar0_reg_values.remove(&time0);
        pci.bar0_reg_values.remove(&BOOT42_REG);
        let reads_after_time0 = pci.bar0_reads.len();

        // Code 8 (CHIP_IMPL_MISMATCH): non-GB202 die (GB203 impl 0x3) or missing boot42 (0).
        set_fake_session_boot(slot, 0, 0x1b3a_1000);
        assert_eq!(session_chip_implementation(GPU), Some(0x3));
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::CHIP_IMPL_MISMATCH)
        );
        set_fake_session_boot(slot, 0, 0);
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::CHIP_IMPL_MISMATCH)
        );
        assert_eq!(pci.bar0_reads.len(), reads_after_time0);
        assert_eq!(pci.bar0_writes.len(), 2);
        set_fake_session_boot(slot, 0, GB202_BOOT42);

        // Code 4 (GENERATION_MISMATCH): wrong generation refused, zero BAR0 access.
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d0a, TOKEN),
            Err(r::GENERATION_MISMATCH)
        );
        assert_eq!(pci.bar0_reads.len(), reads_after_time0);
        assert_eq!(pci.bar0_writes.len(), 2);

        // Code 5 (FATAL_SESSION): fatal session refused, zero BAR0 access.
        set_fake_session_fatal(slot, true);
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d09, TOKEN),
            Err(r::FATAL_SESSION)
        );
        assert_eq!(pci.bar0_reads.len(), reads_after_time0);
        assert_eq!(pci.bar0_writes.len(), 2);
        retire_fake_session(slot);

        // Code 3 (INACTIVE_OR_SHUTDOWN): PCI .shutdown with vram_scrub_ce_gb202=1, zero BAR0.
        let mut sd_pci = FakePci::default();
        let sd_slot = install_fake_session(GPU_SD, 0x5d10, sd_pci.token(), ArchFamily::Blackwell2);
        nv_rs_gsp_mark_shutdown(GPU_SD);
        assert_eq!(
            ring_usermode_doorbell_checked(GPU_SD, 0x5d10, TOKEN),
            Err(r::INACTIVE_OR_SHUTDOWN)
        );
        assert!(sd_pci.bar0_reads.is_empty());
        assert!(sd_pci.bar0_writes.is_empty());
        retire_fake_session(sd_slot);

        // GA100 stays on its single BAR0 write (no TIME_0 read) even with gb202 param off,
        // and surfaces Code 14 (WRITE_ERR) if the BAR0 write fails.
        crate::rmapi_node::test_set_vram_scrub_ce(true, false);
        let mut ga_pci = FakePci::default();
        let ga_slot = install_fake_session(GPU, 0x5d0b, ga_pci.token(), ArchFamily::Ampere);
        assert_eq!(ring_usermode_doorbell_checked(GPU, 0x5d0b, 0x0002_0001), Ok(()));
        assert!(ga_pci.bar0_reads.is_empty());
        assert_eq!(ga_pci.bar0_writes, [(doorbell, 0x0002_0001)]);
        ga_pci.fail_write_offset = Some((doorbell, -5));
        assert_eq!(
            ring_usermode_doorbell_checked(GPU, 0x5d0b, 0x0002_0001),
            Err(r::WRITE_ERR)
        );
        retire_fake_session(ga_slot);

        // Code 6 (UNSUPPORTED_FAMILY): Ada, Blackwell1, Rubin refused even with gb202 param on.
        crate::rmapi_node::test_set_vram_scrub_ce(true, true);
        for fam in [ArchFamily::Ada, ArchFamily::Blackwell1, ArchFamily::Rubin] {
            let mut u_pci = FakePci::default();
            let u_slot = install_fake_session(GPU, 0x5d0c, u_pci.token(), fam);
            assert_eq!(
                ring_usermode_doorbell_checked(GPU, 0x5d0c, TOKEN),
                Err(r::UNSUPPORTED_FAMILY),
                "{fam:?}"
            );
            assert!(u_pci.bar0_reads.is_empty(), "{fam:?}");
            assert!(u_pci.bar0_writes.is_empty(), "{fam:?}");
            retire_fake_session(u_slot);
        }
    }

    /// GB202 has no `NV_UFLUSH` registers (stock binds `kmemsysCacheOp_GH100` and
    /// `kbusSendSysmembarSingle_GH100` for it): the unload L2 write-back reads the
    /// `NV_XAL_EP_UFLUSH_FB_FLUSH` token (the sysmembar stock sends before an L2 operation),
    /// then the `_L2_FLUSH_DIRTY` and `_FB_FLUSH` tokens, polls their `_COMPLETED` registers,
    /// writes no BAR0 register (none to GM200's 0x70010 / 0x70000), and returns the verdict
    /// of the token protocol.
    #[test]
    fn gb202_unload_flush_takes_the_xal_ep_token_registers() {
        use nv_rs_core::gpu::chip_arch::{
            NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
        };
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d02;
        let [l2, l2_done, fb, fb_done] = [
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
            NV_XAL_EP_UFLUSH_FB_FLUSH,
            NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
        ]
        .map(u64::from);
        let mut pci = FakePci::default();
        let slot = install_fake_session(GPU, 0x5d02, pci.token(), ArchFamily::Blackwell2);

        // Idle: each operation is one token read and one completion read.
        assert!(flush_l2_dirty_and_fb(GPU));
        assert_eq!(pci.bar0_reads, [fb, fb_done, l2, l2_done, fb, fb_done]);
        // Still BUSY, but the completed token passed the start token: done.
        pci.bar0_reads.clear();
        pci.bar0_reg_values.insert(l2, 0x0000_0105);
        pci.bar0_reg_values.insert(l2_done, 0x8000_0106);
        assert!(flush_l2_dirty_and_fb(GPU));
        assert_eq!(pci.bar0_reads, [fb, fb_done, l2, l2_done, fb, fb_done]);
        // BUSY on the start token past the timeout (one poll, then the re-read after it): no
        // drain. The FB flush still runs, as after a GM200 L2 flush that did not drain.
        pci.bar0_reads.clear();
        pci.bar0_reg_values.insert(l2_done, 0x8000_0105);
        crate::rmapi_node::test_trace::set_clock_step_ns(60_000_000);
        let drained = flush_l2_dirty_and_fb(GPU);
        crate::rmapi_node::test_trace::set_clock_step_ns(0);
        assert!(!drained);
        assert_eq!(pci.bar0_reads, [fb, fb_done, l2, l2_done, l2_done, fb, fb_done]);
        // A sysmembar that does not drain skips nothing either: the L2 write-back and the FB
        // flush after it still run.
        pci.bar0_reads.clear();
        pci.bar0_reg_values.clear();
        pci.bar0_reg_values.insert(fb_done, 0x8000_0000);
        crate::rmapi_node::test_trace::set_clock_step_ns(60_000_000);
        let drained = flush_l2_dirty_and_fb(GPU);
        crate::rmapi_node::test_trace::set_clock_step_ns(0);
        assert!(!drained);
        assert_eq!(pci.bar0_reads, [fb, fb_done, fb_done, l2, l2_done, fb, fb_done, fb_done]);
        assert!(pci.bar0_writes.is_empty(), "no BAR0 write, none to 0x70010 / 0x70000");

        retire_fake_session(slot);
    }

    /// Turing, GA100 and Ada keep GM200's sequence: write 1 to `NV_UFLUSH_L2_FLUSH_DIRTY`
    /// (0x70010) and poll it, then the same on `NV_UFLUSH_FB_FLUSH` (0x70000); an L2 flush
    /// still pending after 10,000 polls does not skip the FB flush. A PRI-error readback
    /// (0xbadXXXXX, PENDING and OUTSTANDING clear) or an all-ones one is no drain: the flush
    /// fails at it, before the FB flush, and one from the FB flush fails it as well.
    #[test]
    fn pre_hopper_unload_flush_keeps_the_gm200_uflush_writes() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d03;
        const GM200: [(u64, u32); 2] = [(0x0007_0010, 1), (0x0007_0000, 1)];
        for family in [ArchFamily::Turing, ArchFamily::Ampere, ArchFamily::Ada] {
            let mut pci = FakePci::default();
            let slot = install_fake_session(GPU, 0x5d03, pci.token(), family);
            assert!(flush_l2_dirty_and_fb(GPU), "{family:?}");
            assert_eq!(pci.bar0_writes, GM200, "{family:?}");
            assert_eq!(pci.bar0_reads, [0x0007_0010, 0x0007_0000], "{family:?}");

            pci.bar0_writes.clear();
            pci.bar0_reads.clear();
            pci.bar0_reg_values.insert(0x0007_0010, 0x1);
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}");
            assert_eq!(pci.bar0_writes, GM200, "{family:?}");
            assert_eq!(pci.bar0_reads.len(), 10_001, "{family:?}");

            pci.bar0_writes.clear();
            pci.bar0_reads.clear();
            pci.bar0_reg_values.insert(0x0007_0010, 0xbad0_0100);
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}");
            assert_eq!(pci.bar0_writes, [GM200[0]], "{family:?}");
            assert_eq!(pci.bar0_reads, [0x0007_0010], "{family:?}");

            pci.bar0_writes.clear();
            pci.bar0_reads.clear();
            pci.bar0_reg_values.insert(0x0007_0010, u32::MAX);
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}, 0x70010 all-ones");
            assert_eq!(pci.bar0_writes, [GM200[0]], "{family:?}, 0x70010 all-ones");
            assert_eq!(pci.bar0_reads, [0x0007_0010], "{family:?}, 0x70010 all-ones");

            pci.bar0_writes.clear();
            pci.bar0_reads.clear();
            pci.bar0_reg_values.clear();
            pci.bar0_reg_values.insert(0x0007_0000, 0xbadf_1000);
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}, 0x70000 PRI error");
            assert_eq!(pci.bar0_writes, GM200, "{family:?}, 0x70000 PRI error");
            assert_eq!(pci.bar0_reads, [0x0007_0010, 0x0007_0000], "{family:?}, 0x70000");

            retire_fake_session(slot);
        }
    }

    /// N1 report encoding (L4): the `vram_scrub_bg` `t0_disambig` word is 0 (field omitted) on
    /// GA100 and on GB202 without ready lanes or hits, so those lines stay byte-identical, and
    /// hits + 1 on GB202 with ready lanes or with hits.
    #[test]
    fn gb202_t0_disambig_report_word_is_zero_off_gb202_ce_and_hits_plus_one_on_it() {
        let _lock = crate::test_lock::lock();
        let time0 = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x80;
        let cases = [
            (ArchFamily::Ampere, 8u64, 0u32, 0u64),
            (ArchFamily::Blackwell2, 0, 0, 0),
            (ArchFamily::Blackwell2, 2, 0, 1),
            (ArchFamily::Blackwell2, 2, 3, 4),
            (ArchFamily::Blackwell2, 0, 1, 2),
        ];
        // A failure inside the loop must not leak the fake session or vram_scrub_ce flags
        // (an unrelated two_session_gr test fails after such a leak).
        struct T0Guard(Option<usize>);
        impl Drop for T0Guard {
            fn drop(&mut self) {
                crate::rmapi_node::test_set_vram_scrub_ce(false, false);
                if let Some(slot) = self.0.take() {
                    retire_fake_session(slot);
                }
            }
        }
        let mut guard = T0Guard(None);
        for (i, &(family, lanes, hits, want)) in cases.iter().enumerate() {
            let gpu = 0x00fe_5d40 + i as u32;
            let generation = 0x5d40 + i as u64;
            let mut pci = FakePci::default();
            guard.0 = Some(install_fake_session(gpu, generation, pci.token(), family));
            if hits > 0 {
                crate::rmapi_node::test_set_vram_scrub_ce(true, true);
                pci.bar0_reg_values.insert(time0, 0xbad0_1200);
                pci.bar0_reg_values.insert(0x0000_0a00, 0x1b2a_1000);
                for _ in 0..hits {
                    assert_eq!(ring_usermode_doorbell_checked(gpu, generation, 0x400d_0001), Ok(()));
                }
                crate::rmapi_node::test_set_vram_scrub_ce(false, false);
            }
            let got = unsafe {
                crate::rmapi_node::test_set_fbs_lanes(gpu, lanes);
                crate::rmapi_node::fb_session_end_begin(gpu);
                crate::rmapi_node::fb_session_end_finish(gpu);
                crate::rmapi_node::test_take_t0_reports(gpu)
            };
            let _ = crate::rmapi_node::test_take_unload_reports(gpu);
            retire_fake_session(guard.0.take().unwrap());
            assert_eq!(got, [want], "{family:?} lanes={lanes} hits={hits}");
        }
    }

    /// A PRI-error readback (0xbadXXXXX) from a flush register is no drain on any chip: the
    /// unload L2 write-back fails, so the session end carries the session and its report says
    /// `unload=failed`, not `unload=done`.
    #[test]
    fn a_pri_error_readback_fails_the_unload_flush_and_the_session_report_says_so() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d04;
        crate::rmapi_node::test_set_vram_scrub(true);
        for (family, reg, pri_error) in [
            (ArchFamily::Ampere, 0x0007_0010, 0xbad0_0100),
            (ArchFamily::Blackwell2, 0x0010_f814, 0xbadf_1100),
        ] {
            let mut pci = FakePci::default();
            let slot = install_fake_session(GPU, 0x5d04, pci.token(), family);
            let end_session = || unsafe {
                crate::rmapi_node::fb_session_end_begin(GPU);
                crate::rmapi_node::fb_session_end_finish(GPU);
                crate::rmapi_node::test_take_unload_reports(GPU)
            };
            assert_eq!(end_session(), ["done"], "{family:?}, flush registers idle");
            pci.bar0_reg_values.insert(reg, pri_error);
            assert_eq!(end_session(), ["failed"], "{family:?}, {reg:#x} reads {pri_error:#x}");
            retire_fake_session(slot);
        }
        crate::rmapi_node::test_set_vram_scrub(false);
    }

    /// Every split-layout family (Hopper, Blackwell, Rubin) takes only the `NV_XAL_EP` token
    /// registers, and an all-ones or PRI-error readback of any of them ends the unload L2
    /// write-back at that read: no later operation starts and nothing is written.
    #[test]
    fn a_bad_xal_ep_readback_ends_the_unload_flush_on_every_split_layout_family() {
        use nv_rs_core::gpu::chip_arch::{
            NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
        };
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d05;
        let [l2, l2_done, fb, fb_done] = [
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
            NV_XAL_EP_UFLUSH_FB_FLUSH,
            NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
        ]
        .map(u64::from);
        for family in [
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
            ArchFamily::Rubin,
        ] {
            let mut pci = FakePci::default();
            let slot = install_fake_session(GPU, 0x5d05, pci.token(), family);
            assert!(flush_l2_dirty_and_fb(GPU), "{family:?}, idle");
            assert_eq!(pci.bar0_reads, [fb, fb_done, l2, l2_done, fb, fb_done], "{family:?}");
            for (reg, bad, reads) in [
                (fb, 0xbadf_5a5a, &[fb][..]),
                (fb, u32::MAX, &[fb][..]),
                (fb_done, 0xbad0_0000, &[fb, fb_done][..]),
                (fb_done, u32::MAX, &[fb, fb_done][..]),
                (l2, 0xbade_0001, &[fb, fb_done, l2][..]),
                (l2, u32::MAX, &[fb, fb_done, l2][..]),
                (l2_done, 0xbadf_ffff, &[fb, fb_done, l2, l2_done][..]),
                (l2_done, u32::MAX, &[fb, fb_done, l2, l2_done][..]),
            ] {
                pci.bar0_reads.clear();
                pci.bar0_reg_values.clear();
                pci.bar0_reg_values.insert(reg, bad);
                assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}, {reg:#x} reads {bad:#x}");
                assert_eq!(pci.bar0_reads, reads, "{family:?}, {reg:#x} reads {bad:#x}");
            }
            assert!(pci.bar0_writes.is_empty(), "{family:?}: no BAR0 write");
            retire_fake_session(slot);
        }
    }

    /// While `BUSY`, `_COMPLETED` reads `0x8000_0000 | token`, so a token in
    /// `0x3ad0_0000..=0x3adf_ffff` reads as `0xbad*` (BR-1). Near its start token, and with
    /// `NV_PMC_BOOT_42` (0xa00) still the probed chip, the GB202 unload flush and evict take it
    /// as the token it is, for one extra read of 0xa00, and the unload report says `done`. With
    /// `NV_PMC_BOOT_42` changed, or far from the start token, it stays a PRI fault.
    #[test]
    fn gb202_flushes_take_a_legal_bad_band_token_once_boot42_confirms_it() {
        use nv_rs_core::gpu::chip_arch::{
            EvictStatus, NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE,
            NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE_COMPLETED,
            NV_XAL_EP_UFLUSH_FB_FLUSH, NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
        };
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d0b;
        const BOOT42: u64 = 0x0000_0a00;
        const GB202_BOOT42: u32 = 0x1b2a_1000;
        let [fb, fb_done, l2, l2_done, inv, inv_done] = [
            NV_XAL_EP_UFLUSH_FB_FLUSH,
            NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
            NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE,
            NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE_COMPLETED,
        ]
        .map(u64::from);
        let mut pci = FakePci::default();
        let slot = install_fake_session(GPU, 0x5d0b, pci.token(), ArchFamily::Blackwell2);
        {
            let _guard = GspRpcGuard::lock();
            let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
            let s = &mut pool.sessions[slot];
            s.probed_boot0 = 0;
            s.probed_boot42 = GB202_BOOT42;
            s.l2_evict_badf = 0;
            s.l2_evict_consec_timeout = 0;
            s.l2_evict_degraded = false;
        }
        let evict_state = || {
            let _guard = GspRpcGuard::lock();
            let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
            let s = &pool.sessions[slot];
            (s.l2_evict_badf, s.l2_evict_degraded, s.health.fatal)
        };
        TEST_L2_EVICT_ENABLED.store(true, Ordering::SeqCst);

        // FB_FLUSH starts at token 0x3ad0_0010; its _COMPLETED reads BUSY with token 0x3ad0_0011,
        // one past the start (done), raw 0xbad0_0011. The other registers read idle.
        pci.bar0_reg_values.insert(fb, 0x3ad0_0010);
        pci.bar0_reg_values.insert(fb_done, 0xbad0_0011);
        pci.bar0_reg_values.insert(BOOT42, GB202_BOOT42);
        assert!(flush_l2_dirty_and_fb(GPU));
        assert_eq!(
            pci.bar0_reads,
            [fb, fb_done, BOOT42, l2, l2_done, fb, fb_done, BOOT42]
        );
        pci.bar0_reads.clear();
        assert_eq!(
            flush_gpu_l2_sysmem(GPU, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::Ok)
        );
        assert_eq!(
            pci.bar0_reads,
            [fb, fb_done, BOOT42, l2, l2_done, inv, inv_done]
        );
        assert_eq!(evict_state(), (0, false, false), "badf, latch, fatal");

        // The unload report says done; NV_PMC_BOOT_42 of another chip makes the same value a
        // PRI fault again, and the report says failed.
        crate::rmapi_node::test_set_vram_scrub(true);
        let end_session = || unsafe {
            crate::rmapi_node::fb_session_end_begin(GPU);
            crate::rmapi_node::fb_session_end_finish(GPU);
            crate::rmapi_node::test_take_unload_reports(GPU)
        };
        assert_eq!(end_session(), ["done"]);
        pci.bar0_reg_values.insert(BOOT42, 0x1b3a_1000);
        assert_eq!(end_session(), ["failed"]);
        crate::rmapi_node::test_set_vram_scrub(false);
        pci.bar0_reads.clear();
        assert!(!flush_l2_dirty_and_fb(GPU));
        assert_eq!(pci.bar0_reads, [fb, fb_done, BOOT42]);

        // Far from the start token (start 0x05) the same value is a PRI fault with no extra
        // read, as before, though NV_PMC_BOOT_42 matches.
        pci.bar0_reg_values.insert(BOOT42, GB202_BOOT42);
        pci.bar0_reg_values.insert(fb, 0x05);
        pci.bar0_reads.clear();
        assert!(!flush_l2_dirty_and_fb(GPU));
        assert_eq!(pci.bar0_reads, [fb, fb_done]);

        retire_fake_session(slot);
    }

    /// A session that turned fatal, or a device whose boot was retired (`boot_dead`), gets no
    /// unload L2 write-back: as for `flush_gpu_l2_sysmem` and `gpu_mmio_healthy`, nothing
    /// touches its BAR0 (the session end then carries the session).
    #[test]
    fn a_fatal_or_retired_session_gets_no_unload_flush() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d06;
        for family in [ArchFamily::Ampere, ArchFamily::Blackwell2] {
            let mut pci = FakePci::default();
            let slot = install_fake_session(GPU, 0x5d06, pci.token(), family);
            let set_fatal = |fatal: bool| {
                let _guard = GspRpcGuard::lock();
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                pool.sessions[slot].health.fatal = fatal;
            };
            set_fatal(true);
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}, fatal");
            set_fatal(false);
            pci.boot_dead = -5;
            assert!(!flush_l2_dirty_and_fb(GPU), "{family:?}, boot_dead");
            assert!(pci.bar0_reads.is_empty(), "{family:?}: no BAR0 read");
            assert!(pci.bar0_writes.is_empty(), "{family:?}: no BAR0 write");
            pci.boot_dead = 0;
            assert!(flush_l2_dirty_and_fb(GPU), "{family:?}, live again");
            retire_fake_session(slot);
        }
    }

    /// PCI `.shutdown` takes no lock, so it can land while the unload L2 write-back polls an
    /// operation: the next operation does not start (no 0x70000 write on GA100, no further
    /// `NV_XAL_EP` token on GB202). The sticky mark it stores first is enough on its own.
    #[test]
    fn a_shutdown_during_the_unload_flush_starts_no_further_operation() {
        let _lock = crate::test_lock::lock();
        // GPU ids no other test uses: the shutdown mark is sticky for the process.
        const GA100: u32 = 0x00fe_5d07;
        const GB202: u32 = 0x00fe_5d08;
        let mut pci = FakePci::default();
        let slot = install_fake_session(GA100, 0x5d07, pci.token(), ArchFamily::Ampere);
        pci.shutdown_on_read = Some((0x0007_0010, GA100));
        assert!(!flush_l2_dirty_and_fb(GA100));
        assert!(is_gpu_shutdown(GA100));
        assert_eq!(pci.bar0_writes, [(0x0007_0010, 1)]);
        assert_eq!(pci.bar0_reads, [0x0007_0010]);
        retire_fake_session(slot);

        let mut pci = FakePci::default();
        let slot = install_fake_session(GB202, 0x5d08, pci.token(), ArchFamily::Blackwell2);
        pci.shutdown_on_read = Some((0x0010_f804, GB202));
        assert!(!flush_l2_dirty_and_fb(GB202));
        assert!(is_gpu_shutdown(GB202));
        assert_eq!(pci.bar0_reads, [0x0010_f800, 0x0010_f804]);
        assert!(pci.bar0_writes.is_empty());
        retire_fake_session(slot);

        // nv_rs_gsp_mark_shutdown stores the sticky mark before the session's flag: the mark
        // alone refuses the flush as well.
        const MARKED: u32 = 0x00fe_5d0a;
        nv_rs_gsp_mark_shutdown(MARKED);
        let mut pci = FakePci::default();
        let slot = install_fake_session(MARKED, 0x5d0a, pci.token(), ArchFamily::Ampere);
        assert!(!flush_l2_dirty_and_fb(MARKED));
        assert!(pci.bar0_reads.is_empty(), "no BAR0 read");
        assert!(pci.bar0_writes.is_empty(), "no BAR0 write");
        retire_fake_session(slot);
    }

    /// A session end whose L2 write-back fails carries what the session touched as unload
    /// debt, which the next teardown walks again; with the write-back done it owes nothing.
    #[test]
    fn a_failed_unload_flush_carries_the_session_as_unload_debt() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d09;
        crate::rmapi_node::test_set_vram_scrub(true);
        let mut pci = FakePci::default();
        let slot = install_fake_session(GPU, 0x5d09, pci.token(), ArchFamily::Ampere);
        let touched = crate::rmapi_node::test_seed_fb_kernel_chunk(GPU).expect("a region");
        let end_session = || unsafe {
            crate::rmapi_node::fb_session_end_begin(GPU);
            crate::rmapi_node::fb_session_end_finish(GPU);
            crate::rmapi_node::test_take_unload_reports(GPU)
        };
        assert_eq!(end_session(), ["done"], "flush registers idle");
        assert_eq!(crate::rmapi_node::test_unload_debt(GPU), (0, 0), "no debt");
        pci.bar0_reg_values.insert(0x0007_0010, 0xbad0_0100);
        assert_eq!(end_session(), ["failed"], "0x70010 reads 0xbad00100");
        assert_eq!(crate::rmapi_node::test_unload_debt(GPU), touched, "the session carried");
        crate::rmapi_node::test_forget_fb_region(GPU);
        retire_fake_session(slot);
        crate::rmapi_node::test_set_vram_scrub(false);
    }

    /// A GA100 at teardown with WPR2 down (so Booter Unload is skipped and SEC2 is reset by
    /// the teardown itself). Engine resets take effect unless `gsp_reset_dropped`, which leaves
    /// GSP-RM running on the RISC-V core.
    struct TeardownHost {
        riscv_status: u32,
        gsp_cpuctl: u32,
        sec2_cpuctl: u32,
        gsp_reset_reg: u32,
        sec2_reset_reg: u32,
        gsp_reset_dropped: bool,
    }

    impl TeardownHost {
        /// GSP-RM running (RISC-V active), SEC2 running a Booter ucode that never halted.
        fn running(gsp_reset_dropped: bool) -> Self {
            Self {
                riscv_status: 0x33,
                gsp_cpuctl: 0x10,
                sec2_cpuctl: 0,
                gsp_reset_reg: 0,
                sec2_reset_reg: 0,
                gsp_reset_dropped,
            }
        }
    }

    impl RegisterIo for TeardownHost {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            use nv_rs_core::gpu::gsp_falcon_hs::{flcn, reg, GSP_GA100, SEC2_GA100};
            Ok(if offset == GSP_GA100.riscv_base + flcn::RISCV_CORE_SWITCH_RISCV_STATUS {
                self.riscv_status
            } else if offset == GSP_GA100.base + flcn::CPUCTL {
                self.gsp_cpuctl
            } else if offset == SEC2_GA100.base + flcn::CPUCTL {
                self.sec2_cpuctl
            } else if offset == GSP_GA100.engine_reset {
                self.gsp_reset_reg
            } else if offset == SEC2_GA100.engine_reset {
                self.sec2_reset_reg
            } else if offset == reg::NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS_GA100 {
                1
            } else {
                // WPR2_ADDR_HI (WPR2 down), DMACTL (scrubbing done), mailboxes.
                0
            })
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            use nv_rs_core::gpu::gsp_falcon_hs::{GSP_GA100, SEC2_GA100};
            if offset == GSP_GA100.engine_reset && !self.gsp_reset_dropped {
                if self.gsp_reset_reg & 1 == 1 && value & 1 == 0 {
                    self.riscv_status = 0;
                    self.gsp_cpuctl = 0x10;
                }
                self.gsp_reset_reg = value;
            } else if offset == SEC2_GA100.engine_reset {
                if self.sec2_reset_reg & 1 == 1 && value & 1 == 0 {
                    self.sec2_cpuctl = 0x10;
                }
                self.sec2_reset_reg = value;
            }
            Ok(())
        }
    }

    impl SequencerHost for TeardownHost {
        fn delay_us(&mut self, _us: u32) {}
        fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
        fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    fn teardown_ctx() -> Tu102Context {
        let mut ctx = Tu102Context::ga100(0x1700_00a1, 0x1_2345_6000);
        ctx.timeout_us = 2_000;
        ctx
    }

    #[test]
    fn a_verified_stop_allows_the_free_and_leaves_the_device_bootable() {
        let mut pci = FakePci { master: true, ..FakePci::default() };
        let mut host = TeardownHost::running(false);
        assert!(quiesce_tu102_for_release(&mut host, pci.token(), &teardown_ctx(), false, true));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE_SEC2), Some(0));
        // Booter Unload was skipped (WPR2 down); SEC2 was reset in its place.
        assert_eq!(pci.note(NOTE_GSP_UNLOAD_SEC2), Some(0xffff_ffff));
        assert_eq!(pci.note(NOTE_GSP_SEC2_CPUCTL), Some(0x10));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), None);
        assert!(!pci.master);
        assert_eq!(pci.boot_dead, 0);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Ok(()));
    }

    #[test]
    fn a_failed_stop_forbids_the_free_and_retires_the_device() {
        // The GSP reset does not take: GSP-RM keeps running on the RISC-V core.
        let mut pci = FakePci { master: true, ..FakePci::default() };
        let mut host = TeardownHost::running(true);
        assert!(!quiesce_tu102_for_release(&mut host, pci.token(), &teardown_ctx(), false, true));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0x8000_0062));
        assert_eq!(pci.note(NOTE_GSP_RISCV), Some(0x33));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        // Bus mastering is still switched off, as defence in depth.
        assert!(!pci.master);
        // Every later boot is refused, and says so.
        let notes = pci.notes.len();
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Err(GSP_BOOT_DEAD_ERRNO));
        assert_eq!(pci.notes.len(), notes + 1);
        assert_eq!(pci.notes.last(), Some(&(NOTE_GSP_BOOT_DEAD, GSP_BOOT_DEAD_ERRNO as u32)));
        // A second failed teardown keeps the first latch.
        let mut host = TeardownHost::running(true);
        assert!(!quiesce_tu102_for_release(&mut host, pci.token(), &teardown_ctx(), false, true));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
    }

    #[test]
    fn a_booter_ucode_left_running_on_sec2_is_a_failed_stop() {
        // GSP reset and stopped, but SEC2 does not halt after its reset (the PLM drops it):
        // a Booter Load still running there reads the DMA set.
        struct Sec2Stuck(TeardownHost);
        impl RegisterIo for Sec2Stuck {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.0.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == nv_rs_core::gpu::gsp_falcon_hs::SEC2_GA100.engine_reset {
                    return Ok(());
                }
                self.0.write32(offset, value)
            }
        }
        impl SequencerHost for Sec2Stuck {
            fn delay_us(&mut self, _us: u32) {}
            fn store_reg(&mut self, _index: u32, _value: u32) -> Result<(), NvStatus> {
                Ok(())
            }
            fn core_op(&mut self, _op: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }
        let mut pci = FakePci::default();
        let mut host = Sec2Stuck(TeardownHost::running(false));
        assert!(!quiesce_tu102_for_release(&mut host, pci.token(), &teardown_ctx(), false, true));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0x8000_0062));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE_SEC2), Some(0x8000_0062));
        assert_eq!(pci.note(NOTE_GSP_RISCV), Some(0));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
    }

    #[test]
    fn a_session_whose_unload_was_not_acknowledged_keeps_the_set() {
        // GSP and SEC2 stop and verify, but GSP-RM never acknowledged UNLOADING_GUEST_DRIVER (a
        // fatal session skips it): the engines it ran may still use the runtime buffers.
        let mut pci = FakePci { master: true, ..FakePci::default() };
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_tu102_for_release(&mut host, pci.token(), &teardown_ctx(), false, false));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        assert!(!pci.master);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Err(GSP_BOOT_DEAD_ERRNO));
    }

    #[test]
    fn unload_nonzero_rpc_status_waits_for_suspend_but_retires_and_keeps_dma() {
        // N4: Only Ok(NvStatus::OK) clears unload_ok; any non-zero rpc_result still waits for
        // suspend (wait_for_suspend=true) but refuses DMA free (unload_ok=false) and retires.
        assert_eq!(unload_reply_verdict(Ok(NvStatus::OK)), (true, true));
        assert_eq!(unload_reply_verdict(Ok(NvStatus(0x40))), (true, false));
        assert_eq!(unload_reply_verdict(Err(NvStatus(0x65))), (false, false));

        let (wait_suspend, engines_idle) = unload_reply_verdict(Ok(NvStatus(0x40)));
        assert!(wait_suspend);
        assert!(!engines_idle);

        let mut pci = FakePci { master: true, ..FakePci::default() };
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_tu102_for_release(
            &mut host,
            pci.token(),
            &teardown_ctx(),
            wait_suspend,
            engines_idle,
        ));
        // Suspend was waited on (NOTE_GSP_SUSPEND emitted), GSP/SEC2 stopped, yet DMA is kept
        // and the device is retired because rpc_result was non-zero.
        assert!(pci.note(NOTE_GSP_SUSPEND).is_some());
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        assert!(!pci.master);
    }

    #[test]
    fn gb202_runtime_core_reset_retires_device_without_touching_bar0() {
        let mut pci = FakePci::default();
        let mut host = GspPciHost {
            pci: pci.token(),
            reg_save_area: [0; 8],
            tu102: None,
            gb202_chip_id0: Some(0x1b2a_1000),
        };
        let res = host.core_op(nv_rs_core::gpu::gsp_sequencer::opcode::CORE_RESET);
        assert_eq!(res, Err(NvStatus::NOT_SUPPORTED));
        assert!(pci.bar0_writes.is_empty());
        assert_eq!(pci.note(NOTE_GSP_SEQ_FAIL), Some(NvStatus::NOT_SUPPORTED.0));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Err(GSP_BOOT_DEAD_ERRNO));
    }

    #[test]
    fn rc_triggered_615_head_maps_onto_the_shared_rc_header() {
        // 615.71.09 rpc_rc_triggered_v17_02: 64-byte head, rcJournalBufferSize at +0x3c.
        let mut p615 = [0u8; 0x40];
        p615[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // nv2080EngineType
        p615[0x04..0x08].copy_from_slice(&7u32.to_le_bytes()); // chid
        p615[0x08..0x0c].copy_from_slice(&3u32.to_le_bytes()); // gfid
        p615[0x0c..0x10].copy_from_slice(&1u32.to_le_bytes()); // exceptLevel
        p615[0x10..0x14].copy_from_slice(&31u32.to_le_bytes()); // exceptType
        p615[0x14..0x18].copy_from_slice(&2u32.to_le_bytes()); // scope
        p615[0x18..0x1a].copy_from_slice(&0x0055u16.to_le_bytes()); // partitionAttributionId
        p615[0x1c..0x20].copy_from_slice(&0x0000_1000u32.to_le_bytes()); // mmuFaultAddrLo
        p615[0x20..0x24].copy_from_slice(&0x0000_7f00u32.to_le_bytes()); // mmuFaultAddrHi
        p615[0x24..0x28].copy_from_slice(&0x1au32.to_le_bytes()); // mmuFaultType
        p615[0x28] = 1; // bCallbackNeeded
        p615[0x2c..0x30].copy_from_slice(&0xeeu32.to_le_bytes()); // rcChannelInfoType (not 580's journal size)
        p615[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes()); // rcJournalBufferSize
        let rch = decode_rc_triggered_for_abi(&p615, GspAbiVersion::R615).expect("615 head");
        assert_eq!(
            (rch.nv2080_engine_type, rch.chid, rch.gfid, rch.except_level, rch.except_type),
            (1, 7, 3, 1, 31)
        );
        assert_eq!((rch.scope, rch.partition_attribution_id), (2, 0x0055));
        assert_eq!(rch.mmu_fault_addr, 0x0000_7f00_0000_1000);
        assert_eq!(rch.mmu_fault_type, 0x1a);
        assert!(rch.b_callback_needed);
        assert_eq!(rch.rc_journal_buffer_size, 64);
        // A 580 head is still decoded by the 580 decoder; a short 615 head is refused.
        let r580 = decode_rc_triggered_for_abi(&p615[..0x30], GspAbiVersion::R580).expect("580 head");
        assert_eq!(r580, ga100_intr::RcTriggeredHeader::decode(&p615[..0x30]).unwrap());
        assert!(decode_rc_triggered_for_abi(&p615[..0x30], GspAbiVersion::R615).is_none());
    }

    #[test]
    fn handle_rc_record_equivalence_across_on_async_event_and_irq_drain() {
        let _serial = crate::test_lock::lock();
        let mut pci_direct = FakePci::default();
        let mut pci_irq = FakePci::default();
        let rch = ga100_intr::RcTriggeredHeader {
            nv2080_engine_type: 1,
            chid: 7,
            except_type: 31,
            scope: 2,
            partition_attribution_id: 0x0055,
            except_level: 1,
            gfid: 0,
            rc_journal_buffer_size: 64,
            mmu_fault_addr: 0x0000_7f00_0000_1000,
            mmu_fault_type: 0x1a,
            b_callback_needed: false,
        };
        let gpu_id = 0x0500u32;
        let rc_logs_before = crate::rmapi_node::test_rc_error_log_count();

        // Path 1: synchronous RPC wait (on_async_event -> RcDeliveryMode::Direct)
        handle_rc_record(
            pci_direct.token(),
            gpu_id,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &rch,
            RcDeliveryMode::Direct,
        );
        let rc_logs_after_direct = crate::rmapi_node::test_rc_error_log_count();
        assert_eq!(rc_logs_after_direct, rc_logs_before + 1);
        assert_eq!(pci_direct.note(NOTE_GSP_OS_ERROR), Some(31));

        // Path 2: 580 IRQ drain (ga100_irq_drain_round -> RcDeliveryMode::IrqBatch)
        let mut batch = [core::mem::MaybeUninit::<PendingGspWakeup>::uninit(); MAX_GSP_IRQ_BATCH];
        let mut batch_len = 0usize;
        let mut schedule_hbm = false;
        handle_rc_record(
            pci_irq.token(),
            gpu_id,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &rch,
            RcDeliveryMode::IrqBatch {
                batch: &mut batch,
                batch_len: &mut batch_len,
                schedule_hbm_backoff: &mut schedule_hbm,
            },
        );
        let rc_logs_after_irq = crate::rmapi_node::test_rc_error_log_count();
        assert_eq!(rc_logs_after_irq, rc_logs_after_direct + 1);
        assert_eq!(pci_irq.note(NOTE_GSP_OS_ERROR), Some(31));
        assert_eq!(batch_len, 1);
        let wk = unsafe { batch[0].assume_init() };
        assert!(wk.is_rc);
        assert_eq!(wk.data_or_xid, 31);
        assert_eq!(wk.info16, 0x0055);
    }

    /// Row 5: an RC on an armed internal CE scrub lane marks the scrub lane hit and is NOT
    /// forwarded to user RC delivery (neither `Direct` queueing nor `IrqBatch` wakeup/queueing),
    /// whereas a user channel sharing the same `(gpu_id, chid)` on a different engine still
    /// delivers normally on both paths. Also at `rc_notifier_cpu_write=2` (auto, the default)
    /// on an armed GPU, where the queue is a GB202 user channel's only notice of an RC (DL3).
    #[test]
    fn handle_rc_record_isolates_ce_scrub_lanes_from_user_delivery() {
        let _serial = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_5d50;
        const CHID: u32 = 0;
        const SCRUB_ENGINE: u32 = nv_rs_core::gpu::ce_scrub_channel::copy_engine_type(4);
        const USER_ENGINE: u32 = 0x01; // GR0
        const SLOT: usize = 3;
        const LANE: usize = 0;
        struct RcGuard;
        impl Drop for RcGuard {
            fn drop(&mut self) {
                crate::ce_scrub::test_disarm_rc_mailbox(SLOT);
                crate::rmapi_node::test_rc_queue_set(false);
                crate::rmapi_node::test_rc_queue_clear();
                crate::rmapi_node::rc_notifier_disarm_gpu(GPU);
            }
        }
        let _rc_guard = RcGuard;
        crate::rmapi_node::test_rc_queue_clear();
        crate::ce_scrub::test_arm_rc_mailbox(SLOT, LANE, GPU, CHID, SCRUB_ENGINE);

        let make_rch = |engine: u32| ga100_intr::RcTriggeredHeader {
            nv2080_engine_type: engine,
            chid: CHID,
            gfid: 0,
            except_level: 3,
            except_type: 31,
            scope: 1,
            partition_attribution_id: 0x0077,
            b_callback_needed: false,
            mmu_fault_addr: 0,
            mmu_fault_type: 0,
            rc_journal_buffer_size: 0,
        };
        let scrub_rch = make_rch(SCRUB_ENGINE);
        let user_rch = make_rch(USER_ENGINE);

        // 1. Direct mode with rc_notifier_cpu_write on: scrub-lane RC marks RC_HIT and does NOT
        // enqueue to RC_QUEUE; user-channel RC on the same ChID DOES enqueue.
        crate::rmapi_node::test_rc_queue_set(true);
        let mut pci = FakePci::default();
        handle_rc_record(
            pci.token(),
            GPU,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &scrub_rch,
            RcDeliveryMode::Direct,
        );
        assert_eq!(crate::ce_scrub::test_rc_hit(SLOT, LANE), (1, 31));
        assert_eq!(crate::rmapi_node::test_rc_queue_len(), 0, "scrub RC must not enter RC_QUEUE");

        handle_rc_record(
            pci.token(),
            GPU,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &user_rch,
            RcDeliveryMode::Direct,
        );
        assert_eq!(crate::rmapi_node::test_rc_queue_len(), 1, "user RC must enter RC_QUEUE");
        crate::rmapi_node::test_rc_queue_clear();

        // 2. IrqBatch mode with rc_notifier_cpu_write off: scrub-lane RC pushes zero wakeups;
        // user-channel RC pushes one PendingGspWakeup.
        crate::rmapi_node::test_rc_queue_set(false);
        let mut batch = [core::mem::MaybeUninit::<PendingGspWakeup>::uninit(); MAX_GSP_IRQ_BATCH];
        let mut batch_len = 0usize;
        let mut schedule_hbm = false;
        handle_rc_record(
            pci.token(),
            GPU,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &scrub_rch,
            RcDeliveryMode::IrqBatch {
                batch: &mut batch,
                batch_len: &mut batch_len,
                schedule_hbm_backoff: &mut schedule_hbm,
            },
        );
        assert_eq!(batch_len, 0, "scrub RC must not defer a user RC wakeup");

        handle_rc_record(
            pci.token(),
            GPU,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &user_rch,
            RcDeliveryMode::IrqBatch {
                batch: &mut batch,
                batch_len: &mut batch_len,
                schedule_hbm_backoff: &mut schedule_hbm,
            },
        );
        assert_eq!(batch_len, 1, "user RC must defer a user RC wakeup");
        let wk = unsafe { batch[0].assume_init() };
        assert!(wk.is_rc && wk.data_or_xid == 31 && wk.info16 == 0x0077);

        // 3. IrqBatch mode with rc_notifier_cpu_write on: the scrub-lane RC is neither queued
        // (a queued record reaches users if the lane is disarmed before the flush) nor deferred.
        crate::rmapi_node::test_rc_queue_set(true);
        crate::rmapi_node::test_rc_queue_clear();
        let mut batch_len = 0usize;
        handle_rc_record(
            pci.token(),
            GPU,
            ga100_intr::gsp_event_func::RC_TRIGGERED,
            &[],
            &scrub_rch,
            RcDeliveryMode::IrqBatch {
                batch: &mut batch,
                batch_len: &mut batch_len,
                schedule_hbm_backoff: &mut schedule_hbm,
            },
        );
        assert_eq!(batch_len, 0, "scrub RC must not defer a user RC wakeup");
        assert_eq!(crate::rmapi_node::test_rc_queue_len(), 0, "scrub RC must not enter RC_QUEUE");

        // 4. rc_notifier_cpu_write=2 (auto) on a GPU its channels armed: on both paths the
        // scrub-lane RC is neither queued nor deferred, and the user-channel RC is queued
        // with no deferred wakeup.
        crate::rmapi_node::test_set_rc_queue(
            nv_rs_core::rmapi::gsp_route::RC_CPU_WRITE_AUTO,
            false,
        );
        crate::rmapi_node::test_rc_notifier_arm_gpu(GPU);
        for direct in [true, false] {
            crate::rmapi_node::test_rc_queue_clear();
            crate::ce_scrub::test_arm_rc_mailbox(SLOT, LANE, GPU, CHID, SCRUB_ENGINE);
            let mut batch_len = 0usize;
            for rch in [&scrub_rch, &user_rch] {
                let mode = if direct {
                    RcDeliveryMode::Direct
                } else {
                    RcDeliveryMode::IrqBatch {
                        batch: &mut batch,
                        batch_len: &mut batch_len,
                        schedule_hbm_backoff: &mut schedule_hbm,
                    }
                };
                handle_rc_record(
                    pci.token(),
                    GPU,
                    ga100_intr::gsp_event_func::RC_TRIGGERED,
                    &[],
                    rch,
                    mode,
                );
            }
            assert_eq!(crate::ce_scrub::test_rc_hit(SLOT, LANE), (1, 31), "auto, direct={direct}");
            assert_eq!(batch_len, 0, "auto, direct={direct}: nothing deferred");
            assert_eq!(
                crate::rmapi_node::test_rc_queue_len(),
                1,
                "auto, direct={direct}: only the user RC is queued"
            );
        }
    }

    #[test]
    fn hbm_teardown_gates_restore_and_clears_snapshot_and_fault_table() {
        let _serial = crate::test_lock::lock();
        use nv_rs_core::gpu::ga100_platform::{
            Ga100HbmCoeff, Ga100HbmRuntimeController, Ga100HbmWriteMode,
        };
        use nv_rs_core::gpu::hbm_clock::Ga100HbmAutoBackoff;

        let gpu_id = 0x0601u32;
        let ctrl = Ga100HbmRuntimeController {
            boot0: 0x1700_00a1,
            boot_coeff: Ga100HbmCoeff::stock_ga100(45),
            active_coeff: Ga100HbmCoeff::stock_ga100(50),
            active_fbpa_mask: 0x3f,
            write_mode: Ga100HbmWriteMode::Multicast,
            sku_stock_ndiv: 45,
            ddll_enabled: true,
            ecc_enabled: true,
            lock_poll_iters: 10,
        };
        let backoff = Ga100HbmAutoBackoff::new(45, 50, 50, 0);

        for (fatal, is_shutdown) in [(false, true), (true, false)] {
            let mut pci = FakePci::default();
            let mut ws = HeapWorkspace::allocate().expect("heap workspace");
            ws.as_mut().ga100_hbm_ctrl = Some(ctrl);
            ws.as_mut().ga100_hbm_backoff = Some(backoff);
            publish_hbm_snapshot(gpu_id, &ctrl, Some(&backoff));
            assert!(has_hbm_snapshot(gpu_id));

            // Record a memory-integrity Xid 48 (double-bit ECC) in the HBM fault table.
            let mut os_err = [0u8; 0x14];
            os_err[0..4].copy_from_slice(&48u32.to_le_bytes());
            let rec = crate::rmapi_node::record_gpu_hbm_event(
                gpu_id,
                nv_rs_core::gpu::gsp_rpc::event::OS_ERROR_LOG,
                &os_err,
                1_000_000,
            );
            assert!(rec.is_some());
            assert!(crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id) > 0);

            let safe = quiesce_live_gsp_for_teardown(
                gsp_abi(),
                pci.token(),
                gpu_id,
                ws.as_mut(),
                None,
                ptr::null_mut(),
                None,
                false,
                None,
                false,
                fatal,
                is_shutdown,
                None,
                None,
            );
            assert!(!safe);
            assert!(ws.as_ref().ga100_hbm_ctrl.is_none());
            assert!(ws.as_ref().ga100_hbm_backoff.is_none());
            assert!(!has_hbm_snapshot(gpu_id));
            assert_eq!(crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id), 0);
            assert!(pci.bar0_writes.is_empty());
        }
    }

    #[test]
    fn hbm_os_error_log_kernel_route_enforces_snapshot_length_and_xid_filter() {
        let _serial = crate::test_lock::lock();
        use nv_rs_core::gpu::ga100_platform::{
            Ga100HbmCoeff, Ga100HbmRuntimeController, Ga100HbmWriteMode,
        };
        use nv_rs_core::gpu::gsp_rpc::event;

        let gpu_id = 0x0602u32;
        clear_hbm_snapshot(gpu_id);
        crate::rmapi_node::clear_gpu_hbm_fault(gpu_id);

        let mut pci = FakePci::default();
        let mut os_err = [0u8; 0x18];
        os_err[0..4].copy_from_slice(&48u32.to_le_bytes());

        // Without HBM snapshot (non-GA100 / uninstalled session): OS_ERROR_LOG must NOT record.
        log_gsp_580_async_event(pci.token(), gpu_id, event::OS_ERROR_LOG, &os_err);
        assert_eq!(crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id), 0);

        // Publish GA100 HBM snapshot.
        let ctrl = Ga100HbmRuntimeController {
            boot0: 0x1700_00a1,
            boot_coeff: Ga100HbmCoeff::stock_ga100(45),
            active_coeff: Ga100HbmCoeff::stock_ga100(56),
            active_fbpa_mask: 0x3f,
            write_mode: Ga100HbmWriteMode::Multicast,
            sku_stock_ndiv: 45,
            ddll_enabled: true,
            ecc_enabled: true,
            lock_poll_iters: 10,
        };
        publish_hbm_snapshot(gpu_id, &ctrl, None);

        // Truncated OS_ERROR_LOG (< 0x10 B) and 0x1008 and non-HBM Xid 31 must NOT record.
        log_gsp_580_async_event(pci.token(), gpu_id, event::OS_ERROR_LOG, &os_err[..0x0c]);
        log_gsp_580_async_event(pci.token(), gpu_id, 0x1008, &os_err);
        let mut xid31 = [0u8; 0x18];
        xid31[0..4].copy_from_slice(&31u32.to_le_bytes());
        log_gsp_580_async_event(pci.token(), gpu_id, event::OS_ERROR_LOG, &xid31);
        assert_eq!(crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id), 0);

        // Valid OS_ERROR_LOG Xid 63 records cleanly through the real kernel route.
        os_err[0..4].copy_from_slice(&63u32.to_le_bytes());
        log_gsp_580_async_event(pci.token(), gpu_id, event::OS_ERROR_LOG, &os_err);
        assert_eq!(crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id), 1);
        assert_eq!(crate::rmapi_node::gpu_hbm_fault_last_xid(gpu_id), 63);

        clear_hbm_snapshot(gpu_id);
        crate::rmapi_node::clear_gpu_hbm_fault(gpu_id);
    }

    /// A host-test 615.71.09 transport for [`unload_615_for_teardown`]: GSP-RM's answers to
    /// `GSP_SUSPEND` and to the suspend wait, and what the teardown asked of it.
    struct FakeSuspend615 {
        send: Result<(), NvStatus>,
        wait: Result<u32, NvStatus>,
        /// What the `MAILBOX0` poll alone sees (no suspend by default).
        poll: Result<(), NvStatus>,
        sends: u32,
        waits: Vec<(u32, u32)>,
        polls: u32,
    }

    impl FakeSuspend615 {
        fn new(send: Result<(), NvStatus>, wait: Result<u32, NvStatus>) -> Self {
            Self {
                send,
                wait,
                poll: Err(NvStatus(0x65)),
                sends: 0,
                waits: Vec::new(),
                polls: 0,
            }
        }

        fn with_poll(self, poll: Result<(), NvStatus>) -> Self {
            Self { poll, ..self }
        }
    }

    impl Suspend615Transport for FakeSuspend615 {
        fn send_gsp_suspend(&mut self) -> Result<(), NvStatus> {
            self.sends += 1;
            self.send
        }

        fn wait_for_processor_suspend(
            &mut self,
            mailbox0: u32,
            timeout_us: u32,
        ) -> Result<u32, NvStatus> {
            self.waits.push((mailbox0, timeout_us));
            self.wait
        }

        fn poll_processor_suspend(&mut self, _ctx: &Tu102Context) -> Result<(), NvStatus> {
            self.polls += 1;
            self.poll
        }
    }

    /// Teardown lens finding 1 (step 7 review): a suspend wait whose status-queue drain stopped
    /// on an error (0x25: an undecodable or stale frame, a failed EXEC_* request) is not a
    /// timeout. The teardown notes it (NOTE_GSP_SUSPEND_DRAIN) and polls MAILBOX0 alone: a
    /// suspend that poll sees frees the DMA set and leaves the device bootable, one it does not
    /// see keeps the set and retires the device. A wait that timed out is not polled again.
    #[test]
    fn a_615_suspend_drain_error_falls_back_to_the_mailbox_poll() {
        let ctx = teardown_ctx();
        let mut rx = [0u8; 16];

        let mut fake = FakeSuspend615::new(Ok(()), Err(NvStatus(0x25))).with_poll(Ok(()));
        let mut pci = FakePci {
            master: true,
            ..FakePci::default()
        };
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!(
            unload,
            TeardownUnload {
                st: Ok(NvStatus::OK),
                waited_for_suspend: true,
                suspend_confirmed: true,
            }
        );
        assert_eq!((fake.sends, fake.waits.len(), fake.polls), (1, 1, 1));
        assert_eq!(pci.note(NOTE_GSP_SUSPEND_DRAIN), Some(0x8000_0025));
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), Some(0));
        let mut host = TeardownHost::running(false);
        assert!(quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            Some(ctx),
            false,
            false,
            None,
        ));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), None);
        assert_eq!(pci.boot_dead, 0);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Ok(()));

        let mut fake = FakeSuspend615::new(Ok(()), Err(NvStatus(0x25)));
        let mut pci = FakePci {
            master: true,
            ..FakePci::default()
        };
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!(
            (unload.waited_for_suspend, unload.suspend_confirmed, fake.polls),
            (true, false, 1)
        );
        assert_eq!(pci.note(NOTE_GSP_SUSPEND_DRAIN), Some(0x8000_0025));
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), Some(0x8000_0065));
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            Some(ctx),
            false,
            false,
            None,
        ));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);

        let mut fake = FakeSuspend615::new(Ok(()), Err(NvStatus(0x65))).with_poll(Ok(()));
        let mut pci = FakePci::default();
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!((unload.suspend_confirmed, fake.polls), (false, 0));
        assert_eq!(pci.note(NOTE_GSP_SUSPEND_DRAIN), None);
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), Some(0x8000_0065));
    }

    /// A GSP with no Booter or HS-binary support: GSP-RM's EXEC_* requests fail on it
    /// (`Gsp615Host` defaults, NOT_SUPPORTED).
    impl Gsp580Host for TeardownHost {}
    impl Gsp615Host for TeardownHost {}

    /// The 615.71.09 IRQ drain: an EXEC_GENERIC_BOOTLOADER or
    /// EXEC_HS_BINARY request that GSP-RM waits on and that fails (GMCAPI or RM RPC form) marks
    /// the session fatal, notes NOTE_GSP_SEQ_FAIL and retires the device, as the 580 drain does
    /// for a failed CPU sequencer op; only the first failure is noted. MMU_FAULT_QUEUED, other
    /// events and responses leave the session alone.
    #[test]
    fn a_failed_615_drain_request_marks_the_session_fatal_and_retires_the_device() {
        use core::mem::MaybeUninit;
        type Batch = [MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH];
        const GPU: u32 = 0x0061_5d00;
        let gmcapi = |command: u32, payload: &[u8]| -> Vec<u8> {
            let mut body = vec![0u8; GMCAPI_HEADER_BYTES + payload.len()];
            GmcApiHeader::new_request(command, payload.len() as u32, 7, 0)
                .encode(&mut body)
                .expect("GMCAPI header");
            body[GMCAPI_HEADER_BYTES..].copy_from_slice(payload);
            body
        };
        let rm_rpc = |function: u32| -> Vec<u8> {
            let mut body = vec![0u8; RPC_HEADER_BYTES];
            RpcHeader::request(function, 0, 9, 0).encode(&mut body).expect("RPC header");
            body
        };
        let mut rpc = Gsp615RpcClient::new(1_000);
        let mut host = TeardownHost::running(false);
        let events = AtomicU32::new(0);
        let mut batch: Batch = [const { MaybeUninit::uninit() }; MAX_GSP_IRQ_BATCH];
        let mut batch_len = 0usize;
        let mut backoff = false;
        let mut drain = |health: &mut RpcHealth, pci: &mut FakePci, nt: u8, body: &[u8]| {
            drain_615_frame(
                &mut rpc,
                &mut host,
                health,
                pci.token(),
                GPU,
                &events,
                nt,
                body,
                &mut batch,
                &mut batch_len,
                &mut backoff,
            )
        };
        let seq_fails = |pci: &FakePci| pci.notes.iter().filter(|n| n.0 == NOTE_GSP_SEQ_FAIL).count();

        let mut health = RpcHealth::new();
        let mut pci = FakePci::default();
        drain(&mut health, &mut pci, NVDM_TYPE_GMCAPI, &gmcapi(gmcapi_cmd::MMU_FAULT_QUEUED, &[]));
        drain(&mut health, &mut pci, NVDM_TYPE_GMCAPI, &gmcapi(gmcapi_cmd::GSP_RESUME_DONE, &[0; 8]));
        let mut response = gmcapi(gmcapi_cmd::EXEC_HS_BINARY, &[]);
        // GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE (bit 24): a reply, never a request to run.
        response[0..4].copy_from_slice(&(gmcapi_cmd::EXEC_HS_BINARY | 0x0100_0000).to_le_bytes());
        drain(&mut health, &mut pci, NVDM_TYPE_GMCAPI, &response);
        drain(&mut health, &mut pci, NVDM_TYPE_RM_RPC, &rm_rpc(event::OS_ERROR_LOG));
        assert_eq!(events.load(Ordering::Relaxed), 1);
        assert!(!health.fatal);
        assert!(pci.notes.is_empty(), "{:?}", pci.notes);

        // GMCAPI EXEC_GENERIC_BOOTLOADER without its parameters (0x25), then EXEC_HS_BINARY
        // (NOT_SUPPORTED here): the first is noted and retires the device, the second adds nothing.
        drain(&mut health, &mut pci, NVDM_TYPE_GMCAPI, &gmcapi(gmcapi_cmd::EXEC_GENERIC_BOOTLOADER, &[]));
        assert!(health.fatal);
        assert_eq!(pci.note(NOTE_GSP_SEQ_FAIL), Some(0x25));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        drain(&mut health, &mut pci, NVDM_TYPE_GMCAPI, &gmcapi(gmcapi_cmd::EXEC_HS_BINARY, &[0; 8]));
        assert_eq!(seq_fails(&pci), 1);

        // The RM RPC form of the request, on a healthy session.
        let mut health = RpcHealth::new();
        let mut pci = FakePci::default();
        drain(&mut health, &mut pci, NVDM_TYPE_RM_RPC, &rm_rpc(event::GSP_LOAD_EXEC_GENERIC_BOOTLOADER));
        assert!(health.fatal);
        assert_eq!(pci.note(NOTE_GSP_SEQ_FAIL), Some(0x25));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
    }

    /// S4/S11 under gsp_abi=615: a fatal or shut-down session sends nothing on any ABI, a live
    /// one picks its ABI's unload, and the 580 and direct-ring verdicts are those of
    /// `unload_reply_verdict` alone. Through the shared helper under 615, fatal and shutdown note
    /// the skipped unload (0x8000_0065) and no suspend, while a live session reaches the
    /// `GSP_SUSPEND` arm (no queue here: 0x8000_0040). None of them may free the DMA set.
    #[test]
    fn teardown_sends_nothing_for_a_fatal_or_shut_down_session_on_any_abi() {
        use super::TeardownUnloadRoute as R;
        for abi in [GspAbiVersion::R580, GspAbiVersion::R615, GspAbiVersion::R620] {
            assert_eq!(teardown_unload_route(abi, true, false), R::Skip);
            assert_eq!(teardown_unload_route(abi, false, true), R::Skip);
            assert_eq!(teardown_unload_route(abi, true, true), R::Skip);
        }
        assert_eq!(teardown_unload_route(GspAbiVersion::R615, false, false), R::Suspend615);
        assert_eq!(teardown_unload_route(GspAbiVersion::R580, false, false), R::Unload580);
        assert_eq!(teardown_unload_route(GspAbiVersion::R620, false, false), R::UnloadDirect);
        for st in [
            Ok(NvStatus::OK),
            Ok(NvStatus(0x40)),
            Err(NvStatus(0x65)),
            Err(NvStatus(0x40)),
        ] {
            assert_eq!(TeardownUnload::reply(st).verdict(), unload_reply_verdict(st));
        }

        let _serial = crate::test_lock::lock();
        for (fatal, is_shutdown, unload_note) in [
            (true, false, 0x8000_0065u32),
            (false, true, 0x8000_0065),
            (true, true, 0x8000_0065),
            (false, false, 0x8000_0040),
        ] {
            let mut pci = FakePci {
                master: true,
                ..FakePci::default()
            };
            let mut ws = HeapWorkspace::allocate().expect("heap workspace");
            ws.as_mut().ga100_hbm_ctrl = None;
            let safe = quiesce_live_gsp_for_teardown(
                GspAbiVersion::R615,
                pci.token(),
                0,
                ws.as_mut(),
                None,
                ptr::null_mut(),
                None,
                false,
                None,
                false,
                fatal,
                is_shutdown,
                None,
                None,
            );
            assert!(!safe);
            assert_eq!(pci.note(NOTE_GSP_UNLOAD), Some(unload_note));
            assert_eq!(pci.note(NOTE_GSP_SUSPEND), None);
            assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
            assert!(!pci.master);
        }
    }

    /// S4 under gsp_abi=615: `GSP_SUSPEND` is fire-and-forget, so the suspended state is its
    /// acknowledgement. Once the stock wait saw it, the Turing-class quiesce does not wait again,
    /// stops GSP and SEC2, and frees the boot DMA set; the device stays bootable.
    #[test]
    fn a_confirmed_615_suspend_frees_the_boot_dma_set() {
        let ctx = teardown_ctx();
        let mut fake = FakeSuspend615::new(Ok(()), Ok(3));
        let mut pci = FakePci {
            master: true,
            ..FakePci::default()
        };
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!(
            unload,
            TeardownUnload {
                st: Ok(NvStatus::OK),
                waited_for_suspend: true,
                suspend_confirmed: true,
            }
        );
        assert_eq!(fake.sends, 1);
        assert_eq!(
            fake.waits,
            [(
                ctx.gsp.base + gsp_falcon_hs::flcn::MAILBOX0,
                GSP_TU102_SUSPEND_TIMEOUT_US
            )]
        );
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), Some(0));
        assert_eq!(unload.verdict(), (false, true));

        let mut host = TeardownHost::running(false);
        let mut rx = [0u8; 16];
        assert!(quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            Some(ctx),
            false,
            false,
            None,
        ));
        let suspend_notes = pci.notes.iter().filter(|n| n.0 == NOTE_GSP_SUSPEND).count();
        assert_eq!(suspend_notes, 1, "the quiesce must not wait for the suspend again");
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0));
        assert_eq!(pci.note(NOTE_GSP_QUIESCE_SEC2), Some(0));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), None);
        assert_eq!(pci.boot_dead, 0);
        assert!(!pci.master);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Ok(()));
    }

    /// S4 under gsp_abi=615: a suspend wait that times out keeps the boot DMA set and retires the
    /// device, although GSP and SEC2 themselves stop and verify: the channels, copy engines, GR
    /// and FECS that GSP-RM ran were never quiesced by it. A `GSP_SUSPEND` that is not queued is
    /// never waited on, and without a Turing-class context nothing confirms the suspend: both keep
    /// the set too.
    #[test]
    fn an_unconfirmed_615_suspend_keeps_the_dma_set_and_retires_the_device() {
        let ctx = teardown_ctx();
        let mut rx = [0u8; 16];

        let mut fake = FakeSuspend615::new(Ok(()), Err(NvStatus(0x65)));
        let mut pci = FakePci {
            master: true,
            ..FakePci::default()
        };
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!(
            unload,
            TeardownUnload {
                st: Ok(NvStatus::OK),
                waited_for_suspend: true,
                suspend_confirmed: false,
            }
        );
        assert_eq!((fake.sends, fake.waits.len()), (1, 1));
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), Some(0x8000_0065));
        assert_eq!(unload.verdict(), (false, false));
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            Some(ctx),
            false,
            false,
            None,
        ));
        assert_eq!(pci.notes.iter().filter(|n| n.0 == NOTE_GSP_SUSPEND).count(), 1);
        assert_eq!(pci.note(NOTE_GSP_QUIESCE), Some(0));
        assert_eq!(pci.note(NOTE_GSP_BOOT_DEAD), Some(GSP_BOOT_DEAD_ERRNO as u32));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
        assert!(!pci.master);
        assert_eq!(refuse_retired_gsp_boot(pci.token()), Err(GSP_BOOT_DEAD_ERRNO));

        let mut fake = FakeSuspend615::new(Err(NvStatus(0x65)), Ok(0));
        let mut pci = FakePci::default();
        let unload = unload_615_for_teardown(&mut fake, pci.token(), Some(ctx));
        assert_eq!(
            unload,
            TeardownUnload {
                st: Err(NvStatus(0x65)),
                waited_for_suspend: false,
                suspend_confirmed: false,
            }
        );
        assert!(fake.waits.is_empty());
        assert_eq!(pci.note(NOTE_GSP_SUSPEND), None);
        assert_eq!(unload.verdict(), (false, false));
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            Some(ctx),
            false,
            false,
            None,
        ));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);

        let mut fake = FakeSuspend615::new(Ok(()), Ok(0));
        let mut pci = FakePci::default();
        let unload = unload_615_for_teardown(&mut fake, pci.token(), None);
        assert!(fake.waits.is_empty());
        assert_eq!(unload.verdict(), (true, false));
        let mut host = TeardownHost::running(false);
        assert!(!quiesce_teardown_route(
            &mut host,
            pci.token(),
            &mut rx,
            unload,
            None,
            false,
            false,
            None,
        ));
        assert_eq!(pci.boot_dead, GSP_BOOT_DEAD_ERRNO);
    }

    /// S6 through the 615.71.09 drain: one RC record, as the 0x30-byte 580 head through the 580
    /// drain's decode and handler and as the 0x40-byte 615 head (`rcChannelInfoType` where 580
    /// keeps `rcJournalBufferSize`) through the 615 drain's record dispatch, has the same side
    /// effects: the bringup note, one Xid line, the HBM record and backoff request, diag 0x0f40
    /// and one wakeup with exceptType and partitionAttributionId.
    #[test]
    fn an_rc_record_through_the_615_drain_matches_the_580_drain() {
        use core::mem::MaybeUninit;
        use nv_rs_core::gpu::ga100_platform::{
            Ga100HbmCoeff, Ga100HbmRuntimeController, Ga100HbmWriteMode,
        };

        #[derive(Debug, PartialEq)]
        struct Seen {
            os_error_note: Option<u32>,
            xid_lines: usize,
            hbm_epoch: u32,
            schedule_hbm_backoff: bool,
            rc_diag: Vec<(u64, u64, u64, u64)>,
            wakes: Vec<(bool, u32, u16)>,
        }
        type Batch = [MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH];

        fn observe(
            gpu_id: u32,
            ctrl: &Ga100HbmRuntimeController,
            path: impl FnOnce(*mut c_void, u32, &mut Batch, &mut usize, &mut bool),
        ) -> Seen {
            let mut pci = FakePci::default();
            publish_hbm_snapshot(gpu_id, ctrl, None);
            crate::rmapi_node::test_trace::clear_diags();
            let xid_before = crate::rmapi_node::test_rc_error_log_count();
            let mut batch: Batch = [const { MaybeUninit::uninit() }; MAX_GSP_IRQ_BATCH];
            let mut batch_len = 0usize;
            let mut schedule = false;
            path(pci.token(), gpu_id, &mut batch, &mut batch_len, &mut schedule);
            let seen = Seen {
                os_error_note: pci.note(NOTE_GSP_OS_ERROR),
                xid_lines: crate::rmapi_node::test_rc_error_log_count() - xid_before,
                hbm_epoch: crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id),
                schedule_hbm_backoff: schedule,
                rc_diag: crate::rmapi_node::test_trace::take_diags()
                    .into_iter()
                    .filter(|d| d.0 == 0x0f40)
                    .map(|d| (d.1, d.2, d.3, d.4))
                    .collect(),
                wakes: batch[..batch_len]
                    .iter()
                    .map(|w| {
                        let w = unsafe { w.assume_init() };
                        (w.is_rc, w.data_or_xid, w.info16)
                    })
                    .collect(),
            };
            clear_hbm_snapshot(gpu_id);
            crate::rmapi_node::clear_gpu_hbm_fault(gpu_id);
            seen
        }

        let _serial = crate::test_lock::lock();
        let mut p580 = [0u8; 0x30];
        let mut p615 = [0u8; 0x40];
        for p in [&mut p580[..], &mut p615[..]] {
            wr_u32_le(p, 0x00, 1); // nv2080EngineType
            wr_u32_le(p, 0x04, 9); // chid
            wr_u32_le(p, 0x08, 0); // gfid
            wr_u32_le(p, 0x0c, 1); // exceptLevel
            wr_u32_le(p, 0x10, 48); // exceptType: Xid 48, a memory-integrity incident
            wr_u32_le(p, 0x14, 2); // scope
            p[0x18..0x1a].copy_from_slice(&0x0066u16.to_le_bytes()); // partitionAttributionId
            wr_u32_le(p, 0x1c, 0x0000_2000); // mmuFaultAddrLo
            wr_u32_le(p, 0x20, 0x0000_7f01); // mmuFaultAddrHi
            wr_u32_le(p, 0x24, 0x1b); // mmuFaultType
        }
        wr_u32_le(&mut p580, 0x2c, 64); // 580 rcJournalBufferSize
        wr_u32_le(&mut p615, 0x2c, 0xee); // 615 rcChannelInfoType
        wr_u32_le(&mut p615, 0x3c, 64); // 615 rcJournalBufferSize
        let ctrl = Ga100HbmRuntimeController {
            boot0: 0x1700_00a1,
            boot_coeff: Ga100HbmCoeff::stock_ga100(45),
            active_coeff: Ga100HbmCoeff::stock_ga100(45),
            active_fbpa_mask: 0x3f,
            write_mode: Ga100HbmWriteMode::Multicast,
            sku_stock_ndiv: 45,
            ddll_enabled: true,
            ecc_enabled: true,
            lock_poll_iters: 10,
        };
        let rc = ga100_intr::gsp_event_func::RC_TRIGGERED;

        // The 580 drain (ga100_irq_drain_round): the 580 decode, then the shared handler.
        let seen_580 = observe(0x0711, &ctrl, |pci, gpu, batch, batch_len, schedule| {
            let rch = ga100_intr::RcTriggeredHeader::decode(&p580).expect("580 head");
            handle_rc_record(
                pci,
                gpu,
                rc,
                &p580,
                &rch,
                RcDeliveryMode::IrqBatch {
                    batch,
                    batch_len,
                    schedule_hbm_backoff: schedule,
                },
            );
        });
        // The 615 drain's record dispatch.
        let mmu_events = AtomicU32::new(0);
        let seen_615 = observe(0x0712, &ctrl, |pci, gpu, batch, batch_len, schedule| {
            assert!(drain_615_rpc_event(
                pci,
                gpu,
                &mmu_events,
                rc,
                &p615,
                batch,
                batch_len,
                schedule
            ));
        });
        assert_eq!(seen_615, seen_580);
        assert_eq!(
            seen_615,
            Seen {
                os_error_note: Some(48),
                xid_lines: 1,
                hbm_epoch: 1,
                schedule_hbm_backoff: true,
                rc_diag: vec![(
                    (9u64 << 32) | 1,
                    (48u64 << 32) | 1,
                    2u64 << 32,
                    (0x66u64 << 32) | 64
                )],
                wakes: vec![(true, 48, 0x0066)],
            }
        );
        assert_eq!(mmu_events.load(Ordering::Relaxed), 0);

        // A 580-sized head is not a 615 record: dropped, with no side effect.
        let seen_short = observe(0x0713, &ctrl, |pci, gpu, batch, batch_len, schedule| {
            assert!(drain_615_rpc_event(
                pci,
                gpu,
                &mmu_events,
                rc,
                &p580,
                batch,
                batch_len,
                schedule
            ));
        });
        assert_eq!(
            seen_short,
            Seen {
                os_error_note: None,
                xid_lines: 0,
                hbm_epoch: 0,
                schedule_hbm_backoff: false,
                rc_diag: vec![],
                wakes: vec![],
            }
        );
    }

    /// The other records of the 615.71.09 drain's dispatch: `POST_EVENT` becomes a wakeup with
    /// the 580 drain's fields, `MMU_FAULT_QUEUED` is counted, and any other function is left to
    /// the 615 client.
    #[test]
    fn the_615_drain_batches_post_events_counts_mmu_faults_and_hands_on_the_rest() {
        let mut pci = FakePci::default();
        let mmu_events = AtomicU32::new(0);
        let mut batch = [const { core::mem::MaybeUninit::<PendingGspWakeup>::uninit() };
            MAX_GSP_IRQ_BATCH];
        let mut batch_len = 0usize;
        let mut schedule = false;
        let mut post = [0u8; 0x20];
        wr_u32_le(&mut post, 0x00, 0xc1d0_0001); // hClient
        wr_u32_le(&mut post, 0x04, 0xcafe_0001); // hEvent
        wr_u32_le(&mut post, 0x08, 3); // notifyIndex
        wr_u32_le(&mut post, 0x0c, 0x77); // data
        post[0x10..0x12].copy_from_slice(&0x0042u16.to_le_bytes()); // info16
        wr_u32_le(&mut post, 0x18, 0); // eventDataSize
        post[0x1c] = 1; // bNotifyList
        assert!(drain_615_rpc_event(
            pci.token(),
            0x0714,
            &mmu_events,
            ga100_intr::gsp_event_func::POST_EVENT,
            &post,
            &mut batch,
            &mut batch_len,
            &mut schedule,
        ));
        assert_eq!(batch_len, 1);
        let w = unsafe { batch[0].assume_init() };
        assert!(!w.is_rc);
        assert!(w.b_notify_list);
        assert_eq!(
            (w.h_client, w.h_event, w.notify_index, w.data_or_xid, w.info16, w.event_data_size),
            (0xc1d0_0001, 0xcafe_0001, 3, 0x77, 0x0042, 0)
        );

        assert!(drain_615_rpc_event(
            pci.token(),
            0x0714,
            &mmu_events,
            ga100_intr::gsp_event_func::MMU_FAULT_QUEUED,
            &[],
            &mut batch,
            &mut batch_len,
            &mut schedule,
        ));
        assert_eq!(mmu_events.load(Ordering::Relaxed), 1);

        assert!(!drain_615_rpc_event(
            pci.token(),
            0x0714,
            &mmu_events,
            event::OS_ERROR_LOG,
            &[0u8; 0x14],
            &mut batch,
            &mut batch_len,
            &mut schedule,
        ));
        assert_eq!((batch_len, mmu_events.load(Ordering::Relaxed)), (1, 1));
        assert!(!schedule);
        assert!(pci.notes.is_empty());
    }

    #[test]
    fn flush_gpu_l2_sysmem_dispatches_per_arch_and_respects_safety_guards() {
        use nv_rs_core::gpu::chip_arch::{
            EvictStatus, NV_UFLUSH_L2_FLUSH_DIRTY, NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE,
            NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE_COMPLETED,
            NV_VIRTUAL_FUNCTION_PRIV_L2_SYSMEM_INVALIDATE, NV_XAL_EP_UFLUSH_FB_FLUSH,
            NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED, NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY,
            NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED,
        };
        let _lock = crate::test_lock::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let mut pci = FakePci::default();

        // gpu_id == 0 and unknown GPU return NotGspGpu.
        assert_eq!(
            flush_gpu_l2_sysmem(0, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::NotGspGpu
        );
        assert_eq!(
            flush_gpu_l2_sysmem(0x5499, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::NotGspGpu
        );

        let slot_idx = pool.sessions.iter().position(|s| !s.is_active()).unwrap();
        {
            let s = &mut pool.sessions[slot_idx];
            s.pci = pci.token();
            s.family = ArchFamily::Blackwell2;
            s.probed_boot0 = 0;
            s.probed_boot42 = 0x1b2a_1000;
            s.health = RpcHealth::new();
            s.l2_evict_seq = 0;
            s.l2_evict_ok = 0;
            s.l2_evict_disabled = 0;
            s.l2_evict_timeout = 0;
            s.l2_evict_badf = 0;
            s.l2_evict_skip = 0;
            s.l2_evict_latched_skip = 0;
            s.l2_evict_consec_timeout = 0;
            s.l2_evict_degraded = false;
            s.l2_quarantined_pages = 0;
            s.l2_quarantined_events = 0;
            s.gpu_id.store(0x5401, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
        }

        // M3+L4: Default-off switch (l2_sysmem_evict=0) returns Disabled with zero BAR0 reads
        // and emits rate-limited 0x0064 code 1 carrying caller_tag in word c[63:32].
        crate::rmapi_node::test_trace::clear_diags();
        TEST_L2_EVICT_ENABLED.store(false, Ordering::SeqCst);
        for call in 1u32..=4 {
            assert_eq!(
                flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0x5c00_001e, 0, 0),
                GspEvictOutcome::GspHandled(EvictStatus::Disabled)
            );
            assert_eq!(pool.sessions[slot_idx].l2_evict_disabled, call);
        }
        assert!(pci.bar0_reads.is_empty());
        let dis_diags = crate::rmapi_node::test_trace::take_diags();
        // Rate-limited: calls 1, 2, 4 logged; call 3 suppressed.
        assert_eq!(dis_diags.len(), 3);
        for &(tag, _a, b, c, d) in &dis_diags {
            assert_eq!(tag, DIAG_L2_SYSMEM_EVICT);
            assert_eq!(b & 0xff, u64::from(EvictStatus::Disabled.code()));
            assert_eq!(c >> 32, 0x5c00_001e);
            assert_eq!(d & 0xffff_ffff, 0);
        }

        // Enabled on GB202: issues FB_FLUSH sysmembar -> L2_FLUSH_DIRTY -> L2_SYSMEM_INVALIDATE.
        TEST_L2_EVICT_ENABLED.store(true, Ordering::SeqCst);
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::UVM_UNMAP, 0x1234_5678, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::Ok)
        );
        assert_eq!(
            pci.bar0_reads,
            vec![
                u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH),
                u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED),
                u64::from(NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY),
                u64::from(NV_XAL_EP_UFLUSH_L2_FLUSH_DIRTY_COMPLETED),
                u64::from(NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE),
                u64::from(NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE_COMPLETED),
            ]
        );
        assert_eq!(pool.sessions[slot_idx].l2_evict_ok, 1);
        let ok_diags = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(ok_diags.len(), 1);
        assert_eq!(ok_diags[0].0, DIAG_L2_SYSMEM_EVICT);
        assert_eq!(ok_diags[0].2 & 0xff, 0);
        assert_eq!((ok_diags[0].2 >> 16) & 0xff, 1);
        assert_eq!(ok_diags[0].3 >> 32, 0x1234_5678);

        // L3: 0xbadf on trigger when GB202 BOOT_0==0 & BOOT_42 is valid keeps health.fatal==false,
        // latches l2_evict_degraded, increments l2_evict_badf, and logs BOOT_ALIVE_NONFATAL.
        pci.bar0_reads.clear();
        pci.bar0_reg_values.insert(0x0000_0000, 0);
        pci.bar0_reg_values.insert(0x0000_0a00, 0x1b2a_1000);
        pci.bar0_reg_values
            .insert(u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH), 0xbadf_0200);
        let warns_before = TEST_L2_WARN_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0xaaaa, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: NV_XAL_EP_UFLUSH_FB_FLUSH,
                last_val: 0xbadf_0200,
            })
        );
        assert!(!pool.sessions[slot_idx].health.fatal);
        assert!(pool.sessions[slot_idx].l2_evict_degraded);
        assert_eq!(pool.sessions[slot_idx].l2_evict_badf, 1);
        assert_eq!(pool.sessions[slot_idx].l2_evict_skip, 0);
        assert_eq!(TEST_L2_WARN_CALLS.load(Ordering::SeqCst), warns_before + 1);
        let alive_diags = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(alive_diags.len(), 1);
        assert_ne!(alive_diags[0].2 & EVICT_SUBFLAG_BOOT_ALIVE_NONFATAL, 0);

        // L-2: Mismatched BOOT_42 chip ID during HardwareFault fails verify_boot_alive -> mark_fatal().
        pool.sessions[slot_idx].l2_evict_degraded = false;
        pci.bar0_reads.clear();
        pci.bar0_reg_values.insert(0x0000_0000, 0);
        pci.bar0_reg_values.insert(0x0000_0a00, 0x1700_00a1);
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0xbaaa, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: NV_XAL_EP_UFLUSH_FB_FLUSH,
                last_val: 0xbadf_0200,
            })
        );
        assert!(pool.sessions[slot_idx].health.fatal);
        pool.sessions[slot_idx].health.fatal = false;
        let _ = crate::rmapi_node::test_trace::take_diags();

        // L3: When GPU is truly lost (BOOT_0 == 0xffff_ffff), HardwareFault calls mark_fatal().
        pool.sessions[slot_idx].l2_evict_degraded = false;
        pci.bar0_reads.clear();
        pci.bar0_reg_values.insert(0x0000_0000, u32::MAX);
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0xbbbb, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: NV_XAL_EP_UFLUSH_FB_FLUSH,
                last_val: 0xbadf_0200,
            })
        );
        assert!(pool.sessions[slot_idx].health.fatal);
        assert!(!gpu_mmio_healthy(0x5401));
        assert_eq!(pool.sessions[slot_idx].l2_evict_badf, 3);
        let _ = crate::rmapi_node::test_trace::take_diags();

        // L4: Subsequent call on fatal GPU increments l2_evict_skip (NOT badf) and emits 0x0064.
        pci.bar0_reads.clear();
        pci.bar0_reg_values.clear();
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0xcccc, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: 0,
                last_val: 0,
            })
        );
        assert!(pci.bar0_reads.is_empty());
        assert_eq!(pool.sessions[slot_idx].l2_evict_badf, 3);
        assert_eq!(pool.sessions[slot_idx].l2_evict_skip, 1);
        let skip_diags = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(skip_diags.len(), 1);
        assert_ne!(skip_diags[0].2 & EVICT_SUBFLAG_UNHEALTHY_SKIP, 0);

        // boot_dead skips BAR0 reads, increments l2_evict_skip, and returns HardwareFault.
        pool.sessions[slot_idx].health.fatal = false;
        pool.sessions[slot_idx].l2_evict_degraded = false;
        pci.boot_dead = GSP_BOOT_DEAD_ERRNO;
        assert!(!gpu_mmio_healthy(0x5401));
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 0, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: 0,
                last_val: 0,
            })
        );
        assert!(pci.bar0_reads.is_empty());
        assert_eq!(pool.sessions[slot_idx].l2_evict_skip, 2);
        let _ = crate::rmapi_node::test_trace::take_diags();

        // L2 + L-1: Consecutive timeout latch (4 timeouts -> latch degraded + 1 non-ratelimited
        // latch warning; 5th skips BAR0, increments l2_evict_latched_skip NOT l2_evict_timeout,
        // and does not emit a second latch warning).
        pci.boot_dead = 0;
        pool.sessions[slot_idx].l2_evict_timeout = 0;
        pool.sessions[slot_idx].l2_evict_latched_skip = 0;
        pool.sessions[slot_idx].l2_evict_consec_timeout = 0;
        pool.sessions[slot_idx].l2_evict_degraded = false;
        let latch_warns_before = TEST_L2_LATCH_WARN_CALLS.load(Ordering::SeqCst);
        pci.bar0_reg_values
            .insert(u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH), 0x05);
        pci.bar0_reg_values
            .insert(u64::from(NV_XAL_EP_UFLUSH_FB_FLUSH_COMPLETED), 0x8000_0004);
        crate::rmapi_node::test_trace::set_clock_step_ns(60_000_000);
        for attempt in 1u32..=4 {
            pci.bar0_reads.clear();
            let res = flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, attempt, 0, 0);
            assert!(matches!(res, GspEvictOutcome::GspHandled(EvictStatus::Timeout { .. })));
            assert!(!pci.bar0_reads.is_empty());
        }
        assert!(pool.sessions[slot_idx].l2_evict_degraded);
        assert_eq!(pool.sessions[slot_idx].l2_evict_timeout, 4);
        assert_eq!(pool.sessions[slot_idx].l2_evict_latched_skip, 0);
        assert_eq!(
            TEST_L2_LATCH_WARN_CALLS.load(Ordering::SeqCst),
            latch_warns_before + 1
        );
        let _ = crate::rmapi_node::test_trace::take_diags();
        // 5th call returns Timeout immediately with ZERO BAR0 reads and LATCHED_DEGRADED flag.
        pci.bar0_reads.clear();
        assert_eq!(
            flush_gpu_l2_sysmem(0x5401, evict_reason::RM_FREE, 5, 0, 0),
            GspEvictOutcome::GspHandled(EvictStatus::Timeout { reg: 0, last_val: 0 })
        );
        assert!(pci.bar0_reads.is_empty());
        assert_eq!(pool.sessions[slot_idx].l2_evict_timeout, 4);
        assert_eq!(pool.sessions[slot_idx].l2_evict_latched_skip, 1);
        assert_eq!(
            TEST_L2_LATCH_WARN_CALLS.load(Ordering::SeqCst),
            latch_warns_before + 1
        );
        let latch_diags = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(latch_diags.len(), 1);
        assert_eq!(
            latch_diags[0].2 & 0xff,
            u64::from(EvictStatus::Timeout { reg: 0, last_val: 0 }.code())
        );
        assert_ne!(latch_diags[0].2 & EVICT_SUBFLAG_LATCHED_DEGRADED, 0);
        crate::rmapi_node::test_trace::set_clock_step_ns(0);

        // L-1 quarantine counter tracks per-session pages/events and logs on quarantine & teardown.
        let q_logs_before = TEST_L2_QUARANTINE_LOGS.load(Ordering::SeqCst);
        let q_td_before = TEST_L2_QUARANTINE_TEARDOWN_LOGS.load(Ordering::SeqCst);
        record_l2_quarantined_pages(0x5401, 4);
        record_l2_quarantined_pages(0x5401, 2);
        assert_eq!(pool.sessions[slot_idx].l2_quarantined_pages, 6);
        assert_eq!(pool.sessions[slot_idx].l2_quarantined_events, 2);
        assert_eq!(TEST_L2_QUARANTINE_LOGS.load(Ordering::SeqCst), q_logs_before + 2);
        // Teardown logs the quarantine summary once and clears the session counters.
        assert!(pool.sessions[slot_idx].teardown());
        assert_eq!(
            TEST_L2_QUARANTINE_TEARDOWN_LOGS.load(Ordering::SeqCst),
            q_td_before + 1
        );
        assert_eq!(pool.sessions[slot_idx].l2_quarantined_pages, 0);
        assert_eq!(pool.sessions[slot_idx].l2_quarantined_events, 0);
        // Re-activate slot for the Ampere RPC portion of this test.
        {
            let s = &mut pool.sessions[slot_idx];
            s.pci = pci.token();
            s.probed_boot0 = 0x1700_00a1;
            // GA100 A1 as install() takes it from the lease (boot42=0x170a1000).
            s.probed_boot42 = 0x170a_1000;
            s.health = RpcHealth::new();
            s.gpu_id.store(0x5401, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
        }

        // GA100 (Ampere): sends 0x2080_0a70 sysmembar RPC outside GspRpcGuard, then 0x70010 + 0xb80f00.
        pci.bar0_reg_values.clear();
        pci.bar0_writes.clear();
        pool.sessions[slot_idx].l2_evict_degraded = false;
        pool.sessions[slot_idx].l2_evict_consec_timeout = 0;
        pool.sessions[slot_idx].family = ArchFamily::Ampere;
        static SYSMEMBAR_RPCS: AtomicU32 = AtomicU32::new(0);
        static SYSMEMBAR_MODE: AtomicU32 = AtomicU32::new(0);
        fn mock_sysmembar_rpc(
            _gpu_id: u32,
            escape: u32,
            top: &mut [u8],
            params: &mut [u8],
        ) -> Option<NvStatus> {
            assert_eq!(escape, 0x2a);
            let cmd = u32::from_le_bytes([top[8], top[9], top[10], top[11]]);
            assert_eq!(
                cmd,
                nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR
            );
            assert!(params.is_empty());
            SYSMEMBAR_RPCS.fetch_add(1, Ordering::SeqCst);
            if SYSMEMBAR_MODE.load(Ordering::SeqCst) == 1 {
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                if let Some(s) = pool.by_gpu_mut(0x5401) {
                    s.health.mark_fatal();
                }
                return Some(NvStatus(0x65));
            }
            if SYSMEMBAR_MODE.load(Ordering::SeqCst) == 2 {
                let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
                if let Some(s) = pool.by_gpu_mut(0x5401) {
                    s.health.mark_fatal();
                }
                return Some(NvStatus::OK);
            }
            Some(NvStatus::OK)
        }
        SYSMEMBAR_RPCS.store(0, Ordering::SeqCst);
        SYSMEMBAR_MODE.store(0, Ordering::SeqCst);
        test_set_forward_escape_hook(Some(mock_sysmembar_rpc));
        pci.bar0_reads.clear();
        let ga_res = flush_gpu_l2_sysmem(
            0x5401,
            evict_reason::RM_FREE,
            0xfeed,
            0xc1d0_0001,
            0x2080_0001,
        );
        assert_eq!(ga_res, GspEvictOutcome::GspHandled(EvictStatus::Ok));
        assert_eq!(SYSMEMBAR_RPCS.load(Ordering::SeqCst), 1);
        assert_eq!(
            pci.bar0_writes,
            vec![
                (u64::from(NV_UFLUSH_L2_FLUSH_DIRTY), 1),
                (u64::from(NV_VIRTUAL_FUNCTION_PRIV_L2_SYSMEM_INVALIDATE), 1),
            ]
        );
        // One poll of each, and no NV_PMC_BOOT_42 (0xa00) read with a probed ID present.
        assert_eq!(
            pci.bar0_reads,
            vec![
                u64::from(NV_UFLUSH_L2_FLUSH_DIRTY),
                u64::from(NV_VIRTUAL_FUNCTION_PRIV_L2_SYSMEM_INVALIDATE),
            ]
        );

        // L4: Fatal-session 0x65 on GA100 RPC is logged as HardwareFault (code 3), NOT Timeout.
        let _ = crate::rmapi_node::test_trace::take_diags();
        let badf_before = pool.sessions[slot_idx].l2_evict_badf;
        let skip_before = pool.sessions[slot_idx].l2_evict_skip;
        SYSMEMBAR_MODE.store(1, Ordering::SeqCst);
        let ga_fatal_65 = flush_gpu_l2_sysmem(
            0x5401,
            evict_reason::RM_FREE,
            0xf065,
            0xc1d0_0001,
            0x2080_0001,
        );
        assert_eq!(
            ga_fatal_65,
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault {
                reg: nv_rs_core::rmapi::gsp_route::CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR,
                last_val: 0x65,
            })
        );
        assert_eq!(pool.sessions[slot_idx].l2_evict_badf, badf_before);
        assert_eq!(pool.sessions[slot_idx].l2_evict_skip, skip_before + 1);
        let d_f65 = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(d_f65.len(), 1);
        assert_eq!(d_f65[0].2 & 0xff, 3);
        assert_ne!(d_f65[0].2 & EVICT_SUBFLAG_UNHEALTHY_SKIP, 0);

        // L4: Second unhealthy branch (session goes fatal between RPC and BAR0 lock) emits 0x0064.
        pool.sessions[slot_idx].health = RpcHealth::new();
        SYSMEMBAR_MODE.store(2, Ordering::SeqCst);
        let ga_unhealthy2 = flush_gpu_l2_sysmem(
            0x5401,
            evict_reason::RM_FREE,
            0x5ec2,
            0xc1d0_0001,
            0x2080_0001,
        );
        test_set_forward_escape_hook(None);
        assert_eq!(
            ga_unhealthy2,
            GspEvictOutcome::GspHandled(EvictStatus::HardwareFault { reg: 0, last_val: 0 })
        );
        assert_eq!(pool.sessions[slot_idx].l2_evict_badf, badf_before);
        assert_eq!(pool.sessions[slot_idx].l2_evict_skip, skip_before + 2);
        let d_u2 = crate::rmapi_node::test_trace::take_diags();
        assert_eq!(d_u2.len(), 1);
        assert_eq!(d_u2[0].0, DIAG_L2_SYSMEM_EVICT);
        assert_eq!(d_u2[0].2 & 0xff, 3);
        assert_ne!(d_u2[0].2 & EVICT_SUBFLAG_UNHEALTHY_SKIP, 0);
        assert_eq!(d_u2[0].3 >> 32, 0x5ec2);

        // Reset test state cleanly.
        TEST_L2_EVICT_ENABLED.store(true, Ordering::SeqCst);
        {
            let s = &mut pool.sessions[slot_idx];
            s.active.store(false, Ordering::Release);
            s.gpu_id.store(0, Ordering::Relaxed);
            s.pci = ptr::null_mut();
            s.probed_boot0 = 0;
            s.probed_boot42 = 0;
            s.health = RpcHealth::new();
            s.l2_evict_degraded = false;
            s.l2_evict_consec_timeout = 0;
            s.l2_evict_latched_skip = 0;
            s.l2_quarantined_pages = 0;
            s.l2_quarantined_events = 0;
        }
    }

    #[test]
    fn service_nonstall_interrupts_acks_only_nonstall_and_skips_quiescing_or_dead() {
        let _lock = crate::test_lock::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };

        let mut pci = FakePci::default();
        pci.bar0_reg_values.insert(0x0, 0x1b2a_1000);
        let leaf0_reg = u64::from(ga100_intr::leaf_reg_for_profile(
            ga100_intr::IntrTreeProfile::GH100,
            0,
        ).unwrap());
        let leaf10_reg = u64::from(ga100_intr::leaf_reg_for_profile(
            ga100_intr::IntrTreeProfile::GH100,
            10,
        ).unwrap());
        pci.bar0_reg_values.insert(leaf0_reg, (1 << 2) | (1 << 9));
        pci.bar0_reg_values.insert(leaf10_reg, (1 << 4) | (1 << 11));

        let mut irq_ctx = Ga100IrqContext {
            gpu_id: 0x5402,
            pci: pci.token(),
            profile: ga100_intr::IntrTreeProfile::GH100,
            irq_handle: AtomicPtr::new(ptr::null_mut()),
            is_msi: AtomicBool::new(true),
            is_msix: AtomicBool::new(false),
            quiescing: AtomicBool::new(false),
            gsp_vector: 268,
            nonstall_leaf_masks: [0; ga100_intr::MAX_CPU_INTR_LEAF_COUNT],
            armed_subtree_mask: 0x3f,
            pending_leaves: core::array::from_fn(|_| AtomicU32::new(0)),
            storm_count: AtomicU32::new(0),
            gsp_idle_passes: AtomicU32::new(0),
            gsp_storm_masked: AtomicBool::new(false),
            mmu_fault_queued_events: AtomicU32::new(0),
            foreign_vector_logged: AtomicBool::new(false),
            gpu_lost_logged: AtomicBool::new(false),
            notification_count: 1,
            notification_truncated: false,
            notification_vectors: [ga100_intr::NotificationVector {
                engine_idx: 0,
                vector: 0,
            }; ga100_intr::MAX_NOTIFICATION_VECTORS],
        };
        irq_ctx.nonstall_leaf_masks[0] = 1 << 2;
        irq_ctx.nonstall_leaf_masks[10] = 1 << 4;
        irq_ctx.notification_vectors[0] = ga100_intr::NotificationVector {
            engine_idx: 0,
            vector: 2,
        };

        let slot_idx = pool.sessions.iter().position(|s| !s.is_active()).unwrap();
        {
            let s = &mut pool.sessions[slot_idx];
            s.pci = pci.token();
            s.family = ArchFamily::Blackwell2;
            s.health = RpcHealth::new();
            s.irq_ctx = &mut irq_ctx;
            s.gpu_id.store(0x5402, Ordering::Relaxed);
            s.active.store(true, Ordering::Release);
        }

        // Default-off switch (mc_service_nonstall_drain=0): counts call, performs ZERO MMIO.
        TEST_MC_NONSTALL_DRAIN_ENABLED.store(false, Ordering::SeqCst);
        handle_mc_service_interrupts(0x5402, 0x1);
        assert!(pci.bar0_writes.is_empty());
        assert_eq!(pool.sessions[slot_idx].mc_service_calls, 1);
        assert_eq!(pool.sessions[slot_idx].mc_service_drains, 0);

        // Enabled switch (mc_service_nonstall_drain=1): W1C-acks only nonstall bits in leaf 0 & 10.
        TEST_MC_NONSTALL_DRAIN_ENABLED.store(true, Ordering::SeqCst);
        handle_mc_service_interrupts(0x5402, 0x1);
        TEST_MC_NONSTALL_DRAIN_ENABLED.store(false, Ordering::SeqCst);
        assert_eq!(pool.sessions[slot_idx].mc_service_calls, 2);
        assert_eq!(pool.sessions[slot_idx].mc_service_drains, 1);
        assert_eq!(pci.bar0_writes, vec![(leaf0_reg, 1 << 2), (leaf10_reg, 1 << 4)]);

        // Quiescing skips MMIO cleanly.
        pci.bar0_writes.clear();
        irq_ctx.quiescing.store(true, Ordering::SeqCst);
        service_nonstall_interrupts(0x5402);
        assert!(pci.bar0_writes.is_empty());

        // boot_dead skips MMIO cleanly.
        irq_ctx.quiescing.store(false, Ordering::SeqCst);
        pci.boot_dead = GSP_BOOT_DEAD_ERRNO;
        service_nonstall_interrupts(0x5402);
        assert!(pci.bar0_writes.is_empty());

        // gpu_id == 0 is a no-op.
        pci.boot_dead = 0;
        service_nonstall_interrupts(0);
        assert!(pci.bar0_writes.is_empty());

        {
            let s = &mut pool.sessions[slot_idx];
            s.active.store(false, Ordering::Release);
            s.gpu_id.store(0, Ordering::Relaxed);
            s.pci = ptr::null_mut();
            s.irq_ctx = ptr::null_mut();
        }
    }

    /// GV100 P2P guard: the GV100 PCIe P2P mailbox (`0x139040..0x139300`) is
    /// programmed only between two GV100 engines. A GSP-RM engine (GB202, GA100), alone or
    /// paired with a GV100, gets no peer IDs and not one BAR0 access on either GPU; two GV100
    /// engines still get the mailbox (the positive control).
    #[test]
    fn the_p2p_mailbox_is_programmed_only_between_gv100_engines() {
        use crate::rmapi_engine::{EngineArchMode, LiveEnginePool};
        use nv_rs_core::gpu::chip_arch::ArchFamily;
        let refused = [
            (EngineArchMode::GspRm(ArchFamily::Blackwell2), EngineArchMode::GspRm(ArchFamily::Blackwell2)),
            (EngineArchMode::GspRm(ArchFamily::Ampere), EngineArchMode::GspRm(ArchFamily::Ampere)),
            (EngineArchMode::VoltaGv100, EngineArchMode::GspRm(ArchFamily::Blackwell2)),
            (EngineArchMode::GspRm(ArchFamily::Blackwell2), EngineArchMode::VoltaGv100),
        ];
        let (gpu_a, gpu_b) = (0x0300u32, 0x0400u32);
        let (bar0_a, bar1_a) = (0x1000_0000u64, 0x2000_0000_0000u64);
        let (bar0_b, bar1_b) = (0x1100_0000u64, 0x2100_0000_0000u64);
        for (mode_a, mode_b) in refused {
            let mut pool = LiveEnginePool::new();
            let mut pci_a = FakePci::default();
            let mut pci_b = FakePci::default();
            pool.test_set_engine(0, gpu_a, pci_a.token(), mode_a);
            pool.test_set_engine(1, gpu_b, pci_b.token(), mode_b);
            assert_eq!(
                pool.setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b),
                None,
                "{mode_a:?} {mode_b:?}"
            );
            assert_eq!(pool.peer_id_for(gpu_a, gpu_b), None);
            for pci in [&pci_a, &pci_b] {
                assert!(pci.bar0_writes.is_empty(), "{mode_a:?} {mode_b:?}: {:x?}", pci.bar0_writes);
                assert!(pci.bar0_reads.is_empty(), "{mode_a:?} {mode_b:?}: {:x?}", pci.bar0_reads);
            }
        }
        let mut pool = LiveEnginePool::new();
        let mut pci_a = FakePci::default();
        let mut pci_b = FakePci::default();
        pool.test_set_engine(0, gpu_a, pci_a.token(), EngineArchMode::VoltaGv100);
        pool.test_set_engine(1, gpu_b, pci_b.token(), EngineArchMode::VoltaGv100);
        assert_eq!(
            pool.setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b),
            Some((0, 0))
        );
        assert_eq!(pool.peer_id_for(gpu_a, gpu_b), Some(0));
        for pci in [&pci_a, &pci_b] {
            assert!(!pci.bar0_writes.is_empty());
            assert!(pci.bar0_writes.iter().all(|&(off, _)| (0x13_9040..=0x13_9300).contains(&off)));
        }
    }

    /// Only the pre-Hopper GSP boots (GA100: the 580 and 615
    /// queues of boot_tu102_ga100 and the legacy direct boot) may put the BAR1 P2P keys in
    /// SET_REGISTRY; the GB202 FSP boot never does, whatever its clock-boost and timer inputs
    /// (ga100_platform_hooks::boot_p2p_registry decides from this flag).
    #[test]
    fn only_the_ga100_boots_may_send_gsp_rm_the_bar1_p2p_registry_keys() {
        assert!(BootQueueProfile::ga100_libos2().bar1_p2p_registry);
        for (boost, timer) in [(false, 0u64), (true, 0x1234_5678)] {
            assert!(!BootQueueProfile::gb202_libos3(boost, timer).bar1_p2p_registry);
        }
    }

    /// A 580 shared message queue whose GSP-RM status queue (`msgqTxCreate` with SWAP_RX: 63
    /// entries of 4 KiB after a 4 KiB header) holds `records`, one element each, as GSP-RM
    /// pushes them; the CPU's read pointer is still 0.
    fn status_queue_580(records: &[(u32, &[u8])]) -> Vec<u8> {
        use nv_rs_core::gpu::gsp_boot::{MSGQ_580_PAGE_BYTES, MSGQ_580_STATQ_OFFSET};
        let mut shared = vec![0u8; MSGQ_580_SHARED_BYTES];
        let header = [0u32, 0x4_0000, 0x1000, 0x3f, records.len() as u32, 1, 0x20, 0x1000];
        for (i, w) in header.iter().enumerate() {
            wr_u32_le(&mut shared, MSGQ_580_STATQ_OFFSET + i * 4, *w);
        }
        for (k, &(function, payload)) in records.iter().enumerate() {
            let off = MSGQ_580_STATQ_OFFSET + 0x1000 + k * MSGQ_580_PAGE_BYTES;
            let rpc = RpcHeader::request(function, payload.len() as u32, k as u32, 0);
            let (_, elems) = nv_rs_core::gpu::gsp_rpc::pack_message(
                &mut shared[off..off + MSGQ_580_PAGE_BYTES],
                k as u32,
                &rpc,
                payload,
            )
            .expect("an element");
            assert_eq!(elems, 1);
        }
        shared
    }

    /// A DMA buffer of `bytes` with no device behind it, standing for a shared message queue.
    fn test_dma_buffer(bytes: usize) -> DmaBuffer {
        DmaBuffer {
            backing: Backing {
                token: 0x5e6,
                cpu_token: 0,
                bytes: bytes as u64,
                alignment: 0x1000,
                coherent: true,
            },
            mapping: DeviceMapping {
                token: 0x5e6,
                address: 0x1_0000_0000,
                bytes: bytes as u64,
            },
        }
    }

    /// A live 580 session of `gpu_id` on `pci` as `ga100_irq_drain_round` finds it: a heap
    /// workspace and a boot DMA set whose shared message queue is `shared`, behind a LinuxDma
    /// with no device. Returns its pool slot for [`retire_drain_session`].
    fn install_drain_session(gpu_id: u32, pci: *mut c_void, shared: &mut [u8]) -> usize {
        let ws = HeapWorkspace::allocate().expect("GSP workspace").into_raw();
        let bd = GspBootDmaSet::alloc_heap().expect("boot DMA set");
        unsafe {
            (*bd).shared_mq_dma = Some(test_dma_buffer(shared.len()));
            (*bd).shared_mq_ptr = shared.as_mut_ptr();
        }
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let i = pool
            .sessions
            .iter()
            .position(|s| !s.is_active())
            .expect("a free session");
        let s = &mut pool.sessions[i];
        s.health.reset();
        s.pci = pci;
        s.workspace = ws;
        s.boot_dma = bd;
        s.dma = Some(LinuxDma::test_detached());
        s.tu102 = None;
        s.gb202_fsp = false;
        s.gb202_chip_id0 = None;
        s.generation.store(0x5e6, Ordering::Release);
        s.shutdown.store(false, Ordering::Release);
        s.gpu_id.store(gpu_id, Ordering::Relaxed);
        s.active.store(true, Ordering::Release);
        i
    }

    /// Undoes [`install_drain_session`].
    fn retire_drain_session(i: usize) {
        let _guard = GspRpcGuard::lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let s = &mut pool.sessions[i];
        s.active.store(false, Ordering::Release);
        s.gpu_id.store(0, Ordering::Relaxed);
        s.generation.store(0, Ordering::Release);
        s.pci = ptr::null_mut();
        s.dma = None;
        let (bd, ws) = (s.boot_dma, s.workspace);
        s.boot_dma = ptr::null_mut();
        s.workspace = ptr::null_mut();
        unsafe {
            (*bd).shared_mq_dma = None;
            (*bd).shared_mq_ptr = ptr::null_mut();
            let _ = nv_rs_clock_store_free(bd.cast());
            let _ = nv_rs_clock_store_free(ws.cast());
        }
    }

    /// The IRQ context of a GA100 whose interrupt tree the drain round never touches.
    fn drain_irq_ctx(gpu_id: u32, pci: *mut c_void) -> Ga100IrqContext {
        Ga100IrqContext {
            gpu_id,
            pci,
            profile: ga100_intr::IntrTreeProfile::GA100,
            irq_handle: AtomicPtr::new(ptr::null_mut()),
            is_msi: AtomicBool::new(true),
            is_msix: AtomicBool::new(false),
            quiescing: AtomicBool::new(false),
            gsp_vector: 0,
            nonstall_leaf_masks: [0; ga100_intr::MAX_CPU_INTR_LEAF_COUNT],
            armed_subtree_mask: 0,
            pending_leaves: core::array::from_fn(|_| AtomicU32::new(0)),
            storm_count: AtomicU32::new(0),
            gsp_idle_passes: AtomicU32::new(0),
            gsp_storm_masked: AtomicBool::new(false),
            mmu_fault_queued_events: AtomicU32::new(0),
            foreign_vector_logged: AtomicBool::new(false),
            gpu_lost_logged: AtomicBool::new(false),
            notification_count: 0,
            notification_truncated: false,
            notification_vectors: [ga100_intr::NotificationVector {
                engine_idx: 0,
                vector: 0,
            }; ga100_intr::MAX_NOTIFICATION_VECTORS],
        }
    }

    /// F3 (S6) at the call sites. One RC_TRIGGERED record (exceptType `xid` on a channel of
    /// engine 1, partitionAttributionId 0x55) has the same effects on every path that hands it
    /// to the one RC handler: an RPC wait (`PciGsp580Host::on_async_event` itself, under
    /// gsp_abi 580 and 615), the 580 IRQ drain (`ga100_irq_drain_round` popping it off the
    /// session's status queue) and the 615 IRQ drain (`drain_615_frame`, which that round calls
    /// for each frame it pops): NOTE_GSP_OS_ERROR, one GSP Xid line and diag 0x0f40 with the
    /// record's fields. With N4's Row 5 a record of an armed CE scrubber lane's channel is the
    /// lane's: the lane fails with the record's exceptType and no user hears of it (no offer to
    /// the RC notifier queue, no wake). The record of a user channel (the next ChID) leaves the
    /// lane alone. At rc_notifier_cpu_write=1, which offers every record, it is offered to the
    /// queue once, and the queue stub refuses it as a full queue does, so it is delivered
    /// unqueued; at 2 (auto, the module default) on a GPU no channel allocation armed, as GA100
    /// at defaults, it is offered to none. Either way the RPC wait delivers it at once, and a
    /// drain queues a wakeup that carries the exceptType and partitionAttributionId. Without an
    /// HBM snapshot (exceptType 31) no path asks for an HBM backoff; with one, a
    /// memory-integrity record (Xid 48) asks for exactly one on every path: the RPC wait
    /// schedules it at once, a drain through its flag.
    #[test]
    fn an_rc_record_has_the_same_effects_through_the_rpc_waits_and_both_irq_drains() {
        use core::mem::MaybeUninit;
        type Batch = [MaybeUninit<PendingGspWakeup>; MAX_GSP_IRQ_BATCH];
        let _lock = crate::test_lock::lock();
        let _restore = TestGlobalsRestore;
        // queue_gsp_rc_record offers a record to nv_rs_rc_notifier_queue only when
        // rc_notifier_cpu_write lets it in; the tests start at 0, which offers none. Each case
        // runs at 1 (every record) and at 2 (auto) on this GPU, which no allocation armed, with
        // the queue stub refusing whatever it is offered.
        use nv_rs_core::rmapi::gsp_route::{RC_CPU_WRITE_ALL, RC_CPU_WRITE_AUTO, RC_CPU_WRITE_OFF};
        struct RcQueueRestore;
        impl Drop for RcQueueRestore {
            fn drop(&mut self) {
                crate::rmapi_node::test_set_rc_queue(RC_CPU_WRITE_OFF, false);
            }
        }
        let _rc_queue = RcQueueRestore;
        const GPU: u32 = 0x00fe_6600;
        crate::rmapi_node::rc_notifier_disarm_gpu(GPU);
        let (engine, pattr) = (1u32, 0x55u16);
        let func = ga100_intr::gsp_event_func::RC_TRIGGERED;
        crate::rmapi_node::test_set_pci_gpu_id(GPU);
        // rpc_rc_triggered_v17_02 of exceptType `xid` on `chid`: the 580 head (0x30 bytes) and
        // the 615 one (64 bytes).
        let payloads = |xid: u32, chid: u32| {
            let mut p580 = [0u8; 0x30];
            let mut p615 = [0u8; 0x40];
            for p in [&mut p580[..], &mut p615[..]] {
                p[0x00..0x04].copy_from_slice(&engine.to_le_bytes());
                p[0x04..0x08].copy_from_slice(&chid.to_le_bytes());
                p[0x0c..0x10].copy_from_slice(&1u32.to_le_bytes()); // exceptLevel
                p[0x10..0x14].copy_from_slice(&xid.to_le_bytes());
                p[0x14..0x18].copy_from_slice(&2u32.to_le_bytes()); // scope
                p[0x18..0x1a].copy_from_slice(&pattr.to_le_bytes());
                p[0x1c..0x20].copy_from_slice(&0x0000_1000u32.to_le_bytes());
                p[0x20..0x24].copy_from_slice(&0x0000_7f00u32.to_le_bytes());
                p[0x24..0x28].copy_from_slice(&0x1au32.to_le_bytes());
            }
            p580[0x2c..0x30].copy_from_slice(&64u32.to_le_bytes());
            p615[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
            (p580, p615)
        };
        for (mode, xid, chid, hbm_snapshot) in [
            (RC_CPU_WRITE_ALL, 31u32, 7u32, false),
            (RC_CPU_WRITE_ALL, 48, 9, true),
            (RC_CPU_WRITE_AUTO, 31, 7, false),
            (RC_CPU_WRITE_AUTO, 48, 9, true),
        ] {
            crate::rmapi_node::test_set_rc_queue(mode, true);
            test_set_hbm_snapshot(GPU, hbm_snapshot);
            for (path, lane_rc) in (0..4).flat_map(|p| [(p, true), (p, false)]) {
                let what = (mode, xid, path, lane_rc);
                // The lane is armed on `chid`; a user channel's record names the next ChID.
                let rc_chid = if lane_rc { chid } else { chid + 1 };
                let (p580, p615) = payloads(xid, rc_chid);
                let want_0f40 = (
                    (u64::from(rc_chid) << 32) | u64::from(engine),
                    (u64::from(xid) << 32) | 1,
                    2u64 << 32,
                    (u64::from(pattr) << 32) | 64,
                );
                let mut pci = FakePci::default();
                let events = AtomicU32::new(0);
                let mut batch: Batch = [const { MaybeUninit::uninit() }; MAX_GSP_IRQ_BATCH];
                let mut batch_len = 0usize;
                let mut hbm = false;
                let dma = LinuxDma::test_detached();
                let mq = test_dma_buffer(MSGQ_580_SHARED_BYTES);
                crate::ce_scrub::test_arm_rc_lane(GPU, chid, engine);
                crate::rmapi_node::clear_gpu_hbm_fault(GPU);
                crate::rmapi_node::test_trace::clear_diags();
                let logs = crate::rmapi_node::test_rc_error_log_count();
                let offered = crate::rmapi_node::test_rc_queue_calls();
                let scheduled = crate::rmapi_node::test_hbm_backoff_schedules();
                match path {
                    0 | 1 => {
                        crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(if path == 0 { 580 } else { 615 });
                        let mut inner = GspPciHost {
                            pci: pci.token(),
                            reg_save_area: [0; 8],
                            tu102: None,
                            gb202_chip_id0: None,
                        };
                        let mut host = PciGsp580Host {
                            inner: &mut inner,
                            dma: &dma,
                            mq: &mq,
                        };
                        let payload: &[u8] = if path == 0 { &p580 } else { &p615 };
                        Gsp580Host::on_async_event(&mut host, func, payload);
                        crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
                    }
                    2 => {
                        crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(580);
                        let mut shared = status_queue_580(&[(func, &p580[..])]);
                        let slot = install_drain_session(GPU, pci.token(), &mut shared);
                        let ctx = drain_irq_ctx(GPU, pci.token());
                        let round = ga100_irq_drain_round(&ctx, &mut batch, &mut batch_len);
                        retire_drain_session(slot);
                        crate::rmapi_node::nv_rs_rmapi_set_gsp_abi(620);
                        assert!(round.session && !round.more, "{what:?}");
                        assert_eq!(round.popped, 1, "{what:?}");
                        assert_eq!(ctx.mmu_fault_queued_events.load(Ordering::Relaxed), 0);
                        hbm = round.schedule_hbm_backoff;
                    }
                    _ => {
                        let mut ws = HeapWorkspace::allocate().expect("GSP workspace");
                        let mut health = RpcHealth::new();
                        let mut inner = GspPciHost {
                            pci: pci.token(),
                            reg_save_area: [0; 8],
                            tu102: None,
                            gb202_chip_id0: None,
                        };
                        let mut host = PciGsp580Host {
                            inner: &mut inner,
                            dma: &dma,
                            mq: &mq,
                        };
                        let mut body = [0u8; RPC_HEADER_BYTES + 0x40];
                        RpcHeader::request(func, 0x40, 0, 0)
                            .encode(&mut body[..RPC_HEADER_BYTES])
                            .unwrap();
                        body[RPC_HEADER_BYTES..].copy_from_slice(&p615);
                        let pci_token = pci.token();
                        drain_615_frame(
                            &mut ws.as_mut().rpc_615,
                            &mut host,
                            &mut health,
                            pci_token,
                            GPU,
                            &events,
                            NVDM_TYPE_RM_RPC,
                            &body,
                            &mut batch,
                            &mut batch_len,
                            &mut hbm,
                        );
                        assert!(!health.fatal, "{what:?}");
                    }
                }
                assert_eq!(pci.note(NOTE_GSP_OS_ERROR), Some(xid), "{what:?}");
                assert_eq!(crate::rmapi_node::test_rc_error_log_count(), logs + 1, "{what:?}");
                let lane_hit = if lane_rc { (1, xid) } else { (0, 0) };
                assert_eq!(crate::ce_scrub::test_arm_rc_lane(0, 0, 0), lane_hit, "{what:?}");
                let diags: std::vec::Vec<_> = crate::rmapi_node::test_trace::take_diags()
                    .into_iter()
                    .filter(|d| d.0 == 0x0f40)
                    .map(|d| (d.1, d.2, d.3, d.4))
                    .collect();
                assert_eq!(diags, [want_0f40], "{what:?}");
                // Auto on an unarmed GPU offers nothing; 1 offers each user record once.
                let offers = usize::from(!lane_rc && mode == RC_CPU_WRITE_ALL);
                assert_eq!(crate::rmapi_node::test_rc_queue_calls(), offered + offers, "{what:?}");
                assert_eq!(events.load(Ordering::Relaxed), 0);
                let rpc_wait = path < 2;
                // The RPC wait schedules the HBM backoff itself; a drain leaves it to its caller
                // (outside GspRpcGuard) through the flag.
                assert_eq!(
                    crate::rmapi_node::test_hbm_backoff_schedules() - scheduled,
                    usize::from(rpc_wait && hbm_snapshot),
                    "{what:?}"
                );
                assert_eq!(hbm, !rpc_wait && hbm_snapshot, "{what:?}");
                if rpc_wait {
                    assert_eq!(batch_len, 0, "{what:?}: the RPC wait delivers at once");
                } else if lane_rc {
                    assert_eq!(batch_len, 0, "{what:?}: a lane's record wakes nobody");
                } else {
                    assert_eq!(batch_len, 1, "{what:?}");
                    let wk = unsafe { batch[0].assume_init() };
                    assert!(wk.is_rc && !wk.b_notify_list, "{what:?}");
                    assert_eq!((wk.data_or_xid, wk.info16), (xid, pattr), "{what:?}");
                }
            }
        }
        test_set_hbm_snapshot(GPU, false);
        crate::rmapi_node::clear_gpu_hbm_fault(GPU);
    }
    #[test]
    fn ga100_80g_with_64g_bar1_binds_physical_bar1_and_guards_other_cases() {
        const GIB: u64 = 1u64 << 30;
        const MIB: u64 = 1u64 << 20;
        assert!(should_bind_physical_bar1(false, 64 * GIB, 80 * GIB));
        assert!(should_bind_physical_bar1(false, 64 * GIB, 48 * GIB));
        assert!(should_bind_physical_bar1(false, 64 * GIB, 10 * GIB));
        assert!(!should_bind_physical_bar1(false, 256 * MIB, 80 * GIB));
        assert!(!should_bind_physical_bar1(false, 32 * GIB, 80 * GIB));
        assert!(should_bind_physical_bar1(true, 128 * GIB, 96 * GIB));
        assert!(!should_bind_physical_bar1(true, 64 * GIB, 96 * GIB));
        assert!(!should_bind_physical_bar1(false, 0, 80 * GIB));
    }


    #[test]
    fn bar1_p2p_info_clamps_80g_cmp170hx_to_64g_bar1_and_fails_closed_without_usable_regions() {
        const MIB: u64 = 1u64 << 20;
        const GIB: u64 = 1u64 << 30;
        const GPU: u32 = 0x8102;
        let _serial = crate::test_lock::lock();
        let mut ws: std::boxed::Box<GspWorkspace> =
            std::boxed::Box::new(unsafe { core::mem::zeroed() });
        ws.static_bar1_ready = true;
        ws.bar1_physical = true;
        ws.bar1_phys = 0x4000_0000_0000;
        ws.bar1_bytes = 64 * GIB;
        ws.static_info_valid = true;
        ws.static_info_580.fb_length = 80 * GIB;
        ws.static_info_580.num_fb_regions = 0;

        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            let s = &mut pool.sessions[0];
            s.gpu_id.store(GPU, Ordering::Relaxed);
            s.family = ArchFamily::Ampere;
            s.workspace = &mut *ws as *mut GspWorkspace;
            s.shutdown.store(false, Ordering::Release);
            s.generation.store(1, Ordering::Release);
            s.active.store(true, Ordering::Release);

            assert_eq!(bar1_p2p_info(GPU), None);

            ws.static_info_580.num_fb_regions = 1;
            ws.static_info_580.fb_regions[0].base = 0;
            ws.static_info_580.fb_regions[0].limit = (80 * GIB) - 1;
            ws.static_info_580.fb_regions[0].reserved = 1;
            ws.static_info_580.fb_regions[0].protected = true;
            assert_eq!(bar1_p2p_info(GPU), None);

            ws.static_info_580.num_fb_regions = 2;
            ws.static_info_580.fb_regions[1].base = 0;
            ws.static_info_580.fb_regions[1].limit = (79 * GIB) + (512 * MIB) - 1;
            ws.static_info_580.fb_regions[1].reserved = 0;
            ws.static_info_580.fb_regions[1].protected = false;
            assert_eq!(
                bar1_p2p_info(GPU),
                Some((0x4000_0000_0000, 64 * GIB, 0, 64 * GIB, ArchFamily::Ampere))
            );

            ws.static_info_580.fb_regions[1].base = 16 * MIB;
            ws.static_info_580.fb_regions[1].limit = (47 * GIB) - 1;
            assert_eq!(
                bar1_p2p_info(GPU),
                Some((0x4000_0000_0000, 64 * GIB, 16 * MIB, 47 * GIB, ArchFamily::Ampere))
            );

            ws.static_info_valid = false;
            assert_eq!(bar1_p2p_info(GPU), None);

            s.workspace = ptr::null_mut();
            s.active.store(false, Ordering::Release);
            s.gpu_id.store(0, Ordering::Relaxed);
        }
    }

    #[test]
    fn escape_0xc8_bypasses_fatal_on_both_580_and_615_while_bar0_healthy() {
        use nv_rs_core::gpu::gsp_cuda_mem_580::{
            RpcInvalidateTlbV2303, MMU_INVALIDATE_ALL_TLB, RPC_INVALIDATE_TLB_V23_03_BYTES,
        };
        let _lock = crate::test_lock::lock();
        let prev_abi = gsp_abi();
        const GPU: u32 = 0x00fe_0c81;
        let pci: *mut FakePci = Box::into_raw(Box::default());
        let slot = install_fake_session(GPU, 0xc802, pci.cast(), ArchFamily::Ampere);
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].health.mark_fatal();
        }
        let req = RpcInvalidateTlbV2303 {
            pdb_address: 0,
            reg_val: MMU_INVALIDATE_ALL_TLB,
        };
        for abi in [GspAbiVersion::R580, GspAbiVersion::R615] {
            set_gsp_abi(abi);
            let mut params = [0u8; RPC_INVALIDATE_TLB_V23_03_BYTES];
            req.encode(&mut params).unwrap();
            let mut top = [0u8; 4];
            let writes_before = unsafe { (*pci).bar0_writes.len() };
            let st_ok = forward_escape(GPU, 0xc8, &mut top, &mut params);
            assert_eq!(st_ok, Some(NvStatus::OK));
            assert!(unsafe { (*pci).bar0_writes.len() } > writes_before);
        }
        unsafe { (*pci).boot_dead = GSP_BOOT_DEAD_ERRNO };
        let writes_before = unsafe { (*pci).bar0_writes.len() };
        let mut params = [0u8; RPC_INVALIDATE_TLB_V23_03_BYTES];
        req.encode(&mut params).unwrap();
        let mut top = [0u8; 4];
        assert_eq!(forward_escape(GPU, 0xc8, &mut top, &mut params), Some(NvStatus(0x65)));
        assert_eq!(unsafe { (*pci).bar0_writes.len() }, writes_before);

        unsafe { (*pci).boot_dead = 0 };
        retire_fake_session(slot);
        set_gsp_abi(prev_abi);
        drop(unsafe { Box::from_raw(pci) });
    }

    #[test]
    fn f5_0xc8_badf_fault_and_fatal_session_fast_fail_latch() {
        use nv_rs_core::gpu::gsp_cuda_mem_580::{
            RpcInvalidateTlbV2303, MMU_INVALIDATE_ALL_TLB,
            NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE, RPC_INVALIDATE_TLB_V23_03_BYTES,
        };
        let _lock = crate::test_lock::lock();
        let prev_abi = gsp_abi();
        set_gsp_abi(GspAbiVersion::R615);
        const GPU: u32 = 0x00fe_0f51;
        let pci: *mut FakePci = Box::into_raw(Box::default());
        let slot = install_fake_session(GPU, 0xf501, pci.cast(), ArchFamily::Ampere);
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].health.mark_fatal();
            (*pci)
                .bar0_reg_values
                .insert(NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE as u64, 0xbadf_0001);
        }
        let req = RpcInvalidateTlbV2303 {
            pdb_address: 0,
            reg_val: MMU_INVALIDATE_ALL_TLB,
        };
        let mut params = [0u8; RPC_INVALIDATE_TLB_V23_03_BYTES];
        req.encode(&mut params).unwrap();
        let mut top = [0u8; 4];
        // First 0xc8 on fatal session hits 0xbadf_0001 -> fails fast (1 read) & latches!
        let st1 = forward_escape(GPU, 0xc8, &mut top, &mut params);
        assert_eq!(st1, Some(NvStatus(0x40)));
        let reads_after_1 = unsafe { (*pci).bar0_reads.len() };
        let writes_after_1 = unsafe { (*pci).bar0_writes.len() };
        assert_eq!(reads_after_1, 1);
        assert_eq!(writes_after_1, 1);

        // Second 0xc8 on fatal session fails fast from latch with ZERO BAR0 I/O!
        let st2 = forward_escape(GPU, 0xc8, &mut top, &mut params);
        assert_eq!(st2, Some(NvStatus(0x65)));
        assert_eq!(unsafe { (*pci).bar0_reads.len() }, reads_after_1);
        assert_eq!(unsafe { (*pci).bar0_writes.len() }, writes_after_1);

        retire_fake_session(slot);
        set_gsp_abi(prev_abi);
        drop(unsafe { Box::from_raw(pci) });
    }

    #[test]
    fn u4_bar1_p2p_info_enforces_47bit_physical_reach() {
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_0f52;
        const PA_47: u64 = 1u64 << 47;
        // bar1_phys >= 1<<47 must fail closed (None).
        unsafe {
            test_install_bar1_p2p_session(3, GPU, ArchFamily::Ampere, PA_47, 1 << 30, 1 << 30);
            assert_eq!(bar1_p2p_info(GPU), None);
            // bar1_phys 2 MiB below 1<<47 clamps reachable_end to 2 MiB!
            test_install_bar1_p2p_session(
                3,
                GPU,
                ArchFamily::Ampere,
                PA_47 - (2 << 20),
                64 << 20,
                64 << 20,
            );
            assert_eq!(
                bar1_p2p_info(GPU),
                Some((PA_47 - (2 << 20), 64 << 20, 0, 2 << 20, ArchFamily::Ampere))
            );
            test_deactivate_dummy_session(GPU);
        }
    }

    #[test]
    fn ce_pt_doorbell_gb202_param_and_time0_guards() {
        use nv_rs_core::gpu::ce_pt_channel::{doorbell_refuse as r, GB202_DOORBELL_TOKEN_BIT30};
        let _lock = crate::test_lock::lock();
        const GPU: u32 = 0x00fe_705c;
        const GEN: u64 = 0x705c;
        const TOKEN: u32 = GB202_DOORBELL_TOKEN_BIT30 | (0x0e << 16) | 7;
        const TIME0: u64 = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x80;
        const DOORBELL: u64 = nv_rs_core::gpu::gsp_cuda_mem_580::GA100_USERMODE_BAR0_OFFSET + 0x90;
        const BOOT42: u64 = 0x0000_0a00;
        const GB202_BOOT42: u32 = 0x1b2a_1000; // Blackwell2 arch=0x1b, impl=0x2

        let mut pci = FakePci::default();
        pci.bar0_reg_values.insert(TIME0, 0x1234_5680);
        pci.bar0_reg_values.insert(BOOT42, GB202_BOOT42);

        let slot = install_fake_session(GPU, GEN, pci.token(), ArchFamily::Blackwell2);
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].probed_boot42 = GB202_BOOT42;
        }

        // Default param=0: refuses with PARAM_DISABLED and writes zero BAR0 registers
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Err(r::PARAM_DISABLED));
        assert!(pci.bar0_writes.is_empty());

        // Enabled param=1 + live TIME_0: rings exact bit-30 token
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Ok(()));
        assert_eq!(pci.bar0_writes, vec![(DOORBELL, TOKEN)]);

        // Aligned 0xbad0_0000 TIME_0 wrap: confirmed live via PMC_BOOT_42
        pci.bar0_writes.clear();
        pci.bar0_reg_values.insert(TIME0, 0xbad0_0000);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Ok(()));
        assert_eq!(pci.bar0_writes, vec![(DOORBELL, TOKEN)]);

        // Unaligned 0xbadf_5601 PRI fault: refuses immediately with BAD_TIME0
        pci.bar0_writes.clear();
        pci.bar0_reg_values.insert(TIME0, 0xbadf_5601);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Err(r::BAD_TIME0));
        assert!(pci.bar0_writes.is_empty());

        // Aligned wrap + dead PMC_BOOT_42 (0xffff_ffff): refuses with BAD_BOOT42
        pci.bar0_reg_values.insert(TIME0, 0xbad0_0000);
        pci.bar0_reg_values.insert(BOOT42, 0xffff_ffff);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Err(r::BAD_BOOT42));
        assert!(pci.bar0_writes.is_empty());

        // Non-GB202 impl=0x3 (e.g. GB203): refuses with UNSUPPORTED_FAMILY
        pci.bar0_reg_values.insert(TIME0, 0x1234_5680);
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].probed_boot42 = 0x1b3a_1000;
        }
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN), Err(r::UNSUPPORTED_FAMILY));
        assert!(pci.bar0_writes.is_empty());

        // L4: RPC mutex contention times out cleanly before any BAR0 write
        pci.bar0_writes.clear();
        unsafe {
            let pool = &mut *ptr::addr_of_mut!(GSP_SESSIONS);
            pool.sessions[slot].probed_boot42 = GB202_BOOT42;
        }
        crate::rmapi_node::test_set_rpc_lock_busy(true);
        assert_eq!(
            ring_usermode_doorbell_for_ce_pt(GPU, GEN, TOKEN),
            Err(r::RPC_LOCK_TIMEOUT)
        );
        crate::rmapi_node::test_set_rpc_lock_busy(false);
        assert!(pci.bar0_writes.is_empty());

        // N2: GA100 arm is ALSO strictly gated on uvm_pt_ce_write=1
        retire_fake_session(slot);
        let ga_slot = install_fake_session(GPU, GEN, pci.token(), ArchFamily::Ampere);
        pci.bar0_writes.clear();
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
        assert_eq!(
            ring_usermode_doorbell_for_ce_pt(GPU, GEN, 0x0004_0007),
            Err(r::PARAM_DISABLED)
        );
        assert!(pci.bar0_writes.is_empty());
        crate::ce_pt::test_hooks::PARAM_ENABLED.store(true, Ordering::SeqCst);
        assert_eq!(ring_usermode_doorbell_for_ce_pt(GPU, GEN, 0x0004_0007), Ok(()));
        assert_eq!(pci.bar0_writes, vec![(DOORBELL, 0x0004_0007)]);

        crate::ce_pt::test_hooks::PARAM_ENABLED.store(false, Ordering::SeqCst);
        retire_fake_session(ga_slot);
    }

    #[test]
    fn bar1_p2p_info_allows_52bit_gb202_while_keeping_47bit_ga100_ceiling() {
        let _lock = crate::test_lock::lock();
        const GPU_GB: u32 = 0x00fe_b202;
        const PA_47: u64 = 1u64 << 47;
        const PA_52: u64 = 1u64 << 52;
        unsafe {
            // 48-bit BAR1 GPA (> 47-bit GA100 ceiling) is accepted on Blackwell2 MMU V3.
            test_install_bar1_p2p_session(
                3,
                GPU_GB,
                ArchFamily::Blackwell2,
                PA_47 + (1u64 << 40),
                128 << 30,
                95 << 30,
            );
            assert_eq!(
                bar1_p2p_info(GPU_GB),
                Some((PA_47 + (1u64 << 40), 128 << 30, 0, 95 << 30, ArchFamily::Blackwell2))
            );
            // At 52-bit ceiling, fails closed.
            test_install_bar1_p2p_session(
                3,
                GPU_GB,
                ArchFamily::Blackwell2,
                PA_52,
                128 << 30,
                95 << 30,
            );
            assert_eq!(bar1_p2p_info(GPU_GB), None);
            test_deactivate_dummy_session(GPU_GB);
        }
    }
}
