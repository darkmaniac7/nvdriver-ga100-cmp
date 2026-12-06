//! Kernel FFI hooks connecting `nv_rs_core::gpu::ga100_platform` to Linux C shims,
//! `gsp_bringup`, and `rmapi_node` while keeping per-function stack frames tiny.

use core::ffi::c_void;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::ga100_platform::{
    is_forbidden_read_reg, read_ga100_dram_ecc_fuse_enabled, resolve_ga100_hbm_ecc_enabled,
    Ga100DdllRecalReport, Ga100DdllRecalState, Ga100ExtendedFbPlan, Ga100HbmPllPlan,
    Ga100HbmRuntimeController, Ga100HbmWriteMode, Ga100MemoryGeometry, Ga100P2pPolicyMode,
    Ga100Wpr2Bounds, Ga100Wpr2LayoutInputs, HbmPllError, HbmPllExecutionReport,
    HostBridgeP2pPolicy, IommuMode, MmioOps, P2pDecision, P2pDenyReason, P2pLogEvent,
    P2pTopologyInfo, PciId, RollbackStatus, EINVAL, EIO, GA100_HBM_NDIV_MAX_NO_ECC,
    GA100_PLL_LOCK_POLL_ITERS, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE,
};
use nv_rs_core::gpu::gsp_falcon_hs;
use nv_rs_core::gpu::hbm_clock::{
    execute_ga100_backoff_step, Ga100BackoffStepOutcome, Ga100HbmAutoBackoff,
};
use nv_rs_core::gpu::gsp_sequencer::SequencerHost;
use nv_rs_core::rmapi::system::GpuP2pTopo;

/// 24-byte C-compatible PCIe P2P topology snapshot mirroring `struct nv_rs_p2p_topo`
/// in `kernel-open/nvidia/pci_adapter.h`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RawP2pTopo {
    pub host_vendor: u16,
    pub host_device: u16,
    pub host_subvendor: u16,
    pub host_subdevice: u16,
    pub root_vendor: u16,
    pub root_device: u16,
    pub switch_key: u32,
    pub root_valid: u8,
    pub acs_redirect: u8,
    pub iommu_mode: u8,
    pub cpu_vendor: u8,
    pub cpu_family: u16,
    pub hypervisor_type: u8,
    pub hypervisor_present: u8,
}

const _: () = assert!(core::mem::size_of::<RawP2pTopo>() == 24);

impl RawP2pTopo {
    #[inline]
    pub const fn decode_iommu_mode(raw: u8) -> IommuMode {
        match raw {
            0 => IommuMode::Disabled,
            1 => IommuMode::Passthrough,
            _ => IommuMode::StrictTranslating,
        }
    }

    #[inline]
    pub const fn to_gpu_p2p_topo(&self) -> GpuP2pTopo {
        GpuP2pTopo {
            host_vendor: self.host_vendor,
            host_device: self.host_device,
            host_subvendor: self.host_subvendor,
            root_vendor: self.root_vendor,
            root_device: self.root_device,
            switch_key: self.switch_key,
            root_valid: self.root_valid != 0,
            acs_redirect: (self.acs_redirect & 1) != 0,
            non_root_acs_redirect: (self.acs_redirect & 2) != 0,
            iommu_mode: Self::decode_iommu_mode(self.iommu_mode),
            cpu_vendor: self.cpu_vendor,
            cpu_family: self.cpu_family,
            hypervisor_type: self.hypervisor_type,
            hypervisor_present: self.hypervisor_present != 0,
        }
    }
}

extern "C" {
    pub fn nv_rs_ga100_hbm_ndiv() -> u32;
    pub fn nv_rs_ga100_hbm_ddll() -> bool;
    pub fn nv_rs_hbm_auto_backoff() -> bool;
    pub fn nv_rs_ga100_hbm_clock_log(
        gpu_id: u32,
        from_mhz: u32,
        to_mhz: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        active_ch: u32,
    );
    pub fn nv_rs_ga100_hbm_ddll_log(gpu_id: u32, ddll_state: u32, st0: u32, st1: u32);
    pub fn nv_rs_ga100_hbm_backoff_log(
        gpu_id: u32,
        trigger_xid: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        actual_ndiv: u32,
        err: i32,
        rollback_code: u32,
        locked_out: bool,
    );
    pub fn nv_rs_ga100_hbm_warn_log(
        gpu_id: u32,
        kind: u32,
        ndiv_a: u32,
        ndiv_b: u32,
        err: i32,
    );
    fn nv_rs_pci_device_id(pci: *mut c_void) -> u16;
    fn nv_rs_os_busy_us(us: u32);
    fn nv_rs_os_sleep_us(us: u32);
    fn nv_rs_clock_ktime_ns() -> u64;
    pub fn nv_rs_ga100_late_pma() -> bool;
    pub fn nv_rs_enable_resizable_bar() -> bool;
    pub fn nv_rs_ga100_p2p_policy() -> u32;
    pub fn nv_rs_ga100_force_unsafe_p2p() -> bool;
    pub fn nv_rs_ga100_bar1_p2p() -> bool;
    pub fn nv_rs_gb202_bar1_p2p() -> bool;
    pub fn nv_rs_ga100_p2p_log(event_code: u32, vendor: u16, device: u16);
    pub fn nv_rs_force_p2p() -> u32;
    pub fn nv_rs_pci_lease_p2p_topology(pci: *mut c_void, out: *mut RawP2pTopo) -> i32;
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_gpu_id(pci: *mut c_void) -> u32;
}

/// BAR0 `MmioOps` adapter backed by an existing `SequencerHost` (used during GSP bring-up).
pub struct SeqMmioAdapter<'a, H: SequencerHost>(pub &'a mut H);

impl<H: SequencerHost> MmioOps for SeqMmioAdapter<'_, H> {
    fn read32(&mut self, reg: u32) -> Result<u32, i32> {
        if is_forbidden_read_reg(reg) {
            return Err(EINVAL);
        }
        self.0.read32(reg).map_err(|_| EIO)
    }

    fn write32(&mut self, reg: u32, val: u32) -> Result<(), i32> {
        self.0.write32(reg, val).map_err(|_| EIO)
    }

    fn delay_us(&mut self, us: u32) {
        if us > 0 {
            self.0.delay_us(us);
        }
    }

    fn monotonic_ns(&mut self) -> Option<u64> {
        Some(unsafe { nv_rs_clock_ktime_ns() })
    }
}

/// BAR0 `MmioOps` adapter backed by a live `struct nv_rs_pci *` lease (used by runtime sysfs
/// callbacks, workqueue auto-backoff, and session teardown) with real delay and monotonic timeout.
pub struct PciMmioAdapter {
    pub pci: *mut c_void,
    pub sleepable: bool,
}

impl MmioOps for PciMmioAdapter {
    fn read32(&mut self, reg: u32) -> Result<u32, i32> {
        if self.pci.is_null() || is_forbidden_read_reg(reg) {
            return Err(EINVAL);
        }
        let mut val = 0u32;
        let rc = unsafe { nv_rs_pci_read32(self.pci, u64::from(reg), &mut val) };
        if rc != 0 {
            Err(rc)
        } else {
            Ok(val)
        }
    }

    fn write32(&mut self, reg: u32, val: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(EINVAL);
        }
        let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(reg), val) };
        if rc != 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }

    fn delay_us(&mut self, us: u32) {
        if us == 0 {
            return;
        }
        if self.sleepable {
            unsafe { nv_rs_os_sleep_us(us) };
        } else {
            unsafe { nv_rs_os_busy_us(us) };
        }
    }

    fn monotonic_ns(&mut self) -> Option<u64> {
        Some(unsafe { nv_rs_clock_ktime_ns() })
    }
}

/// `nv_rs_ga100_p2p_log` event: the host-bridge policy admitted PCIe P2P, but the chip has no
/// reviewed BAR1 P2P path, so `SET_REGISTRY` does not carry the BAR1 P2P keys.
pub const P2P_LOG_REGISTRY_WITHHELD: u32 = 6;

/// What a GSP boot's `SET_REGISTRY` does with the host-bridge P2P `decision`: whether GSP-RM
/// gets the BAR1 P2P keys (`RMDynBar1P2PEnable=1`, `RMDisableFeatureDisablement=1`,
/// `RMForceP2PType=2`), and the `nv_rs_ga100_p2p_log` event (0: none) with the PCI id it
/// names. Only a boot whose chip has a reviewed BAR1 P2P registry path (`chip_reviewed`: the
/// pre-Hopper GSP boots, GA100, whose host-bridge policy this is) may get the keys. On any
/// other chip (such as GB202, where direct BAR1 P2P is not supported) a decision
/// that admits P2P is logged as withheld ([`P2P_LOG_REGISTRY_WITHHELD`]) and the keys stay
/// out, whatever the parameters, so GSP-RM is never set up for a P2P path that the CPU side
/// refuses (G2). A deny is logged as before on every chip.
pub fn boot_p2p_registry(
    decision: P2pDecision,
    chip_reviewed: bool,
    host_bridge: PciId,
    root_port: Option<PciId>,
) -> (bool, u32, PciId) {
    if !chip_reviewed && decision.is_allowed() {
        if decision.is_static_bar1_p2p() {
            // CPU-local Static BAR1 P2P needs zero GSP-RM registry keys (R4):
            // log info event 7 (GA100/EPYC) or 8 (GB202 VMware/AMD) while keeping
            // SET_REGISTRY identical to default-off.
            let code = match decision.log_event() {
                P2pLogEvent::InfoVmwareAmdBar1P2pEnabled => 8u32,
                _ => 7u32,
            };
            return (false, code, host_bridge);
        }
        return (false, P2P_LOG_REGISTRY_WITHHELD, host_bridge);
    }
    let (event_code, log_id) = match decision.log_event() {
        P2pLogEvent::None => (0u32, host_bridge),
        P2pLogEvent::WarnConsumerIntelBlocked => {
            let id = match decision {
                P2pDecision::Deny {
                    reason: P2pDenyReason::ConsumerIntelRootPort { root_port: rp },
                } => rp,
                _ => host_bridge,
            };
            (1u32, id)
        }
        P2pLogEvent::WarnAcsOrIommuBlocked => (2u32, root_port.unwrap_or(host_bridge)),
        P2pLogEvent::WarnUnverifiedBridgeBlocked => (3u32, host_bridge),
        P2pLogEvent::WarnUnsafeOverrideActive => (4u32, root_port.unwrap_or(host_bridge)),
        P2pLogEvent::InfoP2pEnabled => (5u32, host_bridge),
        P2pLogEvent::InfoAmdEpycStaticBar1P2pEnabled => (7u32, host_bridge),
        P2pLogEvent::InfoVmwareAmdBar1P2pEnabled => (8u32, host_bridge),
    };
    (decision.gsp_dyn_bar1_p2p_enabled(), event_code, log_id)
}

/// Evaluates `HostBridgeP2pPolicy` for single-GPU GSP `SET_REGISTRY` (`RMDynBar1P2PEnable`),
/// emitting the structured kernel log message once per boot. `chip_reviewed`: the booting
/// chip has a reviewed BAR1 P2P registry path ([`boot_p2p_registry`]); without one the result
/// is always `false`.
#[inline(never)]
pub fn evaluate_boot_p2p_and_log(
    pci: *mut c_void,
    dyn_bar1_p2p: bool,
    chip_reviewed: bool,
    family: ArchFamily,
) -> bool {
    let mut raw_topo = RawP2pTopo::default();
    let topo_ok = unsafe { nv_rs_pci_lease_p2p_topology(pci, &mut raw_topo) } == 0;
    let mode = Ga100P2pPolicyMode::from_u32(unsafe { nv_rs_ga100_p2p_policy() })
        .unwrap_or(Ga100P2pPolicyMode::Auto);
    let force_p2p = unsafe { nv_rs_force_p2p() };
    let force_unsafe = unsafe { nv_rs_ga100_force_unsafe_p2p() };
    let ga100_bar1_p2p = unsafe { nv_rs_ga100_bar1_p2p() };
    let gb202_bar1_p2p = unsafe { nv_rs_gb202_bar1_p2p() };
    let policy = HostBridgeP2pPolicy::new(mode, force_p2p, dyn_bar1_p2p, force_unsafe);

    let host_bridge = if topo_ok {
        PciId::new(raw_topo.host_vendor, raw_topo.host_device)
    } else {
        PciId::new(0, 0)
    };
    let root_port = if topo_ok && raw_topo.root_valid != 0 {
        Some(PciId::new(raw_topo.root_vendor, raw_topo.root_device))
    } else {
        None
    };
    let acs = topo_ok && (raw_topo.acs_redirect & 1) != 0;
    let non_root_acs = topo_ok && (raw_topo.acs_redirect & 2) != 0;
    let iommu = if topo_ok {
        RawP2pTopo::decode_iommu_mode(raw_topo.iommu_mode)
    } else {
        IommuMode::StrictTranslating
    };

    let decision = if family == ArchFamily::Ampere && ga100_bar1_p2p && topo_ok {
        let epyc_topo = P2pTopologyInfo {
            host_bridge,
            host_subvendor: raw_topo.host_subvendor,
            gpu_a_root_port: root_port,
            acs_redirect_enabled: acs,
            non_root_acs_redirect: non_root_acs,
            iommu_mode: iommu,
            cpu_vendor: raw_topo.cpu_vendor,
            cpu_family: raw_topo.cpu_family,
            hypervisor_type: raw_topo.hypervisor_type,
            hypervisor_present: raw_topo.hypervisor_present != 0,
            static_bar1_ready: true,
            ..P2pTopologyInfo::EMPTY
        };
        policy.with_ga100_bar1_p2p(true).evaluate(&epyc_topo)
    } else if family == ArchFamily::Blackwell2 && !chip_reviewed && gb202_bar1_p2p && topo_ok {
        let vmware_topo = P2pTopologyInfo {
            host_bridge,
            host_subvendor: raw_topo.host_subvendor,
            gpu_a_root_port: root_port,
            acs_redirect_enabled: acs,
            non_root_acs_redirect: non_root_acs,
            iommu_mode: iommu,
            cpu_vendor: raw_topo.cpu_vendor,
            cpu_family: raw_topo.cpu_family,
            hypervisor_type: raw_topo.hypervisor_type,
            hypervisor_present: raw_topo.hypervisor_present != 0,
            static_bar1_ready: true,
            ..P2pTopologyInfo::EMPTY
        };
        policy.with_gb202_bar1_p2p(true).evaluate(&vmware_topo)
    } else {
        policy.evaluate_single_gpu(host_bridge, root_port, acs, iommu)
    };
    let (dyn_bar1, event_code, log_id) =
        boot_p2p_registry(decision, chip_reviewed, host_bridge, root_port);
    if event_code != 0 {
        unsafe { nv_rs_ga100_p2p_log(event_code, log_id.vendor, log_id.device) };
    }
    dyn_bar1
}

/// Populates `out` in place with GA100 boot-time WPR2 bounds (zero large stack copy).
#[inline(never)]
pub fn compute_boot_wpr2_bounds_into(
    boot_geom: &Ga100MemoryGeometry,
    elf_bytes: u64,
    bootloader_bytes: u64,
    mmu_lock_lo: Option<u64>,
    heap_override_mb: u32,
    out: &mut Ga100Wpr2Bounds,
) {
    let inp = Ga100Wpr2LayoutInputs {
        elf_bytes,
        bootloader_bytes,
        mmu_lock_lo,
        wpr_end_margin: 0,
        heap_override_mb,
    };
    let _ = boot_geom.compute_wpr2_bounds_into(&inp, out);
}

/// Reconciles boot-time WPR2 bounds against current post-`GET_GSP_STATIC_INFO` hardware
/// `LOCAL_MEMORY_RANGE` and assigned PCI BAR1 length in place.
#[inline(never)]
pub fn reconcile_post_init_fb<H: SequencerHost>(
    host: &mut H,
    boot_geom: &Ga100MemoryGeometry,
    wpr_bounds: &Ga100Wpr2Bounds,
    bar1_bytes: u64,
    out_plan: &mut Ga100ExtendedFbPlan,
) {
    let ext_geom = match host.read32(NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE) {
        Ok(lmr) => Ga100MemoryGeometry::from_local_memory_range(lmr).unwrap_or(*boot_geom),
        Err(_) => *boot_geom,
    };
    // Keep a read error distinct from a valid absent MMU lock: if the lock registers cannot be
    // read cleanly, do not widen beyond boot_geom so hardware-locked VRAM is never exposed.
    let (reconcile_geom, ext_lock_lo) =
        match gsp_falcon_hs::read_mmu_lock_ga100_checked(host, ext_geom.usable_fb_bytes) {
            Ok(lock) => (ext_geom, lock.map(|l| l.lo)),
            Err(_) => (*boot_geom, None),
        };
    let opt_in = unsafe { nv_rs_ga100_late_pma() };
    let _ = Ga100ExtendedFbPlan::reconcile_into(
        boot_geom,
        wpr_bounds,
        &reconcile_geom,
        ext_lock_lo,
        bar1_bytes,
        opt_in,
        out_plan,
    );
}

#[inline]
fn log_ga100_hbm_ddll(gpu_id: u32, ddll: Ga100DdllRecalReport) {
    if ddll.state != Ga100DdllRecalState::Disabled {
        unsafe {
            nv_rs_ga100_hbm_ddll_log(gpu_id, ddll.state as u32, ddll.st0, ddll.st1);
        }
    }
}

/// Initializes the per-GPU GA100 HBM2 MCLK PLL runtime controller and auto-backoff state
/// after `NOTE_GSP_STAGE = 3`. Leaves hardware clocks untouched when `ga100_hbm_ndiv == 0`,
/// and refuses targets above `54` (`1458 MHz`) unless both `ga100_hbm_ddll=1` and verified
/// HBM2e DRAM ECC are active (`disable_ecc=0`, GSP `bEnabledEccFBPA=1`, fuse bit 16 set).
#[inline(never)]
pub fn init_ga100_hbm_post_gsp<H: SequencerHost>(
    pci: *mut c_void,
    host: &mut H,
    gsp_fb_ecc_enabled: bool,
    disable_ecc: bool,
    out_ctrl: &mut Option<Ga100HbmRuntimeController>,
    out_backoff: &mut Option<Ga100HbmAutoBackoff>,
) {
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let device_id = unsafe { nv_rs_pci_device_id(pci) };
    let target = unsafe { nv_rs_ga100_hbm_ndiv() };
    let ddll_enabled = unsafe { nv_rs_ga100_hbm_ddll() };
    let mut io = SeqMmioAdapter(host);
    let fuse_ecc_dram = read_ga100_dram_ecc_fuse_enabled(&mut io);
    let ecc_enabled = resolve_ga100_hbm_ecc_enabled(gsp_fb_ecc_enabled, fuse_ecc_dram, disable_ecc);
    match Ga100HbmRuntimeController::init_from_hardware_with_policy(
        &mut io,
        target,
        Ga100HbmWriteMode::Multicast,
        GA100_PLL_LOCK_POLL_ITERS,
        ddll_enabled,
        ecc_enabled,
    ) {
        Ok((ctrl_raw, maybe_report)) => {
            let ctrl = ctrl_raw.with_pci_device_id(device_id);
            if ctrl.boot_coeff.ndiv() > ctrl.restore_target_ndiv() {
                unsafe {
                    nv_rs_ga100_hbm_warn_log(
                        gpu_id,
                        1,
                        u32::from(ctrl.boot_coeff.ndiv()),
                        u32::from(ctrl.restore_target_ndiv()),
                        0,
                    );
                }
            }
            let init_epoch = crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id);
            *out_backoff = Some(Ga100HbmAutoBackoff::new(
                ctrl.backoff_floor_ndiv(),
                target.min(255) as u8,
                ctrl.current_ndiv(),
                init_epoch,
            ));
            *out_ctrl = Some(ctrl);
            if let Some(rep) = maybe_report {
                unsafe {
                    nv_rs_ga100_hbm_clock_log(
                        gpu_id,
                        rep.previous_mhz,
                        rep.applied_mhz,
                        u32::from(rep.previous_ndiv),
                        u32::from(rep.applied_ndiv),
                        u32::from(rep.active_channels),
                    );
                }
                log_ga100_hbm_ddll(gpu_id, rep.ddll);
            }
        }
        Err(exec_err) if target != 0 => {
            if matches!(exec_err.cause, HbmPllError::NdivRequiresEcc { .. }) {
                unsafe {
                    nv_rs_ga100_hbm_warn_log(
                        gpu_id,
                        3,
                        target,
                        u32::from(GA100_HBM_NDIV_MAX_NO_ECC),
                        exec_err.cause.to_errno(),
                    );
                }
            }
            // Only survey live hardware as the boot baseline when hardware was untouched or
            // rollback succeeded; a failed rollback can leave a partial target programmed.
            if matches!(
                exec_err.rollback,
                RollbackStatus::NotNeeded | RollbackStatus::Succeeded
            ) {
            if let Ok((ctrl_raw, _)) = Ga100HbmRuntimeController::init_from_hardware_with_policy(
                &mut io,
                0,
                Ga100HbmWriteMode::Multicast,
                GA100_PLL_LOCK_POLL_ITERS,
                ddll_enabled,
                ecc_enabled,
            ) {
                let ctrl = ctrl_raw.with_pci_device_id(device_id);
                if ctrl.boot_coeff.ndiv() > ctrl.restore_target_ndiv() {
                    unsafe {
                        nv_rs_ga100_hbm_warn_log(
                            gpu_id,
                            1,
                            u32::from(ctrl.boot_coeff.ndiv()),
                            u32::from(ctrl.restore_target_ndiv()),
                            0,
                        );
                    }
                }
                let init_epoch = crate::rmapi_node::gpu_hbm_fault_epoch(gpu_id);
                *out_backoff = Some(Ga100HbmAutoBackoff::new(
                    ctrl.backoff_floor_ndiv(),
                    0,
                    ctrl.current_ndiv(),
                    init_epoch,
                ));
                *out_ctrl = Some(ctrl);
            }
            }
        }
        Err(_) => {}
    }
}

/// Restores the GA100 HBM2 MCLK PLL to `restore_target_ndiv()` during teardown while BAR0 is
/// still live (no-op on the default path when the card booted at or below SKU stock). Logs a
/// warning if restore fails instead of silently discarding the error.
#[inline(never)]
pub fn restore_ga100_hbm_on_teardown(
    pci: *mut c_void,
    ctrl_slot: &mut Option<Ga100HbmRuntimeController>,
) {
    let Some(ctrl) = ctrl_slot.as_mut() else {
        return;
    };
    let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
    let mut io = PciMmioAdapter {
        pci,
        sleepable: true,
    };
    match ctrl.restore_boot_default(&mut io) {
        Ok(Some(rep)) => {
            unsafe {
                nv_rs_ga100_hbm_clock_log(
                    gpu_id,
                    rep.previous_mhz,
                    rep.applied_mhz,
                    u32::from(rep.previous_ndiv),
                    u32::from(rep.applied_ndiv),
                    u32::from(rep.active_channels),
                );
            }
            log_ga100_hbm_ddll(gpu_id, rep.ddll);
        }
        Ok(None) => {}
        Err(exec_err) => {
            if !matches!(exec_err.rollback, RollbackStatus::NotNeeded) {
                let _ = ctrl.resync_from_hardware(&mut io);
            }
            unsafe {
                nv_rs_ga100_hbm_warn_log(
                    gpu_id,
                    2,
                    u32::from(ctrl.current_ndiv()),
                    u32::from(ctrl.restore_target_ndiv()),
                    exec_err.cause.to_errno(),
                );
            }
        }
    }
}

/// Applies a live manual NDIV change (`0` = restore SKU stock/boot, `36..=57` = tune MCLK) on
/// one active GA100 session in process context (caller holds per-GPU HBM lock, NOT `GspRpcGuard`).
/// When `was_locked_out` is `true`, verifies live `COEFF` across all active channels before
/// allowing a same-value write to clear lockout.
#[inline(never)]
pub fn apply_ga100_hbm_on_session(
    pci: *mut c_void,
    ctrl: &mut Ga100HbmRuntimeController,
    requested_ndiv: u32,
    was_locked_out: bool,
) -> Result<Option<HbmPllExecutionReport>, (i32, bool)> {
    if let Err(err) = Ga100HbmPllPlan::validate_ndiv_with_ceiling(
        requested_ndiv,
        ctrl.ddll_enabled,
        ctrl.ecc_enabled,
        ctrl.max_ddll_ndiv(),
    ) {
        if matches!(err, HbmPllError::NdivRequiresEcc { .. }) {
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            unsafe {
                nv_rs_ga100_hbm_warn_log(
                    gpu_id,
                    3,
                    requested_ndiv,
                    u32::from(GA100_HBM_NDIV_MAX_NO_ECC),
                    err.to_errno(),
                );
            }
        }
        return Err((err.to_errno(), false));
    }
    let mut io = PciMmioAdapter {
        pci,
        sleepable: true,
    };
    match ctrl.apply_manual_ndiv_verified(&mut io, requested_ndiv, was_locked_out) {
        Ok(Some(rep)) => {
            let gpu_id = unsafe { nv_rs_pci_gpu_id(pci) };
            unsafe {
                nv_rs_ga100_hbm_clock_log(
                    gpu_id,
                    rep.previous_mhz,
                    rep.applied_mhz,
                    u32::from(rep.previous_ndiv),
                    u32::from(rep.applied_ndiv),
                    u32::from(rep.active_channels),
                );
            }
            log_ga100_hbm_ddll(gpu_id, rep.ddll);
            Ok(Some(rep))
        }
        Ok(None) => Ok(None),
        Err(exec_err) => {
            let wrote_hw = !matches!(exec_err.rollback, RollbackStatus::NotNeeded);
            if wrote_hw {
                let _ = ctrl.resync_from_hardware(&mut io);
            }
            Err((exec_err.cause.to_errno(), wrote_hw))
        }
    }
}

/// Executes one opt-in automatic GA100 HBM backoff step in workqueue context (caller holds
/// per-GPU HBM lock and a retained `pci` lease, NEVER `GspRpcGuard`), emitting a distinct
/// kernel log line naming the trigger Xid, target, active NDIV, rollback status, and lockout.
#[inline(never)]
pub fn run_ga100_hbm_backoff_step(
    gpu_id: u32,
    pci: *mut c_void,
    ctrl: &mut Ga100HbmRuntimeController,
    backoff: &mut Ga100HbmAutoBackoff,
    auto_enabled: bool,
    cur_epoch: u32,
    trigger_xid: u32,
    now_ns: u64,
) -> Ga100BackoffStepOutcome {
    let mut io = PciMmioAdapter {
        pci,
        sleepable: true,
    };
    let outcome = execute_ga100_backoff_step(
        ctrl,
        backoff,
        &mut io,
        auto_enabled,
        cur_epoch,
        trigger_xid,
        now_ns,
    );
    match outcome {
        Ga100BackoffStepOutcome::Noop => {}
        Ga100BackoffStepOutcome::Stepped {
            from_ndiv,
            to_ndiv,
            trigger_xid,
            ddll,
            ..
        } => {
            unsafe {
                nv_rs_ga100_hbm_backoff_log(
                    gpu_id,
                    trigger_xid,
                    u32::from(from_ndiv),
                    u32::from(to_ndiv),
                    u32::from(to_ndiv),
                    0,
                    0,
                    false,
                );
            }
            log_ga100_hbm_ddll(gpu_id, ddll);
        }
        Ga100BackoffStepOutcome::Failed {
            target_ndiv,
            actual_ndiv,
            trigger_xid,
            cause_errno,
            rollback_code,
            locked_out,
        } => unsafe {
            nv_rs_ga100_hbm_backoff_log(
                gpu_id,
                trigger_xid,
                u32::from(actual_ndiv),
                u32::from(target_ndiv),
                u32::from(actual_ndiv),
                cause_errno,
                rollback_code,
                locked_out,
            );
        },
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::ga100_platform::HV_TYPE_UNKNOWN;
    use nv_rs_core::gpu::ga100_platform::{PCI_DEV_INTEL_RPL_PEG11, PCI_VENDOR_INTEL};

    /// The BAR1 P2P registry keys (`RMDynBar1P2PEnable`,
    /// `RMDisableFeatureDisablement`, `RMForceP2PType`) reach GSP-RM only on a chip with a
    /// reviewed BAR1 P2P path. A GA100 boot keeps the host-bridge decision and its log line, as
    /// before. A GB202 boot never gets the keys, whatever the P2P parameters; a decision that
    /// admits P2P is logged as withheld (event 6). A deny is logged the same on both.
    #[test]
    fn bar1_p2p_registry_keys_reach_gsp_rm_only_on_a_reviewed_chip() {
        use Ga100P2pPolicyMode::{Auto, UnsafeForceAll};
        let rpl_host = PciId::new(PCI_VENDOR_INTEL, 0xa700);
        let rpl_port = PciId::new(PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG11);
        let vmware_host = PciId::new(PCI_VENDOR_INTEL, 0x7190);
        // (ga100_p2p_policy, force_p2p, dyn_bar1_p2p, ga100_force_unsafe_p2p, host bridge, root
        // port), then (keys, log event, logged PCI id) on GA100 and on GB202.
        let cases = [
            // Intel Raptor Lake host at force_p2p=0x11: consumer root port blocks it on both chips.
            ((Auto, 0x11, true, false, rpl_host, Some(rpl_port)), (false, 1, rpl_port), (false, 1, rpl_port)),
            // Intel Raptor Lake host with ga100_force_unsafe_p2p=1: GA100 gets the keys and the override warning,
            // GB202 neither.
            ((Auto, 0x11, true, true, rpl_host, Some(rpl_port)), (true, 4, rpl_port), (false, 6, rpl_host)),
            // ESXi hypervisor guest at force_p2p=0x11: the unverified VMware host bridge blocks it on both.
            ((Auto, 0x11, true, false, vmware_host, None), (false, 3, vmware_host), (false, 3, vmware_host)),
            // ESXi hypervisor guest with ga100_p2p_policy=3.
            ((UnsafeForceAll, 0x11, true, false, vmware_host, None), (true, 5, vmware_host), (false, 6, vmware_host)),
            // dyn_bar1_p2p=0: no keys on either; GA100 still logs its decision.
            ((UnsafeForceAll, 0x11, false, false, vmware_host, None), (false, 5, vmware_host), (false, 6, vmware_host)),
            // force_p2p=0 (the default): denied by the parameter, nothing to log.
            ((UnsafeForceAll, 0, true, true, rpl_host, Some(rpl_port)), (false, 0, rpl_host), (false, 0, rpl_host)),
        ];
        for ((mode, force_p2p, dyn_bar1, force_unsafe, host, port), ga100, gb202) in cases {
            let decision = HostBridgeP2pPolicy::new(mode, force_p2p, dyn_bar1, force_unsafe)
                .evaluate_single_gpu(host, port, false, IommuMode::Passthrough);
            let what = (mode, force_p2p, dyn_bar1, force_unsafe, decision);
            assert_eq!(boot_p2p_registry(decision, true, host, port), ga100, "GA100 {what:x?}");
            assert_eq!(boot_p2p_registry(decision, false, host, port), gb202, "GB202 {what:x?}");
        }
    }

    mod boot_p2p_stubs {
        use super::*;
        use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        use std::sync::Mutex;

        static TEST_POLICY: AtomicU32 = AtomicU32::new(0);
        static TEST_FORCE_P2P: AtomicU32 = AtomicU32::new(0);
        static TEST_FORCE_UNSAFE: AtomicBool = AtomicBool::new(false);
        static TEST_GA100_BAR1_P2P: AtomicBool = AtomicBool::new(false);
        static TEST_GB202_BAR1_P2P: AtomicBool = AtomicBool::new(false);
        static TEST_TOPO: Mutex<RawP2pTopo> = Mutex::new(RawP2pTopo {
            host_vendor: 0,
            host_device: 0,
            host_subvendor: 0,
            host_subdevice: 0,
            root_vendor: 0,
            root_device: 0,
            switch_key: 0,
            root_valid: 0,
            acs_redirect: 0,
            iommu_mode: 0,
            cpu_vendor: 0,
            cpu_family: 0,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: 0,
        });
        static TEST_LOGS: Mutex<Vec<(u32, u16, u16)>> = Mutex::new(Vec::new());

        pub fn configure(
            topo: RawP2pTopo,
            policy: u32,
            force_p2p: u32,
            force_unsafe: bool,
            ga100_bar1_p2p: bool,
        ) {
            *TEST_TOPO.lock().unwrap() = topo;
            TEST_POLICY.store(policy, Ordering::SeqCst);
            TEST_FORCE_P2P.store(force_p2p, Ordering::SeqCst);
            TEST_FORCE_UNSAFE.store(force_unsafe, Ordering::SeqCst);
            TEST_GA100_BAR1_P2P.store(ga100_bar1_p2p, Ordering::SeqCst);
            TEST_GB202_BAR1_P2P.store(false, Ordering::SeqCst);
            TEST_LOGS.lock().unwrap().clear();
        }

        pub fn set_gb202_bar1_p2p(enabled: bool) {
            TEST_GB202_BAR1_P2P.store(enabled, Ordering::SeqCst);
        }

        pub fn take_logs() -> Vec<(u32, u16, u16)> {
            core::mem::take(&mut *TEST_LOGS.lock().unwrap())
        }

        #[no_mangle]
        pub unsafe extern "C" fn nv_rs_pci_lease_p2p_topology(
            _pci: *mut c_void,
            out: *mut RawP2pTopo,
        ) -> i32 {
            if !out.is_null() {
                *out = *TEST_TOPO.lock().unwrap();
            }
            0
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_ga100_p2p_policy() -> u32 {
            TEST_POLICY.load(Ordering::SeqCst)
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_force_p2p() -> u32 {
            TEST_FORCE_P2P.load(Ordering::SeqCst)
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_ga100_force_unsafe_p2p() -> bool {
            TEST_FORCE_UNSAFE.load(Ordering::SeqCst)
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_ga100_bar1_p2p() -> bool {
            TEST_GA100_BAR1_P2P.load(Ordering::SeqCst)
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_gb202_bar1_p2p() -> bool {
            TEST_GB202_BAR1_P2P.load(Ordering::SeqCst)
        }

        #[no_mangle]
        pub extern "C" fn nv_rs_ga100_p2p_log(event_code: u32, vendor: u16, device: u16) {
            TEST_LOGS.lock().unwrap().push((event_code, vendor, device));
        }
    }

    #[test]
    fn ga100_boot_p2p_registry_withholds_keys_enforces_positive_allowlist_and_arch_gate() {
        use nv_rs_core::gpu::ga100_platform::{
            HV_TYPE_KVM, PCI_DEV_AMD_ROME_HOST, PCI_DEV_AMD_ROME_ROOT_PORT,
            PCI_DEV_INTEL_RPL_PEG11, PCI_VENDOR_AMD, PCI_VENDOR_INTEL,
        };
        let _lock = crate::test_lock::lock();
        let epyc_rome_chassis = RawP2pTopo {
            host_vendor: PCI_VENDOR_AMD,
            host_device: PCI_DEV_AMD_ROME_HOST,
            host_subvendor: 0,
            host_subdevice: 0,
            root_vendor: PCI_VENDOR_AMD,
            root_device: PCI_DEV_AMD_ROME_ROOT_PORT,
            switch_key: 0,
            root_valid: 1,
            acs_redirect: 1,
            iommu_mode: 1,
            cpu_vendor: 1,
            cpu_family: 0x17,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: 0,
        };

        boot_p2p_stubs::configure(epyc_rome_chassis, 0, 0, false, false);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert!(boot_p2p_stubs::take_logs().is_empty());

        boot_p2p_stubs::configure(epyc_rome_chassis, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            true,
            ArchFamily::Ampere
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(7, PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_HOST)]
        );

        let bad_rp = RawP2pTopo { root_device: 0x9999, ..epyc_rome_chassis };
        boot_p2p_stubs::configure(bad_rp, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert_eq!(boot_p2p_stubs::take_logs(), vec![(2, PCI_VENDOR_AMD, 0x9999)]);

        let sw_acs = RawP2pTopo { acs_redirect: 3, ..epyc_rome_chassis };
        boot_p2p_stubs::configure(sw_acs, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(2, PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)]
        );

        let strict_iommu = RawP2pTopo { iommu_mode: 2, ..epyc_rome_chassis };
        boot_p2p_stubs::configure(strict_iommu, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(2, PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_ROOT_PORT)]
        );

        let kvm = RawP2pTopo { hypervisor_type: HV_TYPE_KVM, acs_redirect: 0, ..epyc_rome_chassis };
        boot_p2p_stubs::configure(kvm, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(3, PCI_VENDOR_AMD, PCI_DEV_AMD_ROME_HOST)]
        );

        let rpl_181 = RawP2pTopo {
            host_vendor: PCI_VENDOR_INTEL,
            host_device: 0xa700,
            host_subvendor: 0,
            host_subdevice: 0,
            root_vendor: PCI_VENDOR_INTEL,
            root_device: PCI_DEV_INTEL_RPL_PEG11,
            switch_key: 0,
            root_valid: 1,
            acs_redirect: 0,
            iommu_mode: 1,
            cpu_vendor: 2,
            cpu_family: 6,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: 0,
        };
        boot_p2p_stubs::configure(rpl_181, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ampere
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(1, PCI_VENDOR_INTEL, PCI_DEV_INTEL_RPL_PEG11)]
        );

        boot_p2p_stubs::configure(epyc_rome_chassis, 0, 0, false, true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ada
        ));
        assert!(boot_p2p_stubs::take_logs().is_empty());
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Blackwell2
        ));
        assert!(boot_p2p_stubs::take_logs().is_empty());
    }

    #[test]
    fn gb202_boot_p2p_registry_logs_vmware_amd_and_withholds_keys() {
        use nv_rs_core::gpu::ga100_platform::{
            CPU_VENDOR_AMD, HV_TYPE_VMWARE, PCI_DEV_INTEL_440BX_HOST, PCI_VENDOR_INTEL,
            PCI_VENDOR_VMWARE,
        };
        let _lock = crate::test_lock::lock();
        let vmw_54 = RawP2pTopo {
            host_vendor: PCI_VENDOR_INTEL,
            host_device: PCI_DEV_INTEL_440BX_HOST,
            host_subvendor: PCI_VENDOR_VMWARE,
            host_subdevice: 0x1976,
            root_vendor: 0,
            root_device: 0,
            switch_key: 0,
            root_valid: 0,
            acs_redirect: 0,
            iommu_mode: 0,
            cpu_vendor: CPU_VENDOR_AMD,
            cpu_family: 0x19,
            hypervisor_type: HV_TYPE_VMWARE,
            hypervisor_present: 1,
        };
        // Default gb202_bar1_p2p=false: no keys, no logs
        boot_p2p_stubs::configure(vmw_54, 0, 0, false, false);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Blackwell2
        ));
        assert!(boot_p2p_stubs::take_logs().is_empty());

        // Opt-in gb202_bar1_p2p=true on Blackwell2: no GSP dyn keys, logs event 8
        boot_p2p_stubs::set_gb202_bar1_p2p(true);
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Blackwell2
        ));
        assert_eq!(
            boot_p2p_stubs::take_logs(),
            vec![(8, PCI_VENDOR_INTEL, PCI_DEV_INTEL_440BX_HOST)]
        );

        // Ada (L4) stays silent even when gb202_bar1_p2p=true
        assert!(!evaluate_boot_p2p_and_log(
            core::ptr::null_mut(),
            true,
            false,
            ArchFamily::Ada
        ));
        assert!(boot_p2p_stubs::take_logs().is_empty());
        boot_p2p_stubs::set_gb202_bar1_p2p(false);
    }
}
