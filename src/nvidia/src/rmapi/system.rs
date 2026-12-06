//! Control-node state outside the resource server: the GPUs this driver has bound, and the
//! escapes the original's open kernel interface layer answers itself
//! (`kernel-open/nvidia/nv.c` of the matching public source, which is the code the original
//! module is built from).
use crate::inventory::{CardInventory, InventoryCard};
use crate::rmapi::status;
use crate::gpu::ga100_platform::{
    Ga100P2pPolicyMode, HostBridgeP2pPolicy, IommuMode, P2pDecision, P2pTopologyInfo, PciId,
};
use crate::rmapi::client::{AttachedGpu, IdFlags, ProbedGpu, SystemView, INVALID_ID, MAX_GPUS};
use crate::rmapi::gpu::{GpuFacts, SystemProps};
use crate::rmapi::server::Caller;
use nv_rs_abi::CardInfo;

pub const EINVAL: i32 = -22;
pub const EBUSY: i32 = -16;
pub const ENOSPC: i32 = -28;
pub const ENOENT: i32 = -2;

const NO_SLOT: u8 = u8::MAX;

pub const ESC_CARD_INFO: u32 = 0xc8;
pub const ESC_STATUS_CODE: u32 = 0xd1;
pub const ESC_CHECK_VERSION_STR: u32 = 0xd2;
pub const ESC_ATTACH_GPUS_TO_FD: u32 = 0xd4;
pub const ESC_SYS_PARAMS: u32 = 0xd6;
pub const ESC_NUMA_INFO: u32 = 0xd7;
pub const ESC_WAIT_OPEN_COMPLETE: u32 = 0xda;

/// One GPU bound to this driver. `card` is what `NV_ESC_CARD_INFO` reports for it and
/// carries the GPU id of the probed table; `attached` is present while its device node is
/// open (see [`GpuTable::open`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpu {
    pub card: CardInfo,
    /// Second word of the probed-table entry (see `ProbedGpu::extra`).
    pub extra: u32,
    pub excluded: bool,
    pub attached: Option<AttachedGpu>,
    /// Probe-time identity for the information controls; `None` hides the GPU from them.
    pub facts: Option<GpuFacts>,
    /// Open files of the GPU's device node.
    pub opens: u32,
}

/// The driver's GPUs in probe order, which is the order of both the original's device list
/// (`nv_linux_devices`) and its probed table.
/// Per-GPU PCIe root-port / switch / ACS / IOMMU topology captured by `pci_adapter.c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuP2pTopo {
    pub host_vendor: u16,
    pub host_device: u16,
    pub host_subvendor: u16,
    pub root_vendor: u16,
    pub root_device: u16,
    pub switch_key: u32,
    pub root_valid: bool,
    pub acs_redirect: bool,
    pub non_root_acs_redirect: bool,
    pub iommu_mode: IommuMode,
    pub cpu_vendor: u8,
    pub cpu_family: u16,
    pub hypervisor_type: u8,
    pub hypervisor_present: bool,
}

impl GpuP2pTopo {
    pub const EMPTY: Self = Self {
        host_vendor: 0,
        host_device: 0,
        host_subvendor: 0,
        root_vendor: 0,
        root_device: 0,
        switch_key: 0,
        root_valid: false,
        acs_redirect: false,
        non_root_acs_redirect: false,
        iommu_mode: IommuMode::StrictTranslating,
        cpu_vendor: 0,
        cpu_family: 0,
        hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
        hypervisor_present: false,
    };
}

/// Static 1:1 BAR1 physical aperture and usable FB window for a GPU supporting direct BAR1 P2P.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bar1P2pState {
    pub bar1_phys: u64,
    pub bar1_bytes: u64,
    pub usable_fb_base: u64,
    pub usable_fb_bytes: u64,
}

pub struct GpuTable {
    gpus: [Option<Gpu>; MAX_GPUS],
    /// Slots of `gpus` in probe order, [`NO_SLOT`] after the last one. The entries
    /// themselves never move: copying them is lowered to memcpy calls, which the kernel
    /// build of this crate cannot link.
    order: [u8; MAX_GPUS],
    /// Per-slot PCIe P2P topology parallel to `gpus`, cleared on `add` / `remove`.
    p2p_topos: [Option<GpuP2pTopo>; MAX_GPUS],
    /// Per-slot Static 1:1 BAR1 aperture and usable FB range, cleared on `add` / `remove`.
    bar1_p2p: [Option<Bar1P2pState>; MAX_GPUS],
    /// Sticky per-GPU adapter status returned by `NV_ESC_STATUS_CODE` (`0xd1`):
    /// `INVALID_STATE` (`0x40`) on `add`, updated on open/runtime_start, never cleared
    /// on last close (`release`).
    adapter_status: [u32; MAX_GPUS],
    /// `NVreg_ImexChannelCount` where IMEX channels exist; 0 otherwise.
    pub imex_channels: u32,
    /// Configurable PCIe P2P override (`force_p2p`, default `0` = off; `0x11` opts into BAR1
    /// P2P, `0x211` also into Atomics).
    pub force_p2p: u32,
    /// GA100 host-bridge PCIe P2P admission policy (`ga100_p2p_policy`, default `Auto`).
    pub p2p_policy_mode: Ga100P2pPolicyMode,
    /// Explicit unsafe override for consumer Intel Raptor/Alder Lake blocklist (default `false`).
    pub force_unsafe_p2p: bool,
    /// `dyn_bar1_p2p` module param (default `true`).
    pub dyn_bar1_p2p: bool,
    /// Opt-in GA100 static 1:1 BAR1 PCIe P2P on bare-metal AMD EPYC (default `false`).
    pub ga100_bar1_p2p: bool,
    /// Opt-in GB202 static 1:1 BAR1 PCIe P2P on verified VMware/AMD or AMD EPYC (default `false`).
    pub gb202_bar1_p2p: bool,
    /// Opt-in POSIX FD VMM IPC (`0x3d05..0x3d0c`, default `false`).
    pub gsp_vmm_ipc: bool,
    pub props: SystemProps,
}

impl GpuTable {
    pub const fn new() -> Self {
        Self {
            gpus: [None; MAX_GPUS],
            order: [NO_SLOT; MAX_GPUS],
            p2p_topos: [None; MAX_GPUS],
            bar1_p2p: [None; MAX_GPUS],
            adapter_status: [status::INVALID_STATE.0; MAX_GPUS],
            imex_channels: 0,
            force_p2p: crate::rmapi::client::FORCE_P2P_DEFAULT,
            p2p_policy_mode: Ga100P2pPolicyMode::Auto,
            force_unsafe_p2p: false,
            dyn_bar1_p2p: true,
            ga100_bar1_p2p: false,
            gb202_bar1_p2p: false,
            gsp_vmm_ipc: false,
            props: SystemProps::new(),
        }
    }
    /// Appends a GPU; a GPU id may be present only once.
    pub fn add(&mut self, gpu: Gpu) -> Result<usize, i32> {
        if self
            .gpus
            .iter()
            .flatten()
            .any(|entry| entry.card.gpu_id == gpu.card.gpu_id)
        {
            return Err(EBUSY);
        }
        let slot = self.gpus.iter().position(Option::is_none).ok_or(ENOSPC)?;
        let position = self.len();
        self.gpus[slot] = Some(gpu);
        self.p2p_topos[slot] = None;
        self.bar1_p2p[slot] = None;
        self.adapter_status[slot] = status::INVALID_STATE.0;
        self.order[position] = slot as u8;
        Ok(position)
    }
    /// The GPU at `index` in probe order.
    fn nth(&self, index: usize) -> Option<&Gpu> {
        let slot = *self.order.get(index)?;
        self.gpus.get(usize::from(slot))?.as_ref()
    }
    /// Removes a GPU and closes the gap, keeping probe order.
    pub fn remove(&mut self, gpu_id: u32) -> Result<(), i32> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
            .ok_or(ENOENT)?;
        self.gpus[slot] = None;
        self.p2p_topos[slot] = None;
        self.bar1_p2p[slot] = None;
        self.adapter_status[slot] = status::INVALID_STATE.0;
        let position = self
            .order
            .iter()
            .position(|entry| usize::from(*entry) == slot)
            .ok_or(ENOENT)?;
        for index in position..MAX_GPUS - 1 {
            self.order[index] = core::hint::black_box(self.order[index + 1]);
        }
        self.order[MAX_GPUS - 1] = NO_SLOT;
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.gpus.iter().flatten().count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn set_attached(&mut self, gpu_id: u32, attached: Option<AttachedGpu>) -> Result<(), i32> {
        let gpu = self
            .gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .ok_or(ENOENT)?;
        gpu.attached = attached;
        Ok(())
    }
}

impl GpuTable {
    fn slot_by_minor(&self, minor: u32) -> Option<usize> {
        self.gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.minor_number == minor))
    }
    fn by_minor(&mut self, minor: u32) -> Option<&mut Gpu> {
        let slot = self.slot_by_minor(minor)?;
        self.gpus[slot].as_mut()
    }
    /// Records the sticky adapter status (`NV_ESC_STATUS_CODE`) for `minor`.
    pub fn set_adapter_status(&mut self, minor: u32, nv_status: u32) -> Result<(), i32> {
        let slot = self.slot_by_minor(minor).ok_or(ENOENT)?;
        self.adapter_status[slot] = nv_status;
        Ok(())
    }
    /// The lowest number below 32 for which `used` is false.
    fn lowest_free(&self, used: impl Fn(&AttachedGpu) -> u32) -> Option<u32> {
        (0..MAX_GPUS as u32).find(|candidate| {
            !self
                .gpus
                .iter()
                .flatten()
                .filter_map(|gpu| gpu.attached.as_ref())
                .any(|attached| used(attached) == *candidate)
        })
    }
    /// A file of the GPU's device node was opened. The first one attaches the GPU: it gets
    /// the lowest free GPU instance and device instance (`_nv031359rm`, `_nv031377rm`) and
    /// the identity the original's attach gives a single GPU that no state stage has
    /// touched (board id equal to the GPU id, no NUMA node, flag word 0).
    ///
    /// This is where this driver departs from the original, whose device-node open runs
    /// the whole adapter initialization and fails without it: here the GPU becomes visible
    /// to the attached-GPU controls and to the device classes with its engines absent.
    pub fn open(&mut self, minor: u32) -> Result<(), i32> {
        let free_instance = self.lowest_free(|attached| attached.gpu_instance);
        let free_device = self.lowest_free(|attached| attached.device_instance);
        let slot = self.slot_by_minor(minor).ok_or(ENOENT)?;
        let gpu = self.gpus[slot].as_mut().ok_or(ENOENT)?;
        if gpu.attached.is_none() {
            gpu.attached = Some(AttachedGpu {
                gpu_id: gpu.card.gpu_id,
                gpu_instance: free_instance.ok_or(ENOSPC)?,
                device_instance: free_device.ok_or(ENOSPC)?,
                subdevice_instance: 0,
                board_id: gpu.card.gpu_id,
                numa_id: INVALID_ID,
                sli_status: 0,
                flags: IdFlags::default(),
            });
        }
        gpu.opens += 1;
        self.adapter_status[slot] = status::OK.0;
        Ok(())
    }
    /// A file of the device node was released. Returns the GPU id when it was the last
    /// one: the GPU is detached and the caller frees the devices bound to it.
    pub fn release(&mut self, minor: u32) -> Option<u32> {
        let gpu = self.by_minor(minor)?;
        gpu.opens = gpu.opens.saturating_sub(1);
        if gpu.opens != 0 {
            return None;
        }
        gpu.attached = None;
        Some(gpu.card.gpu_id)
    }
    /// GPU id of the attached GPU with this device instance.
    pub fn attached_device(&self, instance: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .filter_map(|gpu| gpu.attached)
            .find(|attached| attached.device_instance == instance)
            .map(|attached| attached.gpu_id)
    }
    /// GPU id of the attached GPU with this GPU instance.
    pub fn attached_instance(&self, instance: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .filter_map(|gpu| gpu.attached)
            .find(|attached| attached.gpu_instance == instance)
            .map(|attached| attached.gpu_id)
    }
    /// Whether the calling process holds the GPU's device node open.
    pub fn accessible(&self, gpu_id: u32, caller: &Caller) -> bool {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .is_some_and(|gpu| {
                gpu.card.minor_number < 32 && caller.gpu_access >> gpu.card.minor_number & 1 != 0
            })
    }
    pub fn facts_mut(&mut self, gpu_id: u32) -> Option<&mut GpuFacts> {
        self.gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_mut())
    }
    /// [`Self::facts_mut`] for readers that hold the node shared.
    pub fn facts(&self, gpu_id: u32) -> Option<&GpuFacts> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_ref())
    }
    pub fn set_facts(&mut self, gpu_id: u32, facts: GpuFacts) -> Result<(), i32> {
        let gpu = self
            .gpus
            .iter_mut()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .ok_or(ENOENT)?;
        gpu.facts = Some(facts);
        Ok(())
    }
    /// GPU instance of an attached GPU.
    pub fn instance_of(&self, gpu_id: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.attached)
            .map(|attached| attached.gpu_instance)
    }
    pub fn gpu_id_of_minor(&self, minor: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.minor_number == minor)
            .map(|gpu| gpu.card.gpu_id)
    }
    pub fn minor_of(&self, gpu_id: u32) -> Option<u32> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.minor_number)
    }
    /// Finds the internal slot for PCI `(domain, bus, slot)`.
    fn slot_by_pci(&self, domain: u32, bus: u8, slot: u8) -> Option<usize> {
        self.gpus.iter().position(|entry| {
            entry.is_some_and(|gpu| {
                gpu.card.pci_info.domain == domain
                    && gpu.card.pci_info.bus == bus
                    && gpu.card.pci_info.slot == slot
            })
        })
    }
    /// Finds a GPU by PCI address `(domain, bus, slot)` (mirrors `nv_get_adapter_state`).
    pub fn find_by_pci(&self, domain: u32, bus: u8, slot: u8) -> Option<&Gpu> {
        let idx = self.slot_by_pci(domain, bus, slot)?;
        self.gpus[idx].as_ref()
    }
    /// Returns the sticky adapter status for PCI `(domain, bus, slot)`.
    pub fn adapter_status_by_pci(&self, domain: u32, bus: u8, slot: u8) -> Option<u32> {
        let idx = self.slot_by_pci(domain, bus, slot)?;
        Some(self.adapter_status[idx])
    }
    /// Finds a GPU matching PCI `(domain, bus, slot)`, returning its `gpu_id`.
    pub fn find_bdf(&self, domain: u32, bus: u8, slot: u8) -> Option<u32> {
        self.find_by_pci(domain, bus, slot).map(|gpu| gpu.card.gpu_id)
    }
    /// Finds a GPU by its 16-byte UUID, returning `(minor_number, gpu_id)`.
    pub fn find_by_uuid(&self, uuid: &[u8; 16]) -> Option<(u32, u32)> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.facts.as_ref().is_some_and(|f| &f.uuid == uuid))
            .map(|gpu| (gpu.card.minor_number, gpu.card.gpu_id))
    }
    /// PCI BAR0 physical base address of a GPU, if present and non-zero.
    pub fn bar0_phys(&self, gpu_id: u32) -> Option<u64> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.reg_address)
            .filter(|&addr| addr != 0)
    }
    /// PCI BAR1 physical base address of a GPU, if present and non-zero.
    pub fn bar1_phys(&self, gpu_id: u32) -> Option<u64> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| gpu.card.fb_address)
            .filter(|&addr| addr != 0)
    }
    /// Configures the host-bridge PCIe P2P admission policy from module parameters.
    pub fn set_p2p_policy(
        &mut self,
        mode: Ga100P2pPolicyMode,
        force_unsafe: bool,
        dyn_bar1_p2p: bool,
    ) {
        self.p2p_policy_mode = mode;
        self.force_unsafe_p2p = force_unsafe;
        self.dyn_bar1_p2p = dyn_bar1_p2p;
    }

    /// Enables or disables opt-in GA100 static BAR1 PCIe P2P (`ga100_bar1_p2p`).
    pub fn set_ga100_bar1_p2p(&mut self, enabled: bool) {
        self.ga100_bar1_p2p = enabled;
    }

    /// Enables or disables opt-in GB202 static BAR1 PCIe P2P (`gb202_bar1_p2p`).
    pub fn set_gb202_bar1_p2p(&mut self, enabled: bool) {
        self.gb202_bar1_p2p = enabled;
    }

    /// True when opt-in static BAR1 P2P is enabled for `gpu_id`'s chip family.
    pub fn static_bar1_p2p_enabled_for_gpu(&self, gpu_id: u32) -> bool {
        use crate::gpu::chip_arch::ArchFamily;
        match self.gpu_arch_family(gpu_id) {
            Some(ArchFamily::Ampere) => self.ga100_bar1_p2p,
            Some(ArchFamily::Blackwell2) => self.gb202_bar1_p2p,
            _ => false,
        }
    }

    /// Enables or disables opt-in POSIX FD VMM IPC (`gsp_vmm_ipc`).
    pub fn set_gsp_vmm_ipc(&mut self, enabled: bool) {
        self.gsp_vmm_ipc = enabled;
    }

    /// Records the active Static 1:1 BAR1 aperture and usable FB window for `gpu_id`, or clears
    /// it when `bar1_phys == 0 || bar1_bytes == 0 || usable_fb_end <= usable_fb_base`.
    pub fn set_gpu_bar1_p2p_range(
        &mut self,
        gpu_id: u32,
        bar1_phys: u64,
        bar1_bytes: u64,
        usable_fb_base: u64,
        usable_fb_end: u64,
    ) {
        let Some(slot) = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))
        else {
            return;
        };
        if bar1_phys == 0
            || bar1_bytes == 0
            || usable_fb_end <= usable_fb_base
            || usable_fb_base >= bar1_bytes
            || (bar1_phys & 0xfff) != 0
            || (bar1_bytes & 0xfff) != 0
            || (usable_fb_base & 0xfff) != 0
            || (usable_fb_end & 0xfff) != 0
            || bar1_phys.checked_add(bar1_bytes).is_none()
        {
            self.bar1_p2p[slot] = None;
            return;
        }
        let clamped_end = usable_fb_end.min(bar1_bytes);
        if clamped_end <= usable_fb_base {
            self.bar1_p2p[slot] = None;
            return;
        }
        self.bar1_p2p[slot] = Some(Bar1P2pState {
            bar1_phys,
            bar1_bytes,
            usable_fb_base,
            usable_fb_bytes: clamped_end,
        });
    }

    /// Returns `(bar1_phys, usable_fb_base, bar1_reachable_fb_end)` for `gpu_id` when Static 1:1
    /// BAR1 P2P is active (`usable_fb_base < bar1_reachable_fb_end <= bar1_bytes`).
    pub fn bar1_p2p_window(&self, gpu_id: u32) -> Option<(u64, u64, u64)> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))?;
        let st = self.bar1_p2p[slot]?;
        let end = st.usable_fb_bytes.min(st.bar1_bytes);
        if st.bar1_phys == 0 || end <= st.usable_fb_base {
            return None;
        }
        Some((st.bar1_phys, st.usable_fb_base, end))
    }

    /// Architectural family of `gpu_id` from its `PMC_BOOT_42`/`PMC_BOOT_0` facts, if known.
    pub fn gpu_arch_family(&self, gpu_id: u32) -> Option<crate::gpu::chip_arch::ArchFamily> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_ref())
            .and_then(|facts| {
                crate::gpu::chip_arch::ArchFamily::from_boot42_arch(facts.arch()[0] >> 4)
            })
    }

    /// True when `ga100_bar1_p2p=1` and both GPUs are distinct Ampere chips with active static
    /// 1:1 BAR1 windows.
    pub fn ga100_static_bar1_pair_eligible(&self, gpu_a: u32, gpu_b: u32) -> bool {
        use crate::gpu::chip_arch::ArchFamily;
        self.ga100_bar1_p2p
            && gpu_a != gpu_b
            && self.gpu_arch_family(gpu_a) == Some(ArchFamily::Ampere)
            && self.gpu_arch_family(gpu_b) == Some(ArchFamily::Ampere)
            && self.bar1_p2p_window(gpu_a).is_some()
            && self.bar1_p2p_window(gpu_b).is_some()
    }

    /// True when `gb202_bar1_p2p=1` and both GPUs are distinct Blackwell2 chips with active
    /// static 1:1 BAR1 windows (rejects heterogeneous pairs such as L4 Ada <-> GB202).
    pub fn gb202_static_bar1_pair_eligible(&self, gpu_a: u32, gpu_b: u32) -> bool {
        use crate::gpu::chip_arch::ArchFamily;
        self.gb202_bar1_p2p
            && gpu_a != gpu_b
            && self.gpu_arch_family(gpu_a) == Some(ArchFamily::Blackwell2)
            && self.gpu_arch_family(gpu_b) == Some(ArchFamily::Blackwell2)
            && self.bar1_p2p_window(gpu_a).is_some()
            && self.bar1_p2p_window(gpu_b).is_some()
    }

    /// Records PCIe root-port / switch / ACS / IOMMU topology for the GPU at `minor`.
    pub fn set_gpu_p2p_topo(&mut self, minor: u32, topo: GpuP2pTopo) -> Result<(), i32> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.minor_number == minor))
            .ok_or(ENOENT)?;
        self.p2p_topos[slot] = Some(topo);
        Ok(())
    }

    /// Returns the recorded PCIe P2P topology for `gpu_id`, if present.
    pub fn gpu_p2p_topo(&self, gpu_id: u32) -> Option<GpuP2pTopo> {
        let slot = self
            .gpus
            .iter()
            .position(|entry| entry.is_some_and(|gpu| gpu.card.gpu_id == gpu_id))?;
        self.p2p_topos[slot]
    }

    /// Whether `gpu_id` is a chip with a reviewed direct peer path
    /// (`ArchFamily::has_reviewed_p2p_path`, from its `PMC_BOOT_42`/`PMC_BOOT_0` facts). A
    /// GPU without facts, or one whose architecture is unknown, has none.
    pub fn p2p_path_reviewed(&self, gpu_id: u32) -> bool {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .and_then(|gpu| gpu.facts.as_ref())
            .and_then(|facts| crate::gpu::chip_arch::ArchFamily::from_boot42_arch(facts.arch()[0] >> 4))
            .is_some_and(|family| family.has_reviewed_p2p_path())
    }

    /// Whether a direct peer path may be set up between `gpu_a` and `gpu_b`: two distinct chips
    /// with a reviewed peer path ([`Self::p2p_path_reviewed`]) that an active NVLink link joins
    /// (`SystemView::nvlink_link_mask`, from the facts) or whose PCIe P2P decision
    /// ([`Self::p2p_decision_pair`]) admits them. `NV50_P2P` asks this before it programs the
    /// mailbox, as the kernel's peer paths ask `rmapi_node::p2p_pair_admitted`, so a PCIe-only
    /// pair stays opt-in (`force_p2p`) on every path.
    /// Returns true when `gpu_id` is paired with at least one other attached GPU admitted
    /// for opt-in GA100 static BAR1 P2P (`F7`: never promote placement on non-admitted GPUs).
    pub fn has_admitted_static_bar1_peer(&self, gpu_id: u32) -> bool {
        if !self.ga100_bar1_p2p || gpu_id == 0 {
            return false;
        }
        let mut i = 0usize;
        while i < self.gpus.len() {
            if let Some(other) = self.gpus[i] {
                let other_id = other.card.gpu_id;
                if other_id != 0
                    && other_id != gpu_id
                    && self.ga100_static_bar1_pair_eligible(gpu_id, other_id)
                    && self.p2p_decision_pair(gpu_id, other_id).is_static_bar1_p2p()
                {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    pub fn p2p_pair_admitted(&self, gpu_a: u32, gpu_b: u32) -> bool {
        if gpu_a == gpu_b {
            return false;
        }
        if self.p2p_path_reviewed(gpu_a) && self.p2p_path_reviewed(gpu_b) {
            return SystemView::nvlink_link_mask(self, gpu_a, gpu_b) != 0
                || self.p2p_decision_pair(gpu_a, gpu_b).is_allowed();
        }
        (self.ga100_static_bar1_pair_eligible(gpu_a, gpu_b)
            || self.gb202_static_bar1_pair_eligible(gpu_a, gpu_b))
            && self.p2p_decision_pair(gpu_a, gpu_b).is_static_bar1_p2p()
    }

    /// Evaluates `HostBridgeP2pPolicy` for GPU pair `(gpu_a, gpu_b)`. A pair with a chip that
    /// has no reviewed direct peer path ([`Self::p2p_path_reviewed`]) is denied first unless both
    /// GPUs form an opt-in GA100 or GB202 static BAR1 pair.
    pub fn p2p_decision_pair(&self, gpu_a: u32, gpu_b: u32) -> P2pDecision {
        use crate::gpu::ga100_platform::{CPU_VENDOR_UNKNOWN, HV_TYPE_UNKNOWN, P2pDenyReason};
        let reviewed = self.p2p_path_reviewed(gpu_a) && self.p2p_path_reviewed(gpu_b);
        let ga100_static = !reviewed && self.ga100_static_bar1_pair_eligible(gpu_a, gpu_b);
        let gb202_static =
            !reviewed && !ga100_static && self.gb202_static_bar1_pair_eligible(gpu_a, gpu_b);
        if !reviewed && !ga100_static && !gb202_static {
            return P2pDecision::Deny {
                reason: P2pDenyReason::NoReviewedP2pPath,
            };
        }
        let policy = HostBridgeP2pPolicy::new(
            self.p2p_policy_mode,
            self.force_p2p,
            self.dyn_bar1_p2p,
            self.force_unsafe_p2p,
        )
        .with_ga100_bar1_p2p(ga100_static)
        .with_gb202_bar1_p2p(gb202_static);
        let topo_a = self.gpu_p2p_topo(gpu_a);
        let topo_b = self.gpu_p2p_topo(gpu_b);
        let host_bridge = match (topo_a, topo_b) {
            (Some(a), _) if a.host_vendor != 0 => PciId::new(a.host_vendor, a.host_device),
            (_, Some(b)) if b.host_vendor != 0 => PciId::new(b.host_vendor, b.host_device),
            _ => PciId::new(
                self.props.chipset.bridge_vendor,
                self.props.chipset.bridge_device,
            ),
        };
        let gpu_a_root_port = topo_a
            .filter(|t| t.root_valid)
            .map(|t| PciId::new(t.root_vendor, t.root_device));
        let gpu_b_root_port = topo_b
            .filter(|t| t.root_valid)
            .map(|t| PciId::new(t.root_vendor, t.root_device));
        let common_pcie_switch = matches!(
            (topo_a, topo_b),
            (Some(a), Some(b)) if a.switch_key != 0 && a.switch_key == b.switch_key
        );
        let acs_redirect_enabled = topo_a.is_some_and(|t| t.acs_redirect)
            || topo_b.is_some_and(|t| t.acs_redirect);
        let non_root_acs_redirect = topo_a.is_some_and(|t| t.non_root_acs_redirect)
            || topo_b.is_some_and(|t| t.non_root_acs_redirect);
        let hypervisor_type = match (topo_a.map(|t| t.hypervisor_type), topo_b.map(|t| t.hypervisor_type)) {
            (Some(h), _) if h != HV_TYPE_UNKNOWN => h,
            (_, Some(h)) if h != HV_TYPE_UNKNOWN => h,
            (Some(h), _) | (_, Some(h)) => h,
            (None, None) => HV_TYPE_UNKNOWN,
        };
        let hypervisor_present = topo_a.is_some_and(|t| t.hypervisor_present)
            || topo_b.is_some_and(|t| t.hypervisor_present);
        let iommu_mode = match (topo_a.map(|t| t.iommu_mode), topo_b.map(|t| t.iommu_mode)) {
            (Some(IommuMode::StrictTranslating), _) | (_, Some(IommuMode::StrictTranslating)) => {
                IommuMode::StrictTranslating
            }
            (Some(IommuMode::Passthrough), _) | (_, Some(IommuMode::Passthrough)) => {
                IommuMode::Passthrough
            }
            (Some(IommuMode::Disabled), _) | (_, Some(IommuMode::Disabled)) => IommuMode::Disabled,
            (None, None) => {
                if ga100_static || gb202_static {
                    IommuMode::StrictTranslating
                } else {
                    IommuMode::Passthrough
                }
            }
        };
        let host_subvendor = match (topo_a, topo_b) {
            (Some(a), _) if a.host_subvendor != 0 => a.host_subvendor,
            (_, Some(b)) if b.host_subvendor != 0 => b.host_subvendor,
            _ => 0,
        };
        let cpu_vendor = match (topo_a, topo_b) {
            (Some(a), _) if a.cpu_vendor != CPU_VENDOR_UNKNOWN => a.cpu_vendor,
            (_, Some(b)) if b.cpu_vendor != CPU_VENDOR_UNKNOWN => b.cpu_vendor,
            _ => CPU_VENDOR_UNKNOWN,
        };
        let cpu_family = match (topo_a, topo_b) {
            (Some(a), _) if a.cpu_family != 0 => a.cpu_family,
            (_, Some(b)) if b.cpu_family != 0 => b.cpu_family,
            _ => 0,
        };
        if ga100_static && (gpu_a_root_port.is_none() || gpu_b_root_port.is_none()) {
            return P2pDecision::Deny {
                reason: if acs_redirect_enabled {
                    P2pDenyReason::AcsRedirectEnabled
                } else {
                    P2pDenyReason::UnverifiedHostBridge { host_bridge }
                },
            };
        }
        let topo = P2pTopologyInfo {
            host_bridge,
            host_subvendor,
            gpu_a_root_port,
            gpu_b_root_port,
            common_pcie_switch,
            acs_redirect_enabled,
            non_root_acs_redirect,
            iommu_mode,
            cpu_vendor,
            cpu_family,
            hypervisor_type,
            hypervisor_present,
            static_bar1_ready: ga100_static || gb202_static,
        };
        policy.evaluate(&topo)
    }
}

impl Default for GpuTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemView for GpuTable {
    fn probed(&self, index: usize) -> Option<ProbedGpu> {
        self.nth(index).map(|gpu| ProbedGpu {
            gpu_id: gpu.card.gpu_id,
            extra: gpu.extra,
            excluded: gpu.excluded,
        })
    }
    fn attached(&self, index: usize) -> Option<AttachedGpu> {
        // The index-th attached GPU in ascending GPU-instance order.
        let mut floor: Option<u32> = None;
        let mut found = None;
        for _ in 0..=index {
            found = self
                .gpus
                .iter()
                .flatten()
                .filter_map(|gpu| gpu.attached)
                .filter(|gpu| floor.is_none_or(|floor| gpu.gpu_instance > floor))
                .min_by_key(|gpu| gpu.gpu_instance);
            floor = Some(found?.gpu_instance);
        }
        found
    }
    fn imex_channel_count(&self) -> u32 {
        self.imex_channels
    }
    fn memop(&self) -> bool {
        self.props.memop
    }
    fn force_p2p(&self) -> u32 {
        self.force_p2p
    }
    fn p2p_decision(&self, gpu_a: u32, gpu_b: u32) -> P2pDecision {
        self.p2p_decision_pair(gpu_a, gpu_b)
    }
    fn nvlink_link_mask(&self, local_gpu: u32, remote_gpu: u32) -> u8 {
        let Some(gpu) = self
            .gpus
            .iter()
            .flatten()
            .find(|g| g.card.gpu_id == local_gpu)
        else {
            return 0;
        };
        let Some(facts) = gpu.facts.as_ref() else {
            return 0;
        };
        let mut mask = 0u8;
        for (idx, link) in facts.nvlink_links.iter().enumerate() {
            if link.active && link.remote_gpu_id == remote_gpu {
                mask |= 1u8 << idx;
            }
        }
        mask
    }
    fn fabric(&self) -> [bool; 3] {
        self.props.fabric
    }
    fn pci_info(&self, gpu_id: u32) -> Option<(u32, u16, u16)> {
        self.gpus
            .iter()
            .flatten()
            .find(|gpu| gpu.card.gpu_id == gpu_id)
            .map(|gpu| {
                (
                    gpu.card.pci_info.domain,
                    u16::from(gpu.card.pci_info.bus),
                    u16::from(gpu.card.pci_info.slot),
                )
            })
    }
}

impl CardInventory for GpuTable {
    fn registered_count(&self) -> usize {
        self.len()
    }
    fn card(&self, index: usize) -> Option<InventoryCard> {
        self.nth(index).map(|gpu| InventoryCard {
            excluded: gpu.excluded,
            info: gpu.card,
        })
    }
}

/// `NV_ESC_SYS_PARAMS` (nv.c): 8 bytes; the first caller's memory block size is kept and a
/// later different value is refused with EBUSY. The block is returned unchanged.
pub fn sys_params(latched: &mut u64, bytes: &[u8]) -> i32 {
    let Ok(raw) = <[u8; 8]>::try_from(bytes) else {
        return EINVAL;
    };
    let size = u64::from_le_bytes(raw);
    if *latched == 0 {
        *latched = size;
        0
    } else if *latched == size {
        0
    } else {
        EBUSY
    }
}

/// `NV_ESC_STATUS_CODE` (`0xd1`): 12 bytes (`domain@0`, `bus@4`, `slot@5`, `status@8`).
/// Control-node only: a PCI-address miss returns `EINVAL` with the block untouched;
/// a hit writes the sticky per-GPU adapter status (`NV_ERR_INVALID_STATE` until first
/// open, init status after open, never cleared on last close).
pub fn status_code(bytes: &mut [u8], gpus: &GpuTable) -> i32 {
    if bytes.len() != 12 {
        return EINVAL;
    }
    let domain = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let bus = bytes[4];
    let slot = bytes[5];
    let Some(st) = gpus.adapter_status_by_pci(domain, bus, slot) else {
        return EINVAL;
    };
    bytes[8..12].copy_from_slice(&st.to_le_bytes());
    0
}

/// `NV_ESC_WAIT_OPEN_COMPLETE` (`0xda`, `nv.c:2448`): 8 bytes (`rc: i32`, `adapterStatus: u32`).
/// Allowed on both control and device nodes; open is synchronous here, so both fields are 0.
pub fn wait_open_complete(bytes: &mut [u8]) -> i32 {
    if bytes.len() != 8 {
        return EINVAL;
    }
    bytes[0..4].copy_from_slice(&0i32.to_le_bytes());
    bytes[4..8].copy_from_slice(&0u32.to_le_bytes());
    0
}

/// `NV_ESC_NUMA_INFO` (`0xd7`, `nv.c:2626` -> `rm_get_gpu_numa_info`): 560 bytes (`0x230`),
/// device node only. On non-ATS x86_64 GV100: `nid = -1`, `status = 0` (DISABLED),
/// `memblock_size` from `ESC_SYS_PARAMS`, `numa_mem_addr = 0`, `numa_mem_size = 0`,
/// `use_auto_online = 0`, `offline_addresses.numEntries = 0`.
pub fn numa_info(memblock_size: u64, bytes: &mut [u8]) -> i32 {
    if bytes.len() != 0x230 {
        return EINVAL;
    }
    let num_entries = u32::from_le_bytes(bytes[0x228..0x22c].try_into().unwrap());
    if num_entries > 64 {
        return EBUSY;
    }
    bytes[0x00..0x04].copy_from_slice(&(-1i32).to_le_bytes());
    bytes[0x04..0x08].copy_from_slice(&0i32.to_le_bytes());
    bytes[0x08..0x10].copy_from_slice(&memblock_size.to_le_bytes());
    bytes[0x10..0x18].copy_from_slice(&0u64.to_le_bytes());
    bytes[0x18..0x20].copy_from_slice(&0u64.to_le_bytes());
    bytes[0x20] = 0;
    bytes[0x228..0x22c].copy_from_slice(&0u32.to_le_bytes());
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_abi::PciInfo;
    pub fn card(bus: u8, minor: u32) -> CardInfo {
        CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: u32::from(bus) << 8,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x8_0000_0000,
            minor_number: minor,
            dev_name: [0; 10],
        }
    }
    #[test]
    fn table_keeps_probe_order() {
        let mut table = GpuTable::new();
        for (index, bus) in [0xb3u8, 0x1a, 0x3d].into_iter().enumerate() {
            let gpu = Gpu {
                card: card(bus, index as u32),
                extra: 0,
                excluded: false,
                attached: None,
                facts: None,
                opens: 0,
            };
            assert_eq!(table.add(gpu), Ok(index));
            assert_eq!(table.add(gpu), Err(EBUSY));
        }
        assert_eq!(table.probed(1).unwrap().gpu_id, 0x1a00);
        assert_eq!(table.remove(0x1a00), Ok(()));
        assert_eq!(table.remove(0x1a00), Err(ENOENT));
        assert_eq!(table.probed(1).unwrap().gpu_id, 0x3d00);
        assert!(table.probed(2).is_none());
        assert!(table.attached(0).is_none());
        let mut bytes = [0xa5u8; 144];
        assert_eq!(crate::inventory::card_info(&mut bytes, &table), 0);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[8], 0xb3);
        assert_eq!(bytes[72 + 8], 0x3d);
    }
    #[test]
    fn memory_block_size_is_latched() {
        let mut latched = 0;
        assert_eq!(sys_params(&mut latched, &0x8000_0000u64.to_le_bytes()), 0);
        assert_eq!(sys_params(&mut latched, &0x8000_0000u64.to_le_bytes()), 0);
        assert_eq!(
            sys_params(&mut latched, &0x4000_0000u64.to_le_bytes()),
            EBUSY
        );
        assert_eq!(sys_params(&mut latched, &[0; 4]), EINVAL);
    }

    #[test]
    fn status_code_escape_reports_registered_bdf_and_rejects_unknown() {
        let mut table = GpuTable::new();
        let gpu = Gpu {
            card: card(2, 0),
            extra: 0,
            excluded: false,
            attached: None,
            facts: None,
            opens: 0,
        };
        assert_eq!(table.add(gpu), Ok(0));
        let mut buf = [0u8; 12];
        buf[0..4].copy_from_slice(&0u32.to_le_bytes());
        buf[4] = 2;
        buf[5] = 0;
        buf[8..12].copy_from_slice(&0xdddd_ddddu32.to_le_bytes());
        // Unopened GPU reports NV_ERR_INVALID_STATE.
        assert_eq!(status_code(&mut buf, &table), 0);
        assert_eq!(
            u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            status::INVALID_STATE.0
        );

        // Unknown PCI address returns EINVAL with block untouched.
        let mut bad = [0u8; 12];
        bad[4] = 9;
        bad[8..12].copy_from_slice(&0xdddd_ddddu32.to_le_bytes());
        assert_eq!(status_code(&mut bad, &table), EINVAL);
        assert_eq!(
            u32::from_le_bytes(bad[8..12].try_into().unwrap()),
            0xdddd_dddd
        );

        // Failed runtime_start records sticky init failure.
        table.set_adapter_status(0, 0x59).unwrap();
        assert_eq!(status_code(&mut buf, &table), 0);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), 0x59);

        // Opened GPU reports NV_OK and stays NV_OK after last close (sticky).
        table.open(0).unwrap();
        assert_eq!(status_code(&mut buf, &table), 0);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), status::OK.0);
        assert!(table.release(0).is_some());
        assert_eq!(status_code(&mut buf, &table), 0);
        assert_eq!(u32::from_le_bytes(buf[8..12].try_into().unwrap()), status::OK.0);

        assert_eq!(status_code(&mut [0u8; 8], &table), EINVAL);
    }

    /// A pair with a chip that has no reviewed direct peer path
    /// (GB202, GA100, or a GV100 paired with either) is denied whatever the P2P module
    /// parameters, on a topology every policy mode admits (a common switch, ACS off, AMD EPYC):
    /// every force_p2p opt-in, Atomics and the unsafe-override bit, every policy mode, and
    /// ga100_force_unsafe_p2p. The caps report no PCIe P2P and no bus peer ID. A GV100 pair is
    /// admitted under each of them (the positive control).
    #[test]
    fn pairs_without_a_reviewed_p2p_path_are_denied_whatever_the_p2p_params() {
        use crate::gpu::ga100_platform::{
            Ga100P2pPolicyMode, IommuMode, P2pDecision, P2pDenyReason, FORCE_P2P_ATOMICS_BIT,
            FORCE_P2P_BAR1_RW, FORCE_P2P_UNSAFE_OVERRIDE_BIT, PCI_DEV_AMD_GENOA_HOST,
            PCI_DEV_AMD_GENOA_ROOT_PORT, PCI_VENDOR_AMD,
        };
        use crate::rmapi::client::{p2p_caps_matrix, p2p_get_caps_v2, INVALID_ID};
        use nv_rs_abi::{CardInfo, PciInfo};

        // (PMC_BOOT_0, PMC_BOOT_42, PCI device id) as the probe records them.
        const GV100: (u32, u32, u16) = (0x1400_00a1, 0, 0x1db5);
        const GA100: (u32, u32, u16) = (0x1700_00a1, 0x1700_00a1, 0x20b0);
        const GB202: (u32, u32, u16) = (0, 0x1b2a_1000, 0x2bb1);
        let make_gpu = |minor: u32, (boot0, boot42, device_id): (u32, u32, u16)| Gpu {
            card: CardInfo {
                valid: 1,
                pci_info: PciInfo {
                    domain: 0,
                    bus: minor as u8 + 1,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id,
                },
                gpu_id: (minor + 1) << 8,
                interrupt_line: 0,
                reg_address: 0,
                reg_size: 0,
                fb_address: 0,
                fb_size: 0,
                minor_number: minor,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(
                GpuFacts::new(boot0, (u32::from(device_id) << 16) | 0x10de, 0, 0xa1)
                    .with_boot42(boot42),
            ),
            opens: 0,
        };
        let pairs = [
            (GV100, GV100, true),
            (GB202, GB202, false),
            (GA100, GA100, false),
            (GV100, GB202, false),
            (GB202, GV100, false),
            (GV100, GA100, false),
        ];
        for (chip_a, chip_b, reviewed) in pairs {
            let mut tbl = GpuTable::new();
            tbl.add(make_gpu(0, chip_a)).unwrap();
            tbl.add(make_gpu(1, chip_b)).unwrap();
            tbl.open(0).unwrap();
            tbl.open(1).unwrap();
            assert_eq!(tbl.p2p_path_reviewed(0x0100), chip_a == GV100);
            assert_eq!(tbl.p2p_path_reviewed(0x0200), chip_b == GV100);
            for minor in 0..2u32 {
                tbl.set_gpu_p2p_topo(
                    minor,
                    GpuP2pTopo {
                        host_vendor: PCI_VENDOR_AMD,
                        host_device: PCI_DEV_AMD_GENOA_HOST,
                        root_vendor: PCI_VENDOR_AMD,
                        root_device: PCI_DEV_AMD_GENOA_ROOT_PORT,
                        switch_key: 0x5a5a,
                        root_valid: true,
                        acs_redirect: false,
                non_root_acs_redirect: false,
                        iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                        hypervisor_present: false,
                        ..GpuP2pTopo::EMPTY
                    },
                )
                .unwrap();
            }
            for force_p2p in [
                FORCE_P2P_BAR1_RW,
                FORCE_P2P_BAR1_RW | FORCE_P2P_ATOMICS_BIT,
                FORCE_P2P_BAR1_RW | FORCE_P2P_ATOMICS_BIT | FORCE_P2P_UNSAFE_OVERRIDE_BIT,
            ] {
                for mode in [
                    Ga100P2pPolicyMode::Auto,
                    Ga100P2pPolicyMode::AllowAmdEpyc,
                    Ga100P2pPolicyMode::UnsafeForceAll,
                ] {
                    for force_unsafe in [false, true] {
                        tbl.force_p2p = force_p2p;
                        tbl.set_p2p_policy(mode, force_unsafe, true);
                        let dec = tbl.p2p_decision_pair(0x0100, 0x0200);
                        let mut ext = [0u8; 8348];
                        ext[0..4].copy_from_slice(&0x0100u32.to_le_bytes());
                        ext[4..8].copy_from_slice(&0x0200u32.to_le_bytes());
                        ext[0x80..0x84].copy_from_slice(&2u32.to_le_bytes());
                        assert_eq!(p2p_get_caps_v2(&tbl, &mut ext), crate::rmapi::status::OK);
                        let caps = u32::from_le_bytes(ext[0x84..0x88].try_into().unwrap());
                        let peer = u32::from_le_bytes(ext[0x9c + 4..0x9c + 8].try_into().unwrap());
                        let mut mat = [0u8; 1352];
                        mat[0..4].copy_from_slice(&2u32.to_le_bytes());
                        mat[8..12].copy_from_slice(&0x0100u32.to_le_bytes());
                        mat[12..16].copy_from_slice(&0x0200u32.to_le_bytes());
                        assert_eq!(p2p_caps_matrix(&tbl, &mut mat), crate::rmapi::status::OK);
                        let cross = u32::from_le_bytes(mat[76..80].try_into().unwrap());
                        let what = (chip_a, chip_b, force_p2p, mode, force_unsafe);
                        if reviewed {
                            assert!(dec.is_allowed(), "{what:x?}: {dec:?}");
                            assert_ne!(caps, 0, "{what:x?}");
                            assert_eq!(peer, 0, "{what:x?}");
                            assert_ne!(cross, 0, "{what:x?}");
                        } else {
                            assert_eq!(
                                dec,
                                P2pDecision::Deny {
                                    reason: P2pDenyReason::NoReviewedP2pPath
                                },
                                "{what:x?}"
                            );
                            assert_eq!((caps, peer, cross), (0, INVALID_ID, 0), "{what:x?}");
                        }
                    }
                }
            }
        }
    }

    /// Item 2b fails closed: a GPU without probe facts, or whose PMC_BOOT_42 names an
    /// architecture this driver does not know (0x1f), has no reviewed peer path, so a pair with
    /// it is denied with NoReviewedP2pPath and not admitted (`p2p_pair_admitted`) whatever the
    /// P2P parameters, even with an active NVLink link in its facts. A GV100 pair is admitted
    /// when NVLink joins it (at any force_p2p) or when the PCIe decision admits it (force_p2p
    /// opted in), and not otherwise: PCIe-only P2P stays opt-in on every path.
    #[test]
    fn unknown_chips_have_no_peer_path_and_pcie_only_pairs_need_the_opt_in() {
        use crate::gpu::ga100_platform::{
            Ga100P2pPolicyMode, IommuMode, P2pDecision, P2pDenyReason, FORCE_P2P_ATOMICS_BIT,
            FORCE_P2P_BAR1_RW, FORCE_P2P_DISABLED, FORCE_P2P_UNSAFE_OVERRIDE_BIT,
            PCI_DEV_AMD_GENOA_HOST, PCI_DEV_AMD_GENOA_ROOT_PORT, PCI_VENDOR_AMD,
        };
        use crate::gpu::nvlink::NvlinkLiveLinkInfo;
        let gv100 = || GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0xa1);
        let unknown_arch = || GpuFacts::new(0, 0x1db5_10de, 0, 0xa1).with_boot42(0x1f00_a000);
        let linked = |mut f: GpuFacts, peer: u32| {
            f.nvlink_links[0] = NvlinkLiveLinkInfo {
                active: true,
                remote_gpu_id: peer,
                remote_link: 0,
            };
            f.active_nvlink_mask = 1;
            f
        };
        let table = |facts_a: Option<GpuFacts>, facts_b: Option<GpuFacts>| {
            let mut tbl = GpuTable::new();
            for (minor, facts) in [(0u32, facts_a), (1, facts_b)] {
                tbl.add(Gpu {
                    card: card(minor as u8 + 1, minor),
                    extra: 0,
                    excluded: false,
                    attached: None,
                    facts,
                    opens: 0,
                })
                .unwrap();
                tbl.set_gpu_p2p_topo(
                    minor,
                    GpuP2pTopo {
                        host_vendor: PCI_VENDOR_AMD,
                        host_device: PCI_DEV_AMD_GENOA_HOST,
                        root_vendor: PCI_VENDOR_AMD,
                        root_device: PCI_DEV_AMD_GENOA_ROOT_PORT,
                        switch_key: 0x5a5a,
                        root_valid: true,
                        acs_redirect: false,
                non_root_acs_redirect: false,
                        iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                        hypervisor_present: false,
                        ..GpuP2pTopo::EMPTY
                    },
                )
                .unwrap();
            }
            tbl
        };
        let (a, b) = (0x0100u32, 0x0200u32);
        let no_path = P2pDecision::Deny {
            reason: P2pDenyReason::NoReviewedP2pPath,
        };
        // No facts, or an unknown architecture, on either side: no path, whatever is forced.
        let unreviewed = [
            ("no facts", Some(linked(gv100(), b)), None),
            ("no facts", None, Some(linked(gv100(), a))),
            ("unknown arch", Some(linked(gv100(), b)), Some(linked(unknown_arch(), a))),
            ("unknown arch", Some(linked(unknown_arch(), b)), Some(linked(gv100(), a))),
        ];
        for (what, facts_a, facts_b) in unreviewed {
            let mut tbl = table(facts_a, facts_b);
            assert_eq!(
                (tbl.p2p_path_reviewed(a), tbl.p2p_path_reviewed(b)),
                (facts_a.is_some_and(|f| f.is_gv100()), facts_b.is_some_and(|f| f.is_gv100())),
                "{what}"
            );
            tbl.force_p2p = FORCE_P2P_BAR1_RW | FORCE_P2P_ATOMICS_BIT | FORCE_P2P_UNSAFE_OVERRIDE_BIT;
            tbl.set_p2p_policy(Ga100P2pPolicyMode::UnsafeForceAll, true, true);
            assert_eq!(tbl.p2p_decision_pair(a, b), no_path, "{what}");
            assert_eq!(tbl.p2p_decision_pair(b, a), no_path, "{what}");
            assert!(!tbl.p2p_pair_admitted(a, b), "{what}");
            assert!(!tbl.p2p_pair_admitted(b, a), "{what}");
        }
        // A GV100 pair: NVLink admits it at any force_p2p; PCIe alone only once opted in.
        for force_p2p in [FORCE_P2P_DISABLED, FORCE_P2P_BAR1_RW] {
            let mut tbl = table(Some(linked(gv100(), b)), Some(linked(gv100(), a)));
            tbl.force_p2p = force_p2p;
            tbl.set_p2p_policy(Ga100P2pPolicyMode::Auto, false, true);
            assert!(tbl.p2p_pair_admitted(a, b), "NVLink, force_p2p {force_p2p:#x}");
            let mut tbl = table(Some(gv100()), Some(gv100()));
            tbl.force_p2p = force_p2p;
            tbl.set_p2p_policy(Ga100P2pPolicyMode::Auto, false, true);
            assert_eq!(
                tbl.p2p_pair_admitted(a, b),
                force_p2p != FORCE_P2P_DISABLED,
                "PCIe only, force_p2p {force_p2p:#x}"
            );
            assert_eq!(tbl.p2p_pair_admitted(a, b), tbl.p2p_decision_pair(a, b).is_allowed());
        }
        // A GPU is never its own peer.
        let tbl = table(Some(linked(gv100(), a)), Some(gv100()));
        assert!(!tbl.p2p_pair_admitted(a, a));
    }

    #[test]
    fn host_bridge_p2p_policy_blocks_raptor_lake_and_allows_amd_epyc() {
        use crate::gpu::ga100_platform::{
            Ga100P2pPolicyMode, IommuMode, P2pAllowReason, P2pDecision, P2pDenyReason,
            PCI_DEV_AMD_GENOA_HOST, PCI_DEV_AMD_GENOA_ROOT_PORT, PCI_DEV_INTEL_RPL_HOST_MIN,
            PCI_DEV_INTEL_RPL_PEG10, PCI_DEV_INTEL_RPL_PEG60, PCI_VENDOR_AMD, PCI_VENDOR_INTEL,
        };
        use crate::rmapi::client::{p2p_caps_matrix, p2p_get_caps_v2, INVALID_ID};
        use nv_rs_abi::{CardInfo, PciInfo};

        // GV100s: the host-bridge policy decides only for chips with a reviewed peer path.
        let make_gpu = |minor: u32, bus: u8, gpu_id: u32| Gpu {
            card: CardInfo {
                valid: 1,
                pci_info: PciInfo {
                    domain: 0,
                    bus,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x1db5,
                },
                gpu_id,
                interrupt_line: 0,
                reg_address: 0,
                reg_size: 0,
                fb_address: 0,
                fb_size: 0,
                minor_number: minor,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(GpuFacts::new(0x1400_00a1, (0x1db5 << 16) | 0x10de, 0x1249_10de, 0xa1)),
            opens: 0,
        };

        let mut tbl = GpuTable::new();
        tbl.add(make_gpu(0, 1, 0x0100)).unwrap();
        tbl.add(make_gpu(1, 2, 0x0200)).unwrap();
        tbl.open(0).unwrap();
        tbl.open(1).unwrap();
        // The host-bridge policy below applies once P2P is opted in (the default is off).
        tbl.force_p2p = crate::gpu::ga100_platform::FORCE_P2P_BAR1_RW;

        // Intel Raptor Lake must be HARD-BLOCKED by default even with iommu=pt & ACS=0.
        tbl.set_gpu_p2p_topo(
            0,
            GpuP2pTopo {
                host_vendor: PCI_VENDOR_INTEL,
                host_device: PCI_DEV_INTEL_RPL_HOST_MIN,
                root_vendor: PCI_VENDOR_INTEL,
                root_device: PCI_DEV_INTEL_RPL_PEG10,
                switch_key: 0,
                root_valid: true,
                acs_redirect: false,
                non_root_acs_redirect: false,
                iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                hypervisor_present: false,
                ..GpuP2pTopo::EMPTY
            },
        )
        .unwrap();
        tbl.set_gpu_p2p_topo(
            1,
            GpuP2pTopo {
                host_vendor: PCI_VENDOR_INTEL,
                host_device: PCI_DEV_INTEL_RPL_HOST_MIN,
                root_vendor: PCI_VENDOR_INTEL,
                root_device: PCI_DEV_INTEL_RPL_PEG60,
                switch_key: 0,
                root_valid: true,
                acs_redirect: false,
                non_root_acs_redirect: false,
                iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                hypervisor_present: false,
                ..GpuP2pTopo::EMPTY
            },
        )
        .unwrap();
        assert!(matches!(
            tbl.p2p_decision_pair(0x0100, 0x0200),
            P2pDecision::Deny {
                reason: P2pDenyReason::ConsumerIntelRootPort { .. }
            }
        ));

        let mut ext = [0u8; 8348];
        ext[0..4].copy_from_slice(&0x0100u32.to_le_bytes());
        ext[4..8].copy_from_slice(&0x0200u32.to_le_bytes());
        ext[0x80..0x84].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(p2p_get_caps_v2(&tbl, &mut ext), crate::rmapi::status::OK);
        assert_eq!(u32::from_le_bytes(ext[0x84..0x88].try_into().unwrap()), 0);
        assert_eq!(ext[0x90], 5); // NV0000_P2P_CAPS_STATUS_NOT_SUPPORTED (NS)
        assert_eq!(
            u32::from_le_bytes(ext[0x9c + 4..0x9c + 8].try_into().unwrap()),
            INVALID_ID
        );

        let mut mat = [0u8; 1352];
        mat[0..4].copy_from_slice(&2u32.to_le_bytes());
        mat[8..12].copy_from_slice(&0x0100u32.to_le_bytes());
        mat[12..16].copy_from_slice(&0x0200u32.to_le_bytes());
        assert_eq!(p2p_caps_matrix(&tbl, &mut mat), crate::rmapi::status::OK);
        assert_eq!(u32::from_le_bytes(mat[72..76].try_into().unwrap()), 0x67);
        assert_eq!(u32::from_le_bytes(mat[76..80].try_into().unwrap()), 0x00);

        // AMD EPYC Genoa with ACS=0 and iommu=pt must ALLOW direct PCIe BAR1 P2P (0x47).
        for minor in 0..2u32 {
            tbl.set_gpu_p2p_topo(
                minor,
                GpuP2pTopo {
                    host_vendor: PCI_VENDOR_AMD,
                    host_device: PCI_DEV_AMD_GENOA_HOST,
                    root_vendor: PCI_VENDOR_AMD,
                    root_device: PCI_DEV_AMD_GENOA_ROOT_PORT,
                    switch_key: 0,
                    root_valid: true,
                    acs_redirect: false,
                non_root_acs_redirect: false,
                    iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                    hypervisor_present: false,
                    ..GpuP2pTopo::EMPTY
                },
            )
            .unwrap();
        }
        assert!(matches!(
            tbl.p2p_decision_pair(0x0100, 0x0200),
            P2pDecision::Allow {
                reason: P2pAllowReason::AmdEpycRootComplex,
                ..
            }
        ));
        assert_eq!(p2p_get_caps_v2(&tbl, &mut ext), crate::rmapi::status::OK);
        assert_eq!(u32::from_le_bytes(ext[0x84..0x88].try_into().unwrap()), 0x47);
        assert_eq!(u32::from_le_bytes(ext[0x9c + 4..0x9c + 8].try_into().unwrap()), 0);

        // force_p2p=0 disables P2P even on AMD EPYC.
        tbl.force_p2p = 0;
        assert_eq!(p2p_get_caps_v2(&tbl, &mut ext), crate::rmapi::status::OK);
        assert_eq!(u32::from_le_bytes(ext[0x84..0x88].try_into().unwrap()), 0);
        tbl.force_p2p = 0x11;
        tbl.set_p2p_policy(Ga100P2pPolicyMode::ForceOff, false, true);
        assert_eq!(p2p_get_caps_v2(&tbl, &mut ext), crate::rmapi::status::OK);
        assert_eq!(u32::from_le_bytes(ext[0x84..0x88].try_into().unwrap()), 0);
    }

    /// A new GPU table (the module default `force_p2p=0`) denies PCIe P2P
    /// before any topology check, even on the AMD EPYC topology the policy admits, and opting
    /// in (`force_p2p=0x11`) admits it again. At 0x11 the default admitted it.
    #[test]
    fn gpu_table_pcie_p2p_is_off_by_default_even_on_amd_epyc() {
        use crate::gpu::ga100_platform::{
            IommuMode, P2pAllowReason, P2pDecision, P2pDenyReason, FORCE_P2P_BAR1_RW,
            PCI_DEV_AMD_GENOA_HOST, PCI_DEV_AMD_GENOA_ROOT_PORT, PCI_VENDOR_AMD,
        };
        use crate::rmapi::gpu::GpuFacts;
        use nv_rs_abi::{CardInfo, PciInfo};

        // Two Tesla V100s (GV100, PMC_BOOT_0 0x140000a1).
        let make_gpu = |minor: u32, bus: u8, gpu_id: u32| Gpu {
            card: CardInfo {
                valid: 1,
                pci_info: PciInfo {
                    domain: 0,
                    bus,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x1db5,
                },
                gpu_id,
                interrupt_line: 0,
                reg_address: 0,
                reg_size: 0,
                fb_address: 0,
                fb_size: 0,
                minor_number: minor,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            attached: None,
            facts: Some(GpuFacts::new(0x1400_00a1, (0x1db5 << 16) | 0x10de, 0x1249_10de, 0xa1)),
            opens: 0,
        };
        let mut tbl = GpuTable::new();
        assert_eq!(tbl.force_p2p, 0);
        tbl.add(make_gpu(0, 1, 0x0100)).unwrap();
        tbl.add(make_gpu(1, 2, 0x0200)).unwrap();
        for minor in 0..2u32 {
            tbl.set_gpu_p2p_topo(
                minor,
                GpuP2pTopo {
                    host_vendor: PCI_VENDOR_AMD,
                    host_device: PCI_DEV_AMD_GENOA_HOST,
                    root_vendor: PCI_VENDOR_AMD,
                    root_device: PCI_DEV_AMD_GENOA_ROOT_PORT,
                    switch_key: 0,
                    root_valid: true,
                    acs_redirect: false,
                non_root_acs_redirect: false,
                    iommu_mode: IommuMode::Passthrough,
                hypervisor_type: crate::gpu::ga100_platform::HV_TYPE_UNKNOWN,
                    hypervisor_present: false,
                    ..GpuP2pTopo::EMPTY
                },
            )
            .unwrap();
        }
        assert_eq!(
            tbl.p2p_decision_pair(0x0100, 0x0200),
            P2pDecision::Deny {
                reason: P2pDenyReason::DisabledByParam
            }
        );
        tbl.force_p2p = FORCE_P2P_BAR1_RW;
        assert!(matches!(
            tbl.p2p_decision_pair(0x0100, 0x0200),
            P2pDecision::Allow {
                reason: P2pAllowReason::AmdEpycRootComplex,
                ..
            }
        ));
    }

    #[test]
    fn ga100_static_bar1_p2p_pair_admission_caps_and_bar1_clamp() {
        use crate::gpu::ga100_platform::{
            Ga100P2pPolicyMode, IommuMode, P2pDecision, P2pDenyReason, HV_TYPE_KVM,
            HV_TYPE_UNKNOWN, PCI_DEV_AMD_ROME_HOST, PCI_DEV_AMD_ROME_ROOT_PORT,
            PCI_DEV_INTEL_RPL_HOST_MIN, PCI_DEV_INTEL_RPL_PEG10, PCI_DEV_INTEL_RPL_PEG60,
            PCI_VENDOR_AMD, PCI_VENDOR_INTEL, RM_P2P_CAPS_STATIC_BAR1_RW,
        };
        use crate::rmapi::client::{p2p_caps_matrix, p2p_get_caps_v2, INVALID_ID};
        use nv_rs_abi::{CardInfo, PciInfo};

        let make_ga100 = |minor: u32, bus: u8, gpu_id: u32| Gpu {
            card: CardInfo {
                valid: 1,
                pci_info: PciInfo {
                    domain: 0,
                    bus,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x20c2,
                },
                gpu_id,
                interrupt_line: 0,
                reg_address: 0x1000_0000 + (u64::from(minor) << 24),
                reg_size: 0x100_0000,
                fb_address: 0x4000_0000_0000 + (u64::from(minor) << 36),
                fb_size: 64 << 30,
                minor_number: minor,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            opens: 0,
            attached: Some(AttachedGpu {
                gpu_id,
                gpu_instance: minor,
                device_instance: minor,
                subdevice_instance: 0,
                board_id: gpu_id,
                numa_id: INVALID_ID,
                sli_status: 0,
                flags: IdFlags::default(),
            }),
            facts: Some(GpuFacts::new(0x1700_00a1, 0x20c2_10de, 0, 0xa1)),
        };

        let (a, b) = (0x8100, 0xa100);
        let mut tbl = GpuTable::new();
        tbl.add(make_ga100(0, 0x81, a)).unwrap();
        tbl.add(make_ga100(1, 0xa1, b)).unwrap();

        let bar1_64g = 64u64 << 30;
        let fb_79_5g = (79u64 << 30) + (512u64 << 20);
        tbl.set_gpu_bar1_p2p_range(a, 0x4000_0000_0000, bar1_64g, 0, fb_79_5g);
        tbl.set_gpu_bar1_p2p_range(b, 0x4010_0000_0000, bar1_64g, 0, fb_79_5g);
        assert_eq!(tbl.bar1_p2p_window(a), Some((0x4000_0000_0000, 0, bar1_64g)));

        let rome_58 = GpuP2pTopo {
            host_vendor: PCI_VENDOR_AMD,
            host_device: PCI_DEV_AMD_ROME_HOST,
            root_vendor: PCI_VENDOR_AMD,
            root_device: PCI_DEV_AMD_ROME_ROOT_PORT,
            switch_key: 0,
            root_valid: true,
            acs_redirect: true,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..GpuP2pTopo::EMPTY
        };
        tbl.set_gpu_p2p_topo(0, rome_58).unwrap();
        tbl.set_gpu_p2p_topo(1, rome_58).unwrap();

        tbl.force_p2p = 0x11;
        tbl.set_p2p_policy(Ga100P2pPolicyMode::UnsafeForceAll, true, true);
        assert_eq!(
            tbl.p2p_decision_pair(a, b),
            P2pDecision::Deny { reason: P2pDenyReason::NoReviewedP2pPath }
        );
        assert!(!tbl.p2p_pair_admitted(a, b));

        tbl.force_p2p = 0;
        tbl.set_p2p_policy(Ga100P2pPolicyMode::Auto, false, true);
        tbl.set_ga100_bar1_p2p(true);
        assert!(tbl.p2p_decision_pair(a, b).is_static_bar1_p2p());
        assert!(tbl.p2p_pair_admitted(a, b));

        let mut caps_v2 = [0u8; 8348];
        caps_v2[0..4].copy_from_slice(&a.to_le_bytes());
        caps_v2[4..8].copy_from_slice(&b.to_le_bytes());
        caps_v2[0x80..0x84].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(p2p_get_caps_v2(&tbl, &mut caps_v2), status::OK);
        assert_eq!(
            u32::from_le_bytes(caps_v2[0x84..0x88].try_into().unwrap()),
            RM_P2P_CAPS_STATIC_BAR1_RW
        );
        assert_eq!(caps_v2[0x90 + 4], 5);
        assert_eq!(caps_v2[0x90 + 8], 0); // N3: PCI_BAR1 / INDIRECT_PEER status = OK
        assert_eq!(
            u32::from_le_bytes(caps_v2[0x9c + 4..0xa0 + 4].try_into().unwrap()),
            INVALID_ID
        );

        let mut mat = [0u8; 1352];
        mat[0..4].copy_from_slice(&2u32.to_le_bytes());
        mat[8..12].copy_from_slice(&a.to_le_bytes());
        mat[12..16].copy_from_slice(&b.to_le_bytes());
        assert_eq!(p2p_caps_matrix(&tbl, &mut mat), status::OK);
        assert_eq!(
            u32::from_le_bytes(mat[76..80].try_into().unwrap()),
            RM_P2P_CAPS_STATIC_BAR1_RW
        );

        let mut missing_b = rome_58;
        missing_b.root_valid = false;
        tbl.set_gpu_p2p_topo(1, missing_b).unwrap();
        assert_eq!(
            tbl.p2p_decision_pair(a, b),
            P2pDecision::Deny { reason: P2pDenyReason::AcsRedirectEnabled }
        );
        assert!(!tbl.p2p_pair_admitted(a, b));

        let mut strict_b = rome_58;
        strict_b.iommu_mode = IommuMode::StrictTranslating;
        tbl.set_gpu_p2p_topo(1, strict_b).unwrap();
        assert_eq!(
            tbl.p2p_decision_pair(a, b),
            P2pDecision::Deny { reason: P2pDenyReason::IommuStrictTranslating }
        );

        let mut vm_b = rome_58;
        vm_b.hypervisor_type = HV_TYPE_KVM;
        tbl.set_gpu_p2p_topo(1, vm_b).unwrap();
        assert!(!tbl.p2p_pair_admitted(a, b));

        let rpl_a = GpuP2pTopo {
            host_vendor: PCI_VENDOR_INTEL,
            host_device: PCI_DEV_INTEL_RPL_HOST_MIN,
            root_vendor: PCI_VENDOR_INTEL,
            root_device: PCI_DEV_INTEL_RPL_PEG10,
            switch_key: 0,
            root_valid: true,
            acs_redirect: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Passthrough,
            hypervisor_type: HV_TYPE_UNKNOWN,
            hypervisor_present: false,
            ..GpuP2pTopo::EMPTY
        };
        let mut rpl_b = rpl_a;
        rpl_b.root_device = PCI_DEV_INTEL_RPL_PEG60;
        tbl.set_gpu_p2p_topo(0, rpl_a).unwrap();
        tbl.set_gpu_p2p_topo(1, rpl_b).unwrap();
        assert!(!tbl.p2p_pair_admitted(a, b));
    }

    #[test]
    fn gb202_and_ga100_static_bar1_p2p_unified_and_heterogeneous_rejected() {
        use crate::gpu::ga100_platform::{
            CPU_VENDOR_AMD, HV_TYPE_VMWARE, PCI_DEV_INTEL_440BX_HOST, PCI_VENDOR_INTEL,
            PCI_VENDOR_VMWARE, RM_P2P_CAPS_STATIC_BAR1_RW,
        };
        use crate::rmapi::gpu::GpuFacts;
        let mut tbl = GpuTable::new();
        let make_gpu = |id: u32, minor: u32, boot0: u32| Gpu {
            card: nv_rs_abi::CardInfo {
                valid: 1,
                pci_info: nv_rs_abi::PciInfo {
                    domain: 0,
                    bus: (minor + 1) as u8,
                    slot: 0,
                    function: 0,
                    vendor_id: 0x10de,
                    device_id: 0x2bb1,
                },
                gpu_id: id,
                interrupt_line: 0,
                reg_address: 0,
                reg_size: 0,
                fb_address: 0x1f80_0000_0000 + u64::from(minor) * (128 << 30),
                fb_size: 128 << 30,
                minor_number: minor,
                dev_name: [0; 10],
            },
            extra: 0,
            excluded: false,
            opens: 0,
            attached: None,
            facts: Some(GpuFacts::new(boot0, 0x2bb1_10de, 0, 0xa1)),
        };

        let vmw_topo = GpuP2pTopo {
            host_vendor: PCI_VENDOR_INTEL,
            host_device: PCI_DEV_INTEL_440BX_HOST,
            host_subvendor: PCI_VENDOR_VMWARE,
            root_valid: false,
            acs_redirect: false,
            non_root_acs_redirect: false,
            iommu_mode: IommuMode::Disabled,
            cpu_vendor: CPU_VENDOR_AMD,
            cpu_family: 0x19,
            hypervisor_type: HV_TYPE_VMWARE,
            hypervisor_present: true,
            ..GpuP2pTopo::EMPTY
        };

        for (id, minor, boot0) in [
            (0x0100u32, 0u32, 0x1b20_00a1u32), // Blackwell2
            (0x0200u32, 1u32, 0x1b20_00a1u32), // Blackwell2
            (0x0300u32, 2u32, 0x1930_00a1u32), // Ada (L4)
            (0x0400u32, 3u32, 0x1700_00a1u32), // Ampere (GA100)
        ] {
            tbl.add(make_gpu(id, minor, boot0)).unwrap();
            tbl.set_gpu_p2p_topo(minor, vmw_topo).unwrap();
            tbl.set_gpu_bar1_p2p_range(
                id,
                0x1f80_0000_0000 + u64::from(minor) * (128 << 30),
                128 << 30,
                0,
                95 << 30,
            );
        }

        // Default off: GB202 pair denied
        assert!(!tbl.p2p_pair_admitted(0x0100, 0x0200));
        // Enable gb202_bar1_p2p=true: GB202 <-> GB202 admitted with 0x2043 caps
        tbl.set_gb202_bar1_p2p(true);
        assert!(tbl.p2p_pair_admitted(0x0100, 0x0200));
        assert_eq!(tbl.p2p_decision_pair(0x0100, 0x0200).rmapi_p2p_caps(), RM_P2P_CAPS_STATIC_BAR1_RW);
        // Heterogeneous pairs L4 <-> GB202 and GA100 <-> GB202 MUST stay rejected even with both params on
        tbl.set_ga100_bar1_p2p(true);
        assert!(!tbl.p2p_pair_admitted(0x0100, 0x0300));
        assert!(!tbl.p2p_pair_admitted(0x0100, 0x0400));
        assert!(!tbl.p2p_pair_admitted(0x0300, 0x0400));
        assert!(tbl.static_bar1_p2p_enabled_for_gpu(0x0100));
        assert!(tbl.static_bar1_p2p_enabled_for_gpu(0x0400));
        assert!(!tbl.static_bar1_p2p_enabled_for_gpu(0x0300));
    }
}
