//! The resource server's handle database as the original keeps it, and the alloc, free
//! and control entry rules in front of it.
//!
//! Original path (all executed by the oracle):
//! `_nv000646rm`/`_nv000647rm` -> `_nv054201rm` (rmapiAllocWithSecInfo) -> `_nv056297rm`
//! (serverAllocResource) -> client factory or `_nv056299rm` (serverAllocResourceUnderLock);
//! `_nv000641rm` -> `_nv054234rm` -> `_nv056325rm` (serverFreeResourceTree);
//! `_nv000653rm` -> `_nv014199rm` -> `_nv015942rm` (_rmapiRmControl) -> `_nv056303rm`.
//!
//! Rules and where each one comes from are tabulated in
//! `analysis/closed-driver-580/rmapi-implementation-notes.md`. Storage is fixed-size: when a
//! table is full the request fails with INSUFFICIENT_RESOURCES, where the original would
//! only fail on memory exhaustion.
use crate::resources::{self, ResourceDescriptor};
use crate::rmapi::client::{self, ShareList, SystemView, UserWrites};
use crate::rmapi::control_table::{ControlMethod, ANCESTORS, METHODS};
use crate::rmapi::slab::{DefaultAlloc, DynVec, RmAlloc, Slab};
use crate::rmapi::{escape, status};
use nv_rs_abi::NvStatus;

/// `_nv054244rm` passes this base to `_nv056365rm` (serverSetClientHandleBase).
pub const CLIENT_HANDLE_BASE: u32 = 0xc1d0_0000;
pub const CLIENT_INDEX_MASK: u32 = 0x000f_ffff;
pub const CLIENT_BUCKET_MASK: u32 = 0x3ff;
pub const CLIENT_BUCKET_COUNT: u32 = 0x400;
/// Client handles of the kernel copy-engine scrubber clients nvidia_rs creates directly on
/// GSP-RM (`gpu::ce_scrub_channel`, `kernel/ce_scrub.rs`). They lie outside the generated
/// range `CLIENT_HANDLE_BASE | index`, and a caller may not name one: such a client would alias
/// a privileged GSP-RM client this table does not record (stock keeps its internal clients in
/// the same table, where naming one fails as a duplicate).
pub const KERNEL_SCRUB_CLIENT_FIRST: u32 = 0xc1e0_5c00;
pub const KERNEL_SCRUB_CLIENT_LAST: u32 = 0xc1e0_5c3f;

/// `true` for a handle reserved for a kernel scrubber client.
#[inline]
pub const fn is_kernel_scrub_client(handle: u32) -> bool {
    handle >= KERNEL_SCRUB_CLIENT_FIRST && handle <= KERNEL_SCRUB_CLIENT_LAST
}

const _: () = assert!(KERNEL_SCRUB_CLIENT_FIRST & !CLIENT_INDEX_MASK != CLIENT_HANDLE_BASE);
const _: () = assert!(KERNEL_SCRUB_CLIENT_LAST & !CLIENT_INDEX_MASK != CLIENT_HANDLE_BASE);

/// Client handles of the kernel CE page-table writer clients (`gpu::ce_pt_channel`,
/// `kernel/ce_pt.rs`). Disjoint from generated user handles and from `KERNEL_SCRUB_CLIENT_*`.
pub const KERNEL_CE_PT_CLIENT_FIRST: u32 = 0xc1e0_7000;
pub const KERNEL_CE_PT_CLIENT_LAST: u32 = 0xc1e0_703f;

/// `true` for a handle reserved for a kernel CE page-table writer client.
#[inline]
pub const fn is_kernel_ce_pt_client(handle: u32) -> bool {
    handle >= KERNEL_CE_PT_CLIENT_FIRST && handle <= KERNEL_CE_PT_CLIENT_LAST
}

const _: () = assert!(KERNEL_CE_PT_CLIENT_FIRST & !CLIENT_INDEX_MASK != CLIENT_HANDLE_BASE);
const _: () = assert!(KERNEL_CE_PT_CLIENT_LAST & !CLIENT_INDEX_MASK != CLIENT_HANDLE_BASE);
const _: () = assert!(KERNEL_CE_PT_CLIENT_FIRST > KERNEL_SCRUB_CLIENT_LAST);
/// Generated resource handles: RsClient+0xa0 (start) and +0xa4 (count).
pub const RESOURCE_HANDLE_BASE: u32 = 0xcaf0_0000;
pub const RESOURCE_HANDLE_COUNT: u32 = 0x0008_0000;
/// Range a caller may not choose handles from: RsClient+0xa8..=+0xb0, set by the RmClient
/// constructor `_nv054356rm` through `_nv019566rm(client, 0xc9f00000, 0x80000)`.
pub const RESTRICTED_FIRST: u32 = 0xc9f0_0000;
pub const RESTRICTED_LAST: u32 = 0xc9f7_ffff;
/// NVOC class id of RmClientResource, the class of every client's root object.
pub const CLIENT_CLASS_ID: u32 = 0x37a701;
pub const ROOT_CLASS: u32 = escape::ROOT_CLIENT_CLASS;

const CLASS_PRIVILEGED: u32 = 0x200;
const CLASS_KERNEL_PRIVILEGED: u32 = 0x400;
const CLASS_INTERNAL_ONLY: u32 = 0x80;
const ALLOC_FLAG_SERIALIZED: u32 = 1;
const CONTROL_FLAGS_REJECTED: u32 = 3;
const CONTROL_FLAG_SERIALIZED: u32 = 4;

/// `Caller::owner` of the in-kernel nvidia-modeset RM API client (`"MODESET\0"`); user
/// owners are file identities and never take this value. Kernel-privileged as in stock
/// (`rs_client.c:542`: kernel clients may duplicate any object).
pub const KERNEL_MODESET_OWNER: u64 = 0x4d4f_4445_5345_5400;

/// Who issued the request: the file it came through (the original compares the client's
/// `nv_file_private_t` with the caller's) and whether the caller is an administrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caller {
    pub owner: u64,
    /// Calling process id (`os_get_current_process`), recorded on client creation for
    /// ChID isolation; 0 falls back to `owner`.
    pub pid: u32,
    pub admin: bool,
    /// Calling process holds `CAP_SYS_NICE` (`osCheckAccess(RS_ACCESS_NICE)`).
    pub nice: bool,
    /// Bit n: the calling process holds the device node with minor number n open
    /// (`nv_is_gpu_accessible` of the open layer walks the process's descriptors).
    pub gpu_access: u32,
    /// The request is the kernel-built allocation of `NV_ESC_RM_ALLOC_MEMORY` (class 0x71
    /// with a pinned page array), which user callers cannot issue themselves.
    pub pinned: bool,
}

/// One object as class code sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectRef {
    pub client: u32,
    pub handle: u32,
    pub parent: u32,
    pub class: u32,
    pub internal_class: u32,
}

/// What a constructor may ask about the request beyond its own object.
pub struct Scope<'a> {
    pub caller: &'a Caller,
    /// The file that owns a client handle; `None` when no such client exists.
    pub owner_of: &'a dyn Fn(u32) -> Option<u64>,
    /// The ChID isolation id of a client handle (its creation `pid` when non-zero, else
    /// its owning file); `None` when no such client exists.
    pub isolation_of: &'a dyn Fn(u32) -> Option<u64>,
    /// An allocation the constructor makes itself through the internal RM API, as the
    /// original's constructors do (a channel group's graphics context objects, a
    /// channel's physical channel): a child of `parent` (an object of the same client) of
    /// class `class`, with a generated handle, which is returned. The resource exists once
    /// the constructor has succeeded; a failing constructor leaves only the handle
    /// counter advanced. `None` when no handle or no room is left.
    pub internal: &'a dyn Fn(u32, u32) -> Option<u32>,
}

/// Internal allocations one constructor can make (up to 6 for a device-parented channel
/// that creates its own RM-allocated TSG, 0x93, 0x90, 2 legacy shares, and 0xc572).
pub const INTERNAL_PER_REQUEST: usize = 8;

/// Class-specific behaviour behind the resource server. A constructor runs after every
/// server check has passed and the handle has been assigned.
pub trait Objects {
    fn construct(
        &mut self,
        object: &ObjectRef,
        descriptor: &'static ResourceDescriptor,
        params: &mut [u8],
        scope: &Scope,
    ) -> NvStatus;
    fn destruct(&mut self, object: &ObjectRef);
    fn control(
        &mut self,
        object: &ObjectRef,
        method: &ControlMethod,
        params: &mut [u8],
    ) -> NvStatus;
    /// Whether `candidate` has registered itself as a dependant of `object`
    /// (`refAddDependant`). Queried during `clientUpdatePendingFreeList` to enumerate
    /// live dependants in `(internal_class, handle)` order.
    fn depends_on(&self, _candidate: &ObjectRef, _object: &ObjectRef) -> bool {
        false
    }
    /// An internal resource handle that `object`'s destructor frees via a nested
    /// `pRmApi->Free` (e.g., a channel's RM-allocated 0xa06c group, or a group's
    /// 0x90 KernelGraphicsContext when invalidated).
    fn nested_free(&self, _object: &ObjectRef) -> Option<u32> {
        None
    }
    /// A command of the client object that reads other objects of the client (0xd01).
    fn client_control(&mut self, _client: u32, _cmd: u32, _params: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// No class other than the client is available: constructors and controls answer
/// NOT_SUPPORTED. This is the production table of the first slice.
pub struct NoObjects;
impl Objects for NoObjects {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn destruct(&mut self, _: &ObjectRef) {}
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

/// NVOS21/NVOS64 fields the server reads and writes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alloc {
    pub root: u32,
    pub parent: u32,
    pub new: u32,
    pub class: u32,
    pub flags: u32,
}

/// NVOS54 fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub client: u32,
    pub object: u32,
    pub cmd: u32,
    pub flags: u32,
    pub params_size: u32,
    pub pointer_nonnull: bool,
}

/// What the adapter does before it calls [`Server::control`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlPlan {
    /// Finished without touching the parameter block.
    Done(NvStatus),
    /// Copy this many bytes of the parameter block in, call `control`, copy them back.
    Copy(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Freed {
    pub status: NvStatus,
    /// The request freed a client itself: the caller purges that client's OS events
    /// (`_nv054153rm`).
    pub client: bool,
}

#[derive(Clone, Copy)]
struct Client {
    handle: u32,
    owner: u64,
    pid: u32,
    /// RsClient+0xb8: next generated resource index.
    generator: u32,
    share: ShareList,
    /// `pSecurityToken` / `ProcID` of the process that allocated the client (unknown on
    /// paths without an OS side).
    ident: Option<CallerIdentity>,
}

/// The calling process as `osGetSecurityToken` sees it: effective uid and thread-group id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallerIdentity {
    pub euid: u32,
    pub tgid: u32,
}

/// `RS_ACCESS_DUP_OBJECT` (`rs_access.h`): bit 0 of limb 0.
pub const ACCESS_DUP_OBJECT: u32 = 1;
const SHARE_TYPE_ALL: u16 = 1;
const SHARE_TYPE_OS_SECURITY_TOKEN: u16 = 2;
const SHARE_TYPE_PID: u16 = 4;
const SHARE_TYPE_SMC_PARTITION: u16 = 5;
const SHARE_TYPE_GPU: u16 = 6;
/// Per-object share policies recorded by `NV_ESC_RM_SHARE` (system-wide).
pub const OBJECT_SHARE_ENTRIES: usize = 128;

/// One `RS_SHARE_POLICY` recorded on `(client, object)` by `NV_ESC_RM_SHARE`.
#[derive(Clone, Copy)]
struct ObjectShare {
    client: u32,
    object: u32,
    policy: client::SharePolicy,
}

#[derive(Clone, Copy)]
struct Resource {
    client: u32,
    handle: u32,
    parent: u32,
    class: u32,
    internal_class: u32,
    high_priority: bool,
    /// Destroyed as a dependant of another resource; the handle is still assigned.
    invalidated: bool,
}

pub struct Server<const C: usize, const R: usize, A: RmAlloc = DefaultAlloc> {
    clients: Slab<Client, C, A>,
    resources: Slab<Resource, R, A>,
    /// RsServer `clientCurrentHandleIndex`.
    client_index: u32,
    /// Pending-free list of the request being served (slot numbers).
    order: DynVec<usize, A>,
    shares: [Option<ObjectShare>; OBJECT_SHARE_ENTRIES],
    /// When true, validate `NV_ESC_RM_CONTROL` param sizes against 615.71.09 overrides.
    abi_615: bool,
}

impl<const C: usize, const R: usize, A: RmAlloc> Default for Server<C, R, A> {
    fn default() -> Self {
        Self::new()
    }
}

/// `RMCTRL_FLAGS_PRIVILEGED` / `_NON_PRIVILEGED` / `_INTERNAL` / `_RM_TEST_ONLY_CODE`
/// (`control.h:320`); a method with none of PRIVILEGED/NON_PRIVILEGED/INTERNAL is
/// `RMCTRL_FLAGS_KERNEL_PRIVILEGED` (the default).
pub const RMCTRL_FLAGS_PRIVILEGED: u32 = 0x4;
pub const RMCTRL_FLAGS_NON_PRIVILEGED: u32 = 0x8;
pub const RMCTRL_FLAGS_INTERNAL: u32 = 0x80;
pub const RMCTRL_FLAGS_RM_TEST_ONLY_CODE: u32 = 0x0010_0000;
/// `RS_ACCESS_NICE` bitmask (`rs_access.h:60`: `RS_ACCESS_NICE = 1`, bit `1 << 1 = 0x2`).
pub const RS_ACCESS_MASK_NICE: u32 = 0x2;
/// `RS_FLAGS_ALLOC_NON_PRIVILEGED` (`resource_desc_flags.h`, NVBIT(8)).
const CLASS_NON_PRIVILEGED: u32 = 0x100;

/// Exported methods of the 580.178.04 open tables (`src/nvidia/generated/g_*_nvoc.c`) that
/// the closed-binary table above does not carry, with every flag other than plain
/// NON_PRIVILEGED (those are allowed by default).
static STOCK_ONLY_CONTROL_FLAGS: [(u32, u32); 22] = [
    (0x0041_0103, 0x4),     // MEMORY_GET_SURFACE_PHYS_ATTR: PRIVILEGED
    (0x0041_0122, 0x0),     // Memory: kernel
    (0x0041_0153, 0x0),     // Memory: kernel
    (0x0050_0101, 0x104),   // CeUtilsApi: PRIVILEGED
    (0x0050_0102, 0x104),
    (0x0050_0103, 0x104),
    (0x0073_02a0, 0x44),    // DispCommon: PRIVILEGED
    (0x5070_0117, 0x40),    // DispObject: kernel
    (0x5070_0202, 0x44),
    (0x5070_0206, 0x40),
    (0x5070_020a, 0x0),
    (0x5070_020d, 0x40),
    (0x5070_0422, 0x44),
    (0x5070_0423, 0x44),
    (0x5070_0457, 0x44),
    (0xb0cc_0204, 0x500c8), // ProfilerBase: INTERNAL
    (0xb0cc_0206, 0x500c8),
    (0xb0cc_0207, 0x500c8),
    (0xb0cc_0208, 0x100c8),
    (0xb0cc_0209, 0xc8),
    (0xb0cc_020a, 0x100c8),
    (0xc370_0401, 0x44),    // DispObject: PRIVILEGED
];

/// Control flags of `cmd` as stock resolves them (`rmapiutilGetControlInfo`), or `None` for
/// a command no export table names.
pub fn control_flags(cmd: u32) -> Option<u32> {
    if let Some(method) = control_info(cmd) {
        return Some(method.flags);
    }
    STOCK_ONLY_CONTROL_FLAGS
        .iter()
        .find(|entry| entry.0 == cmd)
        .map(|entry| entry.1)
}

/// The privilege rules stock applies to an `NV_ESC_RM_CONTROL` from user space
/// (`control.c:799-803` INTERNAL -> NOT_SUPPORTED, then
/// `rmControlValidateClientPrivilegeAccess`, `control.c:676-713`): PRIVILEGED needs an
/// administrator, a method with none of PRIVILEGED / NON_PRIVILEGED / INTERNAL is
/// kernel-only (refused for root too). Commands in no table are the deprecated v1 forms the
/// converter accepts and are allowed, except in the internal-only command ranges
/// (`NV2080_CTRL_CMD_INTERNAL_*` 0x20800axx, `NV83DE_CTRL_CMD_INTERNAL_*` 0x83de04xx).
pub fn user_control_access(cmd: u32, admin: bool) -> Result<(), NvStatus> {
    user_control_access_with_caps(cmd, admin, admin, false)
}

/// `RM_GSS_LEGACY_MASK*` (open-gpu-kernel-modules 615.71.09 `src/nvidia/interface/deprecated/rmapi_deprecated.h:41-43`).
const RM_GSS_LEGACY_MASK: u32 = 0x0000_8000;
const RM_GSS_LEGACY_MASK_NON_PRIVILEGED: u32 = 0x0000_8000;
const RM_GSS_LEGACY_MASK_PRIVILEGED: u32 = 0x0000_C000;

/// Non-display deprecated v1 pointer-bearing controls in MIT open-gpu-kernel-modules 615.71.09
/// `rmDeprecatedControlTable` (`rmapi_deprecated_control.c:78-89`) that are absent from
/// `control_table_615::CONTROLS_615` (all other v1 converters are already in `CONTROLS_615`).
const fn is_deprecated_v1_control_615(cmd: u32) -> bool {
    matches!(
        cmd,
        0x0000_0101 // NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION
            | 0x0080_1b01 // NV0080_CTRL_CMD_MSENC_GET_CAPS
            | 0x0080_1c01 // NV0080_CTRL_CMD_BSP_GET_CAPS
            | 0x2080_0101 // NV2080_CTRL_CMD_GPU_GET_INFO
            | 0x2080_0802 // NV2080_CTRL_CMD_BIOS_GET_INFO
            | 0x2080_1301 // NV2080_CTRL_CMD_FB_GET_INFO
            | 0x2080_1802 // NV2080_CTRL_CMD_BUS_GET_INFO
    )
}

/// Returns the expected parameter block size for `cmd` under 580.178.04 (`is_615 == false`)
/// or 615.71.09 (`is_615 == true`), or `None` when no static table size applies.
///
/// Under 615.71.09, all 1,381 MIT open NVOC controls (`control_table_615::CONTROLS_615`) enforce
/// their exact 615 struct sizes; `Server::control_plan` skips the exact-size check ONLY for
/// closed `RM_GSS_LEGACY_MASK` (`cmd & 0x8000 != 0`) controls and deprecated v1 converters
/// (matching MIT open-gpu-kernel-modules 615.71.09 `RmGssLegacyRpcCmd` / `rmapi_deprecated_control.c`), while
/// rejecting unknown bit-15-clear commands absent from `CONTROLS_615` with `NOT_SUPPORTED`.
pub fn control_param_size_for_abi(cmd: u32, is_615: bool) -> Option<u32> {
    if is_615 {
        return crate::rmapi::control_table_615::lookup(cmd).map(|entry| entry.param_size);
    }
    control_info(cmd).map(|method| method.param_size)
}

#[inline]
fn check_control_flags_and_rights(
    flags: u32,
    access_right: u32,
    admin: bool,
    nice: bool,
) -> Result<(), NvStatus> {
    if flags & RMCTRL_FLAGS_INTERNAL != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if flags & RMCTRL_FLAGS_PRIVILEGED != 0 && !admin {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if flags & (RMCTRL_FLAGS_NON_PRIVILEGED | RMCTRL_FLAGS_PRIVILEGED) == 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if access_right & RS_ACCESS_MASK_NICE != 0 && !admin && !nice {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if flags & RMCTRL_FLAGS_RM_TEST_ONLY_CODE != 0 {
        return Err(status::TEST_ONLY_CODE_NOT_ENABLED);
    }
    Ok(())
}

/// Applies 580.178.04 (`is_615 == false`) or 615.71.09 (`is_615 == true`) user control
/// privilege, `CAP_SYS_NICE` (`RS_ACCESS_NICE`, `control.c:745-757`), and `RM_TEST_ONLY_CODE`
/// (`control.c:858-863`, `NV_ERR_TEST_ONLY_CODE_NOT_ENABLED` = `0x7e`) checks.
///
/// Explicit 615 policy (matching MIT open-gpu-kernel-modules 615.71.09 `rmapi_gss_legacy_control.c:55-59`):
/// - All 1,381 MIT open NVOC controls enforce exact 615 flags, `access_right`, and test-only gate.
/// - Internal ranges (`0x2080_0axx`, `0x2080_0bxx`, `0x83de_04xx`) return `NOT_SUPPORTED` (`0x56`).
/// - Deprecated v1 converters in `rmDeprecatedControlTable` are admitted; translated v2 commands
///   are re-checked here before caching or forwarding.
/// - Closed GSS-legacy commands (`cmd & 0x8000 != 0`):
///   * Known 580 table restrictions (INTERNAL / kernel-only / PRIVILEGED / NICE / TEST_ONLY) still apply.
///   * `(cmd & 0xC000) == 0xC000` (`RM_GSS_LEGACY_MASK_PRIVILEGED`) requires `admin`
///     (`NV_ERR_INSUFFICIENT_PERMISSIONS` = `0x1b` for non-root).
///   * `(cmd & 0xC000) == 0x8000` (`RM_GSS_LEGACY_MASK_NON_PRIVILEGED`) is admitted for non-root
///     and admin telemetry queries (matching stock 615 `RmGssLegacyRpcCmd`), with GSP-RM validating
///     the command and parameter struct.
/// - Unknown non-GSS commands (`cmd & 0x8000 == 0` absent from `control_table_615` and deprecated
///   v1) return `NOT_SUPPORTED` (`0x56`) to ALL callers including root.
pub fn user_control_access_with_caps(
    cmd: u32,
    admin: bool,
    nice: bool,
    is_615: bool,
) -> Result<(), NvStatus> {
    if is_null_command(cmd) {
        return Ok(());
    }
    if !is_615 {
        // One table lookup: control_flags(cmd) is control_info(cmd)'s flags, or a stock-only
        // entry's (whose access_right is 0).
        let (flags, access_right) = match control_info(cmd) {
            Some(method) => (method.flags, method.access_right),
            None => match STOCK_ONLY_CONTROL_FLAGS.iter().find(|entry| entry.0 == cmd) {
                Some(entry) => (entry.1, 0),
                None => {
                    return if matches!(cmd >> 8, 0x0020_800a | 0x0083_de04) {
                        Err(status::NOT_SUPPORTED)
                    } else {
                        Ok(())
                    };
                }
            },
        };
        return check_control_flags_and_rights(flags, access_right, admin, nice);
    }
    if let Some(entry) = crate::rmapi::control_table_615::lookup(cmd) {
        return check_control_flags_and_rights(entry.flags, entry.access_right, admin, nice);
    }
    if matches!(cmd >> 8, 0x0020_800a | 0x0020_800b | 0x0083_de04) {
        return Err(status::NOT_SUPPORTED);
    }
    if is_deprecated_v1_control_615(cmd) {
        return Ok(());
    }
    if (cmd & RM_GSS_LEGACY_MASK) == 0 {
        return Err(status::NOT_SUPPORTED);
    }
    // Closed GSS-legacy command (`cmd & 0x8000 != 0`): apply any stricter 580 flags/rights first,
    // then enforce stock 615 `RM_GSS_LEGACY_MASK_PRIVILEGED` (`0xC000`) vs `_NON_PRIVILEGED` (`0x8000`).
    if let Some(method) = control_info(cmd) {
        check_control_flags_and_rights(method.flags, method.access_right, admin, nice)?;
    }
    if (cmd & RM_GSS_LEGACY_MASK_PRIVILEGED) == RM_GSS_LEGACY_MASK_PRIVILEGED && !admin {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    debug_assert_eq!(
        cmd & RM_GSS_LEGACY_MASK_NON_PRIVILEGED,
        RM_GSS_LEGACY_MASK_NON_PRIVILEGED
    );
    Ok(())
}

/// Compatibility wrapper around [`user_control_access_with_caps`] using `nice = admin`.
pub fn user_control_access_for_abi(cmd: u32, admin: bool, is_615: bool) -> Result<(), NvStatus> {
    user_control_access_with_caps(cmd, admin, admin, is_615)
}

/// Validates a V1-to-V2 translated control (`v2_cmd`) before cache lookup or GSP forwarding:
/// returns `Err(st)` so the caller aborts with `st` instead of merely bypassing the cache.
#[inline]
pub fn v2_translated_control_access(
    v2_cmd: u32,
    admin: bool,
    nice: bool,
    is_615: bool,
) -> Result<(), NvStatus> {
    user_control_access_with_caps(v2_cmd, admin, nice, is_615)
}

/// The class rules stock applies to an `NV_ESC_RM_ALLOC` from user space
/// (`_serverAllocValidatePrivilege`, `alloc_free.c:612-672`, and `alloc_free.c:747`):
/// a class with no privilege flag or KERNEL_PRIVILEGED is refused, PRIVILEGED needs an
/// administrator, INTERNAL_ONLY is INVALID_CLASS, and a class missing from the resource
/// list is INVALID_CLASS (`NV_CE_UTILS` 0x50, absent from the table here, is PRIVILEGED).
pub fn user_alloc_access(class: u32, admin: bool) -> Result<(), NvStatus> {
    let flags = match resources::lookup(class) {
        Some(desc) => desc.flags,
        None if class == 0x50 => CLASS_PRIVILEGED,
        None => return Err(status::INVALID_CLASS),
    };
    if escape::is_client_class(class) {
        return Ok(());
    }
    if flags & (CLASS_NON_PRIVILEGED | CLASS_PRIVILEGED | CLASS_KERNEL_PRIVILEGED) == 0
        || flags & CLASS_KERNEL_PRIVILEGED != 0
        || (flags & CLASS_PRIVILEGED != 0 && !admin)
    {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    if flags & CLASS_INTERNAL_ONLY != 0 {
        return Err(status::INVALID_CLASS);
    }
    Ok(())
}

/// A command with a zero command or interface field is a NULL command: it succeeds before
/// any other check.
pub const fn is_null_command(cmd: u32) -> bool {
    cmd & 0x3fff == 0
}

/// `_nv054283rm` (rmapiutilGetControlInfo): the class is named by the command's upper half
/// and only that class's own export table is searched.
pub fn control_info(cmd: u32) -> Option<&'static ControlMethod> {
    if let Some(desc) = resources::lookup(cmd >> 16) {
        if let Some(method) = object_method(desc.internal_class, cmd) {
            return Some(method);
        }
    }
    METHODS.iter().find(|method| method.id == cmd)
}

fn find_method(class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    METHODS
        .binary_search_by(|method| (method.class, method.id).cmp(&(class, cmd)))
        .ok()
        .map(|index| &METHODS[index])
}

/// The object's class first, then its ancestors, as `resControlLookup` walks them.
fn object_method(class: u32, cmd: u32) -> Option<&'static ControlMethod> {
    if let Some(method) = find_method(class, cmd) {
        return Some(method);
    }
    let ancestors = ANCESTORS
        .binary_search_by(|entry| entry.0.cmp(&class))
        .ok()
        .map(|index| ANCESTORS[index].1)?;
    ancestors
        .iter()
        .find_map(|ancestor| find_method(*ancestor, cmd))
}

impl<const C: usize, const R: usize, A: RmAlloc> Server<C, R, A> {
    pub const fn new() -> Self {
        Self {
            clients: Slab::new(),
            resources: Slab::new(),
            client_index: 0,
            order: DynVec::new(),
            shares: [None; OBJECT_SHARE_ENTRIES],
            abi_615: false,
        }
    }

    /// Enables or disables 615.71.09 `RM_CONTROL` parameter-size overrides.
    pub fn set_abi_615(&mut self, enable: bool) {
        self.abi_615 = enable;
    }

    /// Returns `true` when 615.71.09 userspace ABI mode is active.
    pub const fn is_abi_615(&self) -> bool {
        self.abi_615
    }

    /// Records the allocating process of a client (`pSecurityToken`, `ProcID`).
    pub fn set_client_identity(&mut self, handle: u32, ident: Option<CallerIdentity>) {
        if let Some(slot) = self.client_slot(handle) {
            if let Some(entry) = self.clients[slot].as_mut() {
                entry.ident = ident;
            }
        }
    }

    fn client_ident(&self, handle: u32) -> Option<CallerIdentity> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].and_then(|c| c.ident)
    }

    /// `NV_ESC_RM_SHARE` (`serverShareResourceAccess` + `rsShareListInsert`/`Remove`):
    /// records `policy` on `(client, object)`. Without COMPOSE the object's list is
    /// replaced; REVOKE removes the matching rights.
    pub fn share_resource(
        &mut self,
        client: u32,
        object: u32,
        policy: &client::SharePolicy,
    ) -> NvStatus {
        if policy.kind >= client::SHARE_TYPE_MAX {
            return status::INVALID_ARGUMENT;
        }
        if policy.kind == client::SHARE_TYPE_CLIENT
            && policy.action & client::SHARE_ACTION_REVOKE == 0
            && !self.client_exists(policy.target)
        {
            return status::INVALID_OBJECT_HANDLE;
        }
        let same_key = |entry: &ObjectShare| {
            entry.client == client
                && entry.object == object
                && entry.policy.kind == policy.kind
                && (entry.policy.kind != client::SHARE_TYPE_CLIENT
                    || entry.policy.target == policy.target)
                && (entry.policy.action ^ policy.action) & client::SHARE_ACTION_REQUIRE == 0
        };
        if policy.action & client::SHARE_ACTION_COMPOSE == 0 {
            self.drop_shares(|e| e.client == client && e.object == object);
        }
        if policy.action & client::SHARE_ACTION_REVOKE != 0 {
            for slot in self.shares.iter_mut() {
                if slot.is_some_and(|e| same_key(&e)) {
                    let clear = if let Some(entry) = slot.as_mut() {
                        entry.policy.access_mask &= !policy.access_mask;
                        entry.policy.access_mask == 0
                    } else {
                        false
                    };
                    if clear {
                        *slot = None;
                    }
                }
            }
            return status::OK;
        }
        if let Some(entry) = self.shares.iter_mut().flatten().find(|e| same_key(e)) {
            entry.policy.access_mask |= policy.access_mask;
            return status::OK;
        }
        match self.shares.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => {
                *slot = Some(ObjectShare {
                    client,
                    object,
                    policy: *policy,
                });
                status::OK
            }
            None => status::INSUFFICIENT_RESOURCES,
        }
    }

    fn drop_shares(&mut self, matches: impl Fn(&ObjectShare) -> bool) {
        for slot in self.shares.iter_mut() {
            if slot.is_some_and(|e| matches(&e)) {
                *slot = None;
            }
        }
    }

    /// Drops the `NV_ESC_RM_SHARE` policies recorded on `(client, object)` for an object freed
    /// outside this server (a GSP-routed object, which has no resource here). Stock keeps the
    /// policies on the object's `RsResourceRef` and frees them with it
    /// (`clientDestructResourceRef_IMPL`, `rs_client.c:1083`), so a later object that reuses
    /// the handle never inherits them. The policies of a client root go with the client.
    pub fn forget_object_shares(&mut self, client: u32, object: u32) {
        if object == client {
            return;
        }
        self.drop_shares(|e| e.client == client && e.object == object);
    }

    /// Drops every `NV_ESC_RM_SHARE` policy on an object (not a client root) that neither this
    /// server nor `routed(client, object)` still knows: after a purge that dropped many routed
    /// objects at once ([`Self::forget_object_shares`] for each of them).
    pub fn forget_unrouted_shares(&mut self, routed: impl Fn(u32, u32) -> bool) {
        let mut i = 0usize;
        while i < OBJECT_SHARE_ENTRIES {
            if let Some(e) = self.shares[i] {
                if e.object != e.client
                    && self.object(e.client, e.object).is_none()
                    && !routed(e.client, e.object)
                {
                    self.shares[i] = None;
                }
            }
            i += 1;
        }
    }

    /// Recorded `NV_ESC_RM_SHARE` policies, system-wide (at most [`OBJECT_SHARE_ENTRIES`]).
    pub fn share_count(&self) -> usize {
        self.shares.iter().flatten().count()
    }

    /// `cliresShareCallback` for a user-mode destination client (`client_resource.c`).
    fn share_matches(&self, policy: &client::SharePolicy, src_client: u32, dst_client: u32) -> bool {
        let src = self.client_ident(src_client);
        let dst = self.client_ident(dst_client);
        match policy.kind {
            SHARE_TYPE_ALL => true,
            client::SHARE_TYPE_CLIENT => policy.target == dst_client,
            // osValidateClientTokens: euid or pid equal.
            SHARE_TYPE_OS_SECURITY_TOKEN => matches!(
                (src, dst),
                (Some(s), Some(d)) if s.euid == d.euid || s.tgid == d.tgid
            ),
            SHARE_TYPE_PID => matches!((src, dst), (Some(s), Some(d)) if s.tgid == d.tgid),
            // Require exceptions (single partition, the object's own GPU).
            SHARE_TYPE_SMC_PARTITION | SHARE_TYPE_GPU => {
                policy.action & client::SHARE_ACTION_REQUIRE != 0
            }
            _ => false,
        }
    }

    /// `serverDupResource` rights check for a user caller (`rs_client.c:542-551`,
    /// `rsAccessCheckRights` with `RS_ACCESS_DUP_OBJECT`): duplicating out of a client
    /// allocated through the caller's own file is always allowed. Across files it needs the
    /// default inherited policy (same process, `serverInitGlobalSharePolicies`) or an Allow
    /// policy recorded by `NV_ESC_RM_SHARE` on the object or on its client root, and every
    /// Require policy there must pass.
    pub fn may_dup(&self, caller: &Caller, src_client: u32, src_object: u32, dst_client: u32) -> bool {
        let Some(src_owner) = self.client_owner(src_client) else {
            return false;
        };
        if src_owner == caller.owner {
            return true;
        }
        let applies = |e: &&ObjectShare| {
            e.client == src_client
                && (e.object == src_object || e.object == src_client)
                && e.policy.access_mask & ACCESS_DUP_OBJECT != 0
        };
        let mut allowed = matches!(
            (self.client_ident(src_client), self.client_ident(dst_client)),
            (Some(s), Some(d)) if s.tgid == d.tgid
        );
        for entry in self.shares.iter().flatten().filter(applies) {
            let ok = self.share_matches(&entry.policy, src_client, dst_client);
            if entry.policy.action & client::SHARE_ACTION_REQUIRE != 0 {
                if !ok {
                    return false;
                }
            } else if ok {
                allowed = true;
            }
        }
        allowed
    }
    pub fn client_count(&self) -> usize {
        self.clients.iter().flatten().count()
    }
    pub fn resource_count(&self) -> usize {
        self.resources.iter().flatten().count()
    }
    pub fn client_exists(&self, handle: u32) -> bool {
        self.client_slot(handle).is_some()
    }
    /// The file a client was allocated through.
    pub fn client_owner(&self, handle: u32) -> Option<u64> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.owner)
    }
    /// Recording process TGID of the client creator (`pRmClient->ProcID`).
    pub fn client_pid(&self, handle: u32) -> Option<u32> {
        let slot = self.client_slot(handle)?;
        self.clients[slot].map(|client| client.pid)
    }
    /// Collects client handles owned by `owner` into `out`, returning the count written.
    pub fn owner_clients(&self, owner: u64, out: &mut [u32]) -> usize {
        let mut count = 0;
        for client in self.clients.iter().flatten() {
            if client.owner == owner {
                if count >= out.len() {
                    break;
                }
                out[count] = client.handle;
                count += 1;
            }
        }
        count
    }
    /// [`Self::owner_clients`] from client slot `from` on: fills `out` and returns
    /// `(count, next)`, where `next` is the slot to resume from (the table length when
    /// every slot was scanned). Lets a caller walk all of an owner's clients with a small
    /// buffer.
    pub fn owner_clients_from(&self, owner: u64, from: usize, out: &mut [u32]) -> (usize, usize) {
        let mut count = 0;
        let mut slot = from;
        while slot < self.clients.len() && count < out.len() {
            if let Some(client) = self.clients[slot] {
                if client.owner == owner {
                    out[count] = client.handle;
                    count += 1;
                }
            }
            slot += 1;
        }
        (count, slot)
    }
    /// Allocates a unique resource handle for `client` without inserting a local resource
    /// (used for GSP-RM-owned object allocations when the caller passed `hObjectNew == 0`).
    pub fn alloc_external_handle(&mut self, client: u32) -> Result<u32, NvStatus> {
        let Some(slot) = self.client_slot(client) else {
            return Err(status::INVALID_CLIENT);
        };
        self.generate_resource_handle(slot)
    }
    /// Parent and class of a live object; the client's root object has parent 0.
    pub fn object(&self, client: u32, handle: u32) -> Option<ObjectRef> {
        self.client_slot(client)?;
        if handle == client {
            return Some(ObjectRef {
                client,
                handle,
                parent: 0,
                class: ROOT_CLASS,
                internal_class: CLIENT_CLASS_ID,
            });
        }
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .map(|resource| resource.object())
    }
    /// The share policies recorded for a client by 0xd04.
    pub fn share_list(&self, client: u32) -> Option<&ShareList> {
        let slot = self.client_slot(client)?;
        self.clients[slot].as_ref().map(|entry| &entry.share)
    }

    /// `serverDupResource` (`NV_ESC_RM_DUP_OBJECT`): duplicates `(src_client, src_handle)`
    /// into `(dst_client, dst_parent, *dst_handle)`.
    pub fn dup_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        src_client: u32,
        src_handle: u32,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if self.clients[dst_client_slot].is_none_or(|c| c.owner != caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        if !self.object_exists(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        if !self.client_exists(src_client) {
            return Err(status::INVALID_CLIENT);
        }
        let Some(src_slot) = self.resource_slot(src_client, src_handle) else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        let Some(src) = self.resources[src_slot] else {
            return Err(status::OBJECT_NOT_FOUND);
        };
        if caller.owner != KERNEL_MODESET_OWNER
            && !self.may_dup(caller, src_client, src_handle, dst_client)
        {
            return Err(status::INSUFFICIENT_PERMISSIONS);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource {
            client: dst_client,
            handle,
            parent: dst_parent,
            class: src.class,
            internal_class: src.internal_class,
            high_priority: src.high_priority,
            invalidated: false,
        };
        self.resources[slot] = Some(dup);
        Ok(dup.object())
    }

    /// Returns `(class, internal_class, high_priority)` for a live resource handle.
    pub fn resource_meta(&self, client: u32, handle: u32) -> Option<(u32, u32, bool)> {
        let slot = self.resource_slot(client, handle)?;
        let res = self.resources[slot]?;
        Some((res.class, res.internal_class, res.high_priority))
    }

    /// Inserts a duplicated resource into `(dst_client, dst_parent, *dst_handle)` from
    /// exported metadata (`NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECT(S)_FROM_FD`).
    #[allow(clippy::too_many_arguments)]
    pub fn import_resource(
        &mut self,
        caller: &Caller,
        dst_client: u32,
        dst_parent: u32,
        dst_handle: &mut u32,
        class: u32,
        internal_class: u32,
        high_priority: bool,
    ) -> Result<ObjectRef, NvStatus> {
        let Some(dst_client_slot) = self.client_slot(dst_client) else {
            return Err(status::INVALID_CLIENT);
        };
        if self.clients[dst_client_slot].is_none_or(|c| c.owner != caller.owner) {
            return Err(status::INVALID_CLIENT);
        }
        if !self.object_exists(dst_client, dst_parent) {
            return Err(status::INVALID_OBJECT_PARENT);
        }
        let handle = if *dst_handle == 0 {
            self.generate_resource_handle(dst_client_slot)?
        } else {
            if *dst_handle == dst_client
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(dst_handle)
            {
                return Err(status::INVALID_OBJECT_HANDLE);
            }
            if self.object_exists(dst_client, *dst_handle) {
                return Err(status::INSERT_DUPLICATE_NAME);
            }
            *dst_handle
        };
        *dst_handle = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        let dup = Resource {
            client: dst_client,
            handle,
            parent: dst_parent,
            class,
            internal_class,
            high_priority,
            invalidated: false,
        };
        self.resources[slot] = Some(dup);
        Ok(dup.object())
    }

    fn client_slot(&self, handle: u32) -> Option<usize> {
        self.clients
            .iter()
            .position(|entry| entry.is_some_and(|client| client.handle == handle))
    }
    fn resource_slot(&self, client: u32, handle: u32) -> Option<usize> {
        self.resources.iter().position(|entry| {
            entry.is_some_and(|resource| resource.client == client && resource.handle == handle)
        })
    }
    fn invalidated(&self, client: u32, handle: u32) -> bool {
        self.resource_slot(client, handle)
            .and_then(|slot| self.resources[slot])
            .is_some_and(|resource| resource.invalidated)
    }
    fn object_exists(&self, client: u32, handle: u32) -> bool {
        handle == client || self.resource_slot(client, handle).is_some()
    }

    /// `_serverCreateEntryAndLockForNewClient` with a zero handle: the index advances once
    /// per attempt; inside a bucket an occupied handle moves on by the bucket count; leaving
    /// the handle prefix means trying the next index.
    fn generate_client_handle(&mut self) -> Result<u32, NvStatus> {
        let mut index = self.client_index;
        let first_bucket = index & CLIENT_BUCKET_MASK;
        loop {
            let start = CLIENT_HANDLE_BASE | index;
            index = if index >= CLIENT_INDEX_MASK {
                0
            } else {
                index + 1
            };
            if index & CLIENT_BUCKET_MASK == first_bucket {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            let mut handle = start;
            let mut steps = 0;
            let max_steps = self.clients.len();
            while self.client_exists(handle) && steps <= max_steps {
                handle = handle.wrapping_add(CLIENT_BUCKET_COUNT);
                steps += 1;
            }
            if handle & !CLIENT_INDEX_MASK == start & !CLIENT_INDEX_MASK {
                self.client_index = index;
                return Ok(handle);
            }
        }
    }

    fn alloc_client(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        params: &mut [u8],
    ) -> NvStatus {
        let Some(slot) = self.clients.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let handle = if request.root == 0 {
            match self.generate_client_handle() {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if self.client_exists(request.root) || is_kernel_scrub_client(request.root) || is_kernel_ce_pt_client(request.root) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.root
        };
        // serverAllocClient stores the handle as hResource before the client object exists;
        // it stays in the reply when construction then fails.
        request.new = handle;
        if request.parent != 0 {
            return status::OBJECT_NOT_FOUND;
        }
        self.clients[slot] = Some(Client {
            handle,
            owner: caller.owner,
            pid: caller.pid,
            generator: 0,
            share: ShareList::new(),
            ident: None,
        });
        if params.len() >= 4 {
            params[..4].copy_from_slice(&handle.to_le_bytes());
        }
        status::OK
    }

    /// `_nv019538rm` (clientGenResourceHandle).
    fn generate_resource_handle(&mut self, slot: usize) -> Result<u32, NvStatus> {
        let client = self.clients[slot].expect("client slot is live");
        let mut generator = client.generator;
        let mut first = None;
        let result = loop {
            let handle = RESOURCE_HANDLE_BASE + generator % RESOURCE_HANDLE_COUNT;
            generator = generator.wrapping_add(1);
            if !self.object_exists(client.handle, handle) {
                break Ok(handle);
            }
            match first {
                None => first = Some(handle),
                Some(start) if start == handle => break Err(status::INSUFFICIENT_RESOURCES),
                Some(_) => {}
            }
        };
        if let Some(entry) = self.clients[slot].as_mut() {
            entry.generator = generator;
        }
        result
    }

    /// `NV_ESC_RM_ALLOC` after the dispatcher. `pointer_nonnull` says whether the caller
    /// passed a parameter pointer; `params` is the copied-in block, whose length is
    /// `resources::parameter_size(class, pointer_nonnull)` (empty when that fails: the
    /// failure is reported from here). The size field of NVOS64 is not consulted, as in the
    /// original.
    pub fn alloc<O: Objects>(
        &mut self,
        caller: &Caller,
        request: &mut Alloc,
        pointer_nonnull: bool,
        params: &mut [u8],
        objects: &mut O,
    ) -> NvStatus {
        // serverAllocApiCopyIn (_nv056291rm): class and parameter rules come first.
        let expected = match resources::parameter_size(request.class, pointer_nonnull) {
            Ok(size) => crate::rmapi::gsp_route::alloc_param_size_override_for_abi(
                request.class,
                pointer_nonnull,
                self.abi_615,
            )
            .unwrap_or(size as usize),
            Err(status) => return status,
        };
        if params.len() != expected {
            return status::INVALID_ARGUMENT;
        }
        if request.flags & ALLOC_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if escape::is_client_class(request.class) {
            return self.alloc_client(caller, request, params);
        }
        let Some(descriptor) = resources::lookup(request.class) else {
            return status::INVALID_CLASS;
        };
        let Some(client_slot) = self.client_slot(request.root) else {
            return status::INVALID_OBJECT_HANDLE;
        };
        let client = self.clients[client_slot].expect("client slot is live");
        if client.owner != caller.owner {
            return status::INVALID_CLIENT;
        }
        // _nv056299rm from here on.
        if descriptor.flags & CLASS_KERNEL_PRIVILEGED != 0
            || (descriptor.flags & CLASS_PRIVILEGED != 0 && !caller.admin)
        {
            return status::INSUFFICIENT_PERMISSIONS;
        }
        let parent = if request.new == request.root {
            if !descriptor.parents.is_empty() {
                return status::INVALID_OBJECT_PARENT;
            }
            None
        } else {
            match self.object(request.root, request.parent) {
                Some(parent) => Some(parent),
                None => return status::OBJECT_NOT_FOUND,
            }
        };
        if descriptor.flags & CLASS_INTERNAL_ONLY != 0 {
            return status::INVALID_CLASS;
        }
        if let Some(parent) = parent {
            if !descriptor.multi_instance
                && self.resources.iter().flatten().any(|resource| {
                    resource.client == request.root
                        && resource.parent == parent.handle
                        && resource.internal_class == descriptor.internal_class
                })
            {
                return status::STATE_IN_USE;
            }
            if !descriptor.any_parent && !descriptor.parents.contains(&parent.internal_class) {
                return status::INVALID_OBJECT_PARENT;
            }
        }
        // clientAssignResourceHandle (_nv019503rm).
        let handle = if request.new == 0 {
            match self.generate_resource_handle(client_slot) {
                Ok(handle) => handle,
                Err(status) => return status,
            }
        } else {
            if request.new == request.root
                || (RESTRICTED_FIRST..=RESTRICTED_LAST).contains(&request.new)
            {
                return status::INVALID_OBJECT_HANDLE;
            }
            if self.object_exists(request.root, request.new) {
                return status::INSERT_DUPLICATE_NAME;
            }
            request.new
        };
        request.new = handle;
        let Some(slot) = self.resources.alloc_slot() else {
            return status::INSUFFICIENT_RESOURCES;
        };
        let resource = Resource {
            client: request.root,
            handle,
            parent: parent.map_or(request.root, |parent| parent.handle),
            class: request.class,
            internal_class: descriptor.internal_class,
            high_priority: descriptor.free_priority != 0,
            invalidated: false,
        };
        let clients = &self.clients;
        let owner_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| client.owner)
        };
        let isolation_of = |handle: u32| {
            clients
                .iter()
                .flatten()
                .find(|client| client.handle == handle)
                .map(|client| {
                    if client.pid != 0 {
                        u64::from(client.pid)
                    } else {
                        client.owner
                    }
                })
        };
        // Internal allocations of the constructor: handles come from the client's
        // generator (`_nv019538rm`), in the order the constructor asks.
        let generator = core::cell::Cell::new(
            self.clients[client_slot].map_or(client.generator, |entry| entry.generator),
        );
        let pending = core::cell::Cell::new([(0u32, 0u32, 0u32); INTERNAL_PER_REQUEST]);
        let count = core::cell::Cell::new(0usize);
        let resources = &self.resources;
        let free_slots = resources.free_slots_capped(INTERNAL_PER_REQUEST + 1);
        let max_tries = resources.len() + INTERNAL_PER_REQUEST + 1;
        let internal = |parent: u32, class: u32| {
            if count.get() >= INTERNAL_PER_REQUEST || count.get() + 1 >= free_slots {
                return None;
            }
            let mut tries = 0;
            let found = loop {
                let candidate = RESOURCE_HANDLE_BASE + generator.get() % RESOURCE_HANDLE_COUNT;
                generator.set(generator.get().wrapping_add(1));
                let used = candidate == handle
                    || resources.iter().flatten().any(|resource| {
                        resource.client == request.root && resource.handle == candidate
                    });
                if !used {
                    break candidate;
                }
                tries += 1;
                if tries > max_tries {
                    return None;
                }
            };
            let mut list = pending.get();
            list[count.get()] = (found, parent, class);
            pending.set(list);
            count.set(count.get() + 1);
            Some(found)
        };
        let scope = Scope {
            caller,
            owner_of: &owner_of,
            isolation_of: &isolation_of,
            internal: &internal,
        };
        let constructed = objects.construct(&resource.object(), descriptor, params, &scope);
        let (generator, pending, count) = (generator.get(), pending.get(), count.get());
        if let Some(entry) = self.clients[client_slot].as_mut() {
            entry.generator = generator;
        }
        if constructed != status::OK {
            return constructed;
        }
        self.resources[slot] = Some(resource);
        for (handle, parent, class) in pending.iter().take(count) {
            let Some(descriptor) = resources::lookup(*class) else {
                continue;
            };
            let _ = self.resources.insert(Resource {
                client: request.root,
                handle: *handle,
                parent: *parent,
                class: *class,
                internal_class: descriptor.internal_class,
                high_priority: descriptor.free_priority != 0,
                invalidated: false,
            });
        }
        status::OK
    }

    fn list_len(&self) -> usize {
        self.order.len()
    }
    /// listRemove + listPrependExisting on the pending-free list.
    fn move_to_front(&mut self, slot: usize) {
        let end = match self
            .order
            .as_slice()
            .iter()
            .position(|entry| *entry == slot)
        {
            Some(position) => position,
            None => {
                if !self.order.try_push(slot) {
                    return;
                }
                self.order.len() - 1
            }
        };
        // black_box: a plain shift loop is lowered to memmove, which the kernel build of
        // this crate cannot link.
        let mut index = end;
        while index > 0 {
            self.order[index] = core::hint::black_box(self.order[index - 1]);
            index -= 1;
        }
        self.order[0] = slot;
    }
    /// The next child of `parent` after `after` in the child map's order: NVOC class id,
    /// then handle.
    fn next_child(&self, client: u32, parent: u32, after: Option<(u32, u32)>) -> Option<usize> {
        let mut best: Option<(usize, (u32, u32))> = None;
        for (slot, entry) in self.resources.iter().enumerate() {
            let Some(resource) = entry else { continue };
            if resource.client != client || resource.parent != parent {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if after.is_some_and(|after| key <= after) {
                continue;
            }
            if best.is_none_or(|(_, best_key)| key < best_key) {
                best = Some((slot, key));
            }
        }
        best.map(|(slot, _)| slot)
    }
    /// The next live (non-invalidated) dependant of `object` after `after` in
    /// `(internal_class, handle)` order (`depRefMap`).
    fn next_dependant<O: Objects>(
        &self,
        object: &ObjectRef,
        after: Option<(u32, u32)>,
        objects: &O,
    ) -> Option<usize> {
        let mut best: Option<(usize, (u32, u32))> = None;
        for (slot, entry) in self.resources.iter().enumerate() {
            let Some(resource) = entry else { continue };
            if resource.client != object.client || resource.invalidated {
                continue;
            }
            if !objects.depends_on(&resource.object(), object) {
                continue;
            }
            let key = (resource.internal_class, resource.handle);
            if after.is_some_and(|after| key <= after) {
                continue;
            }
            if best.is_none_or(|(_, best_key)| key < best_key) {
                best = Some((slot, key));
            }
        }
        best.map(|(slot, _)| slot)
    }
    /// `clientUpdatePendingFreeList(target, move)`: prepends `slot` (or moves it to the
    /// front when `move_to_front`), then recurses on its children in `(internal_class,
    /// handle)` order and its live dependants in `(internal_class, handle)` order.
    fn update_pending<O: Objects>(
        &mut self,
        slot: usize,
        move_to_front: bool,
        objects: &O,
        depth: u8,
    ) {
        if depth >= 16 {
            return;
        }
        let Some(current) = self.resources[slot] else {
            return;
        };
        let present = self.order.as_slice().contains(&slot);
        if !present || move_to_front {
            self.move_to_front(slot);
        }
        let object = current.object();
        let mut after = None;
        while let Some(child) = self.next_child(current.client, current.handle, after) {
            let child_res = self.resources[child].expect("slot is live");
            after = Some((child_res.internal_class, child_res.handle));
            self.update_pending(child, true, objects, depth + 1);
        }
        let mut after = None;
        while let Some(dep) = self.next_dependant(&object, after, objects) {
            let dep_res = self.resources[dep].expect("slot is live");
            after = Some((dep_res.internal_class, dep_res.handle));
            self.update_pending(dep, true, objects, depth + 1);
        }
    }
    /// Builds the pending-free list for `target` (a resource slot) or, with `None`, for
    /// every resource of `client`: serverFreeResourceTree's clientUpdatePendingFreeList and
    /// the RmClient post-processing `rmclientPostProcessPendingFreeList`, which moves each
    /// high-priority resource (class record `freePriority` 1) and its subtree to the front.
    fn build_free_order<O: Objects>(&mut self, client: u32, target: Option<usize>, objects: &O) {
        self.order.clear();
        match target {
            Some(slot) => self.update_pending(slot, false, objects, 0),
            None => {
                let mut after = None;
                while let Some(child) = self.next_child(client, client, after) {
                    let resource = self.resources[child].expect("slot is live");
                    after = Some((resource.internal_class, resource.handle));
                    self.update_pending(child, true, objects, 0);
                }
            }
        }
        // The walk visits the list as it stood before each move; a moved entry lands in
        // front of the walk, so visiting by handle of the remembered successor is exact.
        let mut position = 0;
        while position < self.list_len() {
            let slot = self.order[position];
            let next = if position + 1 < self.list_len() {
                Some(self.order[position + 1])
            } else {
                None
            };
            if target.is_some_and(|target| target == slot) {
                break;
            }
            if self.resources[slot].is_some_and(|resource| resource.high_priority) {
                self.update_pending(slot, true, objects, 0);
            }
            let Some(next_slot) = next else {
                break;
            };
            position = self
                .order
                .as_slice()
                .iter()
                .position(|entry| *entry == next_slot)
                .unwrap_or(self.order.len());
        }
    }

    /// Whether `slot` is `ancestor` or a descendant of `ancestor` in the parent tree.
    fn is_in_subtree(&self, slot: usize, ancestor: usize) -> bool {
        if slot == ancestor {
            return true;
        }
        let Some(root) = self.resources[ancestor] else {
            return false;
        };
        let mut current = self.resources[slot];
        for _ in 0..16 {
            let Some(res) = current else {
                return false;
            };
            if res.client != root.client {
                return false;
            }
            if res.parent == root.handle {
                return true;
            }
            if res.parent == res.client || res.parent == 0 {
                return false;
            }
            current = self
                .resource_slot(res.client, res.parent)
                .and_then(|parent_slot| self.resources[parent_slot]);
        }
        false
    }

    /// `NV_ESC_RM_FREE`. The `hObjectParent` field of NVOS00 is not passed on by the
    /// original thunk `_nv000641rm` and is not looked at here.
    pub fn free<O: Objects>(
        &mut self,
        caller: &Caller,
        root: u32,
        object: u32,
        objects: &mut O,
    ) -> Freed {
        let fail = |status| Freed {
            status,
            client: false,
        };
        let Some(client_slot) = self.client_slot(root) else {
            return fail(status::INVALID_OBJECT_HANDLE);
        };
        if self.clients[client_slot].is_some_and(|client| client.owner != caller.owner) {
            return fail(status::INVALID_CLIENT);
        }
        if object == root {
            self.free_client(client_slot, objects);
            return Freed {
                status: status::OK,
                client: true,
            };
        }
        let Some(slot) = self.resource_slot(root, object) else {
            // Compatibility mode of serverFreeResourceTreeLockAndFindResource.
            return fail(status::OK);
        };
        self.build_free_order(root, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
        fail(status::OK)
    }

    fn destroy_listed<O: Objects>(&mut self, target: Option<usize>, objects: &mut O) {
        let mut deferred_nested: Option<(u32, u32)> = None;
        let len = self.order.len();
        for position in 0..len {
            let slot = self.order[position];
            let Some(resource) = self.resources[slot] else {
                continue;
            };
            let object = resource.object();
            let real_free = match target {
                None => true,
                Some(ancestor) => self.is_in_subtree(slot, ancestor),
            };
            let nested = objects.nested_free(&object);
            if real_free {
                self.resources[slot] = None;
                self.drop_shares(|e| e.client == object.client && e.object == object.handle);
            } else if let Some(entry) = self.resources[slot].as_mut() {
                entry.invalidated = true;
            }
            objects.destruct(&object);
            if let Some(nested_handle) = nested {
                if let Some(nested_slot) = self.resource_slot(object.client, nested_handle) {
                    // If the nested handle is already on our pending list after `position`
                    // (e.g. a group's 0x90 child freed by 0x93 while invalidating a TSG),
                    // destroy and remove it right here so it is gone on later frees.
                    let in_list = self.order.as_slice()[position + 1..].contains(&nested_slot);
                    if in_list {
                        if let Some(nested_res) = self.resources[nested_slot].take() {
                            self.drop_shares(|e| {
                                e.client == nested_res.client && e.object == nested_res.handle
                            });
                            objects.destruct(&nested_res.object());
                        }
                    } else if target.is_some() {
                        // Outside the target's list (e.g. a device-parented channel's
                        // RM-allocated 0xa06c group): free after this list completes.
                        deferred_nested = Some((object.client, nested_handle));
                    }
                }
            }
        }
        if let Some((client, handle)) = deferred_nested {
            self.free_object(client, handle, objects);
        }
    }

    fn free_client<O: Objects>(&mut self, client_slot: usize, objects: &mut O) {
        let client = self.clients[client_slot].expect("client slot is live");
        self.build_free_order(client.handle, None, objects);
        self.destroy_listed(None, objects);
        objects.destruct(&ObjectRef {
            client: client.handle,
            handle: client.handle,
            parent: 0,
            class: ROOT_CLASS,
            internal_class: CLIENT_CLASS_ID,
        });
        self.clients[client_slot] = None;
        let gone = client.handle;
        self.drop_shares(|e| {
            e.client == gone
                || (e.policy.kind == client::SHARE_TYPE_CLIENT && e.policy.target == gone)
        });
    }

    /// Frees `handle` of `client` and its subtree whoever asks: the adapter of the GPU the
    /// object is bound to is being shut down (public `RmShutdownAdapter`, which deletes the
    /// devices of every client on that GPU before it detaches it).
    pub fn free_object<O: Objects>(&mut self, client: u32, handle: u32, objects: &mut O) -> bool {
        let Some(slot) = self.resource_slot(client, handle) else {
            return false;
        };
        self.build_free_order(client, Some(slot), objects);
        self.destroy_listed(Some(slot), objects);
        true
    }

    /// Frees every client that was allocated through `owner` (`rm_cleanup_file_private`).
    /// Returns how many clients were freed.
    pub fn close_owner<O: Objects>(&mut self, owner: u64, objects: &mut O) -> usize {
        let mut freed = 0;
        for slot in 0..self.clients.len() {
            if self.clients[slot].is_some_and(|client| client.owner == owner) {
                self.free_client(slot, objects);
                freed += 1;
            }
        }
        freed
    }

    /// The checks of `_rmapiRmControl` that precede the parameter copy.
    pub fn control_plan(&self, caller: &Caller, request: &Control) -> ControlPlan {
        if is_null_command(request.cmd) {
            return ControlPlan::Done(status::OK);
        }
        if request.flags & CONTROL_FLAGS_REJECTED != 0 {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // Deprecated command: _nv014199rm hands it to a converter that copies its own
            // 40-byte structure whatever size the caller declared.
            if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
                return ControlPlan::Done(status::NOT_SUPPORTED);
            }
            if !request.pointer_nonnull {
                return ControlPlan::Done(status::INVALID_ARGUMENT);
            }
            return ControlPlan::Copy(40);
        }
        let Some(slot) = self.client_slot(request.client) else {
            return ControlPlan::Done(status::INVALID_CLIENT);
        };
        if self.clients[slot].is_some_and(|client| client.owner != caller.owner) {
            return ControlPlan::Done(status::INVALID_CLIENT);
        }
        if self.abi_615 {
            if let Some(entry) = crate::rmapi::control_table_615::lookup(request.cmd) {
                if entry.param_size != request.params_size
                    || (request.params_size != 0) != request.pointer_nonnull
                {
                    return ControlPlan::Done(status::INVALID_ARGUMENT);
                }
            } else if is_deprecated_v1_control_615(request.cmd)
                || (request.cmd & RM_GSS_LEGACY_MASK) != 0
            {
                if (request.params_size != 0) != request.pointer_nonnull {
                    return ControlPlan::Done(status::INVALID_ARGUMENT);
                }
            } else {
                // Unknown non-GSS command absent from the 615 open table: never skip the size
                // check or copy parameters; reject with NOT_SUPPORTED for all callers.
                return ControlPlan::Done(status::NOT_SUPPORTED);
            }
        } else if control_param_size_for_abi(request.cmd, false)
            .is_some_and(|expected| expected != request.params_size)
            || (request.params_size != 0) != request.pointer_nonnull
        {
            return ControlPlan::Done(status::INVALID_ARGUMENT);
        }
        ControlPlan::Copy(request.params_size as usize)
    }

    /// `NV_ESC_RM_CONTROL`. `params` holds the bytes [`Self::control_plan`] asked for.
    /// `writes` receives the string copies of 0x101, to be performed by the adapter.
    pub fn control<O: Objects, S: SystemView>(
        &mut self,
        caller: &Caller,
        request: &Control,
        params: &mut [u8],
        system: &S,
        objects: &mut O,
        writes: &mut UserWrites,
    ) -> NvStatus {
        writes.count = 0;
        let expected = match self.control_plan(caller, request) {
            ControlPlan::Done(status) => return status,
            ControlPlan::Copy(size) => size,
        };
        if params.len() != expected {
            return status::INVALID_ARGUMENT;
        }
        if request.cmd == client::CMD_BUILD_VERSION {
            // The converter runs 0x13e on (hClient, hClient) with kernel credentials: the
            // client has to exist, the object handle and the calling file are not checked.
            if !self.client_exists(request.client) {
                return status::INVALID_CLIENT;
            }
            return if self.abi_615 {
                crate::rmapi::gsp_route::build_version_615(params, writes)
            } else {
                client::build_version(params, writes)
            };
        }
        let Some(object) = self.object(request.client, request.object) else {
            return status::OBJECT_NOT_FOUND;
        };
        if self.invalidated(request.client, request.object) {
            return status::RESOURCE_LOST;
        }
        let synth;
        let method = if let Some(method) = object_method(object.internal_class, request.cmd) {
            method
        } else if ((request.cmd == crate::rmapi::gpu::CMD_BUS_INFO
            || request.cmd == crate::rmapi::gpu::CMD_BIOS_INFO)
            && object.class == crate::rmapi::gpu::CLASS_SUBDEVICE
            && request.params_size == 16)
            || (request.cmd == 0x80_1b01
                && object.class == crate::rmapi::gpu::CLASS_DEVICE
                && request.params_size == 16)
        {
            // Deprecated v1 converter commands (not in NVOC_EXPORTED_METHOD_DEF):
            // 0x20801802 BUS_GET_INFO, 0x20800802 BIOS_GET_INFO, 0x00801b01 MSENC_GET_CAPS.
            synth = ControlMethod {
                class: object.internal_class,
                id: request.cmd,
                flags: 0,
                access_right: 0,
                param_size: 16,
                handler: 0,
            };
            &synth
        } else {
            return status::NOT_SUPPORTED;
        };
        if request.flags & CONTROL_FLAG_SERIALIZED != 0 {
            return status::LIB_RM_VERSION_MISMATCH;
        }
        if object.internal_class != CLIENT_CLASS_ID {
            return objects.control(&object, method, params);
        }
        match request.cmd {
            client::CMD_BUILD_VERSION_V2 => {
                if self.abi_615 {
                    crate::rmapi::gsp_route::build_version_v2_615(params)
                } else {
                    client::build_version_v2(params)
                }
            }
            client::CMD_FEATURES => client::features(system, params),
            client::CMD_ATTACHED_IDS => client::attached_ids(system, params),
            client::CMD_ID_INFO => client::id_info(system, params),
            client::CMD_ID_INFO_V2 => client::id_info_v2(system, params),
            client::CMD_PROBED_IDS => client::probed_ids(system, params),
            client::CMD_ATTACH_IDS => client::attach_ids(system, params),
            client::CMD_ACTIVE_DEVICE_IDS => client::active_device_ids(system, params),
            client::CMD_BOOST_GROUP_INFO => client::boost_group_info(params),
            client::CMD_GET_ACCOUNTING_STATE => client::get_accounting_state(system, params),
            client::CMD_MEMOP_ENABLE => client::memop_enable(system, params),
            client::CMD_FABRIC_STATUS => client::fabric_status(system, params),
            client::CMD_P2P_GET_CAPS_V2 | client::CMD_P2P_GET_CAPS_V2_EXT => {
                client::p2p_get_caps_v2(system, params)
            }
            client::CMD_P2P_CAPS_MATRIX => client::p2p_caps_matrix(system, params),
            client::CMD_DETACH_IDS => client::detach_ids(system, params),
            client::CMD_GET_PCI_INFO => client::get_pci_info(system, params),
            client::CMD_QUERY_DRAIN_STATE => client::query_drain_state(system, params),
            client::CMD_WAIT_ATTACH_NODES => client::wait_attach_nodes(system, params),
            client::CMD_SET_INHERITED_SHARE_POLICY => {
                let slot = self
                    .client_slot(request.client)
                    .expect("checked by the plan");
                let (left, rest) = self.clients.as_mut_slice().split_at_mut(slot);
                let (cur, right) = rest.split_at_mut(1);
                let entry = cur[0].as_mut().expect("client slot is live");
                let cur_handle = entry.handle;
                entry.share.set_inherited(request.client, params, |handle| {
                    handle == cur_handle
                        || left.iter().flatten().any(|c| c.handle == handle)
                        || right.iter().flatten().any(|c| c.handle == handle)
                })
            }
            // The other RmClientResource commands have no body yet, unless the class
            // table answers them from its objects.
            _ => {
                let st = objects.client_control(request.client, request.cmd, params);
                if self.abi_615
                    && request.cmd == 0x0000_0104
                    && st == status::OK
                    && params.len() >= 156
                {
                    let mut i = 152usize;
                    while i < 156 {
                        params[i] = core::hint::black_box(0u8);
                        i += 1;
                    }
                }
                st
            }
        }
    }
}

impl Resource {
    fn object(&self) -> ObjectRef {
        ObjectRef {
            client: self.client,
            handle: self.handle,
            parent: self.parent,
            class: self.class,
            internal_class: self.internal_class,
        }
    }
}

#[cfg(test)]
mod abi_615_tests {
    use super::*;

    /// The 580 access check takes flags and access_right from one table lookup. It must give
    /// the verdict the two-lookup form (control_flags, then control_info again) gave, for every
    /// command of either table, every admin and nice combination, and misses inside and outside
    /// the internal ranges.
    #[test]
    fn user_control_access_580_one_lookup_matches_the_two_lookup_rule() {
        let two_lookups = |cmd: u32, admin: bool, nice: bool| -> Result<(), NvStatus> {
            if is_null_command(cmd) {
                return Ok(());
            }
            let Some(flags) = control_flags(cmd) else {
                return if matches!(cmd >> 8, 0x0020_800a | 0x0083_de04) {
                    Err(status::NOT_SUPPORTED)
                } else {
                    Ok(())
                };
            };
            let access_right = control_info(cmd).map_or(0, |m| m.access_right);
            check_control_flags_and_rights(flags, access_right, admin, nice)
        };
        let misses = [0u32, 0x2080_0a01, 0x2080_0aff, 0x83de_0401, 0x2080_7fff, 0xdead_beef];
        let cmds = METHODS
            .iter()
            .map(|m| m.id)
            .chain(STOCK_ONLY_CONTROL_FLAGS.iter().map(|e| e.0))
            .chain(misses.iter().copied());
        let mut checked = 0usize;
        for cmd in cmds {
            // ControlNode::cache_request takes the 580 size from the method it looked up.
            assert_eq!(control_param_size_for_abi(cmd, false), control_info(cmd).map(|m| m.param_size));
            for (admin, nice) in [(false, false), (false, true), (true, false), (true, true)] {
                assert_eq!(
                    user_control_access_with_caps(cmd, admin, nice, false),
                    two_lookups(cmd, admin, nice),
                    "cmd {cmd:#x} admin {admin} nice {nice}"
                );
                checked += 1;
            }
        }
        assert!(checked > 4 * METHODS.len());
    }

    #[test]
    fn r615_open_control_table_is_strictly_sorted() {
        let tbl = &crate::rmapi::control_table_615::CONTROLS_615;
        assert_eq!(tbl.len(), 1381);
        for w in tbl.windows(2) {
            assert!(w[0].id < w[1].id, "unsorted 615 control table: {:#x} >= {:#x}", w[0].id, w[1].id);
        }
        for entry in tbl.iter() {
            assert_eq!(crate::rmapi::control_table_615::lookup(entry.id), Some(*entry));
        }
    }

    #[test]
    fn abi_615_nvml_power_clock_pcie_sizes_and_closed_security() {
        // High #2: closed GSS-legacy NVML power/clock/LPWR controls skip stale 580 exact sizes
        // on abi=615 while keeping exact 580 sizes on abi=580. The third column holds arbitrary
        // synthetic test sizes (not real 615 struct sizes) exercising the GSS-legacy size bypass.
        let closed_nvml: &[(u32, u32, u32)] = &[
            (0x2080_a612, 11_680, 12_288),   // PMGR_PWR_MONITOR_GET_INFO
            (0x2080_a613, 16_916, 18_432),   // PMGR_PWR_MONITOR_GET_STATUS (power.draw)
            (0x2080_a618, 8_620, 9_216),     // PMGR_PWR_POLICY_GET_INFO
            (0x2080_a619, 172_080, 180_224), // >128 KiB synthetic size (within 2 MiB MAX_PARAMS_615)
            (0x2080_a637, 96_024, 98_304),   // 96 KiB synthetic size
            (0x2080_a0a4, 67_396, 70_656),   // PERF_VPSTATES_GET_INFO (clocks.max.sm)
            (0x2080_a0a7, 14_988, 16_384),   // PERF_PSTATES_GET_INFO
            (0x2080_a0a8, 19_724, 20_480),   // PERF_PSTATES_GET_STATUS
            (0x2080_9019, 10_800, 11_264),   // CLK_CLK_DOMAINS_GET_INFO
            (0x2080_b214, 75_520, 77_824),   // LPWR_FEATURE_PARAMETER_GET
        ];
        let mut srv580 = Server::<8, 64>::new();
        let mut srv615 = Server::<8, 64>::new();
        srv615.set_abi_615(true);
        let caller = Caller {
            owner: 1,
            pid: 100,
            admin: false,
            nice: false,
            gpu_access: 1,
            pinned: false,
        };
        let admin_caller = Caller { admin: true, nice: true, ..caller };
        let mut objs580 = NoObjects;
        let mut objs615 = NoObjects;
        let mut a580 = Alloc { root: 0, parent: 0, new: 0, class: 0x0041, flags: 0 };
        let mut a615 = Alloc { root: 0, parent: 0, new: 0, class: 0x0041, flags: 0 };
        assert_eq!(srv580.alloc(&caller, &mut a580, false, &mut [], &mut objs580), status::OK);
        assert_eq!(srv615.alloc(&caller, &mut a615, false, &mut [], &mut objs615), status::OK);
        let c580 = a580.new;
        let c615 = a615.new;

        for &(cmd, size_580, synth_size_615) in closed_nvml {
            assert_eq!(control_param_size_for_abi(cmd, false), Some(size_580));
            assert_eq!(control_param_size_for_abi(cmd, true), None);
            assert!(synth_size_615 as usize <= crate::rmapi::node::MAX_PARAMS_615);
            // abi=580 accepts 580 size and rejects mismatched size.
            let req580_ok = Control {
                client: c580,
                object: c580,
                cmd,
                flags: 0,
                params_size: size_580,
                pointer_nonnull: true,
            };
            let req580_bad = Control { params_size: synth_size_615, ..req580_ok };
            assert_eq!(srv580.control_plan(&caller, &req580_ok), ControlPlan::Copy(size_580 as usize));
            assert_eq!(srv580.control_plan(&caller, &req580_bad), ControlPlan::Done(status::INVALID_ARGUMENT));

            // abi=615 accepts arbitrary GSS-legacy size (within 2 MiB) and non-root telemetry access.
            let req615_ok = Control {
                client: c615,
                object: c615,
                cmd,
                flags: 0,
                params_size: synth_size_615,
                pointer_nonnull: true,
            };
            assert_eq!(srv615.control_plan(&caller, &req615_ok), ControlPlan::Copy(synth_size_615 as usize));
            assert_eq!(user_control_access_with_caps(cmd, false, false, true), Ok(()));
        }

        // New 615 open PCIe/bus/perf controls have exact 615 sizes.
        assert_eq!(control_param_size_for_abi(0x2080_183c, true), Some(28)); // BUS_GET_PCI_INFO_V2
        assert_eq!(control_param_size_for_abi(0x2080_1823, true), Some(420)); // BUS_GET_INFO_V2
        assert_eq!(control_param_size_for_abi(0x2080_1037, true), Some(6024));
        assert_eq!(user_control_access_with_caps(0x2080_183c, false, false, true), Ok(()));

        // Problems #4, #5, #10: unknown non-GSS commands (`cmd & 0x8000 == 0` absent from the
        // 615 open table and deprecated v1 list, including removed 0x0080_1601) MUST return
        // NOT_SUPPORTED (0x56) to ALL callers including root, and NEVER bypass control_plan.
        for &unknown_non_gss in &[0x2080_01feu32, 0x0080_1601, 0x2080_7777] {
            assert_eq!(
                user_control_access_with_caps(unknown_non_gss, false, false, true),
                Err(status::NOT_SUPPORTED),
                "non-root must get NOT_SUPPORTED for unknown non-GSS {unknown_non_gss:#x}"
            );
            assert_eq!(
                user_control_access_with_caps(unknown_non_gss, true, true, true),
                Err(status::NOT_SUPPORTED),
                "root must get NOT_SUPPORTED for unknown non-GSS {unknown_non_gss:#x}"
            );
            let req = Control {
                client: c615,
                object: c615,
                cmd: unknown_non_gss,
                flags: 0,
                params_size: 16,
                pointer_nonnull: true,
            };
            assert_eq!(
                srv615.control_plan(&caller, &req),
                ControlPlan::Done(status::NOT_SUPPORTED)
            );
            assert_eq!(
                srv615.control_plan(&admin_caller, &req),
                ControlPlan::Done(status::NOT_SUPPORTED)
            );
        }

        // Problem #11: explicit stock 615 RM_GSS_LEGACY_MASK policy (rmapi_gss_legacy_control.c:55-59):
        // - 0xC000 (RM_GSS_LEGACY_MASK_PRIVILEGED): admin-only (0x1b for non-root).
        // - 0x8000 (RM_GSS_LEGACY_MASK_NON_PRIVILEGED): admitted for non-root and admin telemetry.
        for &priv_gss in &[0x2080_c999u32, 0x2080_e9ff, 0x2080_c601, 0x2080_d024, 0x2080_e0af] {
            assert_eq!(
                user_control_access_with_caps(priv_gss, false, false, true),
                Err(status::INSUFFICIENT_PERMISSIONS)
            );
            assert_eq!(user_control_access_with_caps(priv_gss, true, false, true), Ok(()));
        }
        for &nonpriv_gss in &[0x2080_a6ffu32, 0x2080_9999] {
            assert_eq!(user_control_access_with_caps(nonpriv_gss, false, false, true), Ok(()));
            assert_eq!(user_control_access_with_caps(nonpriv_gss, true, false, true), Ok(()));
        }

        // Problem #3 (both ABIs): all 5 stock RS_ACCESS_NICE controls require CAP_SYS_NICE or admin.
        for &nice_cmd in &[0x2080_1115u32, 0xa06c_0107, 0xa06c_0110, 0xa06f_0109, 0xa06f_0111] {
            for &is_615 in &[false, true] {
                assert_eq!(
                    user_control_access_with_caps(nice_cmd, false, false, is_615),
                    Err(status::INSUFFICIENT_PERMISSIONS),
                    "non-root without CAP_SYS_NICE must get 0x1b on {nice_cmd:#x} (is_615={is_615})"
                );
                assert_eq!(
                    user_control_access_with_caps(nice_cmd, false, true, is_615),
                    Ok(()),
                    "non-root with CAP_SYS_NICE must pass on {nice_cmd:#x} (is_615={is_615})"
                );
                assert_eq!(
                    user_control_access_with_caps(nice_cmd, true, false, is_615),
                    Ok(()),
                    "admin must pass on {nice_cmd:#x} (is_615={is_615})"
                );
            }
        }

        // Problem #12 (both ABIs): RMCTRL_FLAGS_RM_TEST_ONLY_CODE (0x100000) returns
        // NV_ERR_TEST_ONLY_CODE_NOT_ENABLED (0x7e) for both non-root and admin.
        for &test_only_615 in &[
            0x2080_01a9u32, 0x2080_01aa, 0x2080_01ac, 0x2080_01ad,
            0x2080_123e, 0x0080_1801, 0x2080_1353, 0x2080_01e8,
        ] {
            assert_eq!(
                user_control_access_with_caps(test_only_615, false, false, true),
                Err(status::TEST_ONLY_CODE_NOT_ENABLED),
                "615 non-root must get 0x7e on test-only {test_only_615:#x}"
            );
            assert_eq!(
                user_control_access_with_caps(test_only_615, true, true, true),
                Err(status::TEST_ONLY_CODE_NOT_ENABLED),
                "615 admin must get 0x7e on test-only {test_only_615:#x}"
            );
        }
        for &test_only_580 in &[0x2080_01a9u32, 0x2080_1353, 0x2080_01e8] {
            assert_eq!(
                user_control_access_with_caps(test_only_580, true, true, false),
                Err(status::TEST_ONLY_CODE_NOT_ENABLED),
                "580 admin must get 0x7e on test-only {test_only_580:#x}"
            );
        }

        // Newly caught 615 open privileged / kernel-only controls enforce exact 615.71.09 flags.
        for &priv_open in &[0x0073_02b2u32, 0x0073_1391, 0x00de_0002, 0x208f_051b, 0x0073_0161] {
            assert_eq!(
                user_control_access_with_caps(priv_open, false, false, true),
                Err(status::INSUFFICIENT_PERMISSIONS)
            );
            assert_eq!(user_control_access_with_caps(priv_open, true, false, true), Ok(()));
        }
        assert_eq!(
            user_control_access_with_caps(0x0073_138f, true, true, true),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        // 0x906f_0102 became NON_PRIVILEGED in 615.
        assert_eq!(user_control_access_with_caps(0x906f_0102, false, false, true), Ok(()));

        // Problem #13: V1-to-V2 privilege gate returns Err(st) (not cache bypass) when target
        // V2 control is denied, and admits normal V2 targets like BUS_GET_INFO_V2 / FB_GET_INFO_V2.
        for &ok_v2 in &[0x2080_1823u32, 0x2080_1303, 0x2080_0102, 0x2080_1228] {
            assert_eq!(v2_translated_control_access(ok_v2, false, false, false), Ok(()));
            assert_eq!(v2_translated_control_access(ok_v2, false, false, true), Ok(()));
        }
        assert_eq!(
            v2_translated_control_access(0x2080_01ec, false, false, true),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        assert_eq!(
            v2_translated_control_access(0x2080_1115, false, false, true),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        assert_eq!(v2_translated_control_access(0x2080_1115, false, true, true), Ok(()));
        assert_eq!(
            v2_translated_control_access(0x2080_01a9, true, true, true),
            Err(status::TEST_ONLY_CODE_NOT_ENABLED)
        );
        assert_eq!(
            v2_translated_control_access(0x2080_01fe, true, true, true),
            Err(status::NOT_SUPPORTED)
        );
    }

    #[test]
    fn abi_615_param_size_and_privilege_switching() {
        // Param sizes switch cleanly between 580 and 615.
        assert_eq!(control_param_size_for_abi(0x0000_0104, false), Some(152));
        assert_eq!(control_param_size_for_abi(0x0000_0104, true), Some(156));
        assert_eq!(control_param_size_for_abi(0x2080_0102, false), Some(564));
        assert_eq!(control_param_size_for_abi(0x2080_0102, true), Some(580));
        assert_eq!(control_param_size_for_abi(0x2080_0110, false), Some(132));
        assert_eq!(control_param_size_for_abi(0x2080_0110, true), Some(68));
        assert_eq!(control_param_size_for_abi(0x2080_121b, false), Some(9240));
        assert_eq!(control_param_size_for_abi(0x2080_121b, true), Some(10264));
        assert_eq!(control_param_size_for_abi(0x2080_1228, false), Some(488));
        assert_eq!(control_param_size_for_abi(0x2080_1228, true), Some(528));
        assert_eq!(control_param_size_for_abi(0x0080_1110, false), Some(488));
        assert_eq!(control_param_size_for_abi(0x0080_1110, true), Some(528));
        assert_eq!(control_param_size_for_abi(0x2080_1112, false), Some(3212));
        assert_eq!(control_param_size_for_abi(0x2080_1112, true), Some(3340));

        // 0x2080_2a0c, 0x2080_1361, 0x2080_1362: PRIVILEGED on 580, NON_PRIVILEGED on 615.
        for &cmd in &[0x2080_1361u32, 0x2080_1362, 0x2080_2a0c] {
            assert_eq!(
                user_control_access_for_abi(cmd, false, false),
                Err(status::INSUFFICIENT_PERMISSIONS)
            );
            assert_eq!(user_control_access_for_abi(cmd, false, true), Ok(()));
        }

        // 0x2080_0bxx internal range rejected on 615 even for admin.
        assert_eq!(
            user_control_access_for_abi(0x2080_0b07, true, true),
            Err(status::NOT_SUPPORTED)
        );
        // New 615 kernel-only control refused for admin; new privileged control requires admin.
        assert_eq!(
            user_control_access_for_abi(0x2080_01fb, true, true),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        assert_eq!(
            user_control_access_for_abi(0x2080_01ec, false, true),
            Err(status::INSUFFICIENT_PERMISSIONS)
        );
        assert_eq!(user_control_access_for_abi(0x2080_01ec, true, true), Ok(()));
    }

    #[test]
    fn abi_615_server_build_version_and_control_plan_switching() {
        use super::client::tests::Table;
        struct StubObjects;
        impl Objects for StubObjects {
            fn construct(
                &mut self,
                _: &ObjectRef,
                _: &'static ResourceDescriptor,
                _: &mut [u8],
                _: &Scope,
            ) -> NvStatus {
                status::OK
            }
            fn destruct(&mut self, _: &ObjectRef) {}
            fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
                status::NOT_SUPPORTED
            }
            fn client_control(&mut self, _: u32, cmd: u32, params: &mut [u8]) -> NvStatus {
                if cmd == 0x0000_0104 && params.len() >= 152 {
                    params[0] = 0x11;
                    status::OK
                } else {
                    status::NOT_SUPPORTED
                }
            }
        }
        let caller = Caller {
            owner: 7,
            pid: 0,
            admin: false,
            nice: false,
            gpu_access: 0,
            pinned: false,
        };
        let sys = Table {
            probed: &[],
            attached: &[],
            imex: 0,
        };
        let mut srv = Server::<4, 16>::new();
        let mut objs = StubObjects;
        let mut alloc = Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x0041,
            flags: 0,
        };
        assert_eq!(srv.alloc(&caller, &mut alloc, false, &mut [], &mut objs), status::OK);
        let h_client = alloc.new;
        let mut writes = UserWrites::default();

        // 580 default: 0x0000_013e returns 580.178.04, 0x0000_0104 expects 152B.
        assert!(!srv.is_abi_615());
        let mut v2 = [0u8; 1032];
        let req_v2 = Control {
            client: h_client,
            object: h_client,
            cmd: client::CMD_BUILD_VERSION_V2,
            flags: 0,
            params_size: 1032,
            pointer_nonnull: true,
        };
        assert_eq!(srv.control(&caller, &req_v2, &mut v2, &sys, &mut objs, &mut writes), status::OK);
        assert_eq!(&v2[..11], b"580.178.04\0");

        let req_104_580 = Control {
            client: h_client,
            object: h_client,
            cmd: 0x0000_0104,
            flags: 0,
            params_size: 152,
            pointer_nonnull: true,
        };
        assert_eq!(srv.control_plan(&caller, &req_104_580), ControlPlan::Copy(152));

        // Switch to 615: 0x0000_013e and 0x0000_0101 return 615.71.09, 0x0000_0104 expects 156B
        // and zeroes bytes 152..156.
        srv.set_abi_615(true);
        assert!(srv.is_abi_615());
        v2.fill(0);
        assert_eq!(srv.control(&caller, &req_v2, &mut v2, &sys, &mut objs, &mut writes), status::OK);
        assert_eq!(&v2[..10], b"615.71.09\0");

        let mut v1 = [0u8; 40];
        let req_v1 = Control {
            client: h_client,
            object: h_client,
            cmd: client::CMD_BUILD_VERSION,
            flags: 0,
            params_size: 40,
            pointer_nonnull: true,
        };
        assert_eq!(srv.control(&caller, &req_v1, &mut v1, &sys, &mut objs, &mut writes), status::OK);
        assert_eq!(u32::from_le_bytes([v1[0], v1[1], v1[2], v1[3]]) as usize, crate::rmapi::gsp_route::TITLE_615_Z.len());

        assert_eq!(srv.control_plan(&caller, &req_104_580), ControlPlan::Done(status::INVALID_ARGUMENT));
        let req_104_615 = Control {
            params_size: 156,
            ..req_104_580
        };
        assert_eq!(srv.control_plan(&caller, &req_104_615), ControlPlan::Copy(156));
        let mut p156 = [0xaau8; 156];
        assert_eq!(srv.control(&caller, &req_104_615, &mut p156, &sys, &mut objs, &mut writes), status::OK);
        assert_eq!(p156[0], 0x11);
        assert_eq!(&p156[152..156], &[0, 0, 0, 0]);
    }
}
