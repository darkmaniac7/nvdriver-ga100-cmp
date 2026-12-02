//! Host tests of the handle database that do not need the oracle record.
use super::client::tests::Table;
use super::client::UserWrites;
use super::control_table::ControlMethod;
use super::server::*;
use super::status;
use crate::resources::{self, ResourceDescriptor};
use nv_rs_abi::NvStatus;
extern crate std;
use std::vec::Vec;

/// Constructs every class, so that trees the first slice cannot build yet can be used to
/// exercise the destruction order.
struct AnyClass {
    destroyed: Vec<u32>,
}
impl Objects for AnyClass {
    fn construct(
        &mut self,
        _: &ObjectRef,
        _: &'static ResourceDescriptor,
        _: &mut [u8],
        _: &Scope,
    ) -> NvStatus {
        status::OK
    }
    fn destruct(&mut self, object: &ObjectRef) {
        self.destroyed.push(object.handle);
    }
    fn control(&mut self, _: &ObjectRef, _: &ControlMethod, _: &mut [u8]) -> NvStatus {
        status::NOT_SUPPORTED
    }
}

const CALLER: Caller = Caller {
    owner: 7,
    pid: 0,
    admin: false,
    nice: false,
    gpu_access: 0,
    pinned: false,
};
const EMPTY: Table = Table {
    probed: &[],
    attached: &[],
    imex: 0,
};

fn client<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    objects: &mut AnyClass,
) -> u32 {
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], objects),
        status::OK
    );
    request.new
}

fn child<const C: usize, const R: usize>(
    server: &mut Server<C, R>,
    objects: &mut AnyClass,
    root: u32,
    parent: u32,
    handle: u32,
    class: u32,
) -> NvStatus {
    let size = resources::parameter_size(class, true).unwrap() as usize;
    let mut params = std::vec![0u8; size];
    let mut request = Alloc {
        root,
        parent,
        new: handle,
        class,
        flags: 0,
    };
    server.alloc(&CALLER, &mut request, true, &mut params, objects)
}

/// The tree of the workload's context: device, subdevice, a VA space, a channel group with
/// a context share and two channels carrying engine objects, and memory.
fn workload_tree(server: &mut Server<4, 64>, objects: &mut AnyClass) -> (u32, Vec<Node>) {
    let root = client(server, objects);
    let nodes: Vec<Node> = [
        (root, 0x100, 0x80),
        (0x100, 0x101, 0x2080),
        (0x100, 0x110, 0x90f1),
        (0x100, 0x120, 0x40),
        (0x100, 0x121, 0x3e),
        (0x100, 0x130, 0xa06c),
        (0x130, 0x131, 0x9067),
        (0x130, 0x140, 0xc36f),
        (0x140, 0x141, 0xc3c0),
        (0x140, 0x142, 0xc3b5),
        (0x130, 0x150, 0xc36f),
        (0x150, 0x151, 0xc3b5),
        (0x100, 0x160, 0xa06c),
        (0x160, 0x161, 0xc36f),
        (0x101, 0x170, 0xc361),
    ]
    .into_iter()
    .map(|(parent, handle, class)| {
        assert_eq!(
            child(server, objects, root, parent, handle, class),
            status::OK,
            "{handle:#x}"
        );
        let descriptor = resources::lookup(class).unwrap();
        Node {
            parent,
            handle,
            key: (descriptor.internal_class, handle),
            high: descriptor.free_priority != 0,
        }
    })
    .collect();
    (root, nodes)
}

#[derive(Clone, Copy)]
struct Node {
    parent: u32,
    handle: u32,
    key: (u32, u32),
    high: bool,
}

/// The public algorithm written out directly: clientUpdatePendingFreeList (prepend the
/// target, then recurse into its children in child-map order with bMove) and
/// rmclientPostProcessPendingFreeList (each high-priority entry, in list order up to the
/// freed target, is updated again).
fn reference_order(nodes: &[Node], target: u32, target_is_client: bool) -> Vec<u32> {
    fn update(nodes: &[Node], list: &mut Vec<u32>, handle: u32) {
        list.retain(|entry| *entry != handle);
        list.insert(0, handle);
        let mut children: Vec<&Node> = nodes.iter().filter(|node| node.parent == handle).collect();
        children.sort_by_key(|node| node.key);
        for node in children {
            update(nodes, list, node.handle);
        }
    }
    let mut list = Vec::new();
    update(nodes, &mut list, target);
    let snapshot = list.clone();
    for handle in snapshot {
        if handle == target {
            break;
        }
        if nodes.iter().any(|node| node.handle == handle && node.high) {
            update(nodes, &mut list, handle);
        }
    }
    if target_is_client {
        list.retain(|entry| *entry != target);
    }
    list
}

#[test]
fn destruction_order_follows_the_pending_free_list() {
    for target in [0x100u32, 0x130, 0x140, 0x101, 0] {
        let mut server = std::boxed::Box::new(Server::<4, 64>::new());
        let mut objects = AnyClass {
            destroyed: Vec::new(),
        };
        let (root, nodes) = workload_tree(&mut server, &mut objects);
        let (handle, whole_client) = if target == 0 {
            (root, true)
        } else {
            (target, false)
        };
        let freed = server.free(&CALLER, root, handle, &mut objects);
        assert_eq!(freed.status, status::OK);
        assert_eq!(freed.client, whole_client);
        let mut expected = reference_order(&nodes, handle, whole_client);
        if whole_client {
            expected.push(root);
        }
        assert_eq!(objects.destroyed, expected, "target {target:#x}");
        if whole_client {
            assert_eq!((server.client_count(), server.resource_count()), (0, 0));
        } else {
            assert!(server.object(root, handle).is_none());
            assert_eq!(server.resource_count(), nodes.len() - expected.len());
        }
    }
}

#[test]
fn channels_and_groups_go_before_everything_else_of_a_client() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let (root, _) = workload_tree(&mut server, &mut objects);
    server.free(&CALLER, root, root, &mut objects);
    let position = |handle: u32| objects.destroyed.iter().position(|h| *h == handle).unwrap();
    // freePriority 1: 0xa06c and 0xc36f. Engine objects go with their channel.
    for early in [
        0x130, 0x140, 0x141, 0x142, 0x150, 0x151, 0x160, 0x161, 0x131,
    ] {
        for late in [0x100, 0x101, 0x110, 0x120, 0x121, 0x170] {
            assert!(position(early) < position(late), "{early:#x} {late:#x}");
        }
    }
    assert!(position(0x141) < position(0x140) && position(0x140) < position(0x130));
    assert_eq!(*objects.destroyed.last().unwrap(), root);
}

#[test]
fn closing_a_file_frees_only_its_clients() {
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let first = client(&mut server, &mut objects);
    let other = Caller {
        owner: 8,
        pid: 0,
        admin: false,
        nice: false,
        gpu_access: 0,
        pinned: false,
    };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&other, &mut request, false, &mut [], &mut objects),
        status::OK
    );
    assert_eq!(
        child(&mut server, &mut objects, first, first, 0, 0xcb33),
        status::OK
    );
    assert_eq!(server.close_owner(7, &mut objects), 1);
    assert!(!server.client_exists(first));
    assert!(server.client_exists(request.new));
    assert_eq!(server.resource_count(), 0);
    assert_eq!(server.close_owner(7, &mut objects), 0);
}

#[test]
fn owner_clients_from_walks_every_client_of_an_owner() {
    let mut server = std::boxed::Box::new(Server::<48, 8>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let other = Caller { owner: 8, ..CALLER };
    let mut mine = Vec::new();
    for i in 0..45 {
        let caller = if i % 4 == 3 { &other } else { &CALLER };
        let mut request = Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(server.alloc(caller, &mut request, false, &mut [], &mut objects), status::OK);
        if caller.owner == 7 {
            mine.push(request.new);
        }
    }
    assert!(mine.len() > 32);
    let mut seen = Vec::new();
    let mut buf = [0u32; 32];
    let mut from = 0usize;
    loop {
        let (count, next) = server.owner_clients_from(7, from, &mut buf);
        seen.extend_from_slice(&buf[..count]);
        if next <= from || count < buf.len() {
            break;
        }
        from = next;
    }
    seen.sort_unstable();
    mine.sort_unstable();
    assert_eq!(seen, mine);
}

#[test]
fn user_ioctl_privilege_rules_match_stock() {
    let st = |r: Result<(), NvStatus>| r.map_err(|e| e.0);
    // INTERNAL controls: NOT_SUPPORTED even for root (control.c:799-803).
    for cmd in [0x2080_0a71, 0x2080_0a72, 0x2080_0ab5, 0xc36f_0301, 0xb0cc_0204] {
        assert_eq!(st(user_control_access(cmd, true)), Err(status::NOT_SUPPORTED.0), "{cmd:#x}");
    }
    // Unknown commands in the internal ranges.
    assert_eq!(st(user_control_access(0x2080_0aff, true)), Err(status::NOT_SUPPORTED.0));
    // Kernel-privileged: refused for root too.
    for cmd in [0x2080_182e, 0xa06c_010a, 0x0041_0122] {
        assert_eq!(
            st(user_control_access(cmd, true)),
            Err(status::INSUFFICIENT_PERMISSIONS.0),
            "{cmd:#x}"
        );
    }
    // PRIVILEGED: admin only.
    for cmd in [0x0080_1813, 0x0041_0103] {
        assert_eq!(st(user_control_access(cmd, false)), Err(status::INSUFFICIENT_PERMISSIONS.0));
        assert_eq!(st(user_control_access(cmd, true)), Ok(()));
    }
    // What libcuda / nvidia-smi use stays open; deprecated v1 forms and NULL commands too.
    for cmd in [
        0x2080_0102, 0x2080_0110, 0x0080_170d, 0xc36f_0108, 0x2080_1303, 0x2080_1218,
        0x2080_0101, 0x2080_1802, 0x0080_1b01, 0x2080_0000,
    ] {
        assert_eq!(st(user_control_access(cmd, false)), Ok(()), "{cmd:#x}");
    }
    // Classes: 0xc2 NV01_MEMORY_LOCAL_PHYSICAL is RS_FLAGS_ALLOC_PRIVILEGED.
    assert_eq!(st(user_alloc_access(0xc2, false)), Err(status::INSUFFICIENT_PERMISSIONS.0));
    assert_eq!(st(user_alloc_access(0xc2, true)), Ok(()));
    assert_eq!(st(user_alloc_access(0x50, false)), Err(status::INSUFFICIENT_PERMISSIONS.0));
    assert_eq!(st(user_alloc_access(0x90, true)), Err(status::INVALID_CLASS.0));
    assert_eq!(st(user_alloc_access(0xdead, true)), Err(status::INVALID_CLASS.0));
    for class in [0x41, 0x80, 0x2080, 0x40, 0x3e, 0x71, 0x90f1, 0xa06c, 0xc56f, 0xc6c0, 0xc6b5, 0x79] {
        assert_eq!(st(user_alloc_access(class, false)), Ok(()), "{class:#x}");
    }
}

#[test]
fn dup_from_another_file_needs_a_share_policy() {
    use super::client::SharePolicy;
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let a = client(&mut server, &mut objects);
    assert_eq!(child(&mut server, &mut objects, a, a, 0xcafe_0001, 0xcb33), status::OK);
    let other = Caller { owner: 8, ..CALLER };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(server.alloc(&other, &mut request, false, &mut [], &mut objects), status::OK);
    let b = request.new;
    let dup = |server: &mut Server<4, 64>, caller: &Caller, dst: u32| {
        let mut handle = 0u32;
        let r = server.dup_resource(caller, dst, dst, &mut handle, a, 0xcafe_0001);
        r.map(|_| ()).map_err(|e| e.0)
    };
    // Same file: always allowed.
    assert_eq!(dup(&mut server, &CALLER, a), Ok(()));
    // Another file, no identities, no policy: refused (stock: rsAccessCheckRights).
    assert_eq!(dup(&mut server, &other, b), Err(status::INSUFFICIENT_PERMISSIONS.0));
    // Unknown source client.
    let mut h = 0;
    assert_eq!(
        server.dup_resource(&other, b, b, &mut h, 0xc1d0_dead, 1).map(|_| ()).map_err(|e| e.0),
        Err(status::INVALID_CLIENT.0)
    );
    // Default inherited policy: same process.
    server.set_client_identity(a, Some(CallerIdentity { euid: 1000, tgid: 100 }));
    server.set_client_identity(b, Some(CallerIdentity { euid: 1000, tgid: 100 }));
    assert_eq!(dup(&mut server, &other, b), Ok(()));
    server.set_client_identity(b, Some(CallerIdentity { euid: 1001, tgid: 200 }));
    assert_eq!(dup(&mut server, &other, b), Err(status::INSUFFICIENT_PERMISSIONS.0));
    let share = |kind: u16, target: u32, action: u8| SharePolicy {
        target,
        access_mask: ACCESS_DUP_OBJECT,
        kind,
        action,
    };
    // OS security token: euid (or pid) must match.
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(2, 0, 0)), status::OK);
    assert_eq!(dup(&mut server, &other, b), Err(status::INSUFFICIENT_PERMISSIONS.0));
    server.set_client_identity(b, Some(CallerIdentity { euid: 1000, tgid: 200 }));
    assert_eq!(dup(&mut server, &other, b), Ok(()));
    // CLIENT policy replaces the list (no COMPOSE) and names one destination client.
    server.set_client_identity(b, Some(CallerIdentity { euid: 1001, tgid: 200 }));
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(3, b, 0)), status::OK);
    assert_eq!(dup(&mut server, &other, b), Ok(()));
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(3, b, 1)), status::OK);
    assert_eq!(dup(&mut server, &other, b), Err(status::INSUFFICIENT_PERMISSIONS.0));
    // Non-COMPOSE revoke clears unrelated grants on the same object; composed full revoke
    // releases its slot so the share table never leaks entries.
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(3, b, 0)), status::OK);
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(1, 0, 4)), status::OK);
    assert_eq!(server.share_count(), 2);
    // Composed revoke of ALL frees its slot while leaving the CLIENT grant intact.
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(1, 0, 5)), status::OK);
    assert_eq!(server.share_count(), 1);
    assert_eq!(dup(&mut server, &other, b), Ok(()));
    // Non-COMPOSE revoke clears the object's entire policy list, revoking CLIENT too.
    assert_eq!(server.share_resource(a, 0xcafe_0001, &share(1, 0, 1)), status::OK);
    assert_eq!(server.share_count(), 0);
    assert_eq!(dup(&mut server, &other, b), Err(status::INSUFFICIENT_PERMISSIONS.0));
    // ALL policy on the client root covers its objects; freeing the object drops it.
    assert_eq!(server.share_resource(a, a, &share(1, 0, 0)), status::OK);
    assert_eq!(dup(&mut server, &other, b), Ok(()));
    assert_eq!(server.share_resource(a, a, &share(9, 0, 0)), status::INVALID_ARGUMENT);
}

/// A policy recorded on an object this server does not hold (a GSP-routed handle) lives only
/// as long as that object: `forget_object_shares` drops it when the object is freed, and
/// `forget_unrouted_shares` drops whatever a purge left with no object behind it. Neither
/// touches a client root's policy or one on a live local object, and a later object reusing
/// the handle starts with no grant (stock frees the list with the `RsResourceRef`).
#[test]
fn share_policies_of_an_object_freed_elsewhere_do_not_outlive_it() {
    use super::client::SharePolicy;
    let mut server = std::boxed::Box::new(Server::<4, 64>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    let a = client(&mut server, &mut objects);
    assert_eq!(child(&mut server, &mut objects, a, a, 0xcafe_0001, 0xcb33), status::OK);
    let other = Caller { owner: 8, ..CALLER };
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(server.alloc(&other, &mut request, false, &mut [], &mut objects), status::OK);
    let b = request.new;
    server.set_client_identity(a, Some(CallerIdentity { euid: 1000, tgid: 100 }));
    server.set_client_identity(b, Some(CallerIdentity { euid: 1001, tgid: 200 }));
    let all = SharePolicy {
        target: 0,
        access_mask: ACCESS_DUP_OBJECT,
        kind: 1,
        action: 0,
    };
    // Routed handles (not resources of this server), a live local object and the client root.
    let (routed_x, routed_y, local) = (0x5c00_0040u32, 0x5c00_0041u32, 0xcafe_0001u32);
    for object in [routed_x, routed_y, local, a] {
        assert_eq!(server.share_resource(a, object, &all), status::OK);
    }
    assert_eq!(server.share_count(), 4);
    assert!(server.may_dup(&other, a, routed_x, b));

    // The routed object is freed: its policy goes; a later object on the handle is not shared.
    server.forget_object_shares(a, routed_x);
    assert_eq!(server.share_count(), 3);
    assert!(server.may_dup(&other, a, routed_y, b));
    // (Revoke the client root's grant for a moment, so only a per-object policy could allow it.)
    assert_eq!(server.share_resource(a, a, &SharePolicy { action: 1, ..all }), status::OK);
    assert!(!server.may_dup(&other, a, routed_x, b), "a reused handle inherited a dead policy");
    assert_eq!(server.share_resource(a, a, &all), status::OK);
    // A client root's policies stay with the client.
    server.forget_object_shares(a, a);
    assert_eq!(server.share_count(), 3);

    // A purge: only the policy whose object neither the server nor the routes still know goes.
    server.forget_unrouted_shares(|_, object| object == routed_y);
    assert_eq!(server.share_count(), 3);
    server.forget_unrouted_shares(|_, _| false);
    assert_eq!(server.share_count(), 2, "the local object and the client root keep theirs");
    assert!(server.may_dup(&other, a, local, b));
}

#[test]
fn object_table_without_classes_has_only_the_client() {
    let mut server = std::boxed::Box::new(Server::<2, 4>::new());
    let mut request = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: 0x41,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&CALLER, &mut request, false, &mut [], &mut NoObjects),
        status::OK
    );
    let root = request.new;
    let mut device = Alloc {
        root,
        parent: root,
        new: 0,
        class: 0x80,
        flags: 0,
    };
    let mut params = [0u8; 56];
    assert_eq!(
        server.alloc(&CALLER, &mut device, true, &mut params, &mut NoObjects),
        status::NOT_SUPPORTED
    );
    // The handle was assigned before the constructor ran, as in the original.
    assert_eq!(device.new, RESOURCE_HANDLE_BASE);
    assert_eq!(server.resource_count(), 0);
    // A client command without a body, and a full client table.
    let control = Control {
        client: root,
        object: root,
        cmd: 0xd01,
        flags: 0,
        params_size: 12,
        pointer_nonnull: true,
    };
    assert_eq!(
        server.control_plan(&CALLER, &control),
        ControlPlan::Copy(12)
    );
    assert_eq!(
        server.control(
            &CALLER,
            &control,
            &mut [0; 12],
            &EMPTY,
            &mut NoObjects,
            &mut UserWrites::default()
        ),
        status::NOT_SUPPORTED
    );
    let mut second = request;
    second.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut second, false, &mut [], &mut NoObjects),
        status::OK
    );
    let mut third = request;
    third.new = 0;
    assert_eq!(
        server.alloc(&CALLER, &mut third, false, &mut [], &mut NoObjects),
        status::INSUFFICIENT_RESOURCES
    );
}

#[test]
fn control_table_lookup() {
    let probed = control_info(0x214).unwrap();
    assert_eq!(
        (probed.param_size, probed.flags, probed.handler),
        (384, 0x109, 19633)
    );
    assert_eq!(control_info(0x20800102).unwrap().param_size, 564);
    assert!(control_info(0x2ff).is_none());
    assert!(control_info(0x101).is_none());
    assert!(is_null_command(0x20800000) && !is_null_command(0x101));
}

#[test]
fn kernel_scrub_client_handles_cannot_be_named_or_generated() {
    let mut server = std::boxed::Box::new(Server::<4, 8>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    for handle in [KERNEL_SCRUB_CLIENT_FIRST, 0xc1e0_5c17, KERNEL_SCRUB_CLIENT_LAST] {
        assert!(is_kernel_scrub_client(handle));
        let mut request = Alloc {
            root: handle,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
            status::INSERT_DUPLICATE_NAME
        );
        assert!(!server.client_exists(handle));
    }
    // Neighbours of the range stay usable.
    for handle in [KERNEL_SCRUB_CLIENT_FIRST - 1, KERNEL_SCRUB_CLIENT_LAST + 1] {
        assert!(!is_kernel_scrub_client(handle));
        let mut request = Alloc {
            root: handle,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
            status::OK
        );
        assert_eq!(request.new, handle);
    }
    // Generated handles keep the CLIENT_HANDLE_BASE prefix.
    let generated = client(&mut server, &mut objects);
    assert_eq!(generated & !CLIENT_INDEX_MASK, CLIENT_HANDLE_BASE);
    assert!(!is_kernel_scrub_client(generated));
    assert!(!is_kernel_ce_pt_client(generated));
}

#[test]
fn kernel_ce_pt_client_handles_cannot_be_named_or_generated() {
    let mut server = std::boxed::Box::new(Server::<4, 8>::new());
    let mut objects = AnyClass {
        destroyed: Vec::new(),
    };
    for handle in [KERNEL_CE_PT_CLIENT_FIRST, 0xc1e0_7017, KERNEL_CE_PT_CLIENT_LAST] {
        assert!(is_kernel_ce_pt_client(handle));
        let mut request = Alloc {
            root: handle,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
            status::INSERT_DUPLICATE_NAME
        );
        assert!(!server.client_exists(handle));
    }
    // Neighbours of the CE PT range stay usable.
    for handle in [KERNEL_CE_PT_CLIENT_FIRST - 1, KERNEL_CE_PT_CLIENT_LAST + 1] {
        assert!(!is_kernel_ce_pt_client(handle));
        let mut request = Alloc {
            root: handle,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        assert_eq!(
            server.alloc(&CALLER, &mut request, false, &mut [], &mut objects),
            status::OK
        );
        assert_eq!(request.new, handle);
    }
    let generated = client(&mut server, &mut objects);
    assert_eq!(generated & !CLIENT_INDEX_MASK, CLIENT_HANDLE_BASE);
    assert!(!is_kernel_ce_pt_client(generated));
}

#[test]
fn client_pid_records_creator_tgid() {
    let mut server: Server<4, 8> = Server::new();
    let creator = Caller {
        owner: 10,
        pid: 4242,
        admin: false,
        nice: false,
        gpu_access: 0,
        pinned: false,
    };
    let mut req = Alloc {
        root: 0,
        parent: 0,
        new: 0,
        class: ROOT_CLASS,
        flags: 0,
    };
    assert_eq!(
        server.alloc(&creator, &mut req, false, &mut [], &mut NoObjects),
        status::OK
    );
    assert_eq!(server.client_pid(req.new), Some(4242));
    assert_eq!(server.client_pid(0xdead_beef), None);
}
