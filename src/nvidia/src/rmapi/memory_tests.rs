//! Replays the record of the original's memory-object paths
//! (`tools/check_rmapi_memory_binary.py`, `target/rmapi/original-rmapi-memory.txt`) against
//! the node. Compared with no mask: every status, every reply byte of the escape block and
//! of the parameter block, the destruction order, and every call the original makes to the
//! open kernel interface layer (the `os` lines: page allocation and release, kernel and
//! user mappings, the mapping context handed to the file, pinning of user pages), in order
//! and with its arguments, and whether a request reached the cache-flush registers
//! (`touched`).
//!
//! Not compared: the diagnostics column, the `purged` count (the node has no OS events
//! yet), and the stage lines in front of each case (they build the original's heap; their
//! page allocations only advance the fixture's allocation counter, which the test provider
//! follows so that the fabricated addresses agree).
//!
//! The provider answers a video memory mapping with NO_MEMORY: that is what the original
//! answers in the oracle's fixture, which has no BAR1 address space.
use super::client::UserWrites;
use super::escape;
use super::gpu::GpuFacts;
use super::memory::{MappingContext, OsMemory, OsToken, VideoRegion};
use super::node::{Call, ControlNode, Step};
use super::server::Caller;
use super::status;
use super::system::Gpu;
use nv_rs_abi::{CardInfo, NvStatus, PciInfo};
extern crate std;
use std::{boxed::Box, collections::BTreeMap, format, string::String, vec::Vec};

type Node = ControlNode<8, 256>;

fn hex(text: &str) -> Vec<u8> {
    if text == "-" {
        return Vec::new();
    }
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
        .collect()
}
fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}

/// The fixture's operating system: allocation n gets the address 0x100000000 +
/// 0x10000000 * n, and every call is written down in the record's own form.
#[derive(Default)]
struct Recorder {
    next: u64,
    bytes: BTreeMap<u64, u64>,
    events: Vec<String>,
    flushes: usize,
    last_flush_tag: u32,
    quarantined_pages: u64,
    fail_flush: bool,
    context_status: u32,
    lock_status: u32,
}

impl Recorder {
    fn base(token: OsToken) -> u64 {
        0x1_0000_0000 + 0x1000_0000 * token
    }
}

impl OsMemory for Recorder {
    fn alloc_pages(
        &mut self,
        _: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.bytes.insert(token, count * 0x1000);
        self.events.push(format!(
            "os alloc-pages {count:x} {page:x} {} {cache:x} 1 0 {:x} = {token:x}",
            u8::from(contiguous),
            node as u32
        ));
        Ok(token)
    }
    fn free_pages(&mut self, _: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32) {
        self.bytes.remove(&pages);
        self.events.push(format!(
            "os free-pages {pages:x} {count:x} {} {cache:x}",
            u8::from(contiguous)
        ));
    }
    fn kernel_map(&mut self, _: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
        self.events
            .push(format!("os kernel-map {pages:x} 0 0 {size:x}"));
        Ok(())
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {
        self.events.push("os kernel-unmap".into());
    }
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus> {
        let address = Self::base(pages) + page_index * 0x1000 + u64::from(page_offset);
        self.events.push(format!(
            "os user-map {pages:x} {page_index:x} {page_offset:x} {size:x} {protection:x} = {address:x}"
        ));
        Ok(address)
    }
    fn user_unmap(&mut self, pages: OsToken, address: u64) {
        self.events
            .push(format!("os user-unmap {pages:x} {address:x}"));
    }
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
        let base = Self::base(pages);
        let found = self
            .bytes
            .get(&pages)
            .filter(|bytes| {
                address >= base
                    && address - base < **bytes
                    && (address - base).is_multiple_of(0x1000)
            })
            .map(|_| (address - base) / 0x1000);
        self.events.push(match found {
            Some(page) => format!("os match-offset {address:x} = {page:x}"),
            None => format!("os match-offset {address:x} = -"),
        });
        found
    }
    fn add_context(&mut self, context: &MappingContext) -> NvStatus {
        self.events.push(format!(
            "os context ctl {:x} {:x} {:x} {:x} {:x} {:x} {:x} 0 0 0 1 {:x} - {:x}:{:x}",
            context.descriptor as u32,
            context.protection,
            context.pages,
            context.page_index,
            context.address,
            context.size,
            context.offset,
            context.caching,
            context.area_base,
            context.area_size
        ));
        NvStatus(self.context_status)
    }
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus> {
        let token = self.next;
        self.next += 1;
        self.events.push(format!(
            "os lock-user-pages {address:x} {count:x} {} = {token:x}",
            u8::from(writable)
        ));
        if self.lock_status != 0 {
            return Err(NvStatus(self.lock_status));
        }
        Ok(token)
    }
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool) {
        self.events.push(format!(
            "os unlock-user-pages {lock:x} {count:x} {}",
            u8::from(writable)
        ));
    }
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        self.events.push("os lookup-user-io".into());
        status::INVALID_ADDRESS
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus> {
        self.bytes.insert(lock, count * 0x1000);
        self.events.push(format!(
            "os register-user-pages {lock:x} {count:x} 0 {}",
            u8::from(unprotected)
        ));
        Ok(lock)
    }
    fn unregister_user_pages(&mut self, _: u32, pages: OsToken, count: u64) {
        self.bytes.remove(&pages);
        self.events
            .push(format!("os unregister-user-pages {pages:x} {count:x}"));
    }
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        // The oracle's fixture has no page-level pools: the original answers this.
        status::INSUFFICIENT_RESOURCES
    }
    fn flush_gpu_cache(&mut self, _: u32, tag: u32) -> bool {
        self.flushes += 1;
        self.last_flush_tag = tag;
        !self.fail_flush
    }
    fn note_quarantined_pages(&mut self, _: u32, pages: u64) {
        self.quarantined_pages += pages;
    }
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NO_MEMORY)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
}

fn v100() -> Gpu {
    Gpu {
        card: CardInfo {
            valid: 0,
            pci_info: PciInfo {
                domain: 0,
                bus: 0xb3,
                slot: 0,
                function: 0,
                vendor_id: 0x10de,
                device_id: 0x1db5,
            },
            gpu_id: 0xb300,
            interrupt_line: 0xd3,
            reg_address: 0xa900_0000,
            reg_size: 0x100_0000,
            fb_address: 0x3870_0000_0000,
            fb_size: 0x4_0000_0000,
            minor_number: 0,
            dev_name: [0; 10],
        },
        extra: 0,
        excluded: false,
        attached: None,
        facts: Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0x1249_10de, 0xa1)),
        opens: 0,
    }
}

fn run(
    node: &mut Node,
    os: &mut Recorder,
    call: &Call,
    request: &[u8],
    params: &mut Vec<u8>,
) -> (i32, Vec<u8>) {
    let mut top = request.to_vec();
    let mut writes = UserWrites::default();
    let result = match node.prepare(call, &mut top) {
        Step::Finish(result) => result,
        Step::Copy { len, .. } => {
            params.resize(params.len().max(len), 0);
            node.execute_with(os, call, &mut top, &mut params[..len], &mut writes)
        }
    };
    (result, top)
}

/// The video region of a case: the first framebuffer region of the `regions` line that is
/// neither reserved nor the internal heap (the range the original registers with its
/// physical memory allocator).
fn video_region(line: &str) -> VideoRegion {
    let fields: Vec<&str> = line.split(' ').nth(1).unwrap().split(':').collect();
    assert_eq!((fields[3], &fields[5][6..8]), ("0", "00"));
    VideoRegion {
        base: number(fields[0]),
        last: number(fields[1]),
    }
}

#[test]
#[ignore = "needs NV_RS_RMAPI_MEMORY_ORACLE (target/rmapi/original-rmapi-memory.txt)"]
fn original_memory_record() {
    let path = std::env::var("NV_RS_RMAPI_MEMORY_ORACLE").expect("NV_RS_RMAPI_MEMORY_ORACLE");
    let text = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut node = Box::new(Node::new());
    let mut os = Recorder::default();
    let mut case = String::new();
    // Device file -> the control file it registered.
    let mut registered: BTreeMap<u64, u64> = BTreeMap::new();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut problems: Vec<String> = Vec::new();
    let (mut os_compared, mut started) = (0usize, false);
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        index += 1;
        let fields: Vec<&str> = line.split(' ').collect();
        let (case_name, at) = (case.clone(), index);
        let context = move |detail: String| {
            let shown: String = line.chars().take(60).collect();
            format!("case {case_name} line {at}: {detail}\n    {shown}")
        };
        match fields[0] {
            "#" | "gpu" | "registers" | "attach-reads" | "attach-writes" | "sweep-registers"
            | "sweep-writes" | "sweep-removed" | "sweep" | "stage" | "stage-reads"
            | "stage-writes" | "reserved" | "purged" | "initialized" => {}
            "case" => {
                case = fields[1].into();
                *node = Node::new();
                os = Recorder::default();
                registered.clear();
                started = false;
                node.gpus.add(v100()).unwrap();
                node.gpu_open(0).unwrap();
                // The RM's internal client: consume its handle index.
                let kernel = Caller {
                    owner: 0xffff,
                    pid: 0,
                    admin: true,
                    nice: false,
                    gpu_access: 0,
                    pinned: false,
                };
                let call = Call {
                    caller: kernel,
                    escape: escape::RM_ALLOC,
                    control_node: true,
                };
                let (_, top) = run(&mut node, &mut os, &call, &[0u8; 0x30], &mut Vec::new());
                assert_eq!(&top[8..12], &0xc1d0_0000u32.to_le_bytes());
                assert_eq!(node.close(kernel.owner), 1);
            }
            "regions" => {
                node.gpus.facts_mut(0xb300).unwrap().video = Some(video_region(line));
                started = true;
            }
            "R" => {
                // Device file `fields[2]` registered the control file of descriptor
                // `fields[3]` (descriptors 10..12 are control files 0..2).
                assert_eq!(fields[6], "0");
                registered.insert(number(fields[2]), number(fields[3]) - 10);
            }
            "context-status" => os.context_status = number(fields[1]) as u32,
            "lock-status" => os.lock_status = number(fields[1]) as u32,
            "os" => {
                // A call the original made outside a request (the stage bodies): only the
                // allocation counter matters.
                assert!(!started, "{}", context("unattributed OS call".into()));
                if fields[1] == "alloc-pages" {
                    os.next += 1;
                }
            }
            "freed" | "touched" => panic!("{}", context("line without a request".into())),
            "A" | "F" | "C" | "M" | "U" | "D" | "G" => {
                let file = number(fields[2]);
                let control_node = fields[1] == "ctl";
                // A device file acts for the control file it registered.
                let owner = if control_node {
                    file
                } else {
                    *registered.get(&file).unwrap_or(&file)
                };
                let caller = Caller {
                    owner: 0x1000 + owner,
                    pid: 0,
                    admin: false,
                    nice: false,
                    gpu_access: 1,
                    pinned: false,
                };
                let parameters = matches!(fields[0], "A" | "F" | "C");
                let request = hex(fields[3]);
                let mut params = if parameters {
                    hex(fields[4])
                } else {
                    Vec::new()
                };
                let shift = usize::from(parameters);
                let returned = number(fields[5 + shift]);
                let reply_expected = hex(fields[6 + shift]);
                let params_expected = if parameters {
                    hex(fields[8])
                } else {
                    Vec::new()
                };
                let call = Call {
                    caller,
                    escape: match fields[0] {
                        "A" => escape::RM_ALLOC,
                        "F" => escape::RM_FREE,
                        "C" => escape::RM_CONTROL,
                        "M" => escape::RM_MAP_MEMORY,
                        "U" => escape::RM_UNMAP_MEMORY,
                        "D" => escape::RM_UPDATE_DEVICE_MAPPING_INFO,
                        _ => escape::RM_ALLOC_MEMORY,
                    },
                    control_node,
                };
                node.classes.destroyed.clear();
                os.events.clear();
                os.flushes = 0;
                let (result, reply) = run(&mut node, &mut os, &call, &request, &mut params);
                *counts.entry(fields[0]).or_default() += 1;
                if result != if returned == 0 { 0 } else { -22 } {
                    problems.push(context(format!("ioctl result {result}")));
                }
                if reply != reply_expected {
                    problems.push(context(format!(
                        "reply\n    got  {}\n    want {}",
                        reply
                            .iter()
                            .map(|byte| format!("{byte:02x}"))
                            .collect::<String>(),
                        fields[6 + shift]
                    )));
                } else if params[..params_expected.len()] != params_expected[..] {
                    let words: Vec<String> = (0..params_expected.len() / 4)
                        .filter(|word| {
                            params[4 * word..4 * word + 4]
                                != params_expected[4 * word..4 * word + 4]
                        })
                        .map(|word| {
                            let value = |block: &[u8]| {
                                u32::from_le_bytes(
                                    block[4 * word..4 * word + 4].try_into().unwrap(),
                                )
                            };
                            format!(
                                "+{}: {:x} want {:x}",
                                4 * word,
                                value(&params),
                                value(&params_expected)
                            )
                        })
                        .collect();
                    problems.push(context(format!("parameter words {words:?}")));
                }
                // The lines that belong to the request.
                let mut expected_os: Vec<&str> = Vec::new();
                let mut touched = 0;
                while index < lines.len() {
                    let next = lines[index];
                    if next.starts_with("os ") {
                        expected_os.push(next);
                    } else if next.starts_with("touched ") {
                        assert_eq!(
                            next,
                            "touched r70000 r70010 r70004 w70000=1 w70010=1 w70004=1"
                        );
                        touched += 1;
                    } else if let Some(list) = next.strip_prefix("freed ") {
                        let expected: Vec<u32> = if list == "-" {
                            Vec::new()
                        } else {
                            list.split(',').map(|text| number(text) as u32).collect()
                        };
                        if node.classes.destroyed != expected {
                            problems.push(context(format!(
                                "destroyed {:x?}, the original {:x?}",
                                node.classes.destroyed, expected
                            )));
                        }
                    } else if !next.starts_with("purged ") {
                        break;
                    }
                    index += 1;
                }
                if os.events != expected_os {
                    problems.push(context(format!(
                        "OS calls\n    got  {:?}\n    want {:?}",
                        os.events, expected_os
                    )));
                }
                if os.flushes != touched {
                    problems.push(context(format!(
                        "{} cache flushes, the original {touched}",
                        os.flushes
                    )));
                }
                os_compared += expected_os.len();
            }
            other => panic!("unknown record {other}"),
        }
    }
    if !problems.is_empty() {
        for problem in problems.iter().take(30) {
            std::println!("{problem}");
        }
        panic!("{} requests differ from the original", problems.len());
    }
    assert!(counts["A"] >= 1100 && counts["F"] >= 800 && counts["M"] >= 130 && counts["G"] >= 70);
    std::println!(
        "rmapi memory oracle: {} allocations, {} frees, {} controls, {} maps, {} unmaps, \
         {} mapping updates, {} OS-descriptor allocations and {os_compared} calls to the open \
         layer compared; nothing skipped, no mask",
        counts["A"],
        counts["F"],
        counts["C"],
        counts["M"],
        counts["U"],
        counts["D"],
        counts["G"]
    );
}


#[test]
fn release_quarantines_cacheable_sysmem_when_l2_evict_fails() {
    use crate::rmapi::memory::{release, Backing, Object};
    const PAGE_4K: u64 = 0x1000;
    let obj_cached = Object {
        client: 0xc1d0_0001,
        handle: 0x5c00_0001,
        gpu: 0x5401,
        size: 2 * PAGE_4K,
        backing: Backing::System {
            pages: 0xaa00,
            contiguous: false,
            cache: 0,
            gpu_cacheable: true,
            kernel_mapped: false,
        },
        p2p: 0,
        duped: false,
    };
    let mut os_fail = Recorder {
        fail_flush: true,
        ..Default::default()
    };
    release(&obj_cached, &mut os_fail);
    assert_eq!(os_fail.flushes, 1);
    assert_eq!(os_fail.last_flush_tag, 0x5c00_0001);
    assert_eq!(os_fail.quarantined_pages, 2);
    assert!(
        os_fail.events.is_empty(),
        "failed L2 evict must quarantine host pages: {:?}",
        os_fail.events
    );

    let mut os_ok = Recorder::default();
    release(&obj_cached, &mut os_ok);
    assert_eq!(os_ok.flushes, 1);
    assert_eq!(os_ok.last_flush_tag, 0x5c00_0001);
    assert_eq!(os_ok.quarantined_pages, 0);
    assert_eq!(os_ok.events.len(), 1);
    assert!(os_ok.events[0].starts_with("os free-pages "));

    let mut obj_uncached = obj_cached;
    if let Backing::System { gpu_cacheable, .. } = &mut obj_uncached.backing {
        *gpu_cacheable = false;
    }
    let mut os_uncached = Recorder {
        fail_flush: true,
        ..Default::default()
    };
    release(&obj_uncached, &mut os_uncached);
    assert_eq!(os_uncached.flushes, 0);
    assert_eq!(os_uncached.events.len(), 1);
}

/// The early pin's rule of `pin_mode=1` (kernel-open/nvidia/rmapi_prepin.h
/// nv_rs_prepin_plan; tests/prepin-plan holds the C function to this one): the escape rule
/// `execute_full` applies first, class 0x71, and the checks `os_descriptor` makes before the pin.
fn os_descriptor_pin_plan(
    escape: u32,
    top: &[u8],
    control_node: bool,
) -> Option<super::memory::OsDescriptor> {
    if escape != escape::RM_ALLOC_MEMORY {
        return None;
    }
    if !matches!(
        escape::route(escape, top.len(), control_node, 0),
        escape::Route::Accept { .. }
    ) {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes(top[at..at + 4].try_into().unwrap());
    let quad = |at: usize| u64::from_le_bytes(top[at..at + 8].try_into().unwrap());
    if word(12) != super::memory::CLASS_OS_DESCRIPTOR {
        return None;
    }
    super::memory::os_descriptor(word(16), quad(24), quad(32)).ok()
}

/// `pin_mode=1` (kernel-open/nvidia/rmapi_prepin.h): over a grid of escape sizes, node kinds,
/// classes, NVOS02 flags, addresses and limits, the early pin's rule names exactly the range,
/// page count and write flag the node then asks `lock_user_pages` for (prepare, then execute,
/// as the RM ioctl runs them), and no range where the node asks for none. Escapes other than
/// `NV_ESC_RM_ALLOC_MEMORY` never plan a pin.
#[test]
fn os_descriptor_pin_plan_is_the_pin_the_node_asks_for() {
    let flag_set = [
        0x4000_1010u32, // cached, non-contiguous, writable: cudaHostRegister
        0x4000_0000,
        0x4020_1010, // READ_ONLY
        0x4004_5010, // GPU cacheable, coherency 5
        0x4400_1010, // protection unprotected
        0x1010,      // flags 31:30 = 0
        0x8000_1010, // flags 31:30 = 2
        0x4000_1110, // location 1
        0x4000_2010, // coherency 2
        0x4000_1050,
    ];
    let addresses = [0x7f00_0020_0000u64, 0x7f00_0020_0001, 0x7f00_0020_0800, 0, 0x1000];
    let limits = [0x1f_ffffu64, 0, 0xfff, 0x1000, 0x3ff_ffff, u64::MAX, u64::MAX - 1];
    let (mut cases, mut planned) = (0usize, 0usize);
    for &size in &[0x38usize, 0x30, 0x40] {
        for &control_node in &[false, true] {
            for &class in &[0x71u32, 0x3e, 0x40] {
                for &flags in &flag_set {
                    for &address in &addresses {
                        for &limit in &limits {
                            let mut request = std::vec![0u8; size];
                            request[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
                            request[4..8].copy_from_slice(&0xc1d0_0002u32.to_le_bytes());
                            request[8..12].copy_from_slice(&0xc1d0_0003u32.to_le_bytes());
                            request[12..16].copy_from_slice(&class.to_le_bytes());
                            request[16..20].copy_from_slice(&flags.to_le_bytes());
                            if size >= 32 {
                                request[24..32].copy_from_slice(&address.to_le_bytes());
                            }
                            if size >= 40 {
                                request[32..40].copy_from_slice(&limit.to_le_bytes());
                            }
                            let plan = os_descriptor_pin_plan(
                                escape::RM_ALLOC_MEMORY,
                                &request,
                                control_node,
                            );
                            let mut node = Box::new(Node::new());
                            let mut os = Recorder {
                                lock_status: status::NO_MEMORY.0,
                                ..Recorder::default()
                            };
                            let call = Call {
                                caller: Caller {
                                    owner: 0x1001,
                                    pid: 0,
                                    admin: false,
                                    nice: false,
                                    gpu_access: 1,
                                    pinned: false,
                                },
                                escape: escape::RM_ALLOC_MEMORY,
                                control_node,
                            };
                            let _ = run(&mut node, &mut os, &call, &request, &mut Vec::new());
                            let locks: Vec<&String> = os
                                .events
                                .iter()
                                .filter(|event| event.starts_with("os lock-user-pages "))
                                .collect();
                            let want: Vec<String> = plan
                                .iter()
                                .map(|pin| {
                                    format!(
                                        "os lock-user-pages {:x} {:x} {} = 0",
                                        pin.address,
                                        pin.pages,
                                        u8::from(pin.writable)
                                    )
                                })
                                .collect();
                            let got: Vec<String> = locks.iter().map(|e| (*e).clone()).collect();
                            assert_eq!(
                                got, want,
                                "size {size:#x} control {control_node} class {class:#x} \
                                 flags {flags:#x} address {address:#x} limit {limit:#x}"
                            );
                            if let Some(pin) = plan {
                                assert_eq!(pin.address, address);
                                assert_eq!(pin.pages, 1 + limit / 0x1000);
                                assert_eq!(pin.writable, flags & 0x20_0000 == 0);
                                planned += 1;
                            }
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    // Every planned pin is a 0x38-byte block of class 0x71 on a device node.
    assert_eq!(cases, 3 * 2 * 3 * flag_set.len() * addresses.len() * limits.len());
    assert!(planned > 0 && planned < cases / 18, "{planned} of {cases}");
    // No other escape plans a pin, whatever the block holds.
    let mut block = [0u8; 0x38];
    block[12..16].copy_from_slice(&0x71u32.to_le_bytes());
    block[16..20].copy_from_slice(&0x4000_1010u32.to_le_bytes());
    block[24..32].copy_from_slice(&0x7f00_0020_0000u64.to_le_bytes());
    block[32..40].copy_from_slice(&0x1f_ffffu64.to_le_bytes());
    assert!(os_descriptor_pin_plan(escape::RM_ALLOC_MEMORY, &block, false).is_some());
    for escape in [
        escape::RM_ALLOC,
        escape::RM_FREE,
        escape::RM_CONTROL,
        escape::RM_MAP_MEMORY,
        escape::RM_UNMAP_MEMORY,
        escape::RM_DUP_OBJECT,
        0x28,
        0,
    ] {
        for control_node in [false, true] {
            assert!(os_descriptor_pin_plan(escape, &block, control_node).is_none());
            assert!(os_descriptor_pin_plan(escape, &block[..0x30], control_node).is_none());
        }
    }
    assert!(os_descriptor_pin_plan(escape::RM_ALLOC_MEMORY, &[], false).is_none());
}
