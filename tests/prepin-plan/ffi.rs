//! The early pin of `pin_mode=1` (kernel-open/nvidia/rmapi_prepin.h nv_rs_prepin_plan, C)
//! against the Rust rule it stands in for: the escape rule `execute_full` applies first
//! (`escape::route`), class 0x71, and `memory::os_descriptor`, the checks `alloc_os_descriptor`
//! makes before it asks for the pin. src/nvidia/src/rmapi/memory_tests.rs holds the same rule
//! against the pin call the node then makes, so the C function names the node's pin exactly.
use nv_rs_core::rmapi::escape::{self, Route};
use nv_rs_core::rmapi::memory;

extern "C" {
    fn nv_rs_fixture_prepin_plan(
        command: u32,
        control_node: bool,
        top: *const u8,
        size: usize,
        address: *mut u64,
        count: *mut u64,
        writable: *mut bool,
    ) -> bool;
}

fn rust_rule(command: u32, top: &[u8], control_node: bool) -> Option<(u64, u64, bool)> {
    if command != escape::RM_ALLOC_MEMORY {
        return None;
    }
    if !matches!(
        escape::route(command, top.len(), control_node, 0),
        Route::Accept { .. }
    ) {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes(top[at..at + 4].try_into().unwrap());
    let quad = |at: usize| u64::from_le_bytes(top[at..at + 8].try_into().unwrap());
    if word(12) != memory::CLASS_OS_DESCRIPTOR {
        return None;
    }
    memory::os_descriptor(word(16), quad(24), quad(32))
        .ok()
        .map(|pin| (pin.address, pin.pages, pin.writable))
}

fn c_rule(command: u32, top: &[u8], control_node: bool) -> Option<(u64, u64, bool)> {
    let (mut address, mut count, mut writable) = (0u64, 0u64, false);
    let ok = unsafe {
        nv_rs_fixture_prepin_plan(
            command,
            control_node,
            top.as_ptr(),
            top.len(),
            &mut address,
            &mut count,
            &mut writable,
        )
    };
    ok.then_some((address, count, writable))
}

fn block(size: usize, class: u32, flags: u32, address: u64, limit: u64) -> Vec<u8> {
    let mut top = vec![0u8; size.max(0x40)];
    top[12..16].copy_from_slice(&class.to_le_bytes());
    top[16..20].copy_from_slice(&flags.to_le_bytes());
    top[24..32].copy_from_slice(&address.to_le_bytes());
    top[32..40].copy_from_slice(&limit.to_le_bytes());
    top.truncate(size);
    top
}

#[test]
fn c_early_pin_rule_matches_the_rust_rule() {
    let commands = [escape::RM_ALLOC_MEMORY, escape::RM_ALLOC, escape::RM_MAP_MEMORY, 0x28, 0];
    let sizes = [0x38usize, 0x30, 0x40, 0x39];
    let classes = [0x71u32, 0x3e, 0x40, 0x80, 0x7100_0071];
    let addresses = [0x7f00_0020_0000u64, 0x7f00_0020_0001, 0x7f00_0020_0800, 0, 0x1000, u64::MAX & !0xfff];
    let limits = [0x1f_ffffu64, 0, 0xfff, 0x1000, 0x3ff_ffff, u64::MAX, u64::MAX - 1, u64::MAX - 0xfff];
    let (mut cases, mut planned) = (0u64, 0u64);
    for command in commands {
        for size in sizes {
            for control_node in [false, true] {
                for class in classes {
                    for flags_bits in 0..64u32 {
                        // Every combination of the fields the rule reads: flags 31:30, location
                        // 11:8, coherency 15:12, READ_ONLY 21, plus physicality and cacheable.
                        let flags = (flags_bits & 3) << 30
                            | ((flags_bits >> 2) & 1) << 8
                            | [0u32, 1, 2, 5][((flags_bits >> 3) & 3) as usize] << 12
                            | ((flags_bits >> 5) & 1) << 21
                            | 0x10
                            | 0x4_0000;
                        for address in addresses {
                            for limit in limits {
                                let top = block(size, class, flags, address, limit);
                                let want = rust_rule(command, &top, control_node);
                                assert_eq!(
                                    c_rule(command, &top, control_node),
                                    want,
                                    "command {command:#x} size {size:#x} control {control_node} \
                                     class {class:#x} flags {flags:#x} address {address:#x} \
                                     limit {limit:#x}"
                                );
                                planned += u64::from(want.is_some());
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    // Random blocks: every 32-bit word of the first 0x38 bytes random, sizes around 0x38.
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..200_000 {
        let size = [0x38usize, 0x38, 0x38, 0x30, 0x40][(next() % 5) as usize];
        let mut top = vec![0u8; size];
        for chunk in top.chunks_mut(8) {
            let v = next().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        if next() % 2 == 0 && size >= 16 {
            top[12..16].copy_from_slice(&0x71u32.to_le_bytes());
        }
        if next() % 2 == 0 && size >= 20 {
            let f = u32::from_le_bytes(top[16..20].try_into().unwrap());
            top[16..20].copy_from_slice(&((f & 0x3fff_00ff & !0xf000) | 0x4000_0000 | (next() as u32 & 0x1000)).to_le_bytes());
        }
        if next() % 2 == 0 && size >= 32 {
            top[24] &= 0;
            top[25] &= 0xf0;
        }
        let control_node = next() % 4 == 0;
        let command = if next() % 8 == 0 { escape::RM_ALLOC } else { escape::RM_ALLOC_MEMORY };
        let want = rust_rule(command, &top, control_node);
        assert_eq!(c_rule(command, &top, control_node), want, "random block {top:02x?}");
        planned += u64::from(want.is_some());
        cases += 1;
    }
    assert!(planned > 10_000, "{planned} planned of {cases}");
    println!("{{\"prepin_plan_c_rust_cases\":{cases},\"planned\":{planned}}}");
}
