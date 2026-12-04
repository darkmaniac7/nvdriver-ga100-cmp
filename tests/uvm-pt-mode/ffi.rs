//! The `uvm_pt_vidmem` rules the C module runs (kernel-open/nvidia/uvm_pt_mode.h: the clamp of
//! every read of the parameter, the `uvm_pt_vidmem_resolved` value set at load, and the gate of
//! the page-table pool shutdown at GSP teardown) against their Rust twins in `pt_pool.rs`, so
//! that the two cannot drift apart unnoticed.
use nv_rs_core::uvm::pt_pool::{
    pool_possible, resolved_at_load, PtVidmemRequest, PT_VIDMEM_AUTO, PT_VIDMEM_AUTO_GA100,
};

extern "C" {
    fn nv_rs_fixture_pt_vidmem_clamp(raw: u32) -> u32;
    fn nv_rs_fixture_pt_resolved_at_load(raw: u32, hypervisor: i32) -> u32;
    fn nv_rs_fixture_pt_pool_possible(raw: u32, carve: i32) -> i32;
}

const RAWS: [u32; 12] = [0, 1, 2, 3, 4, 5, 7, 8, 0x100, 0x7fff_ffff, 0xffff_fffd, u32::MAX];

#[test]
fn c_rules_match_pt_pool_decode_and_resolved_at_load() {
    let mut cases = 0u32;
    for raw in RAWS {
        let clamped = unsafe { nv_rs_fixture_pt_vidmem_clamp(raw) };
        // The Rust side only ever sees the clamped value: it must decode as the raw one does.
        assert_eq!(
            PtVidmemRequest::from_param(clamped),
            PtVidmemRequest::from_param(raw),
            "raw {raw:#x}"
        );
        for hypervisor in [false, true] {
            let c = unsafe { nv_rs_fixture_pt_resolved_at_load(raw, i32::from(hypervisor)) };
            assert_eq!(c, resolved_at_load(raw, hypervisor), "raw {raw:#x} hypervisor {hypervisor}");
            cases += 1;
        }
    }
    assert_eq!(unsafe { nv_rs_fixture_pt_resolved_at_load(PT_VIDMEM_AUTO, 0) }, PT_VIDMEM_AUTO);
    assert_eq!(unsafe { nv_rs_fixture_pt_resolved_at_load(PT_VIDMEM_AUTO, 1) }, 0);
    // 4 (auto on GA100 only) reaches Rust as 4, and reads 4 until the first decision.
    assert_eq!(unsafe { nv_rs_fixture_pt_vidmem_clamp(PT_VIDMEM_AUTO_GA100) }, 4);
    assert_eq!(PtVidmemRequest::from_param(4), PtVidmemRequest::AutoGa100);
    assert_eq!(unsafe { nv_rs_fixture_pt_resolved_at_load(PT_VIDMEM_AUTO_GA100, 0) }, 4);
    assert_eq!(unsafe { nv_rs_fixture_pt_resolved_at_load(PT_VIDMEM_AUTO_GA100, 1) }, 0);
    assert_eq!(unsafe { nv_rs_fixture_pt_vidmem_clamp(5) }, 0, "above 4: 0");
    println!("{{\"uvm_pt_mode_c_rust_cases\":{cases}}}");
}

/// The C pool shutdown returns early unless a pool can exist (`nv_rs_uvm_pt_pool_possible`):
/// it must agree with `pt_pool::pool_possible`, which the kernel crate's tests hold against pool
/// creation, so that no teardown path skips a pool or the `fb_carve_top_down` placebo.
#[test]
fn c_pool_shutdown_gate_matches_pt_pool_pool_possible() {
    let mut cases = 0u32;
    for raw in RAWS {
        for carve in [false, true] {
            let c = unsafe { nv_rs_fixture_pt_pool_possible(raw, i32::from(carve)) } != 0;
            assert_eq!(c, pool_possible(raw, carve), "raw {raw:#x} carve {carve}");
            cases += 1;
        }
    }
    assert!(unsafe { nv_rs_fixture_pt_pool_possible(0, 1) } != 0, "the placebo at uvm_pt_vidmem=0");
    assert_eq!(unsafe { nv_rs_fixture_pt_pool_possible(0, 0) }, 0, "the default: no pool");
    assert!(unsafe { nv_rs_fixture_pt_pool_possible(4, 0) } != 0, "4 can hold a pool");
    assert_eq!(unsafe { nv_rs_fixture_pt_pool_possible(5, 0) }, 0, "above 4: no pool");
    println!("{{\"uvm_pt_mode_pool_gate_cases\":{cases}}}");
}
