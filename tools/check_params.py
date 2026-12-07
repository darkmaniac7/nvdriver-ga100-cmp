#!/usr/bin/env python3
"""Validate compiled module parameters, defaults, and permissions of kernel-open/nvidia_rs.ko.

Usage:
  python3 tools/check_params.py kernel-open/nvidia_rs.ko
  python3 tools/check_params.py <params.txt from ko_params.py>

Accepts either a compiled .ko ELF64 module directly or a pre-extracted ko_params.py text dump.
Verifies all 75 compiled parameters (type, default value, and sysfs permission), rejects any
unpinned parameter, verifies absent parameters stay absent, and prints
PARAMS_VERDICT=PASS|FAIL params=<N>.
"""
import re
import struct
import subprocess
import sys

SHT_NOBITS = 8
SHT_RELA = 4
SHT_SYMTAB = 2


def extract_ko_params(path):
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise SystemExit("not an ELF64 little-endian object: %s" % path)
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = []
    for i in range(shnum):
        f = struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
        secs.append(dict(
            name_off=f[0], type=f[1], offset=f[4], size=f[5],
            link=f[6], info=f[7], entsize=f[9],
        ))
    shstr = secs[shstrndx]

    def cstr(off):
        end = data.index(b"\0", off)
        return data[off:end].decode()

    for s in secs:
        s["name"] = cstr(shstr["offset"] + s["name_off"])
    symtab_i = next(i for i, s in enumerate(secs) if s["type"] == SHT_SYMTAB)
    symtab = secs[symtab_i]
    strtab = secs[symtab["link"]]
    syms = []
    for k in range(symtab["size"] // 24):
        st_name, _info, _other, st_shndx, st_value, st_size = struct.unpack_from(
            "<IBBHQQ", data, symtab["offset"] + k * 24)
        syms.append(dict(
            name=cstr(strtab["offset"] + st_name),
            shndx=st_shndx, value=st_value, size=st_size,
        ))
    param_sec = next(i for i, s in enumerate(secs) if s["name"] == "__param")
    relas = {}
    for s in secs:
        if s["type"] == SHT_RELA and s["info"] == param_sec and s["link"] == symtab_i:
            for k in range(s["size"] // 24):
                r_off, r_info, r_add = struct.unpack_from("<QQq", data, s["offset"] + k * 24)
                relas[r_off] = (r_info >> 32, r_add)

    types = {}
    out = subprocess.run(
        ["modinfo", "-F", "parm", path], capture_output=True, text=True, check=True
    ).stdout
    for line in out.splitlines():
        m = re.match(r"^([A-Za-z0-9_]+):.*\(([a-z ]+)\)\s*$", line)
        if m:
            types[m.group(1)] = m.group(2)

    sizes = {
        "bool": 1, "invbool": 1, "byte": 1, "short": 2, "ushort": 2,
        "int": 4, "uint": 4, "long": 8, "ulong": 8, "hexint": 4,
    }
    rows = {}
    for sym in syms:
        if not sym["name"].startswith("__param_") or sym["shndx"] != param_sec:
            continue
        name = sym["name"][len("__param_"):]
        base = secs[param_sec]["offset"] + sym["value"]
        perm, = struct.unpack_from("<H", data, base + 24)
        t = types.get(name, "?")
        val = "?"
        rel = relas.get(sym["value"] + 32)
        if rel is not None and t not in sizes:
            tgt = syms[rel[0]]
            size = tgt["size"] if rel[1] == 0 else 0
            if not size:
                at = tgt["value"] + rel[1]
                size = next((
                    s["size"] for s in syms
                    if s["shndx"] == tgt["shndx"] and s["name"]
                    and s["value"] == at and s["size"] in (1, 2, 4, 8)
                ), 0)
            if size in (1, 2, 4, 8):
                t = "cb:" + {1: "byte", 2: "ushort", 4: "uint", 8: "ulong"}[size]
        if rel is not None and t.split(":")[-1] in sizes:
            target = syms[rel[0]]
            tsec = secs[target["shndx"]]
            off = target["value"] + rel[1]
            t_base = t.split(":")[-1]
            n = sizes[t_base]
            if tsec["type"] == SHT_NOBITS:
                raw = 0
            else:
                raw = int.from_bytes(
                    data[tsec["offset"] + off: tsec["offset"] + off + n],
                    "little",
                    signed=t_base in ("short", "int", "long"),
                )
            if t_base == "bool":
                val = "Y" if raw else "N"
            elif t_base == "invbool":
                val = "N" if raw else "Y"
            elif t_base == "hexint":
                val = hex(raw)
            else:
                val = "%d (0x%x)" % (raw, raw & ((1 << (8 * n)) - 1))
        rows[name] = (t, val, "0%o" % perm)
    return rows


def load_rows(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"\x7fELF":
        return extract_ko_params(path)
    rows = {}
    for line in open(path, "r"):
        m = re.match(
            r"^(\S+) type=(\S+) default=(.*?)(?: \[[^]]*\])? perm=(0[0-7]+)$",
            line.strip(),
        )
        if m:
            rows[m.group(1)] = (m.group(2), m.group(3), m.group(4))
    return rows


EXPECT = [
    # name, type, default, perm, source
    ("vram_scrub", "bool", "Y", "0444", "VRAM scrub and VA replay defaults"),
    ("vram_scrub_ce", "bool", "Y", "0444", "Copy Engine VRAM scrub"),
    ("vram_scrub_ce_gb202", "bool", "N", "0444", "GB202 CE VRAM scrub opt-in"),
    ("vram_scrub_ce_lanes", "uint", "8 (0x8)", "0444", "CE VRAM scrub lane count"),
    ("vram_scrub_ce_mask", "uint", "1020 (0x3fc)", "0444", "Copy Engine VRAM scrub"),
    ("vram_scrub_bg", "bool", "Y", "0444", "Copy Engine VRAM scrub"),
    ("vram_scrub_bg_lanes", "uint", "2 (0x2)", "0444", "Copy Engine VRAM scrub"),
    ("vram_scrub_unsafe_owner_reuse", "bool", "N", "0444", "Copy Engine VRAM scrub"),
    ("gsp_vas_replay", "bool", "N", "0444", "VRAM scrub and VA replay defaults"),
    ("rc_notifier_cpu_write", "uint", "2 (0x2)", "0444", "CPU RC notifier write mode (0/1/2, 2 = auto)"),
    ("cpu_rm_fast_ctrl", "bool", "Y", "0444", "existing"),
    ("compute_policy_local", "bool", "N", "0444", "opt-in CPU-RM per-GPU compute policy"),
    ("event_mirror_hint", "bool", "N", "0444", "opt-in remembered object-route slots for the event mirror rebuild"),
    ("gsp_replayable_faults", "bool", "N", "0444", "GSP replayable fault controls"),
    ("gsp_replay_report_fatal", "bool", "N", "0444", "GSP replayable fault controls"),
    ("gsp_replay_cancel_form", "uint", "0 (0x0)", "0444", "GSP replayable fault controls"),
    ("hbm_auto_backoff", "bool", "N", "0644", "HBM2e auto-backoff (0644 by design)"),
    ("ga100_hbm_ddll", "bool", "Y", "0444", "GA100 HBM2e DDLL recalibration"),
    ("ga100_hbm_ndiv", "cb:uint", "0 (0x0)", "0644", "existing, keep 0"),
    ("l2_sysmem_evict", "bool", "Y", "0444", "L2 sysmem eviction on unmap"),
    ("uvm_destroy_tlb_flush", "bool", "Y", "0444", "L2/TLB flush safety default"),
    ("mc_service_nonstall_drain", "bool", "N", "0444", "L2/TLB flush safety default"),
    ("uvm_pt_vidmem", "uint", "0 (0x0)", "0444", "UVM page tables in VRAM (0=off, 3=auto, 4=auto bare-metal GA100 median)"),
    ("sysmem_large_pte", "uint", "0 (0x0)", "0444", "opt-in large sysmem PTEs"),
    ("uvm_pt_4k_sysmem", "uint", "0 (0x0)", "0444", "4 KiB sysmem leaf placement"),
    ("bar1_store_probe", "uint", "0 (0x0)", "0444", "BAR1 store latency probe"),
    ("fb_carve_top_down", "uint", "0 (0x0)", "0444", "top-down FB carving mode"),
    ("uvm_pt_vidmem_resolved", "uint", "0 (0x0)", "0444", "resolved uvm_pt_vidmem status"),
    ("uvm_pt_pool_hwm", "uint", "0 (0x0)", "0444", "read-only UVM page-table pool peak pages"),
    ("uvm_pt_pool_stats", "?", "?", "0444", "read-only per-GPU UVM page-table pool in_use/hwm/cap/fallbacks"),
    ("gsp_route_hwm", "string", "?", "0444", "read-only GSP route and tracking table fill"),
    ("vram_scrub_sync_split", "uint", "0 (0x0)", "0444", "synchronous CE scrub split size"),
    ("vram_scrub_bg_hold_ms", "uint", "0 (0x0)", "0444", "background CE scrub holdoff ms"),
    ("vram_scrub_bg_seed_all", "bool", "N", "0444", "seed all background scrub slots"),
    ("vram_scrub_bg_cpu", "int", "-1 (0xffffffff)", "0444", "background scrub CPU placement (-1 = auto hybrid, -2 = unbound)"),
    ("vram_scrub_stats", "bool", "N", "0444", "VRAM scrub diagnostics"),
    ("pin_mode", "uint", "0 (0x0)", "0444", "opt-in class 0x71 early user-page pinning before RM lock"),
    ("lazy_gpu_access", "bool", "N", "0444", "opt-in descriptor walk only for NV01_DEVICE_0 alloc"),
    ("hopper_probe_flr", "bool", "N", "0444", "Hopper/Blackwell probe opt-in"),
    ("fsp_probe_only", "bool", "N", "0444", "Hopper/Blackwell probe opt-in"),
    ("gsp_abi", "uint", "620 (0x26c)", "0444", "existing, unchanged"),
    ("gsp_debug", "bool", "N", "0644", "existing, unchanged"),
    ("gsp_vmm_ipc", "bool", "N", "0444", "opt-in GSP POSIX FD VMM IPC bridge"),
    ("NVreg_EnableMSI", "uint", "1 (0x1)", "0400", "compiled default, pinned"),
    ("NVreg_ForceP2P", "uint", "0 (0x0)", "0444", "PCIe P2P opt-in"),
    ("NVreg_RegistryDwords", "cb:ulong", "0 (0x0)", "0400", "compiled default, pinned"),
    ("NVreg_RegistryDwordsPerDevice", "cb:ulong", "0 (0x0)", "0400", "compiled default, pinned"),
    ("NVreg_SystemMemoryPoolRetainMB", "int", "0 (0x0)", "0644", "compiled default, pinned"),
    ("bringup", "uint", "0 (0x0)", "0400", "compiled default, pinned"),
    ("bringup_bar1", "bool", "N", "0400", "compiled default, pinned"),
    ("chan_mem_vidmem", "bool", "Y", "0444", "compiled default, pinned"),
    ("disable_ecc", "bool", "N", "0444", "compiled default, pinned"),
    ("dmabuf_export_raw_bar1", "bool", "N", "0444", "compiled default, pinned"),
    ("dyn_bar1_p2p", "bool", "Y", "0444", "compiled default, pinned"),
    ("enable_resizable_bar", "bool", "Y", "0444", "compiled default, pinned"),
    ("force_p2p", "uint", "0 (0x0)", "0444", "PCIe P2P opt-in"),
    ("ga100_bar1_p2p", "bool", "N", "0444", "opt-in GA100 static BAR1 P2P on AMD EPYC"),
    ("gb202_bar1_p2p", "bool", "N", "0444", "opt-in GB202 static BAR1 P2P on VMware/AMD or AMD EPYC"),
    ("uvm_pt_ce_write", "bool", "N", "0444", "opt-in CE DMA writer for bulk VRAM 4 KiB page tables"),
    ("ga100_force_unsafe_p2p", "bool", "N", "0444", "compiled default, pinned"),
    ("ga100_late_pma", "bool", "N", "0444", "compiled default, pinned"),
    ("ga100_p2p_policy", "cb:uint", "0 (0x0)", "0444", "compiled default, pinned"),
    ("gsp_boot_dump", "bool", "N", "0444", "compiled default, pinned"),
    ("gsp_ctrl_cache", "bool", "Y", "0444", "compiled default, pinned"),
    ("hardware_inventory", "bool", "N", "0400", "compiled default, pinned"),
    ("lazy_gsp_mem_reg", "bool", "Y", "0444", "compiled default, pinned"),
    ("live_pci_irq", "bool", "Y", "0444", "compiled default, pinned"),
    ("nvlink", "bool", "Y", "0444", "compiled default, pinned"),
    ("pci_target", "cb:ulong", "0 (0x0)", "0400", "compiled default, pinned"),
    ("protocol_version", "uint", "0 (0x0)", "0444", "compiled default, pinned"),
    ("registry_dwords", "cb:ulong", "0 (0x0)", "0400", "compiled default, pinned"),
    ("run_selftest", "bool", "Y", "0444", "compiled default, pinned"),
    ("runtime_engines", "bool", "N", "0400", "compiled default, pinned"),
    ("system_memory_pool_retain_mb", "int", "0 (0x0)", "0644", "compiled default, pinned"),
    ("unlock_ada_tensor", "bool", "N", "0444", "compiled default, pinned"),
    ("unpriv_profiling", "bool", "Y", "0444", "compiled default, pinned"),
    ("v100_hbm_ndiv", "uint", "82 (0x52)", "0644", "compiled default, pinned"),
    ("v100_p0_gpc_ndiv", "uint", "190 (0xbe)", "0644", "compiled default, pinned"),
    ("v100_p0_volt_uv", "uint", "0 (0x0)", "0444", "compiled default, pinned"),
]

ABSENT = [
    ("gsp_seq_fast_pickup", "seqpoll diagnostics not merged"),
    ("gsp_seq_legacy_poll", "seqpoll diagnostics not merged"),
]

EXPECTED_TOTAL_PARAMS = 79


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_params.py <nvidia_rs.ko | params.txt>")
    rows = load_rows(sys.argv[1])
    ok = True
    for name, typ, dflt, perm, src in EXPECT:
        got = rows.get(name)
        good = got is not None and got[0] == typ and got[1] == dflt and got[2] == perm
        ok &= good
        print("%s %s: type=%s default=%s perm=%s (expected %s %s %s, %s)" % (
            "PASS" if good else "FAIL",
            name,
            got[0] if got else "MISSING",
            got[1] if got else "-",
            got[2] if got else "-",
            typ, dflt, perm, src,
        ))
    for name, why in ABSENT:
        good = name not in rows
        ok &= good
        print("%s %s absent (%s)" % ("PASS" if good else "FAIL", name, why))
    assert len(EXPECT) == EXPECTED_TOTAL_PARAMS, len(EXPECT)
    unknown = sorted(set(rows) - {e[0] for e in EXPECT})
    for name in unknown:
        print("FAIL %s: not in the table (type=%s default=%s perm=%s)" % ((name,) + rows[name]))
    count_ok = len(rows) == EXPECTED_TOTAL_PARAMS and not unknown
    ok &= count_ok
    print("%s total_params=%d (expected %d)" % (
        "PASS" if count_ok else "FAIL", len(rows), EXPECTED_TOTAL_PARAMS
    ))
    print("PARAMS_VERDICT=%s params=%d" % ("PASS" if ok else "FAIL", len(rows)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
