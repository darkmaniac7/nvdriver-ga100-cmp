# nvdriver

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/a8c2c70c-a365-4ad2-a738-7e89e749555e" />


**`nvdriver` (`nvidia_rs.ko`) is a clean-room, open-source `#![no_std]` Rust Linux kernel driver for NVIDIA GPUs** — built to be a drop-in replacement for NVIDIA's proprietary kernel driver while giving you back full control of the hardware you own. It works out of the box with unmodified NVIDIA userspace (`CUDA`, `PyTorch`, `cuDNN`, `NCCL`, `llama.cpp`, `nvidia-smi`, `NVENC`/`NVDEC`) and unmodified stock companion modules (`nvidia-uvm.ko`, `nvidia-modeset.ko`, `nvidia-drm.ko`), without reproducing the artificial software locks NVIDIA ships in its closed driver. That means PCIe & BAR1 P2P across consumer and datacenter GPUs, Resizable BAR1 enabled by default, GPUDirect RDMA, unlocked NVENC sessions, no vGPU/hypervisor/CSP allowlists, and native support for pre-GSP architectures (Maxwell, Pascal, Volta) alongside modern Turing–Blackwell–Rubin GSP-RM GPUs. On **Tesla V100 (GV100)** cards, `nvdriver` also unlocks HBM2 memory clocks to **1107 MHz (V100S factory spec, +26.2% memory bandwidth, `1,041.7 GB/s` per card / `8.33 TB/s` across 8× V100)** alongside dynamic P0 boost (`1290 MHz` all-bin stable default / `1425 MHz` golden-bin OC, `1380 MHz` XBAR, and a 1 Hz on-die thermal guard) and live hardware `nvidia-smi` telemetry — made possible by the pioneering hardware research of **[arikamidotnet](https://github.com/arikamidotnet)** and **[FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader)**.

---

## Why `nvdriver`?

- **Ampere GA100 / CMP 170HX Physical Silicon Support (`GSP-RM 580` & `615`, PCIe Gen4 x16):** Live multi-GPU bring-up on 4x 80 GiB CMP 170HX and 8x A100 80GB PCIe cards with a 7 to 8 lane hardware Copy Engine VRAM scrubber (`235-271 GB/s` in its 256 MiB per lane burst self-test, a full 79.4 GiB sweep in `1.1-1.9 s`), >64 GiB two-tier BAR1 placement, bare-metal AMD EPYC static BAR1 PCIe P2P, POSIX FD VMM IPC, VRAM-resident UVM page tables, opt-in HBM2e clock/DDLL tuning, and PCIe Gen4 x16 TP4 LLM serving at parity with the stock `615.71.09` kernel modules on A100 (every serving row within `1.5%` over three interleaved sessions per driver, `8/8` exact greedy SHA-256 parity).
- **Drop-In Compatibility:** Runs unmodified `libcuda.so`, `libnvidia-ml.so`, `nvidia-smi`, `libnvidia-encode.so`, `libnvcuvid.so`, PyTorch, cuDNN, NCCL, and `llama.cpp` — plus unmodified stock `nvidia-uvm.ko` and `nvidia-modeset.ko` / `nvidia-drm.ko` via exact `CONFIG_MODVERSIONS` bridges.
- **Unlocks Artificial Software Restrictions:** Removes NVIDIA's closed-driver product-tier and chipset gates — enabling **PCIe & Dynamic BAR1 P2P** (`RMDynBar1P2PEnable=1` + `RMDisableFeatureDisablement=1`, including optional PCIe P2P Atomics), **Resizable BAR1** by default, **Native Linux `dma-buf` + `P2PDMA` / GPUDirect RDMA**, unrestricted **NVENC** sessions/telemetry, **CMP Mining Card Full Compute Unlock** (`CMP 100-210`, `170HX`, `90HX`, `70HX`, `50HX`, `40HX`, `30HX`), **Ada Lovelace SM Speed-Select Tensor Unlock** (`unlock_ada_tensor=1`), **Unprivileged Hardware Profiling** (`unpriv_profiling=1` default for non-root `ncu`/`nsys`/CUPTI), **Zero-Reboot Dynamic ECC Toggle** (`disable_ecc=1`), and **vGPU / SR-IOV** without CPUID or GRID licensing timers.
- **+26.2% Tesla V100 Memory Bandwidth Out of the Box (`1,041.7 GB/s` / `8.33 TB/s` on 8× V100):** Safely raises GV100 HBM2 clocks from the stock `877.5 MHz` cap to **`1107.0 MHz`** (`v100_hbm_ndiv=82`, V100S factory spec) with dynamic P0 boost (`1290 MHz` all-bin stable GPC / `1380 MHz` XBAR + 1 Hz thermal guard, `1425 MHz` configurable), live runtime-writable sysfs clocks (no module reload), per-partition lock verification, automatic rollback on error, and clean restore on unload — thanks to **[arikamidotnet](https://github.com/arikamidotnet)** and **[FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader)**.
- **Live Hardware Telemetry (`nvidia-smi` / NVML + Native Linux `/sys/class/hwmon`):** Exposes per-GPU Linux `hwmon` sensors (`temp1_input`, `power1_average`, `in0_input`, `gpc_clock_mhz`, `mem_clock_mhz`, `gpu_util_pct`, `mem_util_pct` for `lm-sensors`, `btop`, `nvtop`, and Prometheus `node_exporter`) alongside NVML/RMAPI telemetry (PROM BIT VBIOS version `88.00.80.00.01`, hardware `NV_PPWR_PMU_IDLE_COUNT` GPU & memory utilization counters `0x2080a097` / `0x20802087`, and PMGR I2C INA3221 power probe).
- **x86_64 & ARM64 / SBC PCIe Support (`ARCH=arm64`):** Builds for both `x86_64-unknown-none` and `aarch64-unknown-none` (`-C target-feature=-neon,-fp-armv8`) with explicit non-coherent DMA cache sync (`dma_sync_single_for_cpu`/`device`) for ARM64 PCIe boards (RK3588, Ampere Altra, Apple Silicon Linux).
- **Maxwell Through Blackwell & Rubin in One Driver:** Supports pre-GSP GPUs (Maxwell, Pascal, Volta) natively in Rust alongside Turing, Ampere, Hopper, Ada Lovelace, Blackwell (`620.70.06` GSP-RM default, `580` compat), and Rubin (`GR100`).
- **Built in `#![no_std]` Rust with Strict Kernel Hygiene:** Pure `#![no_std]` Rust core statically linked into a minimal Linux C shim, passing a `10/10` kernel ABI audit (zero GOT relocations, zero SIMD/x87, zero `memcpy`/`memset`/`memmove`, zero unwind sections, every stack frame `<= 1,024` bytes).
- **Verified on Real 8-GPU Hardware:** Battle-tested side-by-side against stock NVIDIA `580.178.04` on **8× physical Tesla V100-SXM2-32GB (256 GiB VRAM)** — passing 77/77 CUDA Parity Suite checks, 8-GPU PyTorch/NCCL `AllReduce` (`59.71 GB/s` BusBW, `max_err = 0.0`), 8-GPU `8.33 TB/s` HBM2 STREAM Triad, multi-GPU FP16/FP32 GEMM & `llama.cpp`, 25.781 Gbps NVLink 2.0, H.264/HEVC NVENC & NVDEC, S3/S4 suspend/resume, and automatic Xid 31 fault recovery with clean module unload.

---

## Ampere GA100 (`CMP 170HX` / `A100`) Physical Silicon Bring-Up & Benchmarks

This branch adds end-to-end physical silicon support for **Ampere GA100** GPUs (including **CMP 170HX** 8 GB, 10 GB, and expanded 48/80 GiB cards and **A100** PCIe) under both **GSP-RM `580.178.04`** (`gsp_abi=580`) and **GSP-RM `615.71.09`** (`gsp_abi=615`):

- **Hardware Copy Engine VRAM Scrubber (`vram_scrub_ce=1`, `vram_scrub_bg=1`):** Parallel 8-lane LCE scrubbing (`~216 GB/s` aggregate, `~1.15 s` full 80 GiB initial zero sweep) with housekeeping/idle-CPU background worker placement.
- **Static BAR1 PCIe P2P (`ga100_bar1_p2p=1`, `force_p2p=0x11`):** Bare-metal AMD EPYC static BAR1 peer mappings with zero GSP-RM dynamic P2P override keys required, paired with VMM/CUDA IPC (`gsp_vmm_ipc=1`) and FlashInfer PCIe IPC all-reduce across 4 GPUs.
- **VRAM-Resident UVM Page Tables (`uvm_pt_vidmem=1`):** Eliminates host-memory page-table walk bottlenecks on large multi-GPU allocations while keeping full 4K/2M/512M UVM page-table management in Rust.
- **PCIe Gen3 / Gen4 Link Transitions (`NVreg_RegistryDwords` / `NVreg_RegistryDwordsPerDevice`):** Forwards `RMPcieLinkSpeed` and `RmForceEnableGen2` to GSP-RM alongside bare-metal `NVGMC_SI` hypervisor (`OS_HYPERVISOR_UNKNOWN`) and host-bridge/chipset identification so unlocked CMP 170HX cards transition cleanly to PCIe Gen3 and Gen4 x16.
- **Opt-In HBM2e Clock & DDLL Controls (`ga100_hbm_ndiv`, `ga100_hbm_ddll`):** Guarded GA100 HBM2e PLL divider and DDLL helpers with per-GPU validation and rollback.

### 4x A100 80GB PCIe (GA100) Interleaved PCIe Gen4 x16 Benchmark (`GLM-5.3-Flash` W4A16 + DFlash2, TP4)

Measured on one quad of an 8-card A100 80GB PCIe host (dual EPYC 7302) at **PCIe Gen4 x16 (`LnkSta=1104`)**, three sessions per driver, interleaved over 85 minutes in the order stock, stock, `nvidia_rs`, stock, `nvidia_rs`, `nvidia_rs` (a fresh driver load and server start per session). Both drivers ran the same vLLM image, container flags, model, clocks and 300 W power limit; the stock arm is the `615.71.09` open kernel modules with a static BAR1 P2P patch for these cards. `nvidia_rs` parameters: `gsp_abi=615 bringup=9 runtime_engines=1 ga100_bar1_p2p=1 gsp_vmm_ipc=1 uvm_pt_vidmem=1 force_p2p=0x11`. Concurrent rows are the mean of 24 repetitions per driver, pure-decode rows of 12 (`0` Xids, `0` driver warnings, `0` PCIe AER errors and a passing 12-pair P2P content check in every session):

| Workload (`4x A100 80GB PCIe`, PCIe Gen4 x16, TP4 + DFlash2) | Stock `615.71.09` | **`nvidia_rs.ko`** | Delta |
|---|---:|---:|---:|
| **Greedy Output Parity (8 prompts: B=1, 4.6K, 18.4K)** | baseline | **8/8 exact SHA-256 match in every session** | identical |
| **B=1 Greedy Decode** | `243.07 tok/s` | **`244.24 tok/s`** | +0.48% |
| **B=1 Greedy TTFT (median)** | `71.05 ms` | **`70.56 ms`** | -0.69% |
| **4.6K Prefill (`4,587` tok)** | `6,473.1 tok/s` | **`6,483.5 tok/s`** | +0.16% |
| **18.4K Prefill (`18,370` tok)** | `7,012.4 tok/s` | **`6,997.4 tok/s`** | -0.21% |
| **B=4 Concurrent (`4 x 1,088 -> 256`)** | `489.7` E2E / `726.6` sum dec | **`484.8` E2E / `716.3` sum dec** | -1.00% / -1.42% (within run spread) |
| **B=8 Concurrent (`8 x 1,088 -> 256`)** | `600.4` E2E / `916.7` sum dec | **`597.4` E2E / `917.5` sum dec** | -0.49% / +0.08% |
| **Pure Decode B=1 / 2 / 4 / 8 (`512` tok)** | `225.3 / 363.9 / 587.9 / 859.9 tok/s` | **`221.9 / 367.5 / 583.7 / 872.9 tok/s`** | -1.5% / +1.0% / -0.7% / +1.5% |
| **Model Weight Load (`163.87 GiB`, 4 GPUs)** | `122.6-126.2 s` | **`122.0-126.1 s`** | parity |
| **Engine Init After Load (KV cache, warmup, graph capture)** | `109.8 s` | **`105.5 s`** | -3.9% |

During steady decode neither driver is entered at all (no RM ioctl from the server processes in a 10 s census at 8 concurrent requests, and the same interrupt count per card on both drivers), so serving speed is set by the GPUs and the engine. No row differs beyond the spread between sessions of one driver.

### 4x 80 GiB CMP 170HX (GA100) Single-Session PCIe Gen4 x16 Benchmark (2026-12-03)

An earlier run on CMP 170HX cards, kept for the record: one session per driver, stock first and `nvidia_rs` about 70 minutes later, 2 to 3 repetitions per row, against the stock driver's mailbox P2P path. Its B=4/B=8 deltas did not reproduce in the interleaved A100 run above. Measured back-to-back on the same 4x 80 GiB GA100 quad at **PCIe Gen4 x16 (`LnkSta=1104`)** with identical vLLM container, `GPU_UTIL=0.75`, FlashInfer PCIe IPC all-reduce, and DFlash2 speculative decoding (`0` Xids, `0` kernel warnings, `0` PCIe AER uncorrectable errors, `12/12` BAR1 P2P pairs passing):

| Workload (`4x 80 GiB GA100`, PCIe Gen4 x16, TP4 + DFlash2) | Stock `615.71.09` | **`nvidia_rs.ko`** | Delta |
|---|---:|---:|---:|
| **Greedy Output Parity (8/8 prompts: B=1, 4.6K, 18.4K)** | baseline | **8/8 exact SHA-256 match** | identical |
| **B=1 Greedy Decode** | `248.64 tok/s` | **`248.89 tok/s`** | **+0.10% (parity)** |
| **B=1 Greedy TTFT** | `70.57 ms` | **`66.49 ms`** | **-5.78% (faster)** |
| **4.6K Prefill (`4,587` tok)** | `6,413.9 tok/s` (`716.8 ms`) | **`6,667.4 tok/s`** (`689.2 ms`) | **+3.95%** |
| **18.4K Prefill (`18,370` tok)** | `6,926.5 tok/s` (`2,652.2 ms`) | **`7,125.1 tok/s`** (`2,578.2 ms`) | **+2.87%** |
| **4.6K / 18.4K Post-Prefill Decode** | `322.8 / 275.3 tok/s` | **`320.6 / 274.3 tok/s`** | -0.68% / -0.36% |
| **B=4 Concurrent (`4 x 1,088 -> 256`)** | `479.8` E2E / `700.3` sum dec | **`450.2` E2E / `664.5` sum dec** | -6.16% / -5.11% |
| **B=8 Concurrent (`8 x 1,088 -> 256`)** | `595.5` E2E / `900.9` sum dec | **`571.8` E2E / `847.1` sum dec** | -3.97% / -5.97% |

### Single-GPU & Multi-GPU Microbenchmarks (`A100 80GB PCIe`, PCIe Gen4 x16, `615.71.09`, vs Stock Driver)

Three sessions per driver on the same host and in the same sessions as the table above (medians, then the mean of the three sessions):

- **VRAM alloc + free (`cuMemAlloc`/`cuMemFree`, 8 cards bound):** 2 MiB `57 us` vs `347 us` stock (`6.1x` faster), 64 MiB `79 us` vs `1,057 us` (`13.3x` faster). PyTorch mixed-size allocator churn: `53 ms` vs `144 ms` (`2.7x`, one session against two).
- **Blocking sync wakeup latency:** `116 us` p50 vs `131 us` stock (`-11%`). On a single CMP 170HX under `580.178.04`: `~155 us` vs `~291 us`.
- **Pinned host alloc + free (`cuMemAllocHost`):** 2 MiB `2.29 ms` vs `2.44 ms` (`-6%`); 64 MiB `78.0 ms` vs `75.1 ms` (`+3.9%`, `nvidia_rs` slower). With `pin_mode=1`, which pins the pages before taking the RM lock: 2 MiB `2.08 ms` (`-14%`), 64 MiB `71.9 ms` vs `74.3 ms` stock (`-3.3%`).
- **PCIe transfers:** pageable H2D `12.5` vs `12.9 GB/s` (`-2.7%`), pageable D2H `8.7` vs `8.8 GB/s`, four streams of pinned H2D + kernel + D2H `33.8` vs `35.3 GB/s` (`-4.4%`, `nvidia_rs` slower), GPU to GPU copy `26.3 GB/s` on both. A second window (2026-12-07, 36 runs over 12 parameter sets against 6 stock runs) gave `-4.0%` and `-3.3%` for the two slower rows. No parameter closes them: page-table placement (`uvm_pt_vidmem=1/2/4`; with `0` the four-stream row is slower still), `sysmem_large_pte=2`, `uvm_pt_ce_write=1`, `pin_mode=1` and `lazy_gpu_access=1` all stay within the run spread, PCIe MaxPayload and MaxReadReq are the same under both drivers, and the IOMMU is in passthrough. The cause is open.
- **Alloc + free from several processes at once (one card and one CUDA context per process, 2 MiB, p50 per pair):** VRAM, 4 processes `0.36-0.42 ms` over six sessions vs `2.22 ms` stock (`5.3x` to `6.2x` faster), 8 processes `1.27-1.33 ms` vs `4.92 ms` (`3.8x`). With `event_mirror_hint=1` (two sessions) 8 processes take `0.89-0.92 ms` (`5.4x` faster than stock); at 4 processes its gain (`0.30-0.37 ms`) is inside the spread between sessions. Pinned host memory, 4 and 8 processes: `7.85 ms` and `8.62 ms` vs `3.47 ms` and `4.15 ms` stock with the default pin mode (the pinning runs under the one RM lock, so `nvidia_rs` is slower), `2.20 ms` and `2.27 ms` with `pin_mode=1` (`1.6x` and `1.8x` faster than stock).
- **RM lock during a 4-rank `GLM-5.3-Flash` server start (unified parameter set):** the ranks wait `9.2 s` in total for the lock (160K contended acquisitions); with `event_mirror_hint=1` `8.1 s` (131K), and an RM alloc call during engine init takes `181 us` instead of `231 us` (one start per setting). Engine init itself is GPU-bound and does not move (`104-107 s`).
- **NCCL P2P AllReduce (4 ranks, NCCL 2.29.7, `NCCL_CUMEM_ENABLE=1`, `NCCL_P2P_LEVEL=SYS`):** 64 MiB in `4,252 us` vs `4,246 us` stock (`23.7 GB/s` on both, counting the `2(N-1)/N` bytes a ring moves); 8 KiB `52.8 us` vs `53.1 us`. Parity.
- **FlashInfer PCIe IPC AllReduce (4 ranks, hidden 4096, bf16, per call with a device sync):** `44.1 us` (2 rows) / `43.0 us` (4 rows) / `52.2 us` (32 rows) vs `43.1 us` / `43.1 us` / `53.3 us` stock. Parity.
- **Single-GPU PyTorch workloads (one session against two):** eager decode B=1 / B=8 `+0.6%` / `-0.2%`, CUDA Graph decode `-0.6%` / `-0.2%`, 2K prefill `-1.0%`, SDXL-style denoise `-0.9%`, video DiT `-1.0%`.
- **CE VRAM scrubber:** the 7 to 8 lane, 256 MiB per lane burst self-test reads `235-271 GB/s` aggregate (`39 GB/s` for one lane); a full 79.4 GiB session-start sweep takes `1.09-1.86 s` (`46-78 GB/s`, median `48 GB/s`) while the other cards of the host are still booting (48 card loads).

Earlier figures for PCIe Gen2 x16 CMP 170HX cards (`+14.8%` NCCL P2P AllReduce, `-9.8%` / `-15.1%` FlashInfer PCIe IPC latency, both against the stock driver's mailbox P2P path) are withdrawn: no raw logs of those runs exist, and at Gen4 against a stock driver with the same static BAR1 P2P both collectives are at parity.

- **>64 GiB Late-IPC Placement & 16-Context Stress:** Verified filling 74 GiB (>64 GiB BAR1) before allocating a 4 MiB FlashInfer PCIe IPC workspace (lands below 64 GiB with zero warnings and bit-exact reductions) and 16 simultaneous CUDA + Managed contexts (`UVM_SET_RANGE_GROUP`) across 4 GPUs with zero leaks, warnings, or Xids.

### Zero-CUDA Direct RMAPI Single-GPU & Multi-GPU Inference ([`llm-asm-ga100`](https://github.com/darkmaniac7/llm-asm-ga100))

`nvidia_rs.ko` also drives bare-metal RMAPI/UVM ioctl engines with zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, and zero `libc`. Paired with the GA100 (`sm_80`, `QMDV02_04`) single-GPU and multi-GPU TP2/TP4/TP8 Turbo-v3 engine ([`darkmaniac7/llm-asm-ga100`](https://github.com/darkmaniac7/llm-asm-ga100), upstream [PR #109](https://github.com/alesha-pro/llm.asm/pull/109), `539 KiB` static x86-64 ELF with unified R615/R580 channel-alloc fallback, auto-NUMA Dual-Socket 64 MiB hierarchical AllReduce, Push-Only BAR1 P2P Mesh with mixed-GPU guard, and `49 KiB` multi-GPU OpenAI HTTP/SSE server) running `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`20.49 GiB`):

| GPU & Configuration | `pp512` Prefill | `tg64` / `tg128` Decode | vs CUDA `llama-bench` |
|---|---:|---:|---|
| **CMP 170HX 48GB** (`1140 / 1215 MHz`), **`nvidia_rs.ko` (`gsp_abi=580`) + `llm.asm`** | **`5,251.3 tok/s`** | **`285.5 tok/s`** (`tg128`) | **`+26.7%` / `1.87x`** (`152.4` stock) |
| **TP1 NVIDIA A100 80GB PCIe** (`128 SMs`, stock `1410 / 1512 MHz`), `llm.asm` | **`7,316.6 tok/s`** | **`302.8` / `298.1 tok/s`** | **`+27.1%` / `1.96x`** (`154.1` `llama-bench`) |
| **TP1 CMP 170HX 80GB** (`126 SMs`, `+250` GPC VF OC), `llm.asm` | **`7,905.5 tok/s`** | **`356.4` / `353.0 tok/s`** | **`+38.4%` / `2.22x`** (`160.9` `llama-bench`) |
| **TP2 A100 80GB PCIe** (auto-NUMA sysmem, `--ar-bf16`), `llm.asm` | **`5,248.8 tok/s`** | **`342.7` / `336.6 tok/s`** | **`2.24x`** (`152.7` `-sm layer`) |
| **TP2 CMP 170HX PHB** (Push-Only `--p2p --ar-bf16`, stock), `llm.asm` | **`6,427.8 tok/s`** | **`376.8` / `380.0 tok/s`** (`383.5` FP32) | **`2.47x`** (beats TP1 CMP prefill!) |
| **TP2 CMP 170HX PHB** (Push-Only `--p2p --ar-bf16`, `+250` OC), `llm.asm` | **`6,487.0 tok/s`** | **`407.1` (FP32) / `417.2 tok/s`** | **`2.70x`** |
| **TP4 CMP 170HX** (Owner-CTA auto-NUMA sysmem, `--ar-bf16`, stock / `+250` OC), `llm.asm` | **`5,016.7` / `5,030.7 tok/s`** | **`367.6` / `403.3 tok/s`** (`tg128`) | **`2.87x` / `3.14x`** (`128.3` `-sm layer`) |
| **TP4 Mixed 2x A100 + 2x CMP** (Socket 0, `--p2p` guard -> sysmem, `--ar-bf16`), `llm.asm` | **`4,967.8 tok/s`** | **`359.5` / `358.8 tok/s`** | mixed-GPU safe fallback |
| **TP8 ALL 8 GA100 (`640 GiB`, `984 SMs`, Dual-NUMA Hier, `--ar-bf16`)**, `llm.asm` | **`4,586.9 tok/s`** | **`294.5` / `300.2 tok/s`** | **`2.30x`** (`130.5` `-sm layer`) |

- **8-Card GA100 (`640 GiB`, `984 SMs`) P2P, NCCL & Flashed A100 80GB PCIe Hardware ECC Findings:**
  - **Flashed A100 80GB PCIe (128 / 124 SMs):** BAR0 registers confirm native `OPT_ECC_EN=1`, `OPT_SS_DP=0`, and `FBPA_BCAST ECC_CTRL=0x41` across all `12/12` FBPAs, `79.28 GiB` CUDA usable VRAM, `128 GiB` BAR1, and 8-slice MIG; simultaneous 6-pattern stress verified **`1,824 GiB` (`1.78 TiB`)** across both A100s at `1,446 GB/s/card` with **`0` mismatches and `0/0` volatile & aggregate ECC errors**. Stock A100 (`1410 MHz`, `324.69 TF` BF16, `467.50 TOPS` INT8, `22.82 TF` FP64-TC) beats `+300 MHz` OC CMP 170HX (`294.81 TF` BF16, `391.71 TOPS` INT8, EDPp-clamped at `~185 W`) by `+10%` to `+21%` on Tensor Core GEMMs, while CMP wins HBM2e bandwidth (`2,007.1 GB/s` vs `1,691.3 GB/s`).
  - **8x8 P2P & NCCL Matrix (PCIe Gen4 x16):** `CMP <-> CMP` PHB reaches **`47.71 GB/s`** bidirectional P2P (`10.99 GB/s` NCCL P2P AllReduce at TP2, `10.97 GB/s` at TP4 and TP6 cross-NUMA `480 GiB`, `2.43x` vs SHM); `A100 <-> A100` reaches **`39.10 GB/s`** bidirectional. Mixed `CMP (64 GiB BAR1) -> A100 (128 GiB BAR1)` peer copies drop 40x to `0.68 GB/s` and sustained SM push triggers GSP timeout (`Xid 119`), so mixed A100+CMP groups should use `NCCL_P2P_DISABLE=1` / coherent sysmem (`5.88 us` TP2, `9.72 us` TP4, `16.14 us` TP8 wire AllReduce latency).
- **Hygiene & parity:** Single-GPU `max_abs_diff = 0.000000e+00` (`exact_bytes = True`) across all `248,320` logits; multi-GPU `TP2 == TP4` character-for-character identical across 48 greedy tokens and exact top-1 `argmax` across TP2/TP4/TP8 (`0` Xids, `0` kernel warnings on module unload).

- **vLLM SM80 Serving Companion ([vllm-ga100-turbo](https://github.com/darkmaniac7/vllm-ga100-turbo)):** Zero-fork vLLM plugin for GA100 / CMP 170HX pairing SM80 SASS AllReduce, Turbo v5 FP32-exact contention-free BAR1 P2P Ring/RD/Hier2D collectives (`VLLM_GA100_TURBO=kimi`), Q8_0 dense and LM-head kernels, fused shared-expert, and half2-LOP3 MoE kernels (+52.2% Qwen3.5 TP1 decode, +64.6% TP4 decode, 2.53x GLM-5.3 TP4 prefill, and +20.1% TP8 decode on unmodified vLLM).

### Bare-Metal 8x Native A100 80GB PCIe (`0x20b5`, 640 GiB HBM2e HW ECC) Qualification

Verified end-to-end on an 8-GPU dual-socket PCIe Gen4 x16 server with `gsp_abi=615 bringup=9 runtime_engines=1 ga100_bar1_p2p=1 gsp_vmm_ipc=1 uvm_pt_vidmem=4 pin_mode=1 lazy_gpu_access=1 compute_policy_local=1 force_p2p=0x11`:

- **HW-ECC GSP-RM `0x90e6_0102` Support & 8-GPU Multi-Process Scaling:** Queries GSP-RM once per session via an ephemeral internal `0x90e6` handle for `NV90E6_CTRL_CMD_MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK` (required by CUDA `cuInit` when hardware ECC is active) and expands global GSP route / fast-control capacities (`512` clients, `1,024` VA spaces, `2,048` channels, `1,024` TSGs) for 8-rank multi-process `TP8` workloads.
- **8/8 Bring-Up, Auto BAR1 Probe & Fault Isolation:** All 8 cards bind at Gen4 x16 (`AER_UE=0`), report `81,920 MiB` and `Volatile Uncorr. ECC = 0` in `nvidia-smi`, pass `8/8` concurrent 1 GiB CUDA allocations (`cuMemGetInfo = 79.44 GiB`), resolve `uvm_pt_vidmem=4 -> 1` via median BAR1 write-combined store probe (`0.89-1.17 ns`), and pass `uaf-vram` MMU fault isolation and `residue-self` zero-leak checks.
- **148 GiB Simultaneous Class `0x71` Host Pinning (`pin_mode=1`):** Registered `6 x 16 GiB + 2 x 26 GiB` (`148 GiB` total) simultaneously across all 8 A100s with `25.0-26.4 GB/s` PCIe Gen4 H2D/D2H bandwidth on 16 GiB ranks, `20.9-24.4 GB/s` on 26 GiB ranks, and exact end-to-end DMA data integrity.
- **Expanded 64 MiB HBM2e Page-Table Pool (`16,384` Pages) & Larger `0x71` Fallback Pin Chunks:** Per-GPU `uvm_pt_vidmem` VRAM page-table pool expanded 4x (`16 MiB -> 64 MiB`, `16,384` 4 KiB pages, covering up to `32 GiB` of 4 KiB-paged host memory per rank with zero sysmem page-table spill in multi-process serving; verified `uvm_pt_pool_hwm=16384` under `148 GiB` simultaneous host pinning with `25.1-26.4 GB/s` H2D/D2H and `0` RMAPI warnings), paired with per-GPU `uvm_pt_pool_stats` (`in_use/hwm/cap/fallbacks`) sysfs accounting, `16,384`-page (`64 MiB`) fallback pin batches, and `size=%u` `NVOS54` `RM_CONTROL` diagnostic logging.
- **Native A100 80GB HBM2e Runtime Clock Ceiling (`NDIV=68` / `1,836 MHz`):** Platform `ga100_hbm_ndiv` guard auto-detects native A100 80GB HBM2e boot clocks (`boot_ndiv >= 56`) and raises the validated ECC-on ceiling from HBM2 (`57`/`54`) up to `68` (`1,836 MHz`) while keeping HBM2 SKU ceilings unchanged.
- **Live Multi-GPU BAR1 P2P & NCCL Collectives (`vllm-ga100-turbo` v5 on `nvidia_rs.ko`):**
  - `TP4` single-socket quad: `0` element diffs (`max=0`, `rel_l2=0.000e+00`) across all captured Kimi `q225` fixtures, `20/20` mutating CUDA Graph replays bit-exact, `RD_FP32` `12.54 us` at `1x3584` (`1.53x` vs PyNCCL), `RingFID_FP32` `15.87 us` at `4x3584` (`1.58x` vs PyNCCL), `22.22 us` at `4x7168`, `32.00 us` at `12x7168` (`5.05x` vs Stock AR), and `1,409.54 us` at `1536x7168` (`21 MiB` PyNCCL, matching proprietary 615).
  - `TP8` dual-socket all 8 A100s (`Hier2D_FP32`): passes adversarial FP32 cancellation and `20/20` mutating CUDA Graph replays across decode and prefill with `0` RMAPI warnings.
- **Clean 8-GPU Teardown:** `8/8` hardware CE background scrub sweeps (`0` failures, `0` unscrubbed bytes) and clean `unbind` + `rmmod` with `0` kernel warnings and `0` unexpected Xids.

### Blackwell GB202 (`RTX PRO 6000`) & Unified GA100 CE Page-Table Writer + BAR1 P2P

This unified branch runs a single `nvidia_rs.ko` binary across both **Ampere GA100** (`A100` / `CMP 170HX`) and **Blackwell GB202** (`RTX PRO 6000 Blackwell`) GPUs:

- **Opt-In Copy Engine VRAM Page-Table Writer (`uvm_pt_ce_write=1`):** Replaces CPU BAR1 loops for bulk 4 KiB VRAM page-table updates with dedicated Copy Engine DMA batches, reducing bulk PTE writes from hundreds of milliseconds to milliseconds with automatic per-GPU fallback tracking:
  - **RTX PRO 6000 Blackwell (GB202, PCIe passthrough, `vram_scrub_ce_gb202=1 uvm_pt_vidmem=1 uvm_pt_ce_write=1 sysmem_large_pte=2`):** `7,201` CE DMA page-table writes (`29.07 MB` in `14.93 ms`, `1.95 GB/s`, `0` fallbacks), `26.14 / 28.19 GB/s` pinned PCIe H2D/D2H, `7.24 s` standard / `10.08 s` large AI workload pass, 8 GiB VRAM residue check pass, UAF fault isolation pass, `0` leaks, `0` unexpected Xids, and clean full-GPU restore.
  - **8x Native A100 80 GB PCIe (GA100, `uvm_pt_vidmem=4 uvm_pt_ce_write=1 ga100_bar1_p2p=1 gsp_vmm_ipc=1 fb_carve_top_down=1 sysmem_large_pte=2`):** `565,355` CE DMA page-table writes across all 8 GPUs (`2.32 GB` of 4 KiB VRAM page tables in `249.8 ms` aggregate, `9.27 GB/s`, `0` fallbacks across all 8 GPUs), 8-process simultaneous `148 GiB` host-KV pin (`36.47 s` 4 KiB / `23.44 s` 2 MiB THP), `26.30 / 26.37 GB/s` Gen4 H2D/D2H with exact DMA integrity, `0` RMAPI warnings, `0` Xids, and `8/8` verified unloads.
- **Blackwell GB202 MMU V3 Static BAR1 P2P (`gb202_bar1_p2p=1`, `gsp_vmm_ipc=1`):** Unified alongside GA100 MMU V2 BAR1 P2P with MMU V3 4K/64K/2M/512M peer PTEs, 52-bit physical address reach, homogeneous `(Blackwell2, Blackwell2)` / `(Ampere, Ampere)` peer gating (automatically excluding heterogeneous Ada/L4 or cross-family peers), and WPR2 bounds clamping.
  - **Live 2x RTX PRO 6000 Blackwell Peer-to-Peer Qualification (PCIe passthrough, `gb202_bar1_p2p=1 uvm_pt_ce_write=1`):** Both GPUs bound simultaneously with exact bidirectional SM direct peer writes and Copy Engine peer copies from `4 KiB` through `64 MiB`, `276` CE-PT ops per GPU (`0` fallbacks), `0` host IOMMU faults, `0` PCIe AER errors, `0` Xids, and clean full-GPU restore:

| Payload | Stock Driver (fwd / rev, GB/s) | **`nvidia_rs.ko` Unified (fwd / rev, GB/s)** |
|---|---:|---:|
| `4 KiB` | `0.46 / 0.69` | `0.39 / 0.54` |
| `64 KiB` | `4.83 / 6.87` | `5.16 / 6.24` |
| `2 MiB` | `25.08 / 26.37` | `24.07 / 25.36` |
| **`64 MiB` (32 reps)** | `27.54 / 27.35` | **`28.09 / 28.18`** (`+2.0% / +3.0%`) |

### Quick Start for GA100 / CMP 170HX

```sh
# Load nvidia_rs.ko for GA100 with GSP-RM 615.71.09 (use gsp_abi=580 for 580.178.04 userspace)
sudo insmod kernel-open/nvidia_rs.ko \
  pci_target="0000:81:00.0,0000:a1:00.0,0000:c1:00.0,0000:c2:00.0" \
  bringup=9 runtime_engines=1 gsp_abi=615 \
  ga100_bar1_p2p=1 gsp_vmm_ipc=1 uvm_pt_vidmem=1 force_p2p=0x11 \
  unpriv_profiling=0 \
  NVreg_RegistryDwords="RmForceEnableGen2=1;RMPcieLinkSpeed=0x5"
```

> **Note on device permissions:** Keep `/dev/nvidia-rs-*` device nodes root-owned (`0600`, the default) on multi-user systems. Use `gsp_abi=580` when pairing with `580.178.04` firmware/userspace and `gsp_abi=615` when pairing with `615.71.09`.


---

## Performance vs. Proprietary NVIDIA `580.178.04` (Tesla V100-SXM2-32GB)

### Single-GPU & 2-GPU NVLink Head-to-Head (Identical VFIO VMs, `0000:b2/b3:00.0`)

| Benchmark | Proprietary `580.178.04` | **`nvdriver` (Default)** | Delta |
|---|---:|---:|---:|
| **PyTorch STREAM Triad** (768 MiB) | `821.85 GB/s` | **`1,041.72 GB/s`** | **+26.8% (>1 TB/s!)** |
| **HBM2 D2D Copy** (512 MiB) | `819.01 GB/s` | **`1,013.65 GB/s`** | **+23.8%** |
| **FP16 Tensor Core GEMM** (8192³) | `97.69 TFLOPS` | **`107.17 TFLOPS`** | **+9.7%** |
| **FP32 GEMM** (8192³) | `14.18 TFLOPS` | **`14.37 TFLOPS`** | **+1.3%** |
| **Memory-Bound LayerNorm + GELU** | `2.612 ms` | **`2.126 ms`** | **1.23× faster** |
| **`llama.cpp` Prompt Eval (`pp512`)** | `31,067 tok/s` | **`34,884 tok/s`** | **+12.3%** |
| **Transformer Layer Fwd + Bwd** | `13.245 ms` | **`12.885 ms`** | **+2.7% faster** |
| **CUDA Graph 50-op Replay** | `76.17 µs` | **`80.20 µs`** | **95.0% parity** |
| **PCIe Pinned H2D / D2H** (256 MiB) | `12.39 / 13.16 GB/s` | **`12.40 / 13.16 GB/s`** | **100% parity** |
| **2-GPU NVLink 2.0 `NV2` Bidir / Unidir** | `94.0 / 48.1 GB/s` | **`96.98 / 48.49 GB/s`** | **+3.2% (25.781 Gbps)** |

### Bare-Metal 8× Tesla V100-SXM2-32GB (`geodd03`, 256 GiB VRAM)

| Workload | Measured on `nvidia_rs.ko` |
|---|---|
| **8× V100 HBM2 STREAM Triad (`1107 MHz`)** | **`8,334.1 GB/s` (`8.33 TB/s`)** aggregate (`1,041.3–1,041.9 GB/s` per GPU) |
| **8-GPU PyTorch/NCCL `AllReduce` (FP16 256 MiB)** | **`59.71 GB/s` BusBW** (`34.12 GB/s` AlgBW, `max_err = 0.0`) |
| **8-GPU PyTorch DDP Transformer (92.4M, FP16 AMP)** | **`497,072 tok/s`** (`970.8 samples/s`, **`275.4 TFLOPS`** eff., `0.0e+00` weight parity) |
| **8-GPU Simultaneous FP16 / FP32 GEMM (`8192³`)** | **`776.14 TFLOPS` FP16 / `103.44 TFLOPS` FP32** aggregate (`1290 MHz`, `97.00–97.03 TFLOPS`/GPU; `106.8 TFLOPS`/GPU @ `1425 MHz`) |
| **8-GPU Layer-Split `llama.cpp` (`-sm layer`, 256 GiB)** | **`30,169.8 tok/s` `pp512`**, **`492.28 tok/s` `tg128`** across all 8 GPUs |

See [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md) for the complete 3-way benchmark breakdown (including stock-clock `877.5 MHz` vs. unlocked `1107 MHz` HBM2).

---

## Supported GPUs (At a Glance)

| Family | Representative GPUs | Status |
|---|---|---|
| **Volta (`GV100`)** | Tesla V100 PCIe / SXM2 16GB & 32GB, Quadro GV100, Titan V, **CMP 100-210** | **Live physical silicon verified (0-diff)** on 8× V100-SXM2-32GB (with default `1107 MHz` HBM2 + dynamic P0 boost + 25.781 Gbps NVLink 2.0) |
| **Maxwell & Pascal** | GTX 750–1080 Ti, Titan X, Tesla M40/M60/P4/P40/P100 | **Native Rust HALs implemented & Unicorn-verified offline** *(awaiting physical silicon test)* |
| **Ampere (`GA100`)** | **CMP 170HX** (8 GB / 10 GB / 48 GB / 80 GB), **A100** PCIe | **Live physical silicon verified** on 4x 80 GiB CMP 170HX and 8x A100 80GB PCIe at PCIe Gen4 x16 (`GSP-RM 580` & `615`, BAR1 P2P, VMM IPC, CE scrubber, vLLM TP4) |
| **Turing, Ampere (GA10x), Hopper, Ada, Blackwell, Rubin** | RTX 20/30/40/50 series, T4, H100/H200, L40S, B100/B200/GB200, GR100, CMP 30HX-90HX | **GSP-RM (`620.70.06` / `615` / `580`) + MMU V2/V3 HALs wired & verified offline** *(physical bring-up in progress)* |

For the full **43-chip architecture matrix**, **verified workload parity table**, and **disassembly-backed table of unlocked NVIDIA restrictions**, see **[docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md)**.

---

## Quick Start

### Prerequisites
- Linux `x86_64` or `arm64` (`aarch64`) with kernel headers (`/lib/modules/$(uname -r)/build`)
- Rust toolchain with `x86_64-unknown-none` (or `aarch64-unknown-none` for ARM64/SBCs) target
- Existing NVIDIA userspace libraries (`libcuda.so`, `nvidia-smi`, etc.)

### Build & Validate
```sh
# Build nvidia_rs.ko and run the 30-step unit, oracle, QEMU guest & kernel-hygiene gate
sh tools/validate_all.sh

# ARM64 / SBC PCIe build (RK3588, Ampere Altra, Apple Silicon Linux)
ARCH=arm64 make modules

# Optional: x86_64 Unicorn binary oracles & companion module bridges
python3 tools/mock_gv100_diff.py
make uvm-bridge && python3 tools/check_uvm_symbol_conformance.py
make modeset-bridge && python3 tools/check_modeset_symbol_conformance.py
```

### Install & Useful Module Options
Use `./install.sh` (supports Secure Boot MOK signing) or configure `/etc/modprobe.d/nvidia_rs.conf`:

```text
options nvidia_rs pci_target=* runtime_engines=1
```

Key tunable parameters:
- `v100_hbm_ndiv=82` *(default, runtime-writable `0644`)* — GV100 / CMP 100-210 HBM2 clock divider (`82` = `1107 MHz` V100S spec / +26.2%, `80` = `1080 MHz` / +23%, `78` = `1053 MHz` / +20%, `0` = stock `877.5 MHz`).
- `v100_p0_gpc_ndiv=190` *(default, runtime-writable `0644`, auto-capped to `172` / `1290 MHz` unless Level-3 HS voltage scaling succeeds)* — GV100 dynamic P0 boost GPC NAFLL divider; can be updated live via `/sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv` without reloading the module.
- `v100_p0_volt_uv=0` *(default, experimental)* — Optional GV100 LOGIC rail voltage target in µV (hard-clamped to `[800_000, 1_050_000] µV` in `<= 25 mV` steps; `0` keeps VBIOS boot voltage and caps GPC to `1290 MHz`).
- `unlock_ada_tensor=0` *(opt-in)* — Pre-GSP Ada Lovelace (`AD10x` / RTX 40-series) SM Speed-Select FP32-accumulate Tensor Core unlock (`SS0 = 0x88888888`, `SS1 = 0x8`, PLM-guarded).
- `dyn_bar1_p2p=1` *(default)* — Enables Dynamic BAR1 P2P (`RMDynBar1P2PEnable=1` + `RMDisableFeatureDisablement=1` + `RMForceP2PType=2`) in the GSP-RM registry alongside `EnableResizableBar=1`.
- `unpriv_profiling=1` *(default)* — Allows non-root userspace CUPTI / `ncu` / `nsys` hardware performance counters (`RMRestrictProfilingToAdminUsers=0`).
- `disable_ecc=0` *(opt-in)* — Zero-reboot dynamic ECC disable toggle across RMAPI, UVM, and GSP-RM without flashing InfoROM.
- `live_pci_irq=1` *(default)* — Enables storm-guarded hardware MSI-X/PCI IRQ servicing across PFIFO, PGRAPH, PMU, THERM, and HUB/MMU (`live_pci_irq=0` to disable).
- `enable_resizable_bar=1` *(default)* — Automatically expands BAR1 to the largest supported ReBAR aperture.
- `force_p2p=0x11` *(default)* — Enables PCIe P2P Read+Write (`0x211` opts into PCIe P2P Atomics).
- `gsp_abi=620` *(default)*: Selects GSP-RM ABI framing (`580` for `580.178.04`, `615` for `615.71.09`, `620` for `620.70.06`).
- `ga100_bar1_p2p=1` *(opt-in for static BAR1 P2P)*, `gsp_vmm_ipc=1`, `uvm_pt_vidmem=1`: Enables bare-metal AMD EPYC static BAR1 P2P, VMM/CUDA IPC sharing, and VRAM-resident UVM page tables on GA100.
- `pin_mode=1` *(opt-in)*: Pins class `0x71` user pages (`cuMemAllocHost`, `cuMemHostRegister`) before the RM lock is taken, with one `pin_user_pages` call. Processes that pin host memory at the same time no longer queue behind each other.
- `event_mirror_hint=1` *(opt-in)*: Rebuilds the event wake mirror after an RM alloc or free from remembered object-route slots instead of one route-table scan per registered event. The mirror it writes is identical; the saving grows with the number of processes on the driver.
- `vram_scrub_ce=1`, `vram_scrub_bg=1`, `vram_scrub_ce_lanes=8`: Controls multi-lane hardware Copy Engine VRAM zeroing and background housekeeping-CPU scrubbing on GA100.
- `NVreg_RegistryDwords` / `NVreg_RegistryDwordsPerDevice`: Forwards PCIe link-speed overrides (`RMPcieLinkSpeed`, `RmForceEnableGen2`) into GSP-RM boot system info.
- `system_memory_pool_retain_mb=0` *(default)* — Trims cached system-memory pages on client close so `MemAvailable` stays accurate.

### Live `/sys/class/hwmon` Telemetry & Runtime Clock Tuning
Every GPU exposes a native Linux `hwmon` sensor node (`name = nvdriver`) readable by `lm-sensors`, `btop`, `nvtop`, and Prometheus `node_exporter`, and GV100 clocks can be adjusted live without reloading `nvidia_rs.ko`:

```sh
# Read live per-GPU sensors directly from sysfs (no libnvidia-ml.so required)
for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = "nvdriver" ] && \
    echo "$h: $(( $(cat $h/temp1_input)/1000 ))C $(( $(cat $h/power1_average)/1000000 ))W gpc=$(cat $h/gpc_clock_mhz)MHz mem=$(cat $h/mem_clock_mhz)MHz util=$(cat $h/gpu_util_pct)%"
done

# Dynamically tune GV100 GPC NAFLL clock live (takes effect within 1 s, no reload)
echo 160 | sudo tee /sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv   # 1200 MHz
echo 172 | sudo tee /sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv   # 1290 MHz
```

### Safe Live Testing in a Disposable VFIO VM
```sh
# Single-GPU CUDA Parity Suite v19 on a VFIO-bound Tesla V100
sudo python3 tools/vm/run_vfio_guest.py --bdf 0000:b3:00.0 --driver rust
```

---

## `580.178.04` Subsystem Parity & Kernel Module Suite

`nvdriver` ships **4 standalone Linux kernel modules** (`nvidia_rs.ko` with integrated UVM, `nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, and `nvidia_rs_peermem.ko`) with **100% Linux UVM ioctl parity (`73/73`)**, **2,096/2,096 RM controls dispatched**, and **899 passing Rust unit/oracle tests**:

| Domain | Ported Subsystems (`src/nvidia/src/` & `kernel-open/`) |
| :--- | :--- |
| **Compute, Scheduling & Sync** | `CILP` / `GFXP` preemption (`cilp_preempt.rs`), Persisting L2 `EVICT_LAST` (`l2_cache.rs`), Explicit Sync `dma_fence` timelines `0x00da` (`sync_timeline.rs`), NVIDIA MPS (`UVM_REGISTER_MPS_*`), Async CE VRAM/ECC Scrubber (`mem_scrub.rs`) |
| **Memory, UVM & P2P** | 100% Linux UVM ioctls (`73/73`), Linux HMM / SVA-ATS (`uvm/hmm.rs`), Thrashing/Prefetch heuristics (`uvm/perf_heuristics.rs`), Access Counter Notify Buffer `0xc365`, Native `dma-buf` P2PDMA (`NV_ESC_EXPORT_TO_DMABUF_FD`), `nvidia_rs_peermem.ko` |
| **Telemetry, Debug & Reliability** | HWPM (`0x90cc`/`0xb0cc`/`0xb1cc`/`0xb2cc`) & `cuda-gdb` (`0x83de`/`0x83df`) + 13 `UVM_TOOLS_*` ioctls, SPI/PROM InfoROM (`inforom_spi.rs`), ECC Poison Xid 94/95 containment (`ecc_poison.rs`), RC Watchdog (`rc_watchdog.rs`), FECS Ctxsw Timeout Dump (`ctxsw_dump.rs`), GSP CrashCat decoder (`crashcat.rs`), stock `NVRM: Xid` logs, full `/proc/driver/nvidia/` tree |
| **Power, Thermals & Interconnect** | Full PMU task stack `VFE→THERM→VOLT→CLK→PMGR→PERF` (`pmu_task_stack.rs`), LPWR `GR-PG`/`MSCG`/`ELPG` (`lpwr_pg.rs`), RTD3 & S3 VRAM preservation (`rtd3_pm.rs`), Fan 2.0/3.0 PWM (`fan_cooler.rs`), PCIe Gen1–5 & ASPM (`pcie_bif.rs`), NVLink 2.0 telemetry (`nvlink_telemetry.rs`), NVLink-C2C (`nvlink_c2c.rs`), NVSwitch/NVLS Multicast `0x00fd` (`nvls_multicast.rs`) |
| **Display, Media & Datacenter** | `nvidia_rs_drm.ko` (GEM/PRIME/KMS `/dev/dri/renderD*`), `nvidia_rs_modeset.ko` (`/dev/nvidia-rs-modeset`), EDID/vblank (`display_kms.rs`), DP AUX/DPCD (`dp_aux.rs`), VRR/G-Sync (`vrr_gsync.rs`), HDCP 1.x/2.2 (`hdcp.rs`), ACPI NBCI mux (`acpi_nbci.rs`), Video Falcons `NVDEC`/`NVENC`/`SEC2` (`video_falcon.rs`), `OFA`/`NVJPG` (`ofa_nvjpg.rs`), MIG `0xc637`/`0xc638` & IMEX (`mig_fabric.rs`), SR-IOV/vGPU `0xa080`–`0xa084` (`sriov_vgpu.rs`), Live GSP-RM queue/LIBOS/CC (`gsp_live.rs`) |

---

## Documentation & Deep Dives

- **[docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md)** — Full 43-GPU architecture matrix, verified workload & digest parity table, and complete NVIDIA artificial-restrictions unlock reference.
- **[docs/blog-nvidia-artificial-restrictions.md](docs/blog-nvidia-artificial-restrictions.md)** — Deep-dive write-up on the software locks discovered in NVIDIA's closed driver.
- **[reports/nvidia-580-artificial-restrictions-rea.md](reports/nvidia-580-artificial-restrictions-rea.md)** — Full reverse-engineering notes, disassembly, `.rodata` tables, and struct offsets.
- **[HANDOFF.md](HANDOFF.md)** — Detailed engineering log and verified artifact digests.

---

## Repository Layout

```text
.
├── src/nvidia/
│   ├── abi/                  # Stable C/Rust ABI definitions (nv_rs_abi)
│   ├── src/                  # Core #![no_std] Rust driver (nv_rs_core): gpu, mmu, fifo, rmapi, uvm
│   └── kernel/               # Linux kernel FFI & live GV100/GSP bring-up (nv_rs_kernel)
├── kernel-open/
│   ├── nvidia/               # Minimal Linux PCI/chardev/DMA/hwmon/dmabuf C shim -> nvidia_rs.ko
│   ├── nvidia-modeset/       # Standalone /dev/nvidia-rs-modeset module -> nvidia_rs_modeset.ko
│   ├── nvidia-drm/           # Standalone Linux DRM GEM/PRIME/KMS module -> nvidia_rs_drm.ko
│   ├── nvidia-peermem/       # Standalone GPUDirect RDMA peermem bridge -> nvidia_rs_peermem.ko
│   ├── uvm_bridge/           # 76-symbol CONFIG_MODVERSIONS bridge -> nvidia_rs_uvm_bridge.ko
│   └── modeset_bridge/       # nvidia_get_rm_ops bridge -> nvidia_rs_modeset_bridge.ko
├── docs/                     # Parity/unlock tables & technical write-ups
├── tools/                    # Validation gate, Unicorn binary oracles, VFIO VM harness & parity suites
├── dkms.conf                 # DKMS packaging for automatic rebuilds across kernel upgrades
└── install.sh                # Installer with Secure Boot MOK signing support
```

---

## Known Limitations & Roadmap

- **GV100 Dynamic V/F Above 1290 MHz:** Raising `NV_THERM_VID0_PWM_1` (`0x20344`, Priv Level 3) above VBIOS boot voltage (`~0.72 V`) for `1425–1530 MHz` across all silicon bins requires full PMU `VFE` + `THERM` + `CLK` + `VOLT` prerequisite bring-up. Until complete, `nvidia_rs.ko` safely caps GPC to `1290 MHz` by default whenever voltage scaling is inactive.
- **Other Non-Volta & Display-Attached Silicon:** Volta (`GV100`) and Ampere (`GA100`) compute workloads are validated on physical silicon; Maxwell, Pascal, Turing, GA10x, Ada, Hopper, Blackwell, Rubin, and display-attached GPUs are verified offline or in active bring-up.
- **GA100 PCIe Gen4 on Unlocked CMP 170HX:** Training unlocked CMP 170HX cards to PCIe Gen4 x16 requires the Gen3 RM speed walk followed by the E1 PHY initialization sequence, and cards should be warm-rebooted rather than driver-unloaded while trained above Gen2.
- **Discrete PCIe GPUs Only (x86_64 & ARM64):** Tegra integrated SoCs (Jetson Orin / Thor) are not supported.
- **Large VRAM allocations on a nearly full GA100:** the CPU-RM allocator hands out every user VRAM block as one physically contiguous extent. In a 5-stage, 8-rank pipeline start that fills each A100 to 65-68 GiB, two stages failed when a 1.15 GiB allocation was refused (`NV_ERR_NO_MEMORY`) with 12-13 GiB free in smaller holes; the stock driver serves such a request from scattered pages. Loads that fill a card beyond about 80% while still allocating GiB-sized temporaries can fail until large blocks can be backed by several extents.
- **dma-buf export of VRAM is off by default:** `NV_ESC_EXPORT_TO_DMABUF_FD` answers `NV_ERR_NOT_SUPPORTED` and CUDA reports `DMA_BUF_SUPPORTED=0`, so NCCL's NET/IB transport runs without GPUDirect RDMA (host staging). The only export path today is the unchecked `dmabuf_export_raw_bar1=1`.
- **Namespace launcher and RDMA:** the launcher's private, read-only `/dev` holds no `/dev/infiniband`, so NCCL finds no RDMA device, falls back to sockets and cannot connect to ranks that use NET/IB. Until the launcher can present extra device directories, the host directory has to be mounted beside and linked into `/dev` before the workload starts.

---

## Credits & Acknowledgments

- **[arikamidotnet](https://github.com/arikamidotnet)** & **[FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader)** (MIT): Live GV100 / Tesla V100 HBM2 memory-clock unlock (`0x98BC98` multicast HBMPLL coefficient programming, `PMC_BOOT_0` canary, PRI-ring write-only safety window, 16-partition lock + readback verification, and 36-bit hardware DRAM cycle-counter metering), along with the upstream research it credits (`cmpunlocker`, `170tune`, `CMP100-210`).
- **[Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock)** & **[JustAResearcher/gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada)**: Ada Lovelace (`AD10x`) pre-GSP SM Speed-Select (`SS0`/`SS1`) FP32-accumulate Tensor Core unlock research.
- **[Cinderella-Man/geforce-dynbar1-p2p](https://github.com/Cinderella-Man/geforce-dynbar1-p2p)** & **[tinygrad/open-gpu-kernel-modules](https://github.com/tinygrad/open-gpu-kernel-modules)**: Consumer GeForce Dynamic BAR1 P2P (`RMDynBar1P2PEnable`) & P2P unlock research.
- **[us4us/nvidia-open-gpu-kernel-modules](https://github.com/us4us/nvidia-open-gpu-kernel-modules)** & **[scottjg/nvidia-armsbc](https://github.com/scottjg/nvidia-armsbc)**: Mainline Linux `dma-buf` / P2PDMA export and non-coherent ARM64 SBC PCIe support inspiration.
