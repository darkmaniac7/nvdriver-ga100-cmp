# Kernel-version compat guards

Conditional compile guards and version-independent stock-parity patterns in the `kernel-open` C shims for Linux 5.15 through 7.3+.

## Stock-parity version-independent patterns

Where stock NVIDIA `580.178.04` avoids `#if LINUX_VERSION_CODE` guards altogether, we mirror stock directly:

- **`.llseek` omitted (`NULL`)** across `diagnostic.c`, `gpu_owner.c`, `uvm_node.c`, and `rmapi_node.c` (×2): matches stock `nvidia_fops` (`nv.c:227`) and `uvm_fops` (`uvm.c:1076`). Returns `-ESPIPE` on every kernel version (5.15–7.3+) without referencing the removed `no_llseek` macro (gone in v6.12).
- **`container_of()` for `struct timer_list`** in `nano_timer_adapter.c`: matches stock `common/inc/nv-timer.h:39` and works on every kernel version without `from_timer` / `timer_container_of` (v6.16) guards.
- **`#if defined(MAX_PAGE_ORDER)`** in `rom_fw_adapter.c`: matches stock `common/inc/nv-linux.h:335` (`order > MAX_PAGE_ORDER` on ≥6.8, `order >= MAX_ORDER` on older kernels and distro backports).

## Version guards

| Symbol | Boundary | Site |
|---|---|---|
| `HK_FLAG_*` -> `HK_TYPE_*` (`housekeeping_cpu`) | **5.18** | `rmapi_node.c` (`nv_rs_fb_bg_cpu_isolated`) |
| `vma->vm_flags` const (`vm_flags_set`/`vm_flags_clear`) | **6.3** | `rmapi_node.c` ×4, `uvm_node.c` ×1 |
| `cpu_is_isolated()` added | **6.4** | `rmapi_node.c` (`nv_rs_fb_bg_cpu_isolated`) |
| `pin_user_pages` loses its `vmas` argument | **6.5** | `rmapi_node.c` ×1 (`nv_rs_pin_user_pages`, the `pin_mode=1` early pin; `NULL` vmas before 6.5) |
| `PCI_IRQ_LEGACY` → `PCI_IRQ_INTX` | **6.10** | `irq_adapter.c` ×2 (via `NV_RS_PCI_IRQ_INTX`) |
| `MODULE_IMPORT_NS` string literal (`"DMA_BUF"`) | **6.13** | `dmabuf_p2p.c` |
| `alloc_pages_bulk_array[_node]` -> `alloc_pages_bulk[_node]` | **6.14** | `rmapi_node.c`, `uvm_node.c` |
| `hrtimer_init` → `hrtimer_setup` | **6.15** | `nano_timer_adapter.c` |

- Host-fixture builds (`NV_RS_*_HOST_FIXTURE`) do not pull `<linux/version.h>`. `tests/irq-mock/irq_mock.h` and `tests/rom-fw-mock/rom_fw_mock.h` define `LINUX_VERSION_CODE 0` and `KERNEL_VERSION(a,b,c)` so the guards preprocess cleanly on the host-fixture side.

## ENDBR / IBT (`CONFIG_X86_KERNEL_IBT=y` + `CONFIG_OBJTOOL_WERROR=y`)

- Stock `nv-kernel.o_binary` emits `endbr64` (`f3 0f 1e fa`) at indirect-call/vtable entries and omits it on direct-only internal functions.
- `utils.mk` auto-detects `CONFIG_X86_KERNEL_IBT=y` in `$(KERNEL_OUTPUT)/.config` (overridable via `NV_RS_KERNEL_IBT=1` / `NV_RS_KERNEL_IBT=0`). When enabled on `x86_64`, `RUST_KERNEL_FLAGS` adds `-Z cf-protection=branch -C jump-tables=no` (`-C jump-tables=no` avoids per-function `.rodata.<sym>` switch tables that objtool rejects with `--werror`).
- Because `-Z cf-protection=branch` is an unstable flag, IBT kernel builds should use a pinned nightly toolchain (e.g. `RUSTUP_TOOLCHAIN=nightly-2026-11-29 make modules`), while non-IBT kernels build on the default stable toolchain in `rust-toolchain.toml` (`1.100.0`).
- `tools/check_kernel_module.py` enforces `endbr64_at_data_relocation_targets` on `x86_64` whenever `CONFIG_X86_KERNEL_IBT=y`, `NV_RS_KERNEL_IBT=1`, or the built object emits `endbr64` entries. Both symbol and section-symbol relocations are resolved against disassembled function-entry addresses so valid function-entry targets pass and mid-function or non-`endbr64` targets fail. ARM64 objects are exempt from the x86 `endbr64` rule.
