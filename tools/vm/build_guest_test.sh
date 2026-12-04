#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm-module"
mkdir -p "$OUT"
for source in pci_adapter dma_adapter irq_adapter clock_adapter nano_timer_adapter event_work_adapter rom_buffer scheduling_adapter thread_adapter thread_state_adapter rom_fw_adapter gpu_owner memory_copy clock_store_adapter registry_adapter software_manager_adapter; do
 cp "$ROOT/kernel-open/nvidia/$source.c" "$ROOT/kernel-open/nvidia/$source.h" "$OUT/"
done
cp "$ROOT/kernel-open/nvidia/gpu_bridge.h" "$ROOT/kernel-open/nvidia/system_memory_bridge.h" "$ROOT/tests/vm/gpu_close_fault.c" "$OUT/"
# RM API control node: the production adapter, driven from guest userspace.
cp "$ROOT/kernel-open/nvidia/rmapi_node.c" "$ROOT/kernel-open/nvidia/rmapi_node.h" "$ROOT/kernel-open/nvidia/rmapi_sysmem_chunk.h" "$ROOT/kernel-open/nvidia/dmabuf_p2p.c" "$ROOT/kernel-open/nvidia/dmabuf_p2p.h" "$ROOT/kernel-open/nvidia/ioctl_policy.h" "$ROOT/kernel-open/nvidia/rmapi_bar1_rule.h" "$ROOT/kernel-open/nvidia/rmapi_fb_bg_cpu.h" "$ROOT/kernel-open/nvidia/rmapi_prepin.h" "$OUT/"
gcc -O1 -Wall -Wextra -Werror -static -o "$OUT/rmapi_user_test" "$ROOT/tests/vm/rmapi_user_test.c"
cp "$ROOT/tests/vm/edu_adapter_test.c" "$ROOT/tests/vm/rom_fw_test.c" "$ROOT/tests/vm/rom_fw_test.h" "$OUT/"
cp "$ROOT/tests/vm/rom_cpu_test.c" "$ROOT/tests/vm/fault_word_test.c" "$ROOT/tests/vm/fault_word_test.h" "$OUT/"
cp "$ROOT/tests/dma-mock/page_table_oracle.c" "$ROOT/abi/mmu/volta_dev_mmu.h" "$ROOT/abi/mmu/gp100_dev_ram.h" "$ROOT/abi/mmu/gv100_dev_ram.h" "$OUT/"
cd "$ROOT"
RUSTC=${RUSTC:-$HOME/.cargo/bin/rustc}
RUSTFLAGS="--cfg=nv_rs_build_product_resolved --cfg=nv_rs_edu_guest --edition=2021 --target=x86_64-unknown-none -C opt-level=2 -C panic=abort -C relocation-model=static -C code-model=kernel -C llvm-args=--max-store-memcpy=4096 -C llvm-args=--max-store-memset=4096 -C no-redzone=yes -C force-frame-pointers=yes -C overflow-checks=yes -C embed-bitcode=yes"
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$OUT/libnv_rs_abi.rlib"
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" -o "$OUT/libnv_rs_core.rlib"
"$RUSTC" $RUSTFLAGS --crate-name vm_rust_backing --crate-type=staticlib -C lto=fat tests/vm/rust_backing.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$OUT/libnv_rs_core.rlib" -L dependency="$OUT" -o "$OUT/libvm_rust_backing.a"
ld -r --gc-sections --whole-archive "$OUT/libvm_rust_backing.a" --no-whole-archive -u vm_rust_backing -u vm_rust_backing_size -u vm_rust_backing_align -u vm_gpu_lease_size -u vm_gpu_lease_acquire -u vm_gpu_lease_ready -u vm_gpu_lease_drop -u vm_gpu_registers_size -u vm_gpu_registers_acquire -u vm_gpu_registers_read -u vm_gpu_registers_write -u vm_gpu_registers_drop -u vm_gpu_locked_size -u vm_gpu_locked_acquire -u vm_cold_msi_config -u vm_gpu_locked_read -u vm_gpu_locked_write -u vm_gpu_locked_drop -u vm_gpu_waited_acquire -u vm_native_memory -u vm_gpu_registry_probe -u vm_gpu_registry_removed -u vm_nano_timer -u vm_os_event -u vm_device_software -u vm_first_open_cpu_state -u vm_software_manager_init -u vm_software_manager_shutdown -u vm_nano_size -u vm_nano_hold -u vm_nano_removed -u vm_host_services -u vm_host_irq_services -u vm_thread_state -u nv_rs_gpu_state_size -u nv_rs_gpu_state_align -u nv_rs_gpu_prepare_owned -u nv_rs_gpu_set_probe_identity -u nv_rs_gpu_first_open -u nv_rs_gpu_registry_publish -u nv_rs_gpu_registry_retire -u nv_rs_gpu_mark_removed -u nv_rs_gpu_release_driver -u nv_rs_gpu_retry_cleanup -u nv_rs_gpu_close -u nv_rs_sysmem_state_size -u nv_rs_sysmem_state_align -u nv_rs_sysmem_prepare -u nv_rs_sysmem_allocate -u nv_rs_sysmem_close -u nv_rs_rmapi_state_size -u nv_rs_rmapi_state_align -u nv_rs_rmapi_init -u nv_rs_rmapi_gpu_add -u nv_rs_rmapi_gpu_remove -u nv_rs_rmapi_gpu_minor -u nv_rs_rmapi_gpu_open -u nv_rs_rmapi_gpu_set_status -u nv_rs_rmapi_attach_register_count -u nv_rs_rmapi_attach_register -u nv_rs_rmapi_gpu_needs_registers -u nv_rs_rmapi_gpu_attach_registers -u nv_rs_rmapi_set_host_bridge -u nv_rs_rmapi_set_force_p2p -u nv_rs_rmapi_set_p2p_policy -u nv_rs_rmapi_set_gsp_vmm_ipc -u nv_rs_rmapi_set_gpu_p2p_topo -u nv_rs_rmapi_set_gsp_abi -u nv_rs_ga100_hbm_apply_all -u nv_rs_ga100_hbm_backoff_worker -u nv_rs_rmapi_gpu_release -u nv_rs_rmapi_register_fd -u nv_rs_rmapi_prepare -u nv_rs_rmapi_nested_plan -u nv_rs_rmapi_execute -u nv_rs_rmapi_copy_fault -u nv_rs_rmapi_close -u nv_rs_rmapi_rc_recover_fault -u nv_rs_rmapi_gsp_rc_flush -u nv_rs_fb_prescrub_plan -u nv_rs_fb_prescrub_run -u nv_rs_fb_prescrub_finish -u nv_rs_fb_bg_pass -u nv_rs_fb_bg_shutdown -u nv_rs_fb_bg_stop_gpu -u nv_rs_ce_scrub_shutdown_gpu -u nv_rs_modeset_register_gpu -u nv_rs_modeset_unregister_gpu -o "$OUT/rust_backing.o_binary"
objcopy --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table "$OUT/rust_backing.o_binary"
cat > "$OUT/Makefile" <<'MAKEFILE'
obj-m += nv_rs_edu_test.o
nv_rs_edu_test-y := edu_adapter_test.o pci_adapter.o dma_adapter.o irq_adapter.o clock_adapter.o nano_timer_adapter.o event_work_adapter.o rom_buffer.o rom_cpu_test.o scheduling_adapter.o thread_adapter.o thread_state_adapter.o rom_fw_adapter.o rom_fw_test.o fault_word_test.o gpu_owner.o gpu_close_fault.o memory_copy.o clock_store_adapter.o registry_adapter.o software_manager_adapter.o dmabuf_p2p.o rmapi_node.o rust_backing.o page_table_oracle.o
ccflags-y += -DNV_RS_PCI_TEST_EDU -DNV_RS_ROM_FW_VM_FIXTURE -Dnv_rs_dma_context_close=nv_rs_dma_context_close_inner
quiet_cmd_rustcopy = RUSTOBJ $@
      cmd_rustcopy = cp $< $@
targets += rust_backing.o
$(obj)/rust_backing.o: $(src)/rust_backing.o_binary FORCE
	$(call if_changed,rustcopy)
MAKEFILE
make -C "/lib/modules/$(uname -r)/build" M="$OUT" modules
python3 "$ROOT/tools/vm/verify_rust_guest.py"
