#!/bin/sh
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$TASK_ROOT"
TASK_OUT="$TASK_ROOT/target/pci-bridge"
mkdir -p "$TASK_OUT"
RUSTC=${RUSTC:-$HOME/.cargo/bin/rustc}
cc -std=c11 -Wall -Wextra -Werror -I src/nvidia/kernel src/nvidia/kernel/pci-fixtures.c -o "$TASK_OUT/c-fixture"
"$TASK_OUT/c-fixture"
cc -std=c11 -Wall -Wextra -Werror -I src/nvidia/kernel -c tests/pci-mock/ffi.c -o "$TASK_OUT/c-adapter.o"
"$RUSTC" --edition=2021 --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$TASK_OUT/libnv_rs_abi.rlib"
"$RUSTC" --edition=2021 --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -o "$TASK_OUT/libnv_rs_core.rlib"
# The uvm_pt_vidmem rules of uvm_node.c (kernel-open/nvidia/uvm_pt_mode.h) against pt_pool.rs.
cc -std=c11 -Wall -Wextra -Werror -c tests/uvm-pt-mode/ffi.c -o "$TASK_OUT/uvm-pt-mode.o"
"$RUSTC" --edition=2021 --test --crate-name nv_uvm_pt_mode tests/uvm-pt-mode/ffi.rs --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -L dependency="$TASK_OUT" -C link-arg="$TASK_OUT/uvm-pt-mode.o" -o "$TASK_OUT/uvm-pt-mode"
"$TASK_OUT/uvm-pt-mode"
# The early pin of pin_mode=1 (kernel-open/nvidia/rmapi_prepin.h nv_rs_prepin_plan) against
# the Rust rule it stands in for (escape::route, class 0x71, memory::os_descriptor).
cc -std=c11 -Wall -Wextra -Werror -c tests/prepin-plan/ffi.c -o "$TASK_OUT/prepin-plan.o"
"$RUSTC" --edition=2021 --test --crate-name nv_prepin_plan tests/prepin-plan/ffi.rs --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -L dependency="$TASK_OUT" -C link-arg="$TASK_OUT/prepin-plan.o" -o "$TASK_OUT/prepin-plan"
"$TASK_OUT/prepin-plan"
# Where the background VRAM scrubber's passes run (vram_scrub_bg_cpu of rmapi_node.c,
# kernel-open/nvidia/rmapi_fb_bg_cpu.h) against host stand-ins of its workqueue and CPU calls.
cc -std=c11 -Wall -Wextra -Werror -I tests/fb-bg-cpu tests/fb-bg-cpu/test.c -o "$TASK_OUT/fb-bg-cpu"
"$TASK_OUT/fb-bg-cpu"
# pin_mode=1 and lazy_gpu_access=1 of rmapi_node.c (kernel-open/nvidia/rmapi_prepin.h): the
# early pin's slot and every exit of the RM ioctl after it, against host stand-ins, and their
# order in rmapi_node.c.
cc -std=c11 -Wall -Wextra -Werror -I tests/prepin-mock tests/prepin-mock/test.c -o "$TASK_OUT/prepin-mock"
"$TASK_OUT/prepin-mock" kernel-open/nvidia/rmapi_node.c
# Which UVM ioctl results uvm_node.c logs (kernel-open/nvidia/uvm_log_rule.h).
cc -std=c11 -Wall -Wextra -Werror tests/uvm-log-rule/test.c -o "$TASK_OUT/uvm-log-rule"
"$TASK_OUT/uvm-log-rule"
# BAR1 store-probe bus-loss abort (kernel-open/nvidia/uvm_pt_probe.h).
cc -std=c11 -Wall -Wextra -Werror tests/uvm-pt-probe/test.c -o "$TASK_OUT/uvm-pt-probe"
"$TASK_OUT/uvm-pt-probe" kernel-open/nvidia/uvm_node.c
"$RUSTC" --edition=2021 --test --crate-name nv_pci_bridge tests/pci-mock/ffi.rs --extern nv_rs_core="$TASK_OUT/libnv_rs_core.rlib" --extern nv_rs_abi="$TASK_OUT/libnv_rs_abi.rlib" -L dependency="$TASK_OUT" -C link-arg="$TASK_OUT/c-adapter.o" -o "$TASK_OUT/rust-fixture"
"$TASK_OUT/rust-fixture"
