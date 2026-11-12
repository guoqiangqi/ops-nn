#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Load CANN/torch and the normal or sanitizer-instrumented operator package first.
set -eo pipefail
arch=${1:?a2 or a5};card=${2:?device id};scope=${3:-accuracy}
[[ "$arch" == a2 || "$arch" == a5 ]]
cd "$(dirname "$0")/.."
root=$PWD
export USG_ARCH="$arch" USM_DEVICE="$card" PYTHONPATH="$root:$root/../..:${PYTHONPATH:-}"
out=${USG_ATK_OUTPUT:-$root/atk_output/$arch/$scope};mkdir -p "$out"
out=$(cd "$out" && pwd)
unset ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
# Generated subset configs and reports are runtime output, not source files.
python3 "$root/gen_atk_union_sparse_gen.py" --output-dir "$out/cases"
run_atk() { python3 -m atk "$@" 2>&1 | tee "$out/task.log"; }
case "$scope" in
 gen) cd "$out"; run_atk case -f "$root/union_sparse_gen.yaml" -p "$root/gen_atk_union_sparse_gen.py" -dt 200 -en 0 -s 20261112;;
 accuracy) run_atk node --name npu_dut --backend npu --devices "$card" --output_path "$out" node --name cpu_golden --backend cpu --output_path "$out" task -c "$out/cases/atk_union_sparse_gen.json" --task accuracy --bm_device cpu -p "$root/executor_union_sparse_gen.py" --save_report_json;;
 determinism) run_atk node --name npu_dut --backend npu --devices "$card" --output_path "$out" task -c "$out/cases/atk_union_sparse_gen_mss_${arch}.json" --task accuracy_dc --dc_loop_nums 50 -p "$root/executor_union_sparse_gen.py" --save_report_json;;
 memory) touch "$out/memcheck.log";mssanitizer --tool memcheck --log-file "$out/memcheck.log" -- python3 -m atk node --name npu_dut --backend npu --devices "$card" --output_path "$out" task -c "$out/cases/atk_union_sparse_gen_mss_${arch}.json" --task run -p "$root/executor_union_sparse_gen.py" --mssanitizer -msl "$out/memcheck.log" 2>&1 | tee "$out/task.log";;
 performance|screen|model) export ASCEND_RT_VISIBLE_DEVICES="$card";mode=$scope;[[ "$mode" != performance ]] || mode=full;python3 -u "$root/scripts/benchmark_union_sparse_gen.py" --arch "$arch" --mode "$mode" --output "$out/results.json";;
 *) echo 'scope: gen accuracy determinism memory performance screen model' >&2;exit 2;;
esac

case "$scope" in
 accuracy|determinism|memory) python3 "$root/scripts/check_atk_result.py" "$scope" "$arch" "$out";;
esac
