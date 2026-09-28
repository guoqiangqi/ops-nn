#!/usr/bin/env bash
set -eo pipefail
source /home/sunduiyang/mxa8w4-dt/env.sh
bench_root=/home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4
experiment_root=/home/sunduiyang/mxa8w4-dt
mkdir "$experiment_root/extended"
for label in cmct_before v4 cmct_after; do
  package_root="$experiment_root/packages/cmct/vendors/custom_nn"
  output_args=(--compare-outputs "$experiment_root/extended/reference")
  if [ "$label" = v4 ]; then package_root="$experiment_root/packages/v4/vendors/custom_nn"; fi
  if [ "$label" = cmct_before ]; then output_args=(--save-outputs "$experiment_root/extended/reference"); fi
  bash "$bench_root/v4/run_python.sh" "$package_root" "$bench_root/bench.py" \
    --case-file "$experiment_root/extended_cases_950dt.json" --check --profile \
    --warmup 30 --iterations 60 --repeats 5 --label "$label" \
    --output "$experiment_root/extended/$label.json" "${output_args[@]}" \
    > "$experiment_root/extended/$label.log" 2>&1
done
