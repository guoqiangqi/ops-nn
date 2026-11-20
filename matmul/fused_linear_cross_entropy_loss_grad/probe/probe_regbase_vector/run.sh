#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# run.sh — probe_regbase_vector 穿刺一键运行（容器 w30038782 内执行）
#   1) 编译（bisheng 直调 + dav-3510）
#   2) 正确性：4 case × A/B1/B2 三路径 vs golden（spec fp16 混合容差）+ A/B1 bitwise + A/B2 对比
#   3) Vector 段性能：15 配置（A/B1/B2 × tile 扫描 × SB/DB）3 轮均值 → perf_vec.csv
#   4) GEMM 负载均衡：dgrad/wgrad/both × 连续/轮转/硬件调度 3 轮 → perf_gemm.csv + 确定性双跑
# 运行：bash run.sh（工程根目录）
# ----------------------------------------------------------------------------------------------------------
set -e
cd "$(dirname "$0")"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

echo "==== [1/5] build ===="
mkdir -p build
cd build
cmake .. > cmake.log 2>&1 || { tail -30 cmake.log; exit 1; }
make -j8 > make.log 2>&1 || { tail -50 make.log; exit 1; }
cd ..
echo "build OK"

echo "==== [2/5] gen correct data ===="
python3 scripts/gen_data.py correct ./data

echo "==== [3/5] correct cases (A/B1/B2 vs golden) ===="
declare -A CB_MAP=( [case1_normal]=256 [case2_v128]=128 [case3_bt13]=128 [case4_bigbt]=128 )
for case in case1_normal case2_v128 case3_bt13 case4_bigbt; do
  cb=${CB_MAP[$case]}
  mkdir -p output/$case
  ./build/probe_regbase correct ./data/$case ./output/$case 16 $cb
  python3 scripts/verify_result.py correct ./data/$case ./output/$case
done

echo "==== [4/5] vector perf (A/B1/B2 x tile x SB/DB, 3 rounds) ===="
python3 scripts/gen_data.py perf ./data
mkdir -p output/perf
./build/probe_regbase perfvec ./data/perf_shape ./output/perf ./output/perf_vec.csv
python3 scripts/verify_result.py perf ./data/perf_shape ./output/perf

echo "==== [5/5] gemm load balance (dgrad/wgrad/both x contig/roundrobin/hwlaunch) ===="
./build/probe_regbase perfgemm ./data/perf_shape ./output/perf ./output/perf_gemm.csv
python3 scripts/verify_result.py gemmdet ./output/perf

echo "==== ALL DONE ===="
echo "artifacts: output/perf_vec.csv output/perf_gemm.csv output/*/u_*.bin"
