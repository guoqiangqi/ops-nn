#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

#!/bin/bash
# 迭代三 B 轨道：TTK kernel 全量批次（657 启用行）真机执行
# binary-only 验收口径（ascendc-ttk-devops 踩坑 6）：只信 BIN_* 列
set -o pipefail
OP=/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce
TTK=/workspace/cannbot-debug/LpNormReduce/ops-test-kit
source "$OP/tmp/ttk_env_vendor.sh"   # vendor 正式通路（custom 通道关闭，踩坑 29）
cd "$TTK"
echo "[iter3] start: $(date '+%F %T')  CSV=661 rows (657 enabled)"
python3 -m ttk kernel -i "$OP/tests/ttk/ttk_kernel_lp_norm_reduce.csv" \
    --plugin "$OP/tests/assets/golden.py" \
    -d=false -b=release --pc=1 --run 1 --warmup false --seed 42 \
    -o "$OP/tests/reports/ttk_kernel_iter3_result.csv" \
    2>&1 | tee "$OP/tests/reports/ttk_kernel_iter3_run.raw.log"
RC=${PIPESTATUS[0]}
echo "[iter3] end: $(date '+%F %T')  ttk rc=$RC"
grep -E "PASS|FAIL|Test Summary|Total|precision_status|Loaded custom golden|BINARY_MATCH|ERROR|Error" \
    "$OP/tests/reports/ttk_kernel_iter3_run.raw.log" | grep -v "DEBUG" > "$OP/tests/reports/ttk_kernel_iter3_run.log" || true
exit $RC
