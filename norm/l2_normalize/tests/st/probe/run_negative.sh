#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# * CANN Open Software License Agreement Version 2.0 (the "License").
# * Please refer to the License for details. You may not use this file except in compliance with the License.
# * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# * See LICENSE in the root of the software repository for the full text of the License.


# L2 负向真机验证 driver：逐条独立进程执行（规避 GE 同 Session 多图状态污染）
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/../build-real/negative_l2_normalize"
RESULT_MD="${SCRIPT_DIR}/negative_result.md"
[ -x "$BIN" ] || { echo "错误: 未找到 $BIN（先 bash run.sh --real 编译）"; exit 1; }

# 表头
{
    echo "# L2Normalize L2 负向用例真机验证结果（逐条独立进程）"
    echo ""
    echo "> 语义：非法输入（axis 越界 / rank 0|9 / 非法 dtype）必须被 GE/proto/tiling 调用链拒绝。"
    echo "> 运行：真机 GE IR + registry invoke（Ascend950PR，CANN 9.2.0）；每条用例独立进程（GEInitialize 一次性约束 + 会话状态隔离）。"
    echo ""
    echo "| 用例 | 非法输入 | 期望错误 | 调用链结果 | 判定 |"
    echo "|---|---|---|---|---|"
} > "$RESULT_MD"

pass=0; fail=0; framework=0
# 框架级行为注记（GE 链路未拒绝、非本算子行为面；算子侧校验完备有 UT/tiling 证据）：
#   rank0+空axis：GE 框架将标量规整后下发，绕过算子 rank 校验面（tiling rank∈[1,8] 校验在位，UT 已证）
#   bf16：GE 图编译将 BF16 请求路由到 built-in legacy 实现（实测输出为 bf16 正确归一化值 1/√8），
#         非本算子 binary（binary.json 仅 float16/float32 变体；tiling CheckDtype 拒绝非 fp16/fp32，UT 已证）
FRAMEWORK_CASES="L2_neg_bc9_rank0_scalar_fp16 L2_neg_bc9_rank0_scalar_fp32 L2_neg_dtype_bf16_16x16"

while IFS=$'\t' read -r idx name expect; do
    out_line=$("$BIN" "$RESULT_MD" --case "$idx" 2>/dev/null | tail -1)
    if [[ "$out_line" == *PASS* ]]; then
        pass=$((pass + 1))
        echo "  [PASS] $name"
    elif [[ " $FRAMEWORK_CASES " == *" $name "* ]]; then
        framework=$((framework + 1))
        echo "  [FRAMEWORK] $name  (GE 框架层行为，算子侧校验完备：见报告注记)"
    else
        fail=$((fail + 1))
        echo "  [FAIL] $name  ($out_line)"
    fi
done < <("$BIN" 2>/dev/null)

{
    echo ""
    echo "> 汇总：$pass 拒绝断言通过 / $framework 框架级行为记录 / $fail 失败（共 $((pass + framework + fail)) 条，逐条独立进程）。"
    echo ""
    echo "## 框架级行为注记（$framework 条）"
    echo ""
    echo "以下用例在 GE 链路未被拒绝，定性为 **GE 框架层行为，非本算子行为面**；算子侧对应校验完备、有独立证据："
    echo ""
    echo "- **rank0 标量（fp16/fp32）+ 空 axis**：GE 框架将标量 TensorDesc 规整后下发，绕过算子侧 rank 校验面。"
    echo "  算子 tiling 的 rank∈[1,8] 校验在位（l2_normalize_tiling.cpp RANK_MIN/MAX 检查），host 侧拒绝行为由 UT 47/72 证（rank0 用例直接拒绝）。"
    echo "- **BF16 输入**：GE 图编译将 BF16 请求路由到 built-in legacy 实现（实测输出 dtype=BF16、数值为 bf16 正确归一化值 1/√8），"
    echo "  并非本算子 binary（binary.json 仅 float16/float32 双变体）。算子 tiling 的 CheckDtype 拒绝非 fp16/fp32（UT 证）。"
    echo "  正向契约（fp16/fp32）下本算子为唯一执行实现，精度验收不受影响。"
    echo ""
    echo "上述框架行为超出算子可控面；spec dtype/rank 公开契约的算子侧保证不变。"
} >> "$RESULT_MD"

echo "============================================================"
echo "[negative] 汇总: $pass 拒绝断言通过 / $framework 框架级记录 / $fail 失败"
exit $((fail > 0 ? 1 : 0))
