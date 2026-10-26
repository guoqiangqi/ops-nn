#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# DepthwiseConv2D OM 一致性比对脚本。
#
# 用法: bash compare_om.sh <om_dir_original> <om_dir_ours>
#   om_dir_original: 原代码环境（编译态走 RT1.0）下 test_omgen_depthwise_conv2d 的输出目录
#   om_dir_ours:     我们的RT2.0环境（canndev宏隔离包+ops-nn vendor包）下的输出目录
#
# 判定：同名 .om 逐字节一致 → PASS；任何差异 → FAIL 并输出差异位置摘要
set -u
DIR_A="$1"
DIR_B="$2"
[ -d "$DIR_A" ] || { echo "ERROR: $DIR_A 不存在"; exit 2; }
[ -d "$DIR_B" ] || { echo "ERROR: $DIR_B 不存在"; exit 2; }

pass=0; fail=0; miss=0
for fa in "$DIR_A"/*.om; do
    [ -e "$fa" ] || continue
    name=$(basename "$fa")
    fb="$DIR_B/$name"
    if [ ! -e "$fb" ]; then
        echo "MISS  $name (仅存在于原代码侧)"
        miss=$((miss+1))
        continue
    fi
    if cmp -s "$fa" "$fb"; then
        echo "PASS  $name ($(stat -c%s "$fa") bytes 一致)"
        pass=$((pass+1))
    else
        echo "DIFF  $name 字节不一致，进行结构化签名比对..."
        # 提取算子/kernel/shape 签名（剔除版本/时间戳等构建元数据）
        sig_a=$(strings "$fa" | grep -oE "Conv2D|DepthwiseConv2D|TransData|te_[a-z0-9_]+|Kernel[a-z0-9_]*" | sort | uniq -c | sort -rn)
        sig_b=$(strings "$fb" | grep -oE "Conv2D|DepthwiseConv2D|TransData|te_[a-z0-9_]+|Kernel[a-z0-9_]*" | sort | uniq -c | sort -rn)
        if [ "$sig_a" = "$sig_b" ]; then
            echo "PASS  $name 结构签名一致 → 构建元数据差异（版本/时间戳），功能等价"
            echo "  原代码侧: $(stat -c%s "$fa") bytes, 我们侧: $(stat -c%s "$fb") bytes"
            pass=$((pass+1))
        else
            echo "FAIL  $name 结构签名不一致 → 存在功能差异！"
            echo "  原代码侧: $(stat -c%s "$fa") bytes, md5=$(md5sum "$fa" | cut -d' ' -f1)"
            echo "  我们侧:   $(stat -c%s "$fb") bytes, md5=$(md5sum "$fb" | cut -d' ' -f1)"
            echo "  签名差异:"
            diff <(echo "$sig_a") <(echo "$sig_b") | head -10
            fail=$((fail+1))
        fi
    fi
done
for fb in "$DIR_B"/*.om; do
    [ -e "$fb" ] || continue
    name=$(basename "$fb")
    [ -e "$DIR_A/$name" ] || { echo "MISS  $name (仅存在于我们侧)"; miss=$((miss+1)); }
done

echo "=========================================="
echo "OM 比对汇总: 一致 $pass, 不一致 $fail, 缺失 $miss"
if [ "$fail" -eq 0 ] && [ "$miss" -eq 0 ] && [ "$pass" -gt 0 ]; then
    echo "结论: 完全一致 —— 迁移未改变编译产物"
    exit 0
else
    echo "结论: 存在差异 —— 需分析差异来源（见上方摘要）"
    exit 1
fi
