#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
lp_norm_reduce P_NINF × bfloat16 穿刺精度与语义验证。

三段验证：
  [A] min|x| 精度（NPU 输出 vs numpy golden，从存盘 bf16 位独立反算）
      判定口径（spec.yaml numerical_tolerance.per_dtype.bfloat16）：
      |actual - golden| <= atol + rtol * |golden|，atol = rtol = 5e-3
      （min 选择语义无累加误差，误差仅来自升精度/输出 RINT cast 舍入——锚定用例应逐位精确）
  [B] 空 Tensor 语义断言（kernel 行为佐证，输出缓冲 64B 均写盘）：
      - empty_p2_b3    前 1 元素 = bf16 0.0（sum 类空输入 → 0，spec b3，任务书 ③）
      - empty_p2_b6    前 6 元素 = bf16 0.0（归约维长度 0 → 6×0，spec b6）
      - empty_pninf_b8c 全 64B = 哨兵 0x1234 不变（outSize==0 不写 → 空输出，spec b8c/决议）
      - empty_pninf_deadpath 前 1 元素 = bf16 +inf 0x7F80（死路径兜底值演示：
        无 tiling 检查时空输入×min 静默输出 +inf —— 反证 tiling 期报错检查必要性）
  [C] 空 Tensor × ±inf 报错判定单元验证结果（empty_inf_check_result.txt，全 PASS）
      + 确定性复核结果（determinism_check.txt，PASS）
"""

import os
import sys

import numpy as np

ATOL = 5.0e-3
RTOL = 5.0e-3

BF16_ZERO = 0x0000  # +0.0
BF16_INF = 0x7F80  # +inf
SENTINEL = 0x1234  # outSize==0 哨兵（不应被写入）
OUT_BUF_U16 = 32  # 输出缓冲 64B = 32 × uint16

# (case, 精确期望值或 None=由输入独立计算 golden)
MIN_CASES = [
    ("basic", 2.5),  # 任务书锚定①：[4] all_same(2.5) → min|x| = 2.5
    ("neg", 0.5),  # [-3,1.5,-0.5,2] → 0.5
    ("zero", 0.0),  # [0,-2,3.5,-0] → 0.0
    ("3d", None),
    ("big_r", None),
    ("r8193", None),
    ("r100k", None),
    ("scalar", 3.5),  # 0 维 -3.5 → 3.5
]


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def golden_min_abs(in_path: str) -> float:
    bits = np.fromfile(in_path, dtype=np.uint16)
    return float(np.min(np.abs(bf16_to_f32(bits))))


def check_min_cases(data_dir: str) -> bool:
    out_dir = os.path.join(data_dir, "output")
    in_dir = os.path.join(data_dir, "input")
    all_ok = True
    print("---- [A] P_NINF min|x| 精度（BF16 atol=rtol=5e-3）----")
    print(
        f"{'case':<10}{'actual(f32)':>16}{'golden(f32)':>16}{'abs_err':>12}{'bits':>10}  result"
    )
    for case_key, expected_exact in MIN_CASES:
        out_path = os.path.join(out_dir, f"output_{case_key}.bin")
        in_path = os.path.join(in_dir, f"input_{case_key}.bin")
        if not os.path.exists(out_path):
            print(
                f"{case_key:<10}{'-':>16}{'-':>16}{'-':>12}{'-':>10}  MISSING: {out_path}"
            )
            all_ok = False
            continue
        out_bits = np.fromfile(out_path, dtype=np.uint16, count=1)
        actual = float(bf16_to_f32(out_bits)[0])

        if expected_exact is not None:
            golden = expected_exact
        else:
            golden = golden_min_abs(in_path)

        abs_err = abs(actual - golden)
        ok = abs_err <= ATOL + RTOL * abs(golden)
        status = "PASS" if ok else "FAIL"
        print(
            f"{case_key:<10}{actual!r:>16}{golden!r:>16}{abs_err:>12.3e}{hex(int(out_bits[0])):>10}  {status}"
        )
        all_ok = all_ok and ok
    return all_ok


def check_empty_cases(data_dir: str) -> bool:
    out_dir = os.path.join(data_dir, "output")
    all_ok = True
    print("---- [B] 空 Tensor Empty pattern kernel 行为断言 ----")

    def read_u16(tag: str) -> np.ndarray:
        path = os.path.join(out_dir, f"output_empty_{tag}.bin")
        return np.fromfile(path, dtype=np.uint16)

    # b3：sum 类空输入（[0,4]×axes=[]×p=2）→ 前 1 元素 bf16 0.0
    bits = read_u16("p2_b3")
    ok = bits.size >= 1 and int(bits[0]) == BF16_ZERO
    print(
        f"{'empty_p2_b3':<18}expect[0]=0x0000 actual[0]={hex(int(bits[0])) if bits.size else 'MISSING'}  "
        f"{'PASS' if ok else 'FAIL'}  # sum类空输入→0（spec b3，任务书③）"
    )
    all_ok = all_ok and ok

    # b6：归约维长度 0（[2,0,3]×axes=[1]×p=2）→ 前 6 元素全 bf16 0.0
    bits = read_u16("p2_b6")
    got = [hex(int(b)) for b in bits[:6]]
    ok = bits.size >= 6 and all(int(b) == BF16_ZERO for b in bits[:6])
    print(
        f"{'empty_p2_b6':<18}expect[0:6]=6×0x0000 actual={got}  {'PASS' if ok else 'FAIL'}  "
        f"# 归约维长度0→6×0（spec b6）"
    )
    all_ok = all_ok and ok

    # b8c：非归约维空（[0,4]×axes=[-1]×p=INT_MIN）→ outSize==0 不写，哨兵 64B 原样保持
    bits = read_u16("pninf_b8c")
    unchanged = bits.size == OUT_BUF_U16 and np.all(bits == SENTINEL)
    print(
        f"{'empty_pninf_b8c':<18}expect 64B=0x{SENTINEL:04x}×32 unchanged={bool(unchanged)}  "
        f"{'PASS' if unchanged else 'FAIL'}  # 空输出不写（spec b8c，决议 Option 2）"
    )
    all_ok = all_ok and unchanged

    # deadpath：[0,4]×axes=[]×p=INT_MIN 若未被 tiling 拦截 → kernel 兜底 = +inf（死路径演示）
    bits = read_u16("pninf_deadpath")
    ok = bits.size >= 1 and int(bits[0]) == BF16_INF
    print(
        f"{'empty_pninf_de...':<18}expect[0]=0x7f80(+inf) actual[0]={hex(int(bits[0])) if bits.size else 'MISSING'}  "
        f"{'PASS' if ok else 'FAIL'}  # 死路径兜底值（真实流被 tiling 期检查拦截）"
    )
    all_ok = all_ok and ok
    return all_ok


def check_result_files(data_dir: str) -> bool:
    out_dir = os.path.join(data_dir, "output")
    all_ok = True
    print("---- [C] ±inf 报错判定单元验证 / 确定性复核结果文件 ----")

    # 空 Tensor × ±inf 报错判定（host 侧等价 tiling 检查单元验证，15 向量全 PASS）
    check_path = os.path.join(out_dir, "empty_inf_check_result.txt")
    if not os.path.exists(check_path):
        print(f"empty_inf_check_result.txt MISSING: {check_path}")
        return False
    lines = [ln.strip() for ln in open(check_path) if ln.strip()]
    n_pass = sum(1 for ln in lines if ln.split("|")[3] == "PASS")
    ok = (n_pass == len(lines)) and (len(lines) == 15)
    print(
        f"{'empty_inf_check':<18}{n_pass}/{len(lines)} PASS  {'PASS' if ok else 'FAIL'}  "
        f"# 等价 host 侧 tiling 检查报错分支（任务书②-a）"
    )
    all_ok = all_ok and ok

    # 确定性（同 tiling 两次运行 bitwise 一致）
    det_path = os.path.join(out_dir, "determinism_check.txt")
    if not os.path.exists(det_path):
        print(f"determinism_check.txt MISSING: {det_path}")
        return False
    det_lines = [ln.strip() for ln in open(det_path) if ln.strip()]
    det_ok = any(ln.startswith("DETERMINISM:PASS") for ln in det_lines)
    print(
        f"{'determinism':<18}{'bitwise':>10}  {'PASS' if det_ok else 'FAIL'}  # 同 tiling 两次运行 bitwise 一致"
    )
    all_ok = all_ok and det_ok
    return all_ok


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./"
    ok_a = check_min_cases(data_dir)
    ok_b = check_empty_cases(data_dir)
    ok_c = check_result_files(data_dir)

    total = len(MIN_CASES) + 4 + 2  # min 8 case + 空 Tensor 4 断言 + 2 结果文件
    if ok_a and ok_b and ok_c:
        print(
            f"\nALL CHECKS PASS ({total} items: min路径 {len(MIN_CASES)} + 空Tensor 4 + 语义/确定性 2)"
        )
        sys.exit(0)
    print("\nSOME CHECKS FAILED")
    sys.exit(1)


if __name__ == "__main__":
    main()
