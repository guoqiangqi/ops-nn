#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""probe_multi_seg 测试数据生成（float16）。

用例矩阵与 op_host/l2_normalize_multi_seg.asc 的 GetCases() 一一对应；
固定随机种子保证可复现（determinism 验证的前提）。
"""

import os

import numpy as np

CASES = [
    # (name, shape, axis, eps)
    ("bc4", (2, 3, 4), (0, 2), 1e-4),
    ("arar_2grp", (2, 3, 4, 5), (1, 3), 0.0),
    ("rar_ara", (2, 3, 4, 5), (0, 2), 1e-4),
    ("ararar_5d", (2, 3, 4, 5, 6), (0, 2, 4), 1e-4),
    ("arar_8d", (2, 2, 2, 2, 2, 2, 2, 2), (1, 3, 5, 7), 1e-4),
    ("ara_rowsplit", (2, 3, 300, 4), (0, 2), 1e-4),
    ("ar_colsplit", (3, 4, 8000), (0, 2), 1e-4),
    ("ar_rowsplit", (2, 1024, 4), (0, 2), 1e-4),
    ("ara_colsplit", (2, 3, 10, 2048), (0, 2), 1e-4),
]


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    in_dir = os.path.join(base_dir, "build", "input")
    os.makedirs(in_dir, exist_ok=True)

    rng = np.random.default_rng(9579)  # 固定种子（目标芯片编号记忆点）
    for idx, (name, shape, axis, eps) in enumerate(CASES, start=1):
        n = int(np.prod(shape))
        # 有限值域 [-2, 2]（locked_golden_domain：有限输入；避免 fp16 平方上溢路径，
        # 该极端路径属 ST extreme_inputs，不在本穿刺范围）
        x = rng.uniform(-2.0, 2.0, size=n).astype(np.float16)
        path = os.path.join(in_dir, f"input_case{idx}.bin")
        x.tofile(path)
        print(
            f"[case {idx}] {name:13s} shape={shape} axis={axis} eps={eps} -> {path} ({n} fp16)"
        )


if __name__ == "__main__":
    main()
