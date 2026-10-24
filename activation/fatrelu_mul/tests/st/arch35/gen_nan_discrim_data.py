#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""gate段NaN置0判别用例数据生成器(判别用例资产配套,幂等)。

生成 tests/st/arch35/data/ 下 6 个 manual .npy(仓 .gitignore 按惯例忽略 data/ 生成物):
  x_gate_nan_{fp32,fp16,bf16}.npy + thr_05_{fp32,fp16,bf16}.npy
供 ttk_aclnn_fatrelu_mul_nan_st.csv / ttk_kernel_fatrelu_mul_nan_st.csv 的
manual_tensor_binaries / manual_input_binaries 列引用(路径=仓根相对)。

判别构造(gate段NaN置0语义修复的防复发用例):
  x=(2,8), t=0.5; gate=前4列, up=后4列
  row0 = [nan, 2.0, -1.5, 0.5 | 3.0, 2.0, -2.0, 4.0]
  row1 = [inf, -inf, nan, -0.0 | 2.0, 2.0, 5.0, -1.0]
  GT形 act=(gate>t)?gate:0(NaN置0): y=[[+0,4,-0,+0],[inf,+0,+0,-0]]
  LE形 act=(gate<=t)?0:gate(NaN保留): y=[[nan,4,-0,+0],[inf,+0,nan,-0]]
  判别位=(0,0),(1,2)共2/8——两语义恰在此两位分歧, binary_equal 必红;
  其余6位为非NaN域锚点(x==t/x>t/x<t/±Inf/gate=-0), 两语义逐位一致。
  bf16 无 numpy 原生 dtype, 按 TTK load_array 约定存 uint16 位图
  (fp32 位模式截断高16位; 所选值均 bf16 精确可表示, 截断无损)。
"""

import hashlib
import os

import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

ROW0 = [float("nan"), 2.0, -1.5, 0.5, 3.0, 2.0, -2.0, 4.0]
ROW1 = [float("inf"), float("-inf"), float("nan"), -0.0, 2.0, 2.0, 5.0, -1.0]
THR = 0.5


def _bf16_bits(vals):
    # fp32位模式截断高16位=bf16位图; 所选值均bf16精确可表示, 截断无损
    return (np.array(vals, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    x = np.array([ROW0, ROW1], dtype=np.float32)
    files = {}
    for dt, np_dt in (("fp32", np.float32), ("fp16", np.float16)):
        files[f"x_gate_nan_{dt}.npy"] = x.astype(np_dt)
        files[f"thr_05_{dt}.npy"] = np.array([THR], dtype=np_dt)
    files["x_gate_nan_bf16.npy"] = _bf16_bits([ROW0, ROW1]).reshape(2, 8)
    files["thr_05_bf16.npy"] = _bf16_bits([THR])

    for name, arr in files.items():
        fp = os.path.join(OUT_DIR, name)
        np.save(fp, arr)
        md5 = hashlib.md5(open(fp, "rb").read()).hexdigest()
        print(f"{name}: dtype={arr.dtype} shape={arr.shape} md5={md5}")

    # 判别性自检: GT vs LE 期望输出恰在 2/8 位分歧
    d = 4
    gate, up = x[:, :d], x[:, d:]
    with np.errstate(invalid="ignore"):
        y_gt = np.where(gate > THR, gate, np.float32(0.0)) * up
        y_le = np.where(gate <= THR, np.float32(0.0), gate) * up
    diff = np.isnan(y_le) & ~np.isnan(y_gt)
    assert diff.sum() == 2 and list(map(tuple, np.argwhere(diff))) == [(0, 0), (1, 2)]
    print("y_GT =", y_gt.tolist())
    print("y_LE =", y_le.tolist())
    print("discriminating positions:", np.argwhere(diff).tolist(), "(2/8)")


if __name__ == "__main__":
    main()
