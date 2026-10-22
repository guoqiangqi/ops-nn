#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import os
import sys

import numpy as np


def _find_golden_assets_dir():
    """定位 tests/assets/golden.py：兼容源码树与 UT 构建副本目录两种执行位置。"""
    here = os.path.dirname(os.path.realpath(__file__))
    candidates = [os.path.join(here, "..", "..", "..", "assets")]
    root = here
    for _ in range(6):
        root = os.path.dirname(root)
        candidates.append(
            os.path.join(root, "activation", "softplus_grad", "tests", "assets")
        )
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "golden.py")):
            return candidate
    return None


ASSETS_DIR = _find_golden_assets_dir()
if ASSETS_DIR is None:
    raise RuntimeError(
        "cannot locate tests/assets/golden.py from gen_data.py; run inside the operator repository"
    )
sys.path.insert(0, ASSETS_DIR)
from golden import softplus_grad_golden  # noqa: E402

try:
    import ml_dtypes

    BFLOAT16 = ml_dtypes.bfloat16
except ImportError:
    BFLOAT16 = None

# 固定随机种子：测试输入跨运行可复现，偶发失败可重放定位
RNG_SEED = 20260625


def parse_shape(shape_str):
    shape_list = [
        int(x) for x in shape_str.strip("(").strip(")").split(",") if x.strip() != ""
    ]
    return tuple(shape_list)


def gen_golden_data(grad_shape_str, feat_shape_str, dtype):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    if BFLOAT16 is not None:
        dtype_dict["bfloat16_t"] = BFLOAT16
    np_dtype = dtype_dict[dtype]

    grad_shape = parse_shape(grad_shape_str)
    feat_shape = parse_shape(feat_shape_str)
    # 广播合法性在数据生成阶段即校验：不可广播组合直接报错
    out_shape = np.broadcast_shapes(grad_shape, feat_shape)

    rng = np.random.default_rng(RNG_SEED)
    data_gradients = rng.uniform(-2, 2, grad_shape).astype(np_dtype)
    data_features = rng.uniform(-2, 2, feat_shape).astype(np_dtype)

    # softplus_grad(gradients, features) = gradients * sigmoid(features)
    # 参考由竞品 TensorFlow 计算（tests/assets/golden.py 的 softplus_grad_golden），
    # 内部提升到 float64 避免 exp(-features) 在 (-103.28, -88.73] 窗口的中间溢出
    golden = np.asarray(softplus_grad_golden(data_gradients, data_features)).astype(
        np_dtype, copy=False
    )
    if golden.shape != out_shape:
        raise ValueError(
            f"golden shape {golden.shape} != broadcast output shape {out_shape}"
        )

    data_gradients.tofile(f"{dtype}_gradients.bin")
    data_features.tofile(f"{dtype}_features.bin")
    golden.tofile(f"{dtype}_golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python gen_data.py <grad_shape> <feat_shape> <dtype>")
        print("Example: python gen_data.py '(128, 64)' '(64,)' float32")
        print("         (gradients 与 features 支持不同 shape，按 NumPy 广播生成)")
        exit(1)
    gen_golden_data(sys.argv[1], sys.argv[2], sys.argv[3])
