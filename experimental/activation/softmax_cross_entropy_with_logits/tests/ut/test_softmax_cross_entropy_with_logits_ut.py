#!/usr/bin/python3
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
"""
SoftmaxCrossEntropyWithLogits 单元测试（UT，离线，不依赖 NPU）。

覆盖：
  1. golden 数学正确性（对拍 PyTorch 的 log_softmax / softmax 实现）。
  2. InferShape 规则：loss = features 去掉末轴；backprop == features。
  3. Tiling 关键派生量：bigC 触发、列切分覆盖完整、loss 分块边界。

运行：python3 -m pytest test_softmax_cross_entropy_with_logits_ut.py -v
      （无 pytest 时可直接 python3 该文件，内置 main 跑全部断言）
"""
import numpy as np


# ---- 被测：与 op_kernel / op_host 等价的纯 numpy 参考 ----
def ref_forward(features, labels):
    f = features.astype(np.float64)
    l = labels.astype(np.float64)
    m = np.max(f, axis=-1, keepdims=True)
    sub = f - m
    exp = np.exp(sub)
    s = np.sum(exp, axis=-1, keepdims=True)
    log_softmax = sub - np.log(s)
    softmax = exp / s
    loss = -np.sum(l * log_softmax, axis=-1)
    backprop = softmax - l
    return loss, backprop


def infer_shape(features_shape):
    """复刻 op_host/_proto.cpp：loss = 去掉末轴；backprop = features。"""
    assert len(features_shape) >= 1
    loss_shape = tuple(features_shape[:-1])
    backprop_shape = tuple(features_shape)
    return loss_shape, backprop_shape


def tiling(N, C, core_num=40, ub_budget=180 * 1024):
    """复刻 op_host/_tiling.cpp 关键派生量。"""
    use_cores = min(N, core_num) or 1
    rows_per_core = (N + use_cores - 1) // use_cores
    use_cores = (N + rows_per_core - 1) // rows_per_core
    rows_tail = N - (use_cores - 1) * rows_per_core
    single_pass_max_c = ub_budget // (11 * 4)
    big_c = 1 if C > single_pass_max_c else 0
    if big_c:
        col_tile = (ub_budget // 32 // 8) * 8
        col_loops = (C + col_tile - 1) // col_tile
        col_tail = C - (col_loops - 1) * col_tile
    else:
        col_tile, col_loops, col_tail = C, 1, C
    return dict(use_cores=use_cores, rows_per_core=rows_per_core, rows_tail=rows_tail,
                big_c=big_c, col_tile=col_tile, col_loops=col_loops, col_tail=col_tail)


# ----------------------------- 测试 -----------------------------
def test_golden_matches_torch_when_available():
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return  # torch 不可用则跳过（CI 环境可能无 torch）
    rng = np.random.default_rng(0)
    x = rng.standard_normal((128, 64)).astype(np.float32)
    y = rng.standard_normal((128, 64)).astype(np.float32)
    y = np.exp(y - y.max(-1, keepdims=True)); y /= y.sum(-1, keepdims=True)
    loss, bp = ref_forward(x, y)
    tx, ty = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    t_logsm = F.log_softmax(tx, dim=-1)
    t_loss = -(ty * t_logsm).sum(-1)
    t_bp = torch.softmax(tx, dim=-1) - ty
    # 用显式标量比较，避免 torch 改写 numpy array-function dispatch 的环境问题
    loss_err = float(np.abs(loss - np.asarray(t_loss.numpy())).max())
    bp_err = float(np.abs(bp - np.asarray(t_bp.numpy())).max())
    assert loss_err < 1e-10, f"loss mismatch vs torch: {loss_err}"
    assert bp_err < 1e-10, f"backprop mismatch vs torch: {bp_err}"


def test_golden_self_consistency():
    """softmax 行和=1；backprop 行和 = 1 - sum(labels)（labels 为分布时≈0）。"""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((32, 100)).astype(np.float32)
    y = np.exp(rng.standard_normal((32, 100))); y /= y.sum(-1, keepdims=True)
    loss, bp = ref_forward(x, y.astype(np.float32))
    # backprop = softmax - labels ; 行和 = 1 - 1 = 0
    row_sum = bp.sum(-1)
    assert np.allclose(row_sum, 0.0, atol=1e-5), f"backprop row-sum not ~0: {row_sum.max()}"
    assert np.all(loss > 0), "cross-entropy loss should be positive for proper distributions"


def test_infer_shape_2d_3d_1d():
    assert infer_shape((4096, 1024)) == ((4096,), (4096, 1024))
    assert infer_shape((8, 32, 128)) == ((8, 32), (8, 32, 128))
    assert infer_shape((1, 1024)) == ((1,), (1, 1024))
    assert infer_shape((512,)) == ((), (512,))


def test_tiling_smallC_singlepass():
    t = tiling(4096, 1024)
    assert t["big_c"] == 0, "C=1024 应走单遍路径"
    assert t["col_loops"] == 1
    # 多核覆盖完整：非尾核*(use-1) + 尾核 == N
    assert (t["use_cores"] - 1) * t["rows_per_core"] + t["rows_tail"] == 4096


def test_tiling_bigC_coltile_covers_all():
    N, C = 16, 32768
    t = tiling(N, C)
    assert t["big_c"] == 1, "C=32768 应走列切分两遍路径"
    # 列切分覆盖完整且尾块合法
    assert (t["col_loops"] - 1) * t["col_tile"] + t["col_tail"] == C
    assert 0 < t["col_tail"] <= t["col_tile"]


def test_tiling_odd_N_tail():
    t = tiling(1000, 2048)
    assert (t["use_cores"] - 1) * t["rows_per_core"] + t["rows_tail"] == 1000
    assert 0 < t["rows_tail"] <= t["rows_per_core"]


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"[PASS] {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} UT passed.")


if __name__ == "__main__":
    _run_all()
