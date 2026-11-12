"""
SoftmaxCrossEntropyLoss 算子 Golden 实现（CANN）

纯 NumPy 实现，基于 formula.md 中的数学公式编写，用于 NPU 精度验证。
Kernel 源码缺失，公式依据 op_proto 语义（nn_norm_ops.h:2232，上游预提取）
与 ONNX 官方规范（https://onnx.ai/onnx/operators/onnx__SoftmaxCrossEntropyLoss.html）推导。

覆盖：多 dtype（fp32/fp16 条件分支、fp64）、weights 有/无、ignore_index 掩蔽、
三种 reduction（none/sum/mean）、log_prop（log_softmax）输出校验。

校验：运行 python3 golden.py，必须输出 "All tests passed: True"

参考：req_analysis_result/SoftmaxCrossEntropyLoss/research/cann/formula.md
"""

import os
import sys

import numpy as np


def _find_scripts_dir():
    # 功能：向上查找 .opencode/common/scripts（golden_common.py 所在目录）
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, '.opencode', 'common', 'scripts')
        if os.path.isfile(os.path.join(cand, 'golden_common.py')):
            return cand
        d = os.path.dirname(d)
    raise RuntimeError("golden_common.py not found")


sys.path.insert(0, _find_scripts_dir())
from golden_common import run_test_suite, print_failure_diagnosis  # noqa: E402

# 常量（直接取自 formula.md 中的常量定义）
DEFAULT_IGNORE_INDEX = 0     # formula.md 常量系数表：op_proto ATTR 默认值，来源 nn_norm_ops.h:2232
DEFAULT_REDUCTION = "mean"   # formula.md 常量系数表：op_proto ATTR 默认值，来源 nn_norm_ops.h:2232
# fp16 输出量化容差（formula.md 数值稳定性处理第 2 条：FP16 提升至 FP32 计算后 cast 回 FP16）
FP16_RTOL = 5e-3
FP16_ATOL = 5e-3


def np_softmax_cross_entropy_loss_golden(scores, labels, weights=None,
                                         ignore_index=DEFAULT_IGNORE_INDEX,
                                         reduction=DEFAULT_REDUCTION):
    """
    NumPy 纯实现，基于 formula.md 中的数学公式。

    实现要点（与 formula.md 一致）：
        - log_softmax 减最大值防 exp 溢出（数值稳定性处理第 1 条）
        - FP16 提升至 FP32 计算、输出 cast 回原 dtype（数值稳定性处理第 2 条）
        - gather 权重 W 统一表达 weights 加权与 ignore_index 掩蔽（核心公式第二步）
        - mean 分母为 sum(W)（ONNX 参考实现口径）
        - log_prop 为全量 log_softmax，不受掩蔽影响（核心公式第五步）
    返回 (loss, log_prop)。
    """
    in_dtype = scores.dtype
    # Step 1: 输入预处理——dtype 提升（formula.md 多 dtype 分支表）
    if in_dtype == np.float16:
        compute_dtype = np.float32          # FP16 -> FP32 计算
    elif in_dtype == np.float64:
        compute_dtype = np.float64
    else:
        compute_dtype = np.float32          # FP32 直接计算（BF16 NumPy 不支持，未覆盖）
    x = scores.astype(compute_dtype)
    N, C = x.shape[0], x.shape[1]

    # Step 2: log_softmax 沿类轴（axis=1），稳定形式 l = x - max - log(sum(exp(x - max)))
    m = x.max(axis=1, keepdims=True)
    lsm = x - m - np.log(np.sum(np.exp(x - m), axis=1, keepdims=True))

    # Step 3: N-D 统一处理——reshape 为 (N, C, D)，labels 为 (N, D)
    lab_shape = labels.shape
    lab = np.asarray(labels).reshape(N, -1)
    lsm3 = lsm.reshape(N, C, -1)
    idx = np.clip(lab, 0, C - 1)           # 越界 label（=ignore_index）截断取值，后续按掩蔽置零
    gathered = np.take_along_axis(lsm3, idx[:, None, :], axis=1)[:, 0, :]  # (N, D) label 位置 log 概率

    # Step 4: gather 权重 W（formula.md 核心公式第二步：掩蔽与加权统一表达）
    if weights is not None:
        w_arr = np.asarray(weights, dtype=compute_dtype)
        W = w_arr[idx]
    else:
        W = np.ones_like(gathered, dtype=compute_dtype)
    W = np.where(lab == ignore_index, compute_dtype(0), W)
    loss_elem = -gathered * W               # 逐样本损失 l = -W * lsm[label]

    # Step 5: 归约（formula.md 核心公式第四步）
    if reduction == "none":
        loss = loss_elem.reshape(lab_shape)
    elif reduction == "sum":
        loss = loss_elem.sum()
    elif reduction == "mean":
        loss = loss_elem.sum() / W.sum()
    else:
        raise ValueError(f"unsupported reduction: {reduction}")

    # Step 6: 输出处理——cast 回输入 dtype，log_prop 为全量 log_softmax
    loss = np.asarray(loss).astype(in_dtype)
    log_prop = lsm.astype(in_dtype)
    return loss, log_prop


def _reference_loss(scores, labels, weights, ignore_index, reduction):
    """独立参考实现（float64）：按 ONNX 官方参考实现的 log(exp/sum) 口径，与 golden 的稳定形式构成双路径互验。"""
    xf = scores.astype(np.float64)
    N, C = xf.shape[0], xf.shape[1]
    ex = np.exp(xf - xf.max(axis=1, keepdims=True))
    p = ex / np.sum(ex, axis=1, keepdims=True)
    lp = np.log(p)
    lab = np.asarray(labels).reshape(N, -1)
    idx = np.clip(lab, 0, C - 1)
    g = np.take_along_axis(lp.reshape(N, C, -1), idx[:, None, :], axis=1)[:, 0, :]
    W = np.asarray(weights, dtype=np.float64)[idx] if weights is not None else np.ones_like(g)
    W = np.where(lab == ignore_index, 0.0, W)
    le = -g * W
    if reduction == "none":
        return le.reshape(np.asarray(labels).shape)
    if reduction == "sum":
        return le.sum()
    return le.sum() / W.sum()


def validate_output(x, y, **params):
    """校验输出正确性：shape、finite、dtype、log_prob 归一化、loss/log_prop 一致性、掩蔽置零、非负性、独立参考对拍。"""
    loss, log_prop = y
    labels = np.asarray(params['labels'])
    weights = params.get('weights')
    ignore_index = params.get('ignore_index', DEFAULT_IGNORE_INDEX)
    reduction = params.get('reduction', DEFAULT_REDUCTION)

    if x.dtype == np.float16:
        rtol = atol = FP16_RTOL
        norm_tol = 5e-3
    elif x.dtype == np.float64:
        rtol = atol = 1e-8
        norm_tol = 1e-8
    else:
        rtol = atol = 1e-5
        norm_tol = 1e-4

    results = {}
    expected_loss_shape = labels.shape if reduction == 'none' else ()
    results['loss_shape'] = (tuple(np.shape(loss)) == tuple(expected_loss_shape),
                             f"expected={expected_loss_shape}, actual={np.shape(loss)}")
    results['log_prop_shape'] = (tuple(log_prop.shape) == tuple(x.shape),
                                 f"expected={x.shape}, actual={log_prop.shape}")
    finite = bool(np.all(np.isfinite(np.asarray(loss, dtype=np.float64)))
                  and np.all(np.isfinite(log_prop.astype(np.float64))))
    results['all_finite'] = (finite, "loss and log_prop finite")
    results['dtype_match'] = (np.asarray(loss).dtype == x.dtype and log_prop.dtype == x.dtype,
                              f"expected={x.dtype}, actual loss={np.asarray(loss).dtype}, log_prop={log_prop.dtype}")

    lsm64 = log_prop.astype(np.float64)
    results['log_prop_nonpos'] = (float(np.max(lsm64)) <= 1e-6, f"max log_prop={float(np.max(lsm64)):.6e}")
    prob_sum = np.sum(np.exp(lsm64), axis=1)
    results['log_prob_normalizes'] = (float(np.max(np.abs(prob_sum - 1.0))) < norm_tol,
                                      f"max|sum(exp(log_prop))-1|={float(np.max(np.abs(prob_sum - 1.0))):.3e}")

    N, C = x.shape[0], x.shape[1]
    lab2 = labels.reshape(N, -1)
    idx = np.clip(lab2, 0, C - 1)
    g = np.take_along_axis(lsm64.reshape(N, C, -1), idx[:, None, :], axis=1)[:, 0, :]
    W = np.asarray(weights, dtype=np.float64)[idx] if weights is not None else np.ones_like(g)
    W = np.where(lab2 == ignore_index, 0.0, W)
    expected_elem = -g * W

    if reduction == 'none':
        loss64 = np.asarray(loss, dtype=np.float64).reshape(N, -1)
        ok = np.allclose(loss64, expected_elem, rtol=rtol, atol=atol)
        results['loss_vs_log_prop'] = (ok, f"max diff={float(np.max(np.abs(loss64 - expected_elem))):.3e}")
    else:
        results['loss_vs_log_prop'] = (True, "skip (reduction != none)")

    ignored = (lab2 == ignore_index)
    if reduction == 'none' and bool(ignored.any()):
        loss64 = np.asarray(loss, dtype=np.float64).reshape(N, -1)
        results['ignored_zero'] = (bool(np.all(loss64[ignored] == 0.0)),
                                   f"{int(ignored.sum())} ignored samples, all loss == 0")
    else:
        results['ignored_zero'] = (True, "no ignored sample or reduction applied")

    if weights is None:
        loss64 = np.asarray(loss, dtype=np.float64)
        results['loss_nonneg'] = (float(np.min(loss64)) >= -atol, f"min loss={float(np.min(loss64)):.6e}")
    else:
        results['loss_nonneg'] = (True, "weights present, sign follows weights")

    ref = _reference_loss(x, labels, weights, ignore_index, reduction)
    act = np.asarray(loss, dtype=np.float64)
    ok = np.allclose(act, ref, rtol=rtol, atol=atol)
    results['reference_match'] = (ok, f"max diff={float(np.max(np.abs(act - ref))):.3e}")

    return results


if __name__ == "__main__":
    w5 = np.array([0.9, 0.7, 0.8, 0.9, 0.9], dtype=np.float32)   # ONNX 文档示例权重
    w32 = np.linspace(0.5, 1.5, 32).astype(np.float32)
    lab3 = np.array([1, 3, 0])                                     # (3,5) 用 labels，含类别 0（测默认/显式 ignore_index=0）
    lab8 = np.array([0, 5, 11, 3, 7, 15, 2, 9])
    lab3d = np.array([[0, 4], [2, 1], [3, 0]])                     # (3,5,2) 用 labels
    lab3d_ig = np.array([[1, 4], [2, 1], [3, 0]])                  # 含 ignore_index=1 命中
    lab4d = np.array([[[0, 1], [2, 0]], [[1, 2], [0, 1]]])         # (2,3,2,2) 用 labels

    test_cases = [
        # 基本：三种 reduction（ignore_index=-100 不命中，等价无掩蔽）
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': -100, 'reduction': 'mean'}),
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': -100, 'reduction': 'none'}),
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': -100, 'reduction': 'sum'}),
        # weights 有/无 × 三种 reduction
        ((3, 5), np.float32, {'labels': lab3, 'weights': w5, 'ignore_index': -100, 'reduction': 'mean'}),
        ((3, 5), np.float32, {'labels': lab3, 'weights': w5, 'ignore_index': -100, 'reduction': 'none'}),
        ((3, 5), np.float32, {'labels': lab3, 'weights': w5, 'ignore_index': -100, 'reduction': 'sum'}),
        # ignore_index 命中（=0）：无权 mean（有效样本数分母）/ 有权 mean（有效权重和分母）/ none（掩蔽置零）/ sum
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': 0, 'reduction': 'mean'}),
        ((3, 5), np.float32, {'labels': lab3, 'weights': w5, 'ignore_index': 0, 'reduction': 'mean'}),
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': 0, 'reduction': 'none'}),
        ((3, 5), np.float32, {'labels': lab3, 'ignore_index': 0, 'reduction': 'sum'}),
        # 低精度 fp16（提升 FP32 计算分支）：无权 mean / 有权 none
        ((16, 32), np.float16, {'labels': np.arange(16), 'ignore_index': -100, 'reduction': 'mean'}),
        ((16, 32), np.float16, {'labels': np.arange(16), 'weights': w32, 'ignore_index': -100, 'reduction': 'none'}),
        # 高精度 fp64
        ((8, 16), np.float64, {'labels': lab8, 'ignore_index': -100, 'reduction': 'mean'}),
        # N-D：3D mean / 3D none + ignore 命中 / 4D mean
        ((3, 5, 2), np.float32, {'labels': lab3d, 'ignore_index': -100, 'reduction': 'mean'}),
        ((3, 5, 2), np.float32, {'labels': lab3d_ig, 'ignore_index': 1, 'reduction': 'none'}),
        ((2, 3, 2, 2), np.float32, {'labels': lab4d, 'ignore_index': -100, 'reduction': 'mean'}),
        # 边界：单类别 C=1（log_softmax 恒 0，loss 恒 0）/ 大规模 C=1000 / int32 labels
        ((4, 1), np.float32, {'labels': np.zeros(4, dtype=np.int64), 'ignore_index': -100, 'reduction': 'mean'}),
        ((128, 1000), np.float32, {'labels': np.arange(128), 'ignore_index': -100, 'reduction': 'mean'}),
        ((3, 5), np.float32, {'labels': lab3.astype(np.int32), 'ignore_index': -100, 'reduction': 'mean'}),
    ]

    passed = run_test_suite(
        golden_func=np_softmax_cross_entropy_loss_golden,
        test_cases=test_cases,
        validate_func=validate_output,
        op_name="SoftmaxCrossEntropyLoss"
    )

    if not passed:
        print_failure_diagnosis(op_name="SoftmaxCrossEntropyLoss")
