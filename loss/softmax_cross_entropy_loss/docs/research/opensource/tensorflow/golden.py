"""
SparseSoftmaxCrossEntropyWithLogits 算子 Golden 实现

TensorFlow 与 NumPy 双实现，用于 NPU 精度验证。

校验：运行 python3 golden.py，必须输出 "All tests passed: True"

参考：
    - req_analysis_result/SoftmaxCrossEntropyLoss/research/opensource/tensorflow/formula.md
    - req_analysis_result/SoftmaxCrossEntropyLoss/research/opensource/tensorflow/code_design.md
"""

import numpy as np
import sys
import os

# 定位项目根
_HERE = os.path.abspath(__file__)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(_HERE))))))
for _candidate in (os.path.join(_ROOT, 'common', 'scripts'),
                   os.path.join(_ROOT, '.opencode', 'common', 'scripts')):
    if os.path.exists(os.path.join(_candidate, 'golden_common.py')):
        sys.path.insert(0, _candidate)
        break
from golden_common import (
    validate_output_basic,
    run_test_suite,
    run_framework_comparison,
    compare_results,
    print_failure_diagnosis,
)


def _make_labels(batch_shape, num_classes, mode='mod'):
    """
    确定性生成类别标签（框架实现与 NumPy 实现必须得到同一份标签）

    mode:
        'mod'  : 0..B-1 对 num_classes 取模（覆盖不同类别）
        'zeros': 全 0（下边界类别）
        'max'  : 全 num_classes-1（上边界类别）
    """
    n = int(np.prod(batch_shape)) if batch_shape else 1
    if mode == 'zeros':
        idx = np.zeros(n, dtype=np.int64)
    elif mode == 'max':
        idx = np.full(n, num_classes - 1, dtype=np.int64)
    else:
        idx = np.arange(n, dtype=np.int64) % num_classes
    return idx.reshape(batch_shape) if batch_shape else idx.reshape(())


# ============== TensorFlow 实现 ==============

def tf_sparse_softmax_cross_entropy_with_logits_golden(x, **params):
    """
    TensorFlow 接口调用 golden

    使用公开接口 tf.nn.sparse_softmax_cross_entropy_with_logits。
    说明：TensorFlow 无 ignore_index/reduction/weights 语义，本 golden 对齐
    算子的逐样本 loss（reduction=none 等价物），非法标签行为不在用例范围。
    """
    import tensorflow as tf

    if isinstance(x, np.ndarray):
        logits = tf.constant(x)
        labels = tf.constant(_make_labels(x.shape[:-1], x.shape[-1],
                                          params.get('label_mode', 'mod')))
    else:
        logits = x
        labels = tf.constant(_make_labels(logits.shape[:-1], int(logits.shape[-1]),
                                          params.get('label_mode', 'mod')))

    y = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=labels, logits=logits)

    return y.numpy() if hasattr(y, 'numpy') else y


# ============== NumPy 实现 ==============

def np_sparse_softmax_cross_entropy_with_logits_golden(x: np.ndarray, **params) -> np.ndarray:
    """
    NumPy 纯实现，与 TensorFlow 源码计算逻辑一致

    实现要点：
        - 减行最大值防 exp 溢出（对应 sparse_xent_op.h:195-201）
        - loss = log(s_i) - z[i, y_i]，避免 log(exp())（对应
          SparseXentLossGenerator，sparse_xent_op.h:209-214）
        - 高维输入先展平为 2-D，与 Python 封装一致（nn_ops.py:4643-4650）
        - float16 提升为 float32 计算、结果转回 float16（nn_ops.py:4599-4600）
        - 与 TensorFlow kernel 源码实现逻辑一致
    """
    # Step 1: 输入预处理（float16 提升 + 高维展平为 2-D）
    orig_dtype = x.dtype
    if orig_dtype == np.float16:
        x = x.astype(np.float32)
    num_classes = x.shape[-1]
    batch_shape = x.shape[:-1]
    n = int(np.prod(batch_shape)) if batch_shape else 1
    labels = _make_labels(batch_shape, num_classes, params.get('label_mode', 'mod'))
    logits2d = x.reshape(n, num_classes)
    labels1d = labels.reshape(n)

    # Step 2: 核心计算（镜像 SparseXentEigenImpl，sparse_xent_op.h:168-225）
    m = logits2d.max(axis=1)                       # 第 1 步：m_i = max_j x_ij
    z = logits2d - m[:, None]                      # 第 2 步：z_ij = x_ij - m_i
    s = np.exp(z).sum(axis=1)                      # 第 3 步：s_i = Σ exp(z_ij)
    rows = np.arange(n)
    loss = np.log(s) - z[rows, labels1d]           # 第 4 步：loss_i = log(s_i) - z[i,y_i]

    # Step 3: 输出处理（恢复 batch 形状 + float16 回转）
    loss = loss.reshape(batch_shape) if batch_shape else loss.reshape(())
    if orig_dtype == np.float16:
        loss = loss.astype(np.float16)
    return loss


# ============== 校验与测试 ==============

def validate_output(x: np.ndarray, y: np.ndarray, **params) -> dict:
    """校验输出正确性"""
    expected_shape = x.shape[:-1]
    return validate_output_basic(x, y, expected_shape=expected_shape, **params)


if __name__ == "__main__":
    test_cases = [
        # 基本形状
        ((5, 10), np.float32),
        ((2, 3, 4), np.float32),
        # 大规模
        ((16, 100), np.float32),
        # 高精度
        ((10, 20), np.float64),
        # 低精度
        ((10, 20), np.float16),
        # 边界
        ((1, 1), np.float32),
        ((1, 7), np.float32),
        ((3, 1), np.float32),
        # 算子特定：标签下边界（全 0 类）
        ((7, 13), np.float32, {'label_mode': 'zeros'}),
        # 算子特定：标签上边界（全 C-1 类）
        ((7, 13), np.float32, {'label_mode': 'max'}),
    ]

    passed = run_framework_comparison(
        framework_golden=tf_sparse_softmax_cross_entropy_with_logits_golden,
        numpy_golden=np_sparse_softmax_cross_entropy_with_logits_golden,
        test_cases=test_cases,
        framework_name="TensorFlow",
        op_name="SparseSoftmaxCrossEntropyWithLogits"
    )

    if not passed:
        print_failure_diagnosis(op_name="SparseSoftmaxCrossEntropyWithLogits", framework="TensorFlow")
