"""
cross_entropy_loss 算子 Golden 实现

PyTorch 与 NumPy 双实现，用于 NPU 精度验证。

校验：运行 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 golden.py，
     必须输出 "All tests passed: True"
    （环境变量用于禁用 torch_npu 后端自动加载）

参考：
    - req_analysis_result/SoftmaxCrossEntropyLoss/research/opensource/pytorch/formula.md
    - req_analysis_result/SoftmaxCrossEntropyLoss/research/opensource/pytorch/code_design.md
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


def _class_dim(ndim):
    """类别维固定为 dim=1（1-D 输入为 dim=0），对应 LossNLL.cpp:658"""
    return 0 if ndim == 1 else 1


def _make_target(x_shape, mode='mod', ignore_index=None):
    """
    确定性生成类别索引标签（框架实现与 NumPy 实现必须得到同一份标签）

    mode:
        'mod'   : 0..N-1 对 C 取模（覆盖不同类别）
        'zeros' : 全 0（下边界类别）
        'max'   : 全 C-1（上边界类别）
        'ignore': 在 'mod' 基础上每第 3 个置为 ignore_index
    """
    ndim = len(x_shape)
    cd = _class_dim(ndim)
    num_classes = x_shape[cd]
    batch_shape = tuple(s for i, s in enumerate(x_shape) if i != cd)
    n = int(np.prod(batch_shape)) if batch_shape else 1
    if mode == 'zeros':
        idx = np.zeros(n, dtype=np.int64)
    elif mode == 'max':
        idx = np.full(n, num_classes - 1, dtype=np.int64)
    else:
        idx = np.arange(n, dtype=np.int64) % num_classes
        if mode == 'ignore' and ignore_index is not None:
            idx[2::3] = ignore_index              # 每 3 个样本置为 ignore_index
    return idx.reshape(batch_shape) if batch_shape else idx.reshape(())


def _make_weight(num_classes, dtype):
    """确定性逐类权重"""
    return np.linspace(0.5, 1.5, num_classes).astype(dtype)


# ============== PyTorch 实现 ==============

def torch_cross_entropy_loss_golden(x, **params):
    """
    PyTorch 接口调用 golden

    使用公开接口 torch.nn.functional.cross_entropy，覆盖
    weight / ignore_index / reduction / label_smoothing 全部参数。
    """
    import torch

    reduction = params.get('reduction', 'none')
    ignore_index = params.get('ignore_index', -100)
    use_weight = params.get('use_weight', False)
    label_smoothing = params.get('label_smoothing', 0.0)
    target_mode = params.get('target_mode', 'mod')

    target_np = _make_target(x.shape, target_mode, ignore_index)
    if isinstance(x, np.ndarray):
        inp = torch.from_numpy(x)
    else:
        inp = x
    target = torch.from_numpy(target_np.astype(np.int64))
    weight = None
    if use_weight:
        weight = torch.from_numpy(_make_weight(x.shape[_class_dim(x.ndim)], x.dtype))

    y = torch.nn.functional.cross_entropy(
        inp, target, weight=weight,
        reduction=reduction, ignore_index=ignore_index,
        label_smoothing=label_smoothing)

    return y.numpy() if hasattr(y, 'numpy') else y


# ============== NumPy 实现 ==============

def np_cross_entropy_loss_golden(x: np.ndarray, **params) -> np.ndarray:
    """
    NumPy 纯实现，与 PyTorch 源码计算逻辑一致

    实现要点（镜像 cross_entropy_loss_symint 组合链路，LossNLL.cpp:632-667）：
        - log_softmax：减行最大值防 exp 溢出（PersistentSoftmax.cuh:151-165）
        - logp = x - max - log(sum)（LogSoftMaxForwardEpilogue，SoftMax.cu:44-46）
        - nll_loss：loss_i = -w[y_i]*logp[i,y_i]，ignore_index 命中置 0
          （nll_loss_forward_no_reduce_cuda_kernel，Loss.cu:173-183）
        - mean 分母为非忽略样本数或其权重和（LossNLL.cpp:288-292）
        - label_smoothing：(1-ε)*nll + (ε/C)*smooth（LossNLL.cpp:629）
        - float16 以 float 累加中间量、sum 先舍入 half 再取 log，
          逐样本乘法在 half 下进行（LogSoftmaxKernelImpl.h:77-104、LossNLL.cpp:206-208）
    """
    # Step 1: 参数与输入预处理
    reduction = params.get('reduction', 'none')
    ignore_index = params.get('ignore_index', -100)
    use_weight = params.get('use_weight', False)
    label_smoothing = params.get('label_smoothing', 0.0)
    target_mode = params.get('target_mode', 'mod')

    orig_dtype = x.dtype
    is_fp16 = (orig_dtype == np.float16)
    work_dtype = np.float32 if is_fp16 else np.dtype(orig_dtype)
    wt = np.dtype(work_dtype).type                # numpy 标量类型（float32/float64）
    xw = x.astype(work_dtype)

    cd = _class_dim(x.ndim)
    num_classes = x.shape[cd]
    batch_shape = tuple(s for i, s in enumerate(x.shape) if i != cd)
    target = _make_target(x.shape, target_mode, ignore_index)
    weight = _make_weight(num_classes, work_dtype) if use_weight else None

    # Step 2: log_softmax（类别维移到末尾后展平为 2-D）
    xp = np.moveaxis(xw, cd, -1).reshape(-1, num_classes)   # [n, C]
    m = xp.max(axis=1)                                      # m_i = max_j x_ij
    z = xp - m[:, None]
    s = np.exp(z).sum(axis=1)                                # s_i = Σ exp(x-m)
    if is_fp16:
        s = s.astype(np.float16).astype(np.float32)          # 镜像 sum 先舍入 half（LogSoftmaxKernelImpl.h:77）
    logsum = np.log(s)
    logp = xp - m[:, None] - logsum[:, None]                 # logp = x - m - log(s)
    if is_fp16:
        logp = logp.astype(np.float16)
        s16 = s.astype(np.float16)

    # Step 3: nll_loss 逐样本（ignore_index 命中置 0）
    n = xp.shape[0]
    tgt = target.reshape(n)
    valid = (tgt != ignore_index)
    if is_fp16:
        wv = _make_weight(num_classes, np.float16) if use_weight else np.ones(num_classes, dtype=np.float16)
        per = np.zeros(n, dtype=np.float16)
        per[valid] = -(logp[np.arange(n)[valid], tgt[valid]] * wv[tgt[valid]])
        # 镜像 LossNLL.cpp:208：half 下 -input*weight 单次舍入
    else:
        wv = weight if use_weight else np.ones(num_classes, dtype=work_dtype)
        per = np.where(valid, -wv[tgt] * logp[np.arange(n), tgt],
                       wt(0))

    if label_smoothing > 0.0:
        # Step 3b: 标签平滑分支（LossNLL.cpp:566-630，无 weight 路径）
        if is_fp16:
            smooth = np.zeros(n, dtype=np.float16)
            smooth[valid] = -logp[valid].sum(axis=1, dtype=np.float32).astype(np.float16)
        else:
            smooth = np.where(valid, -logp.sum(axis=1), wt(0))

    # Step 4: 归约（total_weight = 非忽略样本数或其权重和）
    if use_weight:
        total_weight = wv[tgt[valid]].sum() if valid.any() else wt(0)
    else:
        total_weight = wt(int(valid.sum()))

    if label_smoothing > 0.0:
        eps = label_smoothing
        if reduction == 'none':
            ret = ((1 - eps) * per + (eps / num_classes) * smooth).astype(work_dtype)
        elif reduction == 'sum':
            ret = (1 - eps) * per.sum() + (eps / num_classes) * smooth.sum()
        else:  # mean
            cnt = wt(int(valid.sum()))
            ret = ((1 - eps) * (per.sum() / cnt)
                   + (eps / num_classes) * (smooth.sum() / cnt))
    else:
        if reduction == 'none':
            ret = per
        elif reduction == 'sum':
            ret = per.sum()
        else:  # mean
            ret = per.sum() / total_weight if total_weight != 0 else np.nan

    # Step 5: 恢复形状与 dtype
    if reduction == 'none':
        ret = np.asarray(ret).reshape(batch_shape) if batch_shape else np.asarray(ret).reshape(())
    else:
        ret = np.asarray(ret).reshape(())
    ret = ret.astype(orig_dtype)
    return ret


# ============== 校验与测试 ==============

def validate_output(x: np.ndarray, y: np.ndarray, **params) -> dict:
    """校验输出正确性"""
    reduction = params.get('reduction', 'none')
    if reduction == 'none':
        cd = _class_dim(x.ndim)
        expected_shape = tuple(s for i, s in enumerate(x.shape) if i != cd)
    else:
        expected_shape = ()
    return validate_output_basic(x, y, expected_shape=expected_shape, **params)


if __name__ == "__main__":
    test_cases = [
        # 基本形状（默认 reduction=none，逐样本 loss）
        ((5, 10), np.float32),
        ((2, 3, 4), np.float32),
        # reduction 三分支
        ((5, 10), np.float32, {'reduction': 'mean'}),
        ((5, 10), np.float32, {'reduction': 'sum'}),
        # 大规模
        ((16, 100), np.float32, {'reduction': 'mean'}),
        # 高精度
        ((10, 20), np.float64, {'reduction': 'mean'}),
        # 低精度（half：torch 内部以 float 累加，逐样本路径精确镜像）
        ((10, 20), np.float16),
        # 边界
        ((1, 1), np.float32),
        ((1, 7), np.float32, {'reduction': 'mean'}),
        ((7,), np.float32),                       # 1-D 输入，标量输出
        ((7,), np.float32, {'reduction': 'sum'}),
        # 算子特定：ignore_index（每 3 个样本置为类别 5）
        ((8, 13), np.float32, {'target_mode': 'ignore', 'ignore_index': 5,
                               'reduction': 'none'}),
        ((8, 13), np.float32, {'target_mode': 'ignore', 'ignore_index': 5,
                               'reduction': 'mean'}),
        # 算子特定：weight 加权
        ((8, 13), np.float32, {'use_weight': True, 'reduction': 'mean'}),
        ((8, 13), np.float32, {'use_weight': True, 'reduction': 'none'}),
        # 算子特定：weight + ignore 联合
        ((8, 13), np.float32, {'use_weight': True, 'target_mode': 'ignore',
                               'ignore_index': 5, 'reduction': 'mean'}),
        # 算子特定：label_smoothing
        ((6, 11), np.float32, {'label_smoothing': 0.1, 'reduction': 'mean'}),
        ((6, 11), np.float32, {'label_smoothing': 0.1, 'reduction': 'none'}),
        # 标签上下边界
        ((7, 13), np.float32, {'target_mode': 'zeros', 'reduction': 'mean'}),
        ((7, 13), np.float32, {'target_mode': 'max', 'reduction': 'sum'}),
    ]

    passed = run_framework_comparison(
        framework_golden=torch_cross_entropy_loss_golden,
        numpy_golden=np_cross_entropy_loss_golden,
        test_cases=test_cases,
        framework_name="PyTorch",
        op_name="cross_entropy_loss"
    )

    if not passed:
        print_failure_diagnosis(op_name="cross_entropy_loss", framework="PyTorch")
