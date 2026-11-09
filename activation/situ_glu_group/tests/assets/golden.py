#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""situ_glu_group 的 TTK 多通路 TestSpec golden。

覆盖通路：
  kernel / geir           -> SituGluGroupKernelSpec（输入 numpy.ndarray）
  aclnnSituGluGroup       -> SituGluGroupAclnnSpec（aclnn 接口）
  cann_ops_nn.situ_glu_group（单算子 / TorchAir） -> SituGluGroupE2ESpec（输入 torch.Tensor）

语义（见 docs/aclnnSituGluGroup.md / op_graph/situ_glu_group_proto.h）：
  x 沿 dim 合轴为 [pre, cut]，h = cut/2；activate_left=true 时 gate=前半、up=后半，否则对调。
  situ_a = beta * tanh(gate / beta) * sigmoid(gate)
  up'    = linear_beta > 0 ? linear_beta * tanh(up / linear_beta) : up
  y      = situ_a * up'
  可选 weight（逐行标量，元素数 = dim 之前各维乘积）：y[i] = y[i] * weight[i]
  可选 group_index（count 模式，int64，1D 非空）：仅前 realBs = min(sum(group_index), 行数) 行写出。

group_index 的处理：
  - 默认（用例名不含 giclamp/trunc）：customize_inputs 把 sum 填成行数，realBs == 行数，
    golden 按全量行计算，整 tensor 比对。
  - giclamp：sum 填成 2 倍行数，验证 min(sum, bs) 的截断上限。
  - trunc：sum 填成小于行数的值（默认行数的一半，含 trunc1 时填 1），真实触发
    realBs < 行数的截断路径；golden 只返回前 realBs 行，pre_compare 把 NPU 输出裁到
    同样行数后再比对。
  - 模式来源：优先使用 `group_index_mode` 入参（sum_equals_rows / clamp / trunc /
    trunc_one），未提供时按用例名（giclamp / trunc1 / trunc）推断，保持旧 CSV 兼容。
  注意：截断用例只校验 [0, realBs) 前缀（realBs 算小会被发现）；realBs 之后的行是否被
  意外写入，需要在 kernel UT 里用 sentinel 校验（test_situ_glu_group.cpp 的
  group_index_tail_* / group_index_multichunk_tail 已覆盖）。截断支持任意 dim：
  [bs, splitD] 合并视图是行主序，"前 realBs 行"等价于扁平前缀 realBs * splitD 个元素。
"""

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:  # pragma: no cover
    _bf16 = None

__spec__ = {
    "situ_glu_group": "SituGluGroupKernelSpec",
    "aclnnSituGluGroup": "SituGluGroupAclnnSpec",
    "cann_ops_nn.situ_glu_group": "SituGluGroupE2ESpec",
    "torch.ops.cann_ops_nn.situ_glu_group": "SituGluGroupE2ESpec",
}


def _to_np(t):
    """numpy / torch(CPU|NPU) -> numpy.ndarray（bf16/fp16 抬到 fp32 便于计算）。"""
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    import torch

    if isinstance(t, torch.Tensor):
        t = t.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dtype in (torch.float16, torch.bfloat16):
            return t.float().numpy()
        return t.numpy()
    return np.asarray(t)


def _cast_out(y, target):
    s = str(target)
    if "bfloat16" in s:
        if _bf16 is None:
            # 静默退回 float32 会隐藏 bf16 舍入，导致 golden 比真实输出"更准"，
            # 掩盖精度问题；显式失败更安全。
            raise RuntimeError(
                "bfloat16 golden requires ml_dtypes; install it with `pip install ml_dtypes`"
            )
        return y.astype(_bf16)
    if "float16" in s:
        return y.astype(np.float16)
    if "float32" in s:
        return y.astype(np.float32)
    return y.astype(s)


def _row_count(shape, dim):
    n = 1
    for s in shape[:dim]:
        n *= int(s)
    return n


def _ref(x, weight, dim, beta, linear_beta, activate_left, target):
    """float32 CPU reference shared by all paths. Returns [y] as numpy."""
    xf = _to_np(x).astype(np.float32)
    nd = xf.ndim
    d = dim % nd
    h = xf.shape[d] // 2
    first, second = np.split(xf, [h], axis=d)
    gate, up = (first, second) if activate_left else (second, first)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sig = 1.0 / (1.0 + np.exp(-gate))
        situ_a = beta * np.tanh(gate / beta) * sig
        up2 = linear_beta * np.tanh(up / linear_beta) if linear_beta > 0 else up
        y = situ_a * up2

    w = _to_np(weight)
    if w is not None:
        wshape = tuple(xf.shape[:d]) + (1,) * (nd - d)
        y = y * w.astype(np.float32).reshape(wshape)

    return [_cast_out(y, target)]


GROUP_INDEX_MODE_SUM_EQUALS_ROWS = "sum_equals_rows"
GROUP_INDEX_MODE_CLAMP = "clamp"  # sum == 2 * rows, kernel clamps realBs to rows
GROUP_INDEX_MODE_TRUNC = "trunc"  # sum == rows // 2, real truncation
GROUP_INDEX_MODE_TRUNC_ONE = "trunc_one"  # sum == 1, real truncation down to one row
_GROUP_INDEX_MODES = (
    GROUP_INDEX_MODE_SUM_EQUALS_ROWS,
    GROUP_INDEX_MODE_CLAMP,
    GROUP_INDEX_MODE_TRUNC,
    GROUP_INDEX_MODE_TRUNC_ONE,
)


def _group_index_mode(testcase_name="", explicit=None):
    """Resolve the group_index fill mode.

    `explicit` (e.g. a `group_index_mode` CSV column surfaced through kwargs) wins
    over the legacy name-based convention, so the semantics stop depending on how a
    case happens to be named. Unknown values fail loudly instead of silently
    degrading to "sum == rows".
    """
    if explicit is not None:
        mode = str(explicit).strip().lower()
        if mode not in _GROUP_INDEX_MODES:
            raise ValueError(
                f"unknown group_index_mode {explicit!r}, expected one of {_GROUP_INDEX_MODES}"
            )
        return mode
    name = str(testcase_name).lower()
    if "giclamp" in name:
        return GROUP_INDEX_MODE_CLAMP
    if "trunc1" in name:
        return GROUP_INDEX_MODE_TRUNC_ONE
    if "trunc" in name:
        return GROUP_INDEX_MODE_TRUNC
    return GROUP_INDEX_MODE_SUM_EQUALS_ROWS


def _fill_group_index(x, group_index, dim, testcase_name="", mode=None):
    """按用例语义填 group_index 的 count 值。

    - sum_equals_rows：sum == 行数，所有行都产出，可整 tensor 比对；
    - clamp          ：sum == 2 * 行数，验证 min(sum, 行数) 的上钳制；
    - trunc          ：sum == max(1, 行数 // 2)，触发真实截断；
    - trunc_one      ：sum == 1，触发最小截断。
    """
    if group_index is None:
        return
    x_np = _to_np(x)
    d = int(dim) % x_np.ndim
    rows = _row_count(x_np.shape, d)
    resolved = _group_index_mode(testcase_name, mode)
    if resolved == GROUP_INDEX_MODE_CLAMP:
        target = rows * 2
    elif resolved == GROUP_INDEX_MODE_TRUNC_ONE:
        target = 1
    elif resolved == GROUP_INDEX_MODE_TRUNC:
        target = max(1, rows // 2)
    else:
        target = rows
    gi = (
        group_index.detach().cpu().numpy().reshape(-1)
        if hasattr(group_index, "detach")
        else np.asarray(group_index).reshape(-1)
    )
    n = gi.size
    if n == 0:
        return
    base = target // n
    gi[:] = base
    gi[-1] = target - base * (n - 1)
    if hasattr(group_index, "copy_"):
        import torch

        group_index.copy_(torch.from_numpy(gi.reshape(group_index.shape)))
    else:
        np.copyto(group_index, gi.reshape(group_index.shape))


def _apply_group_truncation(result, x, group_index, dim):
    """realBs < 行数时只保留 golden 的前 realBs 行；其余行算子不写出，不参与比对。

    kernel 的 [bs, splitD] 合并视图在 numpy 侧就是行主序，因此"前 realBs 行"等价于
    扁平前缀 realBs * splitD 个元素，对任意 cut 轴位置都成立（不要求 dim 是最后一维）。
    最后一维沿用二维形状，其余维度返回扁平前缀；两种形态都由 pre_compare 按扁平
    前缀裁剪 NPU 输出后再逐元素比对。
    """
    if group_index is None:
        return result
    x_np = _to_np(x)
    nd = x_np.ndim
    d = int(dim) % nd
    rows = _row_count(x_np.shape, d)
    gi = _to_np(group_index).reshape(-1)
    if gi.size == 0:
        return result
    real_bs = int(np.sum(gi.astype(np.int64)))
    real_bs = max(0, min(real_bs, rows))
    if real_bs <= 0 or real_bs >= rows or rows <= 0:
        return result
    y = result[0]
    if d == nd - 1:
        return [y.reshape(-1, y.shape[-1])[:real_bs]]
    split_d = y.size // rows
    return [y.reshape(-1)[: real_bs * split_d]]


def _to_np_output(t):
    """pre_compare 入参可能是 numpy 或 torch tensor（ACLNN/E2E）；bf16 torch 无 numpy 视图。"""
    if t is None or isinstance(t, np.ndarray):
        return t
    if hasattr(t, "detach"):
        t = t.detach()
    if hasattr(t, "cpu"):
        t = t.cpu()
    try:
        return t.numpy()
    except TypeError:
        arr = t.float().numpy()
        return arr.astype(_bf16) if _bf16 is not None else arr


def _group_trunc_pre_compare(npu_out, golden_out):
    """把 NPU 输出裁到 golden 的行数（仅截断用例需要），其余情况保持默认比对。"""
    a = _to_np_output(npu_out)
    b = _to_np_output(golden_out)
    if a is None or b is None:
        return None
    if a.size == b.size or b.size == 0 or a.size < b.size:
        return None
    return [a.reshape(-1)[: b.size].reshape(b.shape), b]


class SituGluGroupKernelSpec:
    """kernel + geir 共用（输入 numpy.ndarray）。参数名对齐 op_host/situ_glu_group_def.cpp。"""

    def golden(x, weight=None, group_index=None, **kwargs):
        dim = int(kwargs.get("dim", -1))
        beta = float(kwargs.get("beta", 1.0))
        linear_beta = float(kwargs.get("linear_beta", 0.0))
        activate_left = bool(kwargs.get("activate_left", True))
        od = kwargs.get("output_dtypes") or []
        target = od[0] if len(od) > 0 else str(np.asarray(x).dtype)
        if isinstance(target, (list, tuple)):
            target = target[0]
        y = _ref(x, weight, dim, beta, linear_beta, activate_left, target)
        return _apply_group_truncation(y, x, group_index, dim)

    def customize_inputs(x, weight=None, group_index=None, **kwargs):
        _fill_group_index(
            x,
            group_index,
            int(kwargs.get("dim", -1)),
            kwargs.get("testcase_name", ""),
            kwargs.get("group_index_mode"),
        )
        return (x, weight, group_index)

    def pre_compare(npu_out, golden_out):
        return _group_trunc_pre_compare(npu_out, golden_out)


class SituGluGroupAclnnSpec:
    """aclnnSituGluGroup（autogen 接口）: (x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft, out)。"""

    def golden(
        x,
        weightOptional=None,
        groupIndexOptional=None,
        dim=-1,
        beta=1.0,
        linearBeta=0.0,
        activateLeft=True,
        out=None,
        **kwargs,
    ):
        del out  # 输出由框架分配/回填，golden 只算数值
        x_np = _to_np(x)
        y = _ref(
            x_np,
            weightOptional,
            int(dim),
            float(beta),
            float(linearBeta),
            bool(activateLeft),
            x_np.dtype,
        )
        return _apply_group_truncation(y, x_np, groupIndexOptional, int(dim))

    def customize_inputs(
        x,
        weightOptional=None,
        groupIndexOptional=None,
        dim=-1,
        beta=1.0,
        linearBeta=0.0,
        activateLeft=True,
        out=None,
        **kwargs,
    ):
        _fill_group_index(
            x,
            groupIndexOptional,
            int(dim),
            kwargs.get("testcase_name", ""),
            kwargs.get("group_index_mode"),
        )
        return (x, weightOptional, groupIndexOptional)

    def pre_compare(npu_out, golden_out):
        return _group_trunc_pre_compare(npu_out, golden_out)


class SituGluGroupE2ESpec:
    """cann_ops_nn.situ_glu_group E2E（单算子 / TorchAir），输入为 torch.Tensor。"""

    def golden(
        x,
        weight=None,
        group_index=None,
        dim=-1,
        beta=1.0,
        linear_beta=0.0,
        activate_left=True,
        **kwargs,
    ):
        target = x.dtype if hasattr(x, "dtype") else _to_np(x).dtype
        y = _ref(
            x,
            weight,
            int(dim),
            float(beta),
            float(linear_beta),
            bool(activate_left),
            target,
        )
        return _apply_group_truncation(y, x, group_index, int(dim))

    def customize_inputs(
        x,
        weight=None,
        group_index=None,
        dim=-1,
        beta=1.0,
        linear_beta=0.0,
        activate_left=True,
        **kwargs,
    ):
        del beta, linear_beta, activate_left
        _fill_group_index(
            x,
            group_index,
            int(dim),
            kwargs.get("testcase_name", ""),
            kwargs.get("group_index_mode"),
        )
        return (x, weight, group_index)

    def pre_compare(npu_out, golden_out):
        return _group_trunc_pre_compare(npu_out, golden_out)
