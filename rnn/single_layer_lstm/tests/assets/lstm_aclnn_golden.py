# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU FP64 golden and same-dtype PyTorch composition for aclnnLSTM.

The returned TensorLists follow the ACLNN header, not torch._VF.lstm's
three-output schema. The third-party reference uses explicit PyTorch operations,
including the seven caches. TTK places its inputs on the reference device.
"""

import numpy as np
import torch

__spec__ = {"aclnnLSTM": "AclnnLstmTestSpec"}


def _to_torch(value):
    """numpy -> torch 桥接：库用例（TTK aclnn schema）经 function-form golden 传入
    numpy 数组，repo ST 用例传入 torch 张量；参考实现统一按 torch 计算。
    bf16（ml_dtypes）经 int16 位桥无损转 torch.bfloat16。标量原样透传。"""
    if value is None or isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_to_torch(v) for v in value)
    if isinstance(value, np.ndarray):
        name = getattr(value.dtype, "name", str(value.dtype))
        if "bfloat16" in name:
            return torch.from_numpy(np.ascontiguousarray(value).view(np.int16)).view(
                torch.bfloat16
            )
        return torch.from_numpy(value)
    return value


def wide(value):
    return value.detach().to(device="cpu", dtype=torch.float64)


def check_options(batch_sizes, num_layers, dropout, bidirectional):
    if batch_sizes is not None:
        raise NotImplementedError("This reference supports non-packed inputs only")
    if bidirectional:
        raise NotImplementedError("This reference supports unidirectional LSTM only")
    if dropout != 0:
        raise NotImplementedError("This reference requires dropout=0")
    if (
        not isinstance(num_layers, int)
        or isinstance(num_layers, bool)
        or num_layers < 1
    ):
        raise ValueError("numLayers must be a positive integer")


def check_reference_inputs(input, *groups):
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("The PyTorch reference requires FP32, FP16 or BF16 inputs")

    def check(value):
        if value is None:
            return
        if isinstance(value, (tuple, list)):
            for tensor in value:
                check(tensor)
        elif not isinstance(value, torch.Tensor):
            raise TypeError("Expected a tensor or tensor list")
        elif value.dtype != input.dtype or value.device != input.device:
            raise ValueError("Reference inputs must share the input dtype and device")

    for group in groups:
        check(group)


def prepare(input, hx, params, has_bias, num_layers, batch_first, *, promote=True):
    if input.ndim != 3:
        raise ValueError("input must be rank 3")
    convert = wide if promote else lambda value: value.detach()
    x = convert(input).transpose(0, 1) if batch_first else convert(input)
    t, b, width = x.shape
    stride = 4 if has_bias else 2
    if len(params) != stride * num_layers:
        raise ValueError("params length must be numLayers * (4 if hasBias else 2)")
    if params[1].ndim != 2:
        raise ValueError("Recurrent weights must have shape (4H, H)")
    hidden = params[1].shape[1]
    weights = [convert(p) for p in params]
    for layer in range(num_layers):
        expected = [(4 * hidden, width if layer == 0 else hidden), (4 * hidden, hidden)]
        if has_bias:
            expected += [(4 * hidden,), (4 * hidden,)]
        for tensor, shape in zip(
            weights[layer * stride : (layer + 1) * stride], expected
        ):
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"Layer {layer}: parameter shape {tuple(tensor.shape)} != {shape}"
                )
    if hx is None:
        states = [x.new_zeros((num_layers, b, hidden)) for _ in range(2)]
    else:
        if len(hx) != 2 or any(tuple(v.shape) != (num_layers, b, hidden) for v in hx):
            raise ValueError("hx must contain h0 and c0 with shape (numLayers, B, H)")
        states = [convert(v) for v in hx]
    return x, states, weights


def forward_reference(
    input, params, hx, has_bias, num_layers, batch_first, *, promote=True
):
    x, (h0, c0), weights = prepare(
        input, hx, params, has_bias, num_layers, batch_first, promote=promote
    )
    # T=0（空序列）：y 与 saved-state 为空，hy/cy 取初始状态（与算子 A5 空输入语义一致）。
    # 结构须与常规路径同构：7 个 saved 组，每组 num_layers 个 (T,B,h) 空张量。
    if x.shape[0] == 0:
        hidden = h0.shape[-1]
        empty_y = x.new_empty((0, x.shape[1], hidden))
        if batch_first:
            empty_y = empty_y.transpose(0, 1).contiguous()
        saved = [[x.new_empty((0, x.shape[1], hidden)) for _ in range(num_layers)] for _ in range(7)]
        return (empty_y, h0, c0, *saved)
    stride = 4 if has_bias else 2
    # List order: i, candidate j, f, o, h, c, tanh(c); members are time-first.
    saved = [[] for _ in range(7)]
    hn, cn = [], []
    for layer in range(num_layers):
        wih, whh = weights[layer * stride : layer * stride + 2]
        ht, ct = h0[layer], c0[layer]
        steps = [[] for _ in range(7)]
        for xt in x:
            gates = xt @ wih.T + ht @ whh.T
            if has_bias:
                gates = (
                    gates + weights[layer * stride + 2] + weights[layer * stride + 3]
                )
            ai, af, ag, ao = gates.chunk(4, dim=-1)
            it, ft, jt, ot = ai.sigmoid(), af.sigmoid(), ag.tanh(), ao.sigmoid()
            ct = ft * ct + it * jt
            tc = ct.tanh()
            ht = ot * tc
            for bucket, value in zip(steps, (it, jt, ft, ot, ht, ct, tc)):
                bucket.append(value)
        for bucket, values in zip(saved, steps):
            bucket.append(torch.stack(values))
        x = saved[4][-1]
        hn.append(ht)
        cn.append(ct)
    output = x.transpose(0, 1).contiguous() if batch_first else x
    return (output, torch.stack(hn), torch.stack(cn), *saved)


class AclnnLstmGolden:
    def __call__(
        self,
        input,
        params,
        hx,
        batchSizes,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
    ):
        # 库用例走 function-form ABI 传入 numpy；桥接为 torch 后统一计算。
        input = _to_torch(input)
        params = _to_torch(params)
        hx = _to_torch(hx)
        batchSizes = _to_torch(batchSizes)
        check_options(batchSizes, numLayers, dropout, bidirectional)
        result = forward_reference(input, params, hx, hasBias, numLayers, batchFirst)
        return result if train else result[:3]


def aclnn_lstm_golden(
    input,
    params,
    hx,
    batchSizes,
    hasBias,
    numLayers,
    dropout,
    train,
    bidirectional,
    batchFirst,
    output,
    hy,
    cy,
    iOut,
    jOut,
    fOut,
    oOut,
    hOut,
    cOut,
    tanhCOut,
    **kwargs,
):
    """TTK function-form ABI includes output buffers in C header order."""
    result = AclnnLstmGolden()(
        input,
        params,
        hx,
        batchSizes,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
    )
    # TTK aclnn 比对按输出槽位 1:1 对应（不展开 TensorList：实测只比较 Top-10 槽位，
    # 且 TensorList 槽位只取首个成员）。因此 golden 必须返回与算子输出槽位同构的
    # 10 项：3 个标量输出 + 7 个 TensorList 的 layer 0 成员。原实现把每层展平成
    # 独立输出（3 + 7*numLayers 项），多层时从槽位 3 起错位（如 jOut 与 golden 的
    # i_l1 比对），表现为"多层 saved-state 全错"的假失败；单层因 1:1 恰好对齐。
    # 注意：layer>=1 的 saved-state 超出 TTK aclnn 比对覆盖，属覆盖缺口而非缺陷。
    if len(result) == 3:  # train=False：仅 y/hy/cy 三个输出
        return result
    return (*result[:3], *[group[0] for group in result[3:]])


class TorchRefImpl:
    def __call__(
        self,
        input,
        params,
        hx,
        batchSizes,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
        **kwargs,
    ):
        check_reference_inputs(input, params, hx)
        check_options(batchSizes, numLayers, dropout, bidirectional)
        result = forward_reference(
            input, params, hx, hasBias, numLayers, batchFirst, promote=False
        )
        if not train:
            return result[:3]
        return (*result[:3], *(tensor for group in result[3:] for tensor in group))


class AclnnLstmTestSpec:
    golden = staticmethod(aclnn_lstm_golden)
    third_party = {"torch": TorchRefImpl}
    # 两方口径（本机无 XPU 三方端点，cross_check 会无条件 GOLDEN_FAILURE；
    # 三方运行可 CLI --compare cross_check 覆盖）。显式 max_abs_error_limit：
    # LSTM 输出幅值可随权重/序列长度放大到 1e3 量级，TTK 动态上限（32*ULP 下限）
    # 固定 1e-2 会误判相对误差在 rtol 内的元素；逐元素判定仍由 rtol/atol 与
    # matched_ratio>=0.99 约束。
    tolerance = {
        "float32": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3, "max_abs_error_limit": 1e3},
        "float16": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3, "max_abs_error_limit": 1e2},
        "bfloat16": {"standard": "mix_tolerance", "rtol": 1e-2, "atol": 1e-2, "max_abs_error_limit": 1e2},
    }
