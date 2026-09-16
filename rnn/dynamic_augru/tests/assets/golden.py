#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Torch reference for DynamicAUGRU; keeps the caller's tensor device.

FP16 operands accumulate in FP32. Long/wide shapes use two FP32 components,
matching the arithmetic policy in op_host/arch35/dynamic_augru_tiling_arch35.cpp.
No output rounding feeds the recurrence; no FP64 recurrence is used.
"""

import torch

__spec__ = {"dynamic_augru": "DynamicAUGRUTestSpec"}
_OUTPUT_NAMES = ("y", "output_h", "update", "update_att", "reset", "new", "hidden_new")


def _pair(value):
    return value, torch.zeros_like(value)


def _add(a, b):
    s = a[0] + b[0]
    v = s - a[0]
    e = ((a[0] - (s - v)) + (b[0] - v)) + (a[1] + b[1])
    hi = s + e
    finite = torch.isfinite(s)
    return torch.where(finite, hi, s), torch.where(finite, e - (hi - s), 0.0)


def _neg(a):
    return -a[0], -a[1]


def _sub(a, b):
    return _add(a, _neg(b))


def _product_residual(a, b, product):
    # Dekker split using truncated mantissas avoids the splitter's overflow.
    # Both pieces and all arithmetic stay FP32; this supplies FMA(a,b,-a*b)
    # for the finite normal products used by the compensated kernel.
    ah = (a.contiguous().view(torch.int32) & -4096).view(torch.float32)
    bh = (b.contiguous().view(torch.int32) & -4096).view(torch.float32)
    al, bl = a - ah, b - bh
    return ((ah * bh - product) + ah * bl + al * bh) + al * bl


def _mul(a, b):
    p = a[0] * b[0]
    e = _product_residual(a[0], b[0], p) + (a[0] * b[1] + a[1] * b[0])
    hi = p + e
    finite = torch.isfinite(p)
    return torch.where(finite, hi, p), torch.where(finite, e - (hi - p), 0.0)


def _constant(a, hi, lo=0.0):
    return torch.full_like(a[0], hi), torch.full_like(a[0], lo)


def _div(a, b):
    q = a[0] / b[0]
    r = _sub(a, _mul(b, _pair(q)))
    return _add(_pair(q), _pair((r[0] + r[1]) / b[0]))


def _select(condition, a, b):
    return tuple(torch.where(condition, x, y) for x, y in zip(a, b))


def _exp_negative(x):
    # Same range reduction and polynomial as dynamic_augru_compensated_math.h.
    safe = torch.where(torch.isfinite(x[0]) & (x[0] >= -90.0), x[0], 0.0)
    n = torch.trunc(safe * 1.4426950408889634 - 0.5).to(torch.int32)
    r = _sub(x, _mul(_pair(n.to(torch.float32)), _constant(x, 0.6931471824645996, -1.904654299957768e-9)))
    coefficients = (
        (1.6059044372074283e-10, -5.352526511562726e-18),
        (2.0876755879584152e-9, 1.1082839809204342e-16),
        (2.5052107943679403e-8, 4.4176230446483665e-16),
        (2.755731998149713e-7, -7.575112209051195e-15),
        (2.7557318844628753e-6, 3.793571224297229e-14),
        (2.4801587642286904e-5, -3.40699609366682e-13),
        (1.9841270113829523e-4, -2.725596874933456e-12),
        (1.3888889225199819e-3, -3.3631094437103215e-11),
        (8.333333767950535e-3, -4.34617203337595e-10),
        (4.16666679084301e-2, -1.2417634698280722e-9),
        (1.666666716337204e-1, -4.967053879312289e-9),
        (0.5, 0.0), (1.0, 0.0), (1.0, 0.0),
    )
    p = _constant(x, *coefficients[0])
    for coefficient in coefficients[1:]:
        p = _add(_mul(p, r), _constant(x, *coefficient))
    result = tuple(torch.ldexp(component, n) for component in p)
    result = _select(x[0] < -90.0, _constant(x, 0.0), result)
    return _select(torch.isnan(x[0]), x, result)


def _sigmoid(x):
    positive = x[0] >= 0.0
    e = _exp_negative(_select(positive, _neg(x), x))
    one = _constant(x, 1.0)
    return _div(_select(positive, one, e), _add(one, e))


def _tanh(x):
    positive = x[0] >= 0.0
    e = _exp_negative(_mul(_select(positive, _neg(x), x), _constant(x, 2.0)))
    one = _constant(x, 1.0)
    value = _div(_sub(one, e), _add(one, e))
    return _select(positive, value, _neg(value))


def _dot_block(a, b, half_input=False):
    shape = (*a[0].shape[:-1], b.shape[-1])
    total = torch.zeros(shape, dtype=torch.float32, device=b.device)
    correction = torch.zeros_like(total)
    for k in range(b.shape[0]):
        hi, lo = a[0][..., k, None], a[1][..., k, None]
        product = hi * b[k]
        residual = 0.0 if half_input else _product_residual(hi, b[k], product) + lo * b[k]
        next_total = total + product
        v = next_total - total
        error = (total - (next_total - v)) + (product - v)
        correction = correction + (error + residual)
        total = next_total
    value = _add(_pair(total), _pair(correction))
    return _select(torch.isfinite(total), value, _pair(total))


def _dot(a, b, half_input=False):
    # Batch rows are independent. Bound temporary matrices to improve cache
    # locality without changing the K reduction or either FP32 component.
    shape = (*a[0].shape[:-1], b.shape[-1])
    flat = tuple(part.reshape(-1, part.shape[-1]) for part in a)
    rows = max(1, 262144 // b.shape[-1])
    if flat[0].shape[0] <= rows:
        return _dot_block(a, b, half_input)
    result = tuple(torch.empty((flat[0].shape[0], b.shape[-1]),
                              dtype=torch.float32, device=b.device) for _ in range(2))
    for start in range(0, flat[0].shape[0], rows):
        block = _dot_block(tuple(part[start:start + rows] for part in flat), b, half_input)
        for target, value in zip(result, block):
            target[start:start + rows] = value
    return tuple(part.reshape(shape) for part in result)


def _use_compensation(time, hidden):
    return not (time <= 4 or hidden <= 128 or (hidden <= 256 and time <= 128)
                or (hidden <= 512 and time <= 32) or (hidden <= 768 and time <= 16))


def dynamic_augru_golden(
    x, weight_input, weight_hidden, weight_att,
    bias_input=None, bias_hidden=None, seq_length=None, init_h=None,
    gate_order="zrh", state_dtype=None,
):
    x, wi, wh, attention = (torch.as_tensor(v) for v in (x, weight_input, weight_hidden, weight_att))
    if any(v.dtype != torch.float16 for v in (x, wi, wh, attention)):
        raise ValueError("x, weights and attention must be float16")
    if x.ndim != 3 or wh.ndim != 2 or wi.ndim != 2 or attention.ndim != 2:
        raise ValueError("x/weight_input/weight_hidden/weight_att ranks must be 3/2/2/2")
    time, batch, input_size = x.shape
    hidden = wh.shape[0]
    if min(time, batch, input_size, hidden) <= 0:
        raise ValueError("T/B/I/H must all be positive")
    if wi.shape != (input_size, 3 * hidden) or wh.shape != (hidden, 3 * hidden) or attention.shape != (time, batch):
        raise ValueError("inconsistent input shapes")
    if gate_order not in ("zrh", "rzh"):
        raise ValueError("gate_order must be zrh or rzh")
    states = [torch.as_tensor(v, device=x.device) if v is not None else None
              for v in (bias_input, bias_hidden, init_h)]
    inferred = next((v.dtype for v in states if v is not None), x.dtype)
    state_dtype = inferred if state_dtype is None else state_dtype
    if state_dtype not in (torch.float16, torch.float32) or state_dtype != inferred:
        raise ValueError("state dtype must match the first present state input")
    for value, shape in zip(states, ((3 * hidden,), (3 * hidden,), (1, batch, hidden))):
        if value is not None and (value.dtype != state_dtype or value.shape != shape):
            raise ValueError("state input dtype or shape mismatch")
    sequence = None if seq_length is None else torch.as_tensor(seq_length, device=x.device)
    if sequence is not None:
        shape = (batch,) if sequence.dtype == torch.int32 else (time, batch, hidden)
        if sequence.dtype not in (torch.int32, torch.float16) or sequence.shape != shape:
            raise ValueError("seq_length must be int32 [B] or float16 [T,B,H]")
    x, wi, wh, attention = (v.to(dtype=torch.float32) for v in (x, wi, wh, attention))
    bi, bh, initial = (None if v is None else v.to(dtype=torch.float32) for v in states)
    previous = torch.zeros((batch, hidden), dtype=torch.float32, device=x.device) if initial is None else initial[0]
    wide = _use_compensation(time, hidden)
    projection = _dot(_pair(x), wi, half_input=True) if wide else x @ wi
    if bi is not None:
        projection = _add(projection, _pair(bi)) if wide else projection + bi
    if wide:
        previous = _pair(previous)
    outputs = [[] for _ in _OUTPUT_NAMES]
    zi, ri = (0, 1) if gate_order == "zrh" else (1, 0)
    for t in range(time):
        gh = _dot(previous, wh) if wide else previous @ wh
        if bh is not None:
            gh = _add(gh, _pair(bh)) if wide else gh + bh
        if wide:
            gx = tuple(zip(*(part[t].chunk(3, dim=-1) for part in projection)))
            gh = tuple(zip(*(part.chunk(3, dim=-1) for part in gh)))
            update = _sigmoid(_add(gx[zi], gh[zi]))
            reset = _sigmoid(_add(gx[ri], gh[ri]))
            candidate = _tanh(_add(gx[2], _mul(reset, gh[2])))
            update_att = _mul(_sub(_constant(update, 1.0), _pair(attention[t, :, None])), update)
            current = _add(candidate, _mul(update_att, _sub(previous, candidate)))
        else:
            gx, gh = projection[t].chunk(3, dim=-1), gh.chunk(3, dim=-1)
            update = 1.0 / (1.0 + torch.exp(-(gx[zi] + gh[zi])))
            reset = 1.0 / (1.0 + torch.exp(-(gx[ri] + gh[ri])))
            candidate = torch.tanh(gx[2] + reset * gh[2])
            update_att = (1.0 - attention[t, :, None]) * update
            current = candidate + update_att * (previous - candidate)
        if sequence is not None:
            if sequence.dtype == torch.int32:
                condition = t < sequence[:, None]
                current = _select(condition, current, previous) if wide else torch.where(condition, current, previous)
            else:
                mask = sequence[t].to(dtype=torch.float32)
                current = (_add(previous, _mul(_pair(mask), _sub(current, previous))) if wide
                           else previous + mask * (current - previous))
        values = (current, current, update, update_att, reset, candidate, gh[2])
        for out, value in zip(outputs, values):
            out.append((value[0] + value[1] if wide else value).to(dtype=state_dtype))
        previous = current
    return {name: torch.stack(out) for name, out in zip(_OUTPUT_NAMES, outputs)}


class DynamicAUGRUTestSpec:
    @staticmethod
    def golden(
        x, weight_input, weight_hidden, weight_att,
        bias_input=None, bias_hidden=None, seq_length=None, init_h=None,
        direction="UNIDIRECTIONAL", cell_depth=1, keep_prob=1.0, cell_clip=-1.0,
        num_proj=0, time_major=True, activation="tanh", gate_order="zrh",
        reset_after=True, is_training=True, **kwargs,
    ):
        fixed = (direction, cell_depth, keep_prob, cell_clip, num_proj, time_major, activation, reset_after)
        if fixed != ("UNIDIRECTIONAL", 1, 1.0, -1.0, 0, True, "tanh", True):
            raise ValueError("unsupported DynamicAUGRU attributes")
        outputs = dynamic_augru_golden(x, weight_input, weight_hidden, weight_att,
                                     bias_input, bias_hidden, seq_length, init_h, gate_order)
        return [outputs[name] for name in _OUTPUT_NAMES]

    @staticmethod
    def compare(*outputs, compare_context=None, **kwargs):
        if len(outputs) != 14:
            raise ValueError("expected seven NPU outputs followed by seven goldens")
        results = []
        for actual, golden in zip(outputs[:7], outputs[7:]):
            actual = torch.as_tensor(actual)
            golden = torch.as_tensor(golden, device=actual.device)
            if actual.shape != golden.shape or actual.dtype != golden.dtype:
                results.append({"pass": False, "precision": 0.0, "error_info": "shape/dtype mismatch"})
                continue
            rtol, atol = (1e-2, 1e-3) if golden.dtype == torch.float16 else (5e-3, 5e-4)
            actual, golden = actual.to(torch.float32), golden.to(torch.float32)
            matched = torch.isclose(actual, golden, rtol=rtol, atol=atol, equal_nan=True)
            passed = bool(torch.all(matched))
            precision = float(matched.to(torch.float32).mean()) * 100.0 if matched.numel() else 100.0
            results.append({"pass": passed, "precision": precision, "error_info": None if passed else "output mismatch"})
        return results

    tolerance = {"float16": {"standard": "stat_rel_err"}, "float32": {"standard": "stat_rel_err"}}
