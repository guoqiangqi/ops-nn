# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK references for Torch LSTM training and standalone aclnnLstmBackward.

npu_vf_testkits.lstm_train is a test-adapter entry point for LSTM forward
followed by autograd.grad with explicit dy, dh_n and dc_n inputs. It returns
(y, h_n, c_n, dx, dh0, dc0, *dparams), with gradients ordered like params.
Its reference uses native CPU FP64 and same-dtype CUDA without importing the
adapter package.

The ACLNN entry compares standalone backward on NPU with CPU FP64 and
same-dtype CUDA using the supplied seven saved-state lists. The CUDA reference
is explicit PyTorch BPTT, not native LSTM autograd with recomputed caches.
customize_inputs prepares consistent
caches in the declared dtype without modifying the input, weights or upstream
gradients. All ACLNN helpers are local to this file.
"""

import contextlib
import warnings
from typing import List

import numpy as np
import torch

__spec__ = {
    "lstm_training_e2e_golden.lstm_train": "VfLstmTrainTestSpec",
    "aclnnLstmBackward": "AclnnLstmBackwardTestSpec",
}


def _wide(value):
    return value.detach().to(device="cpu", dtype=torch.float64)


def _leaf(value):
    return value.detach().clone().requires_grad_(True)


def _fp64(args):
    if len(args) != 12:
        raise ValueError(
            "Expected input, hx, params, dy, dh_n, dc_n and six VF attributes"
        )
    x, hx, params, dy, dh_n, dc_n, *attributes = args
    for name, value in zip(("dy", "dh_n", "dc_n"), (dy, dh_n, dc_n)):
        if value.dtype != x.dtype or value.device != x.device:
            raise ValueError(
                f"{name} must have the input dtype and device before golden promotion"
            )
    return (
        _wide(x),
        [_wide(t) for t in hx],
        [_wide(t) for t in params],
        _wide(dy),
        _wide(dh_n),
        _wide(dc_n),
        *attributes,
    )


def _backend(args):
    # CUDA ATen accepts H=0; cuDNN rejects it. Do not change device, dtype or TF32 policy.
    if args[0].device.type == "cuda" and args[1][0].shape[-1] == 0:
        warnings.warn(
            "H=0 reference uses CUDA ATen with cuDNN disabled",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.backends.cudnn.flags(
            enabled=False,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        )
    return contextlib.nullcontext()


def _forward(args):
    if len(args) != 9:
        raise ValueError("Expected the nine arguments of aten::lstm.input")
    if float(args[5]) != 0.0:
        raise ValueError(
            "Cross-backend dropout masks are not synchronized; dropout must be zero"
        )
    return tuple(torch._VF.lstm(*args))


def _train(args):
    if len(args) != 12:
        raise ValueError(
            "Expected input, hx, params, dy, dh_n, dc_n and six VF attributes"
        )
    x, hx, params, dy, dh_n, dc_n, *attributes = args
    if not attributes[3]:
        raise ValueError("lstm_train requires train=True")
    leaves = [_leaf(x), *(_leaf(t) for t in hx), *(_leaf(t) for t in params)]
    call = (leaves[0], leaves[1:3], leaves[3:], *attributes)
    with torch.enable_grad(), _backend(call):
        outputs = _forward(call)
        if not any(value.requires_grad for value in outputs):
            raise RuntimeError("Reference returned no autograd graph")
        upstream = (dy, dh_n, dc_n)
        for name, gradient, value in zip(("dy", "dh_n", "dc_n"), upstream, outputs):
            if (
                gradient.shape != value.shape
                or gradient.dtype != value.dtype
                or gradient.device != value.device
            ):
                raise ValueError(
                    f"{name} must match its output's shape, dtype and device"
                )
        gradients = torch.autograd.grad(outputs, leaves, grad_outputs=upstream)
    return tuple(value.detach() for value in outputs) + gradients


def backward_golden(*args, **kwargs):
    promoted = _fp64(args)
    result = _train(promoted)
    input, hx, params, _, _, _, has_biases, num_layers, _, _, _, batch_first = promoted
    forward = _aclnn_forward_reference(
        input, params, hx, has_biases, num_layers, batch_first, cpu_fp64=True
    )
    return result + tuple(torch.stack(values) for values in forward[3:])


class _BackwardCuda:
    def __call__(
        self,
        input,
        hx,
        params,
        dy,
        dh_n,
        dc_n,
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
        **kwargs,
    ):
        if input.device.type != "cuda":
            raise ValueError("The third-party reference must run on CUDA")
        args = (
            input,
            hx,
            params,
            dy,
            dh_n,
            dc_n,
            has_biases,
            num_layers,
            dropout,
            train,
            bidirectional,
            batch_first,
        )
        result = _train(args)
        forward = _aclnn_forward_reference(
            input, params, hx, has_biases, num_layers, batch_first, cpu_fp64=False
        )
        return result + tuple(torch.stack(values) for values in forward[3:])


def _array64(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(torch.float64).numpy()
    array = np.asarray(value)
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        bits = array.view(np.uint16).astype(np.uint32)
        array = (bits << 16).view(np.float32)
    return array.astype(np.float64, copy=False)


def _cpu_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.asarray(value)
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        bits = array.view(np.uint16).astype(np.uint32)
        array = (bits << 16).view(np.float32)
    return torch.from_numpy(np.array(array, copy=True))


def _dtype_name(value):
    if isinstance(value, torch.Tensor):
        return str(value.dtype).removeprefix("torch.")
    dtype = np.asarray(value).dtype
    if dtype.kind == "V" and dtype.itemsize == 2:
        return "bfloat16"
    name = str(dtype)
    if "bfloat16" in name:
        return "bfloat16"
    return name


def _cache_replay(compare_context, caches):
    tensors = compare_context.input_tensors
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 6:
        raise ValueError(
            "cache-conditioned comparison requires the six LSTM tensor groups"
        )
    input, hx, params, dy, dh_n, dc_n = tensors[:6]
    input = _cpu_tensor(input)
    hx = [_cpu_tensor(value) for value in hx]
    params = [_cpu_tensor(value) for value in params]
    dy, dh_n, dc_n = (_cpu_tensor(value) for value in (dy, dh_n, dc_n))
    attributes = compare_context.attributes
    num_layers = int(attributes["num_layers"])
    cache_tensors = [_cpu_tensor(value) for value in caches]
    if len(cache_tensors) != 7 or any(value.ndim != 4 for value in cache_tensors):
        raise ValueError("expected seven saved-state tensors with shape (L,T,B,H)")
    if any(value.shape[0] != num_layers for value in cache_tensors):
        raise ValueError("saved-state layer count does not match num_layers")
    saved = [[value[layer] for layer in range(num_layers)] for value in cache_tensors]
    dx, dh0, dc0, dparams = AclnnLstmBackwardGolden(
        cpu_fp64=True, layer_boundary_dtype=_dtype_name(input)
    )(
        input,
        hx,
        params,
        dy,
        dh_n,
        dc_n,
        *saved,
        None,
        bool(attributes["has_biases"]),
        num_layers,
        float(attributes["dropout"]),
        bool(attributes["train"]),
        bool(attributes["bidirectional"]),
        bool(attributes["batch_first"]),
        None,
    )
    return (dx, dh0, dc0, *dparams)


def _fold_to_public_dtype(reference, dtype_name):
    reference = _array64(reference)
    if dtype_name == "bfloat16":
        return torch.from_numpy(reference).to(torch.bfloat16).to(torch.float64).numpy()
    if dtype_name not in ("float16", "float32"):
        raise ValueError(f"unsupported cache-conditioned dtype {dtype_name}")
    with np.errstate(over="ignore", invalid="ignore"):
        return reference.astype(np.dtype(dtype_name)).astype(np.float64)


def _tensor_to_public_dtype(value, dtype_name):
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"unsupported public dtype {dtype_name}")
    return value.to(dtype).to(value.dtype)


def _apply_public_overflow_semantics(reference, dtype_name):
    reference = _array64(reference).copy()
    folded = _fold_to_public_dtype(reference, dtype_name)
    overflow = np.isfinite(reference) & np.isinf(folded)
    reference[overflow] = folded[overflow]
    return reference


def _cache_replay_result(
    npu, npu_reference, cuda, cuda_reference, dtype_name, output_index, options
):
    actual = _array64(npu).reshape(-1)
    replay_expected = _array64(npu_reference).reshape(-1)
    cuda_array = _array64(cuda).reshape(-1)
    cuda_replay_expected = _array64(cuda_reference).reshape(-1)
    if not (
        actual.shape
        == replay_expected.shape
        == cuda_array.shape
        == cuda_replay_expected.shape
    ):
        raise ValueError(
            "cache replay size mismatch among NPU/CUDA outputs and references"
        )

    # Cross-check the errors around each backend's own forward-cache trajectory.
    # Translating CUDA's error onto the NPU reference keeps the standard L2
    # comparator while removing forward-cache drift from the backward verdict.
    with np.errstate(invalid="ignore", over="ignore"):
        aligned_cuda = replay_expected + (cuda_array - cuda_replay_expected)
    expected = _apply_public_overflow_semantics(replay_expected, dtype_name)
    aligned_cuda = _apply_public_overflow_semantics(aligned_cuda, dtype_name)

    from ttk.core_modules.common.comparison.cross_check import CrossCheckComparison

    comparison = CrossCheckComparison(
        actual,
        expected,
        output_index,
        dtype_name,
        options,
        third_party=aligned_cuda,
    )
    precision, log, passed, metrics = comparison.compare()

    public_expected = _fold_to_public_dtype(npu_reference, dtype_name).reshape(-1)
    equal = (
        (np.isnan(actual) & np.isnan(public_expected))
        | (np.isposinf(actual) & np.isposinf(public_expected))
        | (np.isneginf(actual) & np.isneginf(public_expected))
        | (
            np.isfinite(actual)
            & np.isfinite(public_expected)
            & (actual == public_expected)
        )
    )
    mismatch_count = int(equal.size - np.count_nonzero(equal))
    metrics["cache_conditioned"] = {
        "npu_public_mismatch_count": mismatch_count,
        "npu_public_equal_ratio": float(np.mean(equal)) if equal.size else 1.0,
    }
    if mismatch_count == 0:
        passed = True
        precision = "PASS"
        log = None
    return {
        "pass": bool(passed),
        "precision": precision,
        "error_info": log or None,
        "metrics": metrics,
    }


def vf_lstm_cache_compare(*values, third_parties=None, compare_context=None):
    if compare_context is None or third_parties is None:
        raise ValueError(
            "cache-conditioned comparison requires compare context and CUDA outputs"
        )
    if len(values) % 2 != 0:
        raise ValueError("NPU and golden output counts differ")
    count = len(values) // 2
    outputs, goldens = values[:count], values[count:]
    third_parties = tuple(third_parties)
    if len(third_parties) != count or count < 14:
        raise ValueError(
            "expected matching NPU/golden/CUDA outputs including seven caches"
        )
    params = compare_context.input_tensors[2]
    public_count = 6 + len(params)
    if count != public_count + 7:
        raise ValueError(
            f"unexpected LSTM output count {count}, expected {public_count + 7}"
        )
    npu_replay = _cache_replay(compare_context, outputs[public_count:])
    cuda_replay = _cache_replay(compare_context, third_parties[public_count:])

    from ttk.core_modules.common.comparison.cross_check import CrossCheckComparison

    results = []
    options = {
        "level": "L2",
        "mare_ratio": 2.0,
        "mere_ratio": 1.2,
        "rmse_ratio": 1.2,
        "small_value": None,
        "small_value_atol": None,
    }
    small = {
        "float16": (2**-11, 2**-16),
        "bfloat16": (2**-8, 2**-16),
        "float32": (2**-14, 2**-30),
    }
    for index in range(3):
        dtype_name = _dtype_name(outputs[index])
        local_options = dict(options)
        local_options["small_value"], local_options["small_value_atol"] = small[
            dtype_name
        ]
        comparison = CrossCheckComparison(
            np.asarray(outputs[index]),
            np.asarray(goldens[index]),
            index,
            dtype_name,
            local_options,
            third_party=np.asarray(third_parties[index]),
        )
        precision, log, passed, metrics = comparison.compare()
        results.append(
            {
                "pass": bool(passed),
                "precision": precision,
                "error_info": log or None,
                "metrics": metrics,
            }
        )
    for offset, index in enumerate(range(3, public_count)):
        dtype_name = _dtype_name(outputs[index])
        local_options = dict(options)
        local_options["small_value"], local_options["small_value_atol"] = small[
            dtype_name
        ]
        results.append(
            _cache_replay_result(
                outputs[index],
                npu_replay[offset],
                third_parties[index],
                cuda_replay[offset],
                dtype_name,
                index,
                local_options,
            )
        )
    results.extend({"pass": True, "precision": "CACHE_DIAGNOSTIC"} for _ in range(7))
    return results


class VfLstmTrainTestSpec:
    golden = staticmethod(backward_golden)
    third_party = {"torch": _BackwardCuda}
    compare = staticmethod(vf_lstm_cache_compare)
    tolerance = {
        name: {"standard": "cross_check", "level": "L2"}
        for name in ("float32", "float16", "bfloat16")
    }


def _check_aclnn_options(batch_sizes, num_layers, dropout, bidirectional):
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


def _prepare_aclnn(input, hx, params, has_bias, num_layers, batch_first, cpu_fp64=True):
    if input.ndim != 3:
        raise ValueError("input must be rank 3")

    def convert(value):
        if cpu_fp64:
            return _wide(value)
        if value.device != input.device or value.dtype != input.dtype:
            raise ValueError("CUDA inputs must share the input device and dtype")
        return value.detach()

    x = convert(input).transpose(0, 1) if batch_first else convert(input)
    t, b, width = x.shape
    if t == 0:
        raise NotImplementedError("T=0 is outside this reference's supported domain")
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


def _aclnn_forward_reference(
    input, params, hx, has_bias, num_layers, batch_first, cpu_fp64=True
):
    x, (h0, c0), weights = _prepare_aclnn(
        input, hx, params, has_bias, num_layers, batch_first, cpu_fp64
    )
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


class AclnnLstmBackwardGolden:
    def __init__(self, cpu_fp64=True, layer_boundary_dtype=None):
        self.cpu_fp64 = cpu_fp64
        self.layer_boundary_dtype = layer_boundary_dtype

    def __call__(
        self,
        input,
        hx,
        params,
        dy,
        dh,
        dc,
        i,
        g,
        f,
        o,
        h,
        c,
        tanhc,
        batchSizesOptional,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
        outputMask,
    ):
        _check_aclnn_options(batchSizesOptional, numLayers, dropout, bidirectional)
        if not train:
            raise ValueError("Backward reference requires train=True")
        if outputMask is not None and len(outputMask) != 4:
            raise ValueError("outputMask must have length 4 when provided")
        x, (h0, c0), weights = _prepare_aclnn(
            input, hx, params, hasBias, numLayers, batchFirst, self.cpu_fp64
        )
        t, b, _ = x.shape
        hidden = h0.shape[-1]
        saved = (i, g, f, o, h, c, tanhc)
        for name, values in zip(("i", "g", "f", "o", "h", "c", "tanhc"), saved):
            if len(values) != numLayers or any(
                tuple(v.shape) != (t, b, hidden) for v in values
            ):
                raise ValueError(
                    f"{name} must contain numLayers time-first (T, B, H) tensors"
                )

        def convert(value):
            if self.cpu_fp64:
                return _wide(value)
            if value.device != input.device or value.dtype != input.dtype:
                raise ValueError(
                    "CUDA caches and gradients must share the input device and dtype"
                )
            return value.detach()

        si, sg, sf, so, sh, sc, st = [[convert(v) for v in values] for values in saved]

        def upstream(value, shape, name):
            if value is None:
                return x.new_zeros(shape)
            if tuple(value.shape) != tuple(shape):
                raise ValueError(f"{name} shape {tuple(value.shape)} != {tuple(shape)}")
            return convert(value)

        out_shape = (b, t, hidden) if batchFirst else (t, b, hidden)
        grad = upstream(dy, out_shape, "dy")
        if batchFirst:
            grad = grad.transpose(0, 1)
        dhn = upstream(dh, h0.shape, "dh")
        dcn = upstream(dc, c0.shape, "dc")
        dh0, dc0 = torch.zeros_like(h0), torch.zeros_like(c0)
        dparams = [torch.zeros_like(p) for p in weights]
        stride = 4 if hasBias else 2
        for layer in reversed(range(numLayers)):
            layer_x = x if layer == 0 else sh[layer - 1]
            dx = torch.zeros_like(layer_x)
            index = layer * stride
            wih, whh = weights[index : index + 2]
            dht, dct = dhn[layer], dcn[layer]
            for step in reversed(range(t)):
                hp = h0[layer] if step == 0 else sh[layer][step - 1]
                cp = c0[layer] if step == 0 else sc[layer][step - 1]
                it, gt, ft, ot, tc = (v[layer][step] for v in (si, sg, sf, so, st))
                dht = dht + grad[step]
                dct = dct + dht * ot * (1 - tc * tc)
                dai = dct * gt * it * (1 - it)
                daf = dct * cp * ft * (1 - ft)
                dag = dct * it * (1 - gt * gt)
                dao = dht * tc * ot * (1 - ot)
                da = torch.cat((dai, daf, dag, dao), dim=-1)
                dx[step] = da @ wih
                dht = da @ whh
                dct = dct * ft
                dparams[index] += da.T @ layer_x[step]
                dparams[index + 1] += da.T @ hp
                if hasBias:
                    db = da.sum(dim=0)
                    dparams[index + 2] += db
                    dparams[index + 3] += db
            dh0[layer], dc0[layer] = dht, dct
            # Torch decomposes multi-layer backward into single-layer calls.
            # Inter-layer dx is materialized in the public dtype before it is
            # consumed as the next layer's dy.
            grad = (
                _tensor_to_public_dtype(dx, self.layer_boundary_dtype)
                if layer > 0 and self.layer_boundary_dtype is not None
                else dx
            )
        dx = grad.transpose(0, 1).contiguous() if batchFirst else grad
        return dx, dh0, dc0, dparams


def aclnn_lstm_backward_golden(
    input,
    hx,
    params,
    dy,
    dh,
    dc,
    i,
    g,
    f,
    o,
    h,
    c,
    tanhc,
    batchSizesOptional,
    hasBias,
    numLayers,
    dropout,
    train,
    bidirectional,
    batchFirst,
    outputMask,
    dxOut,
    dhPrevOut,
    dcPrevOut,
    dparamsOut,
    **kwargs,
):
    """TTK function-form ABI includes output buffers in C header order."""
    dx, dh0, dc0, dparams = AclnnLstmBackwardGolden()(
        input,
        hx,
        params,
        dy,
        dh,
        dc,
        i,
        g,
        f,
        o,
        h,
        c,
        tanhc,
        batchSizesOptional,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
        outputMask,
    )
    return dx, dh0, dc0, *dparams


def prepare_saved_inputs(
    input,
    hx,
    params,
    dy,
    dh,
    dc,
    i,
    g,
    f,
    o,
    h,
    c,
    tanhc,
    batchSizesOptional,
    hasBias,
    numLayers,
    dropout,
    train,
    bidirectional,
    batchFirst,
    outputMask,
    dxOut,
    dhPrevOut,
    dcPrevOut,
    dparamsOut,
    **kwargs,
):
    """Populate only saved-state inputs; keep randomized x/weights/upstreams intact."""
    _check_aclnn_options(batchSizesOptional, numLayers, dropout, bidirectional)
    if not train:
        raise ValueError("Backward input preparation requires train=True")
    result = _aclnn_forward_reference(input, params, hx, hasBias, numLayers, batchFirst)
    with torch.no_grad():
        for name, targets, values in zip(
            ("i", "g", "f", "o", "h", "c", "tanhc"),
            (i, g, f, o, h, c, tanhc),
            result[3:],
        ):
            if len(targets) != len(values):
                raise ValueError(f"{name}: cache list length mismatch")
            for target, value in zip(targets, values):
                if target.shape != value.shape:
                    raise ValueError(f"{name}: cache shape mismatch")
                target.copy_(value.to(device=target.device, dtype=target.dtype))


class _AclnnBackwardCuda:
    def __call__(
        self,
        input,
        hx,
        params,
        dy,
        dh,
        dc,
        i,
        g,
        f,
        o,
        h,
        c,
        tanhc,
        batchSizesOptional,
        hasBias,
        numLayers,
        dropout,
        train,
        bidirectional,
        batchFirst,
        outputMask,
        dxOut=None,
        dhPrevOut=None,
        dcPrevOut=None,
        dparamsOut=None,
        **kwargs,
    ):
        if input.device.type != "cuda":
            raise ValueError("The third-party reference must run on CUDA")
        dx, dh0, dc0, dparams = AclnnLstmBackwardGolden(cpu_fp64=False)(
            input,
            hx,
            params,
            dy,
            dh,
            dc,
            i,
            g,
            f,
            o,
            h,
            c,
            tanhc,
            batchSizesOptional,
            hasBias,
            numLayers,
            dropout,
            train,
            bidirectional,
            batchFirst,
            outputMask,
        )
        return dx, dh0, dc0, *dparams


class AclnnLstmBackwardTestSpec:
    golden = staticmethod(aclnn_lstm_backward_golden)
    third_party = {"torch": _AclnnBackwardCuda}
    customize_inputs = staticmethod(prepare_saved_inputs)
    tolerance = {
        dtype: {"standard": "cross_check", "level": "L2"}
        for dtype in ("float16", "bfloat16", "float32")
    }


def lstm_train(
    input: torch.Tensor,
    hx: List[torch.Tensor],
    params: List[torch.Tensor],
    dy: torch.Tensor,
    dh_n: torch.Tensor,
    dc_n: torch.Tensor,
    has_biases: bool,
    num_layers: int,
    dropout: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
):
    """NPU-side adapter aligned with the archived npu_vf_testkits.lstm_train ABI.

    Returns (y, h_n, c_n, dx, dh0, dc0, *dparams) plus the seven saved-state
    caches extracted from the LSTM autograd node (results 3..9).
    """
    if not train or float(dropout) != 0.0:
        raise ValueError("lstm_train requires train=True and dropout=0")
    leaves = [
        _leaf(input),
        *(_leaf(value) for value in hx),
        *(_leaf(value) for value in params),
    ]
    call = (
        leaves[0],
        leaves[1:3],
        leaves[3:],
        has_biases,
        num_layers,
        dropout,
        train,
        bidirectional,
        batch_first,
    )
    backend = contextlib.nullcontext()
    if input.device.type == "cuda" and hx[0].shape[-1] == 0:
        backend = torch.backends.cudnn.flags(enabled=False)
    with torch.enable_grad(), backend:
        outputs = tuple(torch._VF.lstm(*call))
        grad_fn = outputs[0].grad_fn
        caches = []
        for index in range(3, 10):
            name = f"_saved_result{index}"
            if grad_fn is None or not hasattr(grad_fn, name):
                raise RuntimeError(
                    f"LSTM autograd did not expose required backward cache {name}"
                )
            caches.append(getattr(grad_fn, name).detach())
        gradients = torch.autograd.grad(outputs, leaves, grad_outputs=(dy, dh_n, dc_n))
    return tuple(value.detach() for value in outputs) + gradients + tuple(caches)
