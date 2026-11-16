#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent IndexPut references for Kernel, GEIR, ACLNN and E2E on Ascend 950.

Empty ACL tensors represent omitted axes (NOT empty PyTorch selections).
No CANN/TTK imports, NPU calls, RNG changes, or mutations of input tensors.
Deterministic replacement uses FIRST, confirmed for this campaign. The original
reference is retained in golden.original.py; CPU golden and torch provider
select FIRST independently and never rely on duplicate overwrite behavior.
"""

import json
from pathlib import Path

import numpy as np
import torch

MAX_TENSOR_RANK = 8
FLAT_DIMENSION = -1
EXCLUDE_LAST_ELEMENT = -1
BOOL_PATTERN_PERIOD = 3
INT64_VALUE_PERIOD = 101
INT64_SELF_PERIOD = 97
INT64_HIGH_BIT = 55
FLOAT_SELF_PERIOD = 13
VALUE_PATTERN_PERIOD = 17
FLOAT_SELF_CENTER = 6
VALUE_PATTERN_CENTER = 8
BINARY_FRACTION_SCALE = 0.125
HOTSPOT_PERIOD = 7
HOTSPOT_DENSE_COUNT = 5
RUN_GROUP_COUNT = 7

__spec__ = {
    "aclnnIndexPutImpl": "AclnnIndexPutImplTestSpec",
    "index_put_v2": "IndexPutV2TestSpec",
    "index_put_v2_apt": "IndexPutV2TestSpec",
    "IndexPutV2": "IndexPutV2TestSpec",
    "torch.index_put": "TorchIndexPutTestSpec",
    "torch.Tensor.index_put": "TorchIndexPutTestSpec",
    "torch.Tensor.index_put_": "TorchIndexPutTestSpec",
    "torch._index_put_impl_": "TorchIndexPutTestSpec",
    "torch.ops.aten.index_put": "TorchIndexPutTestSpec",
    "torch.ops.aten.index_put_": "TorchIndexPutTestSpec",
    "torch.ops.aten._index_put_impl_": "TorchIndexPutTestSpec",
}


def _indices(self_ref, indices, *, framework=False):
    if len(indices) > self_ref.ndim:
        raise ValueError("indices list exceeds self rank")
    result, axis = [], 0
    for index in indices:
        if index is None:
            if not framework:
                raise ValueError(
                    "ACLNN requires an empty tensor, not nullptr, for an omitted axis"
                )
            result.append(None)
            axis += 1
            continue
        if index.numel() == 0 and not framework:
            result.append(None)
            axis += 1
            continue
        index = index.to(self_ref.device)
        if framework and index.dtype == torch.uint8:
            index = index.bool()  # op-plugin also treats byte indices as masks.
        if index.dtype == torch.bool:
            if index.ndim == 0:
                raise ValueError(
                    "scalar boolean masks are outside this reference's supported domain"
                )
            if tuple(index.shape) != tuple(self_ref.shape[axis : axis + index.ndim]):
                raise ValueError("boolean mask shape must match consumed self axes")
            result.extend(index.nonzero(as_tuple=True))
            axis += index.ndim
        elif index.dtype in (torch.int32, torch.int64):
            if axis >= self_ref.ndim:
                raise ValueError("too many indexed dimensions")
            index = index.to(torch.int64)
            size = self_ref.shape[axis]
            if bool(((index < -size) | (index >= size)).any()):
                raise IndexError(
                    "out-of-bounds indices are outside the golden domain, including unsafe=True"
                )
            result.append(index.remainder(size) if size else index)
            axis += 1
        else:
            raise TypeError("indices must be int32, int64 or bool")
    if axis > self_ref.ndim:
        raise ValueError("too many indexed dimensions")
    return result


def index_put_reference(
    self_ref, indices, values, accumulate=False, unsafe=False, *, _framework=False
):
    """Return a fresh result; PyTorch supplies index broadcasting and scatter-add.

    Widen integer additions before the final cast, so uint8/int8/int16/int32
    overflow is modulo 2**bits. FP16/BF16 accumulate in FP32. This avoids CPU
    half rounding on every update and matches the ACLNN non-deterministic
    promotion path. Non-deterministic floating reductions need a tolerance.
    """
    if self_ref.dtype != values.dtype:
        raise TypeError("self and values must have the same dtype")
    allowed = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
    if self_ref.dtype not in allowed or self_ref.ndim > MAX_TENSOR_RANK:
        raise ValueError("unsupported ACLNN dtype or rank")
    if self_ref.numel() == 0 or values.numel() == 0:
        return self_ref.clone()
    normalized = _indices(self_ref, indices, framework=_framework)
    active = [index for index in normalized if index is not None]
    if not active:
        return self_ref.clone()
    broadcast = torch.broadcast_tensors(*active)
    if not accumulate and broadcast[0].numel():
        destinations = torch.stack(
            [index.reshape(FLAT_DIMENSION) for index in broadcast], dim=1
        )
        if torch.unique(destinations, dim=0).shape[0] != destinations.shape[0]:
            return _first_torch(self_ref, normalized, values)
    dtype = self_ref.dtype
    if accumulate:
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        elif dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32):
            dtype = torch.int64
    work = self_ref.to(dtype=dtype).clone(memory_format=torch.contiguous_format)
    updates = values.to(device=work.device, dtype=dtype)
    torch.ops.aten.index_put_.default(work, normalized, updates, bool(accumulate))
    return work.to(self_ref.dtype)


def golden(selfRef, indices, values, accumulate=False, unsafe=False, **kwargs):
    return [
        index_put_reference(
            selfRef.cpu(), [i.cpu() for i in indices], values.cpu(), accumulate, unsafe
        )
    ]


class TorchIndexPutReference:
    """Optional third-party provider; computation stays on the supplied device."""

    def __call__(
        self, selfRef, indices, values, accumulate=False, unsafe=False, **kwargs
    ):
        return [index_put_reference(selfRef, indices, values, accumulate, unsafe)]


class AclnnIndexPutImplTestSpec:
    golden = golden
    third_party = {"torch": TorchIndexPutReference}
    tolerance = {
        name: {"standard": "binary_equal"}
        for name in ("bool", "uint8", "int8", "int16", "int32", "int64")
    }


def _as_tensor(array):
    if isinstance(array, torch.Tensor):
        return array
    array = np.asarray(array)
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(array)


def kernel_reference(
    x, value, indexed_sizes, indexed_strides, indices, accumulate=False
):
    """950 IndexPutV2: indexed_sizes contains 0/1 axis flags, not sizes.

    Kernel/GEIR dynamic indices contain only the selected axes. API-level
    dtype promotion is deliberately NOT performed on the device by this spec;
    the input case must describe the actual kernel dtype (int32 for uint8 add).
    """
    x, value = _as_tensor(x), _as_tensor(value)
    mask = _as_tensor(indexed_sizes).reshape(FLAT_DIMENSION).tolist()
    if len(mask) > x.ndim or any(v not in (0, 1) for v in mask):
        raise ValueError(
            "indexed_sizes must be a 0/1 axis mask, at most self.rank long"
        )
    # arch35 reads indexed_sizes and derives offsets from shapes/view strides.
    # indexed_strides is compatibility metadata: ACLNN sends the same mask,
    # while op-plugin aclops may send its shorter boolean-expansion mask.
    if sum(mask) != len(indices):
        raise ValueError("dynamic indices count must equal the number of indexed axes")
    if not any(mask):
        return x.clone()
    source = iter(indices)
    optional = [_as_tensor(next(source)) if flag else None for flag in mask]
    return index_put_reference(x, optional, value, accumulate, _framework=True)


def kernel_golden(
    x, value, indexed_sizes, indexed_strides, indices, *, accumulate=False, **kwargs
):
    result = kernel_reference(
        x, value, indexed_sizes, indexed_strides, indices, accumulate
    ).cpu()
    if result.dtype == torch.bfloat16:
        return [result.float().numpy().astype(np.asarray(x).dtype)]
    return [result.numpy()]


class KernelTorchReference:
    def __call__(
        self,
        x,
        value,
        indexed_sizes,
        indexed_strides,
        indices,
        accumulate=False,
        **kwargs,
    ):
        return [
            kernel_reference(
                x, value, indexed_sizes, indexed_strides, indices, accumulate
            )
        ]


def e2e_golden(self, indices, values, accumulate=False, unsafe=False, **kwargs):
    return [
        index_put_reference(
            self.cpu(),
            [i.cpu() if i is not None else None for i in indices],
            values.cpu(),
            accumulate,
            unsafe,
            _framework=True,
        )
    ]


class FrameworkTorchReference:
    # Framework schemas call the first tensor "self"; collect that pool entry
    # through *args to avoid colliding with Python's instance parameter.
    def __call__(
        self, *args, indices, values, accumulate=False, unsafe=False, **kwargs
    ):
        if len(args) != 1:
            raise ValueError("expected one framework self tensor")
        return [
            index_put_reference(
                args[0], indices, values, accumulate, unsafe, _framework=True
            )
        ]


class IndexPutV2TestSpec:
    golden = kernel_golden
    third_party = {"torch": KernelTorchReference}
    tolerance = AclnnIndexPutImplTestSpec.tolerance


class TorchIndexPutTestSpec:
    golden = e2e_golden
    third_party = {"torch": FrameworkTorchReference}
    tolerance = AclnnIndexPutImplTestSpec.tolerance


# Campaign additions: FIRST is an explicit semantic choice, not PyTorch's undefined duplicate winner.


def _cpu_numpy(tensor):
    tensor = tensor.detach().cpu()
    return tensor.float().numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()


def _first_numpy(self_ref, indices, values, framework=False):
    x = self_ref.cpu()
    normalized = _indices(
        x, [i.cpu() if i is not None else None for i in indices], framework=framework
    )
    active = [i for i in normalized if i is not None]
    if not active or x.numel() == 0 or values.numel() == 0:
        return x.clone()
    selector = tuple(slice(None) if i is None else i.numpy() for i in normalized)
    addresses = np.arange(x.numel(), dtype=np.int64).reshape(tuple(x.shape))[selector]
    updates = np.broadcast_to(_cpu_numpy(values), addresses.shape).reshape(
        FLAT_DIMENSION
    )
    flat = _cpu_numpy(x).copy().reshape(FLAT_DIMENSION)
    # NumPy return_index guarantees first occurrence for every destination.
    targets, first = np.unique(addresses.reshape(FLAT_DIMENSION), return_index=True)
    flat[targets] = updates[first]
    return torch.from_numpy(flat.reshape(tuple(x.shape))).to(x.dtype)


def _first_torch(self_ref, normalized, values):
    # A separate torch implementation chooses the first update by a stable sort of destination addresses.
    cpu_indices = [i.cpu() if i is not None else None for i in normalized]
    addresses = torch.ops.aten.index.Tensor(
        torch.arange(self_ref.numel()).reshape(self_ref.shape), cpu_indices
    )
    order = torch.argsort(addresses.reshape(FLAT_DIMENSION), stable=True)
    sorted_addresses = addresses.reshape(FLAT_DIMENSION)[order]
    keep = torch.ones_like(sorted_addresses, dtype=torch.bool)
    keep[1:] = sorted_addresses[1:] != sorted_addresses[:EXCLUDE_LAST_ELEMENT]
    first = order[keep].to(values.device)
    targets = sorted_addresses[keep].to(self_ref.device)
    updates = values.expand(addresses.shape).reshape(FLAT_DIMENSION)[first]
    work = self_ref.clone(memory_format=torch.contiguous_format)
    torch.ops.aten.index_put_.default(
        work.reshape(FLAT_DIMENSION), [targets], updates, False
    )
    return work


def deterministic_golden(
    selfRef, indices, values, accumulate=False, unsafe=False, **kwargs
):
    if accumulate:
        return golden(selfRef, indices, values, accumulate, unsafe, **kwargs)
    return [_first_numpy(selfRef, indices, values)]


def deterministic_kernel_golden(
    x, value, indexed_sizes, indexed_strides, indices, *, accumulate=False, **kwargs
):
    if accumulate:
        return kernel_golden(
            x,
            value,
            indexed_sizes,
            indexed_strides,
            indices,
            accumulate=accumulate,
            **kwargs,
        )
    mask = _as_tensor(indexed_sizes).reshape(FLAT_DIMENSION).tolist()
    source = iter(indices)
    optional = [_as_tensor(next(source)) if flag else None for flag in mask]
    result = _first_numpy(_as_tensor(x), optional, _as_tensor(value), framework=True)
    return [_cpu_numpy(result).astype(np.asarray(x).dtype)]


def deterministic_e2e_golden(
    self, indices, values, accumulate=False, unsafe=False, **kwargs
):
    if accumulate:
        return e2e_golden(self, indices, values, accumulate, unsafe, **kwargs)
    return [_first_numpy(self, indices, values, framework=True)]


_MANIFEST = Path(__file__).parent / "manifest.json"
_CASES = (
    {c["name"]: c for c in json.loads(_MANIFEST.read_text())}
    if _MANIFEST.exists()
    else {}
)
_EDGE_MANIFEST = Path(__file__).parent / "edge_manifest.json"
if _EDGE_MANIFEST.exists():
    _CASES.update({c["name"]: c for c in json.loads(_EDGE_MANIFEST.read_text())})


_V5_MANIFEST = Path(__file__).parent / "v5_manifest.json"
if _V5_MANIFEST.exists():
    _CASES.update({c["name"]: c for c in json.loads(_V5_MANIFEST.read_text())})

_REVIEW_MANIFEST = Path(__file__).parent / "review_manifest.json"
if _REVIEW_MANIFEST.exists():
    _CASES.update({c["name"]: c for c in json.loads(_REVIEW_MANIFEST.read_text())})


def _campaign_inputs(name, framework=False):
    case = dict(_CASES[name])
    if framework and not case.get("preserve_axes", False):
        axes = case["axes"]
        shape = case["shape"]
        case["shape"] = [shape[d] for d in axes] + [
            shape[d] for d in range(len(shape)) if d not in axes
        ]
        case["axes"] = list(range(len(axes)))
        case["value_shape"] = list(case["b"]) + case["shape"][len(axes) :]
    shape, axes, b = tuple(case["shape"]), case["axes"], tuple(case["b"])
    dtype = getattr(torch, case["dtype"])
    index_dtype = getattr(torch, case["index_dtype"])
    m = int(np.prod(b))

    def data(dims, self_data=False):
        t = torch.arange(int(np.prod(dims)), dtype=torch.int64).reshape(dims)
        if dtype == torch.bool:
            return t % BOOL_PATTERN_PERIOD == 1
        if dtype == torch.int64:
            return (
                (t % INT64_VALUE_PERIOD + (1 << INT64_HIGH_BIT))
                if not self_data
                else (t % INT64_SELF_PERIOD - (1 << INT64_HIGH_BIT))
            )
        if dtype in (torch.float16, torch.bfloat16, torch.float32):
            return (
                (
                    t % (FLOAT_SELF_PERIOD if self_data else VALUE_PATTERN_PERIOD)
                    - (FLOAT_SELF_CENTER if self_data else VALUE_PATTERN_CENTER)
                ).float()
                * BINARY_FRACTION_SCALE
            ).to(dtype)
        return (
            (t % VALUE_PATTERN_PERIOD)
            - (0 if dtype == torch.uint8 else VALUE_PATTERN_CENTER)
        ).to(dtype)

    p = torch.arange(m, dtype=torch.int64)
    indices = []
    for j, axis in enumerate(axes):
        size = shape[axis]
        pattern = case["pattern"]
        if pattern == "same":
            v = torch.full_like(p, size // 2)
        elif pattern == "negative":
            v = (p // 2 + j) % size
            v = torch.where(p % 2 == 0, v, v - size)
        elif pattern == "hotspot":
            v = torch.where(
                p % HOTSPOT_PERIOD < HOTSPOT_DENSE_COUNT,
                torch.full_like(p, size // 2),
                (p + j) % size,
            )
        elif pattern == "alternating":
            v = (p % 2 + j) % size
        elif pattern == "runs":
            v = ((p // max(1, m // RUN_GROUP_COUNT)) + j) % size
        elif pattern == "reverse":
            v = (size - 1 - p - j) % size
        else:
            v = (p + j) % size
        indices.append(v.to(index_dtype).reshape(b))
    return case, data(shape, True), indices, data(tuple(case["value_shape"]))


def customize_kernel(x, value, indexed_sizes, indexed_strides, indices, **kwargs):
    case, new_x, new_indices, new_value = _campaign_inputs(kwargs["testcase_name"])

    def convert(t, original):
        return _cpu_numpy(t).astype(np.asarray(original).dtype)

    return (
        convert(new_x, x),
        convert(new_value, value),
        indexed_sizes,
        indexed_strides,
        [convert(t, old) for t, old in zip(new_indices, indices)],
    )


def customize_aclnn(selfRef, indices, values, accumulate=False, unsafe=False, **kwargs):
    case, x, active, v = _campaign_inputs(kwargs["testcase_name"])
    source = iter(active)
    normalized = [
        next(source) if d in case["axes"] else old for d, old in enumerate(indices)
    ]
    selfRef.copy_(x)
    values.copy_(v)
    for dst, src in zip(indices, normalized):
        if dst is not None:
            dst.copy_(src)
    return (selfRef, indices, values)


def customize_e2e(self, indices, values, accumulate=False, unsafe=False, **kwargs):
    case, x, active, v = _campaign_inputs(kwargs["testcase_name"], framework=True)
    self.copy_(x)
    values.copy_(v)
    # TTK supports in-place data changes only, not TensorList structure changes.
    if case["axes"] != list(range(len(indices))):
        raise ValueError(
            "Use run_v5_e2e.py for optional index entries; TTK cannot encode nested None"
        )
    for dst, src in zip(indices, active):
        dst.copy_(src)


AclnnIndexPutImplTestSpec.golden = deterministic_golden
AclnnIndexPutImplTestSpec.customize_inputs = customize_aclnn
IndexPutV2TestSpec.golden = deterministic_kernel_golden
IndexPutV2TestSpec.customize_inputs = customize_kernel
TorchIndexPutTestSpec.golden = deterministic_e2e_golden
TorchIndexPutTestSpec.customize_inputs = customize_e2e
