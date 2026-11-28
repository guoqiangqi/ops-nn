# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在 910B2 上直接测试 aclnn MSDA 前反向。MSDA_TEST_LIBRARY 可指定待测的 op_api 库。"""

import ctypes as ct
import itertools
import os
from contextlib import ExitStack

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

PTR, I64, U64 = ct.c_void_p, ct.c_int64, ct.c_uint64
FP16, BF16, FP32 = torch.float16, torch.bfloat16, torch.float32
ACL_TYPE = {FP32: 0, FP16: 1, BF16: 27, torch.int32: 3, torch.int64: 9}
FWD = "aclnnMultiScaleDeformableAttnFunction"
BWD = "aclnnMultiScaleDeformableAttentionGrad"


class Aclnn:
    """管理描述符和两段式调用，等待异步计算完成后才释放工作区。"""

    def __init__(self):
        self.base = ct.CDLL("libnnopbase.so")
        self.base.aclCreateTensor.restype = PTR
        self.base.aclCreateTensor.argtypes = [
            ct.POINTER(I64),
            U64,
            ct.c_int,
            ct.POINTER(I64),
            I64,
            ct.c_int,
            ct.POINTER(I64),
            U64,
            PTR,
        ]
        self.base.aclDestroyTensor.argtypes = [PTR]
        self.ops = ct.CDLL(os.environ.get("MSDA_TEST_LIBRARY", "libopapi_nn.so"))
        for name, count in ((FWD, 6), (BWD, 9)):
            getattr(self.ops, name + "GetWorkspaceSize").argtypes = [PTR] * count + [ct.POINTER(U64), ct.POINTER(PTR)]
            getattr(self.ops, name).argtypes = [PTR, U64, PTR, PTR]

    def descriptor(self, x):
        dims = (I64 * x.ndim)(*x.shape)
        strides = (I64 * x.ndim)(*x.stride())
        storage = x.untyped_storage()
        size = storage.nbytes() // x.element_size()
        storage_shape = tuple(x.shape) if x.is_contiguous() and x.numel() == size else (size,)
        raw = (I64 * len(storage_shape))(*storage_shape)
        desc = self.base.aclCreateTensor(
            dims, x.ndim, ACL_TYPE[x.dtype], strides, x.storage_offset(), 2, raw, len(storage_shape), storage.data_ptr()
        )
        assert desc
        return desc

    def call(self, name, tensors, *, prepare_only=False):
        with ExitStack() as stack:
            args = []
            for tensor in tensors:
                desc = self.descriptor(tensor)
                stack.callback(self.base.aclDestroyTensor, desc)
                args.append(desc)
            size, executor = U64(), PTR()
            status = getattr(self.ops, name + "GetWorkspaceSize")(*args, ct.byref(size), ct.byref(executor))
            if prepare_only:
                assert status != 0, "非法描述符应在申请工作区阶段被拒绝"
                return
            assert status == 0, (name, status)
            workspace = torch.empty(size.value, device=tensors[0].device, dtype=torch.uint8)
            status = getattr(self.ops, name)(
                workspace.data_ptr(), size.value, executor, torch.npu.current_stream().npu_stream
            )
            assert status == 0, (name, status)
            torch.npu.current_stream().synchronize()


@pytest.fixture(scope="module")
def acl():
    if not torch.npu.is_available():
        pytest.skip("需要昇腾设备")
    torch.npu.set_device(int(os.environ.get("MSDA_TEST_DEVICE", "0")))
    if torch.npu.get_device_name() != "Ascend910B2":
        pytest.skip("需要 Ascend910B2")
    return Aclnn()


def make_inputs(
    shapes, batch, queries, dtype, coord_dtype=FP32, heads=8, channels=32, points=4, pattern="随机", seed=237
):
    gen = torch.Generator().manual_seed(seed)

    def sample(shape, dt):
        return torch.randn(shape, generator=gen).to(dt)

    sizes = [h * w for h, w in shapes]
    v = sample((batch, sum(sizes), heads, channels), dtype)
    xy = (torch.rand(batch, queries, heads, len(shapes), points, 2, generator=gen) * 1.5 - 0.25).to(coord_dtype)
    w = sample(xy.shape[:-1], coord_dtype)
    g = sample((batch, queries, heads * channels), dtype)
    if pattern == "碰撞":
        xy[:] = torch.tensor([0.4375, 0.625])
    elif pattern == "越界":
        xy.fill_(8)
    elif pattern == "边界":
        # 精确的半像素边界、四种图像角落、边界两侧的可表示坐标。
        for level, (h, width) in enumerate(shapes):
            for k, (u, z) in enumerate(
                (
                    (-0.5, -0.5),
                    (0.0, 0.0),
                    (0.5, 0.5),
                    (width - 0.5, h - 0.5),
                    (width + 0.5, h + 0.5),
                    (-0.49, 0.51),
                    (width + 0.49, h + 0.49),
                )
            ):
                xy[:, k::7, :, level] = torch.tensor([u / width, z / h], dtype=coord_dtype)
    elif pattern == "常量":
        v.fill_(32)
        xy.clamp_(0.3, 0.7)
    elif pattern == "近常量":
        v = (v.float() * 0.125 + 32).to(dtype)
    return (
        v,
        torch.tensor(shapes, dtype=torch.int32).reshape(-1, 2),
        torch.tensor([0, *itertools.accumulate(sizes[:-1])] if sizes else [], dtype=torch.int32),
        xy,
        w,
        g,
    )


def reference(inputs):
    """CPU FP64 双线性插值，几何索引遵循算子 FP32 坐标及零填充约定。"""
    value, spatial, starts, locations, weights, dy = inputs
    v, xy, w = [t.double().requires_grad_() for t in (value, locations, weights)]
    b, q, heads = xy.shape[:3]
    bi = torch.arange(b).view(b, 1, 1, 1)
    hi = torch.arange(heads).view(1, 1, heads, 1)
    y = v.new_zeros(b, q, heads, v.shape[-1])
    # 给近零、强消去的结果计算逐元素舍入误差尺度。包括 FP32 定位的一个 ULP。
    out_scale = torch.zeros_like(y)
    loc_scale = torch.zeros_like(xy)
    weight_scale = torch.zeros_like(w)
    abs_dy = dy.double().reshape_as(y).abs().unsqueeze(-2)
    for lev, (height, width) in enumerate(spatial.tolist()):
        scale = torch.tensor([width, height])
        # 单精度确定采样单元，局部插值和自动求导使用双精度。
        src = xy[:, :, :, lev]
        pos = (src.detach().float() * scale - 0.5).double() + (src - src.detach()) * scale
        ix, iy = pos.detach().floor().long().unbind(-1)
        fx, fy = (pos - pos.detach().floor()).unbind(-1)
        active = (pos[..., 0] > -1) & (pos[..., 0] < width) & (pos[..., 1] > -1) & (pos[..., 1] < height)
        for dx, dy0 in itertools.product((0, 1), repeat=2):
            col, row = ix + dx, iy + dy0
            valid = active & (col >= 0) & (col < width) & (row >= 0) & (row < height)
            index = starts[lev] + row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
            alpha = (fx if dx else 1 - fx) * (fy if dy0 else 1 - fy) * w[:, :, :, lev] * valid
            pixel = v[bi, index, hi]
            y = y + (pixel * alpha[..., None]).sum(-2)
            with torch.no_grad():
                wx, wy = (fx if dx else 1 - fx), (fy if dy0 else 1 - fy)
                abs_pixel = pixel.abs() * valid[..., None]
                term = (abs_dy * abs_pixel).sum(-1)
                abs_weight = w[:, :, :, lev].abs()
                coefficient_scale = 32 * wx * wy + width * wy + height * wx
                out_scale += (abs_pixel * (coefficient_scale * abs_weight)[..., None]).sum(-2)
                weight_scale[:, :, :, lev] += term * coefficient_scale
                loc_scale[:, :, :, lev, :, 0] += term * abs_weight * width * (32 * wy + height)
                loc_scale[:, :, :, lev, :, 1] += term * abs_weight * height * (32 * wx + width)
    y = y.flatten(-2)
    values = (y.detach(), *torch.autograd.grad(y, (v, xy, w), dy.double()))
    return tuple(zip(values, (out_scale.flatten(-2), 0.0, loc_scale, weight_scale)))


def device_view(tensor, sliced):
    if not sliced:
        return tensor.to("npu")
    # 偏移一个元素，末维步长为二，前后和逻辑元素之间都有哨兵。
    slots = torch.full((2 * tensor.numel() + 2,), 73, dtype=tensor.dtype, device="npu")
    view = slots[1:-1:2].view(tensor.shape)
    view.copy_(tensor)
    return view


def device_run(acl, data, sliced=False):
    value, spatial, starts, xy, weights, dy = [device_view(t, sliced) for t in data]
    inputs = [value, spatial, starts, xy, weights]
    buffers, outputs = [], []
    for t in (dy, value, xy, weights):
        # 用有限非零哨兵发现漏写和重复加到旧输出的问题。
        raw = torch.full((2 * t.numel() + 2 if sliced else t.numel() + 2,), 73, device=t.device, dtype=t.dtype)
        out = raw[1 : -1 : 2 if sliced else 1].view(t.shape)
        buffers.append(raw)
        outputs.append(out)
    acl.call(FWD, [*inputs, outputs[0]])
    acl.call(BWD, [*inputs, dy, *outputs[1:]])
    for idx, raw in enumerate(buffers):
        buf = raw.cpu()
        assert buf[0].item() == 73 and buf[-1].item() == 73, (idx, outputs[idx].shape)
        if sliced:
            assert (buf[::2] == 73).all()
    if sliced:
        for original, tensor in zip(data, [*inputs, dy]):
            torch.testing.assert_close(tensor.cpu(), original, rtol=0, atol=0)
            backing = tensor.as_strided((2 * tensor.numel() + 2,), (1,), 0).cpu()
            assert (backing[::2] == 73).all() and backing[-1] == 73
    return [o.cpu() for o in outputs]


def check_outputs(outputs, refs):
    for actual, (ref, rounding_scale) in zip(outputs, refs, strict=True):
        expected = ref.to(actual.dtype).double()
        actual64 = actual.double()
        rtol, atol, norm_limit = {FP32: (8e-5, 5e-5, 2e-5), FP16: (0.002, 2e-4, 2e-4), BF16: (0.009, 1e-3, 8e-4)}[
            actual.dtype
        ]
        tolerance = atol + rtol * expected.abs() + torch.finfo(FP32).eps * rounding_scale
        assert torch.isfinite(actual64).all()
        assert ((actual64 - expected).abs() <= tolerance).all(), (
            str(actual.dtype),
            float(((actual64 - expected).abs() - tolerance).max()),
        )
        if expected.numel() and expected.abs().max() > 1e-10:
            error = (actual64 - expected).norm() / expected.norm().clamp_min(1e-12)
            assert error < norm_limit, (str(actual.dtype), float(error))


@pytest.mark.parametrize("dtype", [FP16, BF16])
@pytest.mark.parametrize("pattern", ["随机", "碰撞", "越界", "边界", "常量", "近常量"])
def test_sparse(acl, dtype, pattern):
    inputs = make_inputs([(16, 24), (8, 12), (4, 6)], 4, 501, dtype, pattern=pattern)
    result = device_run(acl, inputs)
    check_outputs(result, reference(inputs))
    if pattern == "常量":
        assert torch.count_nonzero(result[2]) == 0
    if pattern == "越界":
        assert all(torch.count_nonzero(t) == 0 for t in result)


@pytest.mark.parametrize("dtype", [FP16, BF16, FP32])
@pytest.mark.parametrize(
    "shapes,b,q,h,c,p",
    [
        ([(3, 5)], 2, 31, 2, 3, 3),
        ([(7, 9), (2, 3)], 2, 33, 4, 8, 2),
        ([(13, 17)], 4, 499, 8, 32, 4),
        ([(13, 17)], 4, 500, 8, 32, 4),
        ([(13, 17)], 4, 1001, 8, 32, 4),
        ([(8, 8), (5, 3), (1, 7)], 4, 1001, 8, 32, 4),
        ([(2, 2048), (1, 3), (3, 1)], 4, 501, 8, 32, 4),
        ([(2, 2049), (1, 3), (3, 1)], 4, 501, 8, 32, 4),
    ],
)
def test_shapes(acl, dtype, shapes, b, q, h, c, p):
    data = make_inputs(shapes, b, q, dtype, heads=h, channels=c, points=p)
    check_outputs(device_run(acl, data), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
def test_strides_and_low_precision_coordinates(acl, dtype):
    data = make_inputs([(12, 15), (7, 5), (3, 2)], 4, 501, dtype, dtype)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


@pytest.mark.parametrize(
    "value_type,coord_type,weight_type", [(FP16, BF16, FP32), (BF16, FP32, FP16), (FP32, FP16, BF16)]
)
def test_mixed_input_types(acl, value_type, coord_type, weight_type):
    data = list(make_inputs([(19, 29), (7, 11), (3, 5)], 4, 501, value_type, coord_type))
    data[4] = data[4].to(weight_type)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


def test_invalid_descriptor(acl):
    data = make_inputs([(4, 5)], 1, 48, FP16, heads=2, channels=8)
    v, s, st, xy, w, g = [t.to("npu") for t in data]
    out = torch.empty_like(v)
    acl.call(BWD, [v, s, st, xy, w, g[:, :, :-1], out, torch.empty_like(xy), torch.empty_like(w)], prepare_only=True)
    acl.call(BWD, [v, s, st, xy, w, g, out, torch.empty_like(xy[..., 0]), torch.empty_like(w)], prepare_only=True)


@pytest.mark.parametrize("dtype", [FP16, BF16])
@pytest.mark.parametrize(
    "shapes,batch,queries,heads,channels,points,strided",
    [
        ([(4, 5)], 0, 17, 8, 32, 4, False),
        ([(4, 5)], 2, 0, 8, 32, 4, False),
        ([(4, 5)], 2, 17, 0, 32, 4, True),
        ([(4, 5)], 2, 17, 8, 0, 4, True),
        ([(4, 5)], 2, 17, 8, 32, 0, True),
        ([(0, 5)], 2, 17, 8, 32, 4, True),
        ([], 2, 17, 8, 32, 4, True),
    ],
)
def test_empty(acl, dtype, shapes, batch, queries, heads, channels, points, strided):
    data = make_inputs(shapes, batch, queries, dtype, heads=heads, channels=channels, points=points)
    outputs = device_run(acl, data, sliced=strided)
    for actual, t in zip(outputs, (data[5], data[0], data[3], data[4])):
        assert actual.shape == t.shape and torch.count_nonzero(actual) == 0


@pytest.mark.parametrize("seed", [13, 71, 139, 367])
def test_random_shapes_and_int64_metadata(acl, seed):
    import random

    rng = random.Random(seed)
    levels = rng.choice([1, 2, 3])
    data = list(
        make_inputs(
            [(rng.randint(1, 19), rng.randint(1, 23)) for _ in range(levels)],
            rng.choice([3, 5]),
            rng.choice([401, 503, 1001]),
            rng.choice([FP16, BF16]),
            seed=seed,
        )
    )
    data[1], data[2] = data[1].long(), data[2].long()
    check_outputs(device_run(acl, data), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
def test_deterministic(acl, dtype):
    rt = ct.CDLL("libascendcl.so")
    option = 0  # aclSysParamOpt::ACL_OPT_DETERMINISTIC
    previous = ct.c_int64()
    assert rt.aclrtCtxGetSysParamOpt(option, ct.byref(previous)) in (0, 107021)
    previous_global = ct.c_int64()
    assert rt.aclrtGetSysParamOpt(option, ct.byref(previous_global)) in (0, 107021)
    old_torch = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert rt.aclrtSetSysParamOpt(option, ct.c_int64(1)) == 0
        assert rt.aclrtCtxSetSysParamOpt(option, ct.c_int64(1)) == 0
        data = make_inputs([(12, 16), (7, 7), (3, 3)], 4, 501, dtype, pattern="碰撞")
        expected = device_run(acl, data)
        check_outputs(expected, reference(data))
        for _ in range(2):
            assert all(torch.equal(x, y) for x, y in zip(expected, device_run(acl, data)))
    finally:
        torch.use_deterministic_algorithms(old_torch, warn_only=old_warn)
        assert rt.aclrtSetSysParamOpt(option, previous_global) == 0
        assert rt.aclrtCtxSetSysParamOpt(option, previous) == 0


def test_concurrent_streams(acl):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    device = torch.npu.current_device()
    cases = [make_inputs([(11, 16), (5, 8), (3, 4)], 4, 501, dt, seed=seed) for dt, seed in ((FP16, 316), (BF16, 417))]
    refs = [reference(data) for data in cases]
    barrier = Barrier(2, timeout=30)

    def run(index):
        torch.npu.set_device(device)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            barrier.wait()
            for _ in range(3):
                check_outputs(device_run(acl, cases[index]), refs[index])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))


def test_finite_difference(acl):
    # 梯度来自低精度特征的实际快速路径，中心差分来自独立的 CPU FP64 grid_sample。
    import torch.nn.functional as F

    shapes = [(6, 8), (4, 4), (2, 2)]
    data = list(make_inputs(shapes, 4, 501, FP16))
    data[3].fill_(0.328125)
    grads = device_run(acl, data)[1:]
    v, _, _, xy, w, dy = [t.double() for t in data]
    b, q, h, _levels, p, _ = xy.shape
    c = v.shape[-1]

    def loss(v0, xy0, w0):
        result = 0.0
        offset = 0
        for i, (height, width) in enumerate(shapes):
            image = v0[:, offset : offset + width * height].permute(0, 2, 3, 1).reshape(b * h, c, height, width)
            grid = xy0[:, :, :, i].transpose(1, 2).reshape(b * h, q, p, 2) * 2 - 1
            samp = F.grid_sample(image, grid, align_corners=False, padding_mode="zeros")
            samp = samp.view(b, h, c, q, p).permute(0, 3, 1, 4, 2)
            result = result + (samp * w0[:, :, :, i, :, None]).sum(-2)
            offset += width * height
        return (result.flatten(-2) * dy).sum()

    args = [v, xy, w]
    gen = torch.Generator().manual_seed(97)
    for i, actual in enumerate(grads):
        direction = torch.randn(args[i].shape, dtype=torch.float64, generator=gen)
        delta = 2**-17
        plus, minus = list(args), list(args)
        plus[i] = args[i] + delta * direction
        minus[i] = args[i] - delta * direction
        expected = (loss(*plus) - loss(*minus)) / (2 * delta)
        measured = (direction * actual.double()).sum()
        # FP16 特征梯度的存储舍入按实际方向上的最大半 ULP 累计。
        rounded = actual.abs()
        half_ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))) - rounded).double() * 0.5
        budget = (direction.abs() * half_ulp).sum() + 2e-5 * expected.abs() + 2e-5
        assert (measured - expected).abs() <= budget, (measured, expected, budget)
