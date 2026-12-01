# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在 910B 与 910_93 上直接测试 aclnn MSDA 前反向。MSDA_TEST_LIBRARY 可指定待测的 op_api 库。"""

import ctypes as ct
import itertools
import os
import re
import subprocess
import sys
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
            getattr(self.ops, name + "GetWorkspaceSize").argtypes = [PTR] * count + [
                ct.POINTER(U64),
                ct.POINTER(PTR),
            ]
            getattr(self.ops, name).argtypes = [PTR, U64, PTR, PTR]

    def descriptor(self, x):
        dims = (I64 * x.ndim)(*x.shape)
        strides = (I64 * x.ndim)(*x.stride())
        storage = x.untyped_storage()
        size = storage.nbytes() // x.element_size()
        storage_shape = (
            tuple(x.shape) if x.is_contiguous() and x.numel() == size else (size,)
        )
        raw = (I64 * len(storage_shape))(*storage_shape)
        desc = self.base.aclCreateTensor(
            dims,
            x.ndim,
            ACL_TYPE[x.dtype],
            strides,
            x.storage_offset(),
            2,
            raw,
            len(storage_shape),
            storage.data_ptr(),
        )
        assert desc
        return desc

    def call(
        self,
        name,
        tensors,
        *,
        prepare_only=False,
        expect_device_error=False,
        null_output=None,
    ):
        with ExitStack() as stack:
            args = []
            for tensor in tensors:
                desc = self.descriptor(tensor)
                stack.callback(self.base.aclDestroyTensor, desc)
                args.append(desc)
            size, executor = U64(), PTR()
            status = getattr(self.ops, name + "GetWorkspaceSize")(
                *args,
                None if null_output == "workspaceSize" else ct.byref(size),
                None if null_output == "executor" else ct.byref(executor),
            )
            if prepare_only:
                assert status != 0, "非法参数应在申请工作区阶段被拒绝"
                return status
            assert status == 0, (name, status)
            workspace = torch.empty(
                size.value, device=tensors[0].device, dtype=torch.uint8
            )
            status = getattr(self.ops, name)(
                workspace.data_ptr(),
                size.value,
                executor,
                torch.npu.current_stream().npu_stream,
            )
            assert status == 0, (name, status)
            if expect_device_error:
                with pytest.raises(
                    RuntimeError,
                    match=r"(?i)5070[0-9]+|vector core exception|aicore exception",
                ):
                    torch.npu.current_stream().synchronize()
            else:
                torch.npu.current_stream().synchronize()


@pytest.fixture(scope="module")
def acl():
    if not torch.npu.is_available():
        pytest.skip("需要昇腾设备")
    torch.npu.set_device(int(os.environ.get("MSDA_TEST_DEVICE", "0")))
    # 使用运行时的 SoC 全名；旧 910 的 Ascend910B 没有数字后缀。
    runtime = ct.CDLL("libascendcl.so")
    runtime.aclrtGetSocName.restype = ct.c_char_p
    soc = runtime.aclrtGetSocName() or b""
    if not re.fullmatch(rb"Ascend910(?:B[0-9][A-Za-z0-9-]*|_93[0-9]+)", soc):
        pytest.skip(f"需要 Ascend910B 或 Ascend910_93 系列设备，当前 SoC 为 {soc!r}")
    return Aclnn()


def make_inputs(
    shapes,
    batch,
    queries,
    dtype,
    coord_dtype=FP32,
    heads=8,
    channels=32,
    points=4,
    pattern="随机",
    seed=237,
):
    gen = torch.Generator().manual_seed(seed)

    def sample(shape, dt):
        return torch.randn(shape, generator=gen).to(dt)

    sizes = [h * w for h, w in shapes]
    v = sample((batch, sum(sizes), heads, channels), dtype)
    xy = (
        torch.rand(batch, queries, heads, len(shapes), points, 2, generator=gen) * 1.5
        - 0.25
    ).to(coord_dtype)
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
                xy[:, k::7, :, level] = torch.tensor(
                    [u / width, z / h], dtype=coord_dtype
                )
    elif pattern == "常量":
        v.fill_(32)
        xy.clamp_(0.3, 0.7)
    elif pattern == "近常量":
        v = (v.float() * 0.125 + 32).to(dtype)
    return (
        v,
        torch.tensor(shapes, dtype=torch.int32).reshape(-1, 2),
        torch.tensor(
            [0, *itertools.accumulate(sizes[:-1])] if sizes else [], dtype=torch.int32
        ),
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
        pos = (src.detach().float() * scale - 0.5).double() + (
            src - src.detach()
        ) * scale
        ix, iy = pos.detach().floor().long().unbind(-1)
        fx, fy = (pos - pos.detach().floor()).unbind(-1)
        active = (
            (pos[..., 0] > -1)
            & (pos[..., 0] < width)
            & (pos[..., 1] > -1)
            & (pos[..., 1] < height)
        )
        for dx, dy0 in itertools.product((0, 1), repeat=2):
            col, row = ix + dx, iy + dy0
            valid = active & (col >= 0) & (col < width) & (row >= 0) & (row < height)
            index = (
                starts[lev] + row.clamp(0, height - 1) * width + col.clamp(0, width - 1)
            )
            alpha = (
                (fx if dx else 1 - fx)
                * (fy if dy0 else 1 - fy)
                * w[:, :, :, lev]
                * valid
            )
            pixel = v[bi, index, hi]
            y = y + (pixel * alpha[..., None]).sum(-2)
            with torch.no_grad():
                wx, wy = (fx if dx else 1 - fx), (fy if dy0 else 1 - fy)
                abs_pixel = pixel.abs() * valid[..., None]
                term = (abs_dy * abs_pixel).sum(-1)
                abs_weight = w[:, :, :, lev].abs()
                coefficient_scale = 32 * wx * wy + width * wy + height * wx
                out_scale += (
                    abs_pixel * (coefficient_scale * abs_weight)[..., None]
                ).sum(-2)
                weight_scale[:, :, :, lev] += term * coefficient_scale
                loc_scale[:, :, :, lev, :, 0] += (
                    term * abs_weight * width * (32 * wy + height)
                )
                loc_scale[:, :, :, lev, :, 1] += (
                    term * abs_weight * height * (32 * wx + width)
                )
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
    for t, dtype in (
        (dy, value.dtype),
        (value, value.dtype),
        (xy, xy.dtype),
        (weights, weights.dtype),
    ):
        # 用有限非零哨兵发现漏写和重复加到旧输出的问题。
        raw = torch.full(
            (2 * t.numel() + 2 if sliced else t.numel() + 2,),
            73,
            device=t.device,
            dtype=dtype,
        )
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
        rtol, atol, norm_limit = {
            FP32: (8e-5, 5e-5, 2e-5),
            FP16: (0.002, 2e-4, 2e-4),
            BF16: (0.009, 1e-3, 8e-4),
        }[actual.dtype]
        tolerance = (
            atol + rtol * expected.abs() + torch.finfo(FP32).eps * rounding_scale
        )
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
        ([(20, 24), (5, 8)], 4, 501, 8, 32, 4),
        ([(20, 24), (5, 8), (3, 4), (1, 2)], 4, 501, 8, 32, 4),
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
@pytest.mark.parametrize("queries", [499999, 500000, 500001, 600000])
def test_forward_query_limit(acl, dtype, queries):
    # 多头 8 通道不走缓存或紧凑核，可覆盖旧前向与通用分块的路由边界。
    period = 8
    data = make_inputs(
        [(3, 5), (2, 3), (1, 2)], 1, period, dtype, dtype, heads=8, channels=8, points=4
    )
    value, spatial, starts, locations, weights = [t.npu() for t in data[:5]]
    repeats = (queries + period - 1) // period
    locations = locations.repeat(1, repeats, 1, 1, 1, 1)[:, :queries]
    weights = weights.repeat(1, repeats, 1, 1, 1)[:, :queries]
    output = torch.full((1, queries, 64), 73, dtype=dtype, device=value.device)
    acl.call(FWD, [value, spatial, starts, locations, weights, output])

    # CPU 只计算一周期的 FP64 参考值，再分段比较全部查询，限制临时内存占用。
    expected, scale = reference(data)[0]
    for chunk in output.cpu().split(period * 4096, dim=1):
        length = chunk.size(1)
        repeats = (length + period - 1) // period
        check_outputs(
            [chunk],
            [
                (
                    expected.repeat(1, repeats, 1)[:, :length],
                    scale.repeat(1, repeats, 1)[:, :length],
                )
            ],
        )


@pytest.mark.parametrize("dtype", [FP16, BF16, FP32])
@pytest.mark.parametrize(
    "levels,heads,channels,points,queries",
    [
        (2, 3, 1, 5, 17),
        (4, 7, 33, 3, 39),
        (5, 4, 65, 7, 33),
        (17, 19, 9, 3, 5),
        (3, 2, 257, 17, 3),
        (2, 3, 1025, 1, 2),
        (1, 1, 63, 257, 3),
        (65, 2, 7, 1, 7),
        (2, 129, 8, 9, 3),
        (2, 3, 64, 8, 7),
        (4, 12, 64, 8, 45),
    ],
)
def test_runtime_tiles(acl, dtype, levels, heads, channels, points, queries):
    shapes = [(3 + i % 3, 2 + i % 5) for i in range(levels)]
    data = list(
        make_inputs(
            shapes, 1, queries, dtype, heads=heads, channels=channels, points=points
        )
    )
    data[1], data[2] = data[1].long(), data[2].long()
    check_outputs(device_run(acl, data, sliced=True), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
@pytest.mark.parametrize(
    "levels,queries", [(1, 501), (2, 501), (4, 501), (2, 1001), (4, 1001)]
)
def test_level_reduction_and_grad_layout(acl, dtype, levels, queries):
    shapes = [(23, 29), (7, 8), (5, 7), (3, 4)][:levels]
    data = list(make_inputs(shapes, 4, queries, dtype))
    data[2] = data[2].long()
    check_outputs(device_run(acl, data), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
@pytest.mark.parametrize(
    "heads,channels,levels,points,pattern",
    [
        (3, 48, 5, 5, "边界"),
        (6, 48, 5, 6, "随机"),
        (12, 64, 4, 8, "碰撞"),
        (1, 64, 7, 4, "越界"),
    ],
)
def test_aligned_heads(acl, dtype, heads, channels, levels, points, pattern):
    # 奇数查询覆盖不足两个查询的尾块；各头输出的起点可能不在 32 字节边界。
    pyramid = [(5 + i, 4 + i % 3) for i in range(levels)]
    coord_type = FP32 if pattern == "边界" else dtype
    data = list(
        make_inputs(
            pyramid, 4, 501, dtype, coord_type, heads, channels, points, pattern
        )
    )
    data[1] = data[1].long()
    outputs = device_run(acl, data, sliced=pattern == "边界")
    for batch in range(4):
        single = [
            t if idx in (1, 2) else t[batch : batch + 1] for idx, t in enumerate(data)
        ]
        check_outputs([out[batch : batch + 1] for out in outputs], reference(single))


@pytest.mark.parametrize("dtype", [FP16, BF16])
@pytest.mark.parametrize(
    "queries,heads,channels,levels,points",
    [
        (7, 3, 16, 1, 3),
        (33, 3, 48, 5, 8),
        (65, 2, 64, 8, 8),
        (4097, 1, 8, 1, 1),
    ],
)
def test_query_tiles(acl, dtype, queries, heads, channels, levels, points):
    # 检查查询、采样点的尾块，多头跨行搬运和低精度坐标。
    data = make_inputs(
        [(5, 7)] * levels, 2, queries, dtype, dtype, heads, channels, points, "边界"
    )
    check_outputs(device_run(acl, data, sliced=True), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
def test_cached_single_point_float_coordinates(acl, dtype):
    # 验证完整的 FP32 坐标进入长查询反向，最后一块只含一个查询。
    data = make_inputs([(7, 11)], 2, 4097, dtype, FP32, 1, 8, 1)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


@pytest.mark.parametrize(
    "value_type,grad_type", [(BF16, FP32), (FP16, BF16), (FP32, FP16)]
)
def test_independent_upstream_gradient(acl, value_type, grad_type):
    data = list(make_inputs([(9, 13)] * 3, 2, 45, value_type, FP32, 3, 48, 7))
    # 独立生成上游梯度，保留特征精度无法表示的小数。
    data[5] = torch.randn(
        data[5].shape, generator=torch.Generator().manual_seed(11)
    ).to(grad_type)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


def test_aligned_large_row_stride(acl):
    data = make_inputs(
        [(2, 5500)] + [(2, 3)] * 3, 1, 2001, BF16, heads=2, channels=64, points=8
    )
    check_outputs(device_run(acl, data), reference(data))


@pytest.mark.parametrize("dtype", [FP16, BF16])
def test_strides_and_low_precision_coordinates(acl, dtype):
    data = make_inputs([(12, 15), (7, 5), (3, 2)], 4, 501, dtype, dtype)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


@pytest.mark.parametrize(
    "value_type,coord_type,weight_type",
    [(FP16, BF16, FP32), (BF16, FP32, FP16), (FP32, FP16, BF16)],
)
def test_mixed_input_types(acl, value_type, coord_type, weight_type):
    data = list(
        make_inputs([(19, 29), (7, 11), (3, 5)], 4, 501, value_type, coord_type)
    )
    data[4] = data[4].to(weight_type)
    check_outputs(device_run(acl, data, sliced=True), reference(data))


def test_invalid_descriptor(acl):
    data = make_inputs([(4, 5)], 1, 48, FP16, heads=2, channels=8)
    v, s, st, xy, w, g = [t.to("npu") for t in data]
    out = torch.empty_like(v)
    acl.call(
        BWD,
        [v, s, st, xy, w, g[:, :, :-1], out, torch.empty_like(xy), torch.empty_like(w)],
        prepare_only=True,
    )
    acl.call(
        BWD,
        [v, s, st, xy, w, g, out, torch.empty_like(xy[..., 0]), torch.empty_like(w)],
        prepare_only=True,
    )


@pytest.mark.parametrize(
    "field,message",
    [
        (
            "levelStartIndex",
            "Expected levelStartIndex[0] to match location[3]=1, got 2.",
        ),
        (
            "value",
            "Expected (value[0], value[2]) to match (location[0], location[2])=(1,2), got (1,1).",
        ),
        ("attnWeight", "Expected attnWeight[1] to match location[1]=48, got 47."),
        ("output", "Expected output shape (1,48,16), got (1,48,15)."),
        ("workspaceSize", "Parameter workspaceSize must not be null."),
        ("executor", "Parameter executor must not be null."),
    ],
)
def test_workspace_diagnostic(acl, field, message):
    v, s, st, xy, w, dy = [
        t.npu() for t in make_inputs([(4, 5)], 1, 48, FP16, heads=2, channels=8)
    ]
    recent_error = ct.CDLL("libascendcl.so").aclGetRecentErrMsg
    recent_error.restype = ct.c_char_p
    if field in ("workspaceSize", "executor"):
        tensors = [
            v,
            s,
            st,
            xy,
            w,
            dy,
            torch.empty_like(v),
            torch.empty_like(xy),
            torch.empty_like(w),
        ]
        assert acl.call(BWD, tensors, prepare_only=True, null_output=field) == 161001
    else:
        tensors = [v, s, st, xy, w, torch.empty_like(dy)]
        replacements = {
            "levelStartIndex": (2, torch.cat((st, st))),
            "value": (0, v[:, :, :1]),
            "attnWeight": (4, w[:, :-1]),
            "output": (5, torch.empty_like(dy[..., :-1])),
        }
        index, invalid = replacements[field]
        tensors[index] = invalid
        assert acl.call(FWD, tensors, prepare_only=True) == 161002
    error = recent_error()
    assert error and error.count(message.encode()) == 1, error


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
    data = make_inputs(
        shapes, batch, queries, dtype, heads=heads, channels=channels, points=points
    )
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


@pytest.mark.parametrize(
    "dtype,tiled",
    [(FP16, False), (BF16, False), (FP16, True), (BF16, True), (FP32, False)],
)
def test_deterministic(acl, dtype, tiled):
    rt = ct.CDLL("libascendcl.so")
    option = 0  # aclSysParamOpt::ACL_OPT_DETERMINISTIC
    previous = ct.c_int64()
    assert rt.aclrtCtxGetSysParamOpt(option, ct.byref(previous)) in (0, 107021)
    previous_global = ct.c_int64()
    assert rt.aclrtGetSysParamOpt(option, ct.byref(previous_global)) in (0, 107021)
    old_torch = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    if dtype == FP32:
        # 大量重复采样会放大特征梯度的累加误差，逐元素精度和重复性均需满足。
        data = make_inputs(
            [(24, 32), (12, 16), (6, 8), (3, 4), (2, 2)],
            4,
            501,
            FP32,
            heads=6,
            channels=48,
            points=6,
            pattern="碰撞",
            seed=72099,
        )
    elif tiled:
        data = make_inputs(
            [(8, 8), (3, 4)],
            2,
            19,
            dtype,
            heads=3,
            channels=71,
            points=9,
            pattern="碰撞",
        )
    else:
        data = make_inputs([(12, 16), (7, 7), (3, 3)], 4, 501, dtype, pattern="碰撞")
    try:
        if tiled:
            # 同一组用户梯度缓冲区先接收普通反向，再接收确定性反向。
            torch.use_deterministic_algorithms(False)
            assert rt.aclrtSetSysParamOpt(option, ct.c_int64(0)) == 0
            assert rt.aclrtCtxSetSysParamOpt(option, ct.c_int64(0)) == 0
            inputs = [t.to("npu") for t in data]
            gradients = [torch.empty_like(inputs[i]) for i in (0, 3, 4)]
            acl.call(BWD, [*inputs, *gradients])
        torch.use_deterministic_algorithms(True)
        assert rt.aclrtSetSysParamOpt(option, ct.c_int64(1)) == 0
        assert rt.aclrtCtxSetSysParamOpt(option, ct.c_int64(1)) == 0
        expected = device_run(acl, data)
        check_outputs(expected, reference(data))
        if tiled:
            acl.call(BWD, [*inputs, *gradients])
            assert all(
                torch.equal(t.cpu(), want) for t, want in zip(gradients, expected[1:])
            )
        for _ in range(2):
            assert all(
                torch.equal(x, y) for x, y in zip(expected, device_run(acl, data))
            )
    finally:
        torch.use_deterministic_algorithms(old_torch, warn_only=old_warn)
        assert rt.aclrtSetSysParamOpt(option, previous_global) == 0
        assert rt.aclrtCtxSetSysParamOpt(option, previous) == 0


def test_concurrent_streams(acl):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    device = torch.npu.current_device()
    cases = [
        make_inputs([(11, 16), (5, 8), (3, 4)], 4, 501, dt, seed=seed)
        for dt, seed in ((FP16, 316), (BF16, 417))
    ]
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
            image = (
                v0[:, offset : offset + width * height]
                .permute(0, 2, 3, 1)
                .reshape(b * h, c, height, width)
            )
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
        half_ulp = (
            torch.nextafter(rounded, torch.full_like(rounded, float("inf"))) - rounded
        ).double() * 0.5
        budget = (direction.abs() * half_ulp).sum() + 2e-5 * expected.abs() + 2e-5
        assert (measured - expected).abs() <= budget, (measured, expected, budget)


def level_inputs(path):
    if path == 2:
        return make_inputs([(7, 9)] * 5, 4, 501, FP16, heads=3, channels=48, points=6)
    return make_inputs([(24, 24), (12, 12), (6, 6)], 4, 501 if path else 3, FP16)


@pytest.mark.parametrize("path", [0, 1, 2])
@pytest.mark.parametrize(
    "op,fault",
    [
        (FWD, "层末越界"),
        (FWD, "负起点"),
        (BWD, "层末越界"),
        (BWD, "负起点"),
        (BWD, "零高度"),
        (FWD, "超出INT32起点"),
        (BWD, "超出INT32起点"),
    ],
)
def test_invalid_level(acl, path, op, fault):
    # 设备 Trap 会使当前上下文不可复用，每个预期错误使用独立进程。
    subprocess.run(
        [sys.executable, __file__, str(path), op, fault], check=True, timeout=120
    )


@pytest.mark.parametrize("path", [0, 1, 2])
def test_empty_forward_level(acl, path):
    inputs = level_inputs(path)
    v, shape, starts, xy, weights, dy = [t.to("npu") for t in inputs]
    shape[:, 0] = 0
    out = torch.full_like(dy, 73)
    acl.call(FWD, [v, shape, starts, xy, weights, out])
    assert torch.count_nonzero(out).item() == 0


if __name__ == "__main__":
    path, op, fault = sys.argv[1:]
    torch.npu.set_device(int(os.environ.get("MSDA_TEST_DEVICE", "0")))
    inputs = level_inputs(int(path))
    v, shape, starts, xy, weights, dy = [t.to("npu") for t in inputs]
    if fault == "层末越界":
        starts[-1] += 1
    elif fault == "负起点":
        starts[0] = -1
    elif fault == "超出INT32起点":
        starts = starts.long() + (1 << 32)
    elif fault == "零高度":
        shape[0, 0] = 0
    else:
        raise ValueError(fault)
    args = [v, shape, starts, xy, weights]
    if op == FWD:
        args.append(torch.empty_like(dy))
    else:
        args.extend(
            [dy, torch.empty_like(v), torch.empty_like(xy), torch.empty_like(weights)]
        )
    torch.npu.synchronize()
    Aclnn().call(op, args, expect_device_error=True)
    # 预期的设备异常已经在同步点得到确认，不再使用失效的 NPU 上下文。
    os._exit(0)
