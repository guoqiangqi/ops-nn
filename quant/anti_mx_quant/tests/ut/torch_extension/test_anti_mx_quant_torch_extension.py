#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression cases for the operator-local anti_mx_quant torch adapter."""

import importlib
import importlib.util
import math
import os
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch


PACKAGE = os.environ.get("ANTI_MX_QUANT_TEST_PACKAGE", "cann_ops_nn")
DEVICE = os.environ.get("ANTI_MX_QUANT_TEST_DEVICE", "npu:0")
SRC_DTYPES = {
    23: torch.float8_e5m2,
    24: torch.float8_e4m3fn,
    291: torch.float8_e5m2,
    292: torch.float8_e4m3fn,
    296: torch.uint8,
    297: torch.uint8,
}
DST_DTYPES = {
    5: torch.float16,
    6: torch.float32,
    15: torch.bfloat16,
    256: torch.float32,
    257: torch.float16,
    283: torch.bfloat16,
}
FP4_MAGNITUDES = {
    296: (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    297: (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75),
}


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple
    src_type: object
    dst_type: object
    layout: str = "contiguous"
    scale_dtype: str = "uint8"
    axis: object = -1
    use_defaults: bool = False

    @property
    def effective_src(self):
        return 296 if self.src_type is None else self.src_type

    @property
    def output_dtype(self):
        return DST_DTYPES[15 if self.dst_type is None else self.dst_type]

    @property
    def output_shape(self):
        factor = 2 if self.effective_src in FP4_MAGNITUDES else 1
        return (*self.shape[:-1], self.shape[-1] * factor)

    @property
    def scale_shape(self):
        return (*self.output_shape[:-1], (self.output_shape[-1] + 63) // 64, 2)

    @property
    def kwargs(self):
        if self.use_defaults:
            return {}
        return {"axis": self.axis, "dst_type": self.dst_type, "src_type": self.src_type}


CASES = [
    Case("fp8_schema_defaults", (2, 70), 292, 15, use_defaults=True),
    Case("fp8_e5_native_noncontiguous", (2, 65), 23, 5, "transpose", "e8m0", axis=1),
    Case("fp8_e4_native_offset", (2, 70), 24, 6, "offset", axis=None),
    Case("fp8_e5_custom_fp16", (1, 33), 291, 257),
    Case("fp8_e4_custom_fp32", (2, 40), 292, 256, scale_dtype="e8m0"),
    Case("fp4_e2_bf16_offset", (2, 35), 296, 15, "offset"),
    Case("fp4_e1_fp16", (3, 35), 297, 5, scale_dtype="e8m0"),
    Case("fp4_e2_fp32_one_dim", (1,), 296, 6),
    Case("fp4_explicit_none_tiny", (1, 1), None, None, axis=None),
    Case("fp4_e1_custom_bf16", (1, 17), 297, 283),
    Case("fp8_empty", (0, 16), 292, 15),
    Case("fp4_e2_singleton_axes", (2, 1, 1), 296, 6),
]
CASE_IDS = [case.name for case in CASES]


def _e8m0_dtype():
    dtype = getattr(torch, "float8_e8m0fnu", None)
    if dtype is None:
        pytest.skip("this PyTorch build has no float8_e8m0fnu dtype")
    return dtype


def _apply_layout(data, case):
    if case.layout == "offset":
        return data[3:].reshape(case.shape)
    if case.layout == "transpose":
        return data.reshape(tuple(reversed(case.shape))).transpose(0, 1)
    return data.reshape(case.shape)


def _make_inputs(case, device="cpu"):
    count = math.prod(case.shape) + (3 if case.layout == "offset" else 0)
    dtype = SRC_DTYPES[case.effective_src]
    if device == "meta":
        data = torch.empty(count, dtype=dtype, device=device)
    elif case.effective_src in FP4_MAGNITUDES:
        # Low nibble is the even logical element. Both signs and all codes occur.
        pattern = torch.tensor([0x91, 0x2A, 0xB3, 0x4C, 0xD5, 0x6E, 0xF7, 0x08], dtype=torch.uint8)
        data = pattern.repeat((count + 7) // 8)[:count].to(device)
    else:
        values = (torch.arange(count, dtype=torch.float32) % 17 - 8) / 4
        data = values.to(dtype).to(device)
    x = _apply_layout(data, case)

    scale_dtype = torch.uint8 if case.scale_dtype == "uint8" else _e8m0_dtype()
    if device == "meta":
        scale = torch.empty(case.scale_shape, dtype=scale_dtype, device=device)
    else:
        # E8M0 exponents -2, 0, +2 vary by logical 32-element block and by row.
        codes = (torch.arange(math.prod(case.scale_shape)) % 3 * 2 + 125).to(torch.uint8)
        scale = codes.reshape(case.scale_shape).view(scale_dtype).to(device)
    return x, scale


def _unpack_fp4(x, src_type):
    raw = x.detach().cpu().to(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1)
    codes = codes.reshape(*raw.shape[:-1], raw.shape[-1] * 2).to(torch.long)
    magnitudes = torch.tensor(FP4_MAGNITUDES[src_type], dtype=torch.float64)
    return magnitudes[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)


def _golden(x, mxscale, case):
    """Decode the formats on CPU and apply y = x * 2**(E8M0 - 127)."""
    if case.effective_src in FP4_MAGNITUDES:
        values = _unpack_fp4(x, case.effective_src)
    else:
        values = x.detach().cpu().to(torch.float64)
    codes = mxscale.detach().cpu().contiguous().view(torch.uint8)
    exponent = codes.flatten(-2).to(torch.int32) - 127
    scales = torch.pow(torch.tensor(2.0, dtype=torch.float64), exponent)
    scales = scales.repeat_interleave(32, dim=-1)[..., : values.shape[-1]]
    return (values * scales).to(case.output_dtype)


@pytest.fixture(scope="module")
def local_module():
    if importlib.util.find_spec(PACKAGE) is None:
        if "ANTI_MX_QUANT_TEST_PACKAGE" in os.environ:
            pytest.fail(f"explicitly selected test package {PACKAGE} is not installed")
        pytest.skip(f"install the operator-local wheel containing package {PACKAGE}")
    # Once installed, package/registration exceptions are failures, not skips.
    importlib.import_module(PACKAGE)
    module = importlib.import_module(f"{PACKAGE}.ops.quant.anti_mx_quant.anti_mx_quant")
    assert hasattr(torch.ops.cann_ops_nn, "anti_mx_quant")
    return module


@pytest.fixture(scope="module")
def local_op(local_module):
    return torch.ops.cann_ops_nn.anti_mx_quant


@pytest.fixture(scope="module")
def npu_device():
    if importlib.util.find_spec("torch_npu") is None:
        pytest.skip("torch_npu is not installed")
    importlib.import_module("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU is available")
    device = torch.device(DEVICE)
    name = torch.npu.get_device_name(device)
    if not name.startswith(("Ascend950", "Ascend960")):
        pytest.skip(f"AntiMxQuant requires Ascend 950/960, found {name}")
    return device


@pytest.fixture(scope="module")
def legacy_op(npu_device):
    torch_npu = importlib.import_module("torch_npu")
    if hasattr(torch_npu, "npu_anti_mx_quant"):
        return torch_npu.npu_anti_mx_quant
    if hasattr(torch.ops.npu, "npu_anti_mx_quant"):
        return torch.ops.npu.npu_anti_mx_quant
    pytest.skip("installed torch_npu has no legacy npu_anti_mx_quant dispatcher registration")


def _dependency_error(exc):
    reasons = []
    while exc is not None:
        reasons.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return " <- ".join(reasons)


@pytest.fixture(scope="module")
def graph_environment(local_module, npu_device):
    # torch_npu registers its bundled torchair lazily; a bare find_spec can lie.
    importlib.import_module("torch_npu")
    # Some releases wrap dependency import failures in a direct Exception subclass.
    lazy_import_error = getattr(importlib.import_module("torch_npu.dynamo"), "_ImportError", ImportError)
    try:
        graph_module = importlib.import_module("torchair.ge._ge_graph")
        converters = importlib.import_module("torchair._ge_concrete_graph.fx2ge_converter")
        torchair = importlib.import_module("torchair")
    except (ImportError, OSError, lazy_import_error) as exc:
        if os.environ.get("ANTI_MX_QUANT_REQUIRE_GRAPH") == "1":
            pytest.fail(f"required torchair runtime cannot be imported: {_dependency_error(exc)}")
        pytest.skip(f"torchair runtime cannot be imported: {_dependency_error(exc)}")
    converter_module = importlib.import_module(
        f"{PACKAGE}.ops.quant.anti_mx_quant.graph_convert_anti_mx_quant"
    )
    if not converter_module._TORCHAIR_AVAILABLE:
        importlib.reload(converter_module)
    converter = converters._get_converter(torch.ops.cann_ops_nn.anti_mx_quant.default)
    assert converter is not None, "the operator-local graph converter was not registered"
    assert converter.__module__.startswith(f"{PACKAGE}.ops.quant.anti_mx_quant.")
    # Direct converter calls bypass the normal compiler's GE initialization.
    # Initialize through the same compiler class and default options before any
    # ge_op compatibility query; otherwise is_cann_compat caches missing factory
    # registrations and poisons later torch.compile calls in this process.
    with torch.npu.device(npu_device):
        converters.GeConcreteGraph(torchair.CompilerConfig(), name="anti_mx_quant_test_init")
    return torchair, graph_module, converter


@pytest.mark.parametrize(
    "src_type,expected",
    [
        (296, (0.5, 1.0, -0.5, -1.5, 6.0, -6.0)),
        (297, (0.25, 0.5, -0.25, -0.75, 1.75, -1.75)),
    ],
)
def test_cpu_fp4_oracle_has_correct_nibble_order_and_sign(src_type, expected):
    decoded = _unpack_fp4(torch.tensor([0x21, 0xB9, 0xF7], dtype=torch.uint8), src_type)
    torch.testing.assert_close(decoded, torch.tensor(expected, dtype=torch.float64), rtol=0, atol=0)


def test_cpu_oracle_changes_scale_at_32_element_boundaries():
    case = CASES[0]
    x = torch.ones((2, 70)).to(torch.float8_e4m3fn)
    scales = torch.tensor([[[125, 127], [129, 125]]] * 2, dtype=torch.uint8)
    actual = _golden(x, scales, case)
    expected = torch.tensor([[0.25] * 32 + [1.0] * 32 + [4.0] * 6] * 2, dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dispatcher_preserves_original_optional_schema(local_op):
    expected = torch._C.parse_schema(
        "anti_mx_quant(Tensor x, Tensor mxscale, *, "
        "int? axis=-1, int? dst_type=15, int? src_type=292) -> Tensor"
    )
    assert str(local_op.default._schema).split("::", 1)[1] == str(expected)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_meta_contract_including_defaults_none_aliases_and_views(local_op, case):
    x, scale = _make_inputs(case, "meta")
    y = local_op(x, scale, **case.kwargs)
    assert y.device.type == "meta"
    assert tuple(y.shape) == case.output_shape
    assert y.dtype == case.output_dtype


@pytest.mark.parametrize(
    "invalid,match",
    [
        ("axis", "axis"),
        ("destination", "dst_type"),
        ("src_mismatch", "same as src_type"),
        ("explicit_none_fp8", "float4.*uint8"),
        ("fp4_unpacked", "float4.*uint8"),
        ("rank_zero", "between 1 and 7"),
    ],
)
def test_meta_rejects_migration_contract_errors(local_op, invalid, match):
    x = torch.empty((2, 40), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty((2, 1, 2), dtype=torch.uint8, device="meta")
    kwargs = {"axis": -1, "dst_type": 15, "src_type": 292}
    if invalid == "axis":
        kwargs["axis"] = 2
    elif invalid == "destination":
        kwargs["dst_type"] = 24
    elif invalid == "src_mismatch":
        kwargs["src_type"] = 291
    elif invalid == "explicit_none_fp8":
        kwargs["src_type"] = None
    elif invalid == "fp4_unpacked":
        kwargs["src_type"] = 296
    elif invalid == "rank_zero":
        x = torch.empty((), dtype=torch.float8_e4m3fn, device="meta")
    with pytest.raises(RuntimeError, match=match):
        local_op(x, scale, **kwargs)


def test_meta_rejects_fp4_logical_dimension_overflow(local_op):
    x = torch.empty((0, 2**62), dtype=torch.uint8, device="meta")
    scale = torch.empty((0, 1, 2), dtype=torch.uint8, device="meta")
    with pytest.raises(RuntimeError, match="(?i)float4.*dimension|dimension.*large|too large"):
        local_op(x, scale, src_type=296)


@pytest.mark.parametrize("case", [CASES[0], CASES[8]], ids=lambda case: case.name)
def test_fake_tensor_fp8_defaults_and_fp4_none(local_op, case):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    x, scale = _make_inputs(case)
    with FakeTensorMode() as mode:
        result = local_op(mode.from_tensor(x), mode.from_tensor(scale), **case.kwargs)
    assert isinstance(result, FakeTensor)
    assert tuple(result.shape) == case.output_shape
    assert result.dtype == case.output_dtype


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_npu_migrated_extension_matches_independent_golden(local_module, local_op, npu_device, case):
    x, scale = _make_inputs(case, npu_device)
    if case.layout == "offset":
        assert x.is_contiguous() and x.storage_offset() == 3
    if case.layout == "transpose":
        assert not x.is_contiguous()
    expected = _golden(x, scale, case)
    with patch.object(local_module.builder, "load", wraps=local_module.builder.load) as load:
        actual = local_op(x, scale, **case.kwargs)
    # A legacy-only wrapper cannot pass this assertion.
    assert load.call_count == 1, "PrivateUse1 did not enter the operator-local C++ extension"
    assert actual.device == x.device
    assert tuple(actual.shape) == case.output_shape
    assert actual.dtype == case.output_dtype
    # These finite FP4/FP8 values times powers of two are exactly representable.
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("case", [CASES[0], CASES[1], CASES[5], CASES[6], CASES[8]], ids=lambda case: case.name)
def test_npu_migrated_result_matches_legacy_when_registered(local_op, legacy_op, npu_device, case):
    x, scale = _make_inputs(case, npu_device)
    actual = local_op(x, scale, **case.kwargs)
    baseline = legacy_op(x, scale, **case.kwargs)
    torch.testing.assert_close(actual.cpu(), baseline.cpu(), rtol=0, atol=0)


def test_npu_nondefault_stream_matches_golden(local_op, npu_device):
    case = CASES[5]
    x, scale = _make_inputs(case, npu_device)
    expected = _golden(x, scale, case)
    stream = torch.npu.Stream(device=npu_device)
    stream.wait_stream(torch.npu.current_stream(npu_device))
    with torch.npu.stream(stream):
        actual = local_op(x, scale, **case.kwargs)
    stream.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _producer(graph, tensor_name):
    name = tensor_name.rsplit(":", 1)[0]
    return next(node for node in graph.op if node.name == name)


@pytest.mark.parametrize(
    "case",
    [CASES[0], CASES[3], CASES[4], CASES[5], CASES[6], CASES[7], CASES[8], CASES[9], CASES[11]],
    ids=lambda case: case.name,
)
def test_graph_converter_builds_logical_dtype_shape_and_attributes(graph_environment, case):
    _, graph_module, converter = graph_environment
    from torchair._ge_concrete_graph import ge_apis as ge

    x_meta, scale_meta = _make_inputs(case, "meta")
    with graph_module.GeGraph(name="anti_mx_quant_converter") as graph:
        x = ge.Data(index=0, shape=list(case.shape), dtype=graph_module.torch_type_to_ge_type(x_meta.dtype), placement="NPU")
        scale = ge.Data(index=1, shape=list(case.scale_shape), dtype=graph_module.torch_type_to_ge_type(scale_meta.dtype), placement="NPU")
        x.set_meta(x_meta)
        scale.set_meta(scale_meta)
        y = converter(x, scale, **case.kwargs)

    node = y.node
    assert node.type == "AntiMxQuant"
    expected_dst = graph_module.torch_type_to_ge_type(case.output_dtype)
    expected_axis = -1 if case.axis is None else case.axis
    assert (node.attr["axis"].i if "axis" in node.attr else -1) == expected_axis
    # ge_op elides optional attributes that equal the IR defaults.
    assert (node.attr["dst_type"].i if "dst_type" in node.attr else 27) == expected_dst
    assert y.desc.dtype == graph_module.torch_type_to_ge_proto_type(case.output_dtype)
    assert [desc.name for desc in node.input_desc] == ["x", "mxscale"]

    source = _producer(graph, node.input[0])
    if case.effective_src in FP4_MAGNITUDES:
        assert source.type == "Reshape"
        bitcast = _producer(graph, source.input[0])
        assert bitcast.type == "Bitcast"
        assert bitcast.input[0] == x.tensor
        assert bitcast.attr["type"].dt == graph_module.torch_dtype_value_to_ge_type(case.effective_src)
        shape_mul = _producer(graph, source.input[1])
        assert shape_mul.type == "Mul"
        shape = _producer(graph, shape_mul.input[0])
        assert shape.type == "Shape" and shape.input[0] == x.tensor
        multiplier = _producer(graph, shape_mul.input[1])
        assert multiplier.type == "Const"
        encoded = multiplier.attr["value"].t
        dtype = graph_module.ge_type_to_torch_type(graph_module._ge_proto_dtype_to_ge_dtype(encoded.desc.dtype))
        factors = torch.frombuffer(bytearray(encoded.data), dtype=dtype).tolist()
        assert factors == [1] * (len(case.shape) - 1) + [2]
        assert tuple(size * factor for size, factor in zip(case.shape, factors)) == case.output_shape
    else:
        assert source.name == x.node.name
        assert tuple(source.output_desc[0].shape.dim) == case.output_shape

    scale_input = _producer(graph, node.input[1])
    if case.scale_dtype == "uint8":
        assert scale_input.type == "Bitcast"
        assert scale_input.input[0] == scale.tensor
        assert scale_input.attr["type"].dt == graph_module.DataType.DT_FLOAT8_E8M0
    else:
        assert scale_input.name == scale.node.name


@pytest.mark.parametrize(
    "case", [CASES[0], CASES[3], CASES[5], CASES[6], CASES[8], CASES[11]], ids=lambda case: case.name
)
def test_npu_graph_matches_eager_and_independent_golden(local_op, graph_environment, npu_device, case):
    torchair, _, _ = graph_environment
    torch._dynamo.reset()
    backend = torchair.get_npu_backend(compiler_config=torchair.CompilerConfig())
    x, scale = _make_inputs(case, npu_device)
    kwargs = case.kwargs

    def compute(data, mxscale):
        return torch.ops.cann_ops_nn.anti_mx_quant(data, mxscale, **kwargs)

    expected = _golden(x, scale, case)
    eager = local_op(x, scale, **kwargs)
    compiled = torch.compile(compute, backend=backend, fullgraph=True)
    actual = compiled(x, scale)
    torch.testing.assert_close(actual.cpu(), eager.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
