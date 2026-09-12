"""Torch schema, Meta/Fake and autoFuse-entry coverage for the single-axis V2 overload."""

import importlib

import pytest
import torch


def _load_package():
    try:
        importlib.import_module("cann_ops_nn_custom")
    except ModuleNotFoundError:
        importlib.import_module("cann_ops_nn")


def test_legacy_schema_is_unchanged_and_v2_is_an_overload():
    _load_package()
    legacy = str(torch.ops.cann_ops_nn.swiglu_group_quant.default._schema)
    v2 = str(torch.ops.cann_ops_nn.swiglu_group_quant.v2._schema)
    assert "alpha" not in legacy and "bias" not in legacy and "dim" not in legacy and "interleaved" not in legacy
    assert "int quant_mode=0" in legacy and "bool round_scale=False" in legacy
    assert "int quant_mode=1" in v2 and "float alpha=1.702" in v2 and "float bias=1." in v2


@pytest.mark.parametrize(
    "dst_type, expected_dtype, expected_last",
    [
        (292, torch.float8_e4m3fn, 128),
        (291, torch.float8_e5m2, 128),
        (296, torch.uint8, 64),
        (297, torch.uint8, 64),
    ],
)
def test_v2_meta_supports_all_v1_mx_output_types(dst_type, expected_dtype, expected_last):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.bfloat16, device="meta")
    y, scale, origin = torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, dst_type=dst_type)
    assert y.dtype == expected_dtype and tuple(y.shape) == (3, expected_last)
    assert scale.dtype == torch.float8_e8m0fnu and tuple(scale.shape) == (3, 2, 2)
    assert origin.dtype == torch.bfloat16 and tuple(origin.shape) == (0,)


def test_v2_meta_rejects_retired_layouts_and_non_mx_mode():
    _load_package()
    x = torch.empty((2, 256), dtype=torch.float16, device="meta")
    with pytest.raises(RuntimeError, match="quant_mode must be 1"):
        torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, quant_mode=5)
    with pytest.raises(RuntimeError, match="dim=-1"):
        torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, dim=0)
    with pytest.raises(RuntimeError, match="interleaved=False"):
        torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, interleaved=True)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_v2_meta_accepts_all_weight_types(weight_dtype):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((3,), dtype=weight_dtype, device="meta")
    outputs = torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, weight)
    assert tuple(outputs[0].shape) == (3, 128)


@pytest.mark.parametrize("output_origin", [False, True])
def test_v2_aot_eager_fullgraph_uses_meta_contract(output_origin):
    _load_package()
    compiled = torch.compile(
        lambda x: torch.ops.cann_ops_nn.swiglu_group_quant.v2(x, dst_type=292, output_origin=output_origin),
        backend="aot_eager",
        fullgraph=True,
    )
    outputs = compiled(torch.empty((2, 3, 256), dtype=torch.float16, device="meta"))
    assert [tuple(value.shape) for value in outputs] == [
        (2, 3, 128), (2, 3, 2, 2), (2, 3, 128) if output_origin else (0,)
    ]
