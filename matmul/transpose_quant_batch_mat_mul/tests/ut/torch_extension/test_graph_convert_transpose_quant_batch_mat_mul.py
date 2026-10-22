# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the TransposeQuantBatchMatMul TorchAir graph converter helpers.

Covers:
- _resolve_dtype fallback when dtype_override is omitted / unconvertible;
- _relabel_nz_packed_chains on packed NZ weights shared by multiple TQBMM ops
  (Data with several Bitcast chains, chain tail consumed by several TQBMMs);
- warning (instead of silent skip) when a packed chain cannot be recognized.
"""

import importlib
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="torch is required")
pytest.importorskip("torchair", reason="torchair is required for the graph converter")
try:
    importlib.import_module("cann_ops_nn")
except Exception as err:  # pragma: no cover - depends on the built extension
    pytest.skip(
        "cann_ops_nn extension is not available: %s" % err, allow_module_level=True
    )

_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "torch_extension"
    / "graph_convert_transpose_quant_batch_mat_mul.py"
)
_spec = importlib.util.spec_from_file_location(
    "tqbmm_graph_convert_under_test", _MODULE_PATH
)
converter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(converter)
if not converter._TORCHAIR_AVAILABLE:
    pytest.skip("torchair converter module is not available", allow_module_level=True)

_UINT8_PROTO_DTYPE = converter._UINT8_PROTO_DTYPE
_FP4_PROTO_DTYPE = converter._FP4_PROTO_DTYPE
_HIFLOAT8_PROTO_DTYPE = converter._HIFLOAT8_PROTO_DTYPE
_NZ_FORMAT = 29


class _FakeTensor:
    dtype = "tensor-dtype"


class _FakeProtoAttr:
    def __init__(self, value):
        self.i = value


class _FakeOriginShapeAttr:
    def __init__(self, shape):
        self.list = SimpleNamespace(i=list(shape))


class _FakeDesc:
    def __init__(self, dtype, attr=None):
        self.dtype = dtype
        self.attr = attr if attr is not None else {}


class _FakeOp:
    def __init__(self, name, op_type, inputs=None, output_desc=None, input_desc=None):
        self.name = name
        self.type = op_type
        self.input = list(inputs) if inputs is not None else []
        self.output_desc = list(output_desc) if output_desc is not None else []
        self.input_desc = list(input_desc) if input_desc is not None else []


def _nz_uint8_data(name, origin):
    return _FakeOp(
        name,
        "Data",
        output_desc=[
            _FakeDesc(
                _UINT8_PROTO_DTYPE,
                {
                    "format_for_int": _FakeProtoAttr(_NZ_FORMAT),
                    "origin_shape": _FakeOriginShapeAttr(origin),
                },
            )
        ],
    )


def _graph(ops):
    return SimpleNamespace(op=list(ops))


def _fp4_chain(data_name, suffix):
    bitcast = _FakeOp(
        "bitcast%s" % suffix,
        "Bitcast",
        ["%s:0" % data_name],
        [_FakeDesc(_FP4_PROTO_DTYPE)],
    )
    reshape = _FakeOp(
        "reshape%s" % suffix,
        "Reshape",
        ["%s:0" % bitcast.name],
        [_FakeDesc(_FP4_PROTO_DTYPE)],
    )
    return bitcast, reshape


def test_nz_format_hook_state_is_tracked():
    assert converter._NZ_FORMAT_HOOK_STATE in {
        "unpatched",
        "patched",
        "unsupported",
        "failed",
    }


def test_fp4_hifp8_dtypes_probed():
    assert converter._DTYPE_FLOAT4_E2M1 is not None
    assert converter._DTYPE_HIFLOAT8 is not None


def test_resolve_dtype_without_override_uses_tensor_dtype():
    assert converter._resolve_dtype(_FakeTensor(), None) == "tensor-dtype"


def test_resolve_dtype_falls_back_when_override_unconvertible(monkeypatch):
    def _raise(_value):
        raise RuntimeError("unsupported dtype")

    monkeypatch.setattr(converter, "torch_dtype_value_to_ge_type", _raise)
    assert converter._resolve_dtype(_FakeTensor(), 1) == "tensor-dtype"


def test_relabel_single_fp4_chain():
    data = _nz_uint8_data("data", [1, 128, 4])
    bitcast, reshape = _fp4_chain("data", "1")
    tqbmm = _FakeOp(
        "tqbmm1", "TransposeQuantBatchMatMul", ["%s:0" % reshape.name, "x1:0"]
    )
    graph = _graph([data, bitcast, reshape, tqbmm])

    assert converter._relabel_nz_packed_chains(graph) is True
    assert data.output_desc[0].dtype == _FP4_PROTO_DTYPE
    assert data.output_desc[0].attr["origin_shape"].list.i == [1, 128, 8]
    assert tqbmm.input[0] == "data:0"
    assert [op.name for op in graph.op] == ["data", "tqbmm1"]


def test_relabel_shared_weight_between_two_tqbmm():
    data = _nz_uint8_data("data", [1, 128, 4])
    bitcast1, reshape1 = _fp4_chain("data", "1")
    tqbmm1 = _FakeOp(
        "tqbmm1", "TransposeQuantBatchMatMul", ["%s:0" % reshape1.name, "x1:0"]
    )
    bitcast2, reshape2 = _fp4_chain("data", "2")
    tqbmm2 = _FakeOp(
        "tqbmm2", "TransposeQuantBatchMatMul", ["%s:0" % reshape2.name, "x1:0"]
    )
    graph = _graph([data, bitcast1, reshape1, tqbmm1, bitcast2, reshape2, tqbmm2])

    assert converter._relabel_nz_packed_chains(graph) is True
    assert data.output_desc[0].dtype == _FP4_PROTO_DTYPE
    assert data.output_desc[0].attr["origin_shape"].list.i == [1, 128, 8]
    assert tqbmm1.input[0] == "data:0"
    assert tqbmm2.input[0] == "data:0"
    assert [op.name for op in graph.op] == ["data", "tqbmm1", "tqbmm2"]


def test_relabel_hifp8_bitcast_shared_by_two_tqbmm():
    data = _nz_uint8_data("data", [1, 128, 4])
    bitcast = _FakeOp(
        "bitcast1", "Bitcast", ["data:0"], [_FakeDesc(_HIFLOAT8_PROTO_DTYPE)]
    )
    tqbmm1 = _FakeOp(
        "tqbmm1", "TransposeQuantBatchMatMul", ["x1:0", "%s:0" % bitcast.name]
    )
    tqbmm2 = _FakeOp(
        "tqbmm2", "TransposeQuantBatchMatMul", ["%s:0" % bitcast.name, "x1:0"]
    )
    graph = _graph([data, bitcast, tqbmm1, tqbmm2])

    assert converter._relabel_nz_packed_chains(graph) is True
    assert data.output_desc[0].dtype == _HIFLOAT8_PROTO_DTYPE
    assert tqbmm1.input[1] == "data:0"
    assert tqbmm2.input[0] == "data:0"
    assert [op.name for op in graph.op] == ["data", "tqbmm1", "tqbmm2"]


def test_relabel_warns_and_keeps_graph_when_chain_unrecognized(caplog):
    data = _nz_uint8_data("data", [1, 128, 4])
    bitcast, reshape = _fp4_chain("data", "1")
    other = _FakeOp("other", "SomeOtherOp", ["%s:0" % reshape.name])
    graph = _graph([data, bitcast, reshape, other])

    with caplog.at_level(logging.WARNING, logger=converter._LOGGER.name):
        assert converter._relabel_nz_packed_chains(graph) is False
    assert "TQBMM" in caplog.text
    assert "NZ relabel skipped" in caplog.text
    assert data.output_desc[0].dtype == _UINT8_PROTO_DTYPE
    assert [op.name for op in graph.op] == ["data", "bitcast1", "reshape1", "other"]


def test_relabel_warns_on_data_shared_by_mixed_dtype_chains(caplog):
    data = _nz_uint8_data("data", [1, 128, 4])
    bitcast_fp4, reshape_fp4 = _fp4_chain("data", "1")
    tqbmm_fp4 = _FakeOp(
        "tqbmm_fp4", "TransposeQuantBatchMatMul", ["%s:0" % reshape_fp4.name, "x1:0"]
    )
    bitcast_hifp8 = _FakeOp(
        "bitcast2", "Bitcast", ["data:0"], [_FakeDesc(_HIFLOAT8_PROTO_DTYPE)]
    )
    tqbmm_hifp8 = _FakeOp(
        "tqbmm_hifp8",
        "TransposeQuantBatchMatMul",
        ["%s:0" % bitcast_hifp8.name, "x1:0"],
    )
    graph = _graph(
        [data, bitcast_fp4, reshape_fp4, tqbmm_fp4, bitcast_hifp8, tqbmm_hifp8]
    )

    with caplog.at_level(logging.WARNING, logger=converter._LOGGER.name):
        assert converter._relabel_nz_packed_chains(graph) is True
    assert "different packed dtype chains" in caplog.text
    assert tqbmm_fp4.input[0] == "data:0"
    assert tqbmm_hifp8.input[0] == "bitcast2:0"
