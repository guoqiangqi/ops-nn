# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shape-only validation of the formal Torch schema."""

import pytest
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom  # noqa: F401


def call(**overrides):
    options = dict(
        sparse_block_idx=torch.empty((2, 45, 17), dtype=torch.int32, device="meta"),
        sparse_block_count=torch.empty((2, 45), dtype=torch.int32, device="meta"),
        cu_sqlen_q=torch.empty((4,), dtype=torch.int32, device="meta"),
        cu_sqlen_kv=torch.empty((4,), dtype=torch.int32, device="meta"),
        totalq_union_num=6,
        max_logical_blocks=33,
    )
    options.update(overrides)
    return torch.ops.cann_ops_nn.union_sparse_gen_launch(**options)


@pytest.mark.parametrize("y", [128])
@pytest.mark.parametrize("width", [8])
@pytest.mark.parametrize("residual", [0])
def test_automatic_meta_geometry(y, width, residual):
    capacity = min(width * (17 + residual), 33)
    output = call(
        block_shape=[1, y], union_size=width, residual_block_mode=residual, mask_type=1
    )
    assert [list(t.shape) for t in output] == [
        [2, 6, capacity],
        [2, 6],
        [2, 6, capacity * y],
    ]
    assert all(t.dtype == torch.int32 for t in output)


@pytest.mark.parametrize(
    "options",
    [
        {"block_shape": [2, 128]},
        {"block_shape": [1, 2]},
        *[{"block_shape": [1, y]} for y in (4, 8, 16)],
        {"union_size": 16},
        {"union_size": 32},
        {"is_input_idx_sorted": False},
        {"residual_block_mode": 1},
        {"union_size": 4},
        {"mask_type": 2},
        {"mask_type": -1},
        {"mask_type": 3},
        {"layout_sparse_pattern": 0},
        {"residual_block_mode": 2},
        {"cu_sqlen_kv": None},
        {"totalq_union_num": -1},
        {"max_logical_blocks": 0},
        {"totalq_union_num": 1 << 62},
    ],
)
def test_invalid_meta_attributes(options):
    with pytest.raises(RuntimeError):
        call(**options)


@pytest.mark.parametrize(
    "name,shape,dtype",
    [
        ("sparse_block_idx", (2, 45, 17), torch.float32),
        ("sparse_block_count", (2, 44), torch.int32),
        ("sparse_block_count", (2, 45), torch.int64),
        ("cu_sqlen_q", (2, 2), torch.int32),
        ("cu_sqlen_kv", (3,), torch.int32),
        ("seq_used_q", (2,), torch.int32),
        ("seq_used_kv", (3,), torch.int64),
    ],
)
def test_invalid_meta_tensor_geometry(name, shape, dtype):
    with pytest.raises(RuntimeError):
        call(**{name: torch.empty(shape, dtype=dtype, device="meta")})


def test_meta_does_not_load_native_module(monkeypatch):
    import importlib

    module = importlib.import_module(cann_ops_nn_custom.union_sparse_gen.__module__)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("Meta inference must not load the native module")

    monkeypatch.setattr(module.union_sparse_gen_builder, "load", unexpected_load)
    output = call(block_shape=[1, 128], mask_type=1)
    assert all(t.device.type == "meta" for t in output)


@pytest.mark.parametrize("maximum", [-2, -1, 0, 1, 100000])
def test_ignored_max_in_fake(maximum):
    assert [
        t.shape for t in call(max_q_seqlen=maximum, max_kv_seqlen=maximum, mask_type=1)
    ] == [t.shape for t in call(mask_type=1)]


def test_fixed_slots_fake_and_missing_lengths():
    inputs = dict(
        cu_sqlen_q=None,
        cu_sqlen_kv=None,
        seq_used_q=torch.empty(3, device="meta", dtype=torch.int32),
        seq_used_kv=torch.empty(3, device="meta", dtype=torch.int32),
    )
    assert [t.shape for t in call(**inputs)] == [t.shape for t in call(mask_type=1)]
    with pytest.raises(RuntimeError, match="fixed slots"):
        call(cu_sqlen_q=None, mask_type=1)
    with pytest.raises(RuntimeError, match="divisible"):
        call(
            **{**inputs, "seq_used_q": torch.empty(2, device="meta", dtype=torch.int32)}
        )


def test_old_boolean_keyword_is_not_an_alias():
    with pytest.raises((RuntimeError, TypeError), match="is_causal"):
        call(is_causal=True, mask_type=1)


def test_old_group_keyword_is_not_an_alias():
    with pytest.raises((RuntimeError, TypeError), match="num_q_union_groups"):
        call(num_q_union_groups=6, mask_type=1)


@pytest.mark.parametrize("shape", [[], [1], [1, 128, 1], [2, 128], [1, 4]])
def test_invalid_block_shape(shape):
    with pytest.raises(RuntimeError):
        call(block_shape=shape)


def test_default_mask_and_shape_contract():
    schema = str(torch.ops.cann_ops_nn.union_sparse_gen_launch.default._schema)
    assert "int[] block_shape=[1, 128]" in schema
    assert "int mask_type=0" in schema
    assert [t.shape for t in call()] == [t.shape for t in call(mask_type=0)]
    for old in (
        {"block_x": 1},
        {"block_y": 128},
        {"sparse_idx": None},
        {"sparse_count": None},
    ):
        with pytest.raises((RuntimeError, TypeError)):
            call(**old)
