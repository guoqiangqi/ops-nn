# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import numpy as np
import pytest
from golden import (
    compare,
    from_nz,
    golden,
    pack_int4,
    pack_quant_scale,
    to_nz,
    unpack_int4,
    unpack_quant_scale,
)
from cases import catalog


def test_signed_nibbles_and_odd_count():
    a = np.arange(-8, 8, dtype=np.int8)
    assert pack_int4(a).tolist() == [0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76]
    np.testing.assert_array_equal(unpack_int4(pack_int4(a[:-1]), (15,)), a[:-1])


@pytest.mark.parametrize("shape", [(17, 19), (2, 3, 31, 33), (1, 1), (16, 16)])
def test_nz_coordinates(shape):
    a = np.arange(np.prod(shape)).reshape(shape)
    z = to_nz(a)
    for r in range(shape[-2]):
        for c in range(shape[-1]):
            np.testing.assert_array_equal(
                z[..., c // 16, r // 16, r % 16, c % 16], a[..., r, c]
            )
    np.testing.assert_array_equal(from_nz(z, shape), a)


def test_broadcast_transpose_group_tail():
    x = np.ones((2, 1, 2, 5), np.float16)
    w = np.ones((1, 3, 5, 2), np.int8)
    s = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    y = golden(x, w, s, 2)
    np.testing.assert_array_equal(y, np.broadcast_to([13, 18], (2, 3, 2, 2)))
    np.testing.assert_array_equal(
        y,
        golden(
            x.swapaxes(-1, -2),
            w.swapaxes(-1, -2),
            s.T,
            2,
            transpose_x=True,
            transpose_weight=True,
        ),
    )


def test_offset_fp32_not_half_intermediate():
    x = np.eye(2, dtype=np.float16)
    w = np.array([[7], [-8]], np.int8)
    s = np.array([[0.13711], [0.23711]], np.float32)
    o = np.array([[0.12345], [0.54321]], np.float32)
    expected = ((w.astype(np.float32) + o) * s).astype(np.float16)
    np.testing.assert_array_equal(golden(x, w, s, 1, o), expected)


def test_quant_round_saturate_and_embedded_offset():
    qs = pack_quant_scale(np.array([1.000123], np.float32), -2)
    s, o = unpack_quant_scale(qs)
    assert s[0] == 1 and o[0] == -2
    x = np.eye(2, dtype=np.float16)
    w = np.array([[1, 7], [-1, -8]], np.int8)
    scale = np.full((2, 2), 64, np.float32)
    y = golden(x, w, scale, 1, quant_scale=pack_quant_scale(np.array([1], np.float32)))
    np.testing.assert_array_equal(y, [[64, 127], [-64, -128]])


@pytest.mark.parametrize("g", [0, -1, 2, 3, 1.5, True])
def test_invalid_group(g):
    with pytest.raises(ValueError):
        golden(
            np.ones((1, 2), np.float16),
            np.ones((2, 1), np.int8),
            np.ones((2, 1), np.float32),
            g,
        )


def test_invalid_aux_batch():
    with pytest.raises(ValueError):
        golden(
            np.ones((1, 2), np.float16),
            np.ones((2, 1), np.int8),
            np.ones((1, 2, 1), np.float32),
            1,
        )


def test_catalog_unique_and_shapes():
    rows = catalog()
    assert len({r["name"] for r in rows}) == len(rows)
    assert sum(r["name"].startswith("m1_") for r in rows) == 20


@pytest.mark.parametrize(
    "kw",
    [
        {"dtype": 2},
        {"dtype": 3},
        {"fused_op_type": "gelu"},
        {"quant_offset": np.ones((1,), np.float32)},
        {
            "quant_scale": pack_quant_scale(np.ones((1,), np.float32)),
            "quant_offset": np.zeros((1,), np.float32),
        },
        {"quant_scale": np.ones((1,), np.float32)},
        {"quant_scale": pack_quant_scale(np.ones((1,), np.float32)), "dtype": 1},
        {"bias": np.ones((1, 1, 1), np.float16)},
        {"offset": np.ones((2, 1), np.float16)},
    ],
)
def test_invalid_optional_combinations(kw):
    with pytest.raises(ValueError):
        golden(
            np.ones((1, 2), np.float16),
            np.ones((2, 1), np.int8),
            np.ones((2, 1), np.float32),
            1,
            **kw,
        )


def test_int8_comparison_is_exact():
    assert not compare(np.array([1], np.int8), np.array([2], np.int8))["pass"]
