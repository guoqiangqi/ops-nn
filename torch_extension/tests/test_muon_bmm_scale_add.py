# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os

import numpy as np
import pytest
import torch
import torch_npu

import cann_ops_nn


RELATIVE_ERROR_THRESHOLD = 1e-3
BAD_POINT_RATIO_THRESHOLD = 1e-3
TYPICAL_SHAPES = [
    (1, 512, 4096),
    (1, 4096, 8192),
    (1, 1024, 32768),
    (1, 2048, 4096),
    (1, 4, 16384),
    (2, 4096, 4096),
    (2, 2048, 4096),
    (1, 512, 7168),
    (1, 4096, 24576),
    (1, 1024, 65536),
    (1, 3072, 7168),
    (1, 4, 28672),
    (2, 7168, 7168),
    (2, 3072, 7168),
]


def _make_shared_cpu_inputs():
    generator = torch.Generator(device="cpu").manual_seed(20260731)
    x1 = torch.randn((2, 16, 32), dtype=torch.float32, generator=generator).to(torch.bfloat16)
    x2 = torch.randn((2, 32, 24), dtype=torch.float32, generator=generator).to(torch.bfloat16)
    x3 = torch.randn((2, 16, 24), dtype=torch.float32, generator=generator).to(torch.bfloat16)
    return x1, x2, x3


def _make_shape_case_cpu_inputs(x1_shape, x2_shape, x3_shape, share_x2_x3, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x1 = torch.randn(x1_shape, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    x2 = torch.randn(x2_shape, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    if share_x2_x3:
        assert x2_shape == x3_shape
        x3 = x2.clone()
    else:
        x3 = torch.randn(x3_shape, dtype=torch.float32, generator=generator).to(torch.bfloat16)
    return x1, x2, x3


def _numpy_cpu_golden(x1, x2, x3, alpha, beta):
    x1_numpy = x1.float().numpy()
    x2_numpy = x2.float().numpy()
    x3_numpy = x3.float().numpy()
    golden = alpha * x3_numpy + beta * np.matmul(x1_numpy, x2_numpy)
    return torch.from_numpy(golden.astype(np.float32, copy=False)).to(torch.bfloat16)


def _assert_double_per_mille(actual, expected, case_name):
    actual_flat = actual.float().flatten()
    expected_flat = expected.float().flatten()
    abs_diff = (actual_flat - expected_flat).abs()
    expected_abs = expected_flat.abs()
    relative_error = torch.where(
        expected_abs == 0,
        torch.where(abs_diff == 0, 0.0, float("inf")),
        abs_diff / expected_abs,
    )
    bad_point_count = int(
        torch.count_nonzero(relative_error > RELATIVE_ERROR_THRESHOLD).item()
    )
    total_point_count = actual_flat.numel()
    bad_point_ratio = bad_point_count / total_point_count

    assert bad_point_ratio <= BAD_POINT_RATIO_THRESHOLD, (
        f"{case_name}: relative error > {RELATIVE_ERROR_THRESHOLD} at "
        f"{bad_point_count}/{total_point_count} points "
        f"({bad_point_ratio:.8f}), limit is {BAD_POINT_RATIO_THRESHOLD}"
    )

    print(
        case_name,
        "precision_pass=",
        True,
        "max_abs=",
        float(abs_diff.max()),
        "max_relative_error=",
        float(relative_error.max()),
        "bad_point_count=",
        bad_point_count,
        "total_point_count=",
        total_point_count,
        "bad_point_ratio=",
        bad_point_ratio,
    )


def test_muon_bmm_scale_add_meta():
    x1 = torch.empty((2, 16, 32), dtype=torch.bfloat16, device="meta")
    x2 = torch.empty((2, 32, 24), dtype=torch.bfloat16, device="meta")
    x3 = torch.empty((2, 16, 24), dtype=torch.bfloat16, device="meta")

    y = torch.ops.cann_ops_nn.muon_bmm_scale_add(x1, x2, x3)

    assert y.shape == (2, 16, 24)
    assert y.dtype == torch.bfloat16
    assert y.device.type == "meta"


def test_muon_bmm_scale_add_meta_rejects_invalid_shape():
    x1 = torch.empty((2, 16, 32), dtype=torch.bfloat16, device="meta")
    x2 = torch.empty((2, 31, 24), dtype=torch.bfloat16, device="meta")
    x3 = torch.empty((2, 16, 24), dtype=torch.bfloat16, device="meta")

    with pytest.raises(RuntimeError, match="K dimension"):
        torch.ops.cann_ops_nn.muon_bmm_scale_add(x1, x2, x3)


@pytest.mark.skipif(
    os.getenv("RUN_ASCEND950_TESTS") != "1",
    reason="set RUN_ASCEND950_TESTS=1 on an Ascend 950 system to run the device test",
)
def test_muon_bmm_scale_add_npu():
    torch_npu.npu.set_device(0)
    x1_cpu, x2_cpu, x3_cpu = _make_shared_cpu_inputs()
    x1 = x1_cpu.to("npu")
    x2 = x2_cpu.to("npu")
    x3 = x3_cpu.to("npu")
    alpha = 0.5
    beta = -1.25

    actual = torch.ops.cann_ops_nn.muon_bmm_scale_add(x1, x2, x3, alpha, beta=beta)
    expected = _numpy_cpu_golden(x1_cpu, x2_cpu, x3_cpu, alpha, beta)
    actual_default = torch.ops.cann_ops_nn.muon_bmm_scale_add(x1, x2, x3)
    expected_default = _numpy_cpu_golden(x1_cpu, x2_cpu, x3_cpu, 1.0, 1.0)

    actual_cpu = actual.cpu()
    actual_default_cpu = actual_default.cpu()

    _assert_double_per_mille(actual_cpu, expected, "explicit")
    _assert_double_per_mille(actual_default_cpu, expected_default, "default")


@pytest.mark.skipif(
    os.getenv("RUN_ASCEND950_TESTS") != "1",
    reason="set RUN_ASCEND950_TESTS=1 on an Ascend 950 system to run the device test",
)
@pytest.mark.parametrize(
    "shape_index,base_shape",
    list(enumerate(TYPICAL_SHAPES)),
    ids=[f"b{batch}_m{m}_k{k}" for batch, m, k in TYPICAL_SHAPES],
)
@pytest.mark.parametrize(
    "case_kind",
    ["square", "rectangular_shared_x2_x3"],
)
def test_muon_bmm_scale_add_npu_shape_cases(
    shape_index, base_shape, case_kind
):
    torch_npu.npu.set_device(0)
    batch, m, k = base_shape
    x1_shape = (batch, m, m)
    if case_kind == "square":
        x2_shape = (batch, m, m)
        x3_shape = (batch, m, m)
        share_x2_x3 = False
        seed = 20260732 + shape_index * 2
    else:
        x2_shape = (batch, m, k)
        x3_shape = (batch, m, k)
        share_x2_x3 = True
        seed = 20260733 + shape_index * 2

    x1_cpu, x2_cpu, x3_cpu = _make_shape_case_cpu_inputs(
        x1_shape, x2_shape, x3_shape, share_x2_x3, seed
    )
    x1 = x1_cpu.to("npu")
    x2 = x2_cpu.to("npu")
    x3 = x3_cpu.to("npu")
    alpha = 0.5
    beta = -1.25

    actual = torch.ops.cann_ops_nn.muon_bmm_scale_add(x1, x2, x3, alpha, beta=beta)
    expected = _numpy_cpu_golden(x1_cpu, x2_cpu, x3_cpu, alpha, beta)
    actual_cpu = actual.cpu()
    case_name = f"b{batch}_m{m}_k{k}_{case_kind}"
    _assert_double_per_mille(actual_cpu, expected, case_name)
