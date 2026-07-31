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
    torch.set_printoptions(profile="full", linewidth=200)
    print("input_shapes:", "x1=", tuple(x1.shape), "x2=", tuple(x2.shape), "x3=", tuple(x3.shape))
    print("output_shape:", tuple(actual.shape))
    print("explicit_npu_output:\n", actual_cpu)
    print("default_npu_output:\n", actual_default_cpu)
    print(
        "explicit:",
        "exact_equal=", torch.equal(actual_cpu, expected),
        "max_abs=", float((actual_cpu.float() - expected.float()).abs().max()),
    )
    print(
        "default:",
        "exact_equal=", torch.equal(actual_default_cpu, expected_default),
        "max_abs=", float((actual_default_cpu.float() - expected_default.float()).abs().max()),
    )

    torch.testing.assert_close(actual_cpu, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_default_cpu, expected_default, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    os.getenv("RUN_ASCEND950_TESTS") != "1",
    reason="set RUN_ASCEND950_TESTS=1 on an Ascend 950 system to run the device test",
)
@pytest.mark.parametrize(
    "case_name,x1_shape,x2_shape,x3_shape,share_x2_x3,seed",
    [
        ("square", (1, 512, 512), (1, 512, 512), (1, 512, 512), False, 20260732),
        ("rectangular_shared_x2_x3", (1, 512, 512), (1, 512, 4096), (1, 512, 4096), True, 20260733),
    ],
)
def test_muon_bmm_scale_add_npu_shape_cases(
    case_name, x1_shape, x2_shape, x3_shape, share_x2_x3, seed
):
    torch_npu.npu.set_device(0)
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
    rtol = 1e-2
    atol = 1e-2
    abs_diff = (actual_cpu.float() - expected.float()).abs()
    max_abs = float(abs_diff.max())
    exact_equal = torch.equal(actual_cpu, expected)
    actual_flat = actual_cpu.flatten()
    expected_flat = expected.flatten()
    mismatch_indices = torch.nonzero(actual_flat != expected_flat, as_tuple=False).flatten()
    mismatch_count = int(mismatch_indices.numel())
    normalized_error = abs_diff / (atol + rtol * expected.float().abs())
    print(
        case_name,
        "x1=",
        tuple(x1.shape),
        "x2=",
        tuple(x2.shape),
        "x3=",
        tuple(x3.shape),
        "output=",
        tuple(actual.shape),
        "max_abs=",
        max_abs,
        "exact_equal=",
        exact_equal,
        "mismatch_count=",
        mismatch_count,
        "max_normalized_error=",
        float(normalized_error.max()),
        "npu_sample=",
        actual_cpu.flatten()[:8].tolist(),
        "golden_sample=",
        expected.flatten()[:8].tolist(),
    )
    for flat_index in mismatch_indices.tolist():
        print(
            f"[{flat_index}] "
            f"[{actual_flat[flat_index].item()}] "
            f"[{expected_flat[flat_index].item()}]"
        )

    torch.testing.assert_close(actual_cpu, expected, rtol=rtol, atol=atol)
