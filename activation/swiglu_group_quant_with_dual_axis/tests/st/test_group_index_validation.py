# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Group endpoint contract; device-error cases use a fresh process per input."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


INVALID_ENDS = [
    [-1, 65],
    [33, 17, 65],
    [66, 65],
    [64],
    [66],
    [-(2**63), 65],
    [2**63 - 1, 65],
    [33, 17] + [65] * 63,
]


def run_child(ends, h):
    import torch
    import torch_npu  # noqa: F401

    device = int(os.environ.get("SWIGLU_NPU_DEVICE", "0"))
    torch.npu.set_device(device)
    importlib.import_module(
        os.environ.get("SWIGLU_TORCH_PACKAGE", "cann_ops_nn_custom")
    )
    x = torch.randn((65, 2 * h), dtype=torch.float16, device=f"npu:{device}")
    groups = torch.tensor(ends, dtype=torch.int64, device=f"npu:{device}")
    torch.npu.synchronize()
    print("GROUP_INDEX_INPUT_READY", flush=True)
    try:
        torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
            x, group_index=groups, output_origin=True
        )
        torch.npu.synchronize()
    except RuntimeError as error:
        # A generic import/initialization/shape error must not satisfy this test.
        message = str(error).lower()
        if "507" in message and any(
            word in message for word in ("aicore", "aiv", "vector", "stream", "device")
        ):
            print(str(error), flush=True)
            print("GROUP_INDEX_DEVICE_ERROR", flush=True)
            os._exit(0)  # The failed device context must not be reused or finalized.
        raise
    raise AssertionError("invalid group_index completed without a device error")


@pytest.mark.skipif(
    os.environ.get("SWIGLU_RUN_DEVICE_ERROR_TESTS") != "1",
    reason="set SWIGLU_RUN_DEVICE_ERROR_TESTS=1 to run isolated device-trap cases",
)
@pytest.mark.parametrize("h", [96, 384, 16384])
@pytest.mark.parametrize("ends", INVALID_ENDS)
def test_invalid_group_index_reports_device_error(ends, h):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--child",
            json.dumps(ends),
            str(h),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GROUP_INDEX_INPUT_READY" in result.stdout
    assert "GROUP_INDEX_DEVICE_ERROR" in result.stdout


@pytest.mark.parametrize("h", [96, 384, 16384])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("with_weight", [False, True])
def test_empty_groups_preserve_valid_outputs(h, dtype_name, with_weight):
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    device = int(os.environ.get("SWIGLU_NPU_DEVICE", "0"))
    torch.npu.set_device(device)
    importlib.import_module(
        os.environ.get("SWIGLU_TORCH_PACKAGE", "cann_ops_nn_custom")
    )
    dtype = getattr(torch, dtype_name)
    generator = torch.Generator().manual_seed(20260921)
    x = torch.randn((65, 2 * h), generator=generator).to(dtype).to(f"npu:{device}")
    weight = torch.linspace(0.1, 1.1, 65).to(f"npu:{device}") if with_weight else None
    # 65 groups also covers the whole-group owner route for H=384/no weight.
    reference_ends = [17, 65]
    empty_ends = [0] * 31 + [17] * 32 + [65, 65]

    def invoke(ends):
        groups = torch.tensor(ends, dtype=torch.int64, device=f"npu:{device}")
        return torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
            x, weight=weight, group_index=groups, output_origin=True
        )

    reference = invoke(reference_ends)
    actual = invoke(empty_ends)
    for index in (0, 1, 2, 4):
        assert torch.equal(
            reference[index].cpu().view(torch.uint8),
            actual[index].cpu().view(torch.uint8),
        )
    # Compare only written scale2 lanes; empty groups and odd MX blocks leave padding.
    reference_scale = reference[3].cpu().view(torch.uint8)
    actual_scale = actual[3].cpu().view(torch.uint8)
    for reference_group, actual_group, start, end in [(0, 31, 0, 17), (1, 63, 17, 65)]:
        for block in range((end - start + 31) // 32):
            ref_row = start // 64 + reference_group + block // 2
            actual_row = start // 64 + actual_group + block // 2
            assert torch.equal(
                reference_scale[ref_row, :, block % 2],
                actual_scale[actual_row, :, block % 2],
            )


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--child":
        raise SystemExit("run with pytest; --child is for isolated device-error checks")
    run_child(json.loads(sys.argv[2]), int(sys.argv[3]))
