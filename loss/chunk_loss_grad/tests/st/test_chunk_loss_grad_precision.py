# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Multi-input adaptation of test_op_precision_aclnn_template.py.template.

Retains the official FP16/BF16 mixed tolerances and dual thresholds.
All tested operator calls use torch.ops.npu + EXEC_NPU_CMD.
"""

import json
import os
from pathlib import Path
import pytest
import torch
from precision_cases import CASES, Case, inputs, golden
from precision_metrics import _judge, MAX_ABS_ERROR_LIMIT, REQUIRED_MATCHED_RATIO

ROOT = Path(__file__).resolve().parents[2]
assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), "Select an NPU explicitly"
torch.ops.load_library(
    str(
        Path(__file__).resolve().parents[2]
        / "pytorch/build/libchunk_loss_grad_torch.so"
    )
)
torch.set_num_threads(1)
RESULTS = Path(
    os.environ.get(
        "CHUNKLOSS_PRECISION_RESULTS",
        ROOT / "outputs/migration/precision_results.jsonl",
    )
)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_precision(case):
    args = inputs(case)
    reference = golden(args)
    actual_npu = torch.ops.npu.chunk_loss_grad(*(t.npu() for t in args))
    torch.npu.synchronize()
    actual = actual_npu.cpu()
    ratio, error = _judge(actual, reference, case.dtype)
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    record = dict(
        case=case.id,
        shape=list(args[0].shape) + [args[1].shape[0]],
        matched_ratio=ratio,
        max_abs=error,
        finite=finite,
        reference_max_abs=float(reference.abs().max()),
        passed=finite
        and ratio >= REQUIRED_MATCHED_RATIO
        and error <= MAX_ABS_ERROR_LIMIT[case.dtype],
    )
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(record, flush=True)
    assert actual.shape == args[1].shape and actual.dtype == case.dtype
    assert record["passed"], record


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_determinism(dtype):
    args = tuple(t.npu() for t in inputs(Case("random", dtype, (129, 17, 257))))
    outputs = [torch.ops.npu.chunk_loss_grad(*args).cpu() for _ in range(3)]
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])


@pytest.mark.parametrize(
    "invalid", ["noncontiguous", "label_dtype", "alpha_shape", "hidden_dtype"]
)
def test_reject_invalid(invalid):
    args = list(inputs(Case("random", torch.float16)))
    if invalid == "noncontiguous":
        args[0] = args[0].T.contiguous().T
    if invalid == "label_dtype":
        args[2] = args[2].to(torch.int32)
    if invalid == "alpha_shape":
        args[3] = torch.ones(2)
    if invalid == "hidden_dtype":
        args[0] = args[0].float()
    with pytest.raises(RuntimeError):
        torch.ops.npu.chunk_loss_grad(*(t.npu() for t in args))
