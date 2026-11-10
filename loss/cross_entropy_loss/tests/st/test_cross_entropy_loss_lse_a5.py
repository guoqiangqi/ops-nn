# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A5 original-interface extension; requires a matching rebuilt torch_npu.

An isolated validation bridge can be selected with CE_TEST_ADAPTER; it must
provide forward/backward functions with the same Python arguments.
"""

import importlib
import os
import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend950"
)


@pytest.fixture(scope="module")
def ops():
    name = os.getenv("CE_TEST_ADAPTER")
    if name:
        mod = importlib.import_module(name)
        return mod.forward, mod.backward
    schema = str(torch.ops.npu.npu_cross_entropy_loss.default._schema)
    if "return_lse" not in schema:
        pytest.skip("requires the matching op-plugin CE interface extension")
    return torch_npu.npu_cross_entropy_loss, torch_npu.npu_cross_entropy_loss_backward


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(0, 7), (1, 1), (3, 7), (5, 8201), (2, 32769)])
def test_lse_modes_and_backward(ops, dtype, ids_dtype, shape):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=dtype).npu()
    labels = torch.randint(shape[1], (shape[0],), dtype=ids_dtype).npu()
    if shape[0] > 1:
        labels[0] = -100
    before = x.clone()
    cpu = x.cpu().double()
    y = labels.cpu().long()
    true_lse = cpu.logsumexp(-1)
    true_loss = true_lse - cpu.gather(1, y.clamp_min(0)[:, None]).squeeze(1)
    true_loss[y == -100] = 0
    for emit_log, emit_lse in [(False, True), (True, True), (False, False)]:
        loss, lp, z, lse = ops[0](
            x, labels, reduction="none", return_log_prob=emit_log, return_lse=emit_lse
        )
        assert loss.dtype == torch.float32
        torch.testing.assert_close(loss.cpu().double(), true_loss, rtol=0, atol=1e-4)
        assert lp.shape == (shape if emit_log else (0,))
        assert z.numel() == 0
        assert lse.shape == ((shape[0],) if emit_lse else (0,))
        if emit_log:
            torch.testing.assert_close(
                lp.cpu(), (cpu - true_lse[:, None]).to(dtype), rtol=0.01, atol=1e-6
            )
        if emit_lse:
            torch.testing.assert_close(lse.cpu().double(), true_lse, rtol=0, atol=1e-4)
            upstream = torch.full((shape[0],), 0.25, device="npu", dtype=torch.float32)
            dx = ops[1](
                upstream,
                x,
                labels,
                lse_for_zloss=lse,
                reduction="none",
                input_is_log_prob=False,
            )
            expected = (cpu - lse.cpu().double()[:, None]).exp()
            expected[torch.arange(shape[0]), y.clamp_min(0)] -= 1
            expected *= 0.25
            expected[y == -100] = 0
            torch.testing.assert_close(
                dx.cpu(),
                expected.to(dtype),
                rtol=1e-4 if dtype == torch.float32 else 0.01,
                atol=1e-7,
            )
        assert torch.equal(x, before)


@pytest.mark.parametrize("rows", [128, 512])
def test_training_vocabulary(ops, rows):
    torch.manual_seed(42)
    x = torch.randn(rows, 155648, dtype=torch.bfloat16, device="npu")
    y = torch.randint(155648, (rows,), device="npu")
    loss, _, _, lse = ops[0](
        x, y, reduction="none", return_log_prob=False, return_lse=True
    )
    upstream = torch.full_like(loss, 1 / rows)
    dx = ops[1](
        upstream, x, y, lse_for_zloss=lse, reduction="none", input_is_log_prob=False
    )
    cpu = x.cpu().float()
    expected_lse = cpu.logsumexp(-1)
    expected_loss = expected_lse - cpu.gather(1, y.cpu()[:, None]).squeeze(1)
    torch.testing.assert_close(loss.cpu(), expected_loss, rtol=0, atol=1e-4)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=0, atol=1e-4)
    assert torch.isfinite(dx).all()


def test_backward_consumes_given_lse_and_ignores_nan(ops):
    x = torch.tensor([[0.2, 0.7, -0.1], [1, 0, -1]], dtype=torch.bfloat16, device="npu")
    y = torch.tensor([1, -100], device="npu")
    up = torch.tensor([0.5, float("nan")], device="npu")
    lse = (x.float().logsumexp(-1) + 0.75).contiguous()
    dx = ops[1](up, x, y, lse_for_zloss=lse, reduction="none", input_is_log_prob=False)
    expected = (x.cpu().double() - lse.cpu().double()[:, None]).exp()
    expected[0, 1] -= 1
    expected[0] *= 0.5
    expected[1] = 0
    torch.testing.assert_close(dx.cpu(), expected.to(x.dtype), rtol=0.01, atol=1e-6)


@pytest.mark.parametrize(
    "kwargs", [{"reduction": "mean"}, {"label_smoothing": 0.1}, {"return_zloss": True}]
)
def test_reject_unsupported_new_modes(ops, kwargs):
    x = torch.randn(2, 7, device="npu", dtype=torch.bfloat16)
    y = torch.tensor([1, 2], device="npu")
    options = dict(reduction="none", return_log_prob=False, return_lse=True)
    options.update(kwargs)
    with pytest.raises(RuntimeError):
        ops[0](x, y, **options)
