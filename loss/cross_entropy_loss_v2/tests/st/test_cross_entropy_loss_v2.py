# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Ascend950 ST. Each test calls the registered ACLNN-backed NPU operators."""

import importlib
import importlib.util
import os
from pathlib import Path
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("NPU unavailable", allow_module_level=True)
package = os.environ.get("CE_TORCH_PACKAGE", "cann_ops_nn")
f = importlib.import_module(f"{package}.ops.loss.cross_entropy_loss_v2")
b = importlib.import_module(f"{package}.ops.loss.cross_entropy_loss_grad_v2")
spec = importlib.util.spec_from_file_location(
    "ce_golden", Path(__file__).parents[1] / "assets/golden.py"
)
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


@pytest.fixture(scope="module", autouse=True)
def device():
    torch.npu.set_device(int(os.environ.get("CE_TEST_DEVICE", "0")))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(3, 7), (65, 1024), (3, 32769), (8, 155648)])
def test_original_loss_bitwise_and_oracle(dtype, ids_dtype, shape):
    gen = torch.Generator().manual_seed(42)
    host = torch.randn(shape, generator=gen).to(dtype)
    labels = torch.randint(shape[1], (shape[0],), generator=gen, dtype=ids_dtype)
    x, target = host.npu(), labels.npu()
    loss, lse = f.cross_entropy_loss_v2(x, target)
    old_loss, *_ = torch_npu.npu_cross_entropy_loss(x, target, reduction="none")
    # View bytes, so signed zero and different floating representations cannot pass silently.
    assert torch.equal(
        loss.cpu().view(torch.int32), old_loss.float().cpu().view(torch.int32)
    )
    expected_loss, expected_lse = golden.reference(host, labels)
    tol = 2e-6 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 1e-2
    torch.testing.assert_close(loss.cpu(), expected_loss, atol=tol, rtol=tol)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=3e-6, rtol=2e-6)
    upstream = torch.randn(shape[0], generator=gen)
    dx = b.cross_entropy_loss_grad_v2(x, target, upstream.npu(), lse)
    _, _, expected = golden.reference(host, labels, upstream)
    torch.testing.assert_close(dx.cpu(), expected, atol=tol / 100, rtol=tol)
    assert loss.dtype == lse.dtype == torch.float32 and dx.dtype == dtype


@pytest.mark.parametrize("shape", [(0, 7), (2, 1), (4, 7), (2, 32769)])
def test_ignore_preallocation_and_exact_inplace(shape):
    torch.manual_seed(42)
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
    labels = torch.zeros(shape[0], device="npu", dtype=torch.int64)
    if shape[0]:
        labels[-1] = -100
    loss, lse = f.cross_entropy_loss_v2(x, labels)
    out_loss, out_lse = torch.empty_like(loss), torch.empty_like(lse)
    f.cross_entropy_loss_v2_out(x, labels, out_loss, out_lse)
    assert torch.equal(loss, out_loss) and torch.equal(lse, out_lse)
    upstream = torch.ones_like(loss)
    dx = b.cross_entropy_loss_grad_v2(x, labels, upstream, lse)
    copy = x.clone()
    b.cross_entropy_loss_grad_v2_out(copy, labels, upstream, lse, copy)
    assert torch.equal(dx, copy)
    if shape[0]:
        assert loss[-1] == 0 and not dx[-1].any()


def test_backward_uses_supplied_lse():
    x = torch.zeros(1, 7, device="npu")
    target = torch.tensor([1], device="npu")
    lse = torch.tensor([7.0], device="npu").log() + 1
    grad = torch.ones(1, device="npu")
    dx = b.cross_entropy_loss_grad_v2(x, target, grad, lse)
    expected = torch.exp(x - lse[:, None])
    expected[0, 1] -= 1
    torch.testing.assert_close(dx, expected, atol=1e-7, rtol=1e-6)


def test_large_labels_and_ignored_nan_upstream():
    x = torch.zeros(3, 7, device="npu")
    labels = torch.tensor([-100, 1 << 40, -1], device="npu")
    loss, lse = f.cross_entropy_loss_v2(x, labels)
    dx = b.cross_entropy_loss_grad_v2(
        x, labels, torch.full((3,), float("nan"), device="npu"), lse
    )
    assert loss[0] == 0 and not dx[0].any()
    assert torch.isnan(loss[1:]).all() and torch.isnan(dx[1:]).all()


def test_invalid_layout_dtype_and_overlap():
    x = torch.zeros(3, 7, device="npu")
    labels = torch.zeros(3, dtype=torch.long, device="npu")
    with pytest.raises(RuntimeError):
        f.cross_entropy_loss_v2(x.t(), labels)
    with pytest.raises(RuntimeError):
        f.cross_entropy_loss_v2(x, labels.float())
    buf = torch.empty(3, device="npu")
    with pytest.raises(RuntimeError):
        f.cross_entropy_loss_v2_out(x, labels, buf, buf)
    loss, lse = f.cross_entropy_loss_v2(x, labels)
    with pytest.raises(RuntimeError):
        b.cross_entropy_loss_grad_v2(x, labels, loss.half(), lse)


def test_nondefault_stream_and_meta():
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        x = torch.zeros(2, 7, device="npu")
        labels = torch.zeros(2, dtype=torch.long, device="npu")
        loss, lse = f.cross_entropy_loss_v2(x, labels)
        dx = b.cross_entropy_loss_grad_v2(x, labels, torch.ones_like(loss), lse)
    stream.synchronize()
    assert torch.isfinite(dx).all()
    mx, mt = (
        torch.empty(2, 7, device="meta"),
        torch.empty(2, dtype=torch.long, device="meta"),
    )
    ml, ms = f.cross_entropy_loss_v2(mx, mt)
    assert ml.shape == ms.shape == (2,) and ml.dtype == ms.dtype == torch.float32


def test_no_dense_logprob_allocation():
    x = torch.zeros(128, 155648, device="npu", dtype=torch.bfloat16)
    target = torch.zeros(128, device="npu", dtype=torch.int64)
    f.cross_entropy_loss_v2(x, target)  # Finish JIT before measuring.
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    loss, lse = f.cross_entropy_loss_v2(x, target)
    torch.npu.synchronize()
    extra = torch.npu.max_memory_allocated() - before
    assert extra < x.numel() * x.element_size(), (extra, x.numel() * x.element_size())
    assert loss.numel() + lse.numel() == 2 * x.shape[0]
