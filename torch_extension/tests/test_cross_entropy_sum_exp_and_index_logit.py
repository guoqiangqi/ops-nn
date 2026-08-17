# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib

import pytest
import torch


def _npu_available():
    try:
        importlib.import_module("torch_npu")

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def _load_cann_ops_nn():
    importlib.import_module("cann_ops_nn")


def _call_op(
    vocab_parallel_logits, target, global_logits_max, vocab_start_index, vocab_end_index
):
    return torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit(
        vocab_parallel_logits,
        target,
        global_logits_max,
        vocab_start_index,
        vocab_end_index,
    )


def _cpu_golden(
    vocab_parallel_logits, target, global_logits_max, vocab_start_index, vocab_end_index
):
    """CPU golden，使用 FP64 计算以保证精度。"""
    logits = vocab_parallel_logits.double()
    gmax = global_logits_max.double()
    tgt = target

    logits_shape = logits.shape
    target_shape = tgt.shape
    v_local = logits_shape[-1]

    predicted_logits = torch.zeros(target_shape, dtype=torch.float32)
    sum_exp_logits = torch.zeros(target_shape, dtype=torch.float32)
    exp_logits = torch.zeros(logits_shape, dtype=torch.float32)
    target_offset = torch.zeros(target_shape, dtype=torch.int32)
    target_mask = torch.ones(target_shape, dtype=torch.int32)

    # Flatten to 2D for easier processing
    if len(logits_shape) == 3:
        N = logits_shape[0] * logits_shape[1]
    else:
        N, _ = logits_shape
    logits_2d = logits.reshape(N, v_local)
    gmax_1d = gmax.reshape(N)
    tgt_1d = tgt.reshape(N)

    for i in range(N):
        t = int(tgt_1d[i])
        gm = gmax_1d[i]

        if vocab_start_index <= t < vocab_end_index:
            target_mask.reshape(N)[i] = 0
            offset = t - vocab_start_index
            target_offset.reshape(N)[i] = offset
            predicted_logits.reshape(N)[i] = logits_2d[i, offset] - gm
        else:
            target_mask.reshape(N)[i] = 1
            target_offset.reshape(N)[i] = 0
            predicted_logits.reshape(N)[i] = 0.0

        shifted = logits_2d[i, :] - gm
        exp_vals = torch.exp(shifted)
        exp_logits.reshape(N, v_local)[i, :] = exp_vals.float()
        sum_exp_logits.reshape(N)[i] = exp_vals.sum().float()

    return predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask


_REQUIRED_SCHEMA_FRAGMENTS = (
    "cross_entropy_sum_exp_and_index_logit",
    "Tensor vocab_parallel_logits",
    "Tensor target",
    "Tensor global_logits_max",
    "int vocab_start_index",
    "int vocab_end_index",
    "(Tensor, Tensor, Tensor, Tensor, Tensor)",
)


def test_op_registered():
    _load_cann_ops_nn()

    assert hasattr(torch.ops.cann_ops_nn, "cross_entropy_sum_exp_and_index_logit"), (
        "dispatcher must expose cross_entropy_sum_exp_and_index_logit"
    )


def test_dispatcher_schema_matches_contract():
    _load_cann_ops_nn()

    schema = str(
        torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit.default._schema
    )
    missing = [f for f in _REQUIRED_SCHEMA_FRAGMENTS if f not in schema]
    assert not missing, (
        f"schema missing required fragments {missing!r}; full schema: {schema}"
    )


def test_meta_shapes_and_dtypes():
    _load_cann_ops_nn()

    vocab_parallel_logits = torch.empty((16, 2048), dtype=torch.float16, device="meta")
    target = torch.empty((16,), dtype=torch.int32, device="meta")
    global_logits_max = torch.empty((16,), dtype=torch.float16, device="meta")

    predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask = _call_op(
        vocab_parallel_logits, target, global_logits_max, 0, 2048
    )

    assert predicted_logits.shape == (16,)
    assert predicted_logits.dtype == torch.float32
    assert sum_exp_logits.shape == (16,)
    assert sum_exp_logits.dtype == torch.float32
    assert exp_logits.shape == (16, 2048)
    assert exp_logits.dtype == torch.float32
    assert target_offset.shape == (16,)
    assert target_offset.dtype == torch.int32
    assert target_mask.shape == (16,)
    assert target_mask.dtype == torch.int32


def test_meta_3d_input():
    _load_cann_ops_nn()

    vocab_parallel_logits = torch.empty(
        (8, 4, 4096), dtype=torch.bfloat16, device="meta"
    )
    target = torch.empty((8, 4), dtype=torch.int32, device="meta")
    global_logits_max = torch.empty((8, 4), dtype=torch.bfloat16, device="meta")

    predicted_logits, sum_exp_logits, exp_logits, target_offset, target_mask = _call_op(
        vocab_parallel_logits, target, global_logits_max, 0, 4096
    )

    assert predicted_logits.shape == (8, 4)
    assert predicted_logits.dtype == torch.float32
    assert exp_logits.shape == (8, 4, 4096)
    assert target_offset.shape == (8, 4)
    assert target_offset.dtype == torch.int32


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_eager_fp32_2d_accuracy():
    _load_cann_ops_nn()

    torch.manual_seed(42)
    N, V_local = 128, 2048
    vocab_start, vocab_end = 1000, 1000 + V_local

    vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.float32).npu()
    target = torch.randint(0, 50000, (N,), dtype=torch.int32)
    # 保证部分 target 在当前 rank，部分越界
    target[:32] = torch.randint(vocab_start, vocab_end, (32,))
    target = target.npu()
    global_logits_max = torch.max(vocab_parallel_logits, dim=-1).values

    pred_npu, sum_npu, exp_npu, off_npu, mask_npu = _call_op(
        vocab_parallel_logits, target, global_logits_max, vocab_start, vocab_end
    )
    pred_npu, sum_npu, exp_npu, off_npu, mask_npu = (
        pred_npu.cpu(),
        sum_npu.cpu(),
        exp_npu.cpu(),
        off_npu.cpu(),
        mask_npu.cpu(),
    )

    pred_cpu, sum_cpu, exp_cpu, off_cpu, mask_cpu = _cpu_golden(
        vocab_parallel_logits.cpu(),
        target.cpu(),
        global_logits_max.cpu(),
        vocab_start,
        vocab_end,
    )

    assert torch.allclose(pred_npu, pred_cpu, rtol=1e-5, atol=1e-5)
    assert torch.allclose(sum_npu, sum_cpu, rtol=1e-5, atol=1e-5)
    assert torch.allclose(exp_npu, exp_cpu, rtol=1e-5, atol=1e-5)
    assert torch.equal(off_npu, off_cpu)
    assert torch.equal(mask_npu, mask_cpu)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_eager_bf16_3d_accuracy():
    _load_cann_ops_nn()

    torch.manual_seed(123)
    S, B, V_local = 32, 16, 4096
    vocab_start, vocab_end = 2000, 2000 + V_local

    vocab_parallel_logits = torch.randn(S, B, V_local, dtype=torch.float32).npu()
    target = torch.randint(0, 50000, (S, B), dtype=torch.int32)
    target[:8, :8] = torch.randint(vocab_start, vocab_end, (8, 8))
    target = target.npu()
    global_logits_max = torch.max(vocab_parallel_logits, dim=-1).values

    pred_npu, sum_npu, exp_npu, off_npu, mask_npu = _call_op(
        vocab_parallel_logits.bfloat16(),
        target,
        global_logits_max.bfloat16(),
        vocab_start,
        vocab_end,
    )
    pred_npu, sum_npu, exp_npu, off_npu, mask_npu = (
        pred_npu.cpu(),
        sum_npu.cpu(),
        exp_npu.cpu(),
        off_npu.cpu(),
        mask_npu.cpu(),
    )

    pred_cpu, sum_cpu, exp_cpu, off_cpu, mask_cpu = _cpu_golden(
        vocab_parallel_logits.cpu(),
        target.cpu(),
        global_logits_max.cpu(),
        vocab_start,
        vocab_end,
    )

    # BF16 输入精度放宽
    assert torch.allclose(pred_npu, pred_cpu, rtol=1e-2, atol=1e-2)
    assert torch.allclose(sum_npu, sum_cpu, rtol=1e-2, atol=1e-2)
    assert torch.allclose(exp_npu, exp_cpu, rtol=1e-2, atol=1e-2)
    assert torch.equal(off_npu, off_cpu)
    assert torch.equal(mask_npu, mask_cpu)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_eager_all_targets_out_of_range():
    _load_cann_ops_nn()

    torch.manual_seed(789)
    N, V_local = 64, 1024
    vocab_start, vocab_end = 5000, 5000 + V_local

    vocab_parallel_logits = torch.randn(N, V_local, dtype=torch.float32).npu()
    target = torch.randint(0, vocab_start, (N,), dtype=torch.int32).npu()
    global_logits_max = torch.max(vocab_parallel_logits, dim=-1).values

    pred_npu, sum_npu, exp_npu, off_npu, mask_npu = _call_op(
        vocab_parallel_logits, target, global_logits_max, vocab_start, vocab_end
    )

    assert torch.all(pred_npu.cpu() == 0.0)
    assert torch.all(mask_npu.cpu() == 1)
    assert torch.all(off_npu.cpu() == 0)
