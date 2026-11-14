# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""NPU precision against an independent FP32 token recurrence."""

import pytest
import torch
import torch.nn.functional as F
from _samples_path import load_sample

pytestmark = pytest.mark.npu
D = 128
TOL = 5e-3


def make_inputs(lengths, heads, query_heads, gate_strength, seed=20261110, chunk_size=32):
    gen = torch.Generator().manual_seed(seed)
    batch, length = len(lengths), max(lengths)
    q, k = [F.normalize(torch.randn(batch, query_heads, length, D, generator=gen), dim=-1).to(torch.bfloat16)
            for _ in range(2)]
    v = torch.randn(batch, heads, length, D, generator=gen).to(torch.bfloat16)
    gate = -torch.rand(batch, heads, length, D, generator=gen) * gate_strength
    beta = torch.sigmoid(torch.randn(batch, heads, length, generator=gen))
    state = torch.randn(batch, heads, D, D, generator=gen) * .05
    prefix = torch.empty_like(gate)
    for b, valid in enumerate(lengths):
        for begin in range(0, valid, chunk_size):
            prefix[b, :, begin:min(begin + chunk_size, valid)] = gate[b, :, begin:min(begin + chunk_size, valid)].cumsum(1)
    return q, k, v, gate, prefix, beta, state


def reference(q, k, v, gate, beta, initial, lengths, *, scale=D**-.5):
    """Independent FP32 C32 block recurrence; no implementation dtype emulation."""
    heads = v.shape[1]
    repeat = heads // q.shape[1]
    q = (q.float() * scale).repeat_interleave(repeat, 1)
    k = k.float().repeat_interleave(repeat, 1)
    values = v.float()
    output = torch.zeros_like(v)
    state = initial.float().clone()
    for batch, length in enumerate(lengths):
        current = state[batch]
        for start in range(0, length, 32):
            stop = min(start + 32, length)
            rows = stop - start
            prefix = gate[batch, :, start:stop].float().cumsum(1)
            query = q[batch, :, start:stop]
            key = k[batch, :, start:stop]
            weight = beta[batch, :, start:stop].float()
            lower = torch.ones(rows, rows, dtype=torch.bool).tril()
            differences = prefix[:, :, None, :] - prefix[:, None, :, :]
            decay = torch.exp(torch.where(lower[None, :, :, None], differences, -torch.inf))
            kk = (key[:, :, None, :] * key[:, None, :, :] * decay).sum(-1)
            qk = (query[:, :, None, :] * key[:, None, :, :] * decay).sum(-1)
            system = torch.eye(rows)[None] + (kk * weight[:, :, None]).tril(-1)
            key_state = torch.einsum('ntd,nvd->ntv', key * prefix.exp(), current)
            right = weight[:, :, None] * (values[batch, :, start:stop] - key_state)
            delta = torch.linalg.solve_triangular(system, right, upper=False, unitriangular=True)
            previous = torch.einsum('ntd,nvd->ntv', query * prefix.exp(), current)
            output[batch, :, start:stop] = (previous + qk @ delta).to(v.dtype)
            restored_key = key * torch.exp(prefix[:, -1:, :] - prefix)
            current = current * prefix[:, -1, :].exp()[:, None, :] + torch.einsum('ntv,ntd->nvd', delta, restored_key)
        state[batch] = current
    return output, state


def storage(x, layout, lengths):
    if layout == 'BNSD':
        return x.contiguous()
    if layout == 'BSND':
        return x.transpose(1, 2).contiguous()
    return torch.cat([x[b, :, :length].transpose(0, 1) for b, length in enumerate(lengths)], dim=0).contiguous()


def clear_l2():
    torch.empty(1 << 30, dtype=torch.uint8, device='npu').fill_(137)
    torch.npu.synchronize()


@pytest.mark.parametrize('layout,lengths,heads,query_heads,strength', [
    ('BNSD', [1], 5, 5, 1.),
    ('BSND', [31], 1, 1, 1.),
    ('BSND', [32], 1, 1, 1.),
    ('BSND', [33], 1, 1, 1.),
    ('BNSD', [64], 2, 2, 1.),
    ('BSND', [65], 2, 2, 1.),
    ('BSND', [129], 6, 6, 0.),
    ('BSND', [577, 577], 12, 6, .001),
    ('BNSD', [17, 97], 3, 3, 5.),
    ('TND', [1, 31, 33, 65], 3, 1, 1.),
])
@pytest.mark.parametrize('chunk_size', [32, 64])
def test_chunk_flash_kda_precision(layout, lengths, heads, query_heads, strength, chunk_size):
    import torch_npu  # noqa: F401
    torch.npu.set_device(0)
    module = load_sample('chunk_flash_kda/chunk_flash_kda.py')
    metadata_module = load_sample('chunk_flash_kda/chunk_flash_kda_metadata.py')
    q, k, v, gate, prefix, beta, state = make_inputs(lengths, heads, query_heads, strength, chunk_size=chunk_size)
    scale = .2 if chunk_size == 64 else D**-.5
    expected, expected_state = reference(q, k, v, gate, beta, state, lengths, scale=scale)
    q, k, v, prefix, beta = [storage(x, layout, lengths).to('npu') for x in (q, k, v, prefix, beta)]
    state_npu = state.to('npu')
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32).to('npu')
    metadata = metadata_module.chunk_flash_kda_metadata(q, v, state_npu, layout,
        cu if layout == 'TND' or len(set(lengths)) != 1 else None, chunk_size=chunk_size)
    clear_l2()
    out, final = module.chunk_flash_kda(q, k, v, prefix, beta, state_npu, layout, metadata, scale=scale, chunk_size=chunk_size)
    torch.npu.synchronize()
    expected = storage(expected, layout, lengths)
    if layout == 'TND':
        torch.testing.assert_close(out.cpu(), expected, atol=TOL, rtol=TOL)
    else:
        for b, valid in enumerate(lengths):
            actual = out[b, :, :valid] if layout == 'BNSD' else out[b, :valid]
            target = expected[b, :, :valid] if layout == 'BNSD' else expected[b, :valid]
            torch.testing.assert_close(actual.cpu(), target, atol=TOL, rtol=TOL)
    torch.testing.assert_close(final.cpu(), expected_state, atol=TOL, rtol=TOL)
    torch.testing.assert_close(state_npu.cpu(), state, atol=0, rtol=0)


def test_smaller_core_quota_uses_same_binary(monkeypatch):
    import torch_npu  # noqa: F401
    torch.npu.set_device(0)
    module = load_sample('chunk_flash_kda/chunk_flash_kda.py')
    metadata_module = load_sample('chunk_flash_kda/chunk_flash_kda_metadata.py')
    q, k, v, _, g, beta, state = make_inputs([129], 6, 6, .2)
    q, k, v, g, beta, state = [x.to('npu') for x in (q, k, v, g, beta, state)]
    metadata = metadata_module.chunk_flash_kda_metadata(q, v, state, 'BNSD')
    clear_l2()
    expected = module.chunk_flash_kda(q, k, v, g, beta, state, 'BNSD', metadata, scale=D**-.5)
    torch.npu.synchronize()
    provider = module._compile_chunk_flash_kda()._so_path
    cores = min(28, metadata_module._device_block_num(q))
    monkeypatch.setattr(metadata_module, '_device_block_num', lambda ref: cores)
    monkeypatch.setattr(module, '_device_block_num', lambda ref: cores)
    metadata = metadata_module.chunk_flash_kda_metadata(q, v, state, 'BNSD')
    clear_l2()
    actual = module.chunk_flash_kda(q, k, v, g, beta, state, 'BNSD', metadata, scale=D**-.5)
    torch.npu.synchronize()
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=TOL, rtol=TOL)
    assert module._compile_chunk_flash_kda()._so_path == provider
