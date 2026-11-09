# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Independent recipe-style precision reference for the Prefill Prolog."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from _samples_path import load_sample

TOL = 5e-3
D = 128
C = 64
pytestmark = pytest.mark.npu


@dataclasses.dataclass
class Inputs:
    x: torch.Tensor
    qkv: torch.Tensor
    fa: torch.Tensor
    fb: torch.Tensor
    beta: torch.Tensor
    weight: torch.Tensor
    state: torch.Tensor
    A_log: torch.Tensor
    bias: torch.Tensor
    indices: torch.Tensor
    initial: torch.Tensor
    cu: torch.Tensor | None = None
    lower_bound: float = -1.0

    def to(self, device):
        return Inputs(**{field.name: getattr(self, field.name).to(device)
            if isinstance(getattr(self, field.name), torch.Tensor) else getattr(self, field.name)
            for field in dataclasses.fields(self)})


def make_inputs(batch, sequence, heads, hidden=256, *, lengths=None, seed=20261110, initial=True, cache_length=3):
    gen = torch.Generator().manual_seed(seed)
    def rand(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)
    x_shape = (batch, sequence, hidden) if lengths is None else (sum(lengths), hidden)
    return Inputs(
        x=rand(x_shape), qkv=rand((3 * heads * D, hidden), hidden**-0.5),
        fa=rand((D, hidden), hidden**-0.5), fb=rand((heads * D, D), D**-0.5),
        beta=rand((heads, hidden), hidden**-0.5), weight=rand((4, 3 * heads * D), .2),
        state=rand((batch + 1, cache_length, 3 * heads * D), .1),
        A_log=torch.linspace(-1, .5, heads, dtype=torch.float32),
        bias=rand((heads, D), .2, torch.float32),
        indices=torch.arange(1, batch + 1, dtype=torch.int32),
        initial=torch.full((batch,), int(initial), dtype=torch.int32),
        cu=None if lengths is None else torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32))


def reference(inputs):
    """BF16 Linear handoffs, FP32 causal Conv/SiLU, then FlashKDA preprocessing."""
    a = inputs.to('cpu')
    heads = a.A_log.numel()
    x = a.x.reshape(-1, a.x.shape[-1]).float()
    raw = F.linear(x, a.qkv.float()).to(torch.bfloat16)
    fa = F.linear(x, a.fa.float()).to(torch.bfloat16)
    g_raw = F.linear(fa.float(), a.fb.float()).to(torch.bfloat16).view(-1, heads, D)
    b_raw = F.linear(x, a.beta.float()).to(torch.bfloat16)
    beta = torch.sigmoid(b_raw.float())
    gate = a.lower_bound * torch.sigmoid(torch.exp(a.A_log)[None, :, None] * (g_raw.float() + a.bias))
    bounds = a.cu.tolist() if a.cu is not None else list(range(0, x.shape[0] + 1, a.x.shape[1]))
    result = torch.empty_like(raw)
    g = torch.empty_like(gate)
    state = a.state.clone()
    for request, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        length = end - begin
        if not length:
            continue
        slot = int(a.indices[request])
        history = a.state[slot, :3] if a.initial[request] else torch.zeros_like(a.state[slot, :3])
        padded = torch.cat((history, raw[begin:end])).float()
        accumulator = padded[0:length] * a.weight[0].float()
        for tap in range(1, 4):
            accumulator = accumulator + padded[tap:tap + length] * a.weight[tap].float()
        result[begin:end] = F.silu(accumulator).to(torch.bfloat16)
        saved_rows = min(state.shape[1], padded.shape[0])
        state[slot, -saved_rows:] = padded[-saved_rows:].to(torch.bfloat16)
        for chunk in range(begin, end, C):
            stop = min(chunk + C, end)
            g[chunk:stop] = gate[chunk:stop].cumsum(0)
    q, k, v = (part.view(-1, heads, D) for part in result.split(heads * D, dim=-1))
    q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    shape = (*a.x.shape[:-1], heads, D)
    return q.reshape(shape), k.reshape(shape), v.reshape(shape), g.reshape(shape), beta.reshape(shape[:-1]), state


def call(inputs, metadata=None):
    module = load_sample('kda_prolog/kda_prolog.py')
    meta_module = load_sample('kda_prolog/kda_prolog_metadata.py')
    if metadata is None:
        metadata = meta_module.kda_prolog_metadata(inputs.x, inputs.qkv, inputs.state,
            inputs.cu, inputs.indices, inputs.initial)
    return module.kda_prolog(inputs.x, inputs.qkv, inputs.fa, inputs.fb, inputs.beta,
        inputs.weight, inputs.state, inputs.A_log, inputs.bias, inputs.lower_bound,
        metadata, inputs.cu)


@pytest.mark.parametrize('batch,sequence,heads,lengths', [
    (1, 1, 1, None), (2, 127, 3, None), (2, 257, 12, None),
    (3, 0, 5, (1, 64, 130)), (4, 0, 6, (0, 1, 0, 257)),
])
@pytest.mark.parametrize('initial', [False, True])
def test_prolog_matches_independent_recipe_reference(batch, sequence, heads, lengths, initial):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend NPU is unavailable')
    cpu = make_inputs(batch, sequence, heads, lengths=lengths, initial=initial)
    expected = reference(cpu)
    actual = call(cpu.to('npu'))
    torch.npu.synchronize()
    for name, observed, golden in zip(('q', 'k', 'v', 'g_cumsum', 'beta', 'conv_state'), actual, expected):
        assert torch.isfinite(observed).all(), name
        torch.testing.assert_close(observed.cpu().float(), golden.float(), atol=TOL, rtol=TOL,
                                   msg=lambda msg: f'{name}: {msg}')


def test_prepared_flash_kda_preserves_output_and_final_state():
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend NPU is unavailable')
    inputs = make_inputs(1, 129, 6).to('npu')
    q, k, v, g, beta, _ = call(inputs)
    consumer = load_sample('flash_kda/flash_kda_prepared.py')
    initial = torch.randn(1, 6, D, D, dtype=torch.float32, device='npu') * .1
    metadata = consumer.flash_kda_prepared_metadata(q, v, initial, 'BSND')
    output, final = consumer.flash_kda_prepared(q, k, v, g, beta, D**-0.5, initial, 'BSND', metadata)
    # Recurrence is independent of FlashKDA's inverse/tiling implementation.
    q_cpu, k_cpu, v_cpu, g_cpu, beta_cpu = (t.cpu().float() for t in (q, k, v, g, beta))
    # Public FlashKDA state is [Dv,Dk]; the scalar recurrence below uses [Dk,Dv].
    state = initial.cpu().transpose(-1, -2).contiguous()
    expected = torch.empty_like(q_cpu)
    for token in range(q.shape[1]):
        current = g_cpu[:, token]
        gate = current if token % C == 0 else current - g_cpu[:, token - 1]
        state = state * gate.exp().unsqueeze(-1)
        prediction = (state * k_cpu[:, token].unsqueeze(-1)).sum(-2)
        delta = beta_cpu[:, token].unsqueeze(-1) * (v_cpu[:, token] - prediction)
        state = state + k_cpu[:, token].unsqueeze(-1) * delta.unsqueeze(-2)
        expected[:, token] = (state * q_cpu[:, token].unsqueeze(-1)).sum(-2) * D**-0.5
    torch.testing.assert_close(output.cpu().float(), expected, atol=TOL, rtol=TOL)
    torch.testing.assert_close(final.cpu(), state.transpose(-1, -2).contiguous(), atol=TOL, rtol=TOL)


@pytest.mark.parametrize('sequence,cache_length', [(1, 5), (2, 11), (7, 11), (129, 5)])
@pytest.mark.parametrize('initial', [False, True])
def test_prolog_updates_native_conv_cache_window(sequence, cache_length, initial):
    pytest.importorskip('torch_npu')
    inputs = make_inputs(1, sequence, 3, initial=initial, cache_length=cache_length)
    golden = reference(inputs)
    actual = call(inputs.to('npu'))
    torch.npu.synchronize()
    for observed, expected in zip(actual, golden):
        torch.testing.assert_close(observed.cpu().float(), expected.float(), atol=TOL, rtol=TOL)


@pytest.mark.parametrize('hidden,heads', [(512, 12), (768, 5), (1024, 24)])
def test_prolog_multiple_k_panels_and_stream_quota(hidden, heads):
    pytest.importorskip('torch_npu')
    inputs = make_inputs(2, 129, heads, hidden=hidden)
    golden = reference(inputs)
    device_inputs = inputs.to('npu')
    properties = torch.npu.get_device_properties(device_inputs.x.device)
    cores = min(28, int(properties.cube_core_num), int(properties.vector_core_num) // 2)
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=cores, vector_num=2 * cores)
    try:
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            actual = call(device_inputs)
        stream.synchronize()
        for observed, expected in zip(actual, golden):
            torch.testing.assert_close(observed.cpu().float(), expected.float(), atol=TOL, rtol=TOL)
    finally:
        torch.npu.reset_stream_limit(stream)


@pytest.mark.parametrize('invalid', ['length', 'duplicate_cache', 'initial_flag'])
def test_invalid_device_metadata_guards_conv_cache(invalid):
    pytest.importorskip('torch_npu')
    cpu = make_inputs(2, 0, 3, lengths=(63, 65))
    if invalid == 'length':
        cpu.cu[1] = 129
    elif invalid == 'duplicate_cache':
        cpu.indices[1] = cpu.indices[0]
    else:
        cpu.initial[0] = 2
    inputs = cpu.to('npu')
    metadata_module = load_sample('kda_prolog/kda_prolog_metadata.py')
    metadata = metadata_module.kda_prolog_metadata(inputs.x, inputs.qkv, inputs.state,
        inputs.cu, inputs.indices, inputs.initial)
    call(inputs, metadata)
    torch.npu.synchronize()
    assert metadata.cpu()[metadata_module.HEADER_STATUS].item() != metadata_module.STATUS_OK
    torch.testing.assert_close(inputs.state.cpu(), cpu.state, atol=0, rtol=0)
