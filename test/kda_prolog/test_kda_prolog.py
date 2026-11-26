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
    chunk_size: int = 64

    def to(self, device):
        result = Inputs(**{field.name: getattr(self, field.name).to(device)
            if isinstance(getattr(self, field.name), torch.Tensor) else getattr(self, field.name)
            for field in dataclasses.fields(self)})
        if torch.device(device).type in ("npu", "privateuseone"):
            import torch_npu
            for name in ('qkv', 'fa', 'fb', 'beta'):
                setattr(result, name, torch_npu.npu_format_cast(getattr(result, name), 29))
        return result


def make_inputs(batch, sequence, heads, hidden=7168, *, lengths=None, seed=20261110, initial=True, cache_length=3):
    gen = torch.Generator().manual_seed(seed)
    def rand(shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)
    lengths = (sequence,) * batch if lengths is None else lengths
    x_shape = (sum(lengths), hidden)
    return Inputs(
        x=rand(x_shape), qkv=rand((hidden, 3 * heads * D), hidden**-0.5),
        fa=rand((hidden, D), hidden**-0.5), fb=rand((D, heads * D), D**-0.5),
        beta=rand((hidden, heads), hidden**-0.5), weight=rand((4, 3 * heads * D), .2),
        state=rand((batch + 1, cache_length, 3 * heads * D), .1),
        A_log=torch.linspace(-1, .5, heads, dtype=torch.float32),
        bias=rand((heads, D), .2, torch.float32),
        indices=torch.arange(1, batch + 1, dtype=torch.int32),
        initial=torch.full((batch,), int(initial), dtype=torch.int32),
        cu=torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32))


MX_GROUP = 32
MX_PAIR = 2
MX_HEADROOM = 8
MX_E4M3_MAX = 448.0


def quantize_mx_per_k(w):
    """Quantize a [M,K] BF16 matrix to MXFP8 (E4M3 + per-32 E8M0 scale).

    The scale exponent is ``max(floor(log2(amax)) - 8, -127)`` (mirroring the
    kernel's in-place dynamic quant), so ``w / 2**exp`` lands inside E4M3.
    Returns ``(payload [M,K] fp8, scale [M,K//64,2] uint8)``.
    """
    m, k = w.shape
    groups = k // MX_GROUP
    wb = w.float().view(m, groups, MX_GROUP)
    amax = wb.abs().amax(dim=2)
    exp = torch.floor(torch.log2(amax.clamp_min(2.0 ** -126))) - MX_HEADROOM
    exp = exp.clamp(min=-127, max=127)
    scale = (2.0 ** exp).unsqueeze(-1)
    payload = (wb / scale).clamp(-MX_E4M3_MAX, MX_E4M3_MAX).to(torch.float8_e4m3fn).view(m, k)
    scale_byte = (exp + 127).round().clamp(0, 254).to(torch.uint8)
    return payload, scale_byte.view(m, groups // 2, 2)


def dequant_mx(payload, scale_pub):
    """Invert quantize_mx_per_k: E4M3 payload * 2**(E8M0 byte - 127) -> BF16."""
    m, k = payload.shape
    groups = k // MX_GROUP
    scale_byte = scale_pub.view(m, groups)
    scale_f = (2.0 ** (scale_byte.float() - 127)).repeat_interleave(MX_GROUP, dim=1)
    return (payload.float() * scale_f).to(torch.bfloat16)


def _reference_tail(a, raw):
    """Shared conv/SiLU/gate/norm reference after the QKV projection."""
    heads = a.A_log.numel()
    x = a.x.reshape(-1, a.x.shape[-1]).to('npu')
    fa = torch.matmul(x, a.fa.to('npu'))
    g_raw = torch.matmul(fa, a.fb.to('npu')).cpu().view(-1, heads, D)
    b_raw = torch.matmul(x, a.beta.to('npu')).cpu()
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
        history = a.state[slot, :3] if slot > 0 and a.initial[request] else torch.zeros_like(a.state[slot, :3])
        padded = torch.cat((history, raw[begin:end])).float()
        accumulator = padded[0:length] * a.weight[0].float()
        for tap in range(1, 4):
            accumulator = accumulator + padded[tap:tap + length] * a.weight[tap].float()
        result[begin:end] = F.silu(accumulator).to(torch.bfloat16)
        if slot > 0:
            # The cache is a sliding window [history(K-1) | next_n]: the K-1
            # history rows live at the FRONT (offset 0) and refresh as
            # ``cat(history, x)[-cache_length:]``, matching causal_conv1d_fn.
            state_len = state.shape[1]
            total = 3 + length
            lead = max(0, state_len - total)
            combined = torch.cat([state[slot, :lead].clone(), history, raw[begin:end]], dim=0)
            state[slot] = combined[-state_len:]
        for chunk in range(begin, end, a.chunk_size):
            stop = min(chunk + a.chunk_size, end)
            g[chunk:stop] = gate[chunk:stop].cumsum(0)
    q, k, v = (part.view(-1, heads, D) for part in result.split(heads * D, dim=-1))
    q = (q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    k = (k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    shape = (*a.x.shape[:-1], heads, D)
    return q.reshape(shape), k.reshape(shape), v.reshape(shape), g.reshape(shape), beta.reshape(shape[:-1]), state


def reference(inputs):
    """Recipe BF16 GEMM handoffs followed by an independent CPU vector reference."""
    a = inputs.to('cpu')
    x = a.x.reshape(-1, a.x.shape[-1]).to('npu')
    # Preserve the native BF16 projection boundary, including GEMM rounding.
    raw = torch.matmul(x, a.qkv.to('npu')).cpu()
    return _reference_tail(a, raw)


def mx_reference(inputs):
    """MXFP8 A8W8 reference: quantize QKV offline and X dynamically, dequantize,
    then match the BF16 path."""
    a = inputs.to('cpu')
    payload_w, scale_w = quantize_mx_per_k(a.qkv.t().contiguous())
    w_deq = dequant_mx(payload_w, scale_w).float()
    x = a.x.reshape(-1, a.x.shape[-1])
    payload_x, scale_x = quantize_mx_per_k(x)
    x_deq = dequant_mx(payload_x, scale_x).float()
    raw = (x_deq @ w_deq.t()).to(torch.bfloat16)
    return _reference_tail(a, raw), payload_w, scale_w


def call(inputs, metadata=None, **kwargs):
    module = load_sample('kda_prolog/kda_prolog.py')
    if metadata is None:
        metadata_module = load_sample('kda_prolog/kda_prolog_metadata.py')
        metadata = metadata_module.kda_prolog_metadata(inputs.x, inputs.qkv, inputs.state,
            inputs.indices, inputs.cu, inputs.initial)
    return module.kda_prolog(
        inputs.x, inputs.qkv, inputs.fa, inputs.fb, inputs.beta, inputs.weight, inputs.state,
        inputs.A_log, inputs.bias, metadata,
        cache_indices=inputs.indices, cu_seqlens=inputs.cu, initial_state_mode=inputs.initial,
        lower_bound=inputs.lower_bound, **kwargs)


def call_mx(inputs, payload, scale, metadata=None, **kwargs):
    module = load_sample('kda_prolog/kda_prolog.py')
    if metadata is None:
        metadata_module = load_sample('kda_prolog/kda_prolog_metadata.py')
        metadata = metadata_module.kda_prolog_metadata(inputs.x, inputs.qkv, inputs.state,
            inputs.indices, inputs.cu, inputs.initial)
    return module.kda_prolog(
        inputs.x, payload, inputs.fa, inputs.fb, inputs.beta, inputs.weight, inputs.state,
        inputs.A_log, inputs.bias, metadata,
        cache_indices=inputs.indices, cu_seqlens=inputs.cu, initial_state_mode=inputs.initial,
        lower_bound=inputs.lower_bound, qkv_projection_weight_mxscale=scale, **kwargs)


@pytest.mark.parametrize('sequence,heads,hidden', [(33, 2, 7168), (129, 3, 7168), (257, 12, 7168)])
def test_prolog_native_nz_weights(sequence, heads, hidden):
    torch_npu = pytest.importorskip('torch_npu')
    cpu = make_inputs(2, sequence, heads, hidden, initial=True, cache_length=11)
    expected = reference(cpu)
    inputs = cpu.to('npu')
    for name in ('qkv', 'fa', 'fb', 'beta'):
        setattr(inputs, name, torch_npu.npu_format_cast(getattr(inputs, name), 29))
    addresses = {name: getattr(inputs, name).data_ptr() for name in ('qkv', 'fa', 'fb', 'beta')}
    torch.empty(1 << 30, dtype=torch.uint8, device='npu').fill_(137)
    torch.npu.synchronize()
    actual = call(inputs)
    torch.npu.synchronize()
    for observed, golden in zip(actual, expected):
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed.cpu().float(), golden.float(), atol=TOL, rtol=TOL)
    for name, address in addresses.items():
        assert getattr(inputs, name).data_ptr() == address
        assert torch_npu.get_npu_format(getattr(inputs, name)) == 29


@pytest.mark.parametrize('sequence,heads,hidden', [(33, 2, 7168), (129, 3, 7168), (257, 12, 7168)])
def test_prolog_mxfp8_matches_reference(sequence, heads, hidden):
    torch_npu = pytest.importorskip('torch_npu')
    cpu = make_inputs(2, sequence, heads, hidden, initial=True, cache_length=11)
    expected, payload, scale = mx_reference(cpu)
    inputs = cpu.to('npu')
    for name in ('fa', 'fb', 'beta'):
        setattr(inputs, name, torch_npu.npu_format_cast(getattr(inputs, name), 29))
    actual = call_mx(inputs, payload.to('npu'), scale.to('npu'))
    torch.npu.synchronize()
    for name, observed, golden in zip(('q', 'k', 'v', 'g_cumsum', 'beta', 'conv_state'), actual, expected):
        assert torch.isfinite(observed).all(), name
        torch.testing.assert_close(observed.cpu().float(), golden.float(), atol=TOL, rtol=TOL,
                                   msg=lambda msg, name=name: f'{name}: {msg}')


@pytest.mark.parametrize('invalid', ['mxfp8_missing_scale', 'mxfp8_bad_scale'])
def test_prolog_mxfp8_input_guards(invalid):
    torch_npu = pytest.importorskip('torch_npu')
    cpu = make_inputs(2, 33, 3, initial=True, cache_length=11)
    payload, scale = quantize_mx_per_k(cpu.qkv.t().contiguous())
    inputs = cpu.to('npu')
    for name in ('fa', 'fb', 'beta'):
        setattr(inputs, name, torch_npu.npu_format_cast(getattr(inputs, name), 29))
    if invalid == 'mxfp8_missing_scale':
        with pytest.raises(ValueError):
            call_mx(inputs, payload.to('npu'), None)
    else:
        bad = torch.zeros((3 * 3 * D, 7168 // 32 + 1), dtype=torch.uint8, device='npu')
        with pytest.raises(ValueError):
            call_mx(inputs, payload.to('npu'), bad)
    assert torch.equal(inputs.state.cpu(), cpu.state)


@pytest.mark.parametrize('batch,sequence,heads,lengths', [
    (1, 1, 1, None), (2, 127, 3, None), (2, 257, 12, None),
    (3, 0, 5, (1, 64, 130)), (4, 0, 6, (0, 1, 0, 257)),
])
@pytest.mark.parametrize('initial', [False, True])
@pytest.mark.parametrize('chunk_size', [64])
def test_prolog_matches_independent_recipe_reference(batch, sequence, heads, lengths, initial, chunk_size):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend NPU is unavailable')
    cpu = make_inputs(batch, sequence, heads, lengths=lengths, initial=initial)
    cpu.chunk_size = chunk_size
    if batch == 3:
        cpu.indices[:2] = 0
    expected = reference(cpu)
    actual = call(cpu.to('npu'))
    torch.npu.synchronize()
    for name, observed, golden in zip(('q', 'k', 'v', 'g_cumsum', 'beta', 'conv_state'), actual, expected):
        assert torch.isfinite(observed).all(), name
        torch.testing.assert_close(observed.cpu().float(), golden.float(), atol=TOL, rtol=TOL,
                                   msg=lambda msg: f'{name}: {msg}')


@pytest.mark.parametrize('sequence,cache_length', [(1, 5), (2, 11), (7, 11), (129, 5), (1, 16), (257, 16)])
@pytest.mark.parametrize('initial', [False, True])
def test_prolog_tail_aligned_conv_cache(sequence, cache_length, initial):
    pytest.importorskip('torch_npu')
    inputs = make_inputs(1, sequence, 3, initial=initial, cache_length=cache_length)
    golden = reference(inputs)
    actual = call(inputs.to('npu'))
    torch.npu.synchronize()
    for observed, expected in zip(actual, golden):
        torch.testing.assert_close(observed.cpu().float(), expected.float(), atol=TOL, rtol=TOL)
    # The null slot is never written.
    assert torch.equal(actual[-1].cpu()[0], inputs.state[0])


@pytest.mark.parametrize('cache_length', [17, 45])
def test_prolog_rejects_cache_length_above_tail_window(cache_length):
    pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend NPU is unavailable')
    inputs = make_inputs(1, 129, 3, initial=True, cache_length=cache_length)
    with pytest.raises(ValueError):
        call(inputs.to('npu'))


@pytest.mark.parametrize('page,offset', [(2, 0), (3, 5)])
def test_prolog_paged_conv_state_axis0_non_contiguous(page, offset):
    pytest.importorskip('torch_npu')
    # Multi-batch unequal lengths with mixed per-request conv-history flags.
    batch, heads, cache_length = 4, 3, 11
    lengths = (63, 65, 31, 129)
    cpu = make_inputs(batch, 0, heads, lengths=lengths, initial=True, cache_length=cache_length)
    cpu.initial = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    golden = reference(cpu)
    block = cpu.state.shape[1] * cpu.state.shape[2]
    # Paged pool on NPU: ``page`` whole pages per slot, ``offset`` unused leading
    # pages, so slot i lives at pool[offset + i*page] and the 0-axis stride is
    # page*block (with a non-zero storage offset when offset > 0).
    pages = page * cpu.state.shape[0] + offset
    pool = torch.full((pages,) + tuple(cpu.state.shape[1:]), -1.0, dtype=torch.bfloat16, device='npu')
    view = pool[offset::page]
    view.copy_(cpu.state.to('npu'))
    assert view.layout == torch.strided
    assert view.stride(0) == page * block >= block
    assert view.storage_offset() == offset * block
    actual = call(dataclasses.replace(cpu.to('npu'), state=view))
    torch.npu.synchronize()
    for name, observed, expected in zip(('q', 'k', 'v', 'g_cumsum', 'beta', 'conv_state'), actual, golden):
        assert torch.isfinite(observed).all(), name
        torch.testing.assert_close(observed.cpu().float(), expected.float(), atol=TOL, rtol=TOL,
                                   msg=lambda msg, name=name: f'{name}: {msg}')
    # The returned cache is the same paged tensor (in-place semantics).
    assert actual[-1].data_ptr() == view.data_ptr()
    # The null slot (index 0) is preserved exactly.
    assert torch.equal(actual[-1].cpu()[0], cpu.state[0])
    # Every gap page keeps its sentinel: only the paged slots may be touched.
    pool = pool.cpu()
    for i in range(pages):
        if i < offset or (i - offset) % page != 0:
            assert torch.equal(pool[i], torch.full_like(pool[i], -1.0)), f'gap page {i} touched'


@pytest.mark.parametrize('invalid', ['strided_axis1', 'overlapping_stride'])
def test_invalid_conv_state_layout_guards(invalid):
    pytest.importorskip('torch_npu')
    inputs = make_inputs(1, 33, 3, initial=True, cache_length=11).to('npu')
    width = inputs.state.shape[2]
    if invalid == 'strided_axis1':
        # A non-dense inner axis must be rejected even when axis 0 is strided.
        base = torch.zeros((inputs.state.shape[0], inputs.state.shape[1], width + 1),
                           dtype=inputs.state.dtype, device='npu')
        base[..., :width].copy_(inputs.state)
        bad = base[..., :width]
    else:
        # Slots that overlap must be rejected.
        bad = inputs.state.as_strided(tuple(inputs.state.shape), (width, width, 1))
    with pytest.raises(ValueError):
        call(dataclasses.replace(inputs, state=bad))


@pytest.mark.parametrize('hidden,heads', [(7168, 12), (7168, 5), (7168, 24)])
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


@pytest.mark.parametrize('invalid', ['length', 'duplicate_cache', 'initial_flag', 'chunk_size', 'prefix', 'raw_weight', 'rms_eps', 'layout',
                                     'pad_slot_id', 'null_block_id'])
def test_invalid_device_metadata_guards_conv_cache(invalid):
    pytest.importorskip('torch_npu')
    cpu = make_inputs(2, 0, 3, lengths=(63, 65))
    if invalid == 'length':
        cpu.cu[1] = 129
    elif invalid == 'duplicate_cache':
        cpu.indices[1] = cpu.indices[0]
    elif invalid == 'initial_flag':
        cpu.initial[0] = 2
    inputs = cpu.to('npu')
    if invalid in ('prefix', 'raw_weight', 'rms_eps', 'layout', 'pad_slot_id', 'null_block_id'):
        kwargs = {}
        if invalid == 'prefix':
            kwargs['conv_prefix_hidden'] = torch.zeros((2, 3, 7168), dtype=torch.bfloat16, device='npu')
        elif invalid == 'raw_weight':
            inputs.weight = inputs.weight.T.contiguous().unsqueeze(1)
        elif invalid == 'rms_eps':
            kwargs['rms_eps'] = 1e-5
        elif invalid == 'layout':
            kwargs['layout'] = 'BSND'
        elif invalid == 'pad_slot_id':
            kwargs['pad_slot_id'] = -1
        elif invalid == 'null_block_id':
            kwargs['null_block_id'] = torch.tensor([0], dtype=torch.int32, device='npu')
        expected = TypeError if invalid in ('rms_eps', 'layout') else NotImplementedError
        with pytest.raises(expected):
            call(inputs, **kwargs)
        assert torch.equal(inputs.state.cpu(), cpu.state)
        return
    metadata_module = load_sample('kda_prolog/kda_prolog_metadata.py')
    metadata = metadata_module.kda_prolog_metadata(inputs.x, inputs.qkv, inputs.state,
        inputs.indices, inputs.cu, inputs.initial)
    if invalid == 'chunk_size':
        metadata[metadata_module.HEADER_CHUNK_SIZE] = 128
    call(inputs, metadata)
    torch.npu.synchronize()
    if invalid != 'chunk_size':
        assert metadata.cpu()[metadata_module.HEADER_STATUS].item() != metadata_module.STATUS_OK
    torch.testing.assert_close(inputs.state.cpu(), cpu.state, atol=0, rtol=0)
