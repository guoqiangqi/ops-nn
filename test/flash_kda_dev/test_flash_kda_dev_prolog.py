"""Exercise the TND KDA Prolog to FlashKDA Dev handoff."""

import math
from itertools import accumulate

import pytest
import torch
from _samples_path import load_sample
from chunk_flash_kda.test_chunk_flash_kda import reference as recurrent_reference
from chunk_flash_kda.test_chunk_flash_kda import storage
from kda_prolog.test_kda_prolog import make_inputs


def test_flash_kda_dev_registered_meta_cpu():
    dev = load_sample("flash_kda_dev/flash_kda_dev.py")

    def meta(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    q = meta((129, 3, 128), torch.bfloat16)
    gate_prefix = meta(q.shape, torch.float32)
    beta = meta((129, 3), torch.float32)
    initial = meta((2, 3, 128, 128), torch.float32)
    a_log = meta((3,), torch.float32)
    dt_bias = meta((3, 128), torch.float32)
    metadata = meta((128,), torch.int32)
    out, final_state = dev.flash_kda_dev_op(
        q, q, q, gate_prefix, beta, 0.125, initial, a_log, dt_bias,
        -5.0, "TND", metadata,
    )
    assert (out.shape, out.dtype, out.device) == (q.shape, q.dtype, q.device)
    assert (final_state.shape, final_state.dtype, final_state.device) == (
        initial.shape, initial.dtype, initial.device,
    )


@pytest.mark.npu
@pytest.mark.parametrize(("lengths", "heads"), [
    ((8192,), 12),
    ((4096, 4096), 12),
    ((1, 8191), 12),
    ((2731, 2731, 2730), 12),
    ((2048, 2048, 2048, 2048), 12),
    ((1, 63, 65, 8063), 12),
    ((1639, 1639, 1638, 1638, 1638), 12),
    ((1, 63, 65, 127, 7936), 12),
    ((1366, 1366, 1365, 1365, 1365, 1365), 12),
    ((1171, 1171, 1170, 1170, 1170, 1170, 1170), 12),
    ((1, 4095, 4096), 12),
    ((1, 63, 65, 127, 3840, 4096), 12),
    ((1, 63, 65, 127, 1024, 2816, 4096), 12),
    ((8192,), 96),
    ((1024,) * 8, 12),
    ((1, 63, 65, 127, 1024, 2048, 2048, 2816), 12),
])
def test_persistent_schedule_covers_output_and_state(lengths, heads):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    dev = load_sample("flash_kda_dev/flash_kda_dev.py")
    metadata_api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")

    batch, tokens, width = len(lengths), sum(lengths), 128
    q = torch.zeros((tokens, heads, width), dtype=torch.bfloat16, device="npu")
    q[..., 0] = 1
    zero = torch.zeros_like(q)
    gate = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    beta = torch.full((tokens, heads), 0.5, dtype=torch.float32, device=q.device)
    a_log = torch.zeros(heads, dtype=torch.float32, device=q.device)
    bias = torch.zeros((heads, width), dtype=torch.float32, device=q.device)
    state_cpu = torch.zeros((batch, heads, width, width), dtype=torch.float32)
    value_rows = torch.arange(width, dtype=torch.float32) / 256
    head_offsets = torch.arange(heads, dtype=torch.float32) / 64
    batch_offsets = torch.arange(batch, dtype=torch.float32) / 8
    state_cpu[..., 0] = value_rows + head_offsets[:, None] + batch_offsets[:, None, None]
    state = state_cpu.to(q.device)
    offsets = list(accumulate(lengths, initial=0))
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=q.device)
    metadata = metadata_api.flash_kda_dev_metadata(
        q, zero, state, "TND", cu_seqlens, template="persistent",
    )
    out, final_state = dev.flash_kda_dev_op(
        q, zero, zero, gate, beta, 0.125, state, a_log, bias, -5.0, "TND", metadata,
    )

    # Zero keys and gates leave the state fixed. Each query reads its first column.
    actual = out.cpu()
    expected = state_cpu[..., 0].bfloat16() * 0.125
    for seq, (start, end) in enumerate(zip(offsets, offsets[1:])):
        torch.testing.assert_close(actual[start:end], expected[seq].expand_as(actual[start:end]), atol=0, rtol=0)
    _check_bits(final_state, state_cpu)


def _check_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    actual_bits = actual.cpu().contiguous().view(torch.uint8)
    expected_bits = expected.cpu().contiguous().view(torch.uint8)
    assert torch.equal(actual_bits, expected_bits)


def _reference_from_prolog(q, k, v, prefix, beta, initial, lengths, scale):
    # The independent FP32 recurrence consumes per-token log decay.
    # Difference within each C64 segment and keep its first row unchanged.
    q, k, v, prefix, beta = [value.cpu() for value in (q, k, v, prefix, beta)]
    batch, width = len(lengths), max(lengths)
    heads, dim = q.shape[1:]
    shape = (batch, heads, width, dim)
    pq, pk, pv = (torch.zeros(shape, dtype=value.dtype) for value in (q, k, v))
    gate = torch.zeros(shape, dtype=torch.float32)
    weight = torch.zeros((batch, heads, width), dtype=beta.dtype)
    begin = 0
    for index, length in enumerate(lengths):
        end = begin + length
        for padded, packed in ((pq, q), (pk, k), (pv, v)):
            padded[index, :, :length] = packed[begin:end].transpose(0, 1)
        weight[index, :, :length] = beta[begin:end].transpose(0, 1)
        for start in range(0, length, 64):
            stop = min(start + 64, length)
            chunk = prefix[begin + start:begin + stop].transpose(0, 1)
            gate[index, :, start] = chunk[:, 0]
            gate[index, :, start + 1:stop] = chunk[:, 1:] - chunk[:, :-1]
        begin = end
    assert begin == q.shape[0]
    out, state = recurrent_reference(pq, pk, pv, gate, weight, initial, lengths, scale=scale)
    return storage(out, "TND", lengths), state


@pytest.mark.npu
@pytest.mark.parametrize("template,lengths,heads", [
    ("staged", (63, 65), 3),
    ("persistent", (1, 130), 3),
    ("warped", (129,), 12),
])
def test_prolog_then_dev_matches_direct_chain_and_cpu(template, lengths, heads):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    prolog = load_sample("kda_prolog/kda_prolog.py")
    metadata_api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    dev = load_sample("flash_kda_dev/flash_kda_dev.py")
    cpu_inputs = make_inputs(len(lengths), 0, heads, lengths=lengths, cache_length=5)
    inputs = cpu_inputs.to("npu")
    manual_conv = inputs.state.clone()
    gen = torch.Generator().manual_seed(20261117)
    initial = torch.randn((len(lengths), heads, 128, 128), generator=gen) * 0.01
    initial_device = initial.to("npu")
    scale = 1 / math.sqrt(128)
    args = (inputs.x, inputs.qkv, inputs.weight, inputs.fa, inputs.fb, inputs.beta)
    tail = (inputs.A_log, inputs.bias, inputs.indices, inputs.cu)

    q, k, v, prefix, beta, actual_conv = prolog.kda_prolog(
        *args, inputs.state, *tail, initial_state_mode=inputs.initial,
        lower_bound=inputs.lower_bound, chunk_size=64, layout="TND",
    )
    metadata = metadata_api.flash_kda_dev_metadata(q, v, initial_device, "TND", inputs.cu, template=template)
    actual_o, actual_s = dev.flash_kda_dev_op(
        q, k, v, prefix, beta, scale, initial_device, inputs.A_log, inputs.bias,
        inputs.lower_bound, "TND", metadata,
    )
    dq, dk, dv, dprefix, dbeta, manual_cache = prolog.kda_prolog(
        *args, manual_conv, *tail, initial_state_mode=inputs.initial,
        lower_bound=inputs.lower_bound, chunk_size=64, layout="TND",
    )
    direct_metadata = metadata_api.flash_kda_dev_metadata(dq, dv, initial_device, "TND", inputs.cu, template=template)
    direct_o, direct_s = dev.flash_kda_dev(
        dq, dk, dv, dprefix, dbeta, scale, initial_device, inputs.A_log, inputs.bias,
        inputs.lower_bound, "TND", direct_metadata,
    )
    torch.npu.synchronize()
    for words in (metadata, direct_metadata):
        decoded = metadata_api.decode_metadata(words.cpu().tolist())
        assert decoded["status"] == metadata_api.STATUS_OK
        assert decoded["template"] == template
    assert actual_conv.data_ptr() == inputs.state.data_ptr()
    assert manual_cache.data_ptr() == manual_conv.data_ptr()
    _check_bits(actual_conv, manual_cache)
    _check_bits(actual_conv[:, 3:], cpu_inputs.state[:, 3:])
    _check_bits(initial_device, initial)
    _check_bits(actual_o, direct_o)
    _check_bits(actual_s, direct_s)

    gold_o, gold_s = _reference_from_prolog(q, k, v, prefix, beta, initial, lengths, scale)
    torch.testing.assert_close(actual_o.cpu().float(), gold_o.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(actual_s.cpu(), gold_s, atol=5e-3, rtol=5e-3)
