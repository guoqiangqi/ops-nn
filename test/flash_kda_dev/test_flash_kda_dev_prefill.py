"""Exercise the TND KDA Prolog to FlashKDA Dev handoff."""

import math
from types import SimpleNamespace

import pytest
import torch
from _samples_path import load_sample
from chunk_flash_kda.test_chunk_flash_kda import reference as recurrent_reference
from chunk_flash_kda.test_chunk_flash_kda import storage
from kda_prolog.test_kda_prolog import make_inputs


def test_prefill_uses_prepared_c64_inputs_cpu(monkeypatch):
    prefill = load_sample("flash_kda_dev/prefill.py")
    npu = SimpleNamespace(type="npu")
    producer_args = [object() for _ in range(11)]
    producer_args[0] = SimpleNamespace(device=npu)
    producer_args[7] = torch.zeros(3, dtype=torch.float32)
    producer_args[10] = torch.tensor([0, 63, 128], dtype=torch.int32)
    producer_args = tuple(producer_args)
    state_fields = dict(shape=(2, 3, 128, 128), dtype=torch.float32,
                        device=npu, is_contiguous=lambda: True)
    initial_state = SimpleNamespace(**state_fields)
    q, k, v, prefix, beta, updated_conv = (object() for _ in range(6))
    metadata, out, final_state = (object() for _ in range(3))
    ops = []

    def run_prolog(*args, **kwargs):
        assert args == producer_args
        assert kwargs == dict(initial_state_mode=None, lower_bound=-5.0, chunk_size=64, layout="TND")
        ops.append("prolog")
        return q, k, v, prefix, beta, updated_conv

    def make_metadata(*args, **kwargs):
        assert args == (q, v, initial_state, "TND", producer_args[10])
        assert kwargs == dict(template="warped")
        ops.append("metadata")
        return metadata

    def run_dev(*args):
        assert args == (q, k, v, prefix, beta, 0.125, initial_state,
                        producer_args[7], producer_args[8], -5.0, "TND", metadata)
        ops.append("consumer")
        return out, final_state

    monkeypatch.setattr(prefill, "import_module", lambda _: SimpleNamespace(kda_prolog=run_prolog))
    monkeypatch.setattr(prefill, "flash_kda_metadata_dev", make_metadata)
    monkeypatch.setattr(prefill, "flash_kda_dev", run_dev)
    result = prefill.flash_kda_dev_prefill(*producer_args, initial_state, scale=0.125, template="warped")
    assert result == (out, final_state, updated_conv)
    assert ops == ["prolog", "metadata", "consumer"]
    for invalid_fields in (
        {"shape": (1, 3, 128, 128)},
        {"dtype": torch.bfloat16},
        {"is_contiguous": lambda: False},
        {"device": SimpleNamespace(type="cpu")},
    ):
        bad_state = SimpleNamespace(**dict(state_fields, **invalid_fields))
        with pytest.raises(ValueError, match="initial_state must be contiguous FP32"):
            prefill.flash_kda_dev_prefill(*producer_args, bad_state, scale=0.125)
    assert ops == ["prolog", "metadata", "consumer"]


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
def test_prolog_then_dev_matches_direct_chain_and_cpu(template, lengths, heads, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    prolog = load_sample("kda_prolog/kda_prolog.py")
    prefill = load_sample("flash_kda_dev/prefill.py")
    metadata_api = load_sample("flash_kda_dev/flash_kda_metadata_dev.py")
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
    metadata_seen = []

    def capture_metadata(*call_args, **kwargs):
        metadata = metadata_api.flash_kda_metadata_dev(*call_args, **kwargs)
        metadata_seen.append(metadata)
        return metadata

    monkeypatch.setattr(prefill, "flash_kda_metadata_dev", capture_metadata)
    actual_o, actual_s, actual_conv = prefill.flash_kda_dev_prefill(
        *args, inputs.state, *tail, initial_device, scale=scale,
        initial_state_mode=inputs.initial, lower_bound=inputs.lower_bound, template=template,
    )
    q, k, v, prefix, beta, manual_cache = prolog.kda_prolog(
        *args, manual_conv, *tail, initial_state_mode=inputs.initial,
        lower_bound=inputs.lower_bound, chunk_size=64, layout="TND",
    )
    metadata = metadata_api.flash_kda_metadata_dev(q, v, initial_device, "TND", inputs.cu, template=template)
    direct_o, direct_s = dev.flash_kda_dev(
        q, k, v, prefix, beta, scale, initial_device, inputs.A_log, inputs.bias,
        inputs.lower_bound, "TND", metadata,
    )
    torch.npu.synchronize()
    assert len(metadata_seen) == 1
    for words in (metadata_seen[0], metadata):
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
