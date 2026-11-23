"""Guard projection buffers and auxiliary overlap against independent PA goldens."""
import pytest
import torch

from test_mega_recurrent_kda import (
    _golden_fp64,
    _make_arguments,
    _module,
    _mxfp8_cpu_weight,
    _physical_span,
    _to_npu,
    npu_session as npu_session,
)


def _check_pa_case(cpu, quantized=None):
    sequence = cpu['hidden_states'].shape[1]
    expected = _golden_fp64(**cpu)
    actual = _to_npu(cpu)
    if quantized is not None:
        actual.update(qkv_projection_weight=quantized[0], mx_scale=quantized[1])
    checkpoint_before = _physical_span(actual['checkpoint_state']).cpu().view(torch.uint8).clone()
    conv_before = _physical_span(actual['conv_state']).cpu().clone()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.inference_mode(), torch.npu.stream(stream):
            found = _module().mega_recurrent_kda(**actual)
        stream.synchronize()
    finally:
        torch.npu.reset_stream_limit(stream)
    assert _module()._last_backend == f'optimized_s{sequence}'
    assert torch.isfinite(found[0]).all()
    for computed, wanted in zip(found, expected):
        torch.testing.assert_close(computed.cpu(), wanted, atol=.005, rtol=.005, equal_nan=True)
    assert torch.equal(_physical_span(actual['checkpoint_state']).cpu().view(torch.uint8), checkpoint_before)

    selected = set(cpu['state_indices'].tolist())
    for name in ('replay_u', 'replay_k', 'replay_decay'):
        record = actual[name]
        flat = _physical_span(record).cpu()
        payload, stride = record[0].numel(), record.stride(0)
        for slot in range(record.shape[0]):
            if slot in selected:
                assert torch.isfinite(record[slot, :, :sequence]).all()
                assert torch.isnan(record[slot, :, sequence:]).all()
            else:
                assert torch.isnan(record[slot]).all()
            if slot + 1 < record.shape[0]:
                assert (flat[slot * stride + payload:(slot + 1) * stride] == 43).all()
    conv = actual['conv_state']
    flat = _physical_span(conv).cpu()
    payload, stride = conv[0].numel(), conv.stride(0)
    for slot in range(conv.shape[0]):
        if slot not in selected:
            before = conv_before[slot * stride:slot * stride + payload].view(torch.uint8)
            after = flat[slot * stride:slot * stride + payload].view(torch.uint8)
            assert torch.equal(after, before)
        if slot + 1 < conv.shape[0]:
            assert (flat[slot * stride + payload:(slot + 1) * stride] == 43).all()


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.usefixtures('npu_session')
@pytest.mark.parametrize('model_batch', [3, 5, 6, 8, 11, 13, 16])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_s4_mxfp8_projection_buffers(model_batch, fp8_dtype):
    """Exercise short, full, and multiple M groups with poisoned pool tails."""
    import torch_npu

    torch.set_num_threads(8)
    batch = 8 * model_batch
    cpu, _, _ = _make_arguments(dict(B=batch, N=12, S=4, L=12, capacity=7,
                                    seed=20261110 + model_batch), poison=True)
    cpu['conv_num_accepted_tokens'].copy_(torch.arange(batch, dtype=torch.int32) % 5)
    payload, scales = torch_npu.npu_dynamic_mx_quant(
        cpu['qkv_projection_weight'].npu(), axis=-1, dst_type=fp8_dtype,
        scale_alg=int(fp8_dtype == torch.float8_e5m2))
    cpu['qkv_projection_weight'] = _mxfp8_cpu_weight(payload, scales)
    _check_pa_case(cpu, (payload, scales))


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.usefixtures('npu_session')
@pytest.mark.parametrize('sequence,model_batch', [
    (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 7), (4, 13),
    (8, 2), (8, 3), (8, 6), (8, 9),
])
def test_tp16_auxiliary_overlap_pa_state(sequence, model_batch):
    """Cover row-factor transitions, repeated tasks, and poisoned PA pool tails."""
    torch.set_num_threads(8)
    batch = 16 * model_batch
    cpu, _, _ = _make_arguments(dict(B=batch, N=6, S=sequence, L=12,
                                    capacity=sequence + 3, seed=20261110 + model_batch), poison=True)
    cpu['conv_num_accepted_tokens'].copy_(torch.arange(batch, dtype=torch.int32) % (sequence + 1))
    _check_pa_case(cpu)
