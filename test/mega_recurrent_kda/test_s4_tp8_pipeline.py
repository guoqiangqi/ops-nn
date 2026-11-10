"""S4 TP8 PA-state regression, including short/tail output windows."""
import pytest
import torch

from test_mega_recurrent_kda import (
    _golden_fp64,
    _make_arguments,
    _module,
    _physical_span,
    _to_npu,
    npu_session as npu_session,
)


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.usefixtures('npu_session')
@pytest.mark.parametrize('model_batch', range(1, 17))
def test_s4_tp8_pipeline_pa_golden(model_batch):
    """All output/state pools must match an independent golden at original tolerance."""
    torch.set_num_threads(8)
    batch = 8 * model_batch
    cpu, _, _ = _make_arguments(
        dict(B=batch, N=12, S=4, L=12, capacity=7, seed=20261110+model_batch),
        poison=True,
    )
    cpu['conv_num_accepted_tokens'].copy_(torch.arange(batch, dtype=torch.int32) % 5)
    expected = _golden_fp64(**cpu)
    actual = _to_npu(cpu)
    checkpoint = _physical_span(actual['checkpoint_state']).cpu().clone()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    try:
        with torch.npu.stream(stream):
            found = _module().mega_recurrent_kda(**actual)
        torch.npu.synchronize()
    finally:
        torch.npu.reset_stream_limit(stream)
    assert _module()._last_backend == 'optimized_s4'
    assert torch.isfinite(found[0]).all()
    for computed, wanted in zip(found, expected):
        torch.testing.assert_close(computed.cpu(), wanted, atol=.005, rtol=.005, equal_nan=True)
    assert torch.equal(_physical_span(actual['checkpoint_state']).cpu(), checkpoint)
    selected = set(cpu['state_indices'].tolist())
    for name in ('replay_u', 'replay_k', 'replay_decay'):
        record = actual[name]
        flat = _physical_span(record).cpu()
        payload, stride = record[0].numel(), record.stride(0)
        for slot in range(record.shape[0]):
            if slot in selected:
                assert torch.isfinite(record[slot, :, :4]).all()
                assert torch.isnan(record[slot, :, 4:]).all()
            else:
                assert torch.isnan(record[slot]).all()
            if slot+1 < record.shape[0]:
                assert (flat[slot*stride+payload:(slot+1)*stride] == 43).all()
