"""Portable reference-dispatch checks; no NPU/CUDA numerical qualification."""
from types import SimpleNamespace
from unittest.mock import patch
import sys
from pathlib import Path

import pytest
import torch
import npu_vf_testkits as kit

sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
import legs_common as LC


def small_case():
    gen = torch.Generator().manual_seed(13)
    shapes = [(3, 2, 4), (1, 2, 3), (1, 2, 3), (12, 4), (12, 3), (12,), (12,)]
    ts = [(torch.randn(s, generator=gen, dtype=torch.float64) * .1).half().double()
          for s in shapes]
    return SimpleNamespace(x=ts[0], hx=ts[1:3], params=ts[3:],
                           dts=(torch.float16, [torch.float16]*2, [torch.float16]*4),
                           args_tail=(True, 1, 0., True, False, False))


def test_backward_reference_returns_all_slots_with_declared_seed():
    case = small_case()
    got, backend = LC.run_leg(case, lambda _: torch.float64, backward=True)
    expected = kit.lstm_train(case.x, case.hx, case.params, *case.args_tail,
                              grad_seed_dtype=torch.float16)
    assert len(got) == 10
    assert backend == "aten+onednn"  # enabled configuration, not a kernel claim
    assert kit.last_grad_seed_dtype == "float16"
    for actual, wanted in zip(got, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_backward_inference_is_explicit_error():
    with pytest.raises(RuntimeError, match="inference=True"):
        LC.run_leg(small_case(), lambda _: torch.float64, backward=True, inference=True)


def test_backend_retry_is_labeled_and_keeps_same_call():
    case = small_case()
    observed = []

    def attempt(*args, **kwargs):
        observed.append((args[0].device.type, args[0].dtype, kwargs['grad_seed_dtype']))
        if len(observed) == 1:
            raise RuntimeError("synthetic library refusal")
        return (args[0],)

    with patch.object(kit, 'lstm_train', side_effect=attempt):
        _, backend = LC.run_leg(case, lambda _: torch.float64, backward=True)
    assert backend == "aten"
    assert observed == [('cpu', torch.float64, torch.float16)] * 2
