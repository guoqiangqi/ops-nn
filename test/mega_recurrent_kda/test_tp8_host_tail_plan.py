"""Host routing must keep full waves and short rows on the original device entry."""
import pytest

from test_mega_recurrent_kda import _module


@pytest.mark.parametrize("mxfp8, expected", [
    (False, [0, 0, 0, 1, -16, -16, 0, 0]),
    (True, [0, 0, -24, 1, -20, -20, -20, -20]),
])
def test_tp8_s8_host_tail_selector(mxfp8, expected):
    module = _module()
    found = []
    for batch in range(1, 9):
        plan = module._tp8_plan(batch, 8, 32)
        found.append(module._tp8_s8_schedule_selector(
            batch * 64, 12, 32, plan["main_m"], plan["main_n"], mxfp8))
    assert found == expected


@pytest.mark.parametrize("cores", [8, 16, 24, 28])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_tp8_s8_host_tail_preserves_smaller_quotas(cores, mxfp8):
    module = _module()
    for batch in range(1, 33):
        plan = module._tp8_plan(batch, 8, cores)
        assert module._tp8_s8_schedule_selector(
            batch * 64, 12, cores, plan["main_m"], plan["main_n"], mxfp8) == 0


@pytest.mark.parametrize("mxfp8", [False, True])
def test_tp8_s8_host_tail_routing_contract(mxfp8):
    module = _module()
    for batch in range(1, 33):
        rows = batch * 64
        plan = module._tp8_plan(batch, 8, 32)
        selector = module._tp8_s8_schedule_selector(
            rows, 12, 32, plan["main_m"], plan["main_n"], mxfp8)
        if selector < 0:
            assert 0 < -selector < 32
            assert 128 < rows < 1024
            assert rows // 64 * 3 <= 32
        if rows <= 128 or rows >= 1024:
            assert selector in (0, 1)
