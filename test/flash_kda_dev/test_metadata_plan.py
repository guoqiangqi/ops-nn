import gc
import weakref
import torch
import pytest
from _samples_path import load_sample

def test_prepared_template_invalidates_after_metadata_mutation():
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    metadata = torch.zeros(32, dtype=torch.int32)
    assert plan.prepared_template(metadata, 32) is None
    plan.remember_metadata_plan(metadata, None, 32, "persistent")
    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    assert plan.prepared_template(metadata, 32) == api.TEMPLATE_PERSISTENT
    assert plan.prepared_template(metadata, 36) is None
    assert plan.prepared_template(metadata.clone(), 32) is None
    metadata.add_(1)
    assert plan.prepared_template(metadata, 32) is None

def test_prepared_metadata_does_not_keep_tensor_alive():
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    metadata = torch.zeros(32, dtype=torch.int32)
    key = metadata._cdata
    plan.remember_metadata_plan(metadata, None, 32, "staged")
    reference = weakref.ref(metadata)
    del metadata
    gc.collect()
    assert reference() is None
    assert key not in plan._PLANS

def test_legacy_inference_metadata_uses_generic_entry():
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    with torch.inference_mode():
        metadata = torch.zeros(32, dtype=torch.int32)
    assert plan.prepared_template(metadata, 32) is None


def test_pending_auto_plan_is_used_only_after_copy_completion():
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    metadata = torch.zeros(api.HEADER_WORDS, dtype=torch.int32)
    header = torch.zeros_like(metadata)
    header[api.HEADER_MAGIC] = api.MAGIC
    header[api.HEADER_ABI_VERSION] = api.ABI_VERSION
    header[api.HEADER_STATUS] = api.STATUS_OK
    header[api.HEADER_CORE_NUM] = 32
    header[api.HEADER_TEMPLATE] = api.TEMPLATE_PERSISTENT
    class Completion:
        complete = False
        def query(self):
            return self.complete
    completion = Completion()
    plan._PLANS[metadata._cdata] = plan._PreparedPlan(
        weakref.ref(metadata), metadata._version, 32, None, header, completion,
    )
    try:
        assert plan.prepared_template(metadata, 32) is None
        completion.complete = True
        assert plan.prepared_template(metadata, 32) == api.TEMPLATE_PERSISTENT
        assert plan.prepared_template(metadata, 32) == api.TEMPLATE_PERSISTENT
    finally:
        plan._PLANS.pop(metadata._cdata, None)


@pytest.mark.npu
@pytest.mark.parametrize("heads,expected", [(12, "staged"), (96, "persistent")])
def test_auto_metadata_choice_matches_prepared_consumer(heads, expected):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    dev = load_sample("flash_kda_dev/flash_kda_dev.py")
    q = torch.zeros((1, heads, 8192, 128), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    beta = torch.full((1, heads, 8192), 0.5, dtype=torch.float32, device=q.device)
    initial = torch.zeros((1, heads, 128, 128), dtype=torch.float32, device=q.device)
    alog = torch.zeros(heads, dtype=torch.float32, device=q.device)
    bias = torch.zeros((heads, 128), dtype=torch.float32, device=q.device)
    metadata = api.flash_kda_dev_metadata(q, q, initial, "BNSD", template="auto")
    torch.npu.synchronize()
    decoded = api.decode_metadata(metadata.cpu().tolist())
    assert decoded["status"] == api.STATUS_OK and decoded["core_num"] == 32
    assert decoded["template"] == expected
    expected_kind = api.TEMPLATE_STAGED if expected == "staged" else api.TEMPLATE_PERSISTENT
    assert plan.prepared_template(metadata, 32) == expected_kind
    out, state = dev.flash_kda_dev_op(
        q, q, q, gate, beta, 128 ** -0.5, initial, alog, bias, -5.0, "BNSD", metadata,
    )
    assert torch.count_nonzero(out).item() == 0
    assert torch.count_nonzero(state).item() == 0


@pytest.mark.parametrize("template", ["auto", "persistent", "staged", "warped"])
def test_new_inference_metadata_keeps_generic_entry(template):
    plan = load_sample("flash_kda_dev/metadata_plan.py")
    with torch.inference_mode():
        metadata = torch.zeros(32, dtype=torch.int32)
        assert plan.remember_metadata_plan(metadata, None, 32, template) is metadata
    assert metadata._cdata not in plan._PLANS
    assert plan.prepared_template(metadata, 32) is None
