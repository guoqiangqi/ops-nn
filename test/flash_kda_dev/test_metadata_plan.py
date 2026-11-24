import gc
import weakref
import torch
import pytest
from _samples_path import load_sample

def test_prepared_template_invalidates_after_metadata_mutation():
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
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
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    metadata = torch.zeros(32, dtype=torch.int32)
    key = metadata._cdata
    plan.remember_metadata_plan(metadata, None, 32, "staged")
    reference = weakref.ref(metadata)
    del metadata
    gc.collect()
    assert reference() is None
    assert key not in plan._PREPARED_PLANS

def test_legacy_inference_metadata_uses_generic_entry():
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    with torch.inference_mode():
        metadata = torch.zeros(32, dtype=torch.int32)
    assert plan.prepared_template(metadata, 32) is None


def test_pending_auto_plan_is_used_only_after_copy_completion():
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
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
    plan._PREPARED_PLANS[metadata._cdata] = plan._PreparedPlan(
        weakref.ref(metadata), metadata._version, 32, None, header, completion,
    )
    try:
        assert plan.prepared_template(metadata, 32) is None
        completion.complete = True
        assert plan.prepared_template(metadata, 32) == api.TEMPLATE_PERSISTENT
        assert plan.prepared_template(metadata, 32) == api.TEMPLATE_PERSISTENT
    finally:
        plan._PREPARED_PLANS.pop(metadata._cdata, None)


@pytest.mark.npu
@pytest.mark.parametrize("heads,expected", [(12, "warped"), (96, "persistent")])
def test_auto_metadata_choice_matches_prepared_consumer(heads, expected):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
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
    expected_kind = {"warped": api.TEMPLATE_WARPED, "persistent": api.TEMPLATE_PERSISTENT}[expected]
    assert plan.prepared_template(metadata, 32) == expected_kind
    out, state = dev.flash_kda_dev_op(
        q, q, q, gate, beta, 128 ** -0.5, initial, alog, bias, -5.0, "BNSD", metadata,
    )
    assert torch.count_nonzero(out).item() == 0
    assert torch.count_nonzero(state).item() == 0


@pytest.mark.parametrize("template", ["auto", "persistent", "staged", "warped"])
def test_new_inference_metadata_keeps_generic_entry(template):
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    with torch.inference_mode():
        metadata = torch.zeros(32, dtype=torch.int32)
        assert plan.remember_metadata_plan(metadata, None, 32, template) is metadata
    assert metadata._cdata not in plan._PREPARED_PLANS
    assert plan.prepared_template(metadata, 32) is None



@pytest.mark.parametrize("offset, expected", [(0, 0), (128, 2), (-128, 6)])
def test_prepared_profile_reads_the_actual_persistent_plan(offset, expected):
    plan = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    md = torch.zeros(plan.HEADER_WORDS, dtype=torch.int32)
    header = md.clone()
    header[plan.HEADER_MAGIC] = plan.MAGIC
    header[plan.HEADER_ABI_VERSION] = plan.ABI_VERSION
    header[plan.HEADER_CORE_NUM] = 32
    header[plan.HEADER_TEMPLATE] = plan.TEMPLATE_PERSISTENT
    header[plan.PERSISTENT_PLAN_OFFSET] = offset

    class Completion:
        complete = False

        def query(self):
            return self.complete

        def synchronize(self):
            self.complete = True

    event = Completion()
    plan._PREPARED_PLANS[md._cdata] = plan._PreparedPlan(
        weakref.ref(md), md._version, 32, None, header, event, plan.PERSISTENT_TWO_STATES, True,
    )
    try:
        assert plan.prepared_persistent_profile(md, 32) == expected
        assert event.complete
        assert plan.prepared_persistent_profile(md, 32) == expected
    finally:
        plan._PREPARED_PLANS.pop(md._cdata, None)


@pytest.mark.parametrize("cores,layout", [(28, "TND"), (32, "BNSD"), (32, "BSND"), (36, "TND")])
def test_paired_profile_follows_chain_count_across_core_counts_and_layouts(cores, layout):
    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    packed = int(layout == "TND")
    assert api._persistent_profile(4, cores, packed, 12, 12) == api.PERSISTENT_TWO_STATES


def test_two_waves_allow_idle_cores_in_the_split_wave():
    from types import SimpleNamespace

    api = load_sample("flash_kda_dev/flash_kda_dev_metadata.py")
    cores, tasks, base, plan = 32, 40, 100, 400
    words = [0] * 1000
    offsets = {base + i * api.CHUNK_TASK_WORDS for i in range(tasks)}
    for start in offsets:
        words[start + api.CHUNK_TASK_LENGTH] = 2049
    a = SimpleNamespace(core_num=cores, metadata=words)
    api._write_persistent_waves(a, base, tasks, plan)
    header = {"core_num": cores}
    api._decode_persistent_waves(words, plan, header, offsets)
    full, split = header["persistent_waves_by_core"]
    assert len(full) == cores
    assert len(split) == 2 * (tasks - cores)
    assert all(entry["value_width"] == 64 and entry["chunk_count"] == 33 for entry in split)
    assert len({(entry["task"], entry["value_start"]) for entry in split}) == len(split)
