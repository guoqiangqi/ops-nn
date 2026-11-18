"""Keep the metadata producer's template choice available to its consumer."""
from dataclasses import dataclass
import threading
import weakref
import torch

@dataclass
class _PreparedPlan:
    owner: object
    version: int
    core_num: int
    template: object
    header: object = None
    ready: object = None

_PLANS = {}
_LOCK = threading.RLock()

def remember_metadata_plan(metadata, stream, core_num, requested_template):
    from .flash_kda_dev_metadata import TEMPLATE_PERSISTENT, TEMPLATE_STAGED, HEADER_WORDS
    try:
        version = metadata._version
    except RuntimeError:
        # Inference tensors cannot safely cache a mutation-sensitive plan.
        return metadata
    known = {'persistent': TEMPLATE_PERSISTENT, 'staged': TEMPLATE_STAGED}
    selected = known.get(requested_template)
    header = ready = None
    if selected is None:
        with torch.npu.device(metadata.device), torch.npu.stream(stream):
            if torch.npu.is_current_stream_capturing():
                return metadata
            header = torch.empty(HEADER_WORDS, dtype=torch.int32, pin_memory=True)
            header.copy_(metadata[:HEADER_WORDS], non_blocking=True)
            ready = torch.npu.Event()
            ready.record(stream)
    key = metadata._cdata
    def discard(reference):
        with _LOCK:
            current = _PLANS.get(key)
            if current is not None and current.owner is reference:
                del _PLANS[key]
    reference = weakref.ref(metadata, discard)
    with _LOCK:
        _PLANS[key] = _PreparedPlan(reference, version, core_num, selected, header, ready)
    return metadata

def prepared_template(metadata, core_num):
    from .flash_kda_dev_metadata import (
        MAGIC, ABI_VERSION, STATUS_OK, HEADER_MAGIC, HEADER_ABI_VERSION,
        HEADER_STATUS, HEADER_CORE_NUM, HEADER_TEMPLATE,
        TEMPLATE_STAGED, TEMPLATE_PERSISTENT, TEMPLATE_WARPED,
    )
    with _LOCK:
        plan = _PLANS.get(metadata._cdata)
        if plan is None or plan.owner() is None or plan.core_num != core_num:
            return None
        try:
            version = metadata._version
        except RuntimeError:
            return None
        if version != plan.version:
            return None
        if plan.template is None:
            if not plan.ready.query():
                return None
            words = plan.header.tolist()
            valid = (words[HEADER_MAGIC] == MAGIC and words[HEADER_ABI_VERSION] == ABI_VERSION
                     and words[HEADER_STATUS] == STATUS_OK and words[HEADER_CORE_NUM] == core_num)
            plan.template = words[HEADER_TEMPLATE] if valid else 0
            plan.header = plan.ready = None
        return plan.template if plan.template in (
            TEMPLATE_STAGED, TEMPLATE_PERSISTENT, TEMPLATE_WARPED,
        ) else None
