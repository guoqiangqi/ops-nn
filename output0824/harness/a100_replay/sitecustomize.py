"""Replay captured A100 outputs into TTK and fail closed on input drift."""

import hashlib
import json
import os
import re
from pathlib import Path


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _as_numpy(value):
    import numpy as np

    try:
        import torch

        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            if tensor.dtype == torch.bfloat16:
                return tensor.view(torch.uint16).numpy().view("V2")
            return tensor.numpy()
    except Exception:
        pass
    return np.ascontiguousarray(np.asarray(value))


def _raw_sha256(value):
    array = _as_numpy(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("utf-8"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("utf-8"))
    digest.update(memoryview(array.view("uint8").reshape(-1)))
    return digest.hexdigest()


def _load_output(archive_root, record):
    import numpy as np

    array = np.load(archive_root / record["path"], allow_pickle=False)
    # NumPy stores ml_dtypes.bfloat16 in .npy as the raw V2 descriptor. Restore
    # the semantic dtype before TTK's cross-check promotes the three operands.
    if record.get("dtype") in ("<V2", ">V2", "|V2"):
        import ml_dtypes

        array = array.view(ml_dtypes.bfloat16)
    return array


def _replay(archive_root, kwargs):
    import numpy as np

    testcase_name = kwargs.get("testcase_name") or kwargs.get("op_name") or "unknown"
    meta_path = archive_root / "cases" / _safe_name(testcase_name) / "meta.json"
    if not meta_path.is_file():
        raise RuntimeError(f"A100 replay case is missing: {testcase_name}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("capture_status") != "PASS":
        raise RuntimeError(f"A100 replay case is incomplete: {testcase_name}")

    values = list(kwargs.get("inputs") or [])
    records = metadata.get("inputs") or []
    if len(values) != len(records):
        raise RuntimeError(f"A100 replay input count drift for {testcase_name}: {len(values)} != {len(records)}")
    for value, record in zip(values, records):
        if record.get("is_none"):
            if value is not None:
                raise RuntimeError(f"A100 replay optional-input drift for {testcase_name}")
            continue
        if value is None or _raw_sha256(value) != record.get("raw_sha256"):
            raise RuntimeError(f"A100 replay input hash drift for {testcase_name}, input {record.get('index')}")

    outputs = [_load_output(archive_root, record) for record in metadata.get("outputs") or []]
    provider = metadata.get("provider") or "torch"
    entry = dict(metadata.get("provider_result") or {})
    entry["status"] = "PASS"
    entry["outputs"] = outputs
    entry["replayed"] = True
    return {provider: entry}, provider


_replay_root = os.environ.get("A100_REPLAY_ROOT")
if _replay_root:
    from ttk.remote import client as _client

    if not getattr(_client.dispatch_xpu, "_a100_replay_wrapper", False):
        def _replaying_dispatch_xpu(**kwargs):
            return _replay(Path(_replay_root).resolve(), kwargs)

        _replaying_dispatch_xpu._a100_replay_wrapper = True
        _client.dispatch_xpu = _replaying_dispatch_xpu

    from ttk.core_modules.npu.op import profiling as _kernel_profiling

    _kernel_profiling.dispatch_xpu = _client.dispatch_xpu
