"""Capture exact TTK inputs and A100 outputs without modifying ops-test-kit."""

import hashlib
import json
import os
import re
from pathlib import Path


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _json_safe(value):
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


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


def _raw_sha256(array):
    arr = _as_numpy(array)
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode("utf-8"))
    digest.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("utf-8"))
    # ml_dtypes.bfloat16 uses NumPy dtype code ``E``; Python's buffer
    # protocol rejects it directly, but its uint8 view preserves exact bits.
    digest.update(memoryview(arr.view("uint8").reshape(-1)))
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_array(path, value, archive_root):
    import numpy as np

    array = _as_numpy(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(temporary, path)
    return {
        "path": str(path.relative_to(archive_root)),
        "shape": list(array.shape),
        "dtype": array.dtype.str,
        "nbytes": int(array.nbytes),
        "raw_sha256": _raw_sha256(array),
        "file_sha256": _file_sha256(path),
        "file_bytes": path.stat().st_size,
    }


def _flatten(value):
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [value]


def _capture(archive_root, kwargs, results, priority):
    testcase_name = kwargs.get("testcase_name") or kwargs.get("op_name") or "unknown"
    case_dir = archive_root / "cases" / _safe_name(testcase_name)
    case_dir.mkdir(parents=True, exist_ok=True)

    input_names = list(kwargs.get("input_names") or [])
    input_records = []
    for index, value in enumerate(kwargs.get("inputs") or []):
        name = input_names[index] if index < len(input_names) else f"input_{index}"
        if value is None:
            input_records.append({"index": index, "name": name, "is_none": True})
            continue
        record = _save_array(case_dir / "inputs" / f"input_{index}_{_safe_name(name)}.npy", value, archive_root)
        record.update({"index": index, "name": name, "is_none": False})
        input_records.append(record)

    provider_entry = dict((results or {}).get(priority, {})) if priority else {}
    outputs = provider_entry.pop("outputs", None)
    output_records = []
    if outputs is not None:
        for index, value in enumerate(_flatten(outputs)):
            record = _save_array(case_dir / "outputs" / f"a100_output_{index}.npy", value, archive_root)
            record["index"] = index
            output_records.append(record)

    metadata = {
        "schema_version": 1,
        "testcase_name": testcase_name,
        "op_name": kwargs.get("op_name"),
        "op_type": kwargs.get("op_type"),
        "provider": priority,
        "attributes": _json_safe(kwargs.get("attributes") or {}),
        "input_names": input_names,
        "inputs": input_records,
        "outputs": output_records,
        "provider_result": _json_safe(provider_entry),
        "capture_status": "PASS" if provider_entry.get("status") == "PASS" and output_records else "FAIL",
    }
    temporary = case_dir / "meta.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, case_dir / "meta.json")


_capture_root = os.environ.get("A100_CAPTURE_ROOT")
if _capture_root:
    from ttk.remote import client as _client

    if not getattr(_client.dispatch_xpu, "_a100_capture_wrapper", False):
        _original_dispatch_xpu = _client.dispatch_xpu

        def _capturing_dispatch_xpu(**kwargs):
            results, priority = _original_dispatch_xpu(**kwargs)
            _capture(Path(_capture_root).resolve(), kwargs, results, priority)
            return results, priority

        _capturing_dispatch_xpu._a100_capture_wrapper = True
        _client.dispatch_xpu = _capturing_dispatch_xpu

    # Keep the ordinary Kernel profiling state machine (input generation,
    # CPU golden, XPU dispatch) but suppress the three NPU execution legs.
    # This makes the archive pass A100-only while leaving ops-test-kit itself
    # untouched. Release matching still happens before this hook is reached.
    from ttk.core_modules.npu.op import profiling as _kernel_profiling
    from ttk.core_modules.npu.op.profiling_structure import RTSProfilingResult as _RTSProfilingResult

    def _capture_only_device_profiling(context, dev_id, device_grant_events, device_granted_indices):
        del device_grant_events, device_granted_indices
        context.device_id = dev_id
        context.dyn_prof_result = _RTSProfilingResult.fail("DYN_OFF")
        context.cst_prof_result = _RTSProfilingResult.fail("CST_OFF")
        context.bin_prof_result = _RTSProfilingResult.fail("BIN_OFF")

    # profiling.py may have bound dispatch_xpu before sitecustomize replaces
    # the client attribute, so update that local binding explicitly as well.
    _kernel_profiling.dispatch_xpu = _client.dispatch_xpu
    _kernel_profiling._device_profiling = _capture_only_device_profiling
