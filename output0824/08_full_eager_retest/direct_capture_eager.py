#!/usr/bin/env python3
"""Capture eager A100 outputs for frozen ApplyCamePart3 inputs."""

import argparse
import ast
import csv
import gc
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from ttk.remote.dispatcher import dispatch_to_remote
from ttk.config.loader import load_config


INPUT_NAMES = [
    "u",
    "m_in",
    "eps",
    "beta1",
    "clip_threshold",
    "sum_square_u",
    "global_shape",
]


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_storage_array(value):
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.name == "bfloat16":
        array = array.view("V2")
    return array


def raw_sha256(value):
    array = np.ascontiguousarray(np.asarray(value))
    dtype_string = array.dtype.str
    storage = array.view("V2") if array.dtype.name == "bfloat16" else array
    digest = hashlib.sha256()
    digest.update(dtype_string.encode("utf-8"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("utf-8"))
    digest.update(memoryview(storage.view("uint8").reshape(-1)))
    return digest.hexdigest()


def save_array(path, value, archive_root):
    array = as_storage_array(value)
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
        "raw_sha256": raw_sha256(array),
        "file_sha256": sha256(path),
        "file_bytes": path.stat().st_size,
    }


def link_input(path, source, value, archive_root):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(path):
        path.symlink_to(source.resolve())
    record = {
        "path": str(path.relative_to(archive_root)),
        "shape": list(value.shape),
        "dtype": value.dtype.str,
        "nbytes": int(value.nbytes),
        "raw_sha256": raw_sha256(value),
        "file_sha256": sha256(source),
        "file_bytes": source.stat().st_size,
    }
    return record


def flatten(value):
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(flatten(item))
        return result
    return [value]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    load_config(str(args.config.resolve()))

    archive = args.archive.resolve()
    archive.mkdir(parents=True, exist_ok=True)
    with args.cases.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    end = args.end or len(rows)
    selected = rows[args.start - 1:end]
    tenant = "applycamepart3_eager_0824"
    progress_path = archive / "direct_capture_progress.jsonl"

    for ordinal, row in enumerate(selected, args.start):
        name = row["testcase_name"]
        case_dir = archive / "cases" / safe_name(name)
        meta_path = case_dir / "meta.json"
        if meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("capture_status") == "PASS":
                print(f"[{ordinal}/{len(rows)}] SKIP {name}", flush=True)
                continue

        paths = ast.literal_eval(row["manual_input_binaries"])
        attrs = ast.literal_eval(row.get("attributes") or "{}")
        values = []
        input_records = []
        for index, (input_name, path_string) in enumerate(zip(INPUT_NAMES, paths)):
            if path_string is None:
                values.append(None)
                input_records.append({"index": index, "name": input_name, "is_none": True})
                continue
            source = Path(path_string).resolve()
            value = np.load(source, allow_pickle=False)
            if value.dtype.kind == "V" and value.dtype.itemsize == 2:
                import ml_dtypes

                value = value.view(ml_dtypes.bfloat16)
            values.append(value)
            record = link_input(
                case_dir / "inputs" / f"input_{index}_{input_name}.npy",
                source,
                value,
                archive,
            )
            record.update({"index": index, "name": input_name, "is_none": False})
            input_records.append(record)

        print(f"[{ordinal}/{len(rows)}] RUN  {name}", flush=True)
        result = dispatch_to_remote(
            op_name="apply_came_part3",
            op_type="ApplyCamePart3",
            inputs=values,
            input_names=INPUT_NAMES,
            provider="torch",
            attrs=attrs,
            endpoint_host=args.host,
            endpoint_port=args.port,
            tenant_id=tenant,
            timeout=300,
            max_retries=5,
            mode="data",
            execution_type="spec",
            spec_module="golden",
            spec_class="ApplyCamePart3TestSpec",
            spec_file=str(args.golden.resolve()),
            spec_search_roots=[str(args.golden.resolve().parent)],
            return_result=True,
            runtime=1,
        )
        outputs = flatten(result.outputs)
        if result.api != "ApplyCamePart3TestSpec" or len(outputs) != 4:
            raise RuntimeError(f"unexpected A100 result for {name}: api={result.api}, outputs={len(outputs)}")

        output_records = []
        for index, output in enumerate(outputs):
            record = save_array(case_dir / "outputs" / f"a100_output_{index}.npy", output, archive)
            record["index"] = index
            output_records.append(record)
        metadata = {
            "schema_version": 1,
            "testcase_name": name,
            "op_name": "apply_came_part3",
            "op_type": "ApplyCamePart3",
            "provider": "torch",
            "attributes": attrs,
            "input_names": INPUT_NAMES,
            "inputs": input_records,
            "outputs": output_records,
            "provider_result": {"status": "PASS", "api": result.api, "perf": {}},
            "capture_mode": "eager",
            "capture_status": "PASS",
        }
        temporary = meta_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, meta_path)
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"index": ordinal, "testcase_name": name, "status": "PASS"}) + "\n")
        del values, outputs, result
        gc.collect()
        print(f"[{ordinal}/{len(rows)}] DONE {name}", flush=True)


if __name__ == "__main__":
    main()
