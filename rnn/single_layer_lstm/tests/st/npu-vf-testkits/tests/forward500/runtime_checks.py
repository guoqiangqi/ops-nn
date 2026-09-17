"""One pinned tester VF LSTM forward; CUDA default dispatch, no backend coercion.

CPU-only commands build a four-row manifest or validate existing NPY inputs.
Execution/preflight require Python 3.12, NumPy 2.1.3 and an exact official-wheel
version supplied by the caller. This file never installs packages or scores outputs.
"""
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

NAMES = {
    75: "vf_forward__large__T1_B2_I8192_H8192__fp32_L1_time_first_train__fan_in_scaled",
    221: "vf_forward__interface__T3_B5_I33_H17__fp32_L3_time_first_train__balanced",
    295: "vf_forward__special__T3_B5_I33_H17__bf16_L1_time_first_train__overflow_stress",
    298: "vf_forward__special__T4_B16_I512_H128__bf16_L1_time_first_train__overflow_stress",
}
CHUNKS = {75: (8, "reconstructed-chunk008"), 221: (23, "reconstructed-chunk023"),
          295: (30, "reconstructed-chunk030-v2"), 298: (30, "reconstructed-chunk030-v2")}
WHEELS = {"2.12.1+cu126": "12.6", "2.12.1+cu130": "13.0", "2.12.1+cu132": "13.2"}
ATTR_KEYS = ("has_biases", "num_layers", "dropout", "train", "bidirectional", "batch_first")
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING",
            "CUDA_LAUNCH_BLOCKING", "CUDA_CACHE_DISABLE", "CUDA_CACHE_PATH",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE",
            "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_SIZE",
            "CUDNN_CONV_WSCAP_DBG", "TORCH_CUDNN_V8_API_DISABLED", "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT",
            "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "LD_LIBRARY_PATH", "LD_PRELOAD")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump_new(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def read_row(csv_path, idx):
    with Path(csv_path).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["testcase_name"] == NAMES[idx]]
    require(len(rows) == 1, "Expected exactly one pinned named row")
    row = rows[0]
    attrs = ast.literal_eval(row["attributes"])
    require(set(attrs) == set(ATTR_KEYS), "Unexpected attributes")
    require(attrs["has_biases"] is True and attrs["dropout"] == 0.0
            and attrs["train"] is True and attrs["bidirectional"] is False
            and attrs["batch_first"] is False, "Outside scoped four-row contract")
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes = ast.literal_eval(row["tensor_dtypes"])
    flat_shapes = [list(s) for s in (shapes[0], *shapes[1], *shapes[2])]
    flat_dtypes = [dtypes[0], *dtypes[1], *dtypes[2]]
    require(len(flat_shapes) == len(flat_dtypes) == 3 + 4 * attrs["num_layers"], "Input count drift")
    return row, attrs, flat_shapes, flat_dtypes


def build_manifest(root, destination):
    """Pin metadata by agreeing existing CPU replay receipts and reconstruction receipts."""
    result = {"schema": 1, "scope": "only tester original forward 75/221/295/298",
              "provenance": "existing CPU replay receipts cross-checked against reconstruction manifests and CSV",
              "cases": {}}
    for idx, (chunk, subdir) in CHUNKS.items():
        csv_path = root / "cases" / f"lti-fwd-{chunk:03d}.csv"
        cpu_path = root / "replay-cpu" / f"idx{idx:04d}-cpu-environment.json"
        recon_path = root / subdir / "manifest.json"
        row, attrs, shapes, dtypes = read_row(csv_path, idx)
        cpu = json.loads(cpu_path.read_text())
        recon = json.loads(recon_path.read_text())
        matches = [c for c in recon["cases"] if c["target_idx"] == idx]
        require(len(matches) == 1, "Missing reconstructed target row")
        case = matches[0]
        require(cpu["idx"] == idx and cpu["name"] == case["name"] == NAMES[idx], "Case identity drift")
        require(cpu["backend"] == "cpu" and cpu["attributes"] == attrs, "CPU receipt attribute drift")
        require(cpu["csv_sha256"] == recon["csv_sha256"] == sha(csv_path), "CSV hash drift")
        require(len(case["inputs"]) == len(shapes), "Reconstruction count drift")
        pins = []
        for i, (shape, dtype, item) in enumerate(zip(shapes, dtypes, case["inputs"])):
            filename = f"input_{i}.npy"
            require(item["index"] == i and item["shape"] == shape and item["dtype"] == dtype,
                    "Reconstruction shape/dtype drift")
            require(cpu["inputs_sha256"][filename] == item["saved_sha256"], "CPU/reconstruction byte drift")
            pins.append({"index": i, "filename": filename, "shape": shape, "dtype": dtype,
                         "npy_sha256": item["saved_sha256"], "raw_sha256": item["raw_sha256"],
                         "nbytes": item["nbytes"]})
        require(set(cpu["inputs_sha256"]) == {p["filename"] for p in pins}, "Unexpected CPU receipt input")
        result["cases"][str(idx)] = {
            "name": NAMES[idx], "attributes": attrs, "csv_sha256": sha(csv_path), "inputs": pins,
            "cpu_receipt_sha256": sha(cpu_path), "reconstruction_manifest_sha256": sha(recon_path),
            "csv_relative": str(csv_path.relative_to(root)),
            "inputs_relative": f"{subdir}/idx{idx:04d}",
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    dump_new(destination, result)
    print(json.dumps({"manifest": str(destination), "sha256": sha(destination)}))


def validate_inputs(manifest_path, manifest_sha, idx, csv_path, inputs_dir):
    require(sha(manifest_path) == manifest_sha, "Manifest SHA256 mismatch")
    manifest = json.loads(manifest_path.read_text())
    require(manifest["schema"] == 1 and set(manifest["cases"]) == {str(i) for i in NAMES},
            "Manifest must contain exactly the four scoped cases")
    pin = manifest["cases"][str(idx)]
    _, attrs, shapes, dtypes = read_row(csv_path, idx)
    require(pin["name"] == NAMES[idx] and attrs == pin["attributes"], "Pinned attribute drift")
    require(sha(csv_path) == pin["csv_sha256"], "Pinned CSV mismatch")
    require(len(pin["inputs"]) == len(shapes), "Pinned input count drift")
    require({f.name for f in inputs_dir.glob("input_*.npy")} == {p["filename"] for p in pin["inputs"]},
            "Missing/extra indexed input files")
    arrays = []
    for i, (p, shape, dtype) in enumerate(zip(pin["inputs"], shapes, dtypes)):
        require(p["index"] == i and p["filename"] == f"input_{i}.npy"
                and p["shape"] == shape and p["dtype"] == dtype, "Pinned input schema drift")
        path = inputs_dir / p["filename"]
        require(sha(path) == p["npy_sha256"], f"Input file hash mismatch: {path.name}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        expected_dtype = np.dtype("V2") if dtype == "bfloat16" else np.dtype(dtype)
        require(list(arr.shape) == shape and arr.dtype == expected_dtype and arr.flags.c_contiguous,
                f"Input shape/dtype/layout mismatch: {path.name}")
        require(arr.nbytes == p["nbytes"], "Input size mismatch")
        require(hashlib.sha256(memoryview(arr).cast("B")).hexdigest() == p["raw_sha256"],
                f"Input raw byte mismatch: {path.name}")
        arrays.append(arr)
    return pin, arrays


def package_versions():
    return dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                       if d.metadata["Name"] and (d.metadata["Name"].lower().startswith(("nvidia-", "cuda-", "torch", "triton"))
                                                   or d.metadata["Name"].lower() in ("numpy", "ml-dtypes"))))


def loaded_libraries():
    groups = {k: [] for k in ("libcuda", "libcudart", "libcudnn", "libcublas", "libnvrtc", "libtorch")}
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return {"status": "unknown", "reason": "/proc/self/maps unavailable", "groups": groups}
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6 or not fields[5].startswith("/"):
            continue
        mapped = fields[5]
        path = Path(mapped.removesuffix(" (deleted)"))
        name = path.name
        group = next((g for g in groups if re.match(re.escape(g) + r"(?:[_.]|\.so)", name)), None)
        # libcudnn_* / libcublasLt / libnvrtc-builtins are members of their library families.
        if group is None:
            group = next((g for g in ("libcudnn", "libcublas", "libnvrtc") if name.startswith(g)), None)
        if group:
            rec = {"mapped_path": mapped, "resolved_path": str(path.resolve()), "exists": path.exists()}
            if rec not in groups[group]:
                groups[group].append(rec)
    return {"status": "observed", "groups": groups,
            "empty_group_meaning": "not observed loaded, not an inferred library version"}


def validate_library_isolation(libraries, runtime_prefix=None):
    require(libraries["status"] == "observed", "Loaded library provenance unavailable")
    prefix = Path(runtime_prefix or sys.prefix).resolve()
    for family, records in libraries["groups"].items():
        if family == "libcuda":
            continue  # The compatibility driver outside the virtualenv is explicitly allowed.
        for record in records:
            require(record["exists"], f"Deleted/missing loaded library: {record}")
            for key in ("mapped_path", "resolved_path"):
                require(not record[key].startswith("/usr/local/lib/python3.12/dist-packages/"),
                        f"Global Python library contamination: {record[key]}")
                require(Path(record[key]).is_relative_to(prefix),
                        f"Numeric library outside runtime prefix {prefix}; explicit qualification required: {record[key]}")


def driver_info():
    # Documented read-only NVIDIA CLI; no guessed ctypes ABI or version decoding.
    cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader,nounits"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if p.returncode == 0 and p.stdout.strip():
            return {"status": "observed", "query": cmd, "gpu_rows": list(csv.reader(p.stdout.splitlines()))}
        return {"status": "unknown", "query": cmd, "returncode": p.returncode, "error": p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"status": "unknown", "query": cmd, "error": str(e)}


def backend_flags(torch):
    return {"cudnn_enabled": torch.backends.cudnn.enabled,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "fp16_accumulation": getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", "unknown")}


def run(a):
    require(a.out is not None, "--out required")
    a.out.mkdir(parents=True, exist_ok=True)
    prefix = "preflight" if a.preflight else f"idx{a.idx:04d}-cuda"
    metadata_path = a.out / f"{prefix}-environment.json"
    trace_path = a.out / f"{prefix}-trace.json"
    dest = a.out / f"{prefix}.npz"
    require(not any(p.exists() for p in (metadata_path, trace_path, dest)), "Refusing to overwrite case outputs")
    # An exclusive reservation prevents overlapping same-case writers, including failed runs.
    dump_new(a.out / f"{prefix}-reservation.json", {"pid": os.getpid(), "script_sha256": sha(__file__)})
    env = {"status": "incomplete", "scope": "one forward only, no backward, not a performance benchmark",
           "script_sha256": sha(__file__), "python": sys.version, "platform": platform.platform(),
           "numpy": np.__version__, "environment_allowlist": {k: os.environ.get(k) for k in ENV_KEYS}}
    try:
        if not a.preflight:
            pin, arrays = validate_inputs(a.manifest, a.manifest_sha256, a.idx, a.csv, a.inputs)
            env.update(idx=a.idx, name=pin["name"], attributes=pin["attributes"],
                       manifest_sha256=a.manifest_sha256, input_pins=pin["inputs"], csv_sha256=sha(a.csv),
                       inputs_sha256={p["filename"]: p["npy_sha256"] for p in pin["inputs"]},
                       reference_contract="tester-vf-default-cuda-dispatch")
        require(sys.version_info[:2] == (3, 12), "Python 3.12 required")
        require(np.__version__ == "2.1.3", "NumPy 2.1.3 required")
        for key in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE"):
            require(key not in os.environ, f"Unset {key} in the invoking shell (empty string is still set)")
        require(not os.environ.get("LD_PRELOAD"), "LD_PRELOAD not permitted for official-wheel replay")
        import torch
        env.update(torch=str(torch.__version__), torch_git_version=getattr(torch.version, "git_version", "unknown"),
                   torch_file=str(Path(torch.__file__).resolve()), cuda_build=torch.version.cuda,
                   packages=package_versions(), torch_build_config=torch.__config__.show(),
                   runtime_prefix=str(Path(sys.prefix).resolve()))
        require(str(torch.__version__) == a.expected_torch and torch.version.cuda == WHEELS[a.expected_torch],
                "Wrong torch wheel/CUDA build; no fallback")
        require(sys.platform == "linux", "Linux /proc library provenance required")
        env["backend_defaults"] = backend_flags(torch)
        require(torch.backends.cudnn.enabled, "Expected default cuDNN enabled; do not force dispatch")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        env["backend_effective"] = backend_flags(torch)
        require(env["backend_effective"]["cudnn_allow_tf32"] and env["backend_effective"]["matmul_allow_tf32"],
                "TF32 permission did not take effect")
        torch.cuda.init()
        props = torch.cuda.get_device_properties(0)
        require("A100" in props.name and (props.major, props.minor) == (8, 0), "Expected authorized A100 / CC 8.0")
        env.update(device=props.name, device_uuid=str(getattr(props, "uuid", "unknown")),
                   compute_capability=[props.major, props.minor], visible_device_count=torch.cuda.device_count(),
                   selected_logical_device=0, cudnn=torch.backends.cudnn.version(), driver=driver_info())
        env["libraries_after_init"] = loaded_libraries()
        validate_library_isolation(env["libraries_after_init"])
        if a.preflight:
            env.update(status="preflight_ok_not_execution_qualified", operator_executed=False,
                       qualification="CUDA initialization only; no tensor operations or operator outputs")
        else:
            tensors = []
            for arr, p in zip(arrays, pin["inputs"]):
                if p["dtype"] == "bfloat16":
                    host = torch.from_numpy(arr.view("<i2").copy()).view(torch.bfloat16)
                else:
                    host = torch.from_numpy(arr.copy())
                tensors.append(host.to("cuda:0"))
            require(all(t.dtype == tensors[0].dtype and not t.requires_grad for t in tensors), "Input dtype/grad drift")
            env["input_torch_dtype"] = str(tensors[0].dtype)
            env["cudnn_is_acceptable_input"] = torch.backends.cudnn.is_acceptable(tensors[0])
            tail = [pin["attributes"][k] for k in ATTR_KEYS]
            torch.cuda.synchronize()
            require(torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities(),
                    "CUDA profiler unavailable; cannot qualify actual dispatch")
            require(torch.is_grad_enabled(), "Expected original replay default GradMode enabled")
            with torch.autocast(device_type="cuda", enabled=False):
                env["execution_autocast_enabled"] = torch.is_autocast_enabled("cuda")
                env["execution_grad_enabled"] = torch.is_grad_enabled()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    result = torch._VF.lstm(tensors[0], tensors[1:3], tensors[3:], *tail)
                    torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace_path))
            trace = json.loads(trace_path.read_text())
            events = trace.get("traceEvents", [])
            kernels = sorted({e["name"] for e in events if e.get("cat") == "kernel"})
            apis = sorted({e["name"] for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")})
            ops = sorted({e.key for e in prof.key_averages()})
            env.update(cuda_kernels=kernels, cuda_apis=apis, profiler_operator_keys=ops,
                       trace_sha256=sha(trace_path))
            require(kernels and apis and "aten::lstm" in ops, "Incomplete CUDA kernel/API/VF profiler evidence")
            env["actual_backend"] = ("cudnn" if "aten::_cudnn_rnn" in ops else
                                     "native_cuda" if "aten::_thnn_fused_lstm_cell" in ops else
                                     "other_cuda_observed")
            require(len(result) == 3 and all(t.device.type == "cuda" and t.dtype == tensors[0].dtype for t in result),
                    "Output arity/device/dtype drift")
            xshape, hshape = arrays[0].shape, arrays[1].shape
            expected_shapes = [(xshape[0], xshape[1], hshape[-1]), tuple(hshape), tuple(hshape)]
            require([tuple(t.shape) for t in result] == expected_shapes, "Output shape drift")
            env["output_torch_dtypes_before_save"] = [str(t.dtype) for t in result]
            env["libraries_after_forward"] = loaded_libraries()
            validate_library_isolation(env["libraries_after_forward"])
            env["backend_after_forward"] = backend_flags(torch)
            require(env["backend_after_forward"] == env["backend_effective"], "Backend flags changed during forward")
            require(env["libraries_after_forward"]["groups"]["libcuda"]
                    and env["libraries_after_forward"]["groups"]["libcudart"], "CUDA library paths missing")
            env["driver_version_qualification"] = env["driver"]["status"]
            require(env["driver"]["status"] == "observed", "Driver version unavailable: incomplete provenance")
            # Cast only AFTER copying the original CUDA result to CPU for persistence.
            outputs = {k: t.detach().cpu().to(torch.float64).numpy()
                       for k, t in zip(("y", "h_n", "c_n"), result)}
            np.savez(dest, **outputs)
            env["output_sha256"] = sha(dest)
            env["outputs"] = {k: {"shape": list(v.shape), "finite": int(np.isfinite(v).sum()),
                                   "nan": int(np.isnan(v).sum()), "posinf": int(np.isposinf(v).sum()),
                                   "neginf": int(np.isneginf(v).sum())} for k, v in outputs.items()}
            env.update(status="qualified", operator_executed=True,
                       qualification="pinned inputs + exact runtime + default CUDA dispatch + kernel/API trace + output saved",
                       reference_contract_qualified=True, precision_scored=False, performance_claim=False)
    except Exception as e:
        env.update(status="failed", error_type=type(e).__name__, error=str(e))
        dump_new(metadata_path, env)
        raise
    dump_new(metadata_path, env)
    print(json.dumps({"status": env["status"], "metadata": str(metadata_path)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-manifest", type=Path, metavar="TESTER_REPORT_ROOT")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256")
    p.add_argument("--idx", type=int, choices=sorted(NAMES))
    p.add_argument("--csv", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--expected-torch", choices=sorted(WHEELS))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--validate-inputs-only", action="store_true")
    a = p.parse_args()
    if a.build_manifest:
        require(not a.preflight and not a.validate_inputs_only, "Conflicting build mode")
        return build_manifest(a.build_manifest, a.manifest)
    if not a.preflight:
        require(all(x is not None for x in (a.manifest_sha256, a.idx, a.csv, a.inputs)),
                "--manifest-sha256, --idx, --csv and --inputs required")
    if a.validate_inputs_only:
        pin, arrays = validate_inputs(a.manifest, a.manifest_sha256, a.idx, a.csv, a.inputs)
        print(json.dumps({"status": "inputs_validated_only", "idx": a.idx, "input_count": len(arrays),
                          "operator_executed": False, "runtime_qualified": False,
                          "manifest_sha256": a.manifest_sha256}))
        return
    require(a.expected_torch in WHEELS, "--expected-torch required")
    run(a)


if __name__ == "__main__":
    main()
