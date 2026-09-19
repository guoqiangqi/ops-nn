#!/usr/bin/env python3
"""Reproducible MX A8W4 correctness and performance bench (default: NZ, no bias).

Source the desired CANN/custom package environment before starting each process.
Examples:
  python3 bench.py --cases MAIN01 MAIN16 MAIN64 --check --profile \
      --label rollback --output results/rollback.json
  python3 bench.py --cases all --check --label candidate \
      --output results/candidate.json --timing graph

Profiler timing is the duration of the QuantBatchMatmulV4 device Task, excluding
Python and host launch time. Graph timing captures --iterations calls in one
graph; one replay/Event measurement is divided by that count. Quantiles for the
graph method describe batch means, not individual kernel latency. No Python
loop wall-clock measurement is reported as kernel time.

Every case receives a 16-column correctness smoke check before timing; --check
increases this to --check-cols columns (0 means every column). All M rows and
the complete, unpadded K reduction participate. The CPU reference decodes the
actual FP8/FP4 payload, uses random E8M0 scales, and chunks K and sampled N.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from decimal import Decimal
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import traceback
import zlib

import numpy as np
import torch
import torch_npu


CASES = {
    "MAIN01": (1, 7168, 36864, "bf16"),
    "MAIN16": (16, 7168, 36864, "bf16"),
    "MAIN64": (64, 7168, 36864, "bf16"),
    "EX01": (1, 512, 32768, "bf16"),
    "EX02": (1, 6144, 576, "bf16"),
    "EX03": (1, 6144, 1536, "bf16"),
    "D000": (4, 1904, 1816, "fp16"),
    "D143": (4, 8056, 7944, "bf16"),
    "D263": (64, 7056, 7976, "fp16"),
    "D347": (128, 4256, 7960, "bf16"),
    "D435": (1024, 2184, 3472, "bf16"),
    "D454": (1024, 2656, 7776, "bf16"),
    "D503": (1024, 4952, 8344, "fp16"),
    "D542": (1024, 7224, 3136, "fp16"),
    "EX04": (64, 49856, 13248, "bf16"),
    "EX05": (7, 18560, 30272, "bf16"),
    "EX08": (256, 8192, 12544, "bf16"),
    "EX09": (256, 8192, 14336, "bf16"),
}
ALIASES = {"M1": "MAIN01", "M16": "MAIN16", "M64": "MAIN64"}
FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
CRITERIA = {"relative_l2_max": 0.01, "cosine_min": 0.9999,
            "close_ratio_min": 0.99, "rtol": 0.02, "atol": 0.02}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def loaded_libraries():
    """Read actual mappings after the first op; the environment alone is insufficient."""
    lines = Path("/proc/self/maps").read_text().splitlines()
    selected = [line for line in lines if re.search(r"opapi|opmaster|cust.*\.so", line)]
    paths = sorted({line.split(maxsplit=5)[-1] for line in selected if len(line.split(maxsplit=5)) == 6})
    files = []
    for name in paths:
        p = Path(name)
        entry = {"path": name}
        if p.is_file():
            st = p.stat()
            entry.update(size=st.st_size, mtime_ns=st.st_mtime_ns,
                         sha256=sha256_file(p), resolved_path=str(p.resolve()))
        files.append(entry)
    return {"maps": selected, "files": files}


def environment_metadata(args):
    names = ("ASCEND_CUSTOM_OPP_PATH", "ASCEND_OPP_PATH", "ASCEND_HOME_PATH",
             "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH", "ASCEND_RT_VISIBLE_DEVICES",
             "ASCEND_VISIBLE_DEVICES", "ASCEND_LAUNCH_BLOCKING", "ASCEND_SLOG_PRINT_TO_STDOUT",
             "LD_LIBRARY_PATH", "LD_PRELOAD", "PATH", "PYTHONPATH", "TORCH_DEVICE_BACKEND_AUTOLOAD",
             "TASK_QUEUE_ENABLE", "COMBINED_ENABLE", "ACL_OP_COMPILER_CACHE_MODE",
             "ACL_OP_COMPILER_CACHE_DIR", "ASCEND_WORK_PATH")
    versions = {}
    roots = {Path("/usr/local/Ascend/cann"), Path("/usr/local/Ascend/ascend-toolkit/latest")}
    if os.environ.get("ASCEND_HOME_PATH"):
        roots.add(Path(os.environ["ASCEND_HOME_PATH"]))
    for root in roots:
        for rel in ("version.cfg", "version.info", "opp/version.info", "compiler/version.info"):
            p = root / rel
            if p.is_file():
                versions[str(p.resolve())] = p.read_text(errors="replace")[:8192]
    repo = Path(__file__).resolve().parents[5]
    source = {}
    for key, cmd in (("commit", ["git", "rev-parse", "HEAD"]),
                     ("dirty_status", ["git", "status", "--porcelain", "--untracked-files=no"])):
        try:
            source[key] = subprocess.check_output(cmd, cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": platform.node(), "platform": platform.platform(),
        "python": sys.version, "python_executable": sys.executable,
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "numpy": np.__version__, "torch_path": torch.__file__, "torch_npu_path": torch_npu.__file__,
        "device_index": args.device, "device_name": torch.npu.get_device_name(args.device),
        "device_properties": str(torch.npu.get_device_properties(args.device)),
        "environment": {name: os.environ.get(name) for name in names},
        "toolkit_version_files": versions, "source": source,
        "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(__file__),
        "command": sys.argv, "seed": args.seed,
        "platform_interpretation": "Measured on the recorded device; no 950PR-to-950DT scaling is applied.",
    }


def make_cpu_inputs(m, k, n, seed, bias_dtype=None):
    if k % 2:
        raise ValueError("K must be even for two-FP4-per-byte packing")
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.uniform(-3.0, 3.0, (m, k)).astype(np.float32)).to(torch.float8_e4m3fn)
    # Generate packed bytes directly: avoids an N*K FP4-code allocation for EX04.
    packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
    scale_k = (k + 63) // 64
    # E8M0 finite positive values: byte 126, 127, 128 encodes 0.5, 1, 2.
    scale_x = rng.integers(126, 129, size=(m, scale_k, 2), dtype=np.uint8)
    scale_w = rng.integers(126, 129, size=(n, scale_k, 2), dtype=np.uint8)
    h = hashlib.sha256()
    for value in (x.view(torch.uint8).numpy(), packed, scale_x, scale_w):
        h.update(memoryview(value))
    bias = None
    if bias_dtype is not None:
        bias = torch.from_numpy(rng.uniform(-1.0, 1.0, (1, n)).astype(np.float32)).to(bias_dtype)
        h.update(memoryview(bias.view(torch.uint8).numpy()))
    return {"x": x, "packed": packed, "scale_x": scale_x, "scale_w": scale_w,
            "bias": bias, "digest": h.hexdigest()}


def make_device_op(cpu, output_dtype, device, input_format="nz"):
    x = cpu["x"].to(device)
    packed = torch.from_numpy(cpu["packed"].view(np.int8)).to(device)
    # This A8W4 prologue consumes logical K0=32, i.e. 16 packed bytes.
    # The input dtype tells format_cast that bytes contain FP4; the customize
    # dtype selects FP8's logical C0=32. A plain int8 format_cast(..., 29)
    # silently produces K0=64 and is WRONG for this kernel, even if K is aligned.
    # See ops-math/conversion/npu_format_cast/docs/aclnnNpuFormatCast.md and
    # ops-tensor/examples/weight_quant_batch_matmul_mx/scripts/gen_data.py.
    if input_format == "nz":
        packed = torch_npu.npu_format_cast(
            packed, 29, customize_dtype=torch.float8_e4m3fn,
            input_dtype=torch_npu.float4_e2m1fn_x2)
    weight = packed.transpose(-1, -2)
    sx = torch.from_numpy(cpu["scale_x"].view(np.int8)).to(device)
    sw = torch.from_numpy(cpu["scale_w"].view(np.int8)).to(device).transpose(-3, -2)
    bias = None if cpu["bias"] is None else cpu["bias"].to(device)

    def run():
        return torch_npu.npu_quant_matmul(
            x, weight, sw, pertoken_scale=sx, bias=bias, output_dtype=output_dtype,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            scale_dtype=torch_npu.float8_e8m0fnu, group_sizes=[0, 0, 32])

    info = {"weight_format": int(torch_npu.get_npu_format(weight)),
            "weight_shape": list(weight.shape), "weight_stride": list(weight.stride()),
            "weight_storage_bytes": weight.untyped_storage().nbytes(),
            "weight_nz_logical_k0": 32 if input_format == "nz" else None,
            "weight_nz_packed_c0_bytes": 16 if input_format == "nz" else None,
            "x_scale_shape": list(sx.shape), "weight_scale_shape": list(sw.shape),
            "bias_shape": None if bias is None else list(bias.shape)}
    return run, info


def sample_columns(n, count, seed):
    if count == 0 or count >= n:
        return np.arange(n, dtype=np.int64)
    # Include beginning/end and distributed tile/tail positions deterministically.
    edge_count = min(8, max(1, count // 4))
    cols = set(range(edge_count)) | set(range(n - edge_count, n))
    cols.update(np.linspace(0, n - 1, max(1, count // 2), dtype=np.int64).tolist())
    rng = np.random.default_rng(seed ^ 0xC0FFEE)
    while len(cols) < count:
        cols.add(int(rng.integers(0, n)))
    return np.array(sorted(cols), dtype=np.int64)


def cpu_reference(cpu, cols, dtype, k_chunk=1024, n_chunk=128):
    x = cpu["x"].float()
    m, k = x.shape
    sx = np.exp2(cpu["scale_x"].reshape(m, -1).astype(np.int16) - 127).astype(np.float32)
    ref = torch.zeros((m, len(cols)), dtype=torch.float32)
    for ni in range(0, len(cols), n_chunk):
        selected = cols[ni:ni + n_chunk]
        sw = np.exp2(cpu["scale_w"][selected].reshape(len(selected), -1).astype(np.int16) - 127).astype(np.float32)
        out = ref[:, ni:ni + len(selected)]
        for ki in range(0, k, k_chunk):
            end = min(k, ki + k_chunk)
            raw = cpu["packed"][selected, ki // 2:end // 2]
            w = np.empty((len(selected), end - ki), dtype=np.float32)
            w[:, 0::2] = FP4_LUT[raw & 15]
            w[:, 1::2] = FP4_LUT[raw >> 4]
            groups = np.arange(ki, end) // 32
            a = x[:, ki:end] * torch.from_numpy(sx[:, groups])
            b = torch.from_numpy(w * sw[:, groups])
            out.addmm_(a, b.t())
    if cpu.get("bias") is not None:
        ref += cpu["bias"].float()[:, cols]
    return ref.to(dtype).float()


def accuracy_metrics(actual, expected):
    actual, expected = actual.float(), expected.float()
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    if not finite:
        return {"pass": False, "finite": False, "checked_elements": actual.numel()}
    diff = actual - expected
    norm = torch.linalg.vector_norm(expected.double()).item()
    relative_l2 = torch.linalg.vector_norm(diff.double()).item() / max(norm, 1e-30)
    a_flat, r_flat = actual.double().flatten(), expected.double().flatten()
    if norm == 0:
        cosine = 1.0 if torch.count_nonzero(actual).item() == 0 else 0.0
    else:
        cosine = torch.nn.functional.cosine_similarity(a_flat, r_flat, dim=0).item()
    close_ratio = torch.isclose(actual, expected, rtol=CRITERIA["rtol"], atol=CRITERIA["atol"]).float().mean().item()
    passed = (relative_l2 <= CRITERIA["relative_l2_max"] and cosine >= CRITERIA["cosine_min"]
              and close_ratio >= CRITERIA["close_ratio_min"])
    return {"pass": passed, "finite": True, "checked_elements": actual.numel(),
            "max_abs": diff.abs().max().item(), "mean_abs": diff.abs().mean().item(),
            "relative_l2": relative_l2, "cosine": cosine, "close_ratio": close_ratio}


def summarize(values):
    a = np.asarray(values, dtype=np.float64)
    if not len(a) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("Missing, non-finite or non-positive device timing samples")
    std = statistics.stdev(a.tolist()) if len(a) > 1 else None
    return {"samples": int(len(a)), "mean_us": float(a.mean()), "median_us": float(np.median(a)),
            "std_us": std, "standard_error_us": std / math.sqrt(len(a)) if std is not None else None,
            "min_us": float(a.min()), "max_us": float(a.max()),
            "p10_us": float(np.percentile(a, 10)), "p90_us": float(np.percentile(a, 90)),
            "p95_us": float(np.percentile(a, 95)), "p99_us": float(np.percentile(a, 99))}


def graph_timing(run, args):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(args.iterations):
            output = run()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    values = []
    for _ in range(args.repeats):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000.0 / args.iterations)
    # Keep capture output alive until the last replay has completed.
    del output
    graph.reset()
    return {"method": "npu_graph_event", "unit": "us/op", "summary": summarize(values),
            "repeat_means_us": values, "ops_per_replay": args.iterations,
            "quantile_population": "per-replay batch means",
            "note": "Includes graph/device scheduling overhead; excludes per-op Python launch gaps."}


def extract_task_rows(root):
    paths = sorted(root.rglob("kernel_details.csv"))
    if not paths:
        paths = sorted(root.rglob("op_summary*.csv"))
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for source_row, row in enumerate(csv.DictReader(f), start=2):
                normalized = {re.sub(r"[^a-z0-9]", "", k.lower()): v for k, v in row.items() if k}
                op_type = normalized.get("type", normalized.get("optype", ""))
                name = normalized.get("name", normalized.get("opname", ""))
                if "quantbatchmatmulv4" not in re.sub(r"[^a-z0-9]", "", (op_type + name).lower()):
                    continue
                duration = normalized.get("taskdurationus", normalized.get("durationus"))
                if duration is None:
                    continue
                rows.append({"duration_us": float(duration), "op_type": op_type, "name": name,
                             "task_type": normalized.get("tasktype", normalized.get("acceleratorcore", "")),
                             "block_num": normalized.get("blocknum", ""), "source_csv": str(path),
                             "start_us": normalized.get("taskstarttimeus", normalized.get("starttimeus", "")),
                             "source_row": source_row})
    return rows, [str(p) for p in paths]


def profiler_timing(run, args, root):
    prof_api = torch_npu.profiler
    all_rows, means, source_csvs = [], [], []
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Profiler destination is not empty: {root}; use a new --output")
    root.mkdir(parents=True, exist_ok=True)
    per_repeat = args.profile_export_per_repeat
    session_count = args.repeats if per_repeat else 1
    repeats_per_session = 1 if per_repeat else args.repeats
    for session in range(session_count):
        destination = root / (f"repeat_{session:02d}" if per_repeat else "all_repeats")
        with prof_api.profile(
            activities=[prof_api.ProfilerActivity.CPU, prof_api.ProfilerActivity.NPU],
            record_shapes=False, profile_memory=False, with_stack=False,
            experimental_config=prof_api._ExperimentalConfig(
                profiler_level=prof_api.ProfilerLevel.Level0, export_type=prof_api.ExportType.Text),
            on_trace_ready=prof_api.tensorboard_trace_handler(str(destination), async_mode=False),
        ) as prof:
            for _ in range(repeats_per_session):
                for _ in range(args.iterations):
                    output = run()
                    prof.step()
                # Each group has an explicit device boundary. Exporting the
                # complete case once avoids restarting/analyzing the profiler
                # for every repeat, without folding host gaps into Task time.
                torch.npu.synchronize()
        rows, paths = extract_task_rows(destination)
        expected_count = repeats_per_session * args.iterations
        if len(rows) != expected_count:
            raise RuntimeError(f"Expected {expected_count} QuantBatchMatmulV4 Tasks, got {len(rows)}; inspect {destination}")
        # CSV shards need not be ordered. Decimal avoids rounding microsecond
        # timestamps before assigning consecutive Tasks to synchronized groups.
        try:
            rows.sort(key=lambda row: Decimal(row["start_us"]))
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"Missing/invalid Task start times in {destination}") from exc
        for index, row in enumerate(rows):
            row["repeat"] = session * repeats_per_session + index // args.iterations
            row["iteration"] = index % args.iterations
            row["task_index"] = len(all_rows) + index
        all_rows.extend(rows)
        source_csvs.extend(paths)
        for start in range(0, len(rows), args.iterations):
            means.append(statistics.mean(row["duration_us"] for row in rows[start:start + args.iterations]))
        del output
    if len(all_rows) != args.repeats * args.iterations:
        raise RuntimeError("Profile Task count does not match repeats * iterations")
    with (root / "task_times.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    values = [row["duration_us"] for row in all_rows]
    return {"method": "profiler_device_task", "unit": "us/op", "summary": summarize(values),
            "repeat_means_summary": summarize(means), "repeat_means_us": means,
            "export_sessions": session_count,
            "repeat_definition": "Consecutive groups of iterations Tasks, with NPU synchronize after each group",
            "quantile_population": "individual QuantBatchMatmulV4 device Tasks",
            "task_types": sorted({row["task_type"] for row in all_rows}),
            "block_nums": sorted({row["block_num"] for row in all_rows}),
            "task_times_csv": str(root / "task_times.csv"), "source_csvs": source_csvs,
            "note": "Device Task duration excludes Python/host launch time; repeated inputs use warm-cache behavior. Raw profiler CSV files are retained without filtering."}


def run_case(tag, args):
    m, k, n, dtype_name = args.case_specs[tag]
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    seed = (args.seed + zlib.crc32(tag.encode())) % 2**32
    result = {"tag": tag, "shape_mkn": [m, k, n], "output_dtype": dtype_name,
              "seed": seed, "bias": args.bias, "weight_transpose": True,
              "weight_layout": args.input_format.upper(),
              "k_tail_64": k % 64, "logical_packed_weight_bytes": n * k // 2}
    cpu = make_cpu_inputs(m, k, n, seed, dtype if args.bias else None)
    result["input_sha256"] = cpu["digest"]
    run, result["inputs"] = make_device_op(cpu, dtype, f"npu:{args.device}", args.input_format)
    output = run()
    torch.npu.synchronize()
    actual = output.cpu().float()
    cols = sample_columns(n, args.check_cols if args.check else 16, seed)
    expected = cpu_reference(cpu, cols, dtype, args.reference_k_chunk)
    accuracy = accuracy_metrics(actual[:, cols], expected)
    accuracy.update(sample_columns=cols.tolist(), all_rows_checked=True,
                    full_k_checked=k, criteria=CRITERIA, mode="sampled" if len(cols) < n else "full")
    result["accuracy"] = accuracy
    if args.compare_outputs:
        source = Path(args.compare_outputs) / f"{tag}.npz"
        with np.load(source, allow_pickle=False) as previous:
            if str(previous["input_sha256"]) != cpu["digest"]:
                raise ValueError(f"Input fingerprint differs from {source}")
            if list(previous["actual"].shape) != [m, n]:
                raise ValueError(f"Output shape differs from {source}")
            result["output_comparison"] = accuracy_metrics(actual, torch.from_numpy(previous["actual"]))
            result["output_comparison"]["source"] = str(source)
    if args.save_outputs:
        destination = Path(args.save_outputs)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{tag}.npz"
        np.savez(path, actual=actual.numpy(), input_sha256=np.array(cpu["digest"]),
                 seed=np.array(seed), shape_mkn=np.array([m, k, n]))
        result["saved_output"] = str(path.resolve())
    result["pass"] = accuracy["pass"] and result.get("output_comparison", {}).get("pass", True)
    if not result["pass"]:
        result["timing_valid"] = False
        return result
    del expected, actual, output, cpu
    gc.collect()
    for _ in range(args.warmup):
        output = run()
    torch.npu.synchronize()
    timing_method = "profiler" if args.profile else args.timing
    if timing_method == "profiler":
        root = Path(args.output).resolve().with_suffix("")
        result["timing"] = profiler_timing(run, args, root.parent / (root.name + "_profiles") / tag)
    else:
        result["timing"] = graph_timing(run, args)
    result["timing_valid"] = True
    return result


def normalize_case(value, suggested_tag=None):
    """Return a safe label and (M, K, N, dtype) from CLI/JSON/CSV data."""
    tag = suggested_tag
    if isinstance(value, str):
        if "=" in value:
            tag, value = value.split("=", 1)
        fields = [part.strip() for part in value.split(",")]
    elif isinstance(value, dict):
        tag = value.get("tag", value.get("label", tag))
        shape = value.get("shape_mkn")
        if shape is None:
            shape = [value.get(name) for name in ("m", "k", "n")]
        fields = list(shape) + [value.get("dtype", value.get("output_dtype", "bf16"))]
    elif isinstance(value, (tuple, list)):
        fields = list(value)
    else:
        raise ValueError("Cases must be shape strings, four-element arrays, or objects")
    if len(fields) != 4:
        raise ValueError(f"Expected M,K,N,dtype; got {fields!r}")
    dimensions = tuple(int(dim) for dim in fields[:3])
    if min(dimensions) <= 0 or dimensions[1] % 8:
        raise ValueError(f"M/K/N must be positive and MX A8W4 requires K aligned to 8: {dimensions}")
    dtype = str(fields[3]).lower().removeprefix("torch.")
    dtype = {"bfloat16": "bf16", "float16": "fp16", "half": "fp16"}.get(dtype, dtype)
    if dtype not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported output dtype: {fields[3]!r}")
    if not tag:
        tag = f"S_M{dimensions[0]}_K{dimensions[1]}_N{dimensions[2]}_{dtype}"
    tag = str(tag).strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_.-]{0,127}", tag):
        raise ValueError(f"Invalid case label: {tag!r}")
    return tag, (*dimensions, dtype)


def read_case_file(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            return [normalize_case(row) for row in csv.DictReader(f)]
    with path.open(encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and "cases" in data:
        data = data["cases"]
    if isinstance(data, dict):
        return [normalize_case(value, tag) for tag, value in data.items()]
    if isinstance(data, list):
        return [normalize_case(value) for value in data]
    raise ValueError(f"Case file must contain a case list or label-to-shape object: {path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", help="Tags, comma-separated tags, or all/main/decode/prefill")
    p.add_argument("--shape", action="append", default=[], metavar="[TAG=]M,K,N,DTYPE",
                   help="Append a custom shape; repeat this option to specify several shapes")
    p.add_argument("--case-file", action="append", default=[], metavar="PATH",
                   help="Append cases from JSON or CSV; repeatable")
    p.add_argument("--input-format", choices=["nd", "nz"], default="nz", help="Weight storage format")
    p.add_argument("--bias", action="store_true", help="Add random bias in the output dtype")
    p.add_argument("--label", default="unlabeled", help="Package/build/experiment label")
    p.add_argument("--output", default="mxa8w4_results.json")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--timing", choices=["graph", "profiler"], default="graph")
    p.add_argument("--profile", action="store_true", help="Use profiler Task timing and retain trace/Task CSVs")
    p.add_argument("--profile-export-per-repeat", action="store_true",
                   help="Export one profiler session per repeat; default exports one session per case")
    p.add_argument("--check", action="store_true", help="Thorough sampled reference check (16-column smoke check is always on)")
    p.add_argument("--check-cols", type=int, default=256, help="Reference output columns; 0 checks all columns")
    p.add_argument("--reference-k-chunk", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20260914)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--save-outputs", metavar="DIRECTORY")
    p.add_argument("--compare-outputs", metavar="DIRECTORY")
    p.add_argument("--list-cases", action="store_true", help="Print case table without initializing the NPU")
    args = p.parse_args()
    if min(args.iterations, args.repeats, args.cpu_threads) <= 0 or args.warmup < 0 or args.check_cols < 0:
        p.error("iterations/repeats/cpu-threads must be positive; warmup/check-cols must be nonnegative")
    if args.reference_k_chunk <= 0 or args.reference_k_chunk % 2:
        p.error("reference-k-chunk must be positive and even")
    args.case_specs = dict(CASES)
    custom = []
    try:
        for path in args.case_file:
            custom.extend(read_case_file(path))
        custom.extend(normalize_case(shape) for shape in args.shape)
        for tag, shape in custom:
            if tag in args.case_specs and args.case_specs[tag] != shape:
                raise ValueError(f"Case {tag} already has a different shape")
            args.case_specs[tag] = shape
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))
    if args.cases is None:
        # A custom shape request runs only those shapes, unless --cases also
        # explicitly selects the built-in suite. No-argument behavior stays 18 cases.
        args.cases = [] if custom else ["all"]
    requested = []
    groups = {"all": list(CASES), "main": list(CASES)[:3],
              "decode": [tag for tag, shape in CASES.items() if shape[0] <= 64],
              "prefill": [tag for tag, shape in CASES.items() if shape[0] >= 128]}
    for item in args.cases:
        for tag in item.split(","):
            tag = tag.strip()
            requested.extend(groups.get(tag.lower(), [ALIASES.get(tag.upper(), tag.upper())]))
    requested.extend(tag for tag, _ in custom)
    args.case_tags = list(dict.fromkeys(requested))
    unknown = set(args.case_tags) - set(args.case_specs)
    if unknown:
        p.error(f"Unknown cases: {sorted(unknown)}")
    if args.input_format == "nz":
        unaligned = [tag for tag in args.case_tags if args.case_specs[tag][2] % 8]
        if unaligned:
            p.error(f"The NZ A8W4 API requires N aligned to 8: {unaligned}")
    return args


def write_report(path, report):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    args = parse_args()
    if args.list_cases:
        for tag in args.case_tags:
            print(tag, *args.case_specs[tag], sep="\t")
        return 0
    torch.set_num_threads(args.cpu_threads)
    torch.npu.set_device(args.device)
    report = {"schema_version": 1, "label": args.label, "configuration": vars(args),
              "metadata": environment_metadata(args), "cases": [], "all_pass": False,
              "completed": False}
    write_report(args.output, report)
    for tag in args.case_tags:
        print(f"[{tag}] {args.case_specs[tag]}: preparing/checking", flush=True)
        try:
            with torch.inference_mode():
                result = run_case(tag, args)
        except Exception as exc:
            result = {"tag": tag, "shape_mkn": list(args.case_specs[tag][:3]), "pass": False,
                      "timing_valid": False, "error": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc()}
        report["cases"].append(result)
        # Capture opapi/master after lazy loading by the first operator call.
        if "loaded_libraries" not in report["metadata"] or not result.get("pass"):
            report["metadata"]["loaded_libraries"] = loaded_libraries()
        write_report(args.output, report)
        if result.get("timing_valid"):
            timing = result["timing"]["summary"]
            print(f"[{tag}] PASS {result['timing']['method']}: mean={timing['mean_us']:.4f} us, "
                  f"median={timing['median_us']:.4f} us, p95={timing['p95_us']:.4f} us", flush=True)
        else:
            print(f"[{tag}] FAIL: {result.get('error', result.get('accuracy'))}", flush=True)
        gc.collect()
        # A failing device operation may leave an unusable stream. Do not hide it
        # with successive cases or claim that partial results are a full baseline.
        if "error" in result:
            break
        torch.npu.empty_cache()
    report["completed"] = len(report["cases"]) == len(args.case_tags)
    report["all_pass"] = report["completed"] and all(r["pass"] and r.get("timing_valid") for r in report["cases"])
    write_report(args.output, report)
    print(f"Report: {Path(args.output).resolve()}; all_pass={report['all_pass']}", flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
