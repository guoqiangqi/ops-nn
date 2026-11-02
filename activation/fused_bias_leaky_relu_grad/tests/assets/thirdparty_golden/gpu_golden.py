#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""GPU golden CLI for FusedBiasLeakyReluGrad.

Consumes NPU dump inputs, computes the golden output on GPU using PyTorch,
and writes .npy outputs + manifest. Supports --perf for performance testing.

Computation order aligned with NPU implementation:
  Step 1: Mul  - tmp = y_grad * coef   (vector multiply)
  Step 2: Muls - dst  = tmp * scale    (scalar multiply)

References:
  - NPU golden: C:\\dev\\ops\\fusedbiasgrad\\golden.py
  - Example:    ascendc-new-precision-test/examples/a5_torch_add_smoke/golden/gpu_golden.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU golden for FusedBiasLeakyReluGrad"
    )
    parser.add_argument("--case-file", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--perf-method", choices=("graph", "batched"), default="graph")
    parser.add_argument("--perf-warmup", type=int, default=20)
    parser.add_argument("--perf-iters", type=int, default=100)
    parser.add_argument("--perf-repeats", type=int, default=10)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    return parser.parse_args()


def read_cases(case_file: Path) -> list[dict[str, str]]:
    with case_file.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def find_input_path(input_dir: Path, testcase_name: str, index: int) -> Path:
    candidates = [
        input_dir / f"{testcase_name}_dyn_input_{index}.npy",
        input_dir / f"{testcase_name}_input_{index}.npy",
        input_dir / f"{testcase_name}_dyn_input_tensor_{index}.npy",
        input_dir / f"{testcase_name}_input_tensor_{index}.npy",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"missing input {index} for {testcase_name}: {[str(c) for c in candidates]}"
    )


def load_input(
    input_dir: Path, testcase_name: str, index: int
) -> tuple[Path, np.ndarray]:
    p = find_input_path(input_dir, testcase_name, index)
    return p, np.load(p, allow_pickle=False)


def parse_attributes(raw: str) -> dict[str, object]:
    if not raw.strip():
        return {}
    val = ast.literal_eval(raw)
    if not isinstance(val, dict):
        raise ValueError(f"attributes must be dict: {raw}")
    return val


def parse_shapes(raw: str) -> list[list[int]]:
    if not raw.strip():
        return []
    val = ast.literal_eval(raw)
    if isinstance(val, (list, tuple)):
        return [list(s) for s in val]
    return []


def parse_dtypes(raw: str) -> list[str]:
    if not raw.strip():
        return []
    val = ast.literal_eval(raw)
    if isinstance(val, (list, tuple)):
        return [str(d) for d in val]
    return []


def numpy_to_torch(arr: np.ndarray, device, allow_cpu: bool):
    if arr.dtype.kind == "V" and arr.dtype.itemsize == 2:
        u16 = arr.view(np.uint16)
        t = torch.from_numpy(u16.copy()).to(device)
        return t.view(torch.bfloat16)

    np_dtype = arr.dtype
    torch_dtype = {
        np.dtype(np.float32): torch.float32,
        np.dtype(np.float16): torch.float16,
        np.dtype(np.float64): torch.float64,
    }.get(np_dtype, torch.float32)
    return torch.from_numpy(arr.astype(np.float32)).to(torch_dtype).to(device)


def torch_to_numpy(t) -> np.ndarray:
    if t.dtype == torch.bfloat16:
        arr = t.view(torch.int16).cpu().numpy()
        return arr.view(np.dtype((np.void, 2)))
    return t.detach().cpu().numpy()


def compute_golden(
    y_grad_t, features_t, negative_slope: float, scale: float, promote: bool = True
):
    orig_dtype = y_grad_t.dtype
    if promote and orig_dtype != torch.float32:
        y_grad_t = y_grad_t.to(torch.float32)
        features_t = features_t.to(torch.float32)

    # NPU order: Step 1 - coef = where(features > 0, 1.0, negative_slope)
    positive_mask = features_t > 0
    coef = torch.where(
        positive_mask,
        torch.ones_like(features_t),
        torch.full_like(features_t, negative_slope),
    )

    # NPU order: Step 2 - Mul: tmp = y_grad * coef (vector multiply)
    tmp = y_grad_t * coef

    # NPU order: Step 3 - Muls: dst = tmp * scale (scalar multiply)
    x_grad = tmp * scale

    return x_grad.to(orig_dtype)


def get_device(allow_cpu: bool):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA not available; pass --allow-cpu-fallback for debugging")


def write_manifest(
    path: Path, outputs: list[dict], seed: str, device_info: dict | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "fused-bias-leaky-relu-grad-gpu-v1",
        "seed": seed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "outputs": outputs,
    }
    if device_info:
        manifest["device"] = device_info
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_input_sha_manifest(
    path: Path, input_paths: list[Path], base_dir: Path
) -> None:
    entries = [
        {
            "path": p.resolve().relative_to(base_dir.resolve()).as_posix(),
            "sha256": sha256_file(p),
        }
        for p in input_paths
    ]
    entries.sort(key=lambda x: x["path"])
    path.write_text(
        json.dumps({"files": entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_precision(args, device) -> None:
    case_file = Path(args.case_file)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict] = []
    input_paths: list[Path] = []

    for row in read_cases(case_file):
        tc_name = row["testcase_name"]
        attrs = parse_attributes(row.get("attributes", ""))
        neg_slope = float(attrs.get("negativeSlope", 0.2))
        scale = float(attrs.get("scale", 1.414213562373))

        grad_path, grad_np = load_input(input_dir, tc_name, 0)
        feat_path, feat_np = load_input(input_dir, tc_name, 1)
        input_paths.extend([grad_path, feat_path])

        grads_t = numpy_to_torch(grad_np, device, args.allow_cpu_fallback)
        feats_t = numpy_to_torch(feat_np, device, args.allow_cpu_fallback)

        result_t = compute_golden(grads_t, feats_t, neg_slope, scale)
        result_np = torch_to_numpy(result_t)

        rel = f"{tc_name}_output_0.npy"
        np.save(output_dir / rel, result_np)
        outputs.append(
            {
                "testcase_name": tc_name,
                "api_name": row.get("api_name", ""),
                "path": rel,
                "dtype": str(result_np.dtype),
                "shape": list(result_np.shape),
            }
        )

    manifest_path = Path(args.manifest)
    device_info = {
        "type": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
    }
    print(f"[GPU Golden] Device: {device_info}")
    write_manifest(manifest_path, outputs, args.seed, device_info)
    write_input_sha_manifest(
        manifest_path.parent / "input_sha256_manifest.json", input_paths, input_dir
    )


def run_perf(args, device) -> int:
    case_file = Path(args.case_file)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases_data = []
    for row in read_cases(case_file):
        tc_name = row["testcase_name"]
        attrs = parse_attributes(row.get("attributes", ""))
        neg_slope = float(attrs.get("negativeSlope", 0.2))
        scale = float(attrs.get("scale", 1.414213562373))
        shapes = parse_shapes(row.get("tensor_view_shapes", ""))
        dtypes = parse_dtypes(row.get("tensor_dtypes", ""))

        _, grad_np = load_input(input_dir, tc_name, 0)
        _, feat_np = load_input(input_dir, tc_name, 1)

        grads_t = numpy_to_torch(grad_np, device, args.allow_cpu_fallback)
        feats_t = numpy_to_torch(feat_np, device, args.allow_cpu_fallback)

        cases_data.append(
            {
                "testcase_name": tc_name,
                "dtype": dtypes[0] if dtypes else str(feat_np.dtype),
                "shape": shapes[0] if shapes else list(feat_np.shape),
                "feats": feats_t,
                "grads": grads_t,
                "neg_slope": neg_slope,
                "scale": scale,
            }
        )

    perf_cases = []
    for cd in cases_data:
        grads = cd["grads"]
        feats = cd["feats"]
        numel = feats.numel()
        elem_size = feats.element_size()
        input_bytes = numel * elem_size * 2
        output_bytes = numel * elem_size

        if args.perf_method == "graph":
            for _ in range(args.perf_warmup):
                _ = compute_golden(
                    grads, feats, cd["neg_slope"], cd["scale"], promote=False
                )
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _ = compute_golden(
                    grads, feats, cd["neg_slope"], cd["scale"], promote=False
                )
            torch.cuda.synchronize()

            latencies = []
            for _ in range(args.perf_repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.perf_iters):
                    graph.replay()
                end.record()
                torch.cuda.synchronize()
                elapsed_ms = start.elapsed_time(end) / args.perf_iters
                latencies.append(elapsed_ms)
        else:
            for _ in range(args.perf_warmup):
                _ = compute_golden(
                    grads, feats, cd["neg_slope"], cd["scale"], promote=False
                )
            torch.cuda.synchronize()

            latencies = []
            for _ in range(args.perf_repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.perf_iters):
                    _ = compute_golden(
                        grads, feats, cd["neg_slope"], cd["scale"], promote=False
                    )
                end.record()
                torch.cuda.synchronize()
                elapsed_ms = start.elapsed_time(end) / args.perf_iters
                latencies.append(elapsed_ms)

        mean_ms = statistics.mean(latencies)
        p50_ms = statistics.median(latencies)
        p90_ms = (
            sorted(latencies)[int(len(latencies) * 0.9)]
            if len(latencies) >= 10
            else mean_ms
        )
        total_bytes = input_bytes + output_bytes
        throughput = (total_bytes / (mean_ms * 1e-3)) / 1e9 if mean_ms > 0 else 0.0

        perf_cases.append(
            {
                "testcase_name": cd["testcase_name"],
                "dtype": cd["dtype"],
                "shape": cd["shape"],
                "numel": numel,
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
                "latency_ms": {"mean": mean_ms, "p50": p50_ms, "p90": p90_ms},
                "throughput_gb_s": throughput,
            }
        )
        print(f"  {cd['testcase_name']}: mean={mean_ms:.4f}ms")

    device_info = {}
    try:
        device_info = {
            "name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "",
        }
    except Exception:
        pass

    report = {
        "device": device_info,
        "config": {
            "method": args.perf_method,
            "warmup": args.perf_warmup,
            "iters": args.perf_iters,
            "repeats": args.perf_repeats,
        },
        "cases": perf_cases,
    }
    report_path = output_dir / "gpu_perf_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"GPU perf report: {report_path}")
    return 0


def main() -> int:
    args = parse_args()
    device = get_device(args.allow_cpu_fallback)

    if args.perf:
        return run_perf(args, device)

    run_precision(args, device)
    print("GPU golden precision outputs written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
