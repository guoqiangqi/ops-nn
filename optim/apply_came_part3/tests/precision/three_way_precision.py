#!/usr/bin/env python3
"""Run/report ApplyCamePart3 NPU/CPU-fp64/A100 precision comparison."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np


OUTPUT_NAMES = ("m", "sum_u_r", "sum_u_c", "sum_u_rc")


def load_cases(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_inputs(dump_dir, name):
    values = [np.load(dump_dir / f"{name}_dyn_input_{index}.npy") for index in range(6)]
    optional = dump_dir / f"{name}_dyn_input_6.npy"
    values.append(np.load(optional) if optional.exists() else None)
    return values


def numeric_array(value):
    """Decode NumPy's void representation used by TTK for bfloat16 dumps."""
    if value.dtype.kind == "V" and value.dtype.itemsize == 2:
        import ml_dtypes

        return value.view(ml_dtypes.bfloat16).astype(np.float32)
    return value


def fp64_golden(inputs, use_first_moment):
    u, m, eps, beta1, clip_threshold, sum_square_u, global_shape = inputs
    u64 = numeric_array(u).astype(np.float64)
    m64 = numeric_array(m).astype(np.float64)
    if global_shape is None:
        global_n, global_m = map(float, u.shape)
    else:
        global_n, global_m = map(float, global_shape.reshape(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = float(sum_square_u.reshape(-1)[0]) / (global_n * global_m)
        scale /= float(clip_threshold.reshape(-1)[0])
    divisor = scale if scale > 1.0 else 1.0
    u_hat = u64 / divisor
    beta = float(beta1.reshape(-1)[0])
    updated_m = beta * m64 + (1.0 - beta) * u_hat
    stat = (u_hat - updated_m) ** 2 + float(eps.reshape(-1)[0])
    m_out = updated_m if use_first_moment else m64
    return (m_out, stat.sum(axis=1), stat.sum(axis=0), stat.sum().reshape(1))


def gpu_run(cases, dump_dir, gpu_dir):
    import torch

    gpu_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    def compute(u, m, eps, beta1, clip_threshold, sum_square_u, global_shape, use_first):
        u32, m32 = u.float(), m.float()
        if global_shape is None:
            gn = torch.tensor(u.shape[0], dtype=torch.float32, device=u.device)
            gm = torch.tensor(u.shape[1], dtype=torch.float32, device=u.device)
        else:
            gn, gm = global_shape.reshape(-1).float().unbind()
        scale = sum_square_u.reshape(-1)[0] / (gn * gm)
        scale = scale / clip_threshold.reshape(-1)[0]
        divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
        u_hat = u32 / divisor
        beta = beta1.reshape(-1)[0]
        updated_m = m32 * beta + u_hat * (1.0 - beta)
        stat = (u_hat - updated_m) * (u_hat - updated_m) + eps.reshape(-1)[0]
        return (
            updated_m.to(m.dtype) if use_first else m.clone(),
            stat.sum(dim=1).float(),
            stat.sum(dim=0).float(),
            stat.sum().reshape(1).float(),
        )

    for index, row in enumerate(cases, 1):
        name = row["testcase_name"]
        arrays = load_inputs(dump_dir, name)
        tensors = []
        for value in arrays:
            if value is None:
                tensors.append(None)
            elif value.dtype.kind == "V" and value.dtype.itemsize == 2:
                tensors.append(torch.from_numpy(value.view(np.uint16).copy()).view(torch.bfloat16).to(device))
            else:
                tensors.append(torch.from_numpy(value).to(device))
        u, m, eps, beta1, clip_threshold, sum_square_u, global_shape = tensors
        use_first = ast.literal_eval(row["attributes"])["use_first_moment"]
        torch._dynamo.reset()
        compiled_compute = torch.compile(compute, fullgraph=True)
        outputs = compiled_compute(
            u, m, eps, beta1, clip_threshold, sum_square_u, global_shape, use_first)
        for output_index, output in enumerate(outputs):
            host_output = output.float() if output.dtype == torch.bfloat16 else output
            np.save(gpu_dir / f"{name}_gpu_output_{output_index}.npy", host_output.cpu().numpy())
        print(f"[{index}/{len(cases)}] {name}", flush=True)


def metrics(actual, golden):
    actual64 = numeric_array(np.asarray(actual)).astype(np.float64)
    golden64 = np.asarray(golden).astype(np.float64)
    if actual64.shape != golden64.shape and actual64.size == golden64.size:
        actual64 = actual64.reshape(golden64.shape)
    finite = np.isfinite(actual64) & np.isfinite(golden64)
    if not np.array_equal(np.isnan(actual64), np.isnan(golden64)):
        return float("inf"), float("inf"), False
    if not np.array_equal(np.isposinf(actual64), np.isposinf(golden64)):
        return float("inf"), float("inf"), False
    if not np.array_equal(np.isneginf(actual64), np.isneginf(golden64)):
        return float("inf"), float("inf"), False
    if not finite.any():
        return 0.0, 0.0, True
    diff = np.abs(actual64[finite] - golden64[finite])
    max_abs = float(diff.max(initial=0.0))
    mare = float(diff.sum() / max(np.abs(golden64[finite]).sum(), np.finfo(np.float64).tiny))
    return mare, max_abs, True


def report(cases, dump_dir, gpu_dir, output):
    fields = ["testcase", "dtype", "shape", "global_shape", "use_first_moment"]
    for name in OUTPUT_NAMES:
        fields += [f"{name}_npu_mare", f"{name}_gpu_mare", f"{name}_ratio", f"{name}_npu_max_abs"]
    fields += ["status", "reason"]
    results = []
    for row in cases:
        name = row["testcase_name"]
        inputs = load_inputs(dump_dir, name)
        use_first = ast.literal_eval(row["attributes"])["use_first_moment"]
        golden = fp64_golden(inputs, use_first)
        dtype = ast.literal_eval(row["input_dtypes"])[1]
        result = {
            "testcase": name,
            "dtype": dtype,
            "shape": repr(inputs[0].shape),
            "global_shape": inputs[6] is not None,
            "use_first_moment": use_first,
            "status": "PASS",
            "reason": "",
        }
        thresholds = (4e-3 if dtype == "bfloat16" else 1e-3 if dtype == "float16" else 1e-4, 1e-4, 1e-4, 1e-4)
        for index, output_name in enumerate(OUTPUT_NAMES):
            npu = np.load(dump_dir / f"{name}_bin_output_{index}.npy")
            gpu = np.load(gpu_dir / f"{name}_gpu_output_{index}.npy")
            npu_mare, npu_abs, npu_special = metrics(npu, golden[index])
            gpu_mare, _, gpu_special = metrics(gpu, golden[index])
            ratio = 1.0 if npu_mare == gpu_mare == 0.0 else npu_mare / max(gpu_mare, np.finfo(np.float64).tiny)
            passed = npu_special and gpu_special and (ratio <= 10.0 or npu_abs <= thresholds[index])
            result.update({
                f"{output_name}_npu_mare": f"{npu_mare:.12g}",
                f"{output_name}_gpu_mare": f"{gpu_mare:.12g}",
                f"{output_name}_ratio": f"{ratio:.12g}",
                f"{output_name}_npu_max_abs": f"{npu_abs:.12g}",
            })
            if not passed:
                result["status"] = "FAIL"
                result["reason"] += f"{output_name}:ratio={ratio:.6g},abs={npu_abs:.6g};"
        results.append(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    failures = sum(row["status"] != "PASS" for row in results)
    print(f"wrote {len(results)} cases to {output}: {failures} failures")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("gpu", "report"))
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--gpu-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    if args.mode == "gpu":
        gpu_run(cases, args.dump_dir, args.gpu_dir)
    elif args.output is None:
        parser.error("--output is required in report mode")
    else:
        raise SystemExit(report(cases, args.dump_dir, args.gpu_dir, args.output))


if __name__ == "__main__":
    main()
