#!/usr/bin/env python3
"""Generate A100 outputs and shared inputs for formal three-way precision."""

import argparse
import ast
import csv
import sys
from pathlib import Path

import numpy as np


TESTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS_DIR))

from assets.golden import ApplyCamePart3TorchBenchmark  # noqa: E402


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
    """Build the independent CPU golden with PyTorch float64 operations."""
    import torch

    u, m, eps, beta1, clip_threshold, sum_square_u, global_shape = inputs
    u64 = torch.from_numpy(np.ascontiguousarray(numeric_array(u))).to(torch.float64)
    m64 = torch.from_numpy(np.ascontiguousarray(numeric_array(m))).to(torch.float64)
    if global_shape is None:
        global_n, global_m = map(float, u.shape)
    else:
        global_n, global_m = map(float, global_shape.reshape(-1))
    square = torch.tensor(float(sum_square_u.reshape(-1)[0]), dtype=torch.float64)
    clip = torch.tensor(float(clip_threshold.reshape(-1)[0]), dtype=torch.float64)
    scale = square / (global_n * global_m) / clip
    divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
    u_hat = u64 / divisor
    beta = float(beta1.reshape(-1)[0])
    updated_m = beta * m64 + (1.0 - beta) * u_hat
    stat = (u_hat - updated_m) ** 2 + float(eps.reshape(-1)[0])
    m_out = updated_m if use_first_moment else m64
    return tuple(
        value.numpy()
        for value in (m_out, stat.sum(dim=1), stat.sum(dim=0), stat.sum().reshape(1))
    )


def gpu_run(cases, dump_dir, gpu_dir):
    import torch

    gpu_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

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
        compiled_compute = ApplyCamePart3TorchBenchmark(use_first_moment=use_first)
        outputs = compiled_compute(
            u, m, eps, beta1, clip_threshold, sum_square_u, global_shape)
        for output_index, output in enumerate(outputs):
            host_output = output.float() if output.dtype == torch.bfloat16 else output
            np.save(gpu_dir / f"{name}_gpu_output_{output_index}.npy", host_output.cpu().numpy())
        print(f"[{index}/{len(cases)}] {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--gpu-dir", type=Path, required=True)
    args = parser.parse_args()
    gpu_run(load_cases(args.cases), args.dump_dir, args.gpu_dir)


if __name__ == "__main__":
    main()
