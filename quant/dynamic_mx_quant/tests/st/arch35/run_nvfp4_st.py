#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""NVFP4 ACLNN system tests; all generated files go to --output outside the repo."""
import argparse
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from ml_dtypes import bfloat16, finfo

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
spec = importlib.util.spec_from_file_location(
    "nvfp4_st_reference", HERE.parents[1] / "assets/nvfp4_golden.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

NETWORK_SHAPES = [
    (27328, 5120), (7168, 16384), (18944, 3584), (24576, 1536),
    (1728, 128384), (6656, 4480), (7168, 16384), (7168, 18432),
    (4608, 7168), (4096, 7168), (36864, 7168), (6912, 5120),
    (2304, 7168), (6912, 5120), (32768, 512),
]
SMALL_SHAPES = [
    (2,), (16,), (2, 18), (3, 34), (1, 512), (55, 240), (65, 258),
    (6, 514), (2, 3, 4, 256), (1, 262144), (127, 1024),
]


def strides(shape):
    return [math.prod(shape[i + 1:]) for i in range(len(shape))]


def input_tensor(shape, dtype, special, rng):
    x = rng.uniform(-6, 6, shape).astype(dtype)
    if not special or not x.size:
        return x
    tiny = np.array([1], np.uint16).view(dtype)[0]
    maximum = np.finfo(dtype).max if dtype is np.float16 else finfo(dtype).max
    patterns = [
        [0.0, -0.0] * 8, [np.nan] * 16,
        [np.inf, -np.inf, np.nan, 6, -6, 0.0, -0.0, 1] * 2,
        [tiny, -tiny, 0.0, -0.0] * 4,
        [maximum, -maximum, 0.0, -0.0] * 4,
        [6, -6, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25,
         1.2509765625, -1.2509765625, 1.75, -1.75, 2.5, -2.5, 5, -5],
    ]
    rows = x.reshape(-1, shape[-1])
    for row in range(min(len(rows), len(patterns))):
        for block in range(min((shape[-1] + 15) // 16, len(patterns))):
            begin, end = block * 16, min((block + 1) * 16, shape[-1])
            rows[row, begin:end] = patterns[(row + block) % len(patterns)][:end - begin]
    return x


def prepare_case(root, name, x, mode, low=0.0, input_strides=None):
    directory = root / name
    directory.mkdir()
    shape = list(x.shape)
    blocks = (shape[-1] + 15) // 16
    scale_shape = [*shape[:-1], (blocks + 1) // 2, 2]
    dtype_code = 1 if x.dtype == np.float16 else 27
    storage = x.view(np.uint16).ravel()
    if input_strides is not None:
        offsets = sum(grid * step for grid, step in zip(np.indices(shape), input_strides)).ravel()
        storage = np.zeros(int(offsets.max()) + 1, np.uint16)
        storage[offsets] = x.view(np.uint16).ravel()
    (directory / "input_storage.bin").write_bytes(storage.tobytes())
    y, scale, _ = reference.nvfp4_reference(x, round_mode=mode, max_low_bound=low)
    (directory / "expected_y.bin").write_bytes(y.tobytes())
    (directory / "expected_scale.bin").write_bytes(scale.tobytes())

    def dims(values):
        return " ".join(map(str, [len(values), *values]))

    lines = [dims(s) for s in [shape, shape, scale_shape, input_strides or strides(shape)]]
    lines.append(f"{dtype_code} 40 36 2 2 2 0")
    lines.append(f"-1 40 16 3 0 {low} {mode or 'NULL'}")
    lines.append(f"{storage.nbytes} {y.nbytes} {scale.nbytes} 0")
    (directory / "runner.txt").write_text("\n".join(lines) + "\n")
    return directory


def prepare_cases(output, network):
    rng = np.random.default_rng(42)
    cases = []
    for dtype, mode in itertools.product([np.float16, bfloat16], ["rint", "round", "floor"]):
        prefix = f"{np.dtype(dtype).name}-{mode}"
        for index, shape in enumerate(SMALL_SHAPES):
            for special in [False, True]:
                x = input_tensor(shape, dtype, special, rng)
                name = f"{prefix}-{index:02d}-{'special' if special else 'random'}"
                cases.append(prepare_case(output, name, x, mode, low=3.0 if index % 2 else 0.0))
        x = input_tensor((3, 34), dtype, True, rng)
        cases.append(prepare_case(output, prefix + "-strided", x, mode, input_strides=[136, 2]))
        for index, shape in enumerate([(0, 16), (2, 0)]):
            cases.append(prepare_case(output, f"{prefix}-empty-{index}", np.empty(shape, dtype=dtype), mode))
    for dtype in [np.float16, bfloat16]:
        x = np.array([6, -6] * 8, dtype=dtype)
        cases.append(prepare_case(output, f"{np.dtype(dtype).name}-null-round-mode", x, None))
    if network:
        for index, shape in enumerate(NETWORK_SHAPES, 1):
            x = input_tensor(shape, bfloat16, False, rng)
            cases.append(prepare_case(output, f"network-{index:02d}", x, "rint"))
    (output / "batch.txt").write_text("".join(
        f'"{directory / "runner.txt"}" "{directory}"\n' for directory in cases))
    return cases


def build_runner(output):
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    binary = output / "nvfp4_acl_runner"
    command = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
               str(HERE / "nvfp4_acl_runner.cpp"), "-I" + str(cann / "include"),
               "-L" + str(cann / "lib64"), "-Wl,-rpath," + str(cann / "lib64"),
               "-lascendcl", "-lnnopbase", "-ldl", "-o", str(binary)]
    with (output / "runner-build.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    return binary


def check_case(directory, library):
    native = json.loads((directory / "native.json").read_text())
    for key in ["get_workspace_status", "execute_status", "synchronize_status"]:
        assert native[key] == 0, (directory.name, key, native[key])
    assert native["launch_count"] == 1, directory.name
    assert Path((directory / "symbol-library.txt").read_text()).resolve() == library
    for name in ["y", "scale"]:
        assert (directory / f"{name}.bin").read_bytes() == (directory / f"expected_{name}.bin").read_bytes(), (
            directory.name, name)
    assert (directory / "input_storage.bin").read_bytes() == (directory / "input_storage_after.bin").read_bytes()
    for name in ["input_storage_after", "y", "scale"]:
        assert (directory / f"{name}_guards.bin").read_bytes() == bytes([0xA5]) * 64, (directory.name, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the source repo")
    parser.add_argument("--opapi", type=Path, required=True, help="Current custom libcust_opapi.so")
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--runner", type=Path, help="Use an existing ACLNN adapter instead of building it")
    parser.add_argument("--network", action="store_true", help="Also execute the 15 BF16 network shapes")
    args = parser.parse_args()
    output, library = args.output.resolve(), args.opapi.resolve(strict=True)
    if output.is_relative_to(REPO):
        parser.error("--output must be outside the source repository")
    output.mkdir(parents=True, exist_ok=False)
    runner = args.runner.resolve(strict=True) if args.runner else build_runner(output)
    cases = prepare_cases(output, args.network)
    with (output / "device-run.log").open("w") as log:
        process = subprocess.run([str(runner), "--batch", str(output / "batch.txt"), str(library), str(args.device)],
                                 stdout=log, stderr=subprocess.STDOUT)
    failures = []
    for directory in cases:
        try:
            check_case(directory, library)
        except (AssertionError, OSError, ValueError, KeyError) as error:
            failures.append({"case": directory.name, "error": str(error)})
    summary = {"total": len(cases), "passed": len(cases) - len(failures), "failed": len(failures),
               "comparison": "byte equality for packed E2M1 and E4M3FN, including signs and padding",
               "failures": failures, "runner_exit_code": process.returncode}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return int(bool(failures) or process.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
