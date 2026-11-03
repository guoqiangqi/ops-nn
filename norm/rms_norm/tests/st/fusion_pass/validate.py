#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run real GE graphs on identical inputs and apply TTK precision 2.0 cross-check.

The TTK comparator is imported from --ttk-root, never copied or replaced by allclose.
This is a graph integration runner, not a TTK single-operator CSV test.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import ml_dtypes
import numpy as np


def cases():
    result = []
    for r in range(6):
        result.append(
            dict(
                name=f"fp32_r{r + 1}",
                shape=[2, 3, 64],
                gamma=[64],
                dtype="float32",
                precision=0,
                q=r % 3,
                a=r % 3,
                r=r,
                k=r % 2,
            )
        )
    result.extend(
        [
            dict(name="multi_axis", shape=[2, 8, 32], gamma=[8, 32]),
            dict(name="non_power_two", shape=[3, 63], gamma=[63], a=1),
            dict(name="epsilon_zero", shape=[2, 129], gamma=[129], epsilon=0.0),
            dict(name="zero_input", shape=[2, 64], gamma=[64], distribution="zero"),
            dict(name="tiny_input", shape=[2, 64], gamma=[64], distribution="tiny"),
        ]
    )
    for dtype in ("float16", "bfloat16"):
        for precision in (2, 3, 4):
            result.append(
                dict(
                    name=f"{dtype}_t{precision}",
                    shape=[2, 3, 256],
                    gamma=[256],
                    dtype=dtype,
                    precision=precision,
                    q=precision - 2,
                )
            )
    result.extend(
        [
            dict(
                name="fp16_large",
                shape=[256, 4096],
                gamma=[4096],
                dtype="float16",
                precision=2,
            ),
            dict(
                name="bf16_large",
                shape=[256, 4096],
                gamma=[4096],
                dtype="bfloat16",
                precision=3,
            ),
            dict(name="fp32_large", shape=[128, 4096], gamma=[4096]),
        ]
    )
    defaults = dict(
        dtype="float32",
        precision=0,
        q=0,
        a=0,
        r=0,
        k=0,
        epsilon=1e-5,
        distribution="normal",
    )
    return [dict(defaults, **case) for case in result]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def version(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def dtype_for(name):
    return ml_dtypes.bfloat16 if name == "bfloat16" else np.dtype(name)


def prepare(case, directory, seed, golden_function):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 2, case["shape"])
    if case["distribution"] == "zero":
        x.fill(0)
    elif case["distribution"] == "tiny":
        x *= 1e-8
    x = x.astype(dtype_for(case["dtype"]))
    gamma_type = case["dtype"] if case["precision"] in (2, 4) else "float32"
    gamma = rng.uniform(-2, 2, case["gamma"]).astype(dtype_for(gamma_type))
    x.tofile(directory / "x.bin")
    gamma.tofile(directory / "gamma.bin")
    xx, gg = x.astype(np.float64), gamma.astype(np.float64)
    golden, _ = golden_function(xx, gg, epsilon=float(np.float32(case["epsilon"])))
    np.save(directory / "golden.npy", golden)
    return golden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--ttk-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pc", type=int, choices=[1], required=True, help="exactly one worker"
    )
    parser.add_argument(
        "--case", action="append", help="select named cases; default: all"
    )
    parser.add_argument("--level", choices=["L0", "L1", "L2"], default="L2")
    parser.add_argument(
        "--device-inputs", action="store_true", help="reuse inputs resident on Device"
    )
    parser.add_argument(
        "--dynamic-prefix",
        action="store_true",
        help="make the first non-normalized axis dynamic (select A1 cases)",
    )
    args = parser.parse_args()
    args.runner = args.runner.resolve(strict=True)
    args.ttk_root = args.ttk_root.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.ttk_root))
    from ttk.core_modules.comparison.cross_check import CrossCheckComparison
    from ttk.core_modules.comparison.resolve import resolve_tolerance

    golden_path = Path(__file__).resolve().parents[2] / "assets" / "golden.py"
    spec = importlib.util.spec_from_file_location("rms_norm_golden", golden_path)
    golden_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden_module)

    selected = cases()
    if args.case:
        selected = [c for c in selected if c["name"] in args.case]
        if {c["name"] for c in selected} != set(args.case):
            raise ValueError("unknown case name")
    env = dict(
        os.environ,
        MAKEFLAGS="-j8",
        CMAKE_BUILD_PARALLEL_LEVEL="8",
        JOBS="8",
        TE_PARALLEL_COMPILER="8",
        MAX_COMPILE_CORE_NUMBER="8",
        CANN_KNOWLEDGE_BANK_PROCESS_NUM="1",
    )
    for name in (
        "RMS_NORM_PROFILE",
        "RMS_NORM_EMBEDDED_WARMUP",
        "RMS_NORM_DEVICE_INPUTS",
        "RMS_NORM_DYNAMIC_PREFIX",
        "RMS_NORM_OP_PROFILE",
    ):
        env.pop(name, None)
    if args.device_inputs:
        env["RMS_NORM_DEVICE_INPUTS"] = "1"
    if args.dynamic_prefix:
        env["RMS_NORM_DYNAMIC_PREFIX"] = "1"
    report = dict(
        runner_sha256=sha256(args.runner),
        ttk_sha=version(args.ttk_root),
        golden=str(golden_path),
        golden_sha256=sha256(golden_path),
        cann=env.get("ASCEND_HOME_PATH"),
        opp=env.get("ASCEND_OPP_PATH"),
        custom_opp=env.get("ASCEND_CUSTOM_OPP_PATH", ""),
        level=args.level,
        input_placement="device" if args.device_inputs else "host",
        dynamic_prefix=args.dynamic_prefix,
        cases=[],
    )
    for i, case in enumerate(selected):
        directory = args.output / case["name"]
        directory.mkdir()
        seed = 20261030 + next(
            j for j, c in enumerate(cases()) if c["name"] == case["name"]
        )
        golden = prepare(case, directory, seed, golden_module.rms_norm_golden)
        switch = directory / "switch.json"
        write_json(
            switch,
            {
                "Switch": {
                    "GraphFusion": {
                        "RmsNormFusionPass": "off",
                        "RmsNormLowPrecisionFusionPass": "off",
                    }
                }
            },
        )
        row = dict(
            case,
            seed=seed,
            x_sha256=sha256(directory / "x.bin"),
            gamma_sha256=sha256(directory / "gamma.bin"),
            modes={},
        )
        report["cases"].append(row)
        env["ASCEND_CACHE_PATH"] = str(directory / "cache")
        (directory / "cache").mkdir()
        for mode in ("small", "fused", "native"):
            command = [
                str(args.runner),
                str(directory),
                mode,
                str(case["precision"]),
                case["dtype"],
                ",".join(map(str, case["shape"])),
                ",".join(map(str, case["gamma"])),
                *[str(case[k]) for k in ("q", "a", "r", "k", "epsilon")],
                str(switch),
            ]
            with (directory / f"{mode}.log").open("w") as log:
                proc = subprocess.run(
                    command,
                    cwd=directory,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    check=False,
                )
            row["modes"][mode] = dict(returncode=proc.returncode, command=command)
            write_json(args.output / "report.json", report)
            if proc.returncode:
                raise RuntimeError(
                    f"{case['name']} {mode} failed; see {directory / (mode + '.log')}"
                )
        outputs = {
            m: np.fromfile(directory / f"{m}.bin", dtype=dtype_for(case["dtype"]))
            .astype(np.float64)
            .reshape(case["shape"])
            for m in ("small", "fused", "native")
        }
        params = resolve_tolerance(
            {case["dtype"]: {"standard": "cross_check", "level": args.level}},
            None,
            None,
            [case["dtype"]],
            "cross_check",
        )[0].params
        comparison = CrossCheckComparison(
            outputs["fused"],
            golden,
            0,
            case["dtype"],
            params,
            third_party=outputs["small"],
        ).compare_impl()
        row["precision_2_0"] = comparison.metrics
        row["fused_native_identical"] = (directory / "fused.bin").read_bytes() == (
            directory / "native.bin"
        ).read_bytes()
        write_json(args.output / "report.json", report)
        print(
            f"[{i + 1}/{len(selected)}] {case['name']}: precision2.0={comparison.is_pass}, "
            f"native_identical={row['fused_native_identical']}",
            flush=True,
        )
        if not comparison.is_pass or not row["fused_native_identical"]:
            raise RuntimeError(
                f"{case['name']}: precision or native equivalence failed"
            )


if __name__ == "__main__":
    main()
