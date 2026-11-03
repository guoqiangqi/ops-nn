#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Construct original GEIR graphs and qualify automatic fusion through GE Session.

Unlike validate.py's manual fused mode, this suite never calls Pass::Run itself.
GE's fusion statistics and compiled graph must agree with the expected outcome.
TTK's precision 2.0 comparator is used for positive cases; rejected cases must
preserve every output byte against the same graph with the pass disabled.
"""

import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from validate import cases as original_cases
from validate import dtype_for, sha256, version, write_json


def cases():
    defaults = dict(
        shape=[2, 3, 64],
        gamma=[64],
        dtype="float32",
        precision=0,
        q=0,
        a=0,
        r=0,
        k=0,
        epsilon=1e-5,
        distribution="normal",
        variant="standard",
        dynamic=False,
        expect_fusion=True,
    )
    result = []
    # Pairwise coverage of all Q/A/R choices, with both keepdims forms.
    for q in range(3):
        for r in range(6):
            result.append(
                dict(name=f"formula_q{q}_r{r}", q=q, a=(q + r) % 3, r=r, k=(q + r) % 2)
            )
    result.extend(original_cases()[6:])
    for variant in (
        "swap",
        "addv2",
        "adds",
        "epsilon_vector",
        "epsilon_ones",
        "axes_negative",
        "axes_int32",
        "unsqueeze",
        "expand_dims",
        "gamma_leading",
        "direct_broadcast",
    ):
        row = dict(name=variant, variant=variant)
        if variant in ("unsqueeze", "expand_dims", "direct_broadcast"):
            row["k"] = 1
        if variant == "swap":
            row["a"] = 1
        if variant == "gamma_leading":
            row["gamma"] = [1, 64]
        if variant == "direct_broadcast":
            row["shape"] = [1, 1, 64]
        result.append(row)
    for dtype, precision in (
        ("float32", 0),
        ("float16", 2),
        ("float16", 3),
        ("bfloat16", 3),
        ("bfloat16", 4),
    ):
        result.append(
            dict(
                name=f"dynamic_{dtype}_t{precision}",
                dtype=dtype,
                precision=precision,
                dynamic=True,
            )
        )
    negative = [
        dict(variant="pow_near_two", q=2, distribution="positive"),
        dict(variant="pow_near_half", r=5),
        dict(variant="wrong_denominator", a=1),
        dict(variant="reverse_mean_div", a=2),
        dict(variant="distinct_x"),
        dict(variant="live_square"),
        dict(variant="beta"),
        dict(variant="batch_gamma", gamma=[2, 1, 64]),
        dict(variant="non_tail_axis"),
        dict(variant="runtime_epsilon"),
        dict(variant="reassociate"),
        dict(variant="rstd_downcast", dtype="float16", precision=2),
    ]
    for row in negative:
        result.append(dict(row, name="reject_" + row["variant"], expect_fusion=False))
    for dtype in ("float16", "bfloat16"):
        result.append(
            dict(
                name=f"reject_t1_{dtype}", dtype=dtype, precision=1, expect_fusion=False
            )
        )
    for a in (1, 2):
        result.append(
            dict(
                name=f"reject_dynamic_sum_a{a}", a=a, dynamic=True, expect_fusion=False
            )
        )
    return [dict(defaults, **row) for row in result]


def prepare(case, directory, seed, golden_function):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 2, case["shape"])
    if case["distribution"] == "zero":
        x.fill(0)
    elif case["distribution"] == "tiny":
        x *= 1e-8
    elif case["distribution"] == "positive":
        x = np.abs(x) + 0.25
    x = x.astype(dtype_for(case["dtype"]))
    weight_type = case["dtype"] if case["precision"] in (1, 2, 4) else "float32"
    gamma = rng.uniform(-2, 2, case["gamma"]).astype(dtype_for(weight_type))
    x.tofile(directory / "x.bin")
    gamma.tofile(directory / "gamma.bin")
    if case["variant"] == "distinct_x":
        (x.astype(np.float32) + np.float32(0.5)).tofile(directory / "other_x.bin")
    elif case["variant"] == "runtime_epsilon":
        np.array(case["epsilon"], dtype=np.float32).tofile(directory / "epsilon.bin")
    if not case["expect_fusion"]:
        return None
    weight = gamma.reshape(-1) if case["variant"] == "gamma_leading" else gamma
    golden, _ = golden_function(
        x.astype(np.float64),
        weight.astype(np.float64),
        epsilon=float(np.float32(case["epsilon"])),
    )
    np.save(directory / "golden.npy", golden)
    return golden


def wait_for_idle():
    """Do not start a device process while another NPU process is visible."""
    while True:
        state = subprocess.run(
            ["npu-smi", "info"], check=True, capture_output=True, text=True, timeout=20
        )
        processes = re.findall(
            r"^\|\s*0\s*\|\s*(\d+)\s*\|\s*(\S+)", state.stdout, re.MULTILINE
        )
        if not processes:
            if "No running processes found in NPU 0" not in state.stdout:
                raise RuntimeError("cannot establish NPU 0 idle state")
            return state.stdout
        print(f"Waiting for NPU 0 to become idle: {processes}", flush=True)
        time.sleep(10)


def graph_evidence(directory, mode, expect_fusion):
    source = Counter(
        line.split("\t")[1]
        for line in (directory / f"{mode}_source_nodes.tsv").read_text().splitlines()
    )
    if source["RmsNorm"] != (1 if mode == "native" else 0):
        raise RuntimeError("input graph is not the requested original/native graph")
    dumps = list(directory.glob("ge_proto_*_Build.txt"))
    if len(dumps) != 1:
        raise RuntimeError(f"expected one compiled GE graph, found {len(dumps)}")
    compiled = Counter(
        re.findall(r'^    type: "([^"]+)"$', dumps[0].read_text(), re.MULTILINE)
    )
    if not compiled:
        raise RuntimeError("compiled GE graph contains no operator records")
    fusion_file = directory / "fusion_result.json"
    stats = json.loads(fusion_file.read_text()) if fusion_file.exists() else {}
    effects = sum(
        int(
            item.get("graph_fusion", {})
            .get("RmsNormFusionPass", {})
            .get("effect_times", 0)
        )
        for item in stats.values()
    )
    low_effects = sum(
        int(
            item.get("graph_fusion", {})
            .get("RmsNormLowPrecisionFusionPass", {})
            .get("effect_times", 0)
        )
        for item in stats.values()
    )
    expected = int(mode == "auto" and expect_fusion)
    if effects != expected or low_effects:
        raise RuntimeError(
            f"unexpected pass effects: regular={effects}, low_precision={low_effects}, expected={expected}"
        )
    if compiled["RmsNorm"] != int(mode == "native" or expected):
        raise RuntimeError(f"unexpected compiled RmsNorm count: {compiled['RmsNorm']}")
    return dict(
        source_nodes=dict(source),
        compiled_nodes=dict(compiled),
        pass_effects=effects,
        compiled_graph=str(dumps[0]),
        compiled_graph_sha256=sha256(dumps[0]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--ttk-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pc", type=int, choices=[1], required=True)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    args.runner = args.runner.resolve(strict=True)
    args.ttk_root = args.ttk_root.resolve(strict=True)
    args.output = args.output.resolve()
    selected = cases()
    if args.case:
        selected = [case for case in selected if case["name"] in args.case]
        if {case["name"] for case in selected} != set(args.case):
            parser.error("unknown case name")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.ttk_root))
    from ttk.core_modules.comparison.cross_check import CrossCheckComparison
    from ttk.core_modules.comparison.resolve import resolve_tolerance

    golden_path = Path(__file__).resolve().parents[2] / "assets" / "golden.py"
    spec = importlib.util.spec_from_file_location("rms_norm_golden", golden_path)
    golden_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden_module)
    library = args.runner.parent / "librms_norm_fusion.so"
    report = dict(
        status="running",
        requested=[case["name"] for case in selected],
        pc=1,
        runner_sha256=sha256(args.runner),
        fusion_library_sha256=sha256(library),
        ttk_sha=version(args.ttk_root),
        golden=str(golden_path),
        golden_sha256=sha256(golden_path),
        cann=os.environ.get("ASCEND_HOME_PATH"),
        opp=os.environ.get("ASCEND_OPP_PATH"),
        custom_opp=os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""),
        cases=[],
    )
    env = dict(
        os.environ,
        MAKEFLAGS="-j8",
        CMAKE_BUILD_PARALLEL_LEVEL="8",
        JOBS="8",
        TE_PARALLEL_COMPILER="8",
        MAX_COMPILE_CORE_NUMBER="8",
        CANN_KNOWLEDGE_BANK_PROCESS_NUM="1",
        DUMP_GE_GRAPH="2",
        DUMP_GRAPH_LEVEL="3",
    )
    for key in (
        "RMS_NORM_PROFILE",
        "RMS_NORM_EMBEDDED_WARMUP",
        "RMS_NORM_DEVICE_INPUTS",
        "RMS_NORM_DYNAMIC_PREFIX",
        "RMS_NORM_OP_PROFILE",
    ):
        env.pop(key, None)
    for i, case in enumerate(selected):
        directory = args.output / case["name"]
        directory.mkdir()
        seed = 20261103 + next(
            j for j, row in enumerate(cases()) if row["name"] == case["name"]
        )
        row = dict(case, seed=seed, status="running", modes={})
        report["cases"].append(row)
        try:
            golden = prepare(case, directory, seed, golden_module.rms_norm_golden)
            inputs = {path.name: sha256(path) for path in directory.glob("*.bin")}
            row["inputs"] = inputs
            for mode in (
                ("small", "auto", "native")
                if case["expect_fusion"]
                else ("small", "auto")
            ):
                if (
                    sha256(args.runner) != report["runner_sha256"]
                    or sha256(library) != report["fusion_library_sha256"]
                ):
                    raise RuntimeError("runner/library changed during validation")
                run = directory / mode
                run.mkdir()
                for name in inputs:
                    shutil.copyfile(directory / name, run / name)
                    if sha256(run / name) != inputs[name]:
                        raise RuntimeError("input copy hash mismatch")
                switch = run / "switch.json"
                write_json(
                    switch,
                    {
                        "Switch": {
                            "GraphFusion": {
                                "RmsNormFusionPass": "on" if mode == "auto" else "off",
                                "RmsNormLowPrecisionFusionPass": "off",
                            }
                        }
                    },
                )
                (run / "cache").mkdir()
                current_env = dict(env, ASCEND_CACHE_PATH=str(run / "cache"))
                if case["dynamic"]:
                    current_env["RMS_NORM_DYNAMIC_PREFIX"] = "1"
                command = [
                    str(args.runner),
                    str(run),
                    mode,
                    str(case["precision"]),
                    case["dtype"],
                    ",".join(map(str, case["shape"])),
                    ",".join(map(str, case["gamma"])),
                    *[str(case[key]) for key in ("q", "a", "r", "k", "epsilon")],
                    str(switch),
                    case["variant"],
                ]
                (run / "device_before.txt").write_text(wait_for_idle())
                with (run / "run.log").open("w") as log:
                    proc = subprocess.run(
                        command,
                        cwd=run,
                        env=current_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=300,
                        check=False,
                    )
                row["modes"][mode] = dict(command=command, returncode=proc.returncode)
                write_json(args.output / "report.json", report)
                if proc.returncode:
                    raise RuntimeError(
                        f"{mode}: GEIR runner failed, see {run / 'run.log'}"
                    )
                row["modes"][mode]["graph"] = graph_evidence(
                    run, mode, case["expect_fusion"]
                )
                row["modes"][mode]["output_sha256"] = sha256(run / f"{mode}.bin")
            if case["expect_fusion"]:
                outputs = {
                    mode: np.fromfile(
                        directory / mode / f"{mode}.bin", dtype=dtype_for(case["dtype"])
                    )
                    .astype(np.float64)
                    .reshape(case["shape"])
                    for mode in ("small", "auto", "native")
                }
                params = resolve_tolerance(
                    {case["dtype"]: {"standard": "cross_check", "level": "L2"}},
                    None,
                    None,
                    [case["dtype"]],
                    "cross_check",
                )[0].params
                result = CrossCheckComparison(
                    outputs["auto"],
                    golden,
                    0,
                    case["dtype"],
                    params,
                    third_party=outputs["small"],
                ).compare_impl()
                row["precision_2_0"] = result.metrics
                row["auto_native_identical"] = (
                    directory / "auto/auto.bin"
                ).read_bytes() == (directory / "native/native.bin").read_bytes()
                if not result.is_pass or not row["auto_native_identical"]:
                    raise RuntimeError("precision 2.0 or native equivalence failed")
            else:
                outputs = (
                    [".bin", "_side.bin"]
                    if case["variant"] == "live_square"
                    else [".bin"]
                )
                row["all_outputs_unchanged"] = all(
                    (directory / "small" / ("small" + suffix)).read_bytes()
                    == (directory / "auto" / ("auto" + suffix)).read_bytes()
                    for suffix in outputs
                )
                if not row["all_outputs_unchanged"]:
                    raise RuntimeError("rejected graph output changed")
            row["status"] = "pass"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            row["status"] = "fail"
            row["error"] = str(error)
        write_json(args.output / "report.json", report)
        print(
            f"[{i + 1}/{len(selected)}] {case['name']}: {row['status']} {row.get('error', '')}",
            flush=True,
        )
    report["passed"] = sum(row["status"] == "pass" for row in report["cases"])
    report["status"] = "pass" if report["passed"] == len(selected) else "fail"
    write_json(args.output / "report.json", report)
    raise SystemExit(0 if report["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
