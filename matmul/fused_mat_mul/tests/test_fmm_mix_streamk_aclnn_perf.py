#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root directory of the software repository for the full text of the License.

"""Isolated aclnn_fuzz device-kernel benchmark; never builds/installs kernels.

Source CANN's set_env.sh before running. Only --work-root is written. A vendor
package is copied there and explicitly selected with ASCEND_CUSTOM_OPP_PATH and
LD_PRELOAD. Reports describe the package actually used, not an assumed git HEAD.
The shipped fused executable is reused; a minimal host-only primitive runner is
compiled with g++ from the read-only aclnn_fuzz templates (no kernel compilation).

Example (on the NPU host):
  python3 test_fmm_mix_streamk_aclnn_perf.py run --package /path/to/vendor \
      --run-name baseline_network --suite network --verify all
  python3 test_fmm_mix_streamk_aclnn_perf.py self-test

The primitive timing baseline is BF16 MatMul -> FP32 Cast -> FP32 Add/Mul ->
BF16 Cast. x3's FP32 conversion is prepared outside profiling. This baseline
is NOT the precision reference: the reference never rounds MatMul to BF16.
All times are profiler Task Duration(us), never Python or aclnn host wallclock.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


WORK_ROOT = Path("/home/j00887517/work/mixsk_fuzz_20261008")
FRAMEWORK = Path("/home/j00887517/CustomOP-master/aclnn_fuzz")
SHAPES = [
    ("sk_01", 256, 256, 4096),
    ("sk_02", 256, 512, 4160),
    ("sk_03", 512, 256, 4352),
    ("sk_04", 256, 768, 8192),
    ("sk_05", 512, 512, 8256),
    ("sk_06", 256, 1024, 12288),
    ("sk_07", 512, 768, 12352),
    ("sk_08", 768, 768, 4096),
    ("sk_09", 1024, 512, 4160),
    ("sk_10", 512, 1024, 4352),
    ("sk_11", 768, 1024, 8192),
    ("sk_12", 1024, 768, 8256),
    ("sk_13", 1024, 1024, 4096),
    ("sk_14", 256, 4096, 4160),
    ("sk_15", 2048, 512, 4352),
    ("dpsk_01", 256, 8448, 4096),
    ("dpsk_02", 512, 4352, 4160),
    ("dpsk_03", 768, 2816, 4352),
    ("dpsk_04", 1024, 2304, 8192),
    ("dpsk_05", 1280, 1792, 8256),
    ("dpsk_06", 1536, 1536, 4096),
    ("dpsk_07", 1792, 1280, 4160),
    ("dpsk_08", 2048, 1280, 4352),
    ("dpsk_09", 2304, 1024, 8192),
    ("dpsk_10", 2816, 768, 8256),
]
STAGES = ("fused", "matmul", "cast_up", "vector", "cast_down")
OP_NAMES = {
    "fused": "aclnnFusedMatmul",
    "matmul": "aclnnMatmul",
    "cast_up": "aclnnCast",
    "cast_down": "aclnnCast",
}


def cases(seed=20261008):
    result = [
        dict(
            name="train_65",
            suite="network",
            m=3072,
            n=1536,
            k=14400,
            op="add",
            trans_a=True,
            trans_b=False,
            seed=seed + 650,
        ),
        dict(
            name="train_3",
            suite="network",
            m=512,
            n=10240,
            k=4096,
            op="mul",
            trans_a=False,
            trans_b=True,
            seed=seed + 30,
        ),
    ]
    rng = random.Random(seed)
    shapes = [(name, m, n, k, False, False, "original") for name, m, n, k in SHAPES]
    for index, (name, m, n, k) in enumerate(SHAPES):
        # M/N tails may leave SK admission; record actual profiler tiling keys.
        if index % 3 == 0:
            m -= rng.choice((1, 7, 31))
            n -= rng.choice((1, 9, 33))
            variation = "mn_k_tail"
        else:
            variation = "k_tail_transpose"
        k += rng.choice((1, 7, 31, 63))
        trans_a, trans_b = ((True, False), (False, True), (True, True))[index % 3]
        shapes.append((name + "_variant", m, n, k, trans_a, trans_b, variation))
    for index, (name, m, n, k, ta, tb, variation) in enumerate(shapes):
        for op in ("add", "mul"):
            result.append(
                dict(
                    name=name + "_" + op,
                    suite="generalized",
                    m=m,
                    n=n,
                    k=k,
                    op=op,
                    trans_a=ta,
                    trans_b=tb,
                    target_region=name.split("_")[0],
                    variation=variation,
                    seed=seed + 1000 + index * 17,
                )
            )
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_status(run, **fields):
    path = run / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    status.update(fields)
    write_json(path, status)


class DeviceBusyError(RuntimeError):
    pass


def check_device(run, device, env, phase, owned_pid=None):
    """Read-only observations; never stop/reset another user's process."""
    query_env = env.copy()
    query_env.pop("LD_PRELOAD", None)
    observation = dict(
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        device=device,
        phase=phase,
        owned_pid=owned_pid,
    )
    for name, kind in (("processes", "proc-mem"), ("utilization", "usages")):
        command = ["npu-smi", "info", "-t", kind, "-i", str(device)]
        try:
            proc = subprocess.run(
                command, env=query_env, capture_output=True, text=True, timeout=30
            )
            observation[name] = dict(
                command=command,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            observation[name] = dict(command=command, error=str(error))
    process_data = observation["processes"]
    text = process_data.get("stdout", "")
    pids = [int(pid) for pid in re.findall(r"Process id:\s*(\d+)", text)]
    observation["device_pids"] = pids
    observation["foreign_pids"] = [pid for pid in pids if pid != owned_pid]
    observation["query_valid"] = (
        process_data.get("returncode") == 0
        and (bool(pids) or "No process in device." in text)
        and observation["utilization"].get("returncode") == 0
    )
    with (run / "device_monitor.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(observation, allow_nan=False) + "\n")
    write_json(run / "device_latest.json", observation)
    if not observation["query_valid"] or observation["foreign_pids"]:
        message = (
            f"NPU{device} contention: foreign PIDs {observation['foreign_pids']}"
            if observation["query_valid"]
            else f"Cannot establish NPU{device} process/usage status"
        )
        write_json(
            run / "contention.json", dict(reason=message, observation=observation)
        )
        raise DeviceBusyError(message)
    return observation


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bf16_encode(values, np):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def bf16_decode(bits, np):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def input_paths(run, case):
    root = run / "inputs" / case["name"]
    return {name: root / (name + ".bin") for name in ("a", "b", "x3", "x3_fp32")}


def output_path(run, case, stage):
    op = OP_NAMES.get(stage, "aclnn" + case["op"].capitalize())
    return (
        run
        / "testcase"
        / "aclnn_case"
        / op
        / (case["name"] + "_" + stage + "_output.bin")
    )


def case_json(run, case, stage):
    op = OP_NAMES.get(stage, "aclnn" + case["op"].capitalize())
    path = run / "testcase" / "aclnn_case" / op / (case["name"] + "_" + stage + ".json")
    m, n, k = (case[key] for key in ("m", "n", "k"))
    a_shape = [k, m] if case["trans_a"] else [m, k]
    b_shape = [n, k] if case["trans_b"] else [k, n]
    inputs = input_paths(run, case)

    def tensor(name, shape, dtype, binary):
        return dict(
            name=name,
            type="tensor",
            shape=shape,
            dtype=dtype,
            acl_format="ND",
            bin_path=os.path.relpath(binary, path.parent),
            data_range=[0.001, 0.01],
            data_distribution="uniform",
        )

    def builtin(name, dtype, value):
        return dict(name=name, type="buildins", dtype=dtype, value=value)

    if stage in ("fused", "matmul"):
        ins = [
            tensor("input0", a_shape, "bf16", inputs["a"]),
            tensor("input1", b_shape, "bf16", inputs["b"]),
        ]
        if stage == "fused":
            ins += [
                tensor("input3", [m, n], "bf16", inputs["x3"]),
                builtin("fused_op_type", "string", case["op"]),
            ]
        ins += [
            builtin("transpose_x1", "bool", case["trans_a"]),
            builtin("transpose_x2", "bool", case["trans_b"]),
            builtin("cubemathtype", "int8_t", 0),
        ]
        dtype = "bf16"
    elif stage in ("cast_up", "cast_down"):
        previous = "matmul" if stage == "cast_up" else "vector"
        source_dtype, dtype = (
            ("bf16", "fp32") if stage == "cast_up" else ("fp32", "bf16")
        )
        ins = [
            tensor("input0", [m, n], source_dtype, output_path(run, case, previous)),
            dict(name="dtype", type="data_type", value=dtype),
        ]
    else:
        dtype = "fp32"
        ins = [
            tensor("input0", [m, n], dtype, output_path(run, case, "cast_up")),
            tensor("input1", [m, n], dtype, inputs["x3_fp32"]),
        ]
        if case["op"] == "add":
            ins.append(dict(name="alpha", type="scalar", dtype="fp32", value=1.0))
    out = tensor("output0", [m, n], dtype, output_path(run, case, stage))
    out["golden_path"] = "unused_framework_golden.bin"
    return path, dict(
        acl_name=op, case_name=path.stem, use_bin=True, input=ins, output=[out]
    )


def generate_inputs(run, case, np):
    paths = input_paths(run, case)
    paths["a"].parent.mkdir(parents=True, exist_ok=True)
    m, n, k = (case[key] for key in ("m", "n", "k"))
    for index, (name, count) in enumerate((("a", m * k), ("b", n * k), ("x3", m * n))):
        rng = np.random.Generator(np.random.PCG64(case["seed"] + index))
        with paths[name].open("wb") as stream:
            # Chunking bounds memory without changing the fixed generator sequence.
            for start in range(0, count, 1024 * 1024):
                values = rng.uniform(
                    0.001, 0.01, min(1024 * 1024, count - start)
                ).astype(np.float32)
                bf16_encode(values, np).tofile(stream)
    bf16_decode(np.fromfile(paths["x3"], dtype="<u2"), np).tofile(paths["x3_fp32"])
    return {
        name: dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)
        for name, path in paths.items()
    }


def parse_profile(path, epochs, warmups, device):
    """Sum every compute task in each launch, rejecting missing/ambiguous data."""
    files = list(path.rglob("op_summary*.csv"))
    profile_format = "op_summary"
    if not files:
        # Some shipped binaries omit host operator metadata. task_time still
        # contains the hardware kernel durations; never substitute host time.
        profile_format = "task_time"
        files = sorted(path.rglob("task_time*.csv"))[-1:]
    if len(files) != 1:
        raise ValueError(
            f"Expected one device timing CSV under {path}, found {len(files)}"
        )
    with files[0].open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [
            "Op Type" if name == "OP Type" else name
            for name in (reader.fieldnames or [])
        ]
        required = (
            {
                "Task Duration(us)",
                "Task Start Time(us)",
                "Op Type",
                "Task Type",
                "Device_id",
            }
            if profile_format == "op_summary"
            else {
                "task_time(us)",
                "task_start(us)",
                "kernel_name",
                "kernel_type",
                "Device_id",
            }
        )
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing profiler columns: {required - set(reader.fieldnames or [])}"
            )
        rows = list(reader)
    if profile_format == "task_time":
        rows = [
            {
                "Task Duration(us)": row["task_time(us)"],
                "Task Start Time(us)": row["task_start(us)"],
                "Op Type": "unavailable",
                "Op Name": row["kernel_name"],
                "Task Type": row["kernel_type"],
                "Device_id": row["Device_id"],
            }
            for row in rows
            if row["kernel_type"].upper()
            in {
                "AI_CORE",
                "AI_VECTOR_CORE",
                "AICORE",
                "AIV",
                "AICPU",
                "AI_CPU",
                "MIX_AIC",
                "MIX_AIV",
            }
        ]
    if not rows:
        raise ValueError("Empty profiler data")
    if len({tuple(sorted(row.items())) for row in rows}) != len(rows):
        raise ValueError("Duplicate device task rows; refusing to inflate durations")
    for row in rows:
        if "Device_id" not in row or int(row["Device_id"]) != device:
            raise ValueError("Profile contains a different device")
        if not math.isfinite(float(row["Task Start Time(us)"])):
            raise ValueError("Nonfinite device timestamp")
    # op_summary contains device operators, not runtime memcpy/host API timings.
    rows.sort(key=lambda row: float(row["Task Start Time(us)"]))
    if len(rows) % epochs or len(rows) < epochs:
        raise ValueError(
            f"{len(rows)} device tasks cannot form {epochs} complete launches"
        )
    width = len(rows) // epochs
    signatures = []
    durations = []
    for index in range(epochs):
        launch = rows[index * width : (index + 1) * width]
        signatures.append(
            [
                (
                    row["Op Type"],
                    row["Task Type"],
                    row.get("Op Name", ""),
                    row.get("Tiling Key", ""),
                )
                for row in launch
            ]
        )
        values = [float(row["Task Duration(us)"]) for row in launch]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Nonpositive/nonfinite device duration")
        durations.append(sum(values))
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError(
            "Device task sequence differs between launches; refusing to infer averages"
        )
    samples = durations[warmups:]
    if not samples:
        raise ValueError("No post-warmup device samples")
    return dict(
        mean_us=statistics.fmean(samples),
        min_us=min(samples),
        max_us=max(samples),
        samples_us=samples,
        discarded_warmups=warmups,
        launches=epochs,
        tasks_per_launch=width,
        task_signature=signatures[0],
        csv=str(files[0]),
        csv_format=profile_format,
        operator_metadata_available=profile_format == "op_summary",
    )


def check_criteria(results, expected):
    names = [case["name"] for case in expected]
    duplicates = sorted(
        name
        for name, count in Counter(item["name"] for item in results).items()
        if count > 1
    )
    unexpected = sorted({item["name"] for item in results} - set(names))
    valid = {}
    for item in results:
        required = ["fused_us", "full_sum_us"]
        if item["suite"] == "network":
            required.append("half_epilogue_us")
        timings = item.get("timings", {})
        stages_valid = set(timings) == set(STAGES) and all(
            isinstance(timings[stage].get("mean_us"), (int, float))
            and math.isfinite(timings[stage]["mean_us"])
            and timings[stage]["mean_us"] > 0
            and isinstance(item.get(stage + "_us"), (int, float))
            and math.isclose(
                item[stage + "_us"],
                timings[stage]["mean_us"],
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
            for stage in STAGES
        )
        totals_valid = (
            stages_valid
            and isinstance(item.get("full_sum_us"), (int, float))
            and math.isclose(
                item["full_sum_us"],
                sum(item[stage + "_us"] for stage in STAGES if stage != "fused"),
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
        )
        if item["suite"] == "network":
            totals_valid = (
                totals_valid
                and isinstance(item.get("half_epilogue_us"), (int, float))
                and math.isclose(
                    item["half_epilogue_us"],
                    item["matmul_us"]
                    + 0.5
                    * sum(
                        item[stage + "_us"]
                        for stage in ("cast_up", "vector", "cast_down")
                    ),
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                )
            )
        if (
            item["name"] in names
            and item["name"] not in duplicates
            and not item.get("error")
            and totals_valid
            and all(
                isinstance(item.get(key), (int, float))
                and math.isfinite(item[key])
                and item[key] > 0
                for key in required
            )
        ):
            valid[item["name"]] = item
    missing = [name for name in names if name not in valid]
    groups = {}
    for suite in ("network", "generalized"):
        selected = [
            valid[name]
            for name in names
            if name in valid and valid[name]["suite"] == suite
        ]
        requested = [case for case in expected if case["suite"] == suite]
        if not requested:
            continue
        complete = len(selected) == len(requested)
        fused = (
            statistics.fmean(item["fused_us"] for item in selected)
            if selected
            else None
        )
        full = (
            statistics.fmean(item["full_sum_us"] for item in selected)
            if selected
            else None
        )
        group = dict(
            complete=complete,
            expected=len(requested),
            measured=len(selected),
            count=len(selected),
            acceptance_evaluated=complete,
            average_fused_us=fused,
            average_full_sum_us=full,
            average_pass=complete and fused <= full,
        )
        if suite == "network":
            threshold = (
                statistics.fmean(item["half_epilogue_us"] for item in selected)
                if selected
                else None
            )
            every = complete and all(
                item["fused_us"] <= item["full_sum_us"] for item in selected
            )
            group.update(
                average_limit_us=threshold,
                average_pass=complete and fused <= threshold,
                every_full_sum_pass=every,
                pass_all=complete and fused <= threshold and every,
            )
        else:
            small = [item for item in selected if item["full_sum_us"] <= 20.0]
            large = [item for item in selected if item["full_sum_us"] > 20.0]
            small_bad = [
                item["name"]
                for item in small
                if item["fused_us"] - item["full_sum_us"] > 2.0
            ]
            large_bad = [
                item["name"]
                for item in large
                if item["fused_us"] > 1.05 * item["full_sum_us"]
            ]
            small_pass = complete and len(small_bad) <= 0.10 * len(small)
            large_pass = complete and len(large_bad) <= 0.10 * len(large)
            small_total = complete and len(small_bad) <= 0.10 * len(requested)
            large_total = complete and len(large_bad) <= 0.10 * len(requested)
            group.update(
                primary_denominator="respective latency subgroup (stricter interpretation)",
                small_count=len(small),
                small_bad=small_bad,
                small_pass=small_pass,
                large_count=len(large),
                large_bad=large_bad,
                large_pass=large_pass,
                small_subgroup_bad_fraction=len(small_bad) / len(small)
                if small
                else None,
                large_subgroup_bad_fraction=len(large_bad) / len(large)
                if large
                else None,
                total_case_denominator=len(requested),
                total_case_bad_limit=0.10 * len(requested),
                small_total_bad_fraction=len(small_bad) / len(requested)
                if complete
                else None,
                large_total_bad_fraction=len(large_bad) / len(requested)
                if complete
                else None,
                small_pass_total_denominator=small_total,
                large_pass_total_denominator=large_total,
                pass_all_total_denominator=complete
                and fused <= full
                and small_total
                and large_total,
                pass_all=complete and fused <= full and small_pass and large_pass,
            )
        groups[suite] = group
    correctness_failures = [
        item["name"]
        for item in results
        if item.get("correctness", {}).get("passed") is False
    ]
    return dict(
        pass_all=not missing
        and not duplicates
        and not unexpected
        and not correctness_failures
        and bool(groups)
        and all(group["pass_all"] for group in groups.values()),
        missing_or_failed=missing,
        duplicate_result_names=duplicates,
        unexpected_result_names=unexpected,
        correctness_failures=correctness_failures,
        groups=groups,
        expected_cases=len(expected),
        complete_cases=len(valid),
        observed_operator_measurements=sum(
            len(item.get("timings", {})) for item in results
        ),
        planned_operator_measurements=len(expected) * len(STAGES),
        default_suite_sizes=dict(network=2, generalized=100, all=102),
        full_all_102_selection=len(expected) == 102
        and set(names) == {case["name"] for case in cases()},
    )


def regression_breakdown(results, expected):
    """Descriptive groups, never substitute group means for suite acceptance."""
    completed = {
        item["name"]: item
        for item in results
        if not item.get("error") and item.get("full_sum_us", 0) > 0
    }
    groups = {}
    regressions = []
    for case in expected:
        if case["suite"] != "generalized":
            continue
        transpose = ("T" if case["trans_a"] else "N") + (
            "T" if case["trans_b"] else "N"
        )
        region = case["target_region"]
        keys = {
            "target_region": region,
            "transpose": transpose,
            "op": case["op"],
            "region_transpose_op": f"{region}/{transpose}/{case['op']}",
        }
        item = completed.get(case["name"])
        for dimension, value in keys.items():
            group = groups.setdefault(dimension, {}).setdefault(
                value, dict(expected=0, items=[])
            )
            group["expected"] += 1
            if item:
                group["items"].append(item)
        if item:
            delta = item["fused_us"] - item["full_sum_us"]
            small = item["full_sum_us"] <= 20.0
            bad = (
                delta > 2.0 if small else item["fused_us"] > 1.05 * item["full_sum_us"]
            )
            if delta > 0:
                regressions.append(
                    dict(
                        name=case["name"],
                        target_region=region,
                        transpose=transpose,
                        op=case["op"],
                        m=case["m"],
                        n=case["n"],
                        k=case["k"],
                        fused_us=item["fused_us"],
                        full_sum_us=item["full_sum_us"],
                        delta_us=delta,
                        regression_percent=100 * delta / item["full_sum_us"],
                        bucket="small" if small else "large",
                        threshold_regression=bad,
                    )
                )
    for dimension in groups.values():
        for group in dimension.values():
            items = group.pop("items")
            group.update(
                measured=len(items),
                complete=len(items) == group["expected"],
                average_fused_us=statistics.fmean(item["fused_us"] for item in items)
                if items
                else None,
                average_full_sum_us=statistics.fmean(
                    item["full_sum_us"] for item in items
                )
                if items
                else None,
                full_sum_exceeded=[
                    item["name"]
                    for item in items
                    if item["fused_us"] > item["full_sum_us"]
                ],
                small_threshold_regressions=[
                    item["name"]
                    for item in items
                    if item["full_sum_us"] <= 20.0
                    and item["fused_us"] - item["full_sum_us"] > 2.0
                ],
                large_threshold_regressions=[
                    item["name"]
                    for item in items
                    if item["full_sum_us"] > 20.0
                    and item["fused_us"] > 1.05 * item["full_sum_us"]
                ],
            )
    return dict(
        region_semantics="Target admission labels; not proof of actual SK/DPSK kernel dispatch",
        transpose_semantics="First letter is A, second B; N=not transposed, T=transposed",
        groups=groups,
        regressions=sorted(
            regressions, key=lambda item: item["delta_us"], reverse=True
        ),
    )


def verify_case(run, case, np):
    paths = input_paths(run, case)
    m, n, k = (case[key] for key in ("m", "n", "k"))
    a = bf16_decode(np.fromfile(paths["a"], dtype="<u2"), np)
    b = bf16_decode(np.fromfile(paths["b"], dtype="<u2"), np)
    a = a.reshape((k, m) if case["trans_a"] else (m, k))
    b = b.reshape((n, k) if case["trans_b"] else (k, n))
    if case["trans_a"]:
        a = a.T
    if case["trans_b"]:
        b = b.T
    golden = a @ b
    matmul_golden_path = run / "inputs" / case["name"] / "independent_fp32_matmul.bin"
    golden.astype("<f4", copy=False).tofile(matmul_golden_path)
    x3 = np.fromfile(paths["x3_fp32"], dtype="<f4").reshape(m, n)
    if case["op"] == "add":
        golden += x3
    else:
        golden *= x3
    expected = bf16_encode(golden, np).reshape(-1)
    expected.tofile(run / "inputs" / case["name"] / "independent_fp32_golden_bf16.bin")
    actual = np.fromfile(output_path(run, case, "fused"), dtype="<u2")
    if actual.size != expected.size:
        raise ValueError("Fused output size does not match independent golden")
    actual_fp32, expected_fp32 = bf16_decode(actual, np), bf16_decode(expected, np)
    actual_order = np.where(
        actual & 0x8000,
        0xFFFF - actual.astype(np.int32),
        actual.astype(np.int32) + 0x8000,
    )
    expected_order = np.where(
        expected & 0x8000,
        0xFFFF - expected.astype(np.int32),
        expected.astype(np.int32) + 0x8000,
    )
    close = np.isclose(actual_fp32, expected_fp32, rtol=1e-3, atol=1e-3)
    finite = np.isfinite(actual_fp32) & np.isfinite(expected_fp32)
    passed = finite & (close | (np.abs(actual_order - expected_order) <= 1))
    failed = int(np.count_nonzero(~passed))
    max_abs = float(np.max(np.abs(actual_fp32 - expected_fp32)))
    return dict(
        passed=failed == 0,
        failed_elements=failed,
        elements=int(actual.size),
        max_abs=max_abs if math.isfinite(max_abs) else None,
        reference="CPU NumPy FP32 MatMul + FP32 epilogue + one RNE BF16 cast",
        matmul_reference_dtype="float32",
        epilogue_reference_dtype="float32",
        matmul_rounded_before_epilogue=False,
        framework_bf16_golden_used=False,
        independent_fp32_matmul_golden=str(matmul_golden_path),
        independent_fp32_matmul_golden_sha256=sha256(matmul_golden_path),
        tolerance="finite and (rtol=1e-3, atol=1e-3 or <=1 BF16 ULP)",
    )


def provenance(package, main, repo, env):
    artifacts = []
    for path in sorted(package.rglob("*")):
        if path.is_file():
            artifacts.append(
                dict(
                    path=str(path.relative_to(package)),
                    bytes=path.stat().st_size,
                    sha256=sha256(path),
                )
            )
    commands = {
        "git_head": ["git", "-C", str(repo), "rev-parse", "HEAD"],
        "git_status": ["git", "-C", str(repo), "status", "--short"],
        "linked_libraries": ["ldd", str(main)],
        "device_status": ["npu-smi", "info"],
    }
    result = dict(
        package_source=str(package),
        package_artifacts=artifacts,
        main=str(main),
        main_sha256=sha256(main),
        python=sys.executable,
        environment={
            key: env.get(key, "")
            for key in (
                "ASCEND_CUSTOM_OPP_PATH",
                "ASCEND_OPP_PATH",
                "LD_LIBRARY_PATH",
                "LD_PRELOAD",
            )
        },
        label="Existing package; source HEAD/status do not prove package build provenance",
    )
    cann = Path(env["ASCEND_OPP_PATH"]).parent.resolve()
    result["cann_runtime"] = dict(
        path=str(cann),
        libraries=[
            dict(path=str(cann / "lib64" / name), sha256=sha256(cann / "lib64" / name))
            for name in (
                "libopapi.so",
                "libnnopbase.so",
                "libascendcl.so",
                "libmsprofiler.so",
            )
        ],
    )
    for key, command in commands.items():
        command_env = env.copy()
        if key != "linked_libraries":
            command_env.pop("LD_PRELOAD", None)
        proc = subprocess.run(
            command, env=command_env, capture_output=True, text=True, timeout=120
        )
        result[key] = dict(
            returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr
        )
    return result


def build_primitive_runner(run, args, package, env):
    """Build the CPU test driver; fix missing returns only in a private copy."""
    root = run / "host_runner"
    root.mkdir()
    source = args.aclnn_source
    headers = ("matmul", "cast", "add", "mul")
    dispatcher = root / "testcase_fused_matmul_only.hpp"
    text = "#pragma once\n" + "".join(
        f'#include "testcase_{name}.hpp"\n' for name in headers
    )
    text += "inline int run_testcase(string &op, string &path, aclrtStream &stream) {\n"
    for name in headers:
        class_name = name.capitalize()
        text += (
            f'    if (op == "aclnn{class_name}") return '
            f"TestCase{class_name}().ParseJson(path).run(stream, op);\n"
        )
    text += (
        '    cerr << "[ERROR] Unsupported primitive: " << op << endl; return -1;\n}\n'
    )
    dispatcher.write_text(text, encoding="ascii")
    sources = [
        source / name
        for name in (
            "acl_main.cpp",
            "acl_NN_op_testcase.cpp",
            "api/feature_acl.cpp",
            "api/test_acl_model.cpp",
            "api/test_acl_network.cpp",
            "acl_nn_op/src/acl_nn_op_base.cpp",
            "acl_nn_op/src/process_manager.cpp",
            "acl_nn_op/src/acl_nn_op_case_base.cpp",
        )
    ]
    original_base = source / "acl_nn_op" / "src" / "acl_nn_op_base.cpp"
    private_base = root / "acl_nn_op_base.cpp"
    base_text = original_base.read_text(encoding="utf-8")
    fixed_helpers = []
    for helper in ("memCpyTensor", "memCpyTensorHostToDevice"):
        pattern = r"(int " + helper + r"\([^\n]*\)\s*\n\{.*?)(\n\})"
        match = re.search(pattern, base_text, flags=re.S)
        if not match:
            raise ValueError(f"Cannot locate framework helper {helper}")
        if "return ACL_SUCCESS;" not in match.group(1):
            base_text = (
                base_text[: match.end(1)]
                + "\n    return ACL_SUCCESS;"
                + base_text[match.end(1) :]
            )
            fixed_helpers.append(helper)
    private_base.write_text(base_text, encoding="utf-8")
    sources[sources.index(original_base)] = private_base
    cann = Path(env["ASCEND_OPP_PATH"]).parent
    includes = [
        root,
        source,
        source.parent / "inc_david",
        source / "acl_nn_op" / "inc",
        source / "acl_nn_op" / "testcase",
        cann / "include",
        cann / "include" / "aclnnop",
        cann / "include" / "aclnn",
        cann / "opp" / "include",
        cann / "aarch64-linux" / "include",
        cann / "aarch64-linux" / "include" / "aclnnop",
    ]
    command = [
        "g++",
        "-std=c++11",
        "-O2",
        "-w",
        "-pthread",
        "-DACLNN_FUSED_MATMUL_ONLY",
        "-DENABLE_DVPP_INTERFACE",
        "-o",
        str(args.primitive_main),
    ]
    command += ["-I" + str(path) for path in includes] + [str(path) for path in sources]
    command += [
        "-L" + str(package / "op_api" / "lib"),
        "-L" + str(cann / "lib64"),
        "-lcust_opapi",
        "-lopapi",
        "-lascendcl",
        "-lnnopbase",
        "-lmsprofiler",
    ]
    build_env = env.copy()
    build_env.pop("LD_PRELOAD", None)
    (root / "tmp").mkdir()
    build_env["TMPDIR"] = str(root / "tmp")
    print("BUILD host-only primitive aclnn_fuzz runner (no kernels)", flush=True)
    with (root / "build.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=root,
            env=build_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=True,
        )
    tracked = sources + list((source / "acl_nn_op" / "inc").rglob("*.h*"))
    tracked += [
        source / "acl_nn_op" / "testcase" / ("testcase_" + name + ".hpp")
        for name in headers
    ]
    return dict(
        command=command,
        dispatcher=str(dispatcher),
        dispatcher_sha256=sha256(dispatcher),
        sources=[dict(path=str(path), sha256=sha256(path)) for path in tracked],
        private_memcpy_fix=dict(
            original=str(original_base),
            original_sha256=sha256(original_base),
            private_copy=str(private_base),
            private_sha256=sha256(private_base),
            added_success_return=fixed_helpers,
        ),
        scope="CPU host driver only; no existing source edited, no kernel or tiling source compiled",
    )


def measure_stage(run, case, stage, args, env):
    path, config = case_json(run, case, stage)
    if (
        args.resume
        and path.is_file()
        and json.loads(path.read_text(encoding="utf-8")) != config
    ):
        raise ValueError(f"Resume configuration changed: {path}")
    write_json(path, config)
    op = config["acl_name"]
    log_dir = run / "logs" / case["name"]
    log_dir.mkdir(parents=True, exist_ok=True)
    executable = args.fused_main if stage == "fused" else args.primitive_main
    command = [
        str(executable),
        "--case_name",
        "ACL_NN_OP_MULTI_THREAD",
        "--json_path",
        str(path),
        "--thread_num",
        "1",
        "--op_name",
        op,
        "--device_id",
        str(args.device),
        "--epoch_num",
        str(args.epochs),
        "--aclprof_mode",
        "4",
        "--env_type",
        "1982",
        "--compare_loop",
        "0",
        "--enable_deterministic",
        "0",
    ]
    main_log = log_dir / (stage + ".log")
    execution_path = log_dir / (stage + "_execution.json")
    reused = args.resume and main_log.is_file()
    if reused:
        if not execution_path.is_file():
            raise RuntimeError(
                "Cached log has no recorded exit/contention validation; use a fresh run"
            )
        execution = json.loads(execution_path.read_text(encoding="utf-8"))
        if execution["command"] != command:
            raise RuntimeError("Cached execution command changed")
        if execution.get("returncode") != 0 or not execution.get(
            "device_exclusivity_checks_passed"
        ):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            archive = (
                run / "failed_attempts" / (case["name"] + "_" + stage + "_" + stamp)
            )
            archive.mkdir(parents=True)
            old_profile = run / "result" / "aclnn_result" / op / "acl_prof" / path.stem
            for artifact in (
                main_log,
                execution_path,
                log_dir / (stage + "_export.log"),
                old_profile,
                output_path(run, case, stage),
            ):
                if artifact.exists():
                    artifact.rename(archive / artifact.name)
            reused = False
            print(
                f"RETRY {case['name']} {stage}: failed/contended attempt retained in {archive}",
                flush=True,
            )
        else:
            code = execution["returncode"]
            print(
                f"RESUME {case['name']} {stage}: validating existing main log/profile",
                flush=True,
            )
    if not reused:
        check_device(run, args.device, env, case["name"] + "/" + stage + "/before")
        print(f"START {case['name']} {stage}", flush=True)
        with main_log.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            execution = dict(
                command=command,
                child_pid=process.pid,
                returncode=None,
                device_exclusivity_checks_passed=False,
            )
            write_json(execution_path, execution)
            write_status(
                run,
                state="running",
                harness_pid=os.getpid(),
                child_pid=process.pid,
                device=args.device,
                case=case["name"],
                stage=stage,
                command=command,
                device_reserved=True,
                device_released=False,
            )
            deadline = time.monotonic() + args.timeout
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, args.timeout)
                    try:
                        code = process.wait(timeout=min(5.0, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        check_device(
                            run,
                            args.device,
                            env,
                            case["name"] + "/" + stage + "/running",
                            process.pid,
                        )
            except BaseException as error:
                process.kill()
                process.wait()
                execution.update(returncode=process.returncode, interrupted=str(error))
                write_json(execution_path, execution)
                if isinstance(error, subprocess.TimeoutExpired):
                    raise RuntimeError(
                        f"{stage} timed out; child {process.pid} terminated"
                    ) from error
                raise
        execution["returncode"] = code
        write_json(execution_path, execution)
        check_device(
            run, args.device, env, case["name"] + "/" + stage + "/after", process.pid
        )
        execution["device_exclusivity_checks_passed"] = True
        write_json(execution_path, execution)
    text = main_log.read_text(encoding="utf-8", errors="replace")
    if code or "[ERROR]" in text or "[  FAILED  ]" in text:
        raise RuntimeError(
            f"{stage} failed (exit {code}); see {log_dir / (stage + '.log')}"
        )
    for marker in (
        "getWorkspaceRet: 1",
        "aclnnRet: 1",
        "syncStreamRet: 1",
        "runFlag: 1",
    ):
        if marker not in text:
            raise RuntimeError(f"{stage} lacks success marker {marker}")
    for marker in (
        "acl prof start success, ret = 0",
        "acl prof stop success, ret = 0",
        "acl prof final success, ret = 0",
        "ACL_NN_OP_MULTI_THREAD SUCCESS",
    ):
        if marker not in text:
            raise RuntimeError(f"{stage} lacks completed profiling marker {marker}")
    launched = re.findall(r"run epoch (\d+) cost:", text)
    if launched != [str(index) for index in range(1, args.epochs + 1)]:
        raise RuntimeError(
            f"{stage} did not execute exactly {args.epochs} launches: {launched}"
        )
    binary = output_path(run, case, stage)
    expected_bytes = (
        case["m"] * case["n"] * (4 if stage in ("cast_up", "vector") else 2)
    )
    if not binary.is_file() or binary.stat().st_size != expected_bytes:
        raise RuntimeError(f"Missing/truncated {stage} output")
    profile = run / "result" / "aclnn_result" / op / "acl_prof" / path.stem
    prof_dirs = list(profile.glob("PROF_*"))
    if len(prof_dirs) != 1:
        raise RuntimeError(f"Expected one profile directory, got {prof_dirs}")
    export = [
        str(args.msprof),
        "--export=on",
        "--type=text",
        "--output=" + str(prof_dirs[0]),
        "--python-path=" + sys.executable,
    ]
    export_env = env.copy()
    export_env.pop("LD_PRELOAD", None)
    write_status(
        run,
        state="exporting",
        harness_pid=os.getpid(),
        child_pid=None,
        device=args.device,
        case=case["name"],
        stage=stage,
        device_reserved=True,
        command=export,
    )
    if not (
        args.resume
        and (
            list(profile.rglob("op_summary*.csv"))
            or list(profile.rglob("task_time*.csv"))
        )
    ):
        with (log_dir / (stage + "_export.log")).open("w", encoding="utf-8") as log:
            subprocess.run(
                export,
                cwd=run,
                env=export_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=True,
            )
    result = parse_profile(profile, args.epochs, args.warmups, args.device)
    result.update(
        command=command,
        export_command=export,
        output=str(binary),
        reused_main_profile=reused,
    )
    print(f"TIMING {case['name']} {stage} {result['mean_us']:.6f} us", flush=True)
    return result


def report(run, expected, results):
    criterion = check_criteria(results, expected)
    breakdown = regression_breakdown(results, expected)
    write_json(
        run / "results.json",
        dict(
            expected_cases=expected,
            results=results,
            criteria=criterion,
            regression_breakdown=breakdown,
        ),
    )
    write_json(run / "regression_breakdown.json", breakdown)
    fields = [
        "name",
        "suite",
        "m",
        "n",
        "k",
        "op",
        "trans_a",
        "trans_b",
        "fused_us",
        "matmul_us",
        "cast_up_us",
        "vector_us",
        "cast_down_us",
        "full_sum_us",
        "half_epilogue_us",
        "error",
    ]
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    regression_fields = [
        "name",
        "target_region",
        "transpose",
        "op",
        "m",
        "n",
        "k",
        "fused_us",
        "full_sum_us",
        "delta_us",
        "regression_percent",
        "bucket",
        "threshold_regression",
    ]
    with (run / "case_regressions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=regression_fields)
        writer.writeheader()
        writer.writerows(breakdown["regressions"])
    write_status(
        run,
        expected_cases=criterion["expected_cases"],
        complete_cases=criterion["complete_cases"],
        observed_operator_measurements=criterion["observed_operator_measurements"],
        planned_operator_measurements=criterion["planned_operator_measurements"],
        criteria=criterion,
    )
    outcome = (
        "INCOMPLETE (no acceptance evaluation)"
        if criterion["complete_cases"] < len(expected)
        else "PASS"
        if criterion["pass_all"]
        else "FAIL"
    )
    lines = [
        "# aclnn_fuzz Device Kernel Benchmark",
        "",
        "Timing: sum of profiler device Task Duration(us) per launch; warmups excluded.",
        "Baseline: BF16 MatMul + BF16-to-FP32 Cast + FP32 Add/Mul + FP32-to-BF16 Cast.",
        "x3 FP32 conversion is prepared outside timing. Precision uses a separate FP32 golden when requested.",
        "Existing package provenance is in provenance.json; this is not a pristine-HEAD claim.",
        "",
        f"Measurement complete: {criterion['complete_cases']}/{len(expected)} cases; "
        f"{criterion['observed_operator_measurements']}/{len(expected) * len(STAGES)} operator profiles.",
        "Primary 10% regression denominator: respective small/large latency subgroup (stricter).",
        "Alternative 10% denominator: all requested generalized cases, reported separately in criteria JSON.",
        "Incomplete collections never receive an acceptance pass. No precision pass is implied by perf-only runs.",
        "",
        "Overall selected-suite result: " + outcome,
        "",
        "```json",
        json.dumps(criterion, indent=2),
        "```",
        "",
        "| Case | Fused us | MatMul us | Cast up us | Add/Mul us | Cast down us | Full us | Half epilogue us |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        if item.get("error"):
            lines.append(f"| {item['name']} FAILED | {item['error']} | | | | | | |")
        elif "full_sum_us" not in item:
            lines.append(f"| {item['name']} INCOMPLETE | | | | | | | |")
        else:
            values = [
                item[key]
                for key in (
                    "fused_us",
                    "matmul_us",
                    "cast_up_us",
                    "vector_us",
                    "cast_down_us",
                    "full_sum_us",
                    "half_epilogue_us",
                )
            ]
            lines.append(
                "| "
                + item["name"]
                + " | "
                + " | ".join(f"{value:.6f}" for value in values)
                + " |"
            )
    if breakdown["groups"]:
        lines += [
            "",
            "## Regression Groups",
            "",
            breakdown["region_semantics"],
            breakdown["transpose_semantics"],
            "",
            "| Group | Measured/Expected | Mean fused us | Mean full us | Full-sum regressions | >2us small | >5% large |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for dimension, values in breakdown["groups"].items():
            for name, group in sorted(values.items()):
                fused = (
                    f"{group['average_fused_us']:.6f}" if group["measured"] else "N/A"
                )
                full = (
                    f"{group['average_full_sum_us']:.6f}"
                    if group["measured"]
                    else "N/A"
                )
                lines.append(
                    f"| {dimension}:{name} | {group['measured']}/{group['expected']} | {fused} | {full} | "
                    f"{len(group['full_sum_exceeded'])} | {len(group['small_threshold_regressions'])} | "
                    f"{len(group['large_threshold_regressions'])} |"
                )
    if (run / "contention.json").is_file():
        lines += [
            "",
            "Collection blocked or invalidated by contention. See contention.json and device_monitor.jsonl.",
        ]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return criterion


def run_benchmark(args):
    import numpy as np

    root = args.work_root.resolve()
    if not args.run_name or not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        raise ValueError("--run-name must be a simple private directory name")
    run = root / args.run_name
    if args.package and (
        args.package.resolve() == run or run in args.package.resolve().parents
    ):
        raise ValueError("Package source must not be inside its destination")
    run.mkdir(parents=True, exist_ok=args.resume)
    all_cases = cases(args.seed)
    expected = [
        case for case in all_cases if args.suite == "all" or case["suite"] == args.suite
    ]
    if args.cases:
        names = set(args.cases.split(","))
        if names - {case["name"] for case in expected}:
            raise ValueError("Unknown --cases selection")
        expected = [case for case in expected if case["name"] in names]
    if (
        args.resume
        and json.loads((run / "selected_cases.json").read_text(encoding="utf-8"))
        != expected
    ):
        raise ValueError("Resume case selection/seed changed")
    write_json(run / "all_cases.json", all_cases)
    write_json(run / "selected_cases.json", expected)
    if args.action == "generate":
        for case in expected:
            for stage in STAGES:
                path, config = case_json(run, case, stage)
                write_json(path, config)
            if args.with_inputs:
                generate_inputs(run, case, np)
        print(
            f"Generated {len(expected)} cases (100 generalized in all_cases.json) in {run}"
        )
        return 0
    if (
        not args.package
        or not (args.package / "op_api" / "lib" / "libcust_opapi.so").is_file()
    ):
        raise ValueError(
            "--package must point to a vendor containing op_api/lib/libcust_opapi.so"
        )
    build_runner = args.primitive_main is None
    if build_runner:
        args.primitive_main = run / "host_runner" / "main"
    main = args.primitive_main
    package = run / "package" / args.package.name
    if not args.resume:
        shutil.copytree(args.package, package, symlinks=False)
    else:
        previous = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        for key in ("epochs", "warmups", "seed", "device"):
            if previous[key] != getattr(args, key):
                raise ValueError(f"Resume {key} changed")
        if str(package) != previous["package_snapshot"]:
            raise ValueError("Resume package path changed")
        for artifact in previous["package_artifacts"]:
            if sha256(package / artifact["path"]) != artifact["sha256"]:
                raise ValueError(f"Resume package snapshot changed: {artifact['path']}")
        if (
            sha256(main) != previous["main_sha256"]
            or sha256(args.fused_main) != previous["fused_main_sha256"]
        ):
            raise ValueError("Resume executable changed")
    env = os.environ.copy()
    env.update(
        ASCEND_CUSTOM_OPP_PATH=str(package),
        LD_PRELOAD=str(package / "op_api" / "lib" / "libcust_opapi.so"),
        LD_LIBRARY_PATH=str(package / "op_api" / "lib")
        + ":"
        + env.get("LD_LIBRARY_PATH", ""),
        ASCEND_CACHE_PATH=str(run / "cache"),
        ASCEND_WORK_PATH=str(run / "runtime"),
        ASCEND_PROCESS_LOG_PATH=str(run / "runtime_logs"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    # Physical device_id is used directly; inherited visibility remapping is unsafe.
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.pop("ASCEND_DEVICE_ID", None)
    env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"
    for name in ("cache", "runtime", "runtime_logs"):
        (run / name).mkdir(exist_ok=args.resume)
    # msprof_analysis requires the unversioned name, absent on this host.
    profiler_lib = run / "profiler_lib"
    profiler_lib.mkdir(exist_ok=args.resume)
    sqlite = Path("/usr/lib64/libsqlite3.so.0")
    if sqlite.is_file() and not (profiler_lib / "libsqlite3.so").exists():
        (profiler_lib / "libsqlite3.so").symlink_to(sqlite.resolve())
    env["LD_LIBRARY_PATH"] = str(profiler_lib) + ":" + env["LD_LIBRARY_PATH"]
    runner_info = (
        previous.get("host_runner")
        if args.resume
        else build_primitive_runner(run, args, package, env)
        if build_runner
        else None
    )
    info = previous if args.resume else provenance(args.package, main, args.repo, env)
    if args.resume:
        if env.get("ASCEND_OPP_PATH") != info["environment"]["ASCEND_OPP_PATH"]:
            raise ValueError("Resume CANN environment changed")
        info.setdefault("resume_commands", []).append(sys.argv)
    info.update(
        package_snapshot=str(package),
        epochs=args.epochs,
        warmups=args.warmups,
        seed=args.seed,
        device=args.device,
        numpy_version=np.__version__,
        argv=sys.argv,
        correctness_requested=args.verify,
        harness_sha256=sha256(Path(__file__)),
        host_runner=runner_info,
        fused_main=str(args.fused_main),
        fused_main_sha256=sha256(args.fused_main),
        profiler_sqlite_alias=str(profiler_lib / "libsqlite3.so"),
        profiler_environment_library_path=env["LD_LIBRARY_PATH"],
    )
    write_json(run / "provenance.json", info)
    # Prevent concurrent harnesses in this private workspace from using the device.
    lock = root / ("device_" + str(args.device) + ".lock")
    results_path = run / "results.json"
    results = (
        json.loads(results_path.read_text(encoding="utf-8"))["results"]
        if args.resume and results_path.is_file()
        else []
    )
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()) + "\n")
    blocked = None
    try:
        if args.resume and (run / "contention.json").is_file():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            (run / "contention.json").rename(
                run / ("contention_previous_" + stamp + ".json")
            )
        write_status(
            run,
            state="preflight",
            harness_pid=os.getpid(),
            child_pid=None,
            device=args.device,
            device_reserved=True,
            device_released=False,
            correctness_requested=args.verify,
            blocked_reason=None,
        )
        report(run, expected, results)
        try:
            check_device(run, args.device, env, "preflight")
        except DeviceBusyError as error:
            blocked = str(error)
            print(f"BLOCKED: {blocked}", flush=True)
        if not blocked:
            results = []
        for case in expected if not blocked else []:
            item = dict(case)
            results.append(item)
            try:
                manifest_path = run / "inputs" / case["name"] / "manifest.json"
                if args.resume and manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if any(
                        sha256(Path(value["path"])) != value["sha256"]
                        for value in manifest.values()
                    ):
                        raise ValueError("Resume input binary changed")
                else:
                    write_json(manifest_path, generate_inputs(run, case, np))
                item["timings"] = {}
                for stage in STAGES:
                    timing = measure_stage(run, case, stage, args, env)
                    item["timings"][stage] = timing
                    item[stage + "_us"] = timing["mean_us"]
                    report(run, expected, results)
                epilogue = item["cast_up_us"] + item["vector_us"] + item["cast_down_us"]
                item["full_sum_us"] = item["matmul_us"] + epilogue
                item["half_epilogue_us"] = item["matmul_us"] + 0.5 * epilogue
                if args.verify == "all" or (
                    args.verify == "network" and case["suite"] == "network"
                ):
                    write_status(
                        run,
                        state="cpu_golden",
                        harness_pid=os.getpid(),
                        child_pid=None,
                        device=args.device,
                        case=case["name"],
                        device_reserved=True,
                    )
                    item["correctness"] = verify_case(run, case, np)
                    print(f"GOLDEN {case['name']} {item['correctness']}", flush=True)
                else:
                    item["correctness"] = dict(status="not_checked")
            except Exception as error:
                item["error"] = str(error)
                print(f"FAILED {case['name']}: {error}", flush=True)
                if isinstance(error, DeviceBusyError):
                    blocked = str(error)
            report(run, expected, results)
            if blocked or (item.get("error") and not args.keep_going):
                break
        criterion = report(run, expected, results)
        latest = json.loads((run / "device_latest.json").read_text(encoding="utf-8"))
        write_status(
            run,
            state="blocked_device" if blocked else "finished",
            harness_pid=os.getpid(),
            child_pid=None,
            device=args.device,
            criteria=criterion,
            blocked_reason=blocked,
            device_reserved=False,
            device_released=True,
            device_idle_at_last_observation=latest["query_valid"]
            and not latest["device_pids"],
        )
        print(json.dumps(criterion, indent=2), flush=True)
        return 2 if blocked else 0 if criterion["pass_all"] else 1
    finally:
        lock.unlink()


class HarnessTests(unittest.TestCase):
    @staticmethod
    def timed_result(case, fused, full, half=None):
        epilogue = 3.0 if half is None else 2 * (full - half)
        item = dict(
            case,
            fused_us=fused,
            full_sum_us=full,
            half_epilogue_us=full - 0.5 * epilogue,
            matmul_us=full - epilogue,
            cast_up_us=epilogue / 3,
            vector_us=epilogue / 3,
            cast_down_us=epilogue / 3,
        )
        item["timings"] = {stage: dict(mean_us=item[stage + "_us"]) for stage in STAGES}
        return item

    def test_generation(self):
        generated = cases()
        self.assertEqual(102, len(generated))
        self.assertEqual(102, len({case["name"] for case in generated}))
        self.assertEqual(2, sum(case["suite"] == "network" for case in generated))
        generalized = [case for case in generated if case["suite"] == "generalized"]
        self.assertEqual(100, len(generalized))
        self.assertEqual(
            50,
            len(
                {
                    (case["m"], case["n"], case["k"], case["trans_a"], case["trans_b"])
                    for case in generalized
                }
            ),
        )
        self.assertEqual(cases(), cases())
        self.assertEqual(50, sum(case["op"] == "add" for case in generalized))
        for shape in SHAPES:
            self.assertEqual(
                2,
                sum(
                    tuple(case[key] for key in ("m", "n", "k")) == shape[1:]
                    and not case["trans_a"]
                    and not case["trans_b"]
                    for case in generalized
                ),
            )

    def test_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "op_summary_5.csv"
            fields = [
                "OP Type",
                "Task Type",
                "Op Name",
                "Task Start Time(us)",
                "Task Duration(us)",
                "Device_id",
            ]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for launch in range(4):
                    for index, op in enumerate(("Cast", "MatMulV3")):
                        writer.writerow(
                            dict(
                                zip(
                                    fields,
                                    [
                                        op,
                                        "AI_CORE",
                                        op,
                                        10 * launch + index,
                                        100 if launch == 0 else index + 1,
                                        5,
                                    ],
                                )
                            )
                        )
            result = parse_profile(root, 4, 1, 5)
            self.assertEqual(3.0, result["mean_us"])
            self.assertEqual([3.0] * 3, result["samples_us"])
            with self.assertRaises(ValueError):
                parse_profile(root, 3, 1, 5)
            with self.assertRaises(ValueError):
                parse_profile(root, 4, 1, 4)
            with self.assertRaises(ValueError):
                parse_profile(root, 4, 4, 5)
            original = path.read_text()
            path.write_text(original + "\n".join(original.splitlines()[1:]) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                parse_profile(root, 4, 1, 5)
            path.write_text(original)
            with path.open("a") as stream:
                stream.write("Cast,AI_CORE,Cast,50,nan,5\n")
            with self.assertRaises(ValueError):
                parse_profile(root, 4, 1, 5)

    def test_criteria(self):
        expected = [dict(name=str(index), suite="generalized") for index in range(20)]
        results = [
            self.timed_result(
                case, 22.0 if index < 10 else 105.0, 20.0 if index < 10 else 100.0
            )
            for index, case in enumerate(expected)
        ]
        # Exact threshold equality is not a regression, but average still fails.
        criterion = check_criteria(results, expected)
        self.assertTrue(criterion["groups"]["generalized"]["small_pass"])
        self.assertTrue(criterion["groups"]["generalized"]["large_pass"])
        results[0]["fused_us"] = 22.01
        results[1]["fused_us"] = 22.01
        results[0]["timings"]["fused"]["mean_us"] = 22.01
        results[1]["timings"]["fused"]["mean_us"] = 22.01
        self.assertFalse(
            check_criteria(results, expected)["groups"]["generalized"]["small_pass"]
        )
        self.assertTrue(
            check_criteria(results, expected)["groups"]["generalized"][
                "small_pass_total_denominator"
            ]
        )
        self.assertFalse(check_criteria(results[:-1], expected)["pass_all"])
        self.assertFalse(
            check_criteria(results[:-1], expected)["groups"]["generalized"][
                "acceptance_evaluated"
            ]
        )
        self.assertIsNone(
            check_criteria(results[:-1], expected)["groups"]["generalized"][
                "small_total_bad_fraction"
            ]
        )
        net = [dict(name="net", suite="network")]
        row = self.timed_result(net[0], 10.0, 11.0, 10.0)
        self.assertTrue(check_criteria([row], net)["pass_all"])
        row["full_sum_us"] = float("inf")
        self.assertFalse(check_criteria([row], net)["pass_all"])
        row["full_sum_us"] = 11.0
        broken = dict(row, timings={"fused": row["timings"]["fused"]})
        self.assertFalse(check_criteria([broken], net)["pass_all"])
        row["correctness"] = dict(passed=False)
        self.assertFalse(check_criteria([row], net)["pass_all"])

    def test_exact_all_102(self):
        expected = cases()
        results = [self.timed_result(case, 50.0, 100.0, 75.0) for case in expected]
        self.assertTrue(check_criteria(results, expected)["pass_all"])
        self.assertTrue(check_criteria(results, expected)["full_all_102_selection"])
        self.assertEqual(102, check_criteria(results, expected)["complete_cases"])
        self.assertFalse(check_criteria(results[:-1], expected)["pass_all"])
        self.assertFalse(check_criteria(results + [results[0]], expected)["pass_all"])
        self.assertFalse(
            check_criteria(results + [dict(results[0], name="unexpected")], expected)[
                "pass_all"
            ]
        )

    def test_breakdown_and_incomplete_report(self):
        expected = [case for case in cases() if case["suite"] == "generalized"]
        item = self.timed_result(expected[0], 25.0, 20.0)
        breakdown = regression_breakdown([item], expected)
        self.assertEqual(60, breakdown["groups"]["target_region"]["sk"]["expected"])
        self.assertEqual(40, breakdown["groups"]["target_region"]["dpsk"]["expected"])
        self.assertEqual("NN", breakdown["regressions"][0]["transpose"])
        self.assertTrue(breakdown["regressions"][0]["threshold_regression"])
        with tempfile.TemporaryDirectory() as temp:
            result = report(Path(temp), expected, [dict(expected[0], timings={})])
            self.assertFalse(result["pass_all"])
            self.assertEqual(0, result["complete_cases"])
            self.assertEqual(500, result["planned_operator_measurements"])
            self.assertEqual(
                100,
                len(
                    json.loads((Path(temp) / "results.json").read_text())[
                        "expected_cases"
                    ]
                ),
            )

    def test_device_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            processes = subprocess.CompletedProcess(
                [], 0, "Process id:123 Process memory(MB):410", ""
            )
            usage = subprocess.CompletedProcess([], 0, "NPU Utilization(%):100", "")
            with mock.patch.object(subprocess, "run", side_effect=[processes, usage]):
                with self.assertRaises(DeviceBusyError):
                    check_device(root, 5, {}, "before")
            self.assertEqual(
                [123],
                json.loads((root / "device_latest.json").read_text())["foreign_pids"],
            )
            with mock.patch.object(subprocess, "run", side_effect=[processes, usage]):
                self.assertEqual(
                    [],
                    check_device(root, 5, {}, "running", owned_pid=123)["foreign_pids"],
                )
            invalid = subprocess.CompletedProcess([], 0, "Unknown output", "")
            with mock.patch.object(subprocess, "run", side_effect=[invalid, usage]):
                with self.assertRaises(DeviceBusyError):
                    check_device(root, 5, {}, "invalid")

    def test_interrupted_cache_is_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case = cases()[2]
            args = argparse.Namespace(
                resume=True,
                fused_main=Path("fused"),
                primitive_main=Path("primitive"),
                device=5,
                epochs=6,
                warmups=1,
                timeout=30,
                msprof=Path("msprof"),
            )
            path, config = case_json(root, case, "fused")
            write_json(path, config)
            logs = root / "logs" / case["name"]
            logs.mkdir(parents=True)
            (logs / "fused.log").write_text("interrupted attempt\n")
            command = [
                "fused",
                "--case_name",
                "ACL_NN_OP_MULTI_THREAD",
                "--json_path",
                str(path),
                "--thread_num",
                "1",
                "--op_name",
                "aclnnFusedMatmul",
                "--device_id",
                "5",
                "--epoch_num",
                "6",
                "--aclprof_mode",
                "4",
                "--env_type",
                "1982",
                "--compare_loop",
                "0",
                "--enable_deterministic",
                "0",
            ]
            write_json(
                logs / "fused_execution.json",
                dict(
                    command=command,
                    returncode=-9,
                    device_exclusivity_checks_passed=False,
                ),
            )
            profile = (
                root
                / "result"
                / "aclnn_result"
                / "aclnnFusedMatmul"
                / "acl_prof"
                / path.stem
            )
            (profile / "PROF_bad").mkdir(parents=True)

            def launch(*unused, **kwargs):
                log = kwargs["stdout"]
                log.write(
                    "\n".join(
                        [
                            "getWorkspaceRet: 1",
                            "aclnnRet: 1",
                            "syncStreamRet: 1",
                            "runFlag: 1",
                            "acl prof start success, ret = 0",
                            "acl prof stop success, ret = 0",
                            "acl prof final success, ret = 0",
                            "ACL_NN_OP_MULTI_THREAD SUCCESS",
                        ]
                    )
                    + "\n"
                    + "\n".join(f"run epoch {index} cost:" for index in range(1, 7))
                )
                output_path(root, case, "fused").write_bytes(
                    b"\0" * (case["m"] * case["n"] * 2)
                )
                (profile / "PROF_good").mkdir(parents=True)
                (profile / "PROF_good" / "op_summary.csv").write_text("mock profile\n")
                return mock.Mock(pid=123, returncode=0, wait=mock.Mock(return_value=0))

            with (
                mock.patch(__name__ + ".check_device"),
                mock.patch.object(subprocess, "Popen", side_effect=launch),
                mock.patch(
                    __name__ + ".parse_profile", return_value=dict(mean_us=10.0)
                ),
            ):
                result = measure_stage(root, case, "fused", args, {})
            self.assertFalse(result["reused_main_profile"])
            archived = list((root / "failed_attempts").glob("*/fused.log"))
            self.assertEqual(1, len(archived))
            self.assertEqual("interrupted attempt\n", archived[0].read_text())

    def test_device_task_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "task_time_20261008.csv"
            text = (
                "Device_id,kernel_name,kernel_type,task_time(us),task_start(us)\n"
                "5,N/A,AI_CORE,100,0\n5,N/A,MEMCPY,500,1\n"
                "5,N/A,AI_CORE,3,10\n5,N/A,AI_CORE,5,20\n"
            )
            path.write_text(text)
            result = parse_profile(root, 3, 1, 5)
            self.assertEqual(4, result["mean_us"])
            self.assertEqual("task_time", result["csv_format"])
            self.assertFalse(result["operator_metadata_available"])
            path.write_text(text.replace("AI_CORE,5,20", "AI_CORE,nan,20"))
            with self.assertRaises(ValueError):
                parse_profile(root, 3, 1, 5)

    def test_configs(self):
        root = Path(tempfile.gettempdir()).resolve() / "private" / "run"
        case = cases()[0]
        path, fused = case_json(root, case, "fused")
        tensors = {
            value["name"]: value
            for value in fused["input"]
            if value["type"] == "tensor"
        }
        self.assertEqual([14400, 3072], tensors["input0"]["shape"])
        self.assertNotIn("input2", tensors)
        self.assertTrue(fused["use_bin"])
        self.assertEqual(root / "result", (path.parent / "../../../result").resolve())
        _, cast = case_json(root, case, "cast_up")
        self.assertEqual("fp32", cast["output"][0]["dtype"])
        self.assertEqual("data_type", cast["input"][1]["type"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("run", "generate", "report", "self-test"))
    parser.add_argument("--work-root", type=Path, default=WORK_ROOT)
    parser.add_argument("--run-name", default="baseline_network")
    parser.add_argument(
        "--suite", choices=("network", "generalized", "all"), default="network"
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated case names; reported as a subset",
    )
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--package", type=Path)
    parser.add_argument(
        "--fused-main",
        type=Path,
        default=FRAMEWORK / "Aclnn" / "out" / "main",
        help="Sep 8 fused-only executable; the Sep 7 main lacks this dispatch",
    )
    parser.add_argument(
        "--primitive-main",
        type=Path,
        help="Optional existing runner; otherwise build a private host-only runner",
    )
    parser.add_argument(
        "--aclnn-source", type=Path, default=FRAMEWORK / "Aclnn" / "src_david"
    )
    parser.add_argument("--repo", type=Path, default=Path("/home/j00887517/ops-nn"))
    parser.add_argument(
        "--msprof",
        type=Path,
        default=Path("/usr/local/Ascend/cann/tools/profiler/bin/msprof"),
    )
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--verify", choices=("none", "network", "all"), default="network"
    )
    parser.add_argument(
        "--with-inputs",
        action="store_true",
        help="Write deterministic binaries in generate mode",
    )
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only validated private inputs/package/main profiles",
    )
    args = parser.parse_args()
    if args.action == "self-test":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(HarnessTests)
        return (
            0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
        )
    if args.epochs <= args.warmups or args.warmups < 0:
        parser.error("Require epochs > warmups >= 0")
    if args.action == "report":
        run = args.work_root / args.run_name
        data = json.loads((run / "results.json").read_text(encoding="utf-8"))
        return (
            0 if report(run, data["expected_cases"], data["results"])["pass_all"] else 1
        )
    return run_benchmark(args)


if __name__ == "__main__":
    sys.exit(main())
