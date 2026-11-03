#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""GE adapter for ops-profiling/collect_perf_application.py.

--config pins the runner, commands and exact profiler kernel names learned from
a diagnostic capture. The collector validates all preparation/warmup/target
launches against the manifest; this adapter never guesses missing task names.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["small", "fused", "native", "auto"], required=True
    )
    parser.add_argument("--case-ids")
    parser.add_argument("--samples", type=int, choices=[10], default=10)
    parser.add_argument("--execution-manifest", type=Path)
    parser.add_argument("--warmup-mode", choices=["framework_ops"])
    parser.add_argument("--warmup-op", choices=["ArgMax"])
    parser.add_argument("--probe-warmup-op", choices=["ArgMax"])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    runner = Path(config["runner"]).resolve(strict=True)
    if hashlib.sha256(runner.read_bytes()).hexdigest() != config["runner_sha256"]:
        raise ValueError("runner changed since topology was recorded")
    if args.probe_warmup_op:
        subprocess.run(
            [str(runner), "--probe-warmup-op", args.probe_warmup_op],
            check=True,
            timeout=300,
        )
        return
    if (
        not args.case_ids
        or not args.execution_manifest
        or not args.warmup_mode
        or not args.warmup_op
    ):
        parser.error("case ids, execution manifest and warmup arguments are required")
    env = dict(
        os.environ,
        RMS_NORM_PROFILE="1",
        MAKEFLAGS="-j8",
        CMAKE_BUILD_PARALLEL_LEVEL="8",
        JOBS="8",
        TE_PARALLEL_COMPILER="8",
        MAX_COMPILE_CORE_NUMBER="8",
        CANN_KNOWLEDGE_BANK_PROCESS_NUM="1",
    )
    conditioning = config.get("conditioning")
    if conditioning not in ("graph_control", "host_synchronize"):
        raise ValueError("conditioning must be graph_control or host_synchronize")
    embedded = conditioning == "graph_control"
    env.pop("RMS_NORM_OP_PROFILE", None)
    placement = config.get("input_placement", "host")
    if placement not in ("host", "device"):
        raise ValueError("input_placement must be host or device")
    dynamic = config.get("dynamic_prefix", False)
    if not isinstance(dynamic, bool):
        raise ValueError("dynamic_prefix must be a boolean")
    env.pop("RMS_NORM_DEVICE_INPUTS", None)
    env.pop("RMS_NORM_DYNAMIC_PREFIX", None)
    if placement == "device":
        env["RMS_NORM_DEVICE_INPUTS"] = "1"
    if dynamic:
        env["RMS_NORM_DYNAMIC_PREFIX"] = "1"
    env.pop("RMS_NORM_EMBEDDED_WARMUP", None)
    if embedded:
        if args.mode == "auto":
            raise ValueError(
                "graph-control profiling uses fused mode; validate automatic GE fusion separately"
            )
        env["RMS_NORM_EMBEDDED_WARMUP"] = "1"
    manifest = dict(
        schema_version=5,
        samples_per_case=10,
        target_operator="RmsNorm",
        warmup=dict(
            mode="framework_ops",
            logical_op="ArgMax",
            implementation="ge_argmax_256mib_fp16_v1",
            tensor_bytes=268435456,
            tensor_allocation=dict(
                shape=[128, 1024, 1024], dtype="float16", elements=134217728
            ),
        ),
        conditioning=conditioning,
        input_placement=placement,
        dynamic_prefix=dynamic,
        case_runs=[],
    )
    for case_id in args.case_ids.split(","):
        case = config["cases"][case_id]
        directory = Path(case["directory"]).resolve(strict=True)
        for filename, digest in case["inputs"].items():
            if (
                hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"input changed: {directory / filename}")
        topology = case["topology"][args.mode]
        env["ASCEND_CACHE_PATH"] = str(directory / "cache")
        switch = "switch-auto.json" if args.mode == "auto" else "switch.json"
        command = [
            str(runner),
            str(directory),
            args.mode,
            *case["arguments"],
            str(directory / switch),
        ]
        subprocess.run(command, cwd=directory, env=env, check=True, timeout=300)
        warmup, target = topology["warmup"], topology["target"]
        preparation = warmup + target if embedded else target
        manifest["case_runs"].append(
            dict(
                case_id=case_id,
                preparation_kernel_sequence=preparation,
                warmup_kernel_sequence=warmup,
                target_kernel_sequence=target,
                iteration_kernel_sequence=warmup + target,
            )
        )
    args.execution_manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.execution_manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.execution_manifest)


if __name__ == "__main__":
    main()
