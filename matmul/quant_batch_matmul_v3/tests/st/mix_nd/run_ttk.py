#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run generated TTK suites without treating an unexecuted case as a pass."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--mode", choices=("kernel", "aclnn"), required=True)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--parallel-compile", type=int, default=4)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--kernel-mode", choices=("jit", "binary"), default="jit")
    parser.add_argument("--task-prof", choices=("true", "false"), default="true")
    parser.add_argument("--filter", default="")
    args = parser.parse_args()
    suite = args.suite.resolve()
    plugin = Path(__file__).resolve().parent / "assets/mix_nd_golden.py"
    if not (suite / "manifest.json").is_file():
        parser.error("Generate the suite and manifest first")
    cmd = [
        sys.executable,
        "-m",
        "ttk",
        args.mode,
        "-i",
        str(suite / f"ttk_{args.mode}_mix_nd.csv"),
        "-o",
        str(suite / f"{args.mode}_result.csv"),
        "--plugin",
        str(plugin),
        f"--pc={args.parallel_compile}",
        f"--dev={args.devices}",
        "--warmup=false",
        "--run",
        "1",
        "--compare",
        "close",
        "--task-prof",
        args.task_prof,
    ]
    if args.mode == "kernel":
        cmd += ["-d=false"]
        cmd += ["-c=true"] if args.kernel_mode == "jit" else ["-b=release"]
    if args.filter:
        cmd += ["-t", args.filter]
    report = {
        "command": cmd,
        "started": time.time(),
        "status": "running",
        "filter": args.filter,
        "python": sys.version,
        "environment": {
            k: os.environ.get(k)
            for k in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH")
        },
        "acceptance": "pending: requires result CSV AND actual tensor-api route evidence",
    }
    report_path = suite / f"{args.mode}_execution.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (suite / f"{args.mode}_run.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
            code = result.returncode
            report["status"] = "process_succeeded" if code == 0 else "process_failed"
        except subprocess.TimeoutExpired:
            report["status"] = "timeout"
            code = 124
        except OSError as exc:
            report["status"] = "launch_failed"
            report["error"] = str(exc)
            code = 125
    report["finished"] = time.time()
    report["returncode"] = code
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
