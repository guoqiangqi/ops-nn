# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bridge the repository's per-variant shell targets to the SDK bundle contract."""

import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys


class KernelSpecAdapter:
    @staticmethod
    def configure(argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", required=True)
        parser.add_argument("--source-root", required=True)
        parser.add_argument("--opc-config", required=True)
        parser.add_argument("--mode", required=True, choices=("Normal", "SK"))
        parser.add_argument("--source-map", nargs=2, action="append", default=[])
        parser.add_argument("--task", nargs=2, action="append", default=[])
        args = parser.parse_args(argv)
        context = {
            "mode": args.mode,
            "source_root": args.source_root,
            "copied_source_root": args.source_root,
            "source_maps": args.source_map,
            "opc_config": args.opc_config,
            "tasks": sorted({(op, soc) for op, soc in args.task}),
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(context)
        if not output.exists() or output.read_text(encoding="utf-8") != serialized:
            (output.parent / "install.cmake").unlink(missing_ok=True)
            output.write_text(serialized, encoding="utf-8")

    @staticmethod
    def plan(argv):
        if argv[:1] == ["--result-list"]:
            if len(argv) != 2:
                raise ValueError("plan --result-list requires one file")
            argv = Path(argv[1]).read_text(encoding="utf-8").splitlines()
        pending = json.dumps(
            {"status": "failed", "source": "", "reason": "OPC task has not completed"}
        )
        for result_path in argv:
            result = Path(result_path)
            if len(result.parents) > 3 and result.parents[2].name == "results":
                (result.parents[3] / "install.cmake").unlink(missing_ok=True)
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(pending)

    @staticmethod
    def run(argv):
        result, directory = map(Path, argv[:2])
        command = argv[2:]
        KernelSpecAdapter.plan([str(result)])
        shutil.rmtree(directory, ignore_errors=True)
        input_param = next(
            arg.split("=", 1)[1] for arg in command if arg.startswith("--input_param=")
        )
        config = json.loads(Path(input_param).read_text(encoding="utf-8"))
        if config["op_list"] == []:
            result.write_text(
                json.dumps({"status": "filtered", "source": "", "reason": "empty OPC input"}),
                encoding="utf-8",
            )
            print(f"[INFO] Skip empty OPC input: {input_param}", flush=True)
            return
        sources = set()
        filtered = False
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            close_fds=False,
            env={**os.environ, "ASCENDC_KERNEL_SPEC_RECORD_SOURCE": "1"},
        ) as process:
            for line in process.stdout:
                print(line, end="")
                filtered |= (
                    "None of the given tiling keys are in the supported list" in line
                )
                if line.startswith("ASCENDC_KERNEL_SPEC_SOURCE="):
                    sources.add(line.rstrip("\n").split("=", 1)[1])
            returncode = process.wait()
        sys.stdout.flush()
        if returncode == 1 and filtered:
            result.write_text(
                json.dumps(
                    {
                        "status": "filtered",
                        "source": "",
                        "reason": "tiling keys were filtered",
                    }
                ),
                encoding="utf-8",
            )
            return
        if returncode:
            raise RuntimeError(f"Kernel compilation failed ({returncode}): {command}")
        manifests = any(directory.rglob("*_manifest.json"))
        if not manifests and not any(directory.rglob(".manifest-skipped")):
            raise RuntimeError(
                f"Kernel compilation produced no Kernel Spec result: {command}"
            )
        if manifests and len(sources) != 1:
            raise RuntimeError(
                f"Kernel compilation did not report one source: {command}"
            )
        result.write_text(
            json.dumps(
                {
                    "status": "completed" if manifests else "filtered",
                    "source": next(iter(sources)) if manifests else "",
                    "reason": "" if manifests else "manifest generation was skipped",
                }
            ),
            encoding="utf-8",
        )

    @staticmethod
    def finish(argv):
        config, work = map(Path, argv)
        context = json.loads(config.read_text())
        for op, soc in context["tasks"]:
            records = sorted((work / "results" / soc.lower() / op).glob("*.json"))
            if not records:
                raise RuntimeError(f"No OPC tasks were registered: {op}/{soc}")
            results = [json.loads(result.read_text()) for result in records]
            if any(
                result["status"] not in {"completed", "filtered"} for result in results
            ):
                raise RuntimeError(f"OPC tasks did not complete: {op}/{soc}")
            sources = {
                result["source"]
                for result in results
                if result["status"] == "completed"
            }
            if len(sources) > 1:
                raise RuntimeError(f"Producer uses multiple source files: {op}/{soc}")
            directory = work / "input" / soc.lower() / op
            directory.mkdir(parents=True, exist_ok=True)
            receipt = {
                "status": "completed" if sources else "filtered",
                "source": next(iter(sources)) if sources else "",
                "reason": "" if sources else "all OPC tasks filtered",
            }
            (directory / ".producer-result.json").write_text(
                json.dumps(receipt), encoding="utf-8"
            )


if __name__ == "__main__":
    try:
        getattr(KernelSpecAdapter, sys.argv[1])(sys.argv[2:])
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(str(error))
