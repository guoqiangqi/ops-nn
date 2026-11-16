# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""显式加载一套 NN/math 安装、检查 A2 占用并保存完整功能和来源证据。"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
MAX_AICORE_EXCLUSIVE = 2
COMMAND_TIMEOUT_SECONDS = 30


def now():
    """同时记录 UTC 和北京时间，避免把跨时区时间误作同一批观测。"""
    value = datetime.now(timezone.utc)
    return {
        "utc": value.isoformat(),
        "asia_shanghai": value.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(),
    }


def write_json(path, content):
    """输出可读的证据文件，不覆盖其他轮次目录。"""
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")


def file_entry(path):
    """记录真实文件路径与内容散列，符号链接按实际目标解释。"""
    path = path.resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def snapshot(device, path):
    """逐项记录被测卡的占用、健康和进程；不终止其他任务。"""
    parts = []
    for kind in ("usages", "health", "proc-mem"):
        command = ["npu-smi", "info", "-t", kind, "-i", str(device), "-c", "0"]
        result = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
        parts.append(
            {
                "command": command,
                "exit_code": result.returncode,
                "output": result.stdout,
            }
        )
    write_json(path, {"time": now(), "queries": parts})
    return parts


def frozen_files(nn, math):
    """冻结安装内容及适配代码；构建缓存和本轮输出不混入输入清单。"""
    files = [
        path for vendor in (nn, math) for path in vendor.rglob("*") if path.is_file()
    ]
    files += [p for p in ROOT.rglob("*") if p.suffix in (".py", ".cpp")]
    files += [ROOT.parent / "gather_elements/op_api/aclnn_select_top_k.h"]
    return [file_entry(path) for path in sorted(files)]


def audit_sources(output, nn, math):
    """将 API 的 dladdr 与实际 BinLoad 日志分别核验，避免仅凭 API hash 推断内核版本。"""
    api = json.loads((output / "api_sources.json").read_text())
    expected = file_entry(nn / "op_api/lib/libcust_opapi.so")
    assert set(api) == {"aclnnSelectTopKGetWorkspaceSize", "aclnnSelectTopK"}, api
    assert all(record == expected for record in api.values()), api
    log = (output / "device.log").read_text(errors="replace")
    loaded = set(re.findall(r"bin path: (\S+)", log))
    selected = set(
        re.findall(
            r"OpName:\[aclnnSelectTopK_[^\]]*\].*?Available bin for op \S+ is (\S+\.o)\.",
            log,
        )
    )
    actual_loaded = {Path(path).resolve() for path in loaded}
    assert selected, "没有采集到 aclnnSelectTopK 的 SelectBin 来源，不能判定来源通过"
    records = []
    for path in sorted(selected):
        actual = Path(path).resolve()
        assert actual in actual_loaded, ("所选二进制没有对应 BinLoad 记录", path)
        if "/select_top_k/" in path:
            assert actual.is_relative_to(math.resolve()), path
        else:
            assert "/built-in/" in str(actual) or actual.is_relative_to(
                math.resolve()
            ), path
        records.append(file_entry(actual))
    assert any("/select_top_k/" in item["path"] for item in records), records
    write_json(
        output / "kernel_sources.json",
        {
            "valid": True,
            "binaries": records,
            "method": "aclnnSelectTopK SelectBin 与实际 BinLoad 文件关联；不以 API hash 替代内核核验",
        },
    )


def main():
    """在独立环境中运行一次功能集合，保留失败、进程退出码和前后安装校验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--torch-site", type=Path, required=True, help="隔离安装的统一 Torch 插件目录"
    )
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--nn-vendor", type=Path, required=True)
    parser.add_argument("--math-vendor", type=Path, required=True)
    parser.add_argument("--opp-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-extensions",
        action="store_true",
        help="显式运行保留的非默认扩展功能集合",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    state = {
        "start": now(),
        "device": args.device,
        "purpose": "功能、位配对与来源；不是性能采样",
    }
    try:
        parts = snapshot(args.device, args.output / "device_before.json")
        assert all(part["exit_code"] == 0 for part in parts), parts
        assert re.search(r"Health Status\s*:\s*OK\b", parts[1]["output"]), parts[1]
        usage = re.search(r"Aicore Usage Rate\(%\)\s*:\s*(\d+)", parts[0]["output"])
        assert usage and int(usage[1]) < MAX_AICORE_EXCLUSIVE, parts[0]
        before = frozen_files(args.nn_vendor, args.math_vendor)
        write_json(args.output / "input_manifest.json", before)
        env = os.environ.copy()
        env.update(
            ASCEND_OPP_PATH=str(args.opp_path),
            ASCEND_CUSTOM_OPP_PATH=f"{args.nn_vendor}:{args.math_vendor}",
            LD_PRELOAD=str(args.math_vendor / "op_api/lib/libcust_opapi.so"),
            ASCEND_GLOBAL_LOG_LEVEL="0",
            ASCEND_SLOG_PRINT_TO_STDOUT="1",
            SELECT_TOP_K_TEST_DEVICE=str(args.device),
            SELECT_TOP_K_TEST_EVIDENCE=str(args.output),
            SELECT_TOP_K_INCLUDE_EXTENSIONS="1" if args.include_extensions else "0",
            PYTHONPATH=str(args.torch_site),
        )
        env.pop("ATK_CUSTOM_OPP_PATH", None)
        library_path = ":".join(
            p
            for p in env.get("LD_LIBRARY_PATH", "").split(":")
            if p and "/vendors/" not in p and "torch_select_topk" not in p
        )
        env["LD_LIBRARY_PATH"] = (
            f"{args.nn_vendor}/op_api/lib:{args.math_vendor}/op_api/lib:{library_path}"
        )
        write_json(
            args.output / "environment.json",
            {
                name: env[name]
                for name in (
                    "ASCEND_OPP_PATH",
                    "ASCEND_CUSTOM_OPP_PATH",
                    "LD_PRELOAD",
                    "LD_LIBRARY_PATH",
                    "PYTHONPATH",
                    "ASCEND_GLOBAL_LOG_LEVEL",
                    "ASCEND_SLOG_PRINT_TO_STDOUT",
                    "SELECT_TOP_K_TEST_DEVICE",
                    "SELECT_TOP_K_INCLUDE_EXTENSIONS",
                )
            },
        )
        command = [sys.executable, str(Path(__file__).with_name("device_entry.py"))]
        state.update(command=command)
        with (args.output / "device.log").open("w") as log:
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        state.update(
            exit_code=result.returncode, normal_shutdown=result.returncode == 0
        )
        snapshot(args.device, args.output / "device_after.json")
        state["frozen_files_unchanged"] = before == frozen_files(
            args.nn_vendor, args.math_vendor
        )
        assert state["frozen_files_unchanged"], "源码或安装发生变化"
        assert result.returncode == 0, (
            f"设备检查失败：{result.returncode}；参见 device.log"
        )
        audit_sources(args.output, args.nn_vendor, args.math_vendor)
        state["source_audit_passed"] = True
    except Exception as error:
        state["error"] = repr(error)
        raise
    finally:
        state["end"] = now()
        write_json(args.output / "process_result.json", state)
        print(json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
