# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Round-trip the actual option producer and actual consumer with spaced keys."""

import importlib.util
import subprocess
import sys
from pathlib import Path


def script_path():
    return (
        Path(__file__).resolve().parents[2] / "scripts/util/ascendc_bin_param_build.py"
    )


def test_cli_help_identifies_required_positions():
    run = subprocess.run(
        [sys.executable, str(script_path()), "--help"], capture_output=True, text=True
    )
    assert run.returncode == 0
    assert all(name in run.stdout for name in ("config_file", "output_dir", "soc"))


def test_cli_rejects_an_extra_positional_argument(tmp_path):
    run = subprocess.run(
        [
            sys.executable,
            str(script_path()),
            str(tmp_path / "missing.ini"),
            str(tmp_path),
            "ascend910b",
            "unexpected-extra-argument",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2
    assert "unrecognized arguments" in run.stderr


def test_existing_valid_command_and_namespace_remain_compatible(tmp_path, monkeypatch):
    source = script_path()
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("actual_bin_parameter_cli", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = [str(source), str(tmp_path / "missing.ini"), str(tmp_path), "ascend910b"]
    parsed = module.parse_args(
        values + ["--ops", "Demo", "--opc-config-file", "flags.ini"]
    )
    assert parsed.argv == values
    assert parsed.ops == "Demo" and parsed.opc_config_file == "flags.ini"
    run = subprocess.run([sys.executable, *values], capture_output=True, text=True)
    assert run.returncode == 0 and "skip generating compile commands" in run.stdout
