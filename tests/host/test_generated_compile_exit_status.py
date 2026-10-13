# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A missing real compiler must fail even if old artifact names exist."""

import os
import shutil
import shlex
import subprocess

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("remaining_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("keys", [set(), {1}])
def test_generated_wrapper_propagates_missing_compiler(tmp_path, monkeypatch, keys):
    helper = load_helper("ascendc_bin_param_build.py", monkeypatch)
    builder = helper.BinParamBuilder("Demo")
    builder.set_soc_version("ascend950")
    builder.set_out_path(str(tmp_path))
    builder.set_tiling_key(keys)
    builder.op_file = "demo"
    builder.op_intf = "demo"
    builder._write_build_cmd(str(tmp_path / "params.json"), "Demo_cached", 0)
    # Existence-only sentinels represent stale filenames. They are not compiled
    # NPU artifacts, and no fake asc_opc executable is installed or invoked.
    cache = tmp_path / "cached"
    cache.mkdir()
    (cache / "Demo_cached.json").write_text("{}")
    (cache / "Demo_cached.o").write_bytes(b"")
    env = dict(os.environ, PATH="/usr/bin:/bin")
    assert shutil.which("asc_opc", path=env["PATH"]) is None
    result = subprocess.run(
        ["/bin/bash", str(tmp_path / "Demo-demo-0.sh"), "source.cpp", str(cache)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert "asc_opc" in result.stderr and "not found" in result.stderr
    assert result.returncode != 0


@pytest.mark.parametrize(
    "keys, status, expected, tiling_message",
    [
        ({1}, 1, 0, True),
        ({1}, 2, 2, True),
        (set(), 1, 1, True),
        ({1}, 1, 1, False),
        ({1}, 0, 0, False),
    ],
)
def test_generated_stderr_capture_preserves_exit_status(
    tmp_path, monkeypatch, keys, status, expected, tiling_message
):
    helper = load_helper("ascendc_bin_param_build.py", monkeypatch)
    builder = helper.BinParamBuilder("Demo")
    builder.set_soc_version("ascend950")
    builder.set_out_path(str(tmp_path))
    builder.set_tiling_key(keys)
    builder.op_file = builder.op_intf = "demo"
    params = str(tmp_path / "params.json")
    builder._write_build_cmd(params, "Demo_cached", 0)
    script = (tmp_path / "Demo-demo-0.sh").read_text()
    capture = next(line for line in script.splitlines() if line.startswith("res=$("))
    soc = helper.const_var.conv_soc_ver(builder.soc) or builder.soc.capitalize()
    command = builder._compiler_command(params, soc)
    assert command in capture
    message = (
        "None of the given tiling keys are in the supported list"
        if tiling_message
        else "controlled stderr routing diagnostic"
    )
    producer = "printf '%s\\n' " + shlex.quote(message) + " >&2; exit " + str(status)
    # Probe the generated capture/check shell with an explicit stderr producer.
    # No asc_opc executable is installed/replaced and no compilation is claimed.
    probe = capture.replace(command, shlex.join(["/bin/bash", "-c", producer]), 1)
    probe += script.split(capture, 1)[1]
    for extension in (".json", ".o"):
        (tmp_path / ("Demo_cached" + extension)).write_bytes(b"")
    result = subprocess.run(
        ["/bin/bash", "-c", probe, "capture_probe", "source.cpp", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    assert message in result.stdout + result.stderr
    if expected:
        assert message in result.stderr
        assert "Generating Demo_cached Done" not in result.stdout
