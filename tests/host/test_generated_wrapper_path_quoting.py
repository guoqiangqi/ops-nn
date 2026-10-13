# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Inspect actual Bash argv expansion without invoking any compiler."""

import re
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


def test_generated_wrapper_keeps_path_arguments_together(tmp_path, monkeypatch):
    helper = load_helper("ascendc_bin_param_build.py", monkeypatch)
    directory = tmp_path / "build with spaces"
    directory.mkdir()
    params = directory / "parameter's.json"
    builder = helper.BinParamBuilder("Demo")
    builder.set_soc_version("ascend950")
    builder.set_out_path(str(directory))
    builder.op_file = "demo"
    builder.op_intf = "demo"
    builder._write_build_cmd(str(params), "Demo_cache", 0)
    script = (directory / "Demo-demo-0.sh").read_text()
    match = re.search(r"res=\$\(asc_opc (.*?)\)\n", script, re.S)
    assert match is not None
    # Evaluate the unchanged generated argument expression via Bash's builtin
    # set/printf; no replacement compiler or hardware backend is involved.
    expression = "set -- " + match.group(1) + '\nprintf "%s\\0" "$@"\n'
    src = str(directory / "operator source.cpp")
    output = str(directory / "output directory")
    result = subprocess.run(
        ["/bin/bash", "-c", expression, "argument_probe", src, output],
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    arguments = result.stdout.decode().rstrip("\0").split("\0")
    assert src in arguments
    assert "--input_param=" + str(params) in arguments
    assert "--output=" + output in arguments


@pytest.mark.parametrize("missing", [".json", ".o", None])
def test_generated_artifact_checks_identify_exact_missing_path(
    tmp_path, monkeypatch, missing
):
    helper = load_helper("ascendc_bin_param_build.py", monkeypatch)
    output = tmp_path / "output's [literal*] directory"
    output.mkdir()
    binary = "Demo's [literal*]"
    builder = helper.BinParamBuilder("Demo")
    for extension in (".json", ".o"):
        if extension != missing:
            (output / (binary + extension)).write_bytes(b"")
    # Execute only the real generated post-compiler check with a success status.
    # These are existence sentinels, not compiled artifacts or a compiler stub.
    script = 'res=""\ntrue\n' + "\n".join(builder._result_checks(binary))
    result = subprocess.run(
        ["/bin/bash", "-c", script, "artifact_checks", "source.cpp", str(output)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if missing is None:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "missing output artifact" not in result.stdout + result.stderr
    else:
        assert result.returncode == 1
        assert str(output / (binary + missing)) in result.stderr
