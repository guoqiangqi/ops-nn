# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Round-trip the actual option producer and actual consumer with spaced keys."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "kind,count", [("required", 2), ("dynamic", 2), ("optional", 1)]
)
def test_record_shapes_dedup_and_quoted_wrapper_syntax(
    tmp_path, monkeypatch, kind, count
):
    source = (
        Path(__file__).resolve().parents[2] / "scripts/util/ascendc_bin_param_build.py"
    )
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location(
        "actual_bin_parameter_builder", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    builder = module.BinParamBuilder("RecordOp")
    builder.input_name, builder.output_name = ["x_desc"], ["y_desc"]
    builder.input_dtype = builder.output_dtype = ["float16,float,float16"]
    builder.input_fmt = builder.output_fmt = ["ND,ND,ND"]
    builder.input_type = builder.output_type = [kind]
    builder.attr_list = []
    builder.op_file, builder.op_intf = "record_op", "record_op"
    output = tmp_path / "quoted output's directory"
    output.mkdir()
    builder.set_out_path(str(output))
    builder.set_soc_version("ascend910b")
    builder.gen_input_json()
    records = sorted(output.glob("*_param.json"))
    assert len(records) == count
    observed = set()
    for path in records:
        record = json.loads(path.read_text())
        assert record["op_type"] == "RecordOp"
        node = record["op_list"][0]
        assert path.name == node["bin_filename"] + "_param.json"
        for key, name in [("inputs", "x"), ("outputs", "y")]:
            parameter = node[key][0]
            if kind == "dynamic":
                assert isinstance(parameter, list) and len(parameter) == 1
                parameter = parameter[0]
            assert parameter["name"] == name and parameter["index"] == 0
            assert parameter["paramType"] == kind and parameter["shape"] == [-2]
            assert (
                parameter["format"] == "ND"
                and parameter["format_match_mode"] == "FormatAgnostic"
            )
            observed.add(parameter["dtype"])
    assert observed == ({"float16"} if kind == "optional" else {"float16", "float"})
    wrappers = sorted(output.glob("*.sh"))
    assert len(wrappers) == count
    for path in wrappers:
        checked = subprocess.run(
            ["bash", "-n", str(path)], capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize(
    "text,expected",
    [
        ("prefix 1-3 suffix", {1, 2, 3}),
        ("1-3 5-7", {1, 2, 3}),
        ("\t4 ; 7-8", {4, 7, 8}),
        ("3-1;4", {4}),
    ],
)
def test_existing_range_selection_behavior_is_preserved(monkeypatch, text, expected):
    source = (
        Path(__file__).resolve().parents[2] / "scripts/util/ascendc_bin_param_build.py"
    )
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("actual_bin_parameter_ranges", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.get_tiling_keys(text) == expected
