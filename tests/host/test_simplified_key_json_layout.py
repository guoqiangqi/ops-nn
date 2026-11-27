# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Insertion must depend on parsed JSON structure, not indentation."""

import json
import subprocess
import sys

import pytest

import importlib.util
from pathlib import Path


def load_helper(filename, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/util" / filename
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("key_tiling_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("indent", [None, 2, 4])
def test_simplified_key_insertion_accepts_valid_json_layouts(
    tmp_path, monkeypatch, indent
):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    metadata = {
        "binFileName": "Demo_0123",
        "supportInfo": {
            "inputs": [{"dtype": "float16", "format": "ND"}],
            "staticKey": "original-key",
        },
        "unchanged": [1, 2],
        "description": "中文元数据/路径",
    }
    path = tmp_path / "compiled.json"
    path.write_text(json.dumps(metadata, indent=indent))
    helper.insert_simplified_keys(str(path))
    assert "中文元数据/路径" in path.read_text()
    changed = json.loads(path.read_text())
    assert changed["supportInfo"]["simplifiedKey"] == "Demo/d=0,p=0,o=0/1,2/"
    changed["supportInfo"].pop("simplifiedKey")
    assert changed == metadata


def test_existing_key_is_preserved_on_repeated_invocation(tmp_path, monkeypatch):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    path.write_text(
        json.dumps(
            {"binFileName": "Demo_0123", "supportInfo": {"simplifiedKey": "already"}}
        )
    )
    before = path.read_bytes()
    helper.insert_simplified_keys(str(path))
    assert path.read_bytes() == before


def test_real_cli_preserves_readable_non_ascii_metadata(tmp_path):
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "compiled.json"
    data = {
        "binFileName": "Demo_0123",
        "description": "中文路径/输入",
        "supportInfo": {"inputs": [{"dtype": "float16", "format": "ND"}]},
    }
    path.write_text(json.dumps(data, ensure_ascii=False))
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/util/insert_simplified_keys.py"),
            "-p",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    text = path.read_text()
    assert "中文路径/输入" in text
    assert text.splitlines()[1].startswith('  "binFileName"')
    written = json.loads(text)
    assert written["supportInfo"].pop("simplifiedKey") == "Demo/d=0,p=0,o=0/1,2/"
    assert written == data


def _number_metadata(number):
    return (
        '{"binFileName":"Demo_0123","supportInfo":{"inputs":'
        '[{"dtype":"float16","format":"ND"}],"shape":[' + number + "]},"
        '"weights":{"nested":['
        + number
        + ']},"literal":'
        + json.dumps('中文路径 1e400 "quoted" \\ slash\nnewline', ensure_ascii=False)
        + ',"value":'
        + number
        + "}"
    )


def _reject_non_json_number(value):
    raise ValueError(value)


@pytest.mark.parametrize(
    "number",
    [
        "0.12345678901234567890123456789",
        "1e400",
        "-1e400",
        "1e-4000",
        "-0",
        "-0.000",
        "9007199254740993",
        "1E+00400",
        "1" + "0" * 5000,
        "0",
    ],
)
def test_unrelated_json_numbers_preserve_value_and_spelling(
    tmp_path, monkeypatch, number
):
    from decimal import Decimal

    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    original = _number_metadata(number)
    path.write_text(original, encoding="utf-8")
    helper.insert_simplified_keys(str(path))
    tokens = []

    def read_number(value):
        tokens.append(value)
        return Decimal(value)

    changed = json.loads(
        path.read_text(encoding="utf-8"),
        parse_int=read_number,
        parse_float=read_number,
        parse_constant=_reject_non_json_number,
    )
    assert tokens == [number, number, number]
    assert changed["supportInfo"].pop("simplifiedKey") == "Demo/d=0,p=0,o=0/1,2/"
    assert changed == json.loads(original, parse_int=Decimal, parse_float=Decimal)
    before_repeat = path.read_bytes()
    helper.insert_simplified_keys(str(path))
    assert path.read_bytes() == before_repeat


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity"])
def test_non_json_numbers_reject_without_overwriting_metadata(
    tmp_path, monkeypatch, number
):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    path.write_text(_number_metadata(number), encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(ValueError):
        helper.insert_simplified_keys(str(path))
    assert path.read_bytes() == original


@pytest.mark.parametrize("number", ["1e", "01", "1.", "+1"])
def test_malformed_numbers_keep_original_metadata(tmp_path, monkeypatch, number):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    path.write_text(_number_metadata(number), encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(ValueError):
        helper.insert_simplified_keys(str(path))
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "number",
    ["0", "-0", "0.0", "-0.0", "0e400", "-0E-400", "1e-4000", "1e-5000", "-1e-5000"],
)
def test_key_derivation_keeps_numeric_zero_truth_values(tmp_path, monkeypatch, number):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    path.write_text(
        '{"binFileName":"Demo_0123","supportInfo":{"inputs":' + number + "}}",
        encoding="utf-8",
    )
    helper.insert_simplified_keys(str(path))
    assert (
        json.loads(path.read_text())["supportInfo"]["simplifiedKey"]
        == "Demo/d=0,p=0,o=0//"
    )


def test_real_cli_preserves_high_precision_and_large_exponent(tmp_path):
    from decimal import Decimal

    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "compiled.json"
    original = (
        '{"binFileName":"Demo_0123","supportInfo":{},'
        '"number":0.12345678901234567890123456789,"large":1e400}'
    )
    path.write_text(original, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/util/insert_simplified_keys.py"),
            "-p",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    changed = json.loads(
        path.read_text(),
        parse_int=Decimal,
        parse_float=Decimal,
        parse_constant=_reject_non_json_number,
    )
    assert changed["supportInfo"].pop("simplifiedKey") == "Demo/d=0,p=0,o=0//"
    assert changed == json.loads(original, parse_int=Decimal, parse_float=Decimal)


@pytest.mark.parametrize("number", ["1", "-1", "1e400", "0.5", "1e-323"])
def test_invalid_numeric_input_collection_keeps_type_error(
    tmp_path, monkeypatch, number
):
    helper = load_helper("insert_simplified_keys.py", monkeypatch)
    path = tmp_path / "compiled.json"
    path.write_text(
        '{"binFileName":"Demo_0123","supportInfo":{"inputs":' + number + "}}",
        encoding="utf-8",
    )
    original = path.read_bytes()
    with pytest.raises(TypeError):
        helper.insert_simplified_keys(str(path))
    assert path.read_bytes() == original
