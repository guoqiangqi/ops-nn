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
