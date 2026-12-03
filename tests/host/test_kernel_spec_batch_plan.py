# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise batch producer registration and completion through the real adapter."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


ADAPTER = Path(__file__).resolve().parents[2] / "scripts/util/kernel_spec_adapter.py"


def invoke(*args):
    return subprocess.run(
        [sys.executable, str(ADAPTER), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("names", [[], ["variant 0.json", "variant_1.json"]])
def test_result_list_matches_direct_registration(tmp_path, names):
    inventories = []
    for mode in ["direct", "batch"]:
        work = tmp_path / mode
        results = [work / "results/ascend910b/Sample" / name for name in names]
        work.mkdir()
        install = work / "install.cmake"
        install.write_text("stale installation entry", encoding="utf-8")
        for result in results:
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text('{"status":"completed"}', encoding="utf-8")
        if mode == "batch":
            listing = work / "result paths.txt"
            listing.write_text(
                "".join(f"{path}\n" for path in results), encoding="utf-8"
            )
            command = invoke("plan", "--result-list", listing)
        else:
            command = invoke("plan", *results)
        assert command.returncode == 0, command.stdout + command.stderr
        assert install.exists() == (not names)
        inventory = {path.name: path.read_bytes() for path in results}
        inventories.append(inventory)
        for path in results:
            assert json.loads(path.read_text())["status"] == "failed"
    assert inventories[0] == inventories[1]


def test_finish_rejects_unfinished_variant_from_batch(tmp_path):
    work = tmp_path / "kernel_spec"
    work.mkdir()
    results = [
        work / "results/ascend910b/Sample" / f"variant_{i}.json" for i in range(2)
    ]
    listing = tmp_path / "results.txt"
    listing.write_text("".join(f"{path}\n" for path in results), encoding="utf-8")
    command = invoke("plan", "--result-list", listing)
    assert command.returncode == 0, command.stdout + command.stderr
    source = tmp_path / "sample.cpp"
    source.write_text("// Sample source\n", encoding="utf-8")
    results[0].write_text(json.dumps({"status": "completed", "source": str(source)}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"tasks": [["Sample", "ascend910b"]]}))
    command = invoke("finish", config, work)
    assert command.returncode != 0
    assert "OPC tasks did not complete" in command.stderr
    receipt = work / "input/ascend910b/Sample/.producer-result.json"
    assert not receipt.exists()
    results[1].write_text(json.dumps({"status": "filtered", "source": ""}))
    command = invoke("finish", config, work)
    assert command.returncode == 0, command.stdout + command.stderr
    assert json.loads(receipt.read_text()) == {
        "status": "completed",
        "source": str(source),
        "reason": "",
    }


def test_missing_result_list_stops_registration(tmp_path):
    command = invoke("plan", "--result-list", tmp_path / "missing.txt")
    assert command.returncode != 0
    assert not list(tmp_path.rglob("*.json"))
