# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Internal conflicts fail; installed-package differences preserve repository priority."""

import csv
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("OPCINFO_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
BASH = shutil.which("bash")
SOURCE_ORDERS = list(itertools.permutations(range(3)))


@pytest.mark.parametrize(
    "second_file,expected_rc", [("different_kernel", 1), ("demo_kernel", 0)]
)
def test_conflicting_same_operator_metadata_is_rejected(
    tmp_path, second_file, expected_rc
):
    script = ROOT / "scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py"
    files = [tmp_path / "first.json", tmp_path / "second.json"]
    for path, kernel in zip(files, ["demo_kernel", second_file]):
        path.write_text(
            json.dumps(
                {
                    "Demo": {
                        "dynamicShapeSupport": {"flag": "true"},
                        "opFile": {"value": kernel},
                        "opInterface": {"value": "demo"},
                    }
                }
            )
        )
    output = tmp_path / "index.csv"
    if expected_rc:
        output.write_text("stale index content" * 100)
    result = subprocess.run(
        [sys.executable, str(script), *(str(p) for p in files), str(output)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode != 0) == (expected_rc != 0)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["file_name"] == "dynamic/demo_kernel.py"
    if expected_rc:
        assert "Conflicting opcinfo for Demo" in result.stderr


def copy_native_chain(tmp_path):
    fixture_root = tmp_path / "repository"
    scripts = fixture_root / "scripts/kernel/binary_script"
    shutil.copytree(ROOT / "scripts/kernel/binary_script", scripts)
    return fixture_root, scripts


@pytest.mark.parametrize(
    "external_kernel,expected_rc", [("other_kernel", 0), ("demo_kernel", 0)]
)
@pytest.mark.skipif(BASH is None, reason="bash is required for the native wrapper")
def test_native_generation_wrapper_preserves_repository_priority(
    tmp_path, external_kernel, expected_rc
):
    fixture_root, scripts = copy_native_chain(tmp_path)
    config = fixture_root / "build/tbe/config"
    config.mkdir(parents=True)
    (config / "aic-ascend950-ops-info.ini").write_text(
        "[Demo]\ndynamicShapeSupport.flag=true\nopFile.value=demo_kernel\nopInterface.value=demo\n"
    )
    opp = fixture_root / "opp"
    external = (
        opp
        / "built-in/op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json"
    )
    external.parent.mkdir(parents=True)
    external.write_text(
        json.dumps(
            {
                "Demo": {
                    "dynamicShapeSupport": {"flag": "true"},
                    "opFile": {"value": external_kernel},
                    "opInterface": {"value": "demo"},
                }
            }
        )
    )
    output = fixture_root / "build/tbe/temp/_ascend950_tmp.csv"
    output.parent.mkdir(parents=True)
    if expected_rc:
        output.write_text("stale mapping" * 100)
    environment = os.environ.copy()
    environment.update(HI_PYTHON=sys.executable, ASCEND_OPP_PATH=str(opp))
    result = subprocess.run(
        [BASH, str(scripts / "build_binary_gen_opc_info.sh"), "Ascend950"],
        cwd=scripts,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == expected_rc, result.stdout + result.stderr
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["file_name"] == "dynamic/demo_kernel.py"
    if external_kernel != "demo_kernel":
        assert "WARNING" in result.stderr
        assert "ASCEND_OPP_PATH" in result.stderr
    assert "[INFO] end to gen opcinfo" in result.stdout


@pytest.mark.skipif(BASH is None, reason="bash is required for the native wrapper")
def test_native_task_wrapper_keeps_missing_metadata_exit_status(tmp_path):
    fixture_root, scripts = copy_native_chain(tmp_path)
    result = subprocess.run(
        [
            BASH,
            str(scripts / "build_binary_opc.sh"),
            "Demo",
            "Ascend950",
            str(fixture_root / "output"),
            "Release",
            "false",
            "false",
            "false",
            "bisheng_flags=",
            "kernel_template_input=",
        ],
        cwd=scripts,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "do not get the opc info" in result.stdout


@pytest.mark.parametrize("external_first", [False, True])
def test_explicit_external_fallback_is_order_independent(tmp_path, external_first):
    repository = tmp_path / "repository.json"
    external = tmp_path / "installed.json"
    for path, kernel in ((repository, "repo_kernel"), (external, "older_kernel")):
        path.write_text(
            json.dumps(
                {
                    "Demo": {
                        "dynamicShapeSupport": {"flag": "true"},
                        "opFile": {"value": kernel},
                        "opInterface": {"value": "demo"},
                    }
                }
            )
        )
    inputs = (
        ["--external-json", str(external), str(repository)]
        if external_first
        else [str(repository), "--external-json", str(external)]
    )
    output = tmp_path / "index.csv"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py"),
            *inputs,
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["file_name"] == "dynamic/repo_kernel.py"
    assert "WARNING" in result.stderr
    assert str(repository) in result.stderr
    assert str(external) in result.stderr


def write_metadata_input(path, operator, kernel, interface):
    path.write_text(
        json.dumps(
            {
                operator: {
                    "dynamicShapeSupport": {"flag": "true"},
                    "opFile": {"value": kernel},
                    "opInterface": {"value": interface},
                }
            }
        )
    )


def run_metadata_sources(paths, external_paths, output):
    arguments = []
    for path in paths:
        if path in external_paths:
            arguments.append("--external-json")
        arguments.append(str(path))
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py"),
            *arguments,
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("order", SOURCE_ORDERS)
@pytest.mark.parametrize("source_class", ["repository", "external"])
@pytest.mark.parametrize("field", ["opFile", "opInterface"])
def test_three_source_internal_conflicts_ignore_input_order(
    tmp_path, order, source_class, field
):
    files = [tmp_path / name for name in ("first.json", "second.json", "third.json")]
    pair = (0, 1) if source_class == "repository" else (1, 2)
    external_paths = {files[2]} if source_class == "repository" else set(files[1:])
    for index, path in enumerate(files):
        kernel, interface = "repo_kernel", "repo_func"
        if index in pair:
            value = "a" if index == pair[0] else "b"
            if field == "opFile":
                kernel = value + "_kernel"
            else:
                interface = value + "_func"
        write_metadata_input(path, "Demo", kernel, interface)
    output = tmp_path / "index.csv"
    result = run_metadata_sources(
        [files[index] for index in order], external_paths, output
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "Conflicting opcinfo for Demo" in result.stderr
    for index in pair:
        assert str(files[index]) in result.stderr
    suffix = "_kernel" if field == "opFile" else "_func"
    for prefix in ("a", "b"):
        assert prefix + suffix in result.stderr
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["op_type"] == "Demo"


@pytest.mark.parametrize("order", SOURCE_ORDERS)
@pytest.mark.parametrize("case", ["repository_priority", "identical", "disjoint"])
def test_three_consistent_sources_keep_priority_and_fallback(tmp_path, order, case):
    files = [
        tmp_path / name for name in ("repo.json", "external_a.json", "external_b.json")
    ]
    expected = {}
    for index, path in enumerate(files):
        operator = (
            ("RepoOnly", "InstalledA", "InstalledB")[index]
            if case == "disjoint"
            else "Demo"
        )
        kernel = (
            "installed_kernel"
            if case == "repository_priority" and index
            else "repo_kernel"
        )
        interface = (
            "installed_func" if case == "repository_priority" and index else "repo_func"
        )
        write_metadata_input(path, operator, kernel, interface)
        if index == 0 or case == "disjoint":
            expected[operator] = {
                "op_type": operator,
                "file_name": "dynamic/" + kernel + ".py",
                "file_func": interface,
            }
    output = tmp_path / "index.csv"
    result = run_metadata_sources(
        [files[index] for index in order], set(files[1:]), output
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with output.open(newline="") as stream:
        actual = {row["op_type"]: row for row in csv.DictReader(stream)}
    assert actual == expected
    if case == "repository_priority":
        assert "WARNING" in result.stderr
        assert "ASCEND_OPP_PATH" in result.stderr
    else:
        assert "WARNING" not in result.stderr


def prepare_installed_wrapper_metadata(tmp_path, opp_name):
    fixture_root, scripts = copy_native_chain(tmp_path)
    config = fixture_root / "build/tbe/config"
    config.mkdir(parents=True)
    (config / "aic-ascend950-ops-info.ini").write_text(
        "[Demo]\ndynamicShapeSupport.flag=true\nopFile.value=repo_kernel\nopInterface.value=demo\n"
    )
    opp = fixture_root / opp_name
    relative = (
        "built-in/op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json"
    )
    external = opp / relative
    external.parent.mkdir(parents=True)
    metadata = {}
    for operator, kernel, interface in [
        ("Demo", "installed_kernel", "installed_demo"),
        ("InstalledOnly", "package_only", "installed_only"),
    ]:
        metadata[operator] = {
            "dynamicShapeSupport": {"flag": "true"},
            "opFile": {"value": kernel},
            "opInterface": {"value": interface},
        }
    external.write_text(json.dumps(metadata))
    if opp_name == "opp[12]":
        for name in ["opp1", "opp2"]:
            decoy = fixture_root / name / relative
            decoy.parent.mkdir(parents=True)
            decoy.write_text(json.dumps(metadata))
    (fixture_root / "build/tbe/temp").mkdir(parents=True)
    return fixture_root, scripts, opp, external


@pytest.mark.parametrize("opp_name", ["opp", "opp with spaces", "opp[12]"])
@pytest.mark.skipif(BASH is None, reason="bash is required for the native wrapper")
def test_native_soc_wrapper_preserves_installed_ops_in_special_paths(
    tmp_path, opp_name
):
    fixture_root, scripts, opp, external = prepare_installed_wrapper_metadata(
        tmp_path, opp_name
    )
    output = fixture_root / "index.csv"
    environment = dict(os.environ, HI_PYTHON=sys.executable, ASCEND_OPP_PATH=str(opp))
    result = subprocess.run(
        [
            BASH,
            str(scripts / "gen_opcinfo_for_socversion.sh"),
            "Ascend950",
            str(output),
        ],
        cwd=scripts,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with output.open(newline="") as stream:
        rows = {row["op_type"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"Demo", "InstalledOnly"}, (
        result.returncode,
        result.stderr,
        rows,
    )
    assert rows["Demo"]["file_name"] == "dynamic/repo_kernel.py"
    assert rows["Demo"]["file_func"] == "demo"
    assert rows["InstalledOnly"]["file_name"] == "dynamic/package_only.py"
    assert rows["InstalledOnly"]["file_func"] == "installed_only"
    assert "WARNING" in result.stderr
    assert str(external) in result.stderr
