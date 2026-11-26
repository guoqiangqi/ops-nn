# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regressions for the local MD bilingual pair gate (scripts/ci/check_md_*)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import check_md_files  # noqa: E402
import check_md_bilingual  # noqa: E402


WHITELIST = """
common:
  - .opencode

ops-nn:
  'master':
    - docs
    - '*aclnn*.md'
"""


def write_pair(workspace, relative, content="doc"):
    path = workspace / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def write_pr_file(directory, names):
    pr_file = directory / "pr_filelist.txt"
    pr_file.write_text("\n".join(names) + "\n", encoding="utf-8")
    return pr_file


def test_pair_path_rules():
    assert check_md_files._get_pair_path(Path("docs/zh/api/a.md")) == Path(
        "docs/en/api/a.md"
    )
    assert check_md_files._get_pair_path(Path("docs/en/api/a.md")) == Path(
        "docs/zh/api/a.md"
    )
    assert check_md_files._get_pair_path(Path("README.md")) == Path("README_en.md")
    assert check_md_files._get_pair_path(Path("README_en.md")) == Path("README.md")


def test_read_pr_file(tmp_path):
    list_file = tmp_path / "pr_filelist.txt"
    list_file.write_text(
        "A\tadded.md\n"
        "D\tdeleted.md\n"
        "M\tchanged.md\n"
        "R100\trenamed_old.md\trenamed_new.md\n"
        "R100\trenamed_old.txt\trenamed_new.txt\n",
        encoding="utf-8",
    )
    md_list = check_md_files.read_pr_file(str(list_file))
    assert md_list == ["added.md", "changed.md", "renamed_new.md"]


def test_read_yaml_merges_common_and_repo_branch(tmp_path):
    yaml_file = tmp_path / "repo_md_files.yaml"
    yaml_file.write_text(WHITELIST, encoding="utf-8")
    paths = check_md_files.read_yaml(str(yaml_file), "ops-nn", "master")
    assert paths == [".opencode", "docs", "*aclnn*.md"]
    fallback = check_md_files.read_yaml(str(yaml_file), "ops-nn", "9.1.0")
    assert fallback == [".opencode"]


def test_whitelist_skips_check(tmp_path):
    yaml_file = tmp_path / "repo_md_files.yaml"
    yaml_file.write_text(WHITELIST, encoding="utf-8")
    write_pair(tmp_path, "docs/guide.md")
    pr_file = write_pr_file(tmp_path, ["M\tdocs/guide.md"])
    assert (
        check_md_files.main(
            "ops-nn", "master", str(yaml_file), str(pr_file), str(tmp_path)
        )
        == 0
    )


def test_missing_pair_blocks_check(tmp_path):
    yaml_file = tmp_path / "repo_md_files.yaml"
    yaml_file.write_text("common: []\n", encoding="utf-8")
    write_pair(tmp_path, "guide.md")
    pr_file = write_pr_file(tmp_path, ["M\tguide.md"])
    assert (
        check_md_files.main(
            "ops-nn", "master", str(yaml_file), str(pr_file), str(tmp_path)
        )
        == 1
    )


def test_pair_modified_together_passes(tmp_path):
    yaml_file = tmp_path / "repo_md_files.yaml"
    yaml_file.write_text("common: []\n", encoding="utf-8")
    write_pair(tmp_path, "guide.md")
    write_pair(tmp_path, "guide_en.md")
    pr_file = write_pr_file(tmp_path, ["M\tguide.md", "M\tguide_en.md"])
    assert (
        check_md_files.main(
            "ops-nn", "master", str(yaml_file), str(pr_file), str(tmp_path)
        )
        == 0
    )


def test_pair_exists_but_not_modified_blocks(tmp_path):
    yaml_file = tmp_path / "repo_md_files.yaml"
    yaml_file.write_text("common: []\n", encoding="utf-8")
    write_pair(tmp_path, "guide.md")
    write_pair(tmp_path, "guide_en.md")
    pr_file = write_pr_file(tmp_path, ["M\tguide.md"])
    assert (
        check_md_files.main(
            "ops-nn", "master", str(yaml_file), str(pr_file), str(tmp_path)
        )
        == 1
    )


def test_looks_like_yaml_rejects_html_pages():
    assert check_md_bilingual.looks_like_yaml(b"common:\n  - docs\n")
    assert check_md_bilingual.looks_like_yaml(b"\xef\xbb\xbfcommon:\n")
    assert not check_md_bilingual.looks_like_yaml(b"<!DOCTYPE html><html></html>")
    assert not check_md_bilingual.looks_like_yaml(b"")


def test_current_branch(tmp_path, monkeypatch):
    # master 判定：仅 master 分支执行检查，其他任何分支一律跳过
    monkeypatch.setattr(
        check_md_bilingual,
        "git_output",
        lambda root, *cmd: "master\n" if "rev-parse" in cmd else None,
    )
    assert check_md_bilingual.current_branch(tmp_path) == "master"

    monkeypatch.setattr(
        check_md_bilingual,
        "git_output",
        lambda root, *cmd: "fix/compile-trigger-regex\n"
        if "rev-parse" in cmd
        else None,
    )
    assert check_md_bilingual.current_branch(tmp_path) == "fix/compile-trigger-regex"

    # git 不可用时返回空串（视为非 master，跳过检查）
    monkeypatch.setattr(check_md_bilingual, "git_output", lambda root, *cmd: None)
    assert check_md_bilingual.current_branch(tmp_path) == ""


def test_build_filelist_from_args(tmp_path, monkeypatch):
    workspace = tmp_path / "repo"
    write_pair(workspace, "docs/zh/api/a.md")
    write_pair(workspace, "README.md")
    write_pair(workspace, "src/kernel.cpp")
    monkeypatch.chdir(workspace)
    args = [
        str(workspace / "docs/zh/api/a.md"),
        "README.md",
        "src/kernel.cpp",
        "not_staged.md",
    ]
    lines = check_md_bilingual.build_filelist(args, workspace.resolve())
    assert lines == ["M\tdocs/zh/api/a.md", "M\tREADME.md"]


def test_build_filelist_from_staged_diff(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    diff = "A\tdocs/new.md\nD\tdocs/old.md\nM\tREADME.md\nR100\ta.md\tb.md\nM\tsrc/main.cpp\n"
    original = check_md_bilingual.git_output
    check_md_bilingual.git_output = lambda root, *cmd: diff if "diff" in cmd else None
    try:
        lines = check_md_bilingual.build_filelist([], workspace)
    finally:
        check_md_bilingual.git_output = original
    assert lines == ["A\tdocs/new.md", "M\tREADME.md", "R100\ta.md\tb.md"]


def test_derive_repo_name_without_git_falls_back_to_directory(tmp_path):
    workspace = tmp_path / "ops-nn"
    workspace.mkdir()
    original = check_md_bilingual.git_output
    check_md_bilingual.git_output = lambda root, *cmd: None
    try:
        assert check_md_bilingual.derive_repo_name(workspace) == "ops-nn"
    finally:
        check_md_bilingual.git_output = original
