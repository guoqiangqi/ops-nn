#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ============================================================================
# pre-commit 本地 MD 双语配对门禁（对齐 CI check-pr 门禁的 "md 双语检查"）
#
# 检测规则与 cann/.gitcode 仓 actions/check-pr/dist/check_md_files.py 完全一致：
#   变更的 .md 必须同步修改对应的中/英文版本（zh/ <-> en/ 目录或 xxx.md <-> xxx_en.md），
#   且配对文件需已存在于仓库中；命中白名单路径的文件不检查。
#
# 白名单 repo_md_files.yaml 每次运行在线拉取（与 CI 保持同步，无需本地维护）：
#   页面地址 https://gitcode.com/cann/.gitcode/blob/master/actions/check-pr/dist/repo_md_files.yaml
#   实际下载 https://raw.gitcode.com/cann/.gitcode/raw/master/actions/check-pr/dist/repo_md_files.yaml
#
# 生效分支（对齐 CI 规则 "ops-nn 仅在 master 分支生效"）：
#   仅当前分支为 master 时检查，其他任何分支一律跳过
#
# 环境变量：
#   MD_CHECK_YAML           指定本地白名单文件，跳过在线下载（离线/调试用）
#   MD_CHECK_REPO_NAME      白名单仓名键，默认从 git remote 推导（本仓为 ops-nn）
#
# 旁路方式：git commit --no-verify 或 SKIP=md-bilingual-check git commit
# ============================================================================

"""pre-commit wrapper: download the online whitelist and run the bilingual md pair check."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import check_md_files  # noqa: E402  本仓 vendored 副本，逻辑对齐 CI dist 版本

RAW_URLS = [
    "https://raw.gitcode.com/cann/.gitcode/raw/master/actions/check-pr/dist/repo_md_files.yaml",
]
BLOB_PAGE_URL = "https://gitcode.com/cann/.gitcode/blob/master/actions/check-pr/dist/repo_md_files.yaml"
DOWNLOAD_TIMEOUT = 20


def log_info(message):
    print("[MD-check] {}".format(message), flush=True)


def log_warn(message):
    print("[MD-check][WARN] {}".format(message), file=sys.stderr, flush=True)


def git_output(repo_root, *args):
    """在 repo_root 内执行 git 命令并返回 stdout，失败返回 None。"""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def find_repo_root():
    """仓库根目录：git rev-parse 优先，失败时按脚本位置回退（scripts/ci 的上两级）。"""
    root = git_output(SCRIPT_DIR, "rev-parse", "--show-toplevel")
    if root and root.strip():
        return Path(root.strip()).resolve()
    return SCRIPT_DIR.parent.parent


def derive_repo_name(repo_root):
    """白名单仓名键：环境变量 > remote URL 末段 > 仓库目录名。"""
    env_name = os.environ.get("MD_CHECK_REPO_NAME", "").strip()
    if env_name:
        return env_name
    remotes = git_output(repo_root, "remote")
    candidates = [line.strip() for line in (remotes or "").splitlines() if line.strip()]
    ordered = [remote for remote in ("upstream", "origin") if remote in candidates]
    ordered += [remote for remote in candidates if remote not in ordered]
    for remote in ordered:
        url = git_output(repo_root, "remote", "get-url", remote)
        if not url:
            continue
        name = url.strip().rstrip("/").replace("\\", "/").split("/")[-1]
        if name.endswith(".git"):
            name = name[: -len(".git")]
        if name:
            return name
    return repo_root.name


def looks_like_yaml(content):
    """校验下载内容是 YAML 而非网关返回的 HTML 错误页。"""
    if not content:
        return False
    head = content.lstrip()[:200].lower()
    return not head.startswith((b"<!doctype", b"<html", b"<head", b"<?xml"))


def download_whitelist(dest):
    """在线拉取白名单 YAML 并写入 dest；全部地址失败返回 False。"""
    import urllib.request

    for url in RAW_URLS:
        try:
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:
                content = response.read()
        except Exception as exc:  # noqa: BLE001
            log_warn("下载白名单失败 {}: {}".format(url, exc))
            continue
        if not looks_like_yaml(content):
            log_warn("白名单响应非 YAML 内容: {}".format(url))
            continue
        dest.write_bytes(content)
        log_info("白名单已在线拉取: {}".format(url))
        return True
    return False


def normalize_relpath(path_str, repo_root):
    """任意入参路径转为仓库根相对 posix 路径；不在仓库内返回 None。"""
    path = Path(path_str)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        rel = path.resolve().relative_to(repo_root)
    except ValueError:
        return None
    return rel.as_posix()


def build_filelist(args, repo_root):
    """构造 git diff --name-status 格式的 .md 变更清单（与 CI pr_filelist_mod.txt 同构）。

    有入参（pre-commit 传入文件名）时逐个归一化，统一记为 M 状态
    （A/M/U/C 在检测逻辑中等价，删除文件因不存在自动被过滤）；
    无入参（手动运行）时回退为暂存区 diff。
    """
    lines = []
    if args:
        for arg in args:
            rel = normalize_relpath(arg, repo_root)
            if rel is None or not rel.endswith(".md"):
                continue
            if not (repo_root / rel).is_file():
                continue
            lines.append("M\t{}".format(rel))
        return lines

    diff = git_output(repo_root, "diff", "--cached", "--name-status")
    for raw_line in (diff or "").splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("D"):
            continue
        if status.startswith("R"):
            if len(parts) >= 3 and parts[2].endswith(".md"):
                lines.append(line)
        elif len(parts) >= 2 and parts[1].endswith(".md"):
            lines.append(line)
    return lines


def current_branch(repo_root):
    """当前分支名（git 不可用时返回空串，视为非 master 跳过检查）。"""
    return (git_output(repo_root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()


def main(argv):
    repo_root = find_repo_root()

    # CI 规则：双语门禁仅 master 分支生效，其他任何分支一律跳过
    branch = current_branch(repo_root)
    if branch != "master":
        log_info(
            "当前分支为 {}，双语门禁仅 master 生效，跳过检查".format(
                branch or "unknown"
            )
        )
        return 0

    repo_name = derive_repo_name(repo_root)

    lines = build_filelist(argv, repo_root)
    if not lines:
        log_info("未发现 .md 变更，跳过双语配对检查")
        return 0

    log_info("repo={} branch={} md_files={}".format(repo_name, branch, len(lines)))

    tmp_dirs = []
    yaml_path = None
    local_yaml = os.environ.get("MD_CHECK_YAML", "").strip()
    if local_yaml:
        if Path(local_yaml).is_file():
            yaml_path = Path(local_yaml)
            log_info("使用本地白名单: {}".format(yaml_path))
        else:
            log_warn(
                "MD_CHECK_YAML 指定的文件不存在: {}，改为在线下载".format(local_yaml)
            )
    if yaml_path is None:
        download_dir = Path(tempfile.mkdtemp(prefix="md_check_yaml_"))
        tmp_dirs.append(download_dir)
        yaml_path = download_dir / "repo_md_files.yaml"
        if not download_whitelist(yaml_path):
            log_warn(
                "白名单在线拉取失败，为不阻塞提交本次跳过双语检查；"
                "离线环境可下载 {} 后通过 MD_CHECK_YAML 指定本地文件".format(
                    BLOB_PAGE_URL
                )
            )
            return 0

    list_dir = Path(tempfile.mkdtemp(prefix="md_check_list_"))
    tmp_dirs.append(list_dir)
    pr_file = list_dir / "pr_filelist.txt"
    pr_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        exit_code = check_md_files.main(
            repo_name, "master", str(yaml_path), str(pr_file), str(repo_root)
        )
    finally:
        for directory in tmp_dirs:
            shutil.rmtree(directory, ignore_errors=True)

    if exit_code == 0:
        log_info("双语配对检查通过")
    else:
        log_warn("双语配对检查未通过：请同步修改对应的中/英文版本后重新提交")
        log_warn("配对规则: zh/ <-> en/ 目录，或 xxx.md <-> xxx_en.md；白名单路径除外")
        log_warn("白名单参考: {}".format(BLOB_PAGE_URL))
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
