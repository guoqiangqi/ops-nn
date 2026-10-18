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
import hashlib
import urllib.parse
import urllib.request
import urllib.error
import subprocess
import os
import sys
from pathlib import Path

from third_lib_manifest import extract_downloads


git_repo_urls = []
archive_hashes = {}
current_dir = os.path.dirname(os.path.abspath(__file__))
# 创建子目录（例如：downloads）
download_dir = os.path.join(current_dir, "cann_3rd_lib_path_download")
os.makedirs(download_dir, exist_ok=True)  # 如果目录不存在则创建


def execute_process(cmd_list: list, cwd=None):
    result = subprocess.run(
        cmd_list, capture_output=True, text=True, check=False, cwd=cwd
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to execute command: {cmd_list}, error: {result.stderr}"
        )


def git_download():
    failed_urls = []
    for url in list(set(git_repo_urls)):
        file_name = url.split("/")[-1]
        file_name = file_name.rsplit(".git", 1)[0]
        if not file_name:
            file_name = "downloaded_file"
        file_path = os.path.join(download_dir, file_name)
        try:
            if not Path(file_path).exists():
                execute_process(["git", "clone", url, file_path])
            else:
                execute_process(["git", "fetch", "origin"], cwd=file_path)
                execute_process(
                    ["git", "reset", "--hard", "origin/HEAD"], cwd=file_path
                )
        except Exception as ex:
            print(f"Failed to clone {url}, error: {ex}")
            failed_urls.append(url)

    return failed_urls


def verify_archive(path, expected):
    algorithm, digest = expected.split("=", 1)
    checksum = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise RuntimeError(f"Archive hash mismatch: {path}")


def down_files_native(url_list):
    failed_urls = []
    for url in url_list:
        expected = archive_hashes.get(url)
        if not expected:
            raise RuntimeError(f"Missing trusted archive hash: {url}")
        file_name = Path(urllib.parse.urlsplit(url).path).name
        if file_name in {"", ".", ".."}:
            raise RuntimeError(f"Invalid archive filename: {url}")
        file_path = Path(download_dir) / file_name
        partial = file_path.with_name(file_name + ".part")
        print(f"正在下载 {url} 到 {file_path}")
        try:
            urllib.request.urlretrieve(url, partial)
            verify_archive(partial, expected)
            partial.replace(file_path)
        except (urllib.error.URLError, OSError) as ex:
            print(f"Failed to download {url}, error: {ex}")
            failed_urls.append(url)
        finally:
            partial.unlink(missing_ok=True)
    return failed_urls


def extract_urls_from_cmake(cmake_file):
    archives, repositories = extract_downloads(cmake_file.read_text(encoding="utf-8"))
    for url, expected in archives.items():
        if url in archive_hashes and archive_hashes[url] != expected:
            raise RuntimeError(f"Conflicting archive hashes for {url}")
        archive_hashes[url] = expected
    return list(archives), repositories


def scan_cmake_files(directory: Path) -> dict[str, list[str]]:
    """
    扫描目录下所有 .cmake 文件，提取 URL

    Returns:
        {文件名: [url1, url2, ...]}
    """
    results = {}

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    cmake_files = sorted(directory.glob("*.cmake"))

    if not cmake_files:
        print(f"Warning: No .cmake files found in {directory}")
        return results

    for cmake_file in cmake_files:
        (urls, repo_urls) = extract_urls_from_cmake(cmake_file)
        if urls:
            results[cmake_file.name] = urls
        if repo_urls:
            git_repo_urls.extend(repo_urls)
        if not urls and not repo_urls:
            print(f"[{cmake_file.name}] No URLs found")

    return results


def get_all_urls(directory: Path) -> list[str]:
    """
    获取所有 .cmake 文件中的 URL合并为单一列表
    """
    results = scan_cmake_files(directory)
    all_urls = []
    for urls in results.values():
        all_urls.extend(urls)
    return list(dict.fromkeys(all_urls))  # 去重保持顺序


if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    cmake_dir = script_path.parent.parent.parent / "cmake" / "third_party"
    all_urls = get_all_urls(cmake_dir)
    failed_downloads = down_files_native(all_urls)
    failed_clones = git_download()
    manifests_dir = Path(download_dir) / "cann-cmake" / "third_party"
    try:
        execute_process(["rm", "-fr", "cann-cmake"], cwd=download_dir)
        execute_process(["mv", "cmake", "cann-cmake"], cwd=download_dir)
        transitive_urls = get_all_urls(manifests_dir)
    except (OSError, RuntimeError) as ex:
        print(f"Failed to read cann-cmake dependency manifests: {ex}")
        failed_downloads.append(str(manifests_dir))
    else:
        failed_downloads.extend(down_files_native(transitive_urls))
        failed_clones.extend(git_download())

    if failed_downloads or failed_clones:
        print(
            "Third-party library download failed, failed urls: "
            f"{failed_downloads + failed_clones}"
        )
        sys.exit(1)
