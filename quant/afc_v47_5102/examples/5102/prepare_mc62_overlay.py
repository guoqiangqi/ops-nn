#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Create a private CANN root with the additive MC62 configuration fixes."""

from __future__ import annotations

import argparse
import platform
import re
import shutil
from pathlib import Path


M510_INTERFACE = r'''

# MC62 / AIC-M-510, added by the afc_v47 private CANN overlay.
add_library(m510_intf_pub INTERFACE)
target_compile_options(m510_intf_pub INTERFACE
    --cce-aicore-arch=dav-510r2
    --cce-aicore-only
    --cce-auto-sync
    --cce-mask-opt
    "SHELL:-mllvm -cce-aicore-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-function-stack-size=0x8000"
    "SHELL:-mllvm -cce-aicore-record-overflow=true"
    "SHELL:-mllvm -cce-aicore-addr-transform"
    "SHELL:-mllvm -cce-aicore-jump-expand=true"
    "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false"
)
target_link_libraries(m510_intf_pub INTERFACE $<BUILD_INTERFACE:device_intf_pub>)
'''


def link_children(source: Path, dest: Path, excluded: set[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        if child.name in excluded:
            continue
        (dest / child.name).symlink_to(child)


def copytree_without_vcs(source: Path, dest: Path) -> None:
    """Copy CANN templates without dereferencing or packaging VCS metadata.

    Some installed CANN layouts retain a dangling `.git` file/symlink inside
    fwk_modules/util/makeself.  It is irrelevant to compilation, but the
    default shutil.copytree follows it and aborts the overlay creation.
    """
    shutil.copytree(
        source,
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", ".gitmodules", "__pycache__"),
    )


def patch_platform(source: Path, dest: Path) -> None:
    src = source / "MC62CM12AA.ini"
    if not src.is_file():
        src = source / "1952.ini"
    if not src.is_file():
        raise SystemExit(f"neither MC62CM12AA.ini nor 1952.ini exists in {source}")
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"^SoC_version=.*$", "SoC_version=MC62CM12AA", text, count=1, flags=re.MULTILINE)
    text = re.sub(r"^Short_SoC_version=.*$", "Short_SoC_version=MC62", text, count=1, flags=re.MULTILINE)
    if re.search(r"^CCEC_AIC_version=", text, flags=re.MULTILINE):
        text = re.sub(r"^CCEC_AIC_version=.*$", "CCEC_AIC_version=dav-510r2", text,
                      count=1, flags=re.MULTILINE)
    else:
        anchor = re.search(r"^AIC_version=.*$", text, flags=re.MULTILINE)
        if anchor is None:
            raise SystemExit(f"AIC_version is missing in {src}")
        text = text[:anchor.end()] + "\nCCEC_AIC_version=dav-510r2" + text[anchor.end():]
    if re.search(r"^CCEC_AIV_version=", text, flags=re.MULTILINE):
        text = re.sub(r"^CCEC_AIV_version=.*$", "CCEC_AIV_version=dav-510r2", text,
                      count=1, flags=re.MULTILINE)
    if re.search(r"^NpuArch=", text, flags=re.MULTILINE):
        text = re.sub(r"^NpuArch=.*$", "NpuArch=5102", text, count=1, flags=re.MULTILINE)
    (dest / "MC62CM12AA.ini").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    dest = args.dest.resolve()
    if source == dest or str(dest) in ("/", ""):
        raise SystemExit(f"unsafe overlay destination: {dest}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    machine = platform.machine().lower()
    arch_name = "x86_64-linux" if machine in ("x86_64", "amd64") else "aarch64-linux"
    arch_source = source / arch_name
    if not arch_source.is_dir():
        raise SystemExit(f"CANN host-architecture directory is missing: {arch_source}")

    link_children(source, dest, {arch_name, "compiler"})
    arch_dest = dest / arch_name
    link_children(arch_source, arch_dest, {"data"})
    data_source = arch_source / "data"
    data_dest = arch_dest / "data"
    link_children(data_source, data_dest, {"platform_config"})
    platform_source = data_source / "platform_config"
    platform_dest = data_dest / "platform_config"
    copytree_without_vcs(platform_source, platform_dest)
    patch_platform(platform_source, platform_dest)

    compiler_source = source / "compiler"
    compiler_dest = dest / "compiler"
    link_children(compiler_source, compiler_dest, {"tikcpp"})
    tikcpp_source = compiler_source / "tikcpp"
    tikcpp_dest = compiler_dest / "tikcpp"
    link_children(tikcpp_source, tikcpp_dest, {"ascendc_kernel_cmake"})
    cmake_source = tikcpp_source / "ascendc_kernel_cmake"
    cmake_dest = tikcpp_dest / "ascendc_kernel_cmake"
    copytree_without_vcs(cmake_source, cmake_dest)

    host_config = cmake_dest / "legacy_modules" / "host_config.cmake"
    host_text = host_config.read_text(encoding="utf-8")
    match = re.search(r"^set\(MC62_list ([^)]+)\)$", host_text, flags=re.MULTILINE)
    if match:
        lower = " ".join(token.lower() for token in match.group(1).split())
        host_text = host_text[:match.start()] + f"set(MC62_list {lower})" + host_text[match.end():]
        host_config.write_text(host_text, encoding="utf-8")

    bisheng = cmake_dest / "legacy_modules" / "bisheng_intf.cmake"
    bisheng_text = bisheng.read_text(encoding="utf-8")
    if "add_library(m510_intf_pub" not in bisheng_text:
        bisheng.write_text(bisheng_text + M510_INTERFACE, encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
