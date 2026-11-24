# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve literal Kernel includes against the package's operator layout."""

import argparse
from collections import deque
from pathlib import Path
import posixpath
import sys

from prepare_private_source import INCLUDE, mask_comments


SOURCE_SUFFIXES = {".cpp", ".cc", ".c", ".h", ".hh", ".hpp", ".inc", ".inl", ".asc"}


def resolve_resources(roots, private):
    files = {}
    for root in roots:
        for source in root.rglob("*"):
            if source.is_file() and source.suffix in SOURCE_SUFFIXES:
                virtual = f"{root.parent.name}/{source.relative_to(root).as_posix()}"
                if virtual in files:
                    raise ValueError(
                        f"duplicate installed Kernel source path: {virtual}"
                    )
                files[virtual] = source

    pending = deque(
        name for name in sorted(files) if name.split("/", 1)[0] not in private
    )
    visited = set()
    resources = set()
    while pending:
        name = pending.popleft()
        if name in visited:
            continue
        visited.add(name)
        if name.split("/", 1)[0] in private:
            resources.add(name)
        source = files[name]
        for match in INCLUDE.finditer(
            mask_comments(source.read_text(encoding="utf-8"))
        ):
            include = match[3]
            local = posixpath.normpath(posixpath.join(posixpath.dirname(name), include))
            direct = posixpath.normpath(include)
            target = next((entry for entry in (local, direct) if entry in files), None)
            if target:
                pending.append(target)
                continue
            if "/" not in include:
                matches = [
                    candidate
                    for candidate in files
                    if candidate.endswith("/" + include)
                ]
                if len(matches) == 1:
                    pending.append(matches[0])
    return [(files[name], name) for name in sorted(resources)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("--private", action="append", default=[])
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        for source, destination in resolve_resources(args.root, set(args.private)):
            print(f"{source.as_posix()}|{destination}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Kernel resource selection: {error}\n")


if __name__ == "__main__":
    main()
