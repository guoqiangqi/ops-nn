#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Lightweight post-build validation for impl-only packaging."""

import argparse
import json
import subprocess
from pathlib import Path


def run_nm(path):
    try:
        out = subprocess.run(
            ["nm", "-uC", str(path)], capture_output=True, text=True, check=False
        )
        return out.stdout.splitlines()
    except Exception:
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    build = Path(args.build_dir)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    lib = build / "libcust_opapi.so"
    if not lib.exists():
        print("[verify] libcust_opapi.so not found, skip")
        return 0

    unresolved = [line for line in run_nm(lib) if "l0op::" in line]
    if unresolved:
        print("[verify] unresolved l0op symbols in libcust_opapi.so:")
        for line in unresolved[:50]:
            print("  " + line)
        print("[verify] hint: keep the corresponding L0 provider implementation")
        return 1
    else:
        print("[verify] no unresolved l0op symbols in libcust_opapi.so")

    print(
        "[verify] l0_providers: {}".format(",".join(manifest.get("l0_providers", [])))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
