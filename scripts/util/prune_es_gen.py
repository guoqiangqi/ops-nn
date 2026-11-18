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

"""Prune generated ES sources so only root operators are compiled/generated."""

import argparse
import re
from pathlib import Path


def camel(s):
    return "".join(p.capitalize() for p in s.split("_"))


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def op_of(stem):
    if stem.startswith("es_"):
        stem = stem[3:]
    if stem.endswith("_c"):
        stem = stem[:-2]
    return stem


def prune(gen_dir: Path, roots):
    for f in list(gen_dir.glob("es_*.cpp")) + list(gen_dir.glob("es_*.h")):
        if f.stem in ("es_nn_ops", "es_nn_ops_c", "es_nn_all_in_one"):
            continue
        if norm(op_of(f.stem)) not in roots:
            f.unlink()
    for name in ("es_nn_all_in_one.cpp",):
        p = gen_dir / name
        if not p.exists():
            continue
        out = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r'\s*#include "es_([A-Za-z0-9_]+)\.cpp"', ln)
            if m:
                if norm(op_of(m.group(1))) in roots:
                    out.append(ln)
                continue
            out.append(ln)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in ("es_nn_ops.h", "es_nn_ops_c.h"):
        p = gen_dir / name
        if not p.exists():
            continue
        out = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r'\s*#include "es_([A-Za-z0-9_]+)\.h"', ln)
            if m:
                if norm(op_of(m.group(1))) in roots:
                    out.append(ln)
                continue
            out.append(ln)
        p.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument(
        "--op",
        required=True,
        action="append",
        help="root operator snake name; may be repeated or comma-separated",
    )
    a = ap.parse_args()
    ops = []
    for item in a.op:
        ops.extend(x for x in item.split(",") if x)
    roots = {norm(op) for op in ops}
    prune(Path(a.gen_dir), roots)
    print("[prune-es] done")
