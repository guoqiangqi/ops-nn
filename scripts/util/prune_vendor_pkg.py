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

import argparse
import json
import re
import shutil
from pathlib import Path


def norm(name):
    """Case/underscore-insensitive key used for op-name matching.

    Op type names do not follow one single convention: the same operator may be
    written as ``mvn_v2`` (directory), ``MVNV2`` (ops-info key / REG_OP type) or
    ``MvnV2`` (tooling assumption).  Compare on the normalized form so that all
    spellings of one operator match each other.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


def op_stem(name, suffixes):
    s = name
    for suf in suffixes:
        if s.endswith(suf):
            return s[: -len(suf)]
    return s


def prune(vendor_dir: Path, roots, keep_common=True, prune_dep_src=False):
    if not vendor_dir.is_dir():
        raise SystemExit("[prune][ERROR] vendor dir not found: {}".format(vendor_dir))
    roots = {norm(r) for r in roots}

    def is_root(name):
        return norm(name) in roots

    for cfg in vendor_dir.rglob("aic-ascend950-ops-info*.json"):
        data = json.loads(cfg.read_text(encoding="utf-8"))
        kept = {k: v for k, v in data.items() if norm(k) in roots}
        if len(kept) != len(data):
            cfg.write_text(
                json.dumps(kept, indent=4, ensure_ascii=False), encoding="utf-8"
            )
            print("[prune] ops-info kept", sorted(kept))
    for soc_dir in vendor_dir.rglob("op_impl/ai_core/tbe/kernel/*"):
        if not soc_dir.is_dir() or soc_dir.name == "config":
            continue
        for op_dir in list(soc_dir.iterdir()):
            if (
                op_dir.is_dir()
                and not is_root(op_dir.name)
                and not op_dir.name.startswith(".")
            ):
                shutil.rmtree(op_dir)
                print("[prune] kernel dir", op_dir.name)
    for dyn in vendor_dir.rglob("op_impl/ai_core/tbe/*_impl/dynamic"):
        for py in list(dyn.glob("*.py")):
            stem = re.sub(r"_(?:apt|9\d{2}[a-z]?|910_\d{2}|310p)$", "", py.stem)
            if not is_root(stem):
                py.unlink()
                print("[prune] dynamic", py.name)
    for inc in vendor_dir.rglob("op_proto/inc"):
        for h in list(inc.glob("*.h")):
            if not is_root(op_stem(h.stem, ("_proto",))):
                h.unlink()
                print("[prune] proto header", h.name)
    for ascendc in vendor_dir.rglob("op_impl/ai_core/tbe/*_impl/ascendc"):
        if not prune_dep_src:
            # Keep dependency source trees: A may need them for online (JIT)
            # compilation. Only registrations must be removed.
            continue
        keep = {r for r in roots} | ({"common", "inc"} if keep_common else set())
        for d in list(ascendc.iterdir()):
            if d.is_dir() and norm(d.name) not in keep:
                shutil.rmtree(d)
                print("[prune] ascendc dir", d.name)
    for cfg in vendor_dir.rglob("op_impl/cpu/**/*.json"):
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
        except Exception:
            continue
        kept = {k: v for k, v in data.items() if norm(k) in roots}
        if len(kept) != len(data):
            cfg.write_text(
                json.dumps(kept, indent=4, ensure_ascii=False), encoding="utf-8"
            )
            print("[prune] aicpu kept", sorted(kept))
    for es_inc in vendor_dir.rglob("op_proto/es/include"):
        for name in ("es_nn_ops.h", "es_nn_ops_c.h"):
            agg = es_inc / name
            if not agg.exists():
                continue
            out = []
            for ln in agg.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r'\s*#include "es_([A-Za-z0-9_]+)\.h"', ln)
                if m:
                    op = op_stem(m.group(1), ("_c",))
                    if is_root(op):
                        out.append(ln)
                    continue
                out.append(ln)
            agg.write_text("\n".join(out) + "\n", encoding="utf-8")
            print("[prune] rewrote", name)
    for es_inc in vendor_dir.rglob("op_proto/es/include"):
        for h in list(es_inc.glob("es_*.h")):
            stem = op_stem(h.stem, ("_c",))
            if stem in ("es_nn_ops", "nn_ops"):
                continue
            op = stem[3:] if stem.startswith("es_") else stem
            if op and not is_root(op):
                h.unlink()
                print("[prune] es header", h.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor-dir", required=True)
    ap.add_argument(
        "--op",
        required=True,
        action="append",
        help="root operator snake name; may be repeated or comma-separated",
    )
    ap.add_argument("--extra-root", action="append", default=[])
    ap.add_argument(
        "--prune-dep-src",
        action="store_true",
        help="aggressively drop dependency ascendc sources (default: keep them)",
    )
    a = ap.parse_args()
    ops = []
    for item in a.op:
        ops.extend(x for x in item.split(",") if x)
    ops.extend(a.extra_root)
    prune(Path(a.vendor_dir), ops, prune_dep_src=a.prune_dep_src)
    print("[prune] roots =", sorted({norm(o) for o in ops}))
