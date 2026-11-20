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

"""Build-time analysis for impl-only dependency packaging.

It computes the dependency closure of the selected root operators, then finds
which dependency operators provide L0 implementations used by the roots and by
other L0 providers.  The result is a small JSON manifest consumed by
build_impl_only.sh.
"""

import argparse
import json
import re
from pathlib import Path

SKIP_PARTS = {
    "third_party",
    "build",
    "build_out",
    ".git",
    ".opencode",
    ".claude",
    ".gitcode",
    "docs",
    "tests",
    "examples",
}
COMMON_PARTS = {"common", "stub", "inc"}
GENERIC_L0 = {
    "Contiguous",
    "ReFormat",
    "ViewCopy",
    "Cast",
    "Reshape",
    "Transpose",
    "BroadcastTo",
    "Muls",
    "Mul",
    "Add",
    "Sub",
    "Div",
    "Slice",
    "ConcatD",
    "Fill",
    "SqueezeNd",
    "UnsqueezeNd",
    "TransData",
    "OnesLike",
    "ZerosLike",
    "Less",
    "SelectV2",
    "Axpy",
    "SplitV",
    "Shape_op",
}

RETURN_TYPES = (
    r"(?:const\s+)?(?:aclTensor|aclTensorList|aclScalar|aclScalarList|"
    r"op::Tensor|op::TensorList|Tensor|std::tuple<[^;{}]+>|"
    r"std::vector<[^;{}]+>|void|bool|int64_t|int32_t|uint64_t|size_t|"
    r"ge::graphStatus|aclnnStatus)\s*\*?\s*"
)
FUNC_RE = re.compile(RETURN_TYPES + r"([A-Za-z_]\w*)\s*\(")


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def is_common(path):
    return any(part.lower() in COMMON_PARTS for part in path.parts)


def norm_op(api_dir):
    op = api_dir.parent
    if op.name in ("op_host", "op_api"):
        op = op.parent
    return op


def strip_code(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    return text


def parse_ops_config(path):
    deps = {}
    if not path or not Path(path).exists():
        return deps
    for line in read(Path(path)).splitlines():
        parts = line.strip().split(";")
        op_name = None
        dep_list = []
        last_key = None
        for value in parts:
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", value or ""):
                last_key = value
                continue
            if last_key == "OP_NAME":
                op_name = value
            elif last_key == "DEPENDENCIES":
                dep_list.append(value)
        if op_name:
            deps.setdefault(op_name, [])
            for dep in dep_list:
                if dep and dep not in deps[op_name]:
                    deps[op_name].append(dep)
    return deps


def build_op_index(root):
    index = {}
    for api in root.rglob("op_api"):
        if any(part in SKIP_PARTS for part in api.parts):
            continue
        op = norm_op(api)
        if is_common(op):
            continue
        old = index.get(op.name)
        if old is None:
            index[op.name] = op
        elif "experimental" in old.parts and "experimental" not in op.parts:
            # Prefer the formal operator over an experimental duplicate.
            index[op.name] = op
    return index


def dependency_closure(roots, deps):
    result = []
    seen = set()
    stack = list(roots)
    while stack:
        op = stack.pop()
        if op in seen:
            continue
        seen.add(op)
        result.append(op)
        for dep in deps.get(op, []):
            if dep not in seen:
                stack.append(dep)
    return result


def api_dirs(op_dir):
    result = []
    for candidate in (op_dir / "op_api", op_dir / "op_host" / "op_api"):
        if candidate.exists():
            result.append(candidate)
    return result


def analyze_l0(root, op_index, candidates):
    defs = {}
    calls = []

    for name, op_dir in op_index.items():
        if name not in candidates:
            continue
        for api in api_dirs(op_dir):
            for f in list(api.glob("*.h")) + list(api.glob("*.cpp")):
                if f.is_dir():
                    continue
                text = read(f)
                if "l0op" not in text:
                    continue
                for match in FUNC_RE.finditer(text):
                    defs.setdefault(match.group(1), set()).add(name)
            for f in list(api.glob("*.cpp")) + list(api.glob("*.h")):
                if f.is_dir():
                    continue
                text = read(f)
                for line in text.splitlines():
                    for match in re.finditer(r"\bl0op::([A-Za-z_]\w*)", line):
                        calls.append((name, match.group(1)))

    edges = {}
    for caller, l0_name in calls:
        if l0_name in GENERIC_L0:
            continue
        for provider in defs.get(l0_name, set()):
            if provider == caller:
                continue
            edges.setdefault(caller, set()).add(provider)

    providers = set()
    seen = set()
    stack = [op for op in candidates]
    while stack:
        op = stack.pop()
        if op in seen:
            continue
        seen.add(op)
        for provider in edges.get(op, set()):
            providers.add(provider)
            if provider not in seen:
                stack.append(provider)

    return {
        "edges": {k: sorted(v) for k, v in sorted(edges.items())},
        "providers": sorted(providers),
    }


def scan_cross_aclnn(root, op_index, candidates):
    decl = {}
    defs = {}
    for name, op_dir in op_index.items():
        if name not in candidates:
            continue
        for api in api_dirs(op_dir):
            for f in api.glob("aclnn_*.h"):
                text = strip_code(read(f))
                for match in re.finditer(r"\b(aclnn\w+)\s*\(", text):
                    decl.setdefault(match.group(1), set()).add(name)
            for f in list(api.glob("*.cpp")) + list(api.glob("*.h")):
                text = strip_code(read(f))
                for match in re.finditer(
                    r"\b(?:ACLNN_API\s+)?(?:aclnnStatus|void|int32_t|int)\s+(aclnn\w+)\s*\(",
                    text,
                ):
                    defs.setdefault(match.group(1), set()).add(name)

    result = []
    for name, op_dir in op_index.items():
        if name not in candidates:
            continue
        for api in api_dirs(op_dir):
            for f in api.glob("*.cpp"):
                text = strip_code(read(f))
                for line in text.splitlines():
                    for match in re.finditer(r"\b(aclnn\w+)\s*\(", line):
                        fn = match.group(1)
                        if name in defs.get(fn, set()) or name in decl.get(fn, set()):
                            continue
                        for callee in decl.get(fn, set()):
                            if callee != name:
                                result.append(
                                    {
                                        "caller": name,
                                        "callee": callee,
                                        "api": fn,
                                        "file": str(f.relative_to(root)),
                                    }
                                )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--ops-config", required=True)
    parser.add_argument(
        "--ops", required=True, help="root operators, semicolon or comma separated"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    roots = [x for x in re.split(r"[;,]", args.ops) if x]
    deps = parse_ops_config(args.ops_config)
    closure = dependency_closure(roots, deps)
    op_index = build_op_index(root)
    candidates = [op for op in closure if op in op_index]

    l0 = analyze_l0(root, op_index, candidates)
    aclnn = scan_cross_aclnn(root, op_index, candidates)

    manifest = {
        "roots": roots,
        "deps": closure,
        "l0_edges": l0["edges"],
        "l0_providers": l0["providers"],
        "aclnn_cross_calls": aclnn,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
