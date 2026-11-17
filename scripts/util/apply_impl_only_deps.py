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

"""Apply source-level impl-only treatment to dependency operators.

The script is intentionally conservative:
  - keep dependency L0 implementations (op_api non-aclnn cpp);
  - keep tiling helper implementations;
  - remove dependency def/aclnn/op_graph sources;
  - strip operator registration macros from dependency host sources;
  - remove dependency add_kernel_sources() declarations;
  - remove dependency prototype headers (REG_OP) so the merged proto library
    does not register dependency OpDefs;
  - drop common sources that #include a dependency prototype header.

It never touches root operators.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strip_op_registration import strip_file, strip_non_root, norm  # noqa: E402

MACROS = [
    "REGISTER_TILING_TEMPLATE_WITH_ARCH",
    "REGISTER_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_TILING_TEMPLATE_NEW",
    "REGISTER_TILING_TEMPLATE",
    "MM_REGISTER_TILING_TEMPLATE",
    "IMPL_OP_OPTILING_LEGACY",
    "IMPL_OP_OPTILING",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP",
    "OP_ADD",
]

# Relative include paths of dependency prototype headers removed from the
# shadow tree; any common source that includes one of them must go too.
DEP_PROTO_INCLUDES = set()


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def find_op_dir(root, op_name):
    # rglob also walks the shadow build tree, which contains copies of operator
    # sources (CMakeFiles/...). Touching those has no effect on the real build,
    # so restrict the search to source paths and prefer the shallowest match.
    build_dir = root / "build"
    candidates = []
    for api in root.rglob("op_api"):
        try:
            if api.is_relative_to(build_dir):
                continue
        except AttributeError:  # pragma: no cover
            if str(api).startswith(str(build_dir)):
                continue
        if api.parent.name == "op_host":
            op_dir = api.parent.parent
        else:
            op_dir = api.parent
        if op_dir.name == op_name:
            candidates.append(op_dir)
    if not candidates:
        for cand in root.rglob(op_name):
            try:
                if not cand.is_dir() or cand.is_relative_to(build_dir):
                    continue
            except AttributeError:  # pragma: no cover
                continue
            if any(
                (cand / sub).exists()
                for sub in ("op_host", "op_api", "op_kernel", "op_graph")
            ):
                candidates.append(cand)
    if not candidates:
        return None
    return min(candidates, key=lambda p: len(p.parts))


def remove_kernel_sources(cmake_file):
    text = read(cmake_file)
    new = re.sub(
        r"(?ms)^add_kernel_sources\(\n.*?^\)\s*\n",
        "# [impl-only] add_kernel_sources(...) excluded\n",
        text,
    )
    if new != text:
        cmake_file.write_text(new, encoding="utf-8")
        print("removed add_kernel_sources: {}".format(cmake_file))


def apply_dep(op_dir, root):
    removed = []

    for pattern in (
        "op_host/*_def*.cpp",
        "op_api/aclnn_*.cpp",
        "op_host/op_api/aclnn_*.cpp",
        "op_graph/*.cpp",
        "op_graph/**/*.cpp",
    ):
        for f in op_dir.glob(pattern):
            if not f.exists():
                continue
            f.unlink()
            removed.append(str(f.relative_to(op_dir)))

    # Dependency prototype headers carry REG_OP(...) registrations. func.cmake
    # add_graph_plugin_sources() globs op_graph/*_proto*.h unconditionally, so
    # leaving them still registers dependency OpDefs in the merged proto lib.
    # Keep the dependency prototype headers: root operators (for example a
    # fusion pass) may still include the generated operator classes. They are
    # excluded from the package proto library by build_impl_only.sh, which
    # patches the merge glob in the shadow cmake/func.cmake.
    # Any remaining source inside the dependency operator that includes a
    # removed prototype header cannot compile; drop those files as well
    # (framework/xx_onnx_plugin.cpp, tf plugin, etc.).
    if DEP_PROTO_INCLUDES:
        removed_includes = {
            inc
            for inc in DEP_PROTO_INCLUDES
            if inc.startswith(str(op_dir.relative_to(root)).replace("\\", "/"))
        }
        for f in op_dir.rglob("*.cpp"):
            text = read(f)
            if any(inc in text for inc in removed_includes):
                f.unlink()
                removed.append(str(f.relative_to(op_dir)))

    # Keep infershape/tiling helper functions, remove only their registration.
    for sub in ("op_host", "op_api"):
        base = op_dir / sub
        if not base.exists():
            continue
        camel = "".join(part.capitalize() for part in op_dir.name.split("_"))
        for f in base.rglob("*.cpp"):
            strip_file(f, {op_dir.name, camel}, MACROS)

    # Emptying an op_api directory makes the corresponding CMake object target
    # disappear while add_modules_sources() still references it; keep a
    # placeholder translation unit so configuration stays valid.
    for sub in ("op_api", "op_host/op_api"):
        api_dir = op_dir / sub
        if api_dir.is_dir() and not any(api_dir.glob("*.cpp")):
            (api_dir / "impl_only_placeholder.cpp").write_text(
                "// [impl-only] placeholder to keep the build target alive\n",
                encoding="utf-8",
            )

    cmake = op_dir / "CMakeLists.txt"
    if cmake.exists():
        remove_kernel_sources(cmake)

    if removed:
        print("removed from {}: {}".format(op_dir.name, ", ".join(removed)))


def prune_common_sources(root):
    common = root / "common"
    if not common.exists() or not DEP_PROTO_INCLUDES:
        return
    for f in common.rglob("*.cpp"):
        text = read(f)
        if any(inc in text for inc in DEP_PROTO_INCLUDES):
            f.unlink()
            print(
                "removed common source referencing dependency proto: {}".format(
                    f.relative_to(root)
                )
            )


def strip_shared_registrations(root, roots):
    """只保留根算子的注册语句，其余（共享/跨目录/兄弟算子）全部剔除。

    依赖算子目录内的逐条剥离只能覆盖"目录内、且名字能匹配"的情况；
    共享文件（如 foreach_utils 一次性注册所有 Foreach*、pool/conv 公共 tiling 表）
    和命名相近的兄弟算子（AdaLayerNorm/AdaLayerNormV2）会漏掉。
    这里按"注册对象"判断：不是根算子的注册一律删除。
    """
    root_names = set(roots)
    root_norms = {norm(r) for r in root_names}
    root_dirs = {
        d
        for d in root.rglob("*")
        if d.is_dir()
        and d.name in root_names
        and "build" not in d.relative_to(root).parts
    }
    touched = 0
    for f in root.rglob("*.cpp"):
        rel = f.relative_to(root)
        if not rel.parts:
            continue
        if (
            rel.parts[0] == "build"
            or "third_party" in rel.parts
            or "tests" in rel.parts
        ):
            continue
        if any(rd == f.parent or rd in f.parents for rd in root_dirs):
            continue
        if strip_non_root(f, root_norms, MACROS):
            touched += 1
    print("[impl-only] non-root registration stripped in {} file(s)".format(touched))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    roots = set(manifest.get("roots", []))
    deps = manifest.get("deps", [])

    if manifest.get("aclnn_cross_calls"):
        print("[ERROR] cross-operator aclnn calls found; impl-only mode is unsafe:")
        for item in manifest["aclnn_cross_calls"]:
            print("  {caller} -> {callee} :: {api} ({file})".format(**item))
        return 2

    for op_name in deps:
        if op_name in roots:
            continue
        op_dir = find_op_dir(root, op_name)
        if op_dir is None:
            print("[WARN] operator dir not found: {}".format(op_name))
            continue
        apply_dep(op_dir, root)

    prune_common_sources(root)
    strip_shared_registrations(root, roots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
