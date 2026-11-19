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
import os
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strip_op_registration import strip_non_root, norm  # noqa: E402

MACROS = [
    "REGISTER_TILING_TEMPLATE_WITH_ARCH",
    "REGISTER_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_TILING_TEMPLATE_NEW",
    "REGISTER_TILING_TEMPLATE",
    "MM_REGISTER_TILING_TEMPLATE",
    "REGISTER_OPS_TILING_TEMPLATE",
    "REGISTER_OPS_POOL_TILING_TEMPLATE",
    "REGISTER_POOL_TILING_TEMPLATE",
    "REGISTER_TUNING_TILING_CLASS",
    "REGISTER_TILING_DATA_CLASS",
    "REGISTER_CUSTOM_OP",
    "IMPL_OP_OPTILING_LEGACY",
    "IMPL_OP_OPTILING",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP",
    "OP_ADD",
]

# 头文件里只清理"纯注册"宏。REG_OP 会同时定义算子类，删除会导致编译失败，
# 它交由 merged-proto 的目录过滤处理（不参与合并即可）。
MACROS_HDR = [
    "REGISTER_TILING_DATA_CLASS",
    "REGISTER_OPS_TILING_TEMPLATE",
    "REGISTER_CUSTOM_OP",
]


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def build_op_dir_index(root):
    """一次性扫描，建立 op 名 -> 目录列表 的索引。

    原实现对每个依赖都用 root.rglob("op_api") 走一遍整棵树，依赖多时非常慢
    （实测单算子 30-70s）；这里改为只遍历一次，并跳过 build/tests/examples 等目录。
    """
    index = {}
    skip = {
        "build",
        "build_out",
        "tests",
        "examples",
        "third_party",
        ".git",
        "docs",
        ".opencode",
        ".claude",
        ".gitcode",
        "__pycache__",
    }
    for cur, dirs, _files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        if os.path.basename(cur) != "op_api":
            continue
        parent = Path(cur).parent
        op_dir = parent.parent if parent.name == "op_host" else parent
        index.setdefault(op_dir.name, []).append(op_dir)
    return index


def find_op_dirs(root, op_name, index=None):
    # rglob also walks the shadow build tree, which contains copies of operator
    # sources (CMakeFiles/...). Touching those has no effect on the real build,
    # so restrict the search to source paths and prefer the shallowest match.
    build_dir = root / "build"
    candidates = []
    if index is not None:
        for op_dir in index.get(op_name, []):
            try:
                if op_dir.is_relative_to(build_dir):
                    continue
            except AttributeError:  # pragma: no cover
                if str(op_dir).startswith(str(build_dir)):
                    continue
            candidates.append(op_dir)
    for api in [] if index is not None else root.rglob("op_api"):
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
    # 去重后返回全部候选目录（同名算子可能在正式/experimental 下各有一份）
    seen = set()
    result = []
    for c in sorted(candidates, key=lambda p: len(p.parts)):
        if c in seen:
            continue
        seen.add(c)
        result.append(c)
    return result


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

    # 仅删除本算子自己的 def 文件，避免误删名字里带 _def 的共享 helper
    def_files = list(op_dir.glob("op_host/{}_def*.cpp".format(op_dir.name)))
    def_files += [
        f
        for f in op_dir.glob("op_host/*_def*.cpp")
        if f.stem.replace("_def", "") == op_dir.name
    ]
    for f in def_files:
        if f.exists():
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
    # Keep infershape/tiling helper functions, remove only their registration.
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


PLACEHOLDER_TYPES = {"optype", "type", "name", "typename"}


def declared_types(root, roots):
    """允许保留的注册类型集合（normalized）。

    优先使用根算子 `<op>_def*.cpp` 里的 `OP_ADD(Type)`：这是该算子真正注册的实现
    类型（实测 608/612 个目录恰好一个，且与目录名归一化后 100% 一致）。
    无 def 或 def 里没有 OP_ADD 时，回退到 proto 的 REG_OP 声明：
      1. 目录名能匹配某个声明类型 → 只取它；
      2. 只声明了一个类型 → 取它；
      3. 多个且都匹配不上 → 全取（并告警）。
    """
    allowed = {norm(r) for r in roots}
    for r in roots:
        for d in root.rglob(r):
            if not d.is_dir() or "build" in d.relative_to(root).parts:
                continue
            host = d / "op_host"
            def_files = []
            if host.is_dir():
                # def 文件名不一定与目录名一致（如 p_relu_grad_update 目录里的
                # prelu_grad_update_def.cpp），按 *_def*.cpp 收集，但排除
                # "*_default.cpp" 这类非 def 文件。
                for f in host.glob("*.cpp"):
                    name = f.name
                    if "_def" not in name:
                        continue
                    stem = name[: -len(".cpp")]
                    if stem.endswith("_default"):
                        continue
                    if "_def" in stem.split("_default")[0]:
                        def_files.append(f)
            add_types = set()
            for f in def_files:
                try:
                    text = f.read_text(errors="ignore")
                except Exception:
                    continue
                for t in re.findall(r"OP_ADD\s*\(\s*([A-Za-z0-9_]+)", text):
                    add_types.add(t)
            add_types = {t for t in add_types if norm(t) not in PLACEHOLDER_TYPES}
            if add_types:
                allowed |= {norm(t) for t in add_types}
                continue

            files = []
            for sub in ("op_graph", "graph"):
                files += list((d / sub).glob("*_proto*.h"))
            files += def_files
            declared = set()
            for f in files:
                try:
                    text = f.read_text(errors="ignore")
                except Exception:
                    continue
                for t in re.findall(r"REG_OP\s*\(\s*([A-Za-z0-9_]+)", text):
                    declared.add(t)
            declared = {t for t in declared if norm(t) not in PLACEHOLDER_TYPES}
            if not declared:
                continue
            matched = {t for t in declared if norm(t) == norm(d.name)}
            if matched:
                allowed |= {norm(t) for t in matched}
            elif len(declared) == 1:
                allowed |= {norm(t) for t in declared}
            else:
                print(
                    "[impl-only][WARN] ambiguous declared types for {}: {} -> keep all".format(
                        d.name, sorted(declared)
                    )
                )
                allowed |= {norm(t) for t in declared}
    # 同一算子目录内注册的类型全部保留（兄弟算子写在同一目录的场景）
    for r in roots:
        for d in root.rglob(r):
            if not d.is_dir() or "build" in d.relative_to(root).parts:
                continue
            # 同目录的 .cpp 与 .h 中出现的注册类型全部保留
            # （例如 header 里的 REGISTER_TILING_DATA_CLASS 也可能注册别的类型）
            for pattern, macros in (("*.cpp", MACROS), ("*.h", MACROS_HDR)):
                for f in d.rglob(pattern):
                    try:
                        text = f.read_text(errors="ignore")
                    except Exception:
                        continue
                    for macro in macros:
                        for m in re.finditer(
                            re.escape(macro) + r"\s*\(\s*\"?([A-Za-z0-9_]+)", text
                        ):
                            t = m.group(1)
                            if norm(t) not in PLACEHOLDER_TYPES:
                                allowed.add(norm(t))
    return allowed


def strip_shared_registrations(root, roots, dep_dirs=None):
    """只保留根算子的注册语句，其余（共享/跨目录/兄弟算子）全部剔除。

    依赖算子目录内的逐条剥离只能覆盖"目录内、且名字能匹配"的情况；
    共享文件（如 foreach_utils 一次性注册所有 Foreach*、pool/conv 公共 tiling 表）
    和命名相近的兄弟算子（AdaLayerNorm/AdaLayerNormV2）会漏掉。
    这里按"注册对象"判断：不是根算子的注册一律删除。
    """
    root_norms = declared_types(root, roots)
    # 同一算子目录内的注册全部保留（兄弟算子同目录时按目录归属处理），
    # 只剥离目录外的非本包注册。
    root_dirs = {
        d
        for d in root.rglob("*")
        if d.is_dir()
        and d.name in set(roots)
        and "build" not in d.relative_to(root).parts
    }
    touched = 0
    candidates = None
    cand_env = os.environ.get("OPS_NN_STRIP_CANDIDATES", "")
    if cand_env and Path(cand_env).is_file():
        try:
            candidates = [
                Path(x.strip())
                for x in Path(cand_env).read_text().splitlines()
                if x.strip()
            ]
        except Exception:
            candidates = None

    # 只处理"会被编译"的目录：根目录（跳过）、依赖目录、common 共享目录。
    # 无关算子的源码不会被编译，没必要改写（否则每次要重写数千个文件）。
    prefixes = []
    if dep_dirs:
        prefixes = [str(d) + os.sep for d in dep_dirs]
    common_dir = root / "common"
    if common_dir.is_dir():
        prefixes.append(str(common_dir) + os.sep)
    for d in root.glob("*/common"):
        if d.is_dir():
            prefixes.append(str(d) + os.sep)

    for pattern, macros in (("*.cpp", MACROS), ("*.h", MACROS_HDR)):
        if candidates is not None:
            suffix = pattern.lstrip("*")
            files = [f for f in candidates if f.suffix == suffix and f.exists()]
        else:
            files = list(root.rglob(pattern))
        if prefixes:
            files = [f for f in files if any(str(f).startswith(p) for p in prefixes)]
        for f in files:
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
            if strip_non_root(f, root_norms, macros):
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

    op_index = build_op_dir_index(root)
    dep_dirs = []
    for op_name in deps:
        if op_name in roots:
            continue
        op_dirs = find_op_dirs(root, op_name, op_index)
        dep_dirs.extend(op_dirs)
        if not op_dirs:
            print("[WARN] operator dir not found: {}".format(op_name))
            continue
        if len(op_dirs) > 1:
            print(
                "[impl-only][WARN] {} has {} dirs, applying impl-only to all: {}".format(
                    op_name, len(op_dirs), [str(p.relative_to(root)) for p in op_dirs]
                )
            )
        for op_dir in op_dirs:
            apply_dep(op_dir, root)

    strip_shared_registrations(root, roots, dep_dirs)

    # 记录允许类型清单，供包内审计读取
    allowed = sorted(declared_types(root, roots))
    (root / "selfonly_allowed_types.txt").write_text(
        "\n".join(allowed) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
