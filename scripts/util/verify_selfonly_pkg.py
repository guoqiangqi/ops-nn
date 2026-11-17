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

"""静态审计一个（或一批）自包含 vendor 包：确认包内只有根算子的产物与注册。

断言项：
  1. kernel 目录        ⊆ 根算子
  2. dynamic py 入口    ⊆ 根算子
  3. proto 头（REG_OP） ⊆ 根算子
  4. ES 符号            ⊆ 根算子
  5. 注册表（infer_shape/infer_datatype/tiling）== 根算子（依赖必须 NOT_REGISTERED）

用法：
  python3 verify_selfonly_pkg.py --root <selfonly_dir> [--cann <cann_home>] [--check <bin>]
其中 <selfonly_dir> 下结构为 <op>/install/vendors/<vendor>/。

依赖：scripts/util/check_impl_registry.cpp 编译出的 check_impl_registry 可执行文件。
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


def camel(snake):
    return "".join(p.capitalize() for p in snake.split("_"))


def norm(s):
    """Case/underscore-insensitive key used for op-name comparison.

    The same operator may appear as ``mvn_v2`` (directory), ``MVNV2`` (ops-info
    key / REG_OP type) or ``MvnV2`` (tooling assumption), so all comparisons are
    done on the normalized form.
    """
    return re.sub(r"[^a-z0-9]", "", s.lower())


def roots_of(vendor):
    info = list(vendor.rglob("aic-ascend950-ops-info.json"))
    if info:
        try:
            ks = sorted({norm(k) for k in json.loads(info[0].read_text())})
            if ks:
                return ks
        except Exception:
            pass
    # 没有 ops-info（无 kernel 的算子）时，以安装目录名（results/<op>）为准
    return [norm(vendor.parent.parent.parent.name)]


LIB_PATTERNS = (
    "op_proto/lib/linux/x86_64/libcust_opsproto_rt2.0.so",
    "op_impl/ai_core/tbe/op_tiling/liboptiling.so",
    "op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/libcust_opmaster_rt2.0.so",
)


def lib_paths(vendor):
    out = []
    for pat in LIB_PATTERNS:
        out += [str(x) for x in vendor.glob(pat)]
    return out


def discover_types(vendor, roots):
    """包内没有 proto 头时，从注册库的字符串表里找出根算子的真实 op type。"""
    found = {}
    root = set(roots)
    for lib in lib_paths(vendor):
        try:
            text = subprocess.run(
                ["strings", "-a", lib], capture_output=True, text=True, timeout=180
            ).stdout
        except Exception:
            continue
        for line in text.splitlines():
            if re.fullmatch(r"[A-Z][A-Za-z0-9_]{1,62}", line) and norm(line) in root:
                found[norm(line)] = line
    return found


def expected_optypes(vendor, roots):
    """返回 (root_types, dep_types)：normalized -> 实际 op type 字符串。

    root_types 只包含根算子自己的 REG_OP 类型；依赖头文件里出现的其它
    REG_OP 类型归入 dep_types，它们是"不应出现在注册表中"的类型。
    """
    root = set(roots)
    root_types, dep_types = {}, {}
    proto_dir_types = set()
    for inc in vendor.glob("op_proto/inc"):
        for h in inc.glob("*.h"):
            try:
                text = h.read_text(errors="ignore")
            except Exception:
                continue
            stem = norm(h.stem.replace("_proto", ""))
            for t in re.findall(r"REG_OP\(\s*([A-Za-z0-9_]+)", text):
                proto_dir_types.add(norm(t))
                if stem in root:
                    root_types[norm(t)] = t
                else:
                    dep_types[norm(t)] = t
    # 依赖 proto 头缺失时无法区分，退化为：包内所有 REG_OP 都按根处理
    if not root_types and proto_dir_types:
        root_types = {k: k for k in proto_dir_types}
        dep_types = {}
    if not root_types:
        root_types = discover_types(vendor, roots)
    if not root_types:
        d = vendor.parent.parent.parent.name
        root_types = {norm(d): camel(d)}
    return root_types, dep_types


def candidate_tokens(vendor, limit=6000):
    """从注册库的字符串表枚举可能的 op type，用于注册表全量比对。

    check_impl_registry 只能按名字查询（GetOpImpl(name)），没有枚举接口，
    所以用 strings 收集形如 OpType 的 token 作为候选集合。
    """
    toks = set()
    for lib in lib_paths(vendor):
        try:
            text = subprocess.run(
                ["strings", "-a", lib], capture_output=True, text=True, timeout=180
            ).stdout
        except Exception:
            continue
        for line in text.splitlines():
            if re.fullmatch(r"[A-Z][A-Za-z0-9_]{2,40}", line):
                toks.add(line)
                if len(toks) >= limit:
                    return sorted(toks)
    return sorted(toks)


def check_one(vendor, cann, check_bin):
    roots = roots_of(vendor)
    root_types, dep_types = expected_optypes(vendor, roots)
    errs = []

    kdir = vendor / "op_impl/ai_core/tbe/kernel"
    kern = []
    if kdir.is_dir():
        for soc in kdir.iterdir():
            if soc.is_dir() and soc.name != "config":
                kern += [d.name for d in soc.iterdir() if d.is_dir()]
    errs += ["kernel:%s" % k for k in kern if norm(k) not in roots]

    py = []
    for dyn in vendor.glob("op_impl/ai_core/tbe/*_impl/dynamic"):
        py += [p.stem for p in dyn.glob("*.py")]
    errs += [
        "py:%s" % p
        for p in py
        if norm(re.sub(r"_(?:apt|9\d{2}[a-z]?|910_\d{2}|310p)$", "", p)) not in roots
    ]

    ph = []
    for inc in vendor.glob("op_proto/inc"):
        ph += [h.stem.replace("_proto", "") for h in inc.glob("*.h")]
    errs += ["proto:%s" % h for h in ph if norm(h) not in roots]

    es = []
    eslib = vendor / "op_proto/es/lib/linux/x86_64/libes_nn.so"
    if eslib.exists():
        try:
            out = subprocess.run(
                ["strings", "-a", str(eslib)],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
            es = sorted(
                {
                    line
                    for line in out.splitlines()
                    if re.fullmatch(r"Es[A-Z][A-Za-z0-9]+", line)
                    and not line.startswith("EsC")
                }
            )
        except Exception:
            es = []
    errs += [
        "es:%s" % e
        for e in es
        if norm(e[2:]) not in root_types and norm(e[2:]) not in roots
    ]

    reg = None
    libs = lib_paths(vendor)
    if libs and check_bin:
        env = dict(os.environ)
        env["LD_PRELOAD"] = os.path.join(cann, "lib64/libascendcl.so")
        env["LD_LIBRARY_PATH"] = ":".join(
            [
                os.path.join(cann, "lib64"),
                os.path.join(cann, "x86_64-linux/lib64"),
                "/usr/local/Ascend/ascend-toolkit/latest/lib64",
                env.get("LD_LIBRARY_PATH", ""),
            ]
        )
        names = sorted(
            set(root_types.values())
            | {t for k, t in dep_types.items() if k not in root_types}
            | set(candidate_tokens(vendor))
        )
        reg = set()
        ok_lib = False
        for lib in libs:
            env["IMPL_LIB"] = lib
            try:
                p = subprocess.run(
                    [check_bin] + names,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    env=env,
                )
            except Exception:
                continue
            if "AddSoToRegistry rc=0" not in p.stdout:
                continue
            ok_lib = True
            for line in p.stdout.splitlines():
                m = re.match(r"^(\S+)\s+infer_shape=", line)
                if m:
                    reg.add(m.group(1))
        if not ok_lib:
            reg = None
        if reg is not None:
            got = {norm(r) for r in reg}
            errs += ["missreg:%s" % root_types[r] for r in root_types if r not in got]
            for r in reg:
                if norm(r) in root_types:
                    continue
                errs += ["reg:%s" % r]
    return dict(
        op=vendor.parent.parent.parent.name,
        roots=roots,
        expected=sorted(root_types.values()),
        kern=kern,
        py=py,
        proto=ph,
        es=es,
        reg=sorted(reg) if reg is not None else "SKIP",
        errors=errs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", required=True, help="selfonly 根目录（<op>/install/vendors/<vendor>）"
    )
    ap.add_argument(
        "--cann", default=os.environ.get("CANN_HOME", "/usr/local/Ascend/cann-9.3.0")
    )
    ap.add_argument(
        "--check",
        default="/tmp/check_impl_registry",
        help="check_impl_registry 可执行文件；缺省则跳过注册表检查",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="只检查指定的算子（逗号分隔）")
    a = ap.parse_args()
    root = Path(a.root)
    check_bin = a.check if a.check and Path(a.check).exists() else None
    only = {x for x in (a.only or "").split(",") if x}
    rows = [
        check_one(v, a.cann, check_bin)
        for v in sorted(root.glob("*/install/vendors/*"))
        if v.is_dir() and (not only or v.parent.parent.parent.name in only)
    ]
    passed = [r for r in rows if not r["errors"]]
    failed = [r for r in rows if r["errors"]]
    print(
        "TOTAL=%d PASS=%d FAIL=%d (reg-check skipped=%d)"
        % (
            len(rows),
            len(passed),
            len(failed),
            sum(1 for r in rows if r["reg"] == "SKIP"),
        )
    )
    for r in failed:
        print(
            "FAIL %-32s roots=%-30s errors=%s"
            % (r["op"], ",".join(r["roots"]), ",".join(r["errors"]))
        )
    if a.out:
        Path(a.out).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("json ->", a.out)


if __name__ == "__main__":
    main()
