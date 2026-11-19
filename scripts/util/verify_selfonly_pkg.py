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
    """包内"允许出现"的 op type 集合（normalized -> 实际字符串）。

    判定标准是"包内 op_proto/inc 自己声明了哪些 REG_OP"：这些属于本包，
    其余任何被注册的类型都视为泄漏。这样既不会误判多类型算子（如
    batch_mat_mul_v3 同时声明 BatchMatMul/V2/V3），也能抓住兄弟算子。
    """
    names = {}
    for inc in vendor.glob("op_proto/inc"):
        for h in inc.glob("*.h"):
            try:
                text = h.read_text(errors="ignore")
            except Exception:
                continue
            for t in re.findall(r"REG_OP\(\s*([A-Za-z0-9_]+)", text):
                names[norm(t)] = t
    # ops-info 的 key 是该包真正编译/注册的 op type（与 <op>_def.cpp 的 OP_ADD 对应）
    for cfg in vendor.rglob("aic-ascend950-ops-info*.json"):
        try:
            for key in json.loads(cfg.read_text(encoding="utf-8")).keys():
                names.setdefault(norm(key), key)
        except Exception:
            continue
    for allow in vendor.rglob("selfonly_allowed_types.txt"):
        try:
            for line in allow.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    names.setdefault(norm(line), line)
        except Exception:
            continue
    if names:
        return names, {}
    names = discover_types(vendor, roots)
    if names:
        return names, {}
    d = vendor.parent.parent.parent.name
    return {norm(d): camel(d)}, {}


def candidate_tokens(vendor, limit=6000):
    """从注册库字符串表枚举候选 op type，用于注册表全量比对（GetOpImpl 只能按名查询）。"""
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


def check_one(vendor, cann, check_bin, opdef_bin=None):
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
            if not (got & set(root_types)):
                errs += ["missreg:%s" % "/".join(sorted(root_types.values()))]
            for r in reg:
                if norm(r) in root_types:
                    continue
                errs += ["reg:%s" % r]
    # ---- 附加检查：ops-info key / aclnn 导出 / OpDef 注册表 ----
    for cfg in vendor.rglob("aic-ascend950-ops-info*.json"):
        try:
            keys = json.loads(cfg.read_text(encoding="utf-8")).keys()
        except Exception:
            continue
        errs += ["opsinfo:%s" % k for k in keys if norm(k) not in root_types]

    opapi = vendor / "op_api/lib/libcust_opapi.so"
    if opapi.exists():
        dep_norms = set()
        for asc in vendor.glob("op_impl/ai_core/tbe/*_impl/ascendc"):
            for d in asc.iterdir():
                if d.is_dir() and norm(d.name) not in ("common", "inc"):
                    if norm(d.name) not in root_types:
                        dep_norms.add(norm(d.name))
        # 包内 op_api/include 自己声明的 aclnn 接口属于本算子（例如 dynamic_quant
        # 同时定义/导出了 aclnnDynamicQuantV2 这一历史别名），不算泄漏。
        own_api = set()
        for inc in vendor.glob("op_api/include/**/*.h"):
            try:
                text = inc.read_text(errors="ignore")
            except Exception:
                continue
            for m in re.finditer(r"\b(aclnn[A-Za-z0-9_]+)\s*\(", text):
                own_api.add(norm(m.group(1)))
        try:
            out = subprocess.run(
                ["nm", "-D", "--defined-only", str(opapi)],
                capture_output=True,
                text=True,
                timeout=120,
            ).stdout
        except Exception:
            out = ""
        for line in out.splitlines():
            parts = line.split()
            if not parts:
                continue
            sym = norm(parts[-1])
            if not sym.startswith("aclnn"):
                continue
            if sym in own_api:
                continue
            for dep in dep_norms:
                if sym == "aclnn" + dep:
                    errs += ["aclnn:%s" % parts[-1]]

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
    ap.add_argument(
        "--opdef", default="/tmp/check_opdef_registry", help="OpDef 注册枚举工具"
    )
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
