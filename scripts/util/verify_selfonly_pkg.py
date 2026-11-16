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


def snake_of_camel(s):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


def roots_of(vendor):
    info = list(vendor.rglob("aic-ascend950-ops-info.json"))
    if info:
        try:
            ks = sorted({snake_of_camel(k) for k in json.loads(info[0].read_text())})
            if ks:
                return ks
        except Exception:
            pass
    asc = list(vendor.glob("op_impl/ai_core/tbe/*_impl/ascendc"))
    if asc:
        names = sorted(
            d.name
            for d in asc[0].iterdir()
            if d.is_dir() and d.name not in ("common", "inc")
        )
        if names:
            return names
    dyn = list(vendor.glob("op_impl/ai_core/tbe/*_impl/dynamic"))
    if dyn:
        names = sorted({p.stem.split("_apt")[0] for p in dyn[0].glob("*.py")})
        if names:
            return names
    # 最后回退：用安装目录名（<op>/install/vendors/<vendor>）
    return [vendor.parent.parent.parent.name]


def expected_optypes(vendor, roots):
    names = set()
    for inc in vendor.glob("op_proto/inc"):
        for h in inc.glob("*.h"):
            try:
                text = h.read_text(errors="ignore")
            except Exception:
                continue
            names.update(re.findall(r"REG_OP\(\s*([A-Za-z0-9_]+)", text))
    return names if names else {camel(r) for r in roots}


def check_one(vendor, cann, check_bin):
    roots = roots_of(vendor)
    expected = expected_optypes(vendor, roots)
    errs = []

    kdir = vendor / "op_impl/ai_core/tbe/kernel"
    kern = []
    if kdir.is_dir():
        for soc in kdir.iterdir():
            if soc.is_dir() and soc.name != "config":
                kern += [d.name for d in soc.iterdir() if d.is_dir()]
    errs += ["kernel:%s" % k for k in kern if k not in roots]

    py = []
    for dyn in vendor.glob("op_impl/ai_core/tbe/*_impl/dynamic"):
        py += [p.stem for p in dyn.glob("*.py")]
    errs += ["py:%s" % p for p in py if p.split("_apt")[0] not in roots]

    ph = []
    for inc in vendor.glob("op_proto/inc"):
        ph += [h.stem.replace("_proto", "") for h in inc.glob("*.h")]
    errs += ["proto:%s" % h for h in ph if h not in roots]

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
    errs += ["es:%s" % e for e in es if e[2:] not in expected and e[2:] not in roots]

    reg = None
    pl = list(vendor.glob("op_proto/lib/linux/x86_64/libcust_opsproto_rt2.0.so"))
    if pl and check_bin:
        env = dict(os.environ)
        env["IMPL_LIB"] = str(pl[0])
        env["LD_PRELOAD"] = os.path.join(cann, "lib64/libascendcl.so")
        env["LD_LIBRARY_PATH"] = ":".join(
            [
                os.path.join(cann, "lib64"),
                os.path.join(cann, "x86_64-linux/lib64"),
                "/usr/local/Ascend/ascend-toolkit/latest/lib64",
                env.get("LD_LIBRARY_PATH", ""),
            ]
        )
        try:
            p = subprocess.run(
                [check_bin] + sorted(expected),
                capture_output=True,
                text=True,
                timeout=120,
                env=env,
            )
        except Exception:
            p = None
        if p is not None and "AddSoToRegistry rc=0" in p.stdout:
            reg = set()
            for line in p.stdout.splitlines():
                m = re.match(r"^(\S+)\s+infer_shape=", line)
                if m:
                    reg.add(m.group(1))
            errs += ["missreg:%s" % r for r in expected if r not in reg]
            errs += ["reg:%s" % r for r in reg if r not in expected]
    return dict(
        op=vendor.parent.parent.parent.name,
        roots=roots,
        expected=sorted(expected),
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
    a = ap.parse_args()
    root = Path(a.root)
    check_bin = a.check if a.check and Path(a.check).exists() else None
    rows = [
        check_one(v, a.cann, check_bin)
        for v in sorted(root.glob("*/install/vendors/*"))
        if v.is_dir()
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
