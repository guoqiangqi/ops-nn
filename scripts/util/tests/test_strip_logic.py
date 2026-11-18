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
"""Registration-stripping logic tests (no CANN / build required).

Run standalone:  python3 scripts/util/tests/test_strip_logic.py
Run with pytest: pytest scripts/util/tests/test_strip_logic.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strip_op_registration import norm, strip_non_root  # noqa: E402

MACROS = [
    "IMPL_OP_OPTILING",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP",
    "REGISTER_TILING_TEMPLATE",
    "REGISTER_TILING_DATA_CLASS",
]
ROOTS = {norm("ada_layer_norm")}


def _run(text):
    with tempfile.NamedTemporaryFile(
        "w", suffix=".cpp", delete=False, encoding="utf-8"
    ) as f:
        f.write(text)
        p = Path(f.name)
    changed = strip_non_root(p, ROOTS, MACROS)
    out = p.read_text(encoding="utf-8")
    p.unlink()
    return changed, out


def _check(name, text, must_gone=(), must_stay=(), expect_changed=True, problems=None):
    changed, out = _run(text)
    if expect_changed != changed:
        problems.append("%s: changed=%s expected=%s" % (name, changed, expect_changed))
    for token in must_gone:
        if token in out:
            problems.append("%s: still present %r" % (name, token))
    for token in must_stay:
        if token not in out:
            problems.append("%s: missing %r" % (name, token))
    for ch in "{}":
        if text.count(ch) != out.count(ch):
            problems.append("%s: unbalanced %s" % (name, ch))


def test_strip_logic():
    problems = []

    _check(
        "simple statement removed",
        "int a;\nIMPL_OP_OPTILING(Other).Tiling(f);\nint b;\n",
        must_gone=["IMPL_OP_OPTILING(Other).Tiling"],
        must_stay=["int a;", "int b;"],
        problems=problems,
    )
    _check(
        "chain removed entirely",
        "IMPL_OP_OPTILING(Other)\n    .Tiling(f)\n    .TilingParse<T>(p);\nint b;\n",
        must_gone=[".Tiling(f)", ".TilingParse"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "chain with preprocessor inside",
        "IMPL_OP(Other)\n    .InferShape(f)\n#if defined(X)\n    .SetSupportPcieThrough()\n#endif\n    ;\nint b;\n",
        must_gone=[".InferShape(f)", ".SetSupportPcieThrough"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "header macro without semicolon",
        "REGISTER_TILING_DATA_CLASS(Other, OtherTilingData)\nint b;\n",
        must_gone=["REGISTER_TILING_DATA_CLASS(Other"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "macro definition untouched",
        "#define REGISTER_TILING_DATA_CLASS(op, cls) \\\n    int op##x = 0;\nint b;\n",
        must_stay=["#define REGISTER_TILING_DATA_CLASS(op, cls)", "int op##x = 0;"],
        expect_changed=False,
        problems=problems,
    )
    _check(
        "root kept, sibling removed",
        "IMPL_OP_OPTILING(AdaLayerNorm).Tiling(f);\n"
        "IMPL_OP_OPTILING(AdaLayerNormV2).Tiling(g);\n"
        "IMPL_OP_OPTILING(AdaLayerNormQuant).Tiling(h);\n",
        must_gone=[
            "IMPL_OP_OPTILING(AdaLayerNormV2).Tiling",
            "IMPL_OP_OPTILING(AdaLayerNormQuant).Tiling",
        ],
        must_stay=["IMPL_OP_OPTILING(AdaLayerNorm).Tiling(f);"],
        problems=problems,
    )
    _check(
        "REG_OP never touched",
        "REG_OP(Other).INPUT(x, TensorType({DT_FLOAT})).OUTPUT(y, TensorType({DT_FLOAT}));\n",
        must_stay=["REG_OP(Other)", ".OUTPUT(y"],
        expect_changed=False,
        problems=problems,
    )
    _check(
        "line comment untouched",
        "// IMPL_OP_OPTILING(Other).Tiling(f);\nint b;\n",
        must_stay=["// IMPL_OP_OPTILING(Other)"],
        expect_changed=False,
        problems=problems,
    )
    _check(
        "block comment untouched",
        "/*\n IMPL_OP_OPTILING(Other).Tiling(f);\n*/\nint b;\n",
        must_stay=["IMPL_OP_OPTILING(Other).Tiling(f);"],
        expect_changed=False,
        problems=problems,
    )
    _check(
        "quoted first arg",
        'REGISTER_TILING_TEMPLATE("Other", OtherTiling, 1);\nint b;\n',
        must_gone=['REGISTER_TILING_TEMPLATE("Other"'],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "registration inside #if block stripped",
        "#ifdef SOME_FLAG\nIMPL_OP_INFERSHAPE(Other).InferShape(f);\n#endif\nint b;\n",
        must_gone=["IMPL_OP_INFERSHAPE(Other).InferShape"],
        must_stay=["#ifdef SOME_FLAG", "#endif", "int b;"],
        problems=problems,
    )
    _check(
        "nested template args",
        "REGISTER_TILING_TEMPLATE(Other, SomeTpl<Tpl<X>>, 3);\nint b;\n",
        must_gone=["REGISTER_TILING_TEMPLATE(Other"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "no-semicolon macro followed by #define keeps the define",
        "REGISTER_TILING_DATA_CLASS(Other, OtherTilingData)\n"
        "#define MEMBASE_TILING(OP_TYPE) \\\n"
        "    class OP_TYPE##Tiling { };\n"
        "int b;\n",
        must_gone=["REGISTER_TILING_DATA_CLASS(Other"],
        must_stay=[
            "#define MEMBASE_TILING(OP_TYPE)",
            "class OP_TYPE##Tiling",
            "int b;",
        ],
        problems=problems,
    )
    _check(
        "multi-line macro body with registration untouched",
        "#define FOREACH_TILING(OP_TYPE) \\\n"
        "    REGISTER_TILING_DATA_CLASS(Other, OtherTilingData) \\\n"
        "    class OP_TYPE##Tiling : public Base { \\\n"
        "    };\n"
        "int b;\n",
        must_stay=["#define FOREACH_TILING(OP_TYPE)", "OP_TYPE##Tiling"],
        expect_changed=False,
        problems=problems,
    )
    _check(
        "registration right after a multi-line macro (must still be stripped)",
        "#define X(a) \\\n"
        "    int a##x = 0;\n"
        "IMPL_OP_OPTILING(Other).Tiling(f);\n"
        "int b;\n",
        must_gone=["IMPL_OP_OPTILING(Other).Tiling"],
        must_stay=["#define X(a)", "int a##x = 0;", "int b;"],
        problems=problems,
    )
    _check(
        "line comment with parentheses inside chain",
        "IMPL_OP(Other).Tiling(f) // note (see v2)\n    ;\nint b;\n",
        must_gone=["IMPL_OP(Other).Tiling", "note (see v2)"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "block comment inside chain",
        "IMPL_OP(Other) /* ( */ .Tiling(f);\nint b;\n",
        must_gone=["IMPL_OP(Other)", ".Tiling(f)"],
        must_stay=["int b;"],
        problems=problems,
    )
    _check(
        "trailing comment preserved",
        "IMPL_OP_OPTILING(Other).Tiling(f); // note\nint b;\n",
        must_gone=["IMPL_OP_OPTILING(Other).Tiling"],
        must_stay=["// note", "int b;"],
        problems=problems,
    )

    assert not problems, "\n".join(problems)


if __name__ == "__main__":
    try:
        test_strip_logic()
    except AssertionError as exc:  # pragma: no cover - manual runner
        print("FAILED:\n%s" % exc)
        sys.exit(1)
    print("ALL 17 CASES PASS")
