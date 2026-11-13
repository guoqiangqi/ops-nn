# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Same-process torch comparison: recipes SituGluGroupQuant vs ops-nn port.

Both operators are registered into ONE python process:

  recipes  torch.ops.custom.grouped_situ_mx_quant     (JIT-compiled from the
           cann-recipes-infer torch_ops_extension csrc, verbatim sources)
  ops-nn   torch.ops.cann_ops_nn.situ_glu_group_quant (installed wheel)

Both extensions resolve their aclnn symbols by iterating ASCEND_CUSTOM_OPP_PATH
(colon-separated), so pointing it at BOTH vendor dirs lets the two packages
coexist in one process; the opType names differ (GroupedSituMxQuant vs
SituGluGroupQuant) so binary_info_config lookups never collide.

Each input group runs both operators with identical tensors and compares the
valid rows of y / y_scale byte-wise (padding rows are not written by either
op, their bytes are allocator residue and are skipped). recipes has no weight
input, so no weight is passed on either side; activate_left=True matches the
recipes fixed direction.

Run (see docs/torch_usage_guide.md §1 for prerequisites):

  source <CANN>/bin/setenv.sh
  export ASCEND_CUSTOM_OPP_PATH=<RECIPES_PKG>/vendors/customize:<OPSNN_PKG>/vendors/custom_nn
  export LD_LIBRARY_PATH=<RECIPES_PKG>/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
  python3 compare_with_recipes_torch.py
"""

import os
import traceback

import torch
import torch_npu  # noqa: F401

# ---------------------------------------------------------------------------
# 1. register both operators
# ---------------------------------------------------------------------------
# ops-nn port: the installed wheel registers torch.ops.cann_ops_nn.*
from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import (  # noqa: F401  registers the library
    situ_glu_group_quant as _register_ours,
)

OUR_OP = torch.ops.cann_ops_nn.situ_glu_group_quant.default

# recipes original: JIT-compile its own torch_ops_extension csrc (verbatim
# sources + schema; cached under ~/.cache/torch_extensions/recipes_gsmq)
_RECIPES_SRC = "/workspace/w00664964/verify/cann-recipes-infer/ops/ascendc/torch_ops_extension/custom_ops/csrc"
_CANN_HOME = os.environ.get("ASCEND_HOME_PATH", "/workspace/crl/Ascend_1009/cann-9.3.0")


def _load_recipes_op():
    _mini_reg = "/tmp/opencode/rec_ext/mini_registration.cpp"
    _mini_binding = "/tmp/opencode/rec_ext/mini_binding.cpp"
    if not (os.path.isfile(_mini_reg) and os.path.isfile(_mini_binding)):
        raise SystemExit(
            "run the recipes mini-registration setup first (mini_registration.cpp / mini_binding.cpp)"
        )
    from torch.utils.cpp_extension import load

    return load(
        name="recipes_gsmq",
        sources=[
            os.path.join(_RECIPES_SRC, "ops_common.cpp"),
            os.path.join(_RECIPES_SRC, "grouped_situ_mx_quant.cpp"),
            _mini_reg,
            _mini_binding,
        ],
        extra_include_paths=[
            _RECIPES_SRC,
            os.path.join(_CANN_HOME, "include"),
            os.path.join(_CANN_HOME, "x86_64-linux", "include"),
            os.path.join(torch_npu.__path__[0], "include"),
            os.path.join(torch_npu.__path__[0], "include", "third_party", "acl", "inc"),
        ],
        extra_cflags=["-w", "-D_GLIBCXX_USE_CXX11_ABI=1"],
        extra_ldflags=[
            "-L%s" % os.path.join(torch_npu.__path__[0], "lib"),
            "-ltorch_npu",
        ],
        verbose=False,
    )


_load_recipes_op()
RECIPES_OP = torch.ops.custom.grouped_situ_mx_quant.default


def run_pair(x_npu, tokens_npu, beta, alpha, hp, activate_left=True):
    """Both operators on the same tensors; returns (ours, recipes) outputs."""
    ours = OUR_OP(
        x_npu,
        group_index=tokens_npu,
        beta=beta,
        linear_beta=alpha,
        high_precision=hp,
        activate_left=activate_left,
        group_list_type=1,
    )
    recipes = RECIPES_OP(x_npu, tokens_npu, beta=beta, alpha=alpha, high_precision=hp)
    torch.npu.synchronize()
    return ours, recipes


# ---------------------------------------------------------------------------
# 2. input groups: dense / hp / non-default scalars / fp16 / EPR boundary /
#    padding rows / validRows clamp / zero-token expert / rank3 / single row
# ---------------------------------------------------------------------------
CASES = [
    dict(
        name="dense_bf16_e128",
        rows=8,
        epr=128,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[4, 4],
    ),
    dict(
        name="dense_bf16_e128_hp",
        rows=8,
        epr=128,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=True,
        tokens=[8],
    ),
    dict(
        name="dense_bf16_e256_beta4",
        rows=16,
        epr=256,
        dtype=torch.bfloat16,
        beta=4.0,
        alpha=25.0,
        hp=False,
        tokens=[16],
    ),
    dict(
        name="dense_fp16_e256",
        rows=16,
        epr=256,
        dtype=torch.float16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[8, 8],
    ),
    dict(
        name="dense_fp16_e256_hp",
        rows=16,
        epr=256,
        dtype=torch.float16,
        beta=1.0,
        alpha=2.0,
        hp=True,
        tokens=[16],
    ),
    dict(
        name="boundary_e3072",
        rows=4,
        epr=3072,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[4],
    ),
    dict(
        name="padding_5of8_rows",
        rows=8,
        epr=128,
        dtype=torch.bfloat16,
        beta=0.5,
        alpha=1.5,
        hp=False,
        tokens=[2, 0, 3],
    ),
    dict(
        name="validrows_clamp_sum_gt",
        rows=8,
        epr=128,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[20],
    ),
    dict(
        name="zero_token_expert_mid",
        rows=16,
        epr=128,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[5, 0, 5, 6],
    ),
    dict(
        name="rank3_bf16",
        rows=8,
        epr=256,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=0.8,
        hp=True,
        tokens=[2, 2, 4],
        rank3=True,
    ),
    dict(
        name="single_row_e512",
        rows=1,
        epr=512,
        dtype=torch.bfloat16,
        beta=1.0,
        alpha=2.0,
        hp=False,
        tokens=[1],
    ),
    dict(
        name="multi_expert_4groups",
        rows=64,
        epr=1024,
        dtype=torch.bfloat16,
        beta=2.0,
        alpha=3.0,
        hp=False,
        tokens=[10, 20, 30, 4],
    ),
]


def make_x(case, seed):
    shape = (
        (2, 2, 2 * case["epr"])
        if case.get("rank3")
        else (case["rows"], 2 * case["epr"])
    )
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=case["dtype"], generator=gen)


def main():
    torch_npu.npu.set_device(int(os.environ.get("ASCEND_DEVICE_ID", "0")))
    ok_all = True
    for case in CASES:
        seed = 1000 + sum(ord(c) for c in case["name"])
        x = make_x(case, seed).npu()
        tokens = torch.tensor(case["tokens"], dtype=torch.int64).npu()
        rows = x.numel() // x.shape[-1]
        try:
            (y_o, s_o), (y_r, s_r) = run_pair(
                x, tokens, case["beta"], case["alpha"], case["hp"]
            )
        except Exception:
            traceback.print_exc()
            print(f"  [ERROR] {case['name']}: execution failed")
            ok_all = False
            continue
        valid = min(sum(case["tokens"]), rows)
        y_o_b = y_o[:valid].contiguous().view(torch.uint8).cpu()
        y_r_b = y_r[:valid].contiguous().view(torch.uint8).cpu()
        s_o_b = s_o[:valid].contiguous().view(torch.uint8).cpu()
        s_r_b = s_r[:valid].contiguous().view(torch.uint8).cpu()
        y_same = torch.equal(y_o_b, y_r_b)
        s_same = torch.equal(s_o_b, s_r_b)
        # contract sanity: same shapes/dtypes on both sides
        contract = (
            tuple(y_o.shape) == tuple(y_r.shape)
            and y_o.dtype == y_r.dtype
            and tuple(s_o.shape) == tuple(s_r.shape)
            and s_o.dtype == s_r.dtype
        )
        ybad = int((y_o_b != y_r_b).sum())
        sbad = int((s_o_b != s_r_b).sum())
        if y_same and s_same and contract:
            print(f"  [PASS] {case['name']}: valid={valid}/{rows} byte-identical")
        else:
            print(
                f"  [FAIL] {case['name']}: valid={valid}/{rows} "
                f"y {ybad}/{y_o_b.numel()} bytes, scale {sbad}/{s_o_b.numel()} bytes, contract={contract}"
            )
            ok_all = False
    print(
        "\n=== %s ==="
        % ("ALL %d CASES BYTE-IDENTICAL" % len(CASES) if ok_all else "MISMATCH FOUND")
    )
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
