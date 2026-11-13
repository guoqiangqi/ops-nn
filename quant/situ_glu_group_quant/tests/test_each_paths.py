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

"""Verify SituGluGroupQuant precision across every execution path.

Adapted from the cann-recipes-infer test_each_paths.py caliber (dense/sparse
cases, in-place replays, stale-capture check); the reference op is the ops-nn
standalone port:

  eager        torch.ops.cann_ops_nn direct call (dynamic aclnn, host tiling)
  aclgraph     torch.compile(backend="npu", mode="reduce-overhead")
  graphex      torch.compile(backend="npugraph_ex")
  statickernel npugraph_ex + static_kernel_compile (static kernel build)
  ge_graph     torch.compile(backend="npu") (GE/torchair default)

The reference golden is the bit-exact CPU port in tests/assets/golden.py
(_reference), already TTK binary_equal-verified against the device, so every
path is compared byte-wise on the valid rows. Graph replays mirror production
decode: input tensors keep fixed addresses and are updated in place, output
buffers are cloned immediately because capture modes reuse them. Sparse cases
replay with a larger sum(group_index) to prove the captured kernel reads the
new counts from device memory instead of baking them into the capture. A
stale-capture check asserts the outputs change whenever the golden changes.
Non-eager paths are additionally byte-compared against the eager outputs.

Prerequisites:
  1. custom op package installed and env sourced (see docs/torch_usage_guide.md);
  2. wheel installed: pip install torch_extension/dist/cann_ops_nn_custom-*.whl;
  3. run one path per process (backend inits can conflict in one process):
       python3 test_each_paths.py --paths eager
       python3 test_each_paths.py --paths aclgraph
       ...
"""

import argparse
import os
import sys
import traceback
import warnings

import torch
import torch_npu  # noqa: F401

from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import (  # noqa: F401  registers the library
    situ_glu_group_quant as _register_op,
)


OP = torch.ops.cann_ops_nn.situ_glu_group_quant.default
PATHS = ("eager", "aclgraph", "graphex", "statickernel", "ge_graph")
EPR = 256  # multiple of 64 keeps y_scale shape == (rows, EPR // 64, 2)

# golden.py lives in tests/assets next to this script's parent
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"))
from golden import _reference  # noqa: E402

CASES = [
    dict(
        name="dense_bf16",
        rows=128,
        dtype=torch.bfloat16,
        beta=4.0,
        linear_beta=25.0,
        hp=False,
        runs=[(101, [128]), (102, [128])],
        expand=None,
    ),
    dict(
        name="dense_bf16_hp",
        rows=128,
        dtype=torch.bfloat16,
        beta=4.0,
        linear_beta=25.0,
        hp=True,
        runs=[(103, [128]), (104, [128])],
        expand=None,
    ),
    dict(
        name="sparse_bf16",
        rows=128,
        dtype=torch.bfloat16,
        beta=4.0,
        linear_beta=25.0,
        hp=False,
        runs=[(105, [30, 0, 40, 20]), (106, [90, 0, 0, 0])],
        expand=(107, [128, 0, 0, 0]),
    ),
    dict(
        name="sparse_fp16",
        rows=128,
        dtype=torch.float16,
        beta=4.0,
        linear_beta=25.0,
        hp=False,
        runs=[(108, [30, 0, 40, 20]), (109, [90, 0, 0, 0])],
        expand=(110, [128, 0, 0, 0]),
    ),
]


class OpModule(torch.nn.Module):
    def __init__(self, beta, linear_beta, high_precision):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta
        self.high_precision = high_precision

    def forward(self, x, group_index):
        # group_list_type=1 (count mode) is mandatory in the current release.
        return OP(
            x,
            group_index=group_index,
            beta=self.beta,
            linear_beta=self.linear_beta,
            high_precision=self.high_precision,
            group_list_type=1,
        )


def build_runner(path, mod):
    if path == "eager":
        return mod
    if path == "graphex":
        return torch.compile(mod, fullgraph=True, dynamic=False, backend="npugraph_ex")
    if path == "statickernel":
        return torch.compile(
            mod,
            fullgraph=True,
            dynamic=False,
            backend="npugraph_ex",
            options={"static_kernel_compile": True},
        )
    if path == "aclgraph":
        return torch.compile(
            mod, fullgraph=True, dynamic=False, backend="npu", mode="reduce-overhead"
        )
    if path == "ge_graph":
        return torch.compile(mod, fullgraph=True, dynamic=False, backend="npu")
    raise ValueError(f"unknown path {path}")


def make_inputs(rows, dtype, seed, tokens_list):
    x_cpu = torch.randn(
        rows, 2 * EPR, dtype=dtype, generator=torch.Generator().manual_seed(seed)
    )
    tokens_cpu = torch.tensor(tokens_list, dtype=torch.int64)
    return x_cpu, tokens_cpu


def golden_bytes(x_cpu, tokens_list, case, valid):
    y_ref, s_ref = _reference(
        x_cpu[:valid],
        tokens_list,
        case["beta"],
        case["linear_beta"],
        case["hp"],
        activate_left=False,
        weight=None,
    )
    return (
        y_ref.view(torch.uint8).contiguous(),
        s_ref.view(torch.uint8).reshape(valid, -1).contiguous(),
    )


def fp8_close(a: int, b: int) -> bool:
    """1 fp8 code within the same sign half counts as ULP noise."""
    if a == b:
        return True
    if (a >> 7) == (b >> 7):
        return abs((a & 0x7F) - (b & 0x7F)) <= 1
    return False


def valid_bytes(t, valid):
    # flatten trailing dims so y -> (valid, EPR) and scale -> (valid, sc)
    return t[:valid].contiguous().view(torch.uint8).reshape(valid, -1).cpu()


def check_contract(y, scale, rows):
    if y.shape != (rows, EPR) or y.dtype != torch.float8_e4m3fn:
        raise AssertionError(f"unexpected y contract: {tuple(y.shape)} {y.dtype}")
    if scale.shape != (rows, EPR // 64, 2) or scale.dtype != torch.float8_e8m0fnu:
        raise AssertionError(
            f"unexpected y_scale contract: {tuple(scale.shape)} {scale.dtype}"
        )


def run_path(path, case, eager_ref=None):
    """Run one path over one case. Returns (ok, ref_bytes_by_run_idx)."""
    specs = list(case["runs"])
    if case["expand"] is not None:
        specs.append(case["expand"])
    runner = build_runner(path, OpModule(case["beta"], case["linear_beta"], case["hp"]))
    x_npu = tokens_npu = None
    prev = None
    ref = {}
    ok = True
    for idx, (seed, tokens_list) in enumerate(specs):
        x_cpu, tokens_cpu = make_inputs(case["rows"], case["dtype"], seed, tokens_list)
        if x_npu is None:
            x_npu, tokens_npu = x_cpu.npu(), tokens_cpu.npu()
        else:
            x_npu.copy_(x_cpu)
            tokens_npu.copy_(tokens_cpu)
        if path == "statickernel" and idx == 0:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                y, scale = runner(x_npu, tokens_npu)
                torch.npu.synchronize()
            messages = [str(w.message) for w in caught]
            started = any("Starting static kernel compilation" in m for m in messages)
            failed = any("execute op_compiler error" in m for m in messages)
            if not started or failed:
                detail = (
                    "op_compiler failed (silent fallback to dynamic aclgraph)"
                    if failed
                    else "static kernel build never started"
                )
                print(
                    f"  [FAIL] [{path}] {case['name']}: static kernel compile did not "
                    f"take effect: {detail}"
                )
                ok = False
            else:
                print(
                    f"  [INFO] [{path}] {case['name']}: static kernel compile took effect"
                )
        else:
            y, scale = runner(x_npu, tokens_npu)
            torch.npu.synchronize()
        y, scale = y.clone(), scale.clone()
        check_contract(y, scale, case["rows"])
        valid = min(sum(tokens_list), case["rows"])
        tag = f"[{path}] {case['name']} run{idx}(valid={valid})"
        # comparison against the bit-exact CPU golden: byte-exact, with the
        # documented HW-exp vs torch-exp fp32 ULP noise tolerated (each deviating
        # y element must stay within 1 e4m3 code in the same sign half; scale is
        # expected byte-exact — see TTK boundary-case arbitration notes).
        gy, gs = golden_bytes(x_cpu, tokens_list, case, valid)
        y_bytes, s_bytes = valid_bytes(y, valid), valid_bytes(scale, valid)
        ybad = int((y_bytes != gy).sum())
        sbad = int((s_bytes != gs).sum())
        ulp_noise = False
        if ybad and not sbad:
            bad = (y_bytes != gy).nonzero()
            ulp_noise = all(
                fp8_close(int(y_bytes[i, j]), int(gy[i, j])) for i, j in bad.tolist()
            )
        if ybad == 0 and sbad == 0:
            print(f"  [PASS] {tag}: byte-exact vs golden")
        elif ulp_noise:
            print(
                f"  [PASS] {tag}: golden within fp8 ULP noise (y {ybad}/{y_bytes.numel()} bytes, "
                f"scale byte-exact)"
            )
        else:
            print(
                f"  [FAIL] {tag}: golden mismatch y={ybad}/{y_bytes.numel()} "
                f"scale={sbad}/{s_bytes.numel()}"
            )
            ok = False
        ref[idx] = (y_bytes, s_bytes)
        if prev is not None:
            prev_valid, prev_gy, prev_gs, prev_y, prev_s = prev
            common = min(valid, prev_valid)
            golden_changed = not (
                torch.equal(gy[: common * 0 + common], prev_gy[:common])
                and torch.equal(gs[:common], prev_gs[:common])
            )
            if (
                golden_changed
                and torch.equal(y_bytes[:common], prev_y[:common])
                and torch.equal(s_bytes[:common], prev_s[:common])
            ):
                print(
                    f"  [FAIL] {tag}: stale capture, outputs unchanged after input update"
                )
                ok = False
        if eager_ref is not None and idx in eager_ref:
            ref_y, ref_s = eager_ref[idx]
            same = torch.equal(y_bytes, ref_y) and torch.equal(s_bytes, ref_s)
            print(
                f"  [INFO] {tag}: bytes vs eager "
                f"{'identical' if same else 'DIFFER (golden gate above still applies)'}"
            )
        prev = (valid, gy, gs, y_bytes, s_bytes)
    return ok, ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--paths",
        type=str,
        default=",".join(PATHS),
        help=f"comma separated subset of {PATHS}",
    )
    args = parser.parse_args()
    selected = [p for p in args.paths.split(",") if p]
    for p in selected:
        if p not in PATHS:
            parser.error(f"unknown path {p}, expected one of {PATHS}")

    torch_npu.npu.set_device(args.device)
    torch.manual_seed(0)
    status = {}
    for case in CASES:
        try:
            eager_ok, eager_ref = run_path("eager", case)
            status[("eager", case["name"])] = "PASS" if eager_ok else "FAIL"
        except Exception:
            traceback.print_exc()
            status[("eager", case["name"])] = "ERROR"
            eager_ref = None
        for path in selected:
            if path == "eager":
                continue
            try:
                path_ok, _ = run_path(path, case, eager_ref)
                status[(path, case["name"])] = "PASS" if path_ok else "FAIL"
            except Exception:
                traceback.print_exc()
                status[(path, case["name"])] = "ERROR"
        torch._dynamo.reset()

    print("\n================ summary ================")
    for p in [p for p in PATHS if p in selected or p == "eager"]:
        for case in CASES:
            key = (p, case["name"])
            if key in status:
                print(f"{p:<12} {case['name']:<16} {status[key]}")
    failed = any(v != "PASS" for v in status.values())
    print("\nALL PASS" if not failed else "\nSOME FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
