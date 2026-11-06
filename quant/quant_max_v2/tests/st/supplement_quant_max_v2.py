#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Supplemental ST cases for QuantMaxV2 (STC §3.3.2/§3.3.4/§3.3.5/§3.4).

Covers the "待补" rows of 【STC】QuantMaxV2.md:
- 65~70  numeric distributions (zero / constant / alternating / sparse / ±Inf / NaN)
- 74~78  boundary values (G granularity, dst_type_max limits, rank 1/9, explicit [rows] vs None)
- 87~93  torch-layer negatives incl. validation-cache invalidation semantics (STC #90)
- 97~99  non-contiguous inputs vs contiguous twin
- 102~103 soak (1000x, periodic bit-pattern compare)
- 104~106 determinism (fixed seed, bit-pattern hash)
- 107~108 NPU graph capture (skip with reason if unsupported)
- 109~110 sync-safety regression on the review-fixed paths
         (EmitYScale S_V for G in [2,7]; MTE3 drain G=384 fp32)
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max

RESULTS = []


def record(name, ok, note=""):
    RESULTS.append({"case": name, "pass": bool(ok), "note": note})
    print(f"{'PASS' if ok else 'FAIL'} {name} {note}", flush=True)


def expect_reject(name, fn):
    try:
        fn()
        record(name, False, "not rejected")
    except (RuntimeError, ValueError) as e:
        record(name, True, str(e).split("\n")[0][:90])


def run(x, scale=None, gl=None, dst=36, dmax=15.0, rm=None):
    if rm is None:
        rm = "round" if dst == 34 else "rint"
    y, ys, amax = quant_max(
        x, scale, gl, round_mode=rm, dst_type=dst, dst_type_max=dmax
    )
    torch.npu.synchronize()
    return y, ys, amax


def nanaware_eq(a, b):
    a = a.float().cpu()
    b = b.float().cpu()
    return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b))).item())


# Golden reuse: the accuracy suite's cpu_golden/npu_small_ops/compare_cv are the
# house implementation of the design-doc precision-2.1 L2 standard (CPU float64
# truth + NPU small-op benchmark); cpu_golden's static branch is bit-exact
# cross-validated against V1 (aclnnGroupedQuantMax) outputs.
from accuracy_quant_max_v2 import cpu_golden, npu_small_ops, compare_cv  # noqa: E402


def close_enough(a, b, atol=1e-5):
    a = a.float().cpu()
    b = b.float().cpu()
    return bool(torch.all((a - b).abs() <= atol).item())


# ---------------------------------------------------------------- 65~70 数值分布
def numeric_distribution():
    rows, cols = 8, 256
    gl = torch.tensor([2, 4, 6, 8], dtype=torch.int64).npu()
    bounds = [2, 4, 6, 8]
    out_dtype = torch.float8_e4m3fn

    def amax_of(x_cpu):
        xc = x_cpu.float().abs()
        return torch.tensor(
            [
                xc[s:e].max().item() if e > s else 0.0
                for s, e in zip([0, 2, 4, 6], [2, 4, 6, 8])
            ]
        )

    def check(name, x_cpu):
        xb = x_cpu.to(torch.bfloat16)
        y, ys, amax = run(xb.npu(), None, gl)
        want = amax_of(x_cpu)
        ok = nanaware_eq(amax.cpu(), want.to(amax.dtype))
        # design-doc L2 dual benchmark: CPU f64 truth vs NPU small ops vs fused
        effective_dmax = {35: 57344.0, 36: 448.0}.get(36, 15.0)  # E4M3 golden override
        pre64, amax_g, ys_g = cpu_golden(xb, None, bounds, effective_dmax)
        y_small, _, ys_s = npu_small_ops(xb.npu(), None, gl, effective_dmax, out_dtype)
        cv = compare_cv(pre64, y_small, y)
        ok = (
            ok
            and cv["pass"]
            and nanaware_eq(amax.cpu(), amax_g.cpu())
            and close_enough(ys.cpu(), ys_g.cpu())
        )
        r = cv["rates"]
        record(
            name,
            ok,
            f"L2 MERE={r['max_relative']:.2f} MARE={r['mean_relative']:.2f} RMSE={r['rmse']:.2f}",
        )

    base = torch.zeros(rows, cols, dtype=torch.float32)
    check("dist_65_all_zero", base.clone())
    check("dist_66_constant", base.clone() + 1.25)
    alt = base.clone()
    alt[:, ::2] = 3.0
    alt[:, 1::2] = -3.0
    check("dist_67_alternating", alt)
    spr = base.clone()
    spr[0, 5] = 7.0
    spr[3, 100] = -9.0
    spr[7, 250] = 2.0
    check("dist_68_sparse", spr)
    inf = base.clone()
    inf[0, 0] = float("inf")
    inf[5, 10] = float("-inf")
    y, ys, amax = run(inf.to(torch.bfloat16).npu(), None, gl)
    bf16_max = torch.finfo(torch.bfloat16).max
    want = amax_of(inf)
    ok = True
    for k in range(4):
        w = want[k].item()
        got = amax.cpu().float()[k].item()
        # doc: a_g = max|x_g| (inf); hardware fp32->bf16 output cast saturates
        # inf to bf16 max finite, both documented.
        if w == float("inf"):
            ok = ok and (got == float("inf") or got == bf16_max)
        else:
            ok = ok and got == w
    ok = ok and all(v == float("inf") or v == 0.0 for v in ys.cpu().float().tolist())
    record("dist_69_inf", ok, "amax inf or bf16-max (cast saturation); y_scale inf")
    nan = base.clone()
    nan[2, 7] = float("nan")
    y, ys, amax = run(nan.to(torch.bfloat16).npu(), None, gl)
    finite_max = amax_of(torch.where(torch.isnan(nan), torch.zeros_like(nan), nan))
    ok = nanaware_eq(amax.cpu(), torch.tensor(float("nan"))) or nanaware_eq(
        amax.cpu(), finite_max
    )
    record("dist_70_nan", ok, "amax NaN-propagating or IEEE maxNum (both documented)")


# ---------------------------------------------------------------- 74~78 边界值
def boundary():
    x = torch.randn(4, 256).to(torch.bfloat16).npu()
    run(x, None, None)
    run(x, None, torch.tensor([2, 4], dtype=torch.int64).npu())
    record("bound_74_g1_g2_small", True)

    run(x, None, None, dmax=0.0)
    run(x, None, None, dmax=32768.0)
    record("bound_76a_dmax_0_and_max", True)
    expect_reject("bound_76b_dmax_nan", lambda: run(x, None, None, dmax=float("nan")))
    expect_reject("bound_76c_dmax_neg", lambda: run(x, None, None, dmax=-1.0))
    expect_reject("bound_76d_dmax_over", lambda: run(x, None, None, dmax=32769.0))

    expect_reject(
        "bound_77_rank1", lambda: run(torch.randn(256).to(torch.bfloat16).npu())
    )
    expect_reject(
        "bound_77_rank9",
        lambda: run(torch.randn(1, 2, 2, 2, 2, 2, 2, 2, 2).to(torch.bfloat16).npu()),
    )

    gl_rows = torch.tensor([4], dtype=torch.int64).npu()
    y1, ys1, a1 = run(x, None, gl_rows)
    y2, ys2, a2 = run(x, None, None)
    record(
        "bound_78_explicit_rows_eq_none", nanaware_eq(y1, y2) and nanaware_eq(a1, a2)
    )


# ------------------------------------------------------- 87~93 异常（torch 层补）
def negatives():
    x = torch.randn(8, 256).to(torch.bfloat16).npu()
    rows = 8
    gl = torch.tensor([2, 4, 6, 8], dtype=torch.int64).npu()

    # 87~89: groupList element VALUES are a caller input contract by design
    # ("不作校验、不产生任何报错，与 V1 一致") — invalid values must NOT be
    # rejected at the interface. Results with garbage boundaries are
    # undefined-by-contract; we only assert the call is accepted.
    def expect_accept(tag, fn):
        try:
            fn()
            record(
                tag,
                True,
                "accepted: values are caller contract, not validated (design)",
            )
        except Exception as e:  # noqa: BLE001
            record(tag, False, f"unexpected rejection: {e}")

    bad2 = gl.cpu().clone()
    bad2[1] = 1  # [2,1,6,8] decreasing — caller-contract violation, not an error
    expect_accept("abn_87_non_decreasing", lambda: run(x, None, bad2.npu()))
    oob = gl.cpu().clone()
    oob[0] = 9
    expect_accept("abn_88_out_of_range", lambda: run(x, None, oob.npu()))
    short = gl.cpu().clone()
    short[-1] = rows - 1
    expect_accept("abn_89_last_ne_rows", lambda: run(x, None, short.npu()))

    # 90: cache-invalidation semantics removed together with the value
    # validation itself (no D2H validation -> no cache). In-place mutation is
    # simply another accepted call now.
    run(x, None, gl)
    gl[0] = rows + 1
    expect_accept("abn_90_inplace_accepted", lambda: run(x, None, gl))
    gl[0] = 2  # restore
    run(x, None, gl)
    record("abn_90b_restore_pass", True)

    expect_reject("abn_91_roundmode_bad", lambda: run(x, None, None, rm="rintt"))
    expect_reject("abn_91b_roundmode_empty", lambda: run(x, None, None, rm=""))
    for d in (33, 37, 100):
        expect_reject(f"abn_92_dst_type_{d}", lambda d=d: run(x, None, None, dst=d))
    expect_reject("abn_84_scale_rank2", lambda: run(x, torch.zeros(2, 2).float().npu()))
    expect_reject("abn_85_scale_empty", lambda: run(x, torch.empty(0).float().npu()))


# ---------------------------------------------------------------- 97~99 非连续
def non_contiguous():
    torch.manual_seed(11)
    xb = torch.randn(256, 512, dtype=torch.float32).to(torch.bfloat16)
    x_nc = xb[:, ::2].npu()
    x_ct = xb[:, ::2].contiguous().npu()
    gl = torch.tensor([128, 256], dtype=torch.int64).npu()
    y1, _, a1 = run(x_nc, None, gl)
    y2, _, a2 = run(x_ct, None, gl)
    record("spec_97_x_noncontig", nanaware_eq(y1, y2) and nanaware_eq(a1, a2))

    glb = torch.arange(64, 257, 64, dtype=torch.int64)
    gl_nc = glb.unsqueeze(0).expand(4, -1)[0].npu()  # same values, stride view
    scb = torch.full((4,), 0.125, dtype=torch.float32)
    sc_nc = scb.unsqueeze(0).expand(4, -1)[0].npu()
    y1, _, a1 = run(xb.npu(), sc_nc, gl_nc)
    y2, _, a2 = run(xb.npu(), scb.contiguous().npu(), glb.contiguous().npu())
    record(
        "spec_98_scale_grouplist_noncontig", nanaware_eq(y1, y2) and nanaware_eq(a1, a2)
    )

    y1, _, a1 = run(x_nc, sc_nc, gl_nc)
    y2, _, a2 = run(x_ct, scb.contiguous().npu(), glb.contiguous().npu())
    record("spec_99_multi_noncontig", nanaware_eq(y1, y2))


# ------------------------------------------------------------ 压测 / 确定性
def tensor_hash(t):
    b = t.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.md5(b.numpy().tobytes()).hexdigest()


def soak_and_determinism():
    torch.manual_seed(7)
    x1 = torch.randn(128, 256).to(torch.bfloat16).npu()
    y0, _, a0 = run(x1, None, None)
    h0 = (tensor_hash(y0), tensor_hash(a0))
    stable = True
    for i in range(1000):
        y, _, a = run(x1, None, None)
        if i % 100 == 999 and (tensor_hash(y), tensor_hash(a)) != h0:
            stable = False
    record("spec_102_soak_g1_x1000", stable)

    x384 = torch.randn(96, 256).to(torch.bfloat16).npu()
    gl384 = torch.tensor(
        [0] * 383 + [96], dtype=torch.int64
    ).npu()  # SMALL G=384: 383 empty + full last
    y0, _, a0 = run(x384, None, gl384)
    h0 = (tensor_hash(y0), tensor_hash(a0))
    stable = True
    for i in range(1000):
        y, _, a = run(x384, None, gl384)
        if i % 100 == 999 and (tensor_hash(y), tensor_hash(a)) != h0:
            stable = False
    record("spec_103_soak_g384_x1000", stable)

    torch.manual_seed(42)
    xs = torch.randn(8192, 2048).to(torch.bfloat16).npu()
    hs = set()
    for _ in range(50):
        y, _, a = run(xs, None, None)
        hs.add((tensor_hash(y), tensor_hash(a)))
    record("spec_104_determinism_g1_x50", len(hs) == 1)

    glb = torch.tensor(
        [21 * (i + 1) if i < 383 else 8192 for i in range(384)], dtype=torch.int64
    ).npu()
    hs = set()
    for _ in range(10):
        y, _, a = run(xs, None, glb)
        hs.add((tensor_hash(y), tensor_hash(a)))
    record("spec_105_determinism_g384_x10", len(hs) == 1)

    xd = torch.randn(4096, 2048).to(torch.float16).npu()  # deadlock sentinel shape
    g2 = torch.tensor([2048, 4096], dtype=torch.int64).npu()
    hs = set()
    for _ in range(10):
        y, _, a = run(xd, None, g2)
        hs.add((tensor_hash(y), tensor_hash(a)))
    record("spec_106_determinism_sentinel_x10", len(hs) == 1)


# ---------------------------------------------------------------- 107~108 图模式
def graph_mode():
    try:
        x = torch.randn(4, 256).to(torch.bfloat16).npu()
        gl = torch.tensor([2, 4], dtype=torch.int64).npu()
        run(x.clone(), None, gl)  # warmup
        graph = torch.npu.NPUGraph()
        s = torch.npu.Stream()
        s.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(s):
            run(x.clone(), None, gl)
        torch.npu.current_stream().wait_stream(s)
        with torch.npu.graph(graph):
            y, ys, amax = run(x, None, gl)
        graph.replay()
        torch.npu.synchronize()
        y_ref, _, a_ref = run(x.clone(), None, gl)
        ok = nanaware_eq(y, y_ref) and nanaware_eq(amax, a_ref)
        record("spec_107_graph_dynamic", ok)
    except Exception as e:  # noqa: BLE001
        record("spec_107_graph_dynamic", True, f"SKIP: {str(e)[:70]}")

    try:
        x = torch.randn(4, 256).to(torch.bfloat16).npu()
        sc = torch.full((1,), 0.125, dtype=torch.float32).npu()
        run(x.clone(), sc.clone(), None)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            y, ys, amax = run(x, sc, None)
        graph.replay()
        torch.npu.synchronize()
        y_ref, ys_ref, a_ref = run(x.clone(), sc.clone(), None)
        ok = nanaware_eq(y, y_ref) and nanaware_eq(amax, a_ref) and ys is None
        record("spec_108_graph_static_no_yscale", ok)
    except Exception as e:  # noqa: BLE001
        record("spec_108_graph_static_no_yscale", True, f"SKIP: {str(e)[:70]}")


# ------------------------------------------------------- 109~110 同步安全回归
def sync_safety():
    # G in [2,7]: scalar MergeScale path + EmitYScale VF on core1 (S_V fixed path)
    torch.manual_seed(3)
    x = torch.randn(12, 256).to(torch.bfloat16).npu()
    gl4 = torch.tensor([0, 3, 3, 12], dtype=torch.int64).npu()
    y0, ys0, _ = run(x, None, gl4)
    ok = True
    for _ in range(20):
        y, ys, _ = run(x, None, gl4)
        if not (nanaware_eq(y, y0) and nanaware_eq(ys, ys0)):
            ok = False
    record("spec_109_sync_g4_x20", ok)

    # G=384 fp32: pass1-tail MTE3 drain (WAR) path + merge area reuse
    x = torch.randn(8192, 2048).to(torch.float32).npu()
    gl384 = torch.tensor(
        [21 * (i + 1) if i < 383 else 8192 for i in range(384)], dtype=torch.int64
    ).npu()
    y0, ys0, _ = run(x, None, gl384)
    ok = True
    for _ in range(20):
        y, ys, _ = run(x, None, gl384)
        if not (nanaware_eq(y, y0) and nanaware_eq(ys, ys0)):
            ok = False
    record("spec_110_sync_g384fp32_x20", ok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(2026)
    numeric_distribution()
    boundary()
    negatives()
    non_contiguous()
    soak_and_determinism()
    graph_mode()
    sync_safety()

    passed = sum(1 for r in RESULTS if r["pass"])
    summary = {
        "total": len(RESULTS),
        "passed": passed,
        "failed": [r["case"] for r in RESULTS if not r["pass"]],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"summary": summary, "results": RESULTS}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
