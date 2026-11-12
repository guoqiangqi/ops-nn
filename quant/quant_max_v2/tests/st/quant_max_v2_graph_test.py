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
"""QuantMaxV2 入图（TorchAir GE backend）验证脚本。

参考 executor_swiglu_backward_group_quant_with_dual_axis_ge.py 的写法：
torch.compile(backend="npu", fullgraph=True) 把 quant_max 编译进 GE 图。

逐例验证：
  1) 入图结果与 eager 逐位一致（y / amax / y_scale）；
  2) amax 与 CPU FP64 golden 一致（各组 |x| 最大值）；
  3) 可选 --bench：eager vs graph 端到端时延（含 host 下发，sync 计时）；
  4) 可选 --dynamic：dynamic=True 一次编译，两个不同 T 复用同图。

用法：
  python qmv2_graph_test.py                 # 全场景功能验证
  python qmv2_graph_test.py --bench         # 加时延对比
  python qmv2_graph_test.py --dynamic       # 动态 shape 图
"""

import argparse
import importlib
import os
import sys
import time
import traceback

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

_QUANT_DIR = "/data2/l00607934/ops-nn-gqmv2/torch_extension/cann_ops_nn/ops/quant"
_OPD = (
    "quant_max_v2"
    if os.path.isdir(os.path.join(_QUANT_DIR, "quant_max_v2"))
    else "grouped_quant_max_v2"
)
_wrap = importlib.import_module(f"cann_ops_nn_custom.ops.quant.{_OPD}.{_OPD}")
quant_max = _wrap.quant_max
# 入图必须走注册后的 custom op（torch.ops.cann_ops_nn.quant_max）：Python 包装层内含 JIT
# 构建（_builder.load），dynamo 无法追踪。此处先 eager 预热一次完成构建与注册。
_OP = torch.ops.cann_ops_nn.quant_max

# TorchAir 自动 converter 按「tensor 输入个数 == GE 算子输入个数」匹配，而 None 可选输入不会
# 进入 FX 节点的 tensor 列表（scale/group_list 缺省时只剩 x），故必须注册手工 converter，
# 用 ge.custom_op 显式传可选输入（None 即 GE optional 缺省）。
from torch_npu.dynamo.torchair import register_fx_node_ge_converter  # noqa: E402
from torch_npu.dynamo.torchair import ge as tng  # noqa: E402


@register_fx_node_ge_converter(torch.ops.cann_ops_nn.quant_max.default)
def _quant_max_ge_converter(
    x, scale=None, group_list=None, *, round_mode, dst_type, dst_type_max=15.0
):
    """torch 节点 -> GE QuantMaxV2 节点：可选输入按 None 透传（GE optional 缺省）。

    入参签名与被转换算子一致（TorchAir 直接以算子实参调用 converter）。
    """
    return tng.custom_op(
        "QuantMaxV2", x, scale, group_list, round_mode, dst_type, dst_type_max
    )


def cumsum_groups(rows, groups, weights=None):
    if weights is None:
        return [((i + 1) * rows) // groups for i in range(groups)]
    total = sum(weights)
    acc, out = 0, []
    for w in weights:
        acc += w
        out.append(acc * rows // total)
    out[-1] = rows
    return out


class QuantMaxGraphModule(torch.nn.Module):
    """固定契约的入图模块：模式/属性在编译期固化，张量走 forward。"""

    def __init__(self, round_mode, dst_type, dst_type_max=15.0):
        super().__init__()
        self.round_mode = round_mode
        self.dst_type = dst_type
        self.dst_type_max = dst_type_max

    def forward(self, x, scale, group_list):
        return _OP(
            x,
            scale,
            group_list,
            round_mode=self.round_mode,
            dst_type=self.dst_type,
            dst_type_max=self.dst_type_max,
        )


def build_case(
    name, rows, groups=None, static=False, dtype=torch.bfloat16, dst=34, cols=2048
):
    g = torch.Generator(device="cpu").manual_seed(20261112)
    x = (torch.randn((rows, cols), generator=g) * 2).to(dtype).to("npu:0")
    if groups:
        weights = [((i * 37) % 91) + 3 for i in range(groups)]
        bounds = cumsum_groups(rows, groups, weights)
        gl = torch.tensor(bounds, dtype=torch.int64, device="npu:0")
    else:
        gl = None
    if static:
        n = groups if groups else 1
        scale = torch.full((n,), 0.125, dtype=torch.float32, device="npu:0")
    else:
        scale = None
    return {
        "name": name,
        "x": x,
        "scale": scale,
        "group_list": gl,
        "groups": groups or 1,
        "static": static,
        "dst": dst,
        "dtype": dtype,
        "rows": rows,
    }


def cpu_amax_expect(case):
    x = case["x"].detach().float().cpu()
    ends = (
        case["group_list"].cpu().tolist()
        if case["group_list"] is not None
        else [case["rows"]]
    )
    out, start = [], 0
    for e in ends:
        seg = x[start:e].abs()
        out.append(float(seg.max()) if seg.numel() else 0.0)
        start = e
    return out


def run_eager(case):
    return _OP(
        case["x"],
        case["scale"],
        case["group_list"],
        round_mode="round" if case["dst"] == 34 else "rint",
        dst_type=case["dst"],
        dst_type_max=15.0,
    )


def compare(tag, got, ref):
    names = ("y", "y_scale", "amax")
    ok = True
    for i, nm in enumerate(names):
        a, b = got[i], ref[i]
        if a is None and b is None:
            print(f"  {tag}.{nm}: both None")
            continue
        if (a is None) != (b is None):
            print(f"  {tag}.{nm}: MISMATCH None-ness {a is None} vs {b is None}")
            ok = False
            continue
        if a.shape != b.shape:
            print(f"  {tag}.{nm}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            ok = False
            continue
        if a.numel() == 0:
            print(f"  {tag}.{nm}: empty placeholder ok")
            continue
        # 统一按字节视图比较（任意 dtype 可 view 到 uint8；bf16 不能 view 成 int32）。
        bit = bool(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        print(f"  {tag}.{nm}: bit_equal={bit}")
        ok = ok and bit
    return ok


def run_case(case, dynamic, bench, compile_dynamic_rows=None):
    print(
        f"\n=== case {case['name']} rows={case['rows']} groups={case['groups']} static={case['static']} "
        f"dtype={case['dtype']} dst={case['dst']} dynamic={dynamic}"
    )
    model = (
        QuantMaxGraphModule("round" if case["dst"] == 34 else "rint", case["dst"])
        .eval()
        .npu()
    )
    torch._dynamo.reset()
    compiled = torch.compile(model, backend="npu", dynamic=dynamic, fullgraph=True)
    with torch.no_grad():
        graph_out = compiled(case["x"], case["scale"], case["group_list"])
    torch.npu.synchronize()
    eager_out = run_eager(case)

    ok = compare("graph_vs_eager", graph_out, eager_out)
    exp = cpu_amax_expect(case)
    got_amax = graph_out[2].detach().float().cpu().tolist()
    # amax 是 x dtype 的精确最大值：bf16/fp32 下应与 fp64 golden 的数在 x dtype 上可表示一致
    amax_ok = all(
        abs(float(a) - float(b)) <= max(1e-6, abs(float(b)) * 1e-6)
        for a, b in zip(got_amax, exp)
    )
    print(f"  graph amax vs fp64 golden: {'OK' if amax_ok else 'MISMATCH'}")

    if case["static"]:
        ys = graph_out[1]
        print(f"  static y_scale placeholder: shape={tuple(ys.shape)} (expect [0])")

    if dynamic and compile_dynamic_rows:
        x2 = (
            torch.randn(
                (compile_dynamic_rows, case["x"].shape[1]),
                dtype=case["dtype"],
                device="npu:0",
            )
            * 2
        )
        gl2 = None
        if case["group_list"] is not None:
            gl2 = torch.tensor(
                cumsum_groups(compile_dynamic_rows, case["groups"]),
                dtype=torch.int64,
                device="npu:0",
            )
        with torch.no_grad():
            out2 = compiled(x2, case["scale"], gl2)
        torch.npu.synchronize()
        e2 = _OP(
            x2,
            case["scale"],
            gl2,
            round_mode="round" if case["dst"] == 34 else "rint",
            dst_type=case["dst"],
            dst_type_max=15.0,
        )
        ok2 = compare("graph_vs_eager_T2", out2, e2)
        print(
            f"  dynamic-shape reuse T={compile_dynamic_rows}: {'OK' if ok2 else 'MISMATCH'}"
        )
        ok = ok and ok2

    if bench:

        def timed(fn, iters=50):
            for _ in range(10):
                fn()
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        with torch.no_grad():
            te = timed(
                lambda: _OP(
                    case["x"],
                    case["scale"],
                    case["group_list"],
                    round_mode="round" if case["dst"] == 34 else "rint",
                    dst_type=case["dst"],
                    dst_type_max=15.0,
                )
            )
            tg = timed(lambda: compiled(case["x"], case["scale"], case["group_list"]))
        print(
            f"  e2e us/call: eager={te:.1f} graph={tg:.1f} ({(tg - te) / te * 100:+.1f}%)"
        )

    return ok


def run_aclgraph(case):
    """aclgraph 捕获/重放路径：torch.npu.graph 捕获 quant_max 的 kernel 下发，重放免 host 组图开销。"""
    print("=== aclgraph " + case["name"])
    static_x = case["x"].clone()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, ys, amax = _OP(
            static_x,
            case["scale"],
            case["group_list"],
            round_mode="round" if case["dst"] == 34 else "rint",
            dst_type=case["dst"],
            dst_type_max=15.0,
        )
    torch.npu.synchronize()
    # 采集期输出不保证可读（流处于捕获态），必须重放一次后再与 eager 对比。
    graph.replay()
    torch.npu.synchronize()
    ref = run_eager(case)
    ok = compare("aclgraph_replay1_vs_eager", (y, ys, amax), ref)

    # 换输入后重放：结果应随输入更新（验证图不是常量折叠）
    static_x.mul_(1.5)
    graph.replay()
    torch.npu.synchronize()
    ref2 = run_eager(
        {
            "x": static_x,
            "scale": case["scale"],
            "group_list": case["group_list"],
            "groups": case["groups"],
            "static": case["static"],
            "dst": case["dst"],
            "dtype": case["dtype"],
            "rows": case["rows"],
        }
    )
    ok2 = compare("aclgraph_replay_vs_eager", (y, ys, amax), ref2)
    print(f"  aclgraph capture+replay: {'OK' if (ok and ok2) else 'MISMATCH'}")

    def timed(fn, iters=50):
        for _ in range(10):
            fn()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        return (time.perf_counter() - t0) / iters * 1e6

    te = timed(
        lambda: _OP(
            static_x,
            case["scale"],
            case["group_list"],
            round_mode="round" if case["dst"] == 34 else "rint",
            dst_type=case["dst"],
            dst_type_max=15.0,
        )
    )
    tg = timed(lambda: graph.replay())
    print(
        f"  e2e us/call: eager={te:.1f} replay={tg:.1f} ({(tg - te) / te * 100:+.1f}%)"
    )
    return ok and ok2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--aclgraph", action="store_true")
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    torch.npu.set_device(0)
    # 预热：完成 JIT 构建与 op 注册；入图走 torch.ops.cann_ops_nn.quant_max。
    _warm = (torch.randn((256, 2048)) * 2).to(torch.bfloat16).npu()
    quant_max(_warm, None, None, round_mode="round", dst_type=34, dst_type_max=15.0)
    torch.npu.synchronize()
    print("[warmup] op registered:", _OP.default._schema)
    cases = [
        build_case("dyn_tensor_bf16", 8192, None, static=False),
        build_case("dyn_group48_bf16", 8192, 48, static=False),
        build_case("sta_group48_bf16", 8192, 48, static=True),
        build_case("sta_tensor_bf16", 8192, None, static=True),
        build_case("dyn_group384_fp32", 8192, 384, static=False, dtype=torch.float32),
        build_case("dyn_group48_e4m3", 8192, 48, static=False, dst=36),
    ]
    if args.only:
        cases = [c for c in cases if args.only in c["name"]]

    results = {}
    for case in cases:
        if args.aclgraph:
            try:
                results[case["name"]] = run_aclgraph(case)
            except Exception as exc:  # noqa: BLE001
                results[case["name"]] = False
                print(f"  EXCEPTION {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=6)
            continue
        try:
            results[case["name"]] = run_case(
                case,
                args.dynamic,
                args.bench,
                compile_dynamic_rows=4096 if args.dynamic else None,
            )
        except Exception as exc:  # noqa: BLE001 - per-case isolation
            results[case["name"]] = False
            print(f"  EXCEPTION {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=6)
    print("\n=== SUMMARY")
    for k, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
