#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the installed SwigluGroupGrad Torch adapter on an Ascend host.

Run this after installing both the CANN package containing SwigluGroupGrad and
the cann_ops_nn wheel.  The script intentionally imports only installed Python
packages; it does not add an ops-nn source checkout to PYTHONPATH.
"""

import argparse
import os
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cann-root",
        default=os.environ.get("ASCEND_HOME_PATH", ""),
        help="Installed CANN root. Defaults to ASCEND_HOME_PATH.",
    )
    parser.add_argument("--skip-graph", action="store_true", help="Do not run the torchair graph test.")
    return parser.parse_args()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_installation(cann_root):
    require(cann_root, "Set ASCEND_HOME_PATH or pass --cann-root <installed CANN directory>.")
    root = Path(cann_root).resolve()
    header = root / "include" / "aclnnop" / "aclnn_swiglu_group_grad.h"
    opapi_lib = root / "lib64" / "libopapi_nn.so"
    require(header.is_file(), f"Missing installed ACLNN header: {header}")
    require(opapi_lib.is_file(), f"Missing installed opapi library: {opapi_lib}")
    print(f"[PASS] CANN installation: {root}")


def reference(torch, grad_y, x, weight=None, y_origin=None, group_index=None, clamp_limit=0.0):
    grad_y_f = grad_y.float()
    x_f = x.float()
    hidden = x_f.shape[-1] // 2
    gate, up = x_f[..., :hidden], x_f[..., hidden:]

    if clamp_limit > 0:
        gate_tilde = torch.minimum(gate, torch.tensor(float(clamp_limit), device=gate.device))
        up_tilde = torch.clamp(up, -float(clamp_limit), float(clamp_limit))
        gate_mask = (gate < float(clamp_limit)).float()
        up_mask = ((up > -float(clamp_limit)) & (up < float(clamp_limit))).float()
    else:
        gate_tilde, up_tilde = gate, up
        gate_mask, up_mask = torch.ones_like(gate), torch.ones_like(up)

    valid_rows = grad_y.shape[0]
    if group_index is not None:
        valid_rows = min(max(int(group_index.sum().item()), 0), valid_rows)
    row_mask = torch.zeros((grad_y.shape[0], 1), device=grad_y.device, dtype=torch.float32)
    row_mask[:valid_rows] = 1

    weight_f = weight.float() if weight is not None else torch.ones_like(row_mask)
    sigmoid = torch.sigmoid(gate_tilde)
    silu = gate_tilde * sigmoid
    silu_grad = sigmoid + silu - silu * sigmoid
    grad_gate = grad_y_f * silu_grad * up_tilde * weight_f * gate_mask * row_mask
    grad_up = grad_y_f * silu * weight_f * up_mask * row_mask
    grad_x = torch.cat((grad_gate, grad_up), dim=-1).to(grad_y.dtype)

    if weight is not None and y_origin is not None:
        grad_weight = (grad_y_f * y_origin.float()).sum(dim=-1, keepdim=True)
    else:
        grad_weight = torch.empty((0,), device=grad_y.device, dtype=torch.float32)
    return grad_x, grad_weight


def assert_close(torch, actual, expected, name, rtol, atol):
    if not torch.allclose(actual.float().cpu(), expected.float().cpu(), rtol=rtol, atol=atol):
        diff = (actual.float().cpu() - expected.float().cpu()).abs().max().item()
        raise AssertionError(f"{name} mismatch: max_abs_diff={diff}, rtol={rtol}, atol={atol}")


def run_meta_case(torch):
    grad_y = torch.empty((8, 16), dtype=torch.float16, device="meta")
    x = torch.empty((8, 32), dtype=torch.float16, device="meta")
    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(grad_y, x)
    require(grad_x.shape == x.shape and grad_x.dtype == grad_y.dtype, "Meta grad_x inference is incorrect.")
    require(grad_weight.shape == (0,) and grad_weight.dtype == torch.float32, "Meta grad_weight inference is incorrect.")
    print("[PASS] Meta schema and output inference")


def run_eager_cases(torch):
    device = "npu:0"
    torch.manual_seed(20260710)

    cases = [
        ("fp16_no_optional", torch.float16, None, None, None, 0.0, 1e-2, 1e-2),
        ("bf16_no_optional", torch.bfloat16, None, None, None, 0.0, 2e-2, 2e-2),
        ("fp32_weight_y_origin_clamp", torch.float32, "weight", "y_origin", None, 3.0, 1e-4, 1e-4),
        ("fp16_group_index", torch.float16, None, None, "group_index", 3.0, 1e-2, 1e-2),
    ]
    for name, dtype, has_weight, has_y_origin, has_group_index, clamp_limit, rtol, atol in cases:
        grad_y = torch.randn((8, 16), dtype=dtype, device=device)
        x = torch.randn((8, 32), dtype=dtype, device=device)
        weight = torch.rand((8, 1), dtype=torch.float32, device=device) if has_weight else None
        y_origin = torch.randn((8, 16), dtype=dtype, device=device) if has_y_origin else None
        group_index = torch.tensor([4], dtype=torch.int64, device=device) if has_group_index else None

        grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
            grad_y,
            x,
            weight=weight,
            y_origin=y_origin,
            group_index=group_index,
            clamp_limit=clamp_limit,
        )
        ref_x, ref_weight = reference(
            torch, grad_y, x, weight, y_origin, group_index, clamp_limit
        )
        assert_close(torch, grad_x, ref_x, f"{name}.grad_x", rtol, atol)
        if weight is not None and y_origin is not None:
            assert_close(torch, grad_weight, ref_weight, f"{name}.grad_weight", rtol, atol)
        else:
            require(grad_weight.numel() == 0, f"{name} should return an empty grad_weight.")
        print(f"[PASS] eager {name}")

    bad_grad_y = torch.randn((8, 16), dtype=torch.float16, device=device)
    bad_x = torch.randn((8, 31), dtype=torch.float16, device=device)
    try:
        torch.ops.cann_ops_nn.swiglu_group_backward(bad_grad_y, bad_x)
    except RuntimeError:
        print("[PASS] eager invalid-shape rejection")
    else:
        raise AssertionError("Invalid x shape was accepted.")


def run_graph_case(torch):
    try:
        import torchair
        from torchair.configs.compiler_config import CompilerConfig
    except BaseException as exc:
        print(f"[SKIP] graph test: torchair is unavailable ({type(exc).__name__}: {exc})")
        return

    device = "npu:0"
    torch.manual_seed(20260711)
    grad_y = torch.randn((8, 16), dtype=torch.float16, device=device)
    x = torch.randn((8, 32), dtype=torch.float16, device=device)
    weight = torch.rand((8, 1), dtype=torch.float32, device=device)
    y_origin = torch.randn((8, 16), dtype=torch.float16, device=device)

    class Net(torch.nn.Module):
        def forward(self, grad_y, x, weight, y_origin):
            return torch.ops.cann_ops_nn.swiglu_group_backward(
                grad_y, x, weight=weight, y_origin=y_origin, clamp_limit=3.0
            )

    eager_x, eager_weight = Net()(grad_y, x, weight, y_origin)
    config = CompilerConfig()
    config.mode = "reduce-overhead"
    compiled = torch.compile(Net(), fullgraph=True, backend=torchair.get_npu_backend(compiler_config=config))
    graph_x, graph_weight = compiled(grad_y, x, weight, y_origin)
    assert_close(torch, graph_x, eager_x, "graph.grad_x", 1e-2, 1e-2)
    assert_close(torch, graph_weight, eager_weight, "graph.grad_weight", 1e-3, 1e-3)
    print("[PASS] torchair graph conversion and execution")


def main():
    args = parse_args()
    if args.cann_root:
        os.environ["ASCEND_HOME_PATH"] = str(Path(args.cann_root).resolve())
    check_installation(os.environ.get("ASCEND_HOME_PATH", ""))

    import torch
    import torch_npu  # noqa: F401
    import cann_ops_nn  # noqa: F401

    require(hasattr(torch, "npu") and torch.npu.is_available(), "No available Ascend NPU device.")
    require(
        hasattr(torch.ops.cann_ops_nn, "swiglu_group_backward"),
        "cann_ops_nn imported, but swiglu_group_backward was not registered.",
    )
    print("[PASS] installed cann_ops_nn import and operator registration")
    run_meta_case(torch)
    run_eager_cases(torch)
    if not args.skip_graph:
        run_graph_case(torch)
    print("[PASS] installed SwigluGroupGrad Torch adapter validation completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
