# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify torch foreach_clamp_max inplace/outplace overloads on NPU.

torch._foreach_clamp_max maps to the ForeachMinimum* family:
  Scalar    -> aclnnForeachMinimumScalar / aclnnForeachMinimumScalarV2
  ScalarList-> aclnnForeachMinimumScalarList
  List      -> aclnnForeachMinimumList

Note: op-plugin routes to the foreach aclnn only for contiguous tensors.
Non-contiguous inputs fail can_use_fast_route and fall back to per-tensor
aclnnClampMax; the scalar overload is also gated by SoC version. This script
therefore validates torch-level correctness, while the aclnn-level
non-contiguous support is verified by the operator UT/direct aclnn test.

Run from the repository root:
python foreach/foreach_minimum_scalar_list/examples/test_torch_foreach_clamp_max.py
"""

import torch


def make_views(device, dtype, noncontig):
    if dtype == torch.int32:
        b1 = torch.randint(-100, 100, (4, 8), dtype=dtype, device=device)
        b2 = torch.randint(-100, 100, (4, 8), dtype=dtype, device=device)
        other = torch.randint(-100, 100, (4, 8), dtype=dtype, device=device)
        other2 = torch.randint(-100, 100, (4, 8), dtype=dtype, device=device)
    else:
        b1 = torch.randn(4, 8, dtype=dtype, device=device)
        b2 = torch.randn(4, 8, dtype=dtype, device=device)
        other = torch.randn(4, 8, dtype=dtype, device=device)
        other2 = torch.randn(4, 8, dtype=dtype, device=device)
    if noncontig:
        return b1[:, ::2], b2[:, ::2], other[:, ::2], other2[:, ::2]
    return b1, b2, other, other2


def run(kind, inplace, dtype, noncontig, atol):
    tag = "inplace" if inplace else "outplace"
    layout = "noncontig" if noncontig else "contig"
    print(f"RUN  {kind:10s} {tag:8s} {str(dtype):16s} {layout}", flush=True)
    dev = "npu"
    x1, x2, other, other2 = make_views(dev, dtype, noncontig)
    xs = [x1, x2]
    if noncontig:
        assert all(not t.is_contiguous() for t in xs)

    cpu_x1 = x1.detach().cpu().clone()
    cpu_x2 = x2.detach().cpu().clone()
    cpu_other = other.detach().cpu().clone()
    cpu_other2 = other2.detach().cpu().clone()
    cpu_xs = [cpu_x1, cpu_x2]

    if kind == "scalar":
        arg = 0.1 if dtype != torch.int32 else 7
        arg_cpu = arg
    elif kind == "scalarlist":
        arg = [0.1, -0.2] if dtype != torch.int32 else [7, -3]
        arg_cpu = arg
    else:
        arg = [other, other2]
        arg_cpu = [cpu_other, cpu_other2]

    if inplace:
        torch._foreach_clamp_max_(xs, arg)
        torch._foreach_clamp_max_(cpu_xs, arg_cpu)
        actual = xs
        expected = cpu_xs
    else:
        actual = torch._foreach_clamp_max(xs, arg)
        expected = torch._foreach_clamp_max(cpu_xs, arg_cpu)

    for i, (a, e) in enumerate(zip(actual, expected)):
        a_cpu = a.cpu()
        if atol == 0:
            torch.testing.assert_close(a_cpu, e, rtol=0, atol=0)
        else:
            torch.testing.assert_close(a_cpu, e, rtol=0, atol=atol)
    tag = "inplace" if inplace else "outplace"
    layout = "noncontig" if noncontig else "contig"
    print(f"PASS {kind:10s} {tag:8s} {str(dtype):16s} {layout}")


def main():
    torch.npu.set_device(0)
    for dtype, atol in [
        (torch.float32, 1e-6),
        (torch.float16, 1e-3),
        (torch.bfloat16, 1e-2),
        (torch.int32, 0),
    ]:
        for kind in ("scalar", "scalarlist", "list"):
            for inplace in (False, True):
                for noncontig in (False, True):
                    run(kind, inplace, dtype, noncontig, atol)
    print("ALL torch foreach_clamp_max variants passed")


if __name__ == "__main__":
    main()
