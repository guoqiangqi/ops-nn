#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import ast
import csv
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn

import cann_ops_nn  # noqa: F401
import torchair
from torchair.configs.compiler_config import CompilerConfig


class CannOpsNnAvgPool3DGradGraph(nn.Module):
    def forward(
        self,
        grad_output,
        self_tensor,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    ):
        return torch.ops.cann_ops_nn.avg_pool3d_backward(
            grad_output,
            self_tensor,
            list(kernel_size),
            list(stride),
            list(padding),
            ceil_mode,
            count_include_pad,
            divisor_override,
        )


def build_golden(
    grad_output,
    self_tensor,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
):
    orig_dtype = grad_output.dtype
    # 对标 torch：divisor_override=0 表示默认（不覆盖），传给 aten 用 None，
    # 否则触发 "divisor must be not zero"
    divisor = None if (divisor_override or 0) == 0 else int(divisor_override)
    out = torch.ops.aten.avg_pool3d_backward(
        grad_output.float(),
        self_tensor.float(),
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor,
    )
    return out.to(orig_dtype)


def parse_case(row):
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes_str = ast.literal_eval(row["tensor_dtypes"])
    attrs = ast.literal_eval(row["attributes"])
    dtypes = [getattr(torch, d) for d in dtypes_str]
    return shapes, dtypes, attrs


def is_5d_case(shapes):
    """Check if both grad_output and self are 5D (NCDHW)."""
    grad_shape, self_shape = shapes
    return len(grad_shape) == 5 and len(self_shape) == 5


def run_case(case_name, shapes, dtypes, attrs, compiled_model, device):
    grad_shape, self_shape = shapes
    grad_dtype, self_dtype = dtypes
    # CPU 生成输入（避免 NPU 上触发 aclnnInplaceNormal）
    grad_output_cpu = torch.randn(*grad_shape, dtype=grad_dtype)
    self_tensor_cpu = torch.randn(*self_shape, dtype=self_dtype)

    # 仅被测算子转到 NPU
    grad_output = grad_output_cpu.to(device)
    self_tensor = self_tensor_cpu.to(device)

    kernel_size = attrs["kernel_size"]
    stride = attrs["stride"]
    padding = attrs["padding"]
    ceil_mode = attrs["ceil_mode"]
    count_include_pad = attrs["count_include_pad"]
    divisor_override = attrs["divisor_override"]

    graph_out = compiled_model(
        grad_output,
        self_tensor,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    # golden 直接用 CPU 输入，不经过 NPU
    golden_out = build_golden(
        grad_output_cpu,
        self_tensor_cpu,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

    graph_np = graph_out.float().cpu().numpy()
    golden_np = golden_out.float().numpy()
    max_diff = np.max(np.abs(graph_np - golden_np))
    return max_diff


def main():
    csv_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else ("./avg_pool3d_grad/st/arch35/ttk_e2e_avg_pool3_d_grad_opsnn_st.csv")
    )

    device = torch.device("npu:0")
    config = CompilerConfig()
    backend = torchair.get_npu_backend(compiler_config=config)

    # 提高 recompile limit，避免不同 shape 累积触发 dynamo 重新编译上限
    # 否则超过 limit 后 dynamo 会放弃图模式走 eager fallback，
    # 而本算子无 eager 实现，会报 "npu不支持 fallback到cpu"
    torch._dynamo.config.recompile_limit = 1000000

    model = CannOpsNnAvgPool3DGradGraph().to(device)
    compiled_model = torch.compile(
        model, fullgraph=False, backend=backend, dynamic=False
    )

    # 固定随机种子，确保每次运行结果可复现
    torch.manual_seed(42)

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    passed, failed, errors, skipped = 0, 0, 0, 0
    for row in rows:
        name = row["testcase_name"]
        try:
            shapes, dtypes, attrs = parse_case(row)
            # if not is_5d_case(shapes):
            #     skipped += 1
            #     print(f"SKIP  {name}  (4D shape not supported by GE AvgPool3DGrad)")
            #     continue

            max_diff = run_case(name, shapes, dtypes, attrs, compiled_model, device)
            tol = 0.004 if "bfloat16" in row["tensor_dtypes"] else 0.001
            if max_diff <= tol:
                passed += 1
                print(f"PASS  {name}  max_diff={max_diff:.6f}")
            else:
                failed += 1
                print(f"FAIL  {name}  max_diff={max_diff:.6f}  tol={tol}")
        except Exception:
            errors += 1
            print(f"ERROR {name}")
            traceback.print_exc()

    print(
        f"\nTotal: {len(rows)}  Passed: {passed}  Failed: {failed}  Errors: {errors}  Skipped: {skipped}"
    )


if __name__ == "__main__":
    main()
