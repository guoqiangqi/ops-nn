#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import torch
import torch.nn as nn
import traceback

import cann_ops_nn  # noqa: F401
import torch_npu  # noqa: F401
import torchair
from torchair.configs.compiler_config import CompilerConfig


class AvgPool3DGradGraph(nn.Module):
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
        return torch.ops.cann_ops_nn.avg_pool3_d_grad(
            grad_output,
            self_tensor,
            list(kernel_size),
            list(stride),
            list(padding),
            ceil_mode,
            count_include_pad,
            divisor_override,
        )


def main():
    print("device name:", torch_npu.npu.get_device_name())

    cases = [
        (
            "e2e_6_fp16",
            torch.float16,
            torch.float16,
            (19, 19, 1, 5, 1),
            (19, 19, 1, 15, 1),
            [1, 3, 1],
            [1, 3, 1],
            [0, 1, 0],
            False,
            False,
            4,
        ),
        (
            "e2e_7_bf16",
            torch.bfloat16,
            torch.bfloat16,
            (8, 19, 9, 2, 1),
            (8, 19, 8, 5, 1),
            [2, 5, 1],
            [1, 3, 1],
            [1, 2, 0],
            False,
            True,
            -3,
        ),
    ]

    backend = torchair.get_npu_backend(compiler_config=CompilerConfig())

    for name, gd, sd, gshape, sshape, ks, st, pad, cceil, cip, div in cases:
        print("=" * 80)
        print("=== ", name, " dtype=", gd, " ===")
        model = torch.compile(
            AvgPool3DGradGraph(), fullgraph=False, backend=backend, dynamic=False
        )
        g = torch.randn(*gshape, dtype=gd).npu()
        s = torch.randn(*sshape, dtype=sd).npu()
        try:
            out = model(g, s, ks, st, pad, cceil, cip, div)
            print("OK  out.shape=", tuple(out.shape), " out.dtype=", out.dtype)
        except Exception:
            traceback.print_exc()
        torch.npu.synchronize()


if __name__ == "__main__":
    main()
