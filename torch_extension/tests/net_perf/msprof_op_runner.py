#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""msprof op 采集脚本：运行 situ_glu / situ_glu_grad 自定义算子。
用例: shape=[112048, 6144], dtype=bfloat16, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True
"""

import os
import sys

import torch
import torch_npu
import cann_ops_nn


def main():
    shape = (112048, 6144)
    dtype = torch.bfloat16
    device = torch.device("npu:0")

    x = torch.randn(shape, dtype=torch.float32, device="cpu").to(dtype).to(device)
    y_shape = (shape[0], shape[1] // 2)
    grad_y = torch.randn(y_shape, dtype=torch.float32, device="cpu").to(dtype).to(device)

    warmup = 5
    active = 10

    for _ in range(warmup):
        _ = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True)
        _ = torch.ops.cann_ops_nn.situ_glu_grad(grad_y, x, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True)
    torch.npu.synchronize()

    for _ in range(active):
        out = torch.ops.cann_ops_nn.situ_glu(x, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True)
        g = torch.ops.cann_ops_nn.situ_glu_grad(grad_y, x, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True)
    torch.npu.synchronize()

    print(f"[msprof_op_runner] forward out={tuple(out.shape)} backward grad={tuple(g.shape)} done")


if __name__ == "__main__":
    main()
