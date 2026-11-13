# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BMN output with MBK A, NBK B and a shared FP32 bias on DAV_3510."""

import torch
import cann_ops_nn


def main():
    batch, m, k, n = 512, 17, 32, 16
    a = (torch.arange(batch * m * k).reshape(batch, m, k) % 5 - 2).half() / 8
    b = (torch.arange(batch * k * n).reshape(batch, k, n) % 7 - 3).half() / 8
    bias = (torch.arange(n, dtype=torch.float32) - n // 2).reshape(1, n) / 8
    x1 = a.transpose(0, 1).contiguous().npu()
    # Preserve the (B,N,K) view over NBK storage; strides are (K,B*K,1).
    x2 = b.permute(2, 0, 1).contiguous().npu().transpose(0, 1)
    y = cann_ops_nn.transpose_batch_mat_mul(
        x1, x2, bias=bias.npu(), perm_x1=[1, 0, 2], perm_x2=[0, 2, 1], perm_y=[0, 1, 2]
    )
    reference = (a.double() @ b.double() + bias.double()).half()
    torch.testing.assert_close(y.cpu(), reference, rtol=0, atol=0)
    print(f"PASS: output shape={tuple(y.shape)}")


if __name__ == "__main__":
    main()
