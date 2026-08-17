#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#!/usr/bin/env python3
"""验证 eager 模式 wqbmmv2 直接消费 ND uint8 紧凑载体（绕过 preprocess）"""

import numpy as np
import torch
import torch_npu  # noqa: F401

torch.manual_seed(42)
INT4 = 285


def pack_int4(w_np):
    w = (w_np.numpy() & 0xF).astype("uint8")
    return (w[:, 1::2] << 4) | w[:, 0::2]


def pack_int4_along_k(w_np):
    w = (w_np.numpy() & 0xF).astype("uint8")
    return np.ascontiguousarray((w[1::2, :].T << 4) | w[0::2, :].T)


def make_x(m, k):
    return torch.tensor(
        [0.5, -0.5, 1.0, -1.0] * (m * k // 4), dtype=torch.float16
    ).reshape(m, k)


def compare(tag, y_golden, y_actual):
    diff = abs(y_golden - y_actual)
    rel = diff / (abs(y_golden) + 1e-8)
    bad = ((diff > 1e-2) & (rel > 1e-3)).sum()
    ok = bad == 0
    print(
        f"[{tag}] max abs diff: {diff.max():.4g}, mismatch: {bad} / {y_golden.size} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def run(tag, K, N, gs=0, trans=False, M=16):
    G = K // gs if gs > 0 else 0
    w_np = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    if gs > 0:
        scale = torch.tensor(
            [0.5, 1.0, 1.5, 2.0] * (G * N // 4), dtype=torch.float16
        ).reshape(G, N)
        wd = (w_np.float().reshape(G, gs, N) * scale.float().unsqueeze(1)).reshape(K, N)
    else:
        scale = torch.tensor([0.5, 1.0, 1.5, 2.0] * (N // 4), dtype=torch.float16)
        wd = w_np.float() * scale.float()

    if trans:
        weight = (
            torch.from_numpy(pack_int4_along_k(w_np)).npu().t()
        )  # [K/2, N] strides [1, K/2]
        scale_npu = (
            torch.from_numpy(np.ascontiguousarray(scale.numpy().T)).npu().t()
            if gs > 0
            else scale.npu()
        )
    else:
        weight = torch.from_numpy(pack_int4(w_np)).npu()  # [K, N/2]
        scale_npu = scale.npu()

    x = make_x(M, K)
    y_golden = (x.float() @ wd).numpy()
    y = torch.ops.npu.npu_weight_quant_batchmatmul(
        x.npu(), weight, scale_npu, antiquant_group_size=gs, weight_dtype=INT4
    )
    return compare(tag, y_golden, y.cpu().float().numpy())


def main():
    K, N = 256, 128
    ok = True
    ok &= run("ND pertensor", K, N)
    ok &= run("ND pertensor(trans)", K, N, trans=True)
    ok &= run("ND per-group gs=64", K, N, gs=64)
    ok &= run("ND per-group(trans) gs=64", K, N, gs=64, trans=True)
    print("=== ALL PASS ===" if ok else "=== SOME FAILED ===")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
