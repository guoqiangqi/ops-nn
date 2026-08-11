#!/usr/bin/env python3
"""Demonstrate A16S4 NZ per-channel aclnn flow."""

import torch
import torch_npu


def test_nz_perchannel():
    K, N = 256, 128
    # INT4 weight: 每字节存2个INT4, torch层用uint8表示
    # 创建转置存储: shape=(K,N), stride=(1,K)
    weight = torch.zeros((N, K), dtype=torch.uint8).npu().transpose(0, 1)
    weight_scale = torch.ones(N, dtype=torch.float16).npu()

    print("=== NZ per-channel ===")
    print(
        f"  weight: shape={weight.shape}, dtype={weight.dtype}, stride={weight.stride()}"
    )
    print(f"  weight_scale: shape={weight_scale.shape}, dtype={weight_scale.dtype}")

    out_weight, out_scale, out_offset, out_bias = (
        torch.ops.npu.npu_weight_quant_preprocess(
            weight,
            weight_scale,
            1,  # x_dtype = ACL_FLOAT16
            285,  # weight_dtype = ACL_INT4 (torch_npu.int4)
            1,  # weight_scale_dtype = ACL_FLOAT16
            None,  # weight_offset
            None,  # bias
            None,  # x_scale_dtype
            0,  # k_group_size
        )
    )
    print(f"  out_weight: shape={out_weight.shape}, dtype={out_weight.dtype}")
    print(f"  out_weight stride: {out_weight.stride()}")
    print(f"  out_weight storage_format: {torch_npu.get_npu_format(out_weight)}")
    print(f"  out_scale: shape={out_scale.shape}, dtype={out_scale.dtype}")
    print("  PASS")


if __name__ == "__main__":
    test_nz_perchannel()
