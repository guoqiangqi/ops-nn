#!/usr/bin/env python3
"""Test A16S4 ND pertensor data flow for weight_quant_preprocess."""

import torch


def test_nd_pertensor():
    """Test ND pertensor: weight stays ND, view_copy direct."""
    K, N = 256, 128
    weight = torch.randint(-8, 8, (K, N), dtype=torch.int8).npu()
    weight_scale = torch.randn(N, dtype=torch.float16).npu()

    print("=== Test ND pertensor (out_weight_format=ACL_FORMAT_ND=0) ===")
    try:
        out_weight, out_scale, out_offset, out_bias = (
            torch.ops.npu.npu_weight_quant_preprocess(
                weight,
                weight_scale,
                1,  # x_dtype = ACL_FLOAT16
                285,  # weight_dtype = ACL_INT4 (torch_npu.int4 = 285)
                1,  # weight_scale_dtype = ACL_FLOAT16
                None,  # weight_offset
                None,  # bias
                None,  # x_scale_dtype
                0,  # k_group_size
                0,  # out_weight_format = ACL_FORMAT_ND
            )
        )
        print(f"  out_weight shape: {out_weight.shape}")
        print(f"  out_weight dtype: {out_weight.dtype}")
        print(f"  out_scale shape: {out_scale.shape}")
        print("  PASS: ND pertensor succeeded")
    except Exception as e:
        print(f"  FAIL: {e}")


def test_nz_perchannel():
    """Test NZ per-channel: weight ND -> NZ_C0_16."""
    K, N = 256, 128
    weight = torch.randint(-8, 8, (K, N), dtype=torch.int8).npu()
    weight_scale = torch.randn(N, dtype=torch.float16).npu()

    print("\n=== Test NZ per-channel (default, no out_weight_format) ===")
    try:
        out_weight, out_scale, out_offset, out_bias = (
            torch.ops.npu.npu_weight_quant_preprocess(
                weight,
                weight_scale,
                1,  # x_dtype = ACL_FLOAT16
                285,  # weight_dtype = ACL_INT4
                1,  # weight_scale_dtype = ACL_FLOAT16
                None,  # weight_offset
                None,  # bias
                None,  # x_scale_dtype
                0,  # k_group_size
            )
        )
        print(f"  out_weight shape: {out_weight.shape}")
        print(f"  out_weight dtype: {out_weight.dtype}")
        print(f"  out_scale shape: {out_scale.shape}")
        print("  PASS: NZ per-channel succeeded")
    except Exception as e:
        print(f"  FAIL: {e}")


if __name__ == "__main__":
    test_nd_pertensor()
    test_nz_perchannel()
