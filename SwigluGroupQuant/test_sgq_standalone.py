"""
Standalone SwigluGroupQuant test with real inference shapes.
Shape captured from model: merged_x=[1024,4096] bf16, quant_mode=1, clamp_value=10.0
"""
import torch
import torch_npu
import os
import sys

so_path = "/home/d00657570/SuperHub/deepseekv4_ops_cannbot/tools/build_output/libcustom_ops.so"
torch.ops.load_library(so_path)

device = torch.device("npu:0")

def test_prefill_shape():
    """Prefill: [1024, 4096] bf16"""
    x = torch.randn(1024, 4096, dtype=torch.bfloat16, device=device)
    y, scale, y_origin = torch.ops.npu_test.swiglu_group_quant(
        x,
        dst_type=torch.float8_e4m3fn,
        quant_mode=1,
        clamp_value=10.0,
    )
    torch.npu.synchronize()
    print(f"[PASS] prefill: x={x.shape} -> y={y.shape}, scale={scale.shape}, y_origin={y_origin.shape}")
    print(f"       y.dtype={y.dtype}, scale.dtype={scale.dtype}, y_origin.dtype={y_origin.dtype}")

def test_decode_shape():
    """Decode: [1, 4096] bf16"""
    x = torch.randn(1, 4096, dtype=torch.bfloat16, device=device)
    y, scale, y_origin = torch.ops.npu_test.swiglu_group_quant(
        x,
        dst_type=torch.float8_e4m3fn,
        quant_mode=1,
        clamp_value=10.0,
    )
    torch.npu.synchronize()
    print(f"[PASS] decode: x={x.shape} -> y={y.shape}, scale={scale.shape}, y_origin={y_origin.shape}")

def test_quant_mode_2():
    """quant_mode=2 (MX): group_size=32"""
    x = torch.randn(128, 4096, dtype=torch.bfloat16, device=device)
    y, scale, y_origin = torch.ops.npu_test.swiglu_group_quant(
        x,
        dst_type=torch.float8_e4m3fn,
        quant_mode=2,
        clamp_value=0.0,
    )
    torch.npu.synchronize()
    print(f"[PASS] quant_mode=2: x={x.shape} -> y={y.shape}, scale={scale.shape}")

def test_2d_various():
    """Various 2D shapes"""
    for rows in [1, 4, 64, 256, 512, 1024]:
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, device=device)
        y, scale, _ = torch.ops.npu_test.swiglu_group_quant(
            x,
            dst_type=torch.float8_e4m3fn,
            quant_mode=1,
            clamp_value=10.0,
        )
        torch.npu.synchronize()
        print(f"[PASS] rows={rows}: y={y.shape}, scale={scale.shape}")

if __name__ == "__main__":
    print(f"Device: {torch.npu.get_device_name(0)}")
    test_decode_shape()
    test_prefill_shape()
    test_quant_mode_2()
    test_2d_various()
    print("\nAll tests passed!")
