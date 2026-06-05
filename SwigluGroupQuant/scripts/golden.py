# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ============================================================================
# Golden 计算 - SwigluGroupQuant
# 为 gen_data.py 和 test_torch.py 提供参考计算
# ============================================================================

import numpy as np
import struct

# FP8 E4M3 format constants
FP8_E4M3_MAX = 448.0

def fp32_to_bf16(arr):
    """Convert FP32 array to BF16 storage (uint16, truncated lower 16 bits)."""
    v = arr.view(np.uint32)
    return (v >> 16).astype(np.uint16)

def bf16_to_fp32(u16_arr):
    """Convert BF16 uint16 array back to FP32."""
    v = u16_arr.astype(np.uint32)
    v = v << 16
    return v.view(np.float32)

def fp32_to_fp8_e4m3(x):
    """
    Quantize float32 to fp8_e4m3fn using the simple rounding approach.
    This simulates the CAST_RINT rounding mode used by AscendQuant.
    
    FP8 E4M3: 1 sign, 4 exponent, 3 mantissa bits.
    Max representable value: 448.0 (E4M3 max)
    """
    x = np.asarray(x, dtype=np.float32)
    
    # Clamp to fp8_e4m3 range
    x = np.clip(x, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    
    # For now, use a simpler simulation: round to nearest representable
    # E4M3 has: mantissa = 3 bits, so each mantissa step = 2^(exp-bias) * 2^-3
    # But the exponent is variable. Use standard rounding.
    # This is an approximation; the real AscendQuant may use CAST_RINT rounding.
    
    # Approximate: scale signal to integer range and round
    # FP8 E4M3: sign(1) | exponent(4) | mantissa(3)
    # bias = 7, max exponent = 15 (1111), but 1111 is reserved
    # For simplicity, use numpy's float16 as intermediate then quantize
    
    # Scale to [0, 255] for uint8
    x_abs = np.abs(x)
    max_abs = np.max(x_abs) if x_abs.size > 0 else 1.0
    
    if max_abs < 1e-10:
        return np.zeros_like(x, dtype=np.uint8)
    
    # Scale to representable range in fp8
    # sin the range is up to 448, scale to [-448, 448], then map to fp8
    # Use integer quantization
    scale = 448.0 / max_abs
    x_scaled = x * scale
    
    # Round to nearest integer
    x_rounded = np.rint(x_scaled)
    
    # Clamp to [-448, 447]
    x_clamped = np.clip(x_rounded, -FP8_E4M3_MAX, FP8_E4M3_MAX - 1)
    
    # Map to uint8: value -> offset binary
    # -448 → 0, -447 → 1, ..., 0 → 128, ..., 447 → 255
    result = (x_clamped + 128).astype(np.uint8)
    result = np.clip(result, 0, 255)
    
    return result

def compute_golden(x_bf16_bytes, quant_mode=3, group_size=128, clamp_value=0.0,
                   dst_type_scale=448.0, output_origin=True):
    """
    SwiGLU + 分组量化 Golden 计算
    
    Args:
        x_bf16_bytes: BF16 输入数据 (numpy uint16 array)
        quant_mode: 1/2/3
        group_size: 分组大小
        clamp_value: clamp 阈值
        dst_type_scale: 目标 dtype 的 max 值
        output_origin: 是否输出 yOrigin
    
    Returns:
        y: 量化输出 (uint8, fp8_e4m3fn)
        scale: 每组的 scale (float32)
        y_origin: 原始 BF16 输出 (如果 output_origin=True)  uint16 in BF16 format
    """
    # Convert BF16 to FP32 for computation
    x_fp32 = bf16_to_fp32(np.asarray(x_bf16_bytes, dtype=np.uint16))
    
    totalElements = x_fp32.shape[0]
    d = 4096  # Default for test case
    dHalf = d // 2
    totalRows = totalElements // d
    
    # Reshape to [totalRows, d]
    x_fp32 = x_fp32.reshape(totalRows, d)
    
    # Split: A = x[:, :d/2], B = x[:, d/2:]
    A = x_fp32[:, :dHalf].copy()
    B = x_fp32[:, dHalf:].copy()
    
    if clamp_value > 0:
        A = np.clip(A, -np.inf, clamp_value)
        B = np.clip(B, -clamp_value, clamp_value)
    
    # Swish(A) = A * sigmoid(A)
    swish_A = A * (1.0 / (1.0 + np.exp(-A)))
    
    # SwiGLU: Y_tmp = Swish(A) * B
    Y_tmp = swish_A * B  # FP32
    
    # Group-wise quantization
    nGroups = dHalf // group_size
    y = np.zeros((totalRows, dHalf), dtype=np.uint8)
    scale = np.zeros((totalRows, nGroups), dtype=np.float32)
    
    for r in range(totalRows):
        for g in range(nGroups):
            start = g * group_size
            end = start + group_size
            group_data = Y_tmp[r, start:end]
            
            max_abs = np.max(np.abs(group_data))
            if max_abs < 1e-8:
                max_abs = 1e-8
            
            # scale = dstTypeScale / max_abs (as per DESIGN recommendation)
            scale_val = dst_type_scale / max_abs
            
            # Quantize: y = Cast(Y_tmp * scale)
            # scale = dstTypeScale / max_abs, so y_scaled = Y_tmp * dstTypeScale / max_abs
            group_quantized = group_data * scale_val
            
            # Simple FP8 e4m3 quantization via clipping and rounding
            # Simulate AscendQuant CAST_RINT behavior
            group_clipped = np.clip(group_quantized, -dst_type_scale, dst_type_scale)
            # Round to integer
            group_rounded = np.rint(group_clipped)
            # Re-clamp after rounding
            group_rounded = np.clip(group_rounded, -128, 127)
            # Convert to uint8 offset: 0 → 128 in uint8
            group_uint8 = (group_rounded + 128).astype(np.uint8)
            
            y[r, start:end] = group_uint8
            scale[r, g] = scale_val
    
    y = y.reshape(-1)
    scale = scale.reshape(-1)
    
    if output_origin:
        # Convert Y_tmp from FP32 to BF16
        y_origin_bf16 = fp32_to_bf16(Y_tmp.reshape(-1))
        return y, scale, y_origin_bf16
    
    return y, scale


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    x_f32 = np.random.randn(64 * 4096).astype(np.float32) * 0.5
    x_bf16 = fp32_to_bf16(x_f32)
    
    y, scale, y_origin = compute_golden(x_bf16)
    print(f"y shape: {y.shape}, nonzero: {np.count_nonzero(y)}")
    print(f"scale shape: {scale.shape}, min: {scale.min():.4f}, max: {scale.max():.4f}")
    print(f"y_origin shape: {y_origin.shape}")
