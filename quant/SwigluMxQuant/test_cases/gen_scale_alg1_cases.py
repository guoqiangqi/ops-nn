#!/usr/bin/env python3
"""
Generate test cases for scale_alg=1 (cuBLAS) mode of SwigluMxQuant.

scale_alg=1 is only valid for FP8 output types (E4M3FN, E5M2).
It computes scale in FP32 domain with conditional rounding,
differing from scale_alg=0 (OCP) which operates in BF16 exponent domain.

Test cases:
  case6: bf16 [2,128] -> FP8_E4M3FN, scale_alg=1
  case7: bf16 [2,128] -> FP8_E5M2, scale_alg=1
  case8: fp16 [2,128] -> FP8_E4M3FN, scale_alg=1
"""

import numpy as np
import struct
import os
import json

# ============================================================
# BF16 / FP16 utilities
# ============================================================

def float_to_bf16_bits(val):
    bits = struct.unpack('<I', struct.pack('<f', val))[0]
    if np.isnan(val): return 0x7FC0
    if np.isinf(val): return 0x7F80 if val > 0 else 0xFF80
    round_bit = 1 << 15
    lsb = (bits >> 16) & 1
    bits += round_bit - (1 if lsb == 0 else 0)
    return (bits >> 16) & 0xFFFF

def bf16_bits_to_float(bits):
    fp32_bits = int(bits) << 16
    return struct.unpack('<f', struct.pack('<I', fp32_bits & 0xFFFFFFFF))[0]

def float_to_bf16_trunc_bits(val):
    bits = struct.unpack('<I', struct.pack('<f', val))[0]
    return (bits >> 16) & 0xFFFF

def bf16_mul(a_bits, b_bits):
    a_f = bf16_bits_to_float(a_bits)
    b_f = bf16_bits_to_float(b_bits)
    return float_to_bf16_trunc_bits(a_f * b_f)

def float_to_fp16_bits(val):
    return int(np.float16(val).view(np.uint16))

def fp16_bits_to_float(bits):
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])

# ============================================================
# SwiGLU (mode=0, activate_left=False)
# ============================================================

def swiglu_fp32(gate_bf16, up_bf16):
    n = len(gate_bf16)
    result = np.zeros(n, dtype=np.uint16)
    for i in range(n):
        g = bf16_bits_to_float(gate_bf16[i])
        u = bf16_bits_to_float(up_bf16[i])
        neg_g = g * (-1.0)
        exp_neg = float(np.exp(np.float32(neg_g)))
        denom = exp_neg + 1.0
        silu = g / denom
        swiglu = silu * u
        result[i] = float_to_bf16_trunc_bits(swiglu)
    return result

# ============================================================
# MX Quantization: cuBLAS mode (scale_alg=1)
# ============================================================

# FP8 parameters
FP8_E4M3_MAX_VAL = 448.0
FP8_E5M2_MAX_VAL = 57344.0

BLOCK_SIZE = 32
BF16_EXP_MASK = 0x7F80
BF16_EXP_BIAS_FIELD = 0x7F00
SHR_NUM_FOR_BF16 = 7
SPECIAL_EXP_THRESHOLD = 0x0040

def mx_quant_block_cublas(data_bf16, dst_type):
    """
    MX quantize a block of 32 BF16 elements using cuBLAS algorithm (scale_alg=1).

    cuBLAS algorithm:
    1. Find max absolute BF16 value in the block
    2. Cast to FP32, multiply by 1/dtype_max
    3. Extract FP32 exponent and mantissa
    4. Conditional rounding: round up if (exp>0 && exp<254 && man>0) or (exp==0 && man>0.5)
    5. Compute halfScale from the rounded exponent

    Returns: (scale_e8m0, quantized_fp8_bytes)
    """
    n = len(data_bf16)
    assert n == BLOCK_SIZE

    # Step 1: Find max absolute value (AND with 0x7fff)
    abs_vals = np.array([int(b) & 0x7FFF for b in data_bf16], dtype=np.uint16)
    max_abs_bits = int(np.max(abs_vals))

    # Convert max abs BF16 bits to float
    max_abs_float = bf16_bits_to_float(max_abs_bits)

    # Check special cases
    is_inf = (max_abs_bits >= 0x7F80)  # INF/NAN
    is_zero = (max_abs_float == 0.0)

    if is_inf:
        scale_e8m0 = 0xFF
        return scale_e8m0, np.zeros(n, dtype=np.uint8)

    if is_zero:
        scale_e8m0 = 0
        return scale_e8m0, np.zeros(n, dtype=np.uint8)

    # Step 2: Multiply by inv_dtype_max
    if dst_type == 36:  # FP8_E4M3FN
        inv_max = 1.0 / FP8_E4M3_MAX_VAL
    else:  # FP8_E5M2 (35)
        inv_max = 1.0 / FP8_E5M2_MAX_VAL

    scaled = np.float32(max_abs_float) * np.float32(inv_max)

    # Step 3: Extract FP32 exponent and mantissa
    fp32_bits = struct.unpack('<I', struct.pack('<f', scaled))[0]
    exp32 = (fp32_bits >> 23) & 0xFF
    man32 = fp32_bits & 0x007FFFFF

    # Step 4: Conditional rounding
    # Case 1: exp > 0 AND exp < 254 AND mantissa > 0
    cond1 = (exp32 > 0) and (exp32 < 254) and (man32 > 0)
    # Case 2: exp == 0 AND mantissa > 0x00400000 (> 0.5)
    cond2 = (exp32 == 0) and (man32 > 0x00400000)

    if cond1 or cond2:
        final_exp = exp32 + 1
    else:
        final_exp = exp32

    scale_e8m0 = final_exp & 0xFF

    # Step 5: Compute halfScale
    # halfScale (in FP32-like domain): scaleBias(0x7f00) - (final_exp << 7)
    # This produces a BF16 exponent field value
    half_scale_32 = 0x7F00 - (final_exp << SHR_NUM_FOR_BF16)
    half_scale_bits = half_scale_32 & 0xFFFF

    if half_scale_32 < 0:
        half_scale_bits = 0  # underflow protection

    # Step 6: Quantize each element to FP8
    quantized = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        # Multiply by halfScale (BF16 domain)
        scaled_bits = bf16_mul(data_bf16[i], half_scale_bits)
        scaled_float = bf16_bits_to_float(scaled_bits)
        # Cast to FP8 with saturation
        if dst_type == 36:  # E4M3FN
            quantized[i] = float_to_fp8_e4m3fn(scaled_float)
        else:  # E5M2
            quantized[i] = float_to_fp8_e5m2(scaled_float)

    return scale_e8m0, quantized


def float_to_fp8_e4m3fn(val):
    """Convert float to FP8 E4M3FN (1:4:3, bias=7, max=448, no INF, NaN=0x7F)."""
    if np.isnan(val):
        return 0x7F
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0.0:
        return sign << 7
    # Saturate
    if val >= 448.0:
        return (sign << 7) | 0x7E  # max normal: ±448
    # Use numpy float32 for precision
    val = np.float32(val)
    # Find closest FP8 E4M3 value via rounding
    # E4M3: bias=7, emax=8, emin=-6, mantissa bits=3
    log2_val = np.log2(val) if val > 0 else -100
    exp_unbiased = int(np.floor(log2_val))
    exp_unbiased = max(exp_unbiased, -6)  # emin
    exp_unbiased = min(exp_unbiased, 8)   # emax
    mantissa_factor = val / (2.0 ** exp_unbiased)
    # Round mantissa to 3 bits (8 steps in [1, 2))
    mantissa_int = int(np.round(mantissa_factor * 8)) - 8
    if mantissa_int >= 8:
        mantissa_int = 0
        exp_unbiased += 1
    if mantissa_int < 0:
        mantissa_int = 0
    exp_biased = exp_unbiased + 7
    if exp_biased < 0:
        exp_biased = 0
        mantissa_int = 0
    if exp_biased > 15:
        return (sign << 7) | 0x7E  # saturate
    # Special: E4M3FN has no INF, 0x7F=NaN, max is 0x7E=448
    result = (sign << 7) | (exp_biased << 3) | (mantissa_int & 0x07)
    if (result & 0x7F) == 0x7F:
        result = (sign << 7) | 0x7E  # avoid NaN encoding
    return result & 0xFF


def float_to_fp8_e5m2(val):
    """Convert float to FP8 E5M2 (1:5:2, bias=15, max=57344)."""
    if np.isnan(val):
        return 0x7F
    sign = 0
    if val < 0:
        sign = 1
        val = -val
    if val == 0.0:
        return sign << 7
    if np.isinf(val) or val >= 57344.0:
        return (sign << 7) | 0x7C  # INF
    val = np.float32(val)
    log2_val = np.log2(val) if val > 0 else -100
    exp_unbiased = int(np.floor(log2_val))
    exp_unbiased = max(exp_unbiased, -14)
    exp_unbiased = min(exp_unbiased, 15)
    mantissa_factor = val / (2.0 ** exp_unbiased)
    mantissa_int = int(np.round(mantissa_factor * 4)) - 4
    if mantissa_int >= 4:
        mantissa_int = 0
        exp_unbiased += 1
    if mantissa_int < 0:
        mantissa_int = 0
    exp_biased = exp_unbiased + 15
    if exp_biased < 0:
        exp_biased = 0
        mantissa_int = 0
    if exp_biased > 31:
        return (sign << 7) | 0x7C
    result = (sign << 7) | (exp_biased << 2) | (mantissa_int & 0x03)
    return result & 0xFF


# ============================================================
# mxscale packing
# ============================================================

def pack_mxscale(all_scales, num_rows, blocks_per_row):
    packed_cols = (blocks_per_row + 1) // 2
    result = np.zeros((num_rows, packed_cols, 2), dtype=np.uint8)
    for r in range(num_rows):
        for c in range(blocks_per_row):
            pair_idx = c // 2
            slot = c % 2
            result[r, pair_idx, slot] = all_scales[r][c]
    return result


# ============================================================
# Input generation
# ============================================================

def generate_bf16_input(shape, seed):
    rng = np.random.RandomState(seed)
    total = int(np.prod(shape))
    float_vals = rng.uniform(-1.0, 1.0, total).astype(np.float32)
    bf16_vals = np.array([float_to_bf16_bits(v) for v in float_vals], dtype=np.uint16)
    return bf16_vals.reshape(shape), float_vals.reshape(shape)

def generate_fp16_input(shape, seed):
    rng = np.random.RandomState(seed)
    total = int(np.prod(shape))
    float_vals = rng.uniform(-1.0, 1.0, total).astype(np.float32)
    fp16_vals = np.array([float_to_fp16_bits(v) for v in float_vals], dtype=np.uint16)
    return fp16_vals.reshape(shape), float_vals.reshape(shape)


# ============================================================
# Test case generation
# ============================================================

def generate_test_cpp(case_id, x_shape, y_shape, mxscale_shape, input_dtype, dst_type,
                      scale_alg, seed):
    """Generate test_case.cpp source."""
    x_elements = int(np.prod(x_shape))

    # For FP8: y byte size = number of output elements
    y_elements = int(np.prod(y_shape))
    y_byte_size = y_elements  # FP8: 1 byte per element

    mxscale_byte_size = int(np.prod(mxscale_shape))

    acl_dtype = "ACL_BF16" if input_dtype == "bf16" else "ACL_FLOAT16"
    dst_acl_type = dst_type  # 36=E4M3FN, 35=E5M2

    return f'''// Auto-generated test for Case {case_id} (scale_alg=1 cuBLAS)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <fstream>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_mx_quant.h"

#define CHECK_RET(cond, return_expr) do {{ if (!(cond)) {{ return_expr; }} }} while (0)
#define LOG_PRINT(message, ...) do {{ printf(message, ##__VA_ARGS__); }} while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {{
    int64_t s = 1; for (auto d : shape) s *= d; return s;
}}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed %d\\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}}

int CreateOutputAclTensor(int64_t byteSize, const std::vector<int64_t>& shape,
                          void** deviceAddr, aclDataType dataType, aclTensor** tensor) {{
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed %d\\n", ret); return ret);
    ret = aclrtMemset(*deviceAddr, byteSize, 0, byteSize);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) strides[i] = shape[i+1] * strides[i+1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}}

void SaveBinFile(const std::string& fn, const void* data, size_t bytes) {{
    std::ofstream ofs(fn, std::ios::binary);
    if (ofs.is_open()) {{ ofs.write((const char*)data, bytes); ofs.close();
        LOG_PRINT("Saved %s (%zu bytes)\\n", fn.c_str(), bytes); }}
}}

void Finalize(int32_t deviceId, aclrtStream stream) {{
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
}}

int main() {{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> xShape = {{{', '.join(str(d) for d in x_shape)}}};
    std::vector<int64_t> yShape = {{{', '.join(str(d) for d in y_shape)}}};
    std::vector<int64_t> mxscaleShape = {{{', '.join(str(d) for d in mxscale_shape)}}};

    int64_t xElements = {x_elements};
    int64_t yByteSize = {y_byte_size};
    int64_t mxscaleByteSize = {mxscale_byte_size};

    std::vector<uint16_t> xHostData(xElements);
    {{
        std::ifstream ifs("input_x.bin", std::ios::binary);
        if (ifs.is_open()) {{
            ifs.read((char*)xHostData.data(), xElements * sizeof(uint16_t));
            ifs.close();
            LOG_PRINT("Loaded input_x.bin\\n");
        }} else {{
            LOG_PRINT("ERROR: input_x.bin not found!\\n");
            Finalize(deviceId, stream);
            return 1;
        }}
    }}

    void* xDeviceAddr = nullptr; void* yDeviceAddr = nullptr; void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr; aclTensor* yOut = nullptr; aclTensor* mxscaleOut = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::{acl_dtype}, &x);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(yByteSize, yShape, &yDeviceAddr, static_cast<aclDataType>({dst_acl_type}), &yOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    ret = CreateOutputAclTensor(mxscaleByteSize, mxscaleShape, &mxscaleDeviceAddr,
                                aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);

    bool activateLeft = false;
    int64_t activateDim = -1;
    int64_t swigluMode = 0;
    double clampLimit = 7.0;
    double gluAlpha = 1.702;
    double gluBias = 1.0;
    int64_t groupMode = 0;
    int64_t axis = -1;
    int64_t dstType = {dst_type};
    char roundMode[] = "rint";
    int64_t scaleAlg = {scale_alg};
    double maxDtypeValue = 0.0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Case {case_id}: GetWorkspaceSize (scale_alg=%ld)...\\n", scaleAlg);
    ret = aclnnSwigluMxQuantGetWorkspaceSize(
        x, nullptr, activateLeft, activateDim, swigluMode,
        clampLimit, gluAlpha, gluBias, groupMode, axis, dstType,
        roundMode, scaleAlg, maxDtypeValue, yOut, mxscaleOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed %d\\n", ret); Finalize(deviceId, stream); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {{
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    }}

    LOG_PRINT("Case {case_id}: Execute...\\n");
    ret = aclnnSwigluMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Execute failed %d\\n", ret); Finalize(deviceId, stream); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, Finalize(deviceId, stream); return ret);
    LOG_PRINT("Case {case_id}: OK\\n");

    std::vector<uint8_t> yHostData(yByteSize, 0);
    aclrtMemcpy(yHostData.data(), yByteSize, yDeviceAddr, yByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<uint8_t> mxscaleHostData(mxscaleByteSize, 0);
    aclrtMemcpy(mxscaleHostData.data(), mxscaleByteSize, mxscaleDeviceAddr,
                mxscaleByteSize, ACL_MEMCPY_DEVICE_TO_HOST);

    SaveBinFile("output_y.bin", yHostData.data(), yByteSize);
    SaveBinFile("output_mxscale.bin", mxscaleHostData.data(), mxscaleByteSize);

    aclDestroyTensor(x); aclDestroyTensor(yOut); aclDestroyTensor(mxscaleOut);
    aclrtFree(xDeviceAddr); aclrtFree(yDeviceAddr); aclrtFree(mxscaleDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    Finalize(deviceId, stream);
    return 0;
}}
'''


def generate_one_case(case_id, x_shape, input_dtype, dst_type, scale_alg, seed, base_dir):
    """Generate a complete test case directory."""
    half_dim = x_shape[-1] // 2
    num_rows = int(np.prod(x_shape[:-1]))
    blocks_per_row = (half_dim + BLOCK_SIZE - 1) // BLOCK_SIZE

    y_shape = list(x_shape)
    y_shape[-1] = half_dim

    mxscale_packed_cols = (blocks_per_row + 1) // 2
    mxscale_shape = list(x_shape[:-1]) + [mxscale_packed_cols, 2]

    case_dir = os.path.join(base_dir, f"case{case_id}")
    os.makedirs(case_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Case {case_id}: {input_dtype} {list(x_shape)} -> dst_type={dst_type}, scale_alg={scale_alg}")
    print(f"  y_shape={y_shape}, mxscale_shape={mxscale_shape}")

    # Generate input
    if input_dtype == "bf16":
        x_bits, x_float = generate_bf16_input(x_shape, seed)
    else:
        x_bits, x_float = generate_fp16_input(x_shape, seed)

    x_bits.flatten().tofile(os.path.join(case_dir, "input_x.bin"))

    # SwiGLU (always in BF16 intermediate domain for both fp16/bf16 input)
    # For golden: compute in FP32, truncate to BF16
    gate_float = x_float[..., :half_dim]
    up_float = x_float[..., half_dim:]

    swiglu_bf16 = np.zeros((num_rows, half_dim), dtype=np.uint16)
    for r in range(num_rows):
        gate_bf16 = np.array([float_to_bf16_bits(v) for v in gate_float[r]], dtype=np.uint16)
        up_bf16 = np.array([float_to_bf16_bits(v) for v in up_float[r]], dtype=np.uint16)
        swiglu_bf16[r] = swiglu_fp32(gate_bf16, up_bf16)

    # MX Quantization with cuBLAS scale algorithm
    all_scales = []
    all_quant = []
    for r in range(num_rows):
        row_scales = []
        row_quant = []
        for b in range(blocks_per_row):
            start = b * BLOCK_SIZE
            end = min(start + BLOCK_SIZE, half_dim)
            block = swiglu_bf16[r, start:end]
            if len(block) < BLOCK_SIZE:
                block = np.concatenate([block, np.zeros(BLOCK_SIZE - len(block), dtype=np.uint16)])

            scale, quant = mx_quant_block_cublas(block, dst_type)
            row_scales.append(scale)
            row_quant.extend(quant[:end - start])

        all_scales.append(np.array(row_scales, dtype=np.uint8))
        all_quant.append(np.array(row_quant, dtype=np.uint8))
        print(f"  Row {r}: scales={list(row_scales)}")

    # Pack y (FP8: 1 byte per element, just concatenate)
    golden_y = np.concatenate(all_quant)
    golden_y.tofile(os.path.join(case_dir, "golden_y.bin"))

    # Pack mxscale
    golden_mxscale = pack_mxscale(all_scales, num_rows, blocks_per_row)
    golden_mxscale_flat = golden_mxscale.flatten()
    golden_mxscale_flat.tofile(os.path.join(case_dir, "golden_mxscale.bin"))

    print(f"  golden_y: {len(golden_y)} bytes, golden_mxscale: {len(golden_mxscale_flat)} bytes")

    # Generate C++ test
    cpp_src = generate_test_cpp(case_id, x_shape, y_shape, mxscale_shape,
                                 input_dtype, dst_type, scale_alg, seed)
    with open(os.path.join(case_dir, "test_case.cpp"), "w") as f:
        f.write(cpp_src)

    # Return manifest entry
    dst_name = {36: "FP8_E4M3FN", 35: "FP8_E5M2"}[dst_type]
    return {
        "case_id": case_id,
        "x_shape": list(x_shape),
        "y_shape": y_shape,
        "mxscale_shape": mxscale_shape,
        "input_dtype": input_dtype,
        "dst_type": dst_type,
        "dst_name": dst_name,
        "scale_alg": scale_alg,
        "seed": seed,
        "scales_per_row": [[str(s) for s in row] for row in all_scales],
        "case_dir": case_dir,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    cases = []

    # Case 6: bf16 -> FP8_E4M3FN, scale_alg=1
    cases.append(generate_one_case(
        case_id=6, x_shape=(2, 128), input_dtype="bf16",
        dst_type=36, scale_alg=1, seed=50, base_dir=base_dir))

    # Case 7: bf16 -> FP8_E5M2, scale_alg=1
    cases.append(generate_one_case(
        case_id=7, x_shape=(2, 128), input_dtype="bf16",
        dst_type=35, scale_alg=1, seed=51, base_dir=base_dir))

    # Case 8: fp16 -> FP8_E4M3FN, scale_alg=1
    cases.append(generate_one_case(
        case_id=8, x_shape=(2, 128), input_dtype="fp16",
        dst_type=36, scale_alg=1, seed=52, base_dir=base_dir))

    # Save manifest
    manifest_path = os.path.join(base_dir, "manifest_scale_alg1.json")
    with open(manifest_path, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")
    print(f"\nGenerated {len(cases)} test cases for scale_alg=1")


if __name__ == "__main__":
    main()
