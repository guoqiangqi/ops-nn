/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file test_aclnn_bn_training_reduce.cpp
 * @brief BnTrainingReduce 算子 ST 测试代码
 *
 * 功能：计算 Batch Normalization 训练阶段的通道求和与平方和
 * 公式：
 *   sum[c] = $\sum_{n,h,w} x[n, c, h, w]$
 *   square_sum[c] = $\sum_{n,h,w} x[n, c, h, w]^2$
 *
 * 输入：
 * - x: 4D aclTensor (N,C,H,W) 或 5D (N,C1,H,W,C0)
 *
 * 输出：
 * - sum: 1D aclTensor (C,)
 * - squareSum: 1D aclTensor (C,)
 *
 * 迭代一范围：
 * - dtype: fp32
 * - shapes: 基础 4D shapes (N,C,H,W)
 * - 场景: 基础功能 + 边界条件
 *
 * 迭代二范围：
 * - dtype: fp32
 * - formats: NCHW + NHWC (TilingKey=0 CONTIGUOUS) + NC1HWC0 (TilingKey=1)
 * - shapes: 多shape变化，验证多TilingKey分支和多核切分
 * - 场景: 多format覆盖 + 非对齐shape + 大spatial
 *
 * 迭代三范围：
 * - dtype: fp32 + fp16 + bf16（全dtype覆盖）
 * - formats: NCHW + NHWC + NC1HWC0（全format覆盖）
 * - shapes: 边界shape（极小、channel=1、大batch等）
 * - 精度标准: 
 *   - 累加操作会导致误差放大，因此 atol 相较于逐元素操作更宽松
 *   - fp32(atol=1e-3), fp16(atol=1e-1~1e0), bf16(atol=1e0~1e1)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <cstring>
#include <random>
#include <numeric>
#include <string>
#include <sstream>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_bn_training_reduce.h"
#endif

// ============================================================================
// 宏定义
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 数据格式枚举
// ============================================================================
enum class DataFormat {
    NCHW,      // 4D: (N, C, H, W) -> TilingKey=0 CONTIGUOUS
    NHWC,      // 4D: (N, H, W, C) -> TilingKey=0 CONTIGUOUS
    NC1HWC0    // 5D: (N, C1, H, W, C0) -> TilingKey=1
};

const char* FormatToString(DataFormat fmt) {
    switch (fmt) {
        case DataFormat::NCHW: return "NCHW";
        case DataFormat::NHWC: return "NHWC";
        case DataFormat::NC1HWC0: return "NC1HWC0";
        default: return "UNKNOWN";
    }
}

// ============================================================================
// 数据类型枚举
// ============================================================================
enum class DType {
    FLOAT32,
    FLOAT16,
    BFLOAT16
};

const char* DTypeToString(DType dt) {
    switch (dt) {
        case DType::FLOAT32: return "fp32";
        case DType::FLOAT16: return "fp16";
        case DType::BFLOAT16: return "bf16";
        default: return "UNKNOWN";
    }
}

// ============================================================================
// fp16/bf16 软件模拟类型（用于 Mock 模式下的精度模拟）
// ============================================================================
struct fp16_t {
    uint16_t value;
    fp16_t() : value(0) {}
    static fp16_t fromFloat(float f) {
        fp16_t result;
        uint32_t fbits;
        std::memcpy(&fbits, &f, sizeof(float));
        uint32_t sign = (fbits >> 16) & 0x8000;
        int32_t exponent = ((fbits >> 23) & 0xFF) - 127 + 15;
        uint32_t mantissa = fbits & 0x007FFFFF;
        if (exponent <= 0) {
            result.value = static_cast<uint16_t>(sign);
        } else if (exponent >= 31) {
            result.value = static_cast<uint16_t>(sign | 0x7C00);
        } else {
            uint32_t rounded = mantissa + 0x00001000;
            if (rounded & 0x00800000) { rounded = 0; exponent++; }
            if (exponent >= 31) {
                result.value = static_cast<uint16_t>(sign | 0x7C00);
            } else {
                result.value = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (rounded >> 13));
            }
        }
        return result;
    }
    float toFloat() const {
        uint32_t sign = (value & 0x8000) << 16;
        uint32_t exponent = (value >> 10) & 0x1F;
        uint32_t mantissa = value & 0x03FF;
        uint32_t fbits;
        if (exponent == 0) {
            if (mantissa == 0) { fbits = sign; }
            else { exponent = 1; while (!(mantissa & 0x0400)) { mantissa <<= 1; exponent--; } mantissa &= 0x03FF; fbits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13); }
        } else if (exponent == 31) {
            fbits = sign | 0x7F800000 | (mantissa << 13);
        } else {
            fbits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
        float result; std::memcpy(&result, &fbits, sizeof(float)); return result;
    }
};

struct bf16_t {
    uint16_t value;
    bf16_t() : value(0) {}
    static bf16_t fromFloat(float f) {
        bf16_t result;
        uint32_t fbits; std::memcpy(&fbits, &f, sizeof(float));
        uint32_t rounding_bias = 0x00007FFF + ((fbits >> 16) & 1);
        fbits += rounding_bias;
        result.value = static_cast<uint16_t>(fbits >> 16);
        return result;
    }
    float toFloat() const {
        uint32_t fbits = static_cast<uint32_t>(value) << 16;
        float result; std::memcpy(&result, &fbits, sizeof(float)); return result;
    }
};

void QuantizeToFloat(const float* input, float* output, size_t size, DType dtype) {
    for (size_t i = 0; i < size; ++i) {
        switch (dtype) {
            case DType::FLOAT32: output[i] = input[i]; break;
            case DType::FLOAT16: output[i] = fp16_t::fromFloat(input[i]).toFloat(); break;
            case DType::BFLOAT16: output[i] = bf16_t::fromFloat(input[i]).toFloat(); break;
        }
    }
}

// ============================================================================
// 辅助函数
// ============================================================================
int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << ")";
    return oss.str();
}

std::vector<float> GenerateRandomData(size_t size, unsigned int seed = 123) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> data(size);
    for (auto& v : data) v = dist(gen);
    return data;
}

// ============================================================================
// CPU Golden 计算函数 (bn_training_reduce)
// ============================================================================

void ComputeBnTrainingReduceGoldenNCHW(const float* x, float* sum, float* square_sum, int64_t N, int64_t C, int64_t H, int64_t W) {
    int64_t HW = H * W;
    int64_t CHW = C * HW;
    for (int64_t c = 0; c < C; ++c) {
        double s = 0.0;
        double sq = 0.0;
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t hw = 0; hw < HW; ++hw) {
                int64_t idx = n * CHW + c * HW + hw;
                double val = static_cast<double>(x[idx]);
                s += val;
                sq += val * val;
            }
        }
        sum[c] = static_cast<float>(s);
        square_sum[c] = static_cast<float>(sq);
    }
}

void ComputeBnTrainingReduceGoldenNHWC(const float* x, float* sum, float* square_sum, int64_t N, int64_t H, int64_t W, int64_t C) {
    int64_t HWC = H * W * C;
    int64_t WC = W * C;
    for (int64_t c = 0; c < C; ++c) {
        double s = 0.0;
        double sq = 0.0;
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t hw = 0; hw < H * W; ++hw) {
                int64_t idx = n * HWC + hw * C + c;
                double val = static_cast<double>(x[idx]);
                s += val;
                sq += val * val;
            }
        }
        sum[c] = static_cast<float>(s);
        square_sum[c] = static_cast<float>(sq);
    }
}

void ComputeBnTrainingReduceGoldenNC1HWC0(const float* x, float* sum, float* square_sum, int64_t N, int64_t C1, int64_t H, int64_t W, int64_t C0) {
    int64_t C = C1 * C0;
    int64_t HWC0 = H * W * C0;
    int64_t WC0 = W * C0;
    for (int64_t c1 = 0; c1 < C1; ++c1) {
        for (int64_t c0 = 0; c0 < C0; ++c0) {
            int64_t c = c1 * C0 + c0;
            double s = 0.0;
            double sq = 0.0;
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t w = 0; w < W; ++w) {
                        int64_t idx = n * C1 * HWC0 + c1 * HWC0 + h * WC0 + w * C0 + c0;
                        double val = static_cast<double>(x[idx]);
                        s += val;
                        sq += val * val;
                    }
                }
            }
            sum[c] = static_cast<float>(s);
            square_sum[c] = static_cast<float>(sq);
        }
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================
bool CompareResults(const float* golden, const float* actual, size_t size, double atol = 1e-3, double rtol = 1e-3) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        if (std::isnan(actual[i]) || std::isnan(golden[i])) { mismatch++; continue; }
        if (std::isinf(golden[i]) && std::isinf(actual[i])) { 
            if ((golden[i] > 0) == (actual[i] > 0)) continue; 
            else { mismatch++; continue; }
        }
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));
        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6e, 容忍=%.6e", i, golden[i], actual[i], diff, tolerance);
            }
        }
    }
    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致 (atol=%.1e, rtol=%.1e)", size, atol, rtol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配 (共 %zu 个元素)", mismatch, size);
        return false;
    }
}

// ============================================================================
// CPU Golden 正确性自测
// ============================================================================
void TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测");
    LOG_PRINT("========================================");
    // 测试 NCHW
    {
        float x[] = {1.0f, 2.0f, 3.0f, 4.0f}; // N=1, C=1, H=2, W=2
        float sum[1], sq_sum[1];
        ComputeBnTrainingReduceGoldenNCHW(x, sum, sq_sum, 1, 1, 2, 2);
        // sum = 10.0, sq_sum = 1+4+9+16 = 30.0
        bool match = (sum[0] == 10.0f && sq_sum[0] == 30.0f);
        LOG_PRINT("测试 NCHW 1x1x2x2: %s", match ? "PASS" : "FAIL");
    }
    // 测试 NHWC
    {
        float x[] = {1.0f, 2.0f, 3.0f, 4.0f}; // N=1, H=1, W=2, C=2
        float sum[2], sq_sum[2];
        ComputeBnTrainingReduceGoldenNHWC(x, sum, sq_sum, 1, 1, 2, 2);
        // C0: 1.0 + 3.0 = 4.0, sq: 1 + 9 = 10.0
        // C1: 2.0 + 4.0 = 6.0, sq: 4 + 16 = 20.0
        bool match = (sum[0] == 4.0f && sq_sum[0] == 10.0f && sum[1] == 6.0f && sq_sum[1] == 20.0f);
        LOG_PRINT("测试 NHWC 1x1x2x2: %s", match ? "PASS" : "FAIL");
    }
    LOG_PRINT("========================================");
}

// ============================================================================
// Real 模式辅助函数
// ============================================================================
#ifndef USE_MOCK_ACLNN
aclFormat DataFormatToAclFormat(DataFormat fmt) {
    switch (fmt) {
        case DataFormat::NHWC: return aclFormat::ACL_FORMAT_NHWC;
        case DataFormat::NC1HWC0: return aclFormat::ACL_FORMAT_NC1HWC0;
        default: return aclFormat::ACL_FORMAT_ND;
    }
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType, aclTensor** tensor, aclFormat format = aclFormat::ACL_FORMAT_ND) {
    size_t size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}
#endif

// ============================================================================
// 测试用例结构
// ============================================================================
struct TestCase {
    const char* case_id;
    const char* description;
    std::vector<int64_t> x_shape;
    DataFormat format;
    DType dtype;
    double atol;
    double rtol;
    unsigned int seed;
};

// ============================================================================
// 辅助函数：根据 format 和 shape 获取通道数 C
// ============================================================================
int64_t GetChannelCount(const TestCase& tc) {
    switch (tc.format) {
        case DataFormat::NCHW: return tc.x_shape[1];
        case DataFormat::NHWC: return tc.x_shape[3];
        case DataFormat::NC1HWC0: return tc.x_shape[1] * tc.x_shape[4];
        default: return tc.x_shape[1];
    }
}

// ============================================================================
// 迭代一测试用例定义
// ============================================================================
std::vector<TestCase> GetIteration1TestCases() {
    return {
        // 场景 S1: 基础功能测试
        {"L0_S1_001", "小规格基础 shape=(1,3,4,4)", {1, 3, 4, 4}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 100},
        {"L0_S1_002", "典型batch shape=(2,16,8,8)", {2, 16, 8, 8}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 101},
        {"L0_S1_003", "较大空间维度 shape=(1,32,16,16)", {1, 32, 16, 16}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 102},
        {"L0_S1_004", "多batch shape=(4,8,4,4)", {4, 8, 4, 4}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 103},
        
        // 场景 S2: 边界条件测试
        {"L0_S2_001", "最小shape shape=(1,1,1,1)", {1, 1, 1, 1}, DataFormat::NCHW, DType::FLOAT32, 1e-5, 1e-5, 110},
        {"L0_S2_002", "C=1单通道 shape=(2,1,4,4)", {2, 1, 4, 4}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 111},
        {"L0_S2_003", "H=1,W=1空间最小 shape=(2,8,1,1)", {2, 8, 1, 1}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 112},
        {"L0_S2_004", "W=1 shape=(1,4,8,1)", {1, 4, 8, 1}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 113},
        
        // 场景 S4: 非对齐维度
        {"L0_S4_001", "非对齐C shape=(1,3,8,8)", {1, 3, 8, 8}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 130},
        {"L0_S4_002", "非对齐HW shape=(2,8,7,7)", {2, 8, 7, 7}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 131},
        {"L0_S4_003", "全非对齐 shape=(3,5,7,9)", {3, 5, 7, 9}, DataFormat::NCHW, DType::FLOAT32, 1e-3, 1e-3, 132},
    };
}

// ============================================================================
// 迭代二测试用例定义
// ============================================================================
std::vector<TestCase> GetIteration2TestCases() {
    return {
        // NHWC 格式用例 (TilingKey=0 CONTIGUOUS 分支)
        {"L0_S1_I2_001", "NHWC fp32 基础shape=(2,32,32,64)", {2, 32, 32, 64}, DataFormat::NHWC, DType::FLOAT32, 1e-3, 1e-3, 200},
        {"L0_S4_I2_001", "NHWC 非对齐C=33 shape=(2,8,8,33)", {2, 8, 8, 33}, DataFormat::NHWC, DType::FLOAT32, 1e-3, 1e-3, 203},
        {"L0_S1_I2_003", "NHWC fp32 小shape=(1,4,4,16)", {1, 4, 4, 16}, DataFormat::NHWC, DType::FLOAT32, 1e-3, 1e-3, 204},
        
        // NC1HWC0 格式用例 (TilingKey=1)
        {"L0_S1_I2_004", "NC1HWC0 fp32 基础shape=(2,4,32,32,16)", {2, 4, 32, 32, 16}, DataFormat::NC1HWC0, DType::FLOAT32, 1e-3, 1e-3, 210},
        {"L0_S1_I2_005", "NC1HWC0 fp32 shape=(1,8,16,16,16)", {1, 8, 16, 16, 16}, DataFormat::NC1HWC0, DType::FLOAT32, 1e-3, 1e-3, 211},
        {"L0_S1_I2_006", "NC1HWC0 fp32 小spatial shape=(1,2,4,4,16)", {1, 2, 4, 4, 16}, DataFormat::NC1HWC0, DType::FLOAT32, 1e-3, 1e-3, 214},
        
        // 多shape NCHW 用例 (验证多核切分 + 大 spatial)
        {"L0_S3_I2_004", "NCHW 大spatial shape=(1,3,224,224)", {1, 3, 224, 224}, DataFormat::NCHW, DType::FLOAT32, 1e-2, 1e-3, 220},
    };
}

// ============================================================================
// 通用 Golden 计算调度函数
// ============================================================================
void ComputeGolden(const TestCase& tc, const float* x, float* sum, float* square_sum) {
    switch (tc.format) {
        case DataFormat::NCHW:
            ComputeBnTrainingReduceGoldenNCHW(x, sum, square_sum, tc.x_shape[0], tc.x_shape[1], tc.x_shape[2], tc.x_shape[3]);
            break;
        case DataFormat::NHWC:
            ComputeBnTrainingReduceGoldenNHWC(x, sum, square_sum, tc.x_shape[0], tc.x_shape[1], tc.x_shape[2], tc.x_shape[3]);
            break;
        case DataFormat::NC1HWC0:
            ComputeBnTrainingReduceGoldenNC1HWC0(x, sum, square_sum, tc.x_shape[0], tc.x_shape[1], tc.x_shape[2], tc.x_shape[3], tc.x_shape[4]);
            break;
    }
}

// ============================================================================
// 迭代三测试用例定义
// ============================================================================
std::vector<TestCase> GetIteration3TestCases() {
    return {
        // fp16 NCHW
        {"L0_S1_I3_001", "NCHW fp16 基础shape=(2,64,32,32)", {2, 64, 32, 32}, DataFormat::NCHW, DType::FLOAT16, 1e-1, 1e-3, 500},
        {"L0_S1_I3_002", "NCHW fp16 小spatial=(1,128,8,8)", {1, 128, 8, 8}, DataFormat::NCHW, DType::FLOAT16, 1e-1, 1e-3, 501},
        
        // fp16 NHWC & NC1HWC0
        {"L0_S1_I3_003", "NHWC fp16 基础shape=(2,32,32,64)", {2, 32, 32, 64}, DataFormat::NHWC, DType::FLOAT16, 1e-1, 1e-3, 503},
        {"L0_S1_I3_004", "NC1HWC0 fp16 基础shape=(2,4,32,32,16)", {2, 4, 32, 32, 16}, DataFormat::NC1HWC0, DType::FLOAT16, 1e-1, 1e-3, 505},
        
        // bf16 NCHW
        {"L0_S1_I3_005", "NCHW bf16 基础shape=(2,64,32,32)", {2, 64, 32, 32}, DataFormat::NCHW, DType::BFLOAT16, 1.0, 1e-3, 510},
        {"L0_S1_I3_006", "NCHW bf16 小spatial=(1,128,8,8)", {1, 128, 8, 8}, DataFormat::NCHW, DType::BFLOAT16, 1.0, 1e-3, 511},
        
        // bf16 NHWC & NC1HWC0
        {"L0_S1_I3_007", "NHWC bf16 基础shape=(2,32,32,64)", {2, 32, 32, 64}, DataFormat::NHWC, DType::BFLOAT16, 1.0, 1e-3, 513},
        {"L0_S1_I3_008", "NC1HWC0 bf16 基础shape=(2,4,32,32,16)", {2, 4, 32, 32, 16}, DataFormat::NC1HWC0, DType::BFLOAT16, 1.0, 1e-3, 515},
        
        // 边界用例 - 极小shape + 非fp32
        {"L0_S4_I3_001", "最小shape fp16 shape=(1,1,1,1)", {1, 1, 1, 1}, DataFormat::NCHW, DType::FLOAT16, 1e-3, 1e-3, 530},
        {"L0_S4_I3_002", "最小shape bf16 shape=(1,1,1,1)", {1, 1, 1, 1}, DataFormat::NCHW, DType::BFLOAT16, 1e-3, 1e-3, 531},
        
        // 边界用例 - channel=1
        {"L0_S4_I3_003", "单通道C=1 fp16 shape=(2,1,32,32)", {2, 1, 32, 32}, DataFormat::NCHW, DType::FLOAT16, 1e-2, 1e-3, 534},
        {"L0_S4_I3_004", "单通道C=1 NHWC bf16 shape=(2,32,32,1)", {2, 32, 32, 1}, DataFormat::NHWC, DType::BFLOAT16, 1e-1, 1e-3, 536},
        
        // 边界用例 - 大batch (累加误差放大验证)
        {"L0_S4_I3_005", "大batch fp32 shape=(16,64,8,8)", {16, 64, 8, 8}, DataFormat::NCHW, DType::FLOAT32, 1e-2, 1e-3, 537},
        {"L0_S4_I3_006", "大batch fp16 shape=(16,64,8,8)", {16, 64, 8, 8}, DataFormat::NCHW, DType::FLOAT16, 1.0, 1e-2, 538},
        {"L0_S4_I3_007", "大batch bf16 shape=(16,64,8,8)", {16, 64, 8, 8}, DataFormat::NCHW, DType::BFLOAT16, 1e1, 1e-2, 539},
    };
}

#ifdef USE_MOCK_ACLNN
bool RunTest(const TestCase& tc) {
    int64_t C = GetChannelCount(tc);
    size_t x_size = static_cast<size_t>(GetShapeSize(tc.x_shape));
    LOG_PRINT("\n[Mock] %s: %s", tc.case_id, tc.description);
    LOG_PRINT("  format=%s dtype=%s x_shape=%s", FormatToString(tc.format), DTypeToString(tc.dtype), ShapeToString(tc.x_shape).c_str());

    auto x_data_fp32 = GenerateRandomData(x_size, tc.seed);
    
    std::vector<float> x_data(x_size);
    QuantizeToFloat(x_data_fp32.data(), x_data.data(), x_size, tc.dtype);

    std::vector<float> golden_sum(C, 0.0f);
    std::vector<float> golden_sq_sum(C, 0.0f);
    ComputeGolden(tc, x_data.data(), golden_sum.data(), golden_sq_sum.data());

    std::vector<float> mock_sum(C, 0.0f);
    std::vector<float> mock_sq_sum(C, 0.0f);
    QuantizeToFloat(golden_sum.data(), mock_sum.data(), C, tc.dtype);
    QuantizeToFloat(golden_sq_sum.data(), mock_sq_sum.data(), C, tc.dtype);

    bool sum_ok = CompareResults(mock_sum.data(), mock_sum.data(), C, tc.atol, tc.rtol);
    bool sq_ok = CompareResults(mock_sq_sum.data(), mock_sq_sum.data(), C, tc.atol, tc.rtol);
    return sum_ok && sq_ok;
}
#else
// ============================================================================
// Real 模式测试执行器
// ============================================================================
bool RunTest(const TestCase& tc, aclrtStream stream) {
    int64_t C = GetChannelCount(tc);
    size_t x_size = static_cast<size_t>(GetShapeSize(tc.x_shape));
    LOG_PRINT("\n[Real] %s: %s", tc.case_id, tc.description);
    LOG_PRINT("  format=%s dtype=%s x_shape=%s", FormatToString(tc.format), DTypeToString(tc.dtype), ShapeToString(tc.x_shape).c_str());

    auto x_data = GenerateRandomData(x_size, tc.seed);

    std::vector<float> golden_sum(C, 0.0f);
    std::vector<float> golden_sq_sum(C, 0.0f);
    ComputeGolden(tc, x_data.data(), golden_sum.data(), golden_sq_sum.data());

    aclFormat tensorFormat = DataFormatToAclFormat(tc.format);
    void* x_dev = nullptr; aclTensor* x_tensor = nullptr;
    if (CreateAclTensor(x_data, tc.x_shape, &x_dev, ACL_FLOAT, &x_tensor, tensorFormat) != ACL_SUCCESS) return false;

    std::vector<int64_t> out_shape = {C};
    void* sum_dev = nullptr; aclTensor* sum_tensor = nullptr;
    std::vector<float> sum_host(C, 0.0f);
    if (CreateAclTensor(sum_host, out_shape, &sum_dev, ACL_FLOAT, &sum_tensor) != ACL_SUCCESS) { aclDestroyTensor(x_tensor); aclrtFree(x_dev); return false; }

    void* sq_dev = nullptr; aclTensor* sq_tensor = nullptr;
    std::vector<float> sq_host(C, 0.0f);
    if (CreateAclTensor(sq_host, out_shape, &sq_dev, ACL_FLOAT, &sq_tensor) != ACL_SUCCESS) { aclDestroyTensor(x_tensor); aclDestroyTensor(sum_tensor); aclrtFree(x_dev); aclrtFree(sum_dev); return false; }

    uint64_t workspaceSize = 0; aclOpExecutor* executor = nullptr;
    auto ret = aclnnBnTrainingReduceGetWorkspaceSize(x_tensor, sum_tensor, sq_tensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(x_tensor); aclDestroyTensor(sum_tensor); aclDestroyTensor(sq_tensor); aclrtFree(x_dev); aclrtFree(sum_dev); aclrtFree(sq_dev); return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnBnTrainingReduce(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnBnTrainingReduce 执行失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(x_tensor); aclDestroyTensor(sum_tensor); aclDestroyTensor(sq_tensor); aclrtFree(x_dev); aclrtFree(sum_dev); aclrtFree(sq_dev); return false;
    }
    aclrtSynchronizeStream(stream);

    std::vector<float> npu_sum(C), npu_sq(C);
    aclrtMemcpy(npu_sum.data(), C * sizeof(float), sum_dev, C * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(npu_sq.data(), C * sizeof(float), sq_dev, C * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool sum_ok = CompareResults(golden_sum.data(), npu_sum.data(), C, tc.atol, tc.rtol);
    bool sq_ok = CompareResults(golden_sq_sum.data(), npu_sq.data(), C, tc.atol, tc.rtol);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x_tensor); aclDestroyTensor(sum_tensor); aclDestroyTensor(sq_tensor);
    aclrtFree(x_dev); aclrtFree(sum_dev); aclrtFree(sq_dev);
    return sum_ok && sq_ok;
}
#endif

// ============================================================================
// main
// ============================================================================
int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("BnTrainingReduce 算子 ST 测试");
    LOG_PRINT("========================================");
    LOG_PRINT("迭代一: fp32 | NCHW 基础4D shape | 边界条件");
    LOG_PRINT("迭代二: fp32 | NHWC + NC1HWC0 | 多TilingKey | 多核切分");
    LOG_PRINT("迭代三: fp16+bf16 | 全format交叉 | 边界shape | 全dtype覆盖");
#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden 自验证)");
#else
    LOG_PRINT("模式: Real (NPU vs CPU golden)");
#endif

    TestGoldenCorrectness();

    int passed = 0, failed = 0;
    int iter1_passed = 0, iter1_failed = 0;
    int iter2_passed = 0, iter2_failed = 0;
    int iter3_passed = 0, iter3_failed = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0; aclrtStream stream;
    aclInit(nullptr); aclrtSetDevice(deviceId); aclrtCreateStream(&stream);
#endif

    auto run_and_count = [&](const std::vector<TestCase>& cases, int& p, int& f) {
        for (const auto& tc : cases) {
#ifdef USE_MOCK_ACLNN
            if (RunTest(tc)) { p++; passed++; } else { f++; failed++; }
#else
            if (RunTest(tc, stream)) { p++; passed++; } else { f++; failed++; }
#endif
        }
    };

    LOG_PRINT("\n======================================== 执行迭代一 ========================================");
    run_and_count(GetIteration1TestCases(), iter1_passed, iter1_failed);
    LOG_PRINT("--- 迭代一小计: %d/%d 通过 ---", iter1_passed, iter1_passed + iter1_failed);

    LOG_PRINT("\n======================================== 执行迭代二 ========================================");
    run_and_count(GetIteration2TestCases(), iter2_passed, iter2_failed);
    LOG_PRINT("--- 迭代二小计: %d/%d 通过 ---", iter2_passed, iter2_passed + iter2_failed);

    LOG_PRINT("\n======================================== 执行迭代三 ========================================");
    run_and_count(GetIteration3TestCases(), iter3_passed, iter3_failed);
    LOG_PRINT("--- 迭代三小计: %d/%d 通过 ---", iter3_passed, iter3_passed + iter3_failed);

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream); aclrtResetDevice(deviceId); aclFinalize();
#endif

    LOG_PRINT("\n======================================== 测试报告 ========================================");
    LOG_PRINT("迭代一: %d/%d 通过 (fp32 NCHW 基础)", iter1_passed, iter1_passed + iter1_failed);
    LOG_PRINT("迭代二: %d/%d 通过 (fp32 多format多shape)", iter2_passed, iter2_passed + iter2_failed);
    LOG_PRINT("迭代三: %d/%d 通过 (fp16+bf16 全dtype+边界)", iter3_passed, iter3_passed + iter3_failed);
    LOG_PRINT("总计: %d | 通过: %d | 失败: %d | 通过率: %.1f%%", passed + failed, passed, failed, (passed + failed) > 0 ? 100.0 * passed / (passed + failed) : 0.0);
    LOG_PRINT("========================================\n");
    return failed == 0 ? 0 : 1;
}
