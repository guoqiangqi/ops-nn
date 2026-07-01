/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool3d.h"

namespace {
enum class DataType {
    FLOAT32,
    FLOAT16,
    BFLOAT16
};

enum class DataFormat {
    NDHWC,
    NCDHW
};

struct MaxPool3DCase {
    const char *name;
    DataType dtype;
    int64_t n;
    int64_t d;
    int64_t h;
    int64_t w;
    int64_t c;
    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::vector<int64_t> dilation;
    int64_t ceilMode;
    const char *padding;
    std::vector<int64_t> pads;
    DataFormat dataFormat{DataFormat::NDHWC};
    bool fractionalInput{false};
};

struct Spatial3D {
    int64_t d;
    int64_t h;
    int64_t w;
};

struct Padding3D {
    int64_t front;
    int64_t back;
    int64_t top;
    int64_t bottom;
    int64_t left;
    int64_t right;
};

struct ResolvedCase {
    Spatial3D kernel;
    Spatial3D stride;
    Spatial3D dilation;
    Spatial3D output;
    Padding3D padding;
    std::vector<int64_t> xShape;
    std::vector<int64_t> yShape;
};

const std::vector<MaxPool3DCase> CASES = {
    {"case_001_ndhwc_float32_c16", DataType::FLOAT32,
     1, 8, 8, 8, 16, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_002_ndhwc_float16_c32", DataType::FLOAT16,
     1, 8, 8, 8, 32, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_003_ndhwc_bfloat16_c32", DataType::BFLOAT16,
     1, 8, 8, 8, 32, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}, DataFormat::NDHWC, true},
    {"case_004_ncdhw_float32", DataType::FLOAT32,
     1, 16, 8, 8, 8, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}, DataFormat::NCDHW},
    {"case_005_ndhwc_float16_batch8", DataType::FLOAT16,
     8, 4, 4, 4, 8, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_006_ndhwc_float32_medium", DataType::FLOAT32,
     1, 16, 32, 32, 64, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_007_ndhwc_float16_typical", DataType::FLOAT16,
     2, 16, 56, 56, 32, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_008_ndhwc_float32_large_hw", DataType::FLOAT32,
     1, 16, 112, 112, 16, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_009_ndhwc_float16_large_d", DataType::FLOAT16,
     1, 64, 32, 32, 32, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_010_ndhwc_float16_stress", DataType::FLOAT16,
     2, 32, 112, 112, 32, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_011_ndhwc_float32_non_aligned", DataType::FLOAT32,
     1, 5, 7, 9, 17, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}},
    {"case_012_ncdhw_float32_asymmetric", DataType::FLOAT32,
     1, 8, 8, 8, 16, {2, 3, 4}, {1, 2, 2}, {1, 1, 1},
     0, "VALID", {}, DataFormat::NCDHW},
    {"case_013_ncdhw_float32_dilation", DataType::FLOAT32,
     1, 8, 8, 8, 16, {2, 2, 2}, {1, 1, 1}, {2, 2, 2},
     0, "VALID", {}, DataFormat::NCDHW},
    {"case_014_ncdhw_float32_calculated", DataType::FLOAT32,
     1, 8, 8, 8, 16, {3, 3, 3}, {2, 2, 2}, {1, 1, 1},
     0, "CALCULATED", {1, 1, 1, 1, 1, 1}, DataFormat::NCDHW},
    {"case_015_ncdhw_float16_row_group", DataType::FLOAT16,
     1, 8, 9, 8, 4, {2, 2, 2}, {1, 1, 1}, {1, 1, 1},
     0, "VALID", {}, DataFormat::NCDHW},
    {"case_016_ncdhw_float32_row_group_dilation", DataType::FLOAT32,
     1, 8, 8, 8, 4, {2, 2, 2}, {1, 1, 1}, {2, 2, 2},
     0, "VALID", {}, DataFormat::NCDHW}
};

const char *DataTypeName(DataType dtype)
{
    if (dtype == DataType::FLOAT16) {
        return "float16";
    }
    if (dtype == DataType::BFLOAT16) {
        return "bfloat16";
    }
    return "float32";
}

const char *DataFormatName(DataFormat format)
{
    return format == DataFormat::NCDHW ? "NCDHW" : "NDHWC";
}

aclDataType ToAclDataType(DataType dtype)
{
    if (dtype == DataType::FLOAT16) {
        return ACL_FLOAT16;
    }
    if (dtype == DataType::BFLOAT16) {
        return ACL_BF16;
    }
    return ACL_FLOAT;
}

size_t ElementSize(DataType dtype)
{
    return dtype == DataType::FLOAT32 ? sizeof(float) : sizeof(uint16_t);
}

int64_t ShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (const int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

void PrintShape(const char *name, const std::vector<int64_t> &shape)
{
    std::printf("%s: [", name);
    for (size_t i = 0; i < shape.size(); ++i) {
        std::printf("%ld%s", shape[i], i + 1 == shape.size() ? "" : ", ");
    }
    std::printf("]\n");
}

Spatial3D ParseSpatial(const std::vector<int64_t> &value, DataFormat format)
{
    if (value.size() == 1) {
        return {value[0], value[0], value[0]};
    }
    if (value.size() == 3) {
        return {value[0], value[1], value[2]};
    }
    if (format == DataFormat::NCDHW) {
        return {value[2], value[3], value[4]};
    }
    return {value[1], value[2], value[3]};
}

int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return value / divisor + (value % divisor != 0 ? 1 : 0);
}

int64_t EffectiveKernel(int64_t kernel, int64_t dilation)
{
    return (kernel - 1) * dilation + 1;
}

void ResolveSameDimension(int64_t input, int64_t effectiveKernel, int64_t stride,
                          int64_t &output, int64_t &before, int64_t &after)
{
    output = CeilDiv(input, stride);
    const int64_t required = (output - 1) * stride + effectiveKernel;
    const int64_t total = std::max<int64_t>(0, required - input);
    before = total / 2;
    after = total - before;
}

int64_t ResolveExplicitDimension(int64_t input, int64_t effectiveKernel,
                                 int64_t stride, int64_t before, int64_t after,
                                 bool ceilMode)
{
    const int64_t numerator = input + before + after - effectiveKernel;
    int64_t output = (ceilMode ? CeilDiv(numerator, stride) : numerator / stride) + 1;
    if (ceilMode && output > 0 && (output - 1) * stride >= input + before) {
        --output;
    }
    return output;
}

ResolvedCase ResolveCase(const MaxPool3DCase &testCase)
{
    ResolvedCase result{};
    result.kernel = ParseSpatial(testCase.ksize, testCase.dataFormat);
    result.stride = ParseSpatial(testCase.strides, testCase.dataFormat);
    result.dilation = ParseSpatial(testCase.dilation, testCase.dataFormat);
    result.padding = {0, 0, 0, 0, 0, 0};
    if (testCase.pads.size() == 6) {
        result.padding = {
            testCase.pads[0], testCase.pads[1], testCase.pads[2],
            testCase.pads[3], testCase.pads[4], testCase.pads[5]};
    }

    const Spatial3D effective{
        EffectiveKernel(result.kernel.d, result.dilation.d),
        EffectiveKernel(result.kernel.h, result.dilation.h),
        EffectiveKernel(result.kernel.w, result.dilation.w)};
    if (std::strcmp(testCase.padding, "SAME") == 0) {
        ResolveSameDimension(testCase.d, effective.d, result.stride.d,
                             result.output.d, result.padding.front, result.padding.back);
        ResolveSameDimension(testCase.h, effective.h, result.stride.h,
                             result.output.h, result.padding.top, result.padding.bottom);
        ResolveSameDimension(testCase.w, effective.w, result.stride.w,
                             result.output.w, result.padding.left, result.padding.right);
    } else {
        const bool ceilMode = testCase.ceilMode != 0;
        result.output = {
            ResolveExplicitDimension(testCase.d, effective.d, result.stride.d,
                                     result.padding.front, result.padding.back, ceilMode),
            ResolveExplicitDimension(testCase.h, effective.h, result.stride.h,
                                     result.padding.top, result.padding.bottom, ceilMode),
            ResolveExplicitDimension(testCase.w, effective.w, result.stride.w,
                                     result.padding.left, result.padding.right, ceilMode)};
    }

    if (testCase.dataFormat == DataFormat::NCDHW) {
        result.xShape = {testCase.n, testCase.c, testCase.d, testCase.h, testCase.w};
        result.yShape = {testCase.n, testCase.c,
                         result.output.d, result.output.h, result.output.w};
    } else {
        result.xShape = {testCase.n, testCase.d, testCase.h, testCase.w, testCase.c};
        result.yShape = {testCase.n, result.output.d,
                         result.output.h, result.output.w, testCase.c};
    }
    return result;
}

uint16_t FloatToBFloat16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exponent = bits & 0x7F800000U;
    const uint32_t mantissa = bits & 0x007FFFFFU;
    if (exponent == 0x7F800000U && mantissa != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    const uint32_t roundingBias = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + roundingBias) >> 16);
}

float BFloat16BitsToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToFloat16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t exponent = (bits >> 23) & 0xFFU;
    const uint32_t mantissa = bits & 0x7FFFFFU;

    if (exponent == 0xFFU) {
        return static_cast<uint16_t>(sign | (mantissa == 0 ? 0x7C00U : 0x7E00U));
    }
    const int32_t halfExponent = static_cast<int32_t>(exponent) - 127 + 15;
    if (halfExponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (halfExponent <= 0) {
        if (halfExponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        uint32_t valueMantissa = mantissa | 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - halfExponent);
        uint32_t halfMantissa = valueMantissa >> shift;
        const uint32_t remainder = valueMantissa & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (halfMantissa & 1U) != 0)) {
            ++halfMantissa;
        }
        return static_cast<uint16_t>(sign | halfMantissa);
    }

    uint32_t halfMantissa = mantissa >> 13;
    const uint32_t remainder = mantissa & 0x1FFFU;
    uint32_t result = sign | (static_cast<uint32_t>(halfExponent) << 10) | halfMantissa;
    if (remainder > 0x1000U || (remainder == 0x1000U && (halfMantissa & 1U) != 0)) {
        ++result;
    }
    return static_cast<uint16_t>(result);
}

float Float16BitsToFloat(uint16_t value)
{
    const uint32_t sign = (static_cast<uint32_t>(value & 0x8000U)) << 16;
    uint32_t exponent = (value >> 10) & 0x1FU;
    uint32_t mantissa = value & 0x03FFU;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int32_t unbiased = -14;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            mantissa &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(unbiased + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1FU) {
        bits = sign | 0x7F800000U | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float InputValue(uint64_t index, bool fractional)
{
    if (fractional) {
        return static_cast<float>(static_cast<int64_t>((index * 17) % 83) - 41) /
                   7.0F + 0.03125F;
    }
    return static_cast<float>((index * 13) % 97) - 48.0F;
}

void BuildInput(const MaxPool3DCase &testCase, int64_t length,
                std::vector<uint8_t> &raw, std::vector<float> &decoded)
{
    raw.resize(static_cast<size_t>(length) * ElementSize(testCase.dtype));
    decoded.resize(static_cast<size_t>(length));
    for (int64_t i = 0; i < length; ++i) {
        const float value = InputValue(static_cast<uint64_t>(i), testCase.fractionalInput);
        if (testCase.dtype == DataType::FLOAT32) {
            std::memcpy(raw.data() + static_cast<size_t>(i) * sizeof(float),
                        &value, sizeof(value));
            decoded[static_cast<size_t>(i)] = value;
        } else {
            const uint16_t bits = testCase.dtype == DataType::FLOAT16 ?
                FloatToFloat16Bits(value) : FloatToBFloat16Bits(value);
            std::memcpy(raw.data() + static_cast<size_t>(i) * sizeof(uint16_t),
                        &bits, sizeof(bits));
            decoded[static_cast<size_t>(i)] =
                testCase.dtype == DataType::FLOAT16 ?
                Float16BitsToFloat(bits) : BFloat16BitsToFloat(bits);
        }
    }
}

std::vector<float> DecodeOutput(const std::vector<uint8_t> &raw, DataType dtype)
{
    const size_t count = raw.size() / ElementSize(dtype);
    std::vector<float> output(count);
    for (size_t i = 0; i < count; ++i) {
        if (dtype == DataType::FLOAT32) {
            std::memcpy(&output[i], raw.data() + i * sizeof(float), sizeof(float));
        } else {
            uint16_t bits = 0;
            std::memcpy(&bits, raw.data() + i * sizeof(uint16_t), sizeof(bits));
            output[i] = dtype == DataType::FLOAT16 ?
                Float16BitsToFloat(bits) : BFloat16BitsToFloat(bits);
        }
    }
    return output;
}

uint64_t InputIndex(const MaxPool3DCase &testCase, int64_t n, int64_t d,
                    int64_t h, int64_t w, int64_t c)
{
    if (testCase.dataFormat == DataFormat::NCDHW) {
        return ((((n * testCase.c + c) * testCase.d + d) * testCase.h + h) *
                testCase.w + w);
    }
    return ((((n * testCase.d + d) * testCase.h + h) * testCase.w + w) *
            testCase.c + c);
}

uint64_t OutputIndex(const MaxPool3DCase &testCase, const ResolvedCase &resolved,
                     int64_t n, int64_t d, int64_t h, int64_t w, int64_t c)
{
    if (testCase.dataFormat == DataFormat::NCDHW) {
        return ((((n * testCase.c + c) * resolved.output.d + d) *
                 resolved.output.h + h) * resolved.output.w + w);
    }
    return ((((n * resolved.output.d + d) * resolved.output.h + h) *
             resolved.output.w + w) * testCase.c + c);
}

std::vector<float> MaxPool3DReference(const MaxPool3DCase &testCase,
                                      const ResolvedCase &resolved,
                                      const std::vector<float> &input)
{
    std::vector<float> output(
        static_cast<size_t>(ShapeSize(resolved.yShape)),
        -std::numeric_limits<float>::infinity());
    for (int64_t n = 0; n < testCase.n; ++n) {
        for (int64_t od = 0; od < resolved.output.d; ++od) {
            for (int64_t oh = 0; oh < resolved.output.h; ++oh) {
                for (int64_t ow = 0; ow < resolved.output.w; ++ow) {
                    for (int64_t c = 0; c < testCase.c; ++c) {
                        bool hasValue = false;
                        float maxValue = -std::numeric_limits<float>::infinity();
                        for (int64_t kd = 0; kd < resolved.kernel.d; ++kd) {
                            const int64_t id = od * resolved.stride.d +
                                kd * resolved.dilation.d - resolved.padding.front;
                            for (int64_t kh = 0; kh < resolved.kernel.h; ++kh) {
                                const int64_t ih = oh * resolved.stride.h +
                                    kh * resolved.dilation.h - resolved.padding.top;
                                for (int64_t kw = 0; kw < resolved.kernel.w; ++kw) {
                                    const int64_t iw = ow * resolved.stride.w +
                                        kw * resolved.dilation.w - resolved.padding.left;
                                    if (id < 0 || id >= testCase.d ||
                                        ih < 0 || ih >= testCase.h ||
                                        iw < 0 || iw >= testCase.w) {
                                        continue;
                                    }
                                    const float value = input[InputIndex(
                                        testCase, n, id, ih, iw, c)];
                                    if (!hasValue || value > maxValue) {
                                        hasValue = true;
                                        maxValue = value;
                                    }
                                }
                            }
                        }
                        output[OutputIndex(testCase, resolved, n, od, oh, ow, c)] =
                            hasValue ? maxValue :
                            -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }
    }
    return output;
}

int CreateTensor(const std::vector<uint8_t> &hostData,
                 const std::vector<int64_t> &shape, aclDataType dtype,
                 void **deviceAddr, aclTensor **tensor)
{
    const size_t bytes = hostData.size();
    aclError ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                              ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

void PrintValues(const char *name, const std::vector<float> &values)
{
    constexpr size_t PRINT_COUNT = 20;
    std::printf("%s: ", name);
    for (size_t i = 0; i < std::min(values.size(), PRINT_COUNT); ++i) {
        std::printf("%g ", values[i]);
    }
    if (values.size() > PRINT_COUNT) {
        std::printf("...");
    }
    std::printf("\n");
}

int RunCase(const MaxPool3DCase &testCase, aclrtStream stream, bool checkAccuracy)
{
    const ResolvedCase resolved = ResolveCase(testCase);
    const int64_t inputLength = ShapeSize(resolved.xShape);
    const int64_t outputLength = ShapeSize(resolved.yShape);
    std::vector<uint8_t> inputRaw;
    std::vector<float> inputDecoded;
    BuildInput(testCase, inputLength, inputRaw, inputDecoded);
    std::vector<uint8_t> outputRaw(
        static_cast<size_t>(outputLength) * ElementSize(testCase.dtype), 0);
    std::vector<float> golden;
    if (checkAccuracy) {
        golden = MaxPool3DReference(testCase, resolved, inputDecoded);
    }

    void *xDevice = nullptr;
    void *yDevice = nullptr;
    void *workspace = nullptr;
    aclTensor *x = nullptr;
    aclTensor *y = nullptr;
    aclIntArray *ksize = nullptr;
    aclIntArray *strides = nullptr;
    aclIntArray *pads = nullptr;
    aclIntArray *dilation = nullptr;
    char paddingValue[16] = {};
    char dataFormatValue[16] = {};
    std::snprintf(paddingValue, sizeof(paddingValue), "%s", testCase.padding);
    std::snprintf(dataFormatValue, sizeof(dataFormatValue), "%s",
                  DataFormatName(testCase.dataFormat));

    int result = 1;
    aclError ret = CreateTensor(
        inputRaw, resolved.xShape, ToAclDataType(testCase.dtype), &xDevice, &x);
    if (ret != ACL_SUCCESS) {
        std::printf("Create input tensor failed, error=%d\n", static_cast<int>(ret));
        goto CLEANUP;
    }
    ret = CreateTensor(
        outputRaw, resolved.yShape, ToAclDataType(testCase.dtype), &yDevice, &y);
    if (ret != ACL_SUCCESS) {
        std::printf("Create output tensor failed, error=%d\n", static_cast<int>(ret));
        goto CLEANUP;
    }

    {
        std::vector<int64_t> normalizedPads =
            testCase.pads.empty() ? std::vector<int64_t>{0, 0, 0, 0, 0, 0} :
                                    testCase.pads;
        ksize = aclCreateIntArray(testCase.ksize.data(), testCase.ksize.size());
        strides = aclCreateIntArray(testCase.strides.data(), testCase.strides.size());
        pads = aclCreateIntArray(normalizedPads.data(), normalizedPads.size());
        dilation = aclCreateIntArray(testCase.dilation.data(), testCase.dilation.size());
    }
    if (ksize == nullptr || strides == nullptr || pads == nullptr || dilation == nullptr) {
        std::printf("Create aclIntArray failed.\n");
        goto CLEANUP;
    }

    {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        ret = aclnnMaxPool3dGetWorkspaceSize(
            x, ksize, strides, paddingValue, pads, dilation,
            testCase.ceilMode, dataFormatValue, y,
            &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::printf("aclnnMaxPool3dGetWorkspaceSize failed, error=%d\n",
                        static_cast<int>(ret));
            goto CLEANUP;
        }
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                std::printf("Allocate workspace failed, error=%d\n",
                            static_cast<int>(ret));
                goto CLEANUP;
            }
        }
        ret = aclnnMaxPool3d(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            std::printf("aclnnMaxPool3d failed, error=%d\n", static_cast<int>(ret));
            goto CLEANUP;
        }
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            std::printf("aclrtSynchronizeStream failed, error=%d\n",
                        static_cast<int>(ret));
            goto CLEANUP;
        }
    }

    ret = aclrtMemcpy(outputRaw.data(), outputRaw.size(), yDevice, outputRaw.size(),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::printf("Copy output failed, error=%d\n", static_cast<int>(ret));
        goto CLEANUP;
    }

    {
        const std::vector<float> output = DecodeOutput(outputRaw, testCase.dtype);
        const float tolerance =
            testCase.dtype == DataType::BFLOAT16 ? 5.0e-2F :
            (testCase.dtype == DataType::FLOAT16 ? 1.0e-3F : 0.0F);
        size_t mismatch = output.size();
        if (checkAccuracy) {
            for (size_t i = 0; i < output.size(); ++i) {
                if (output[i] != golden[i] &&
                    std::fabs(output[i] - golden[i]) > tolerance) {
                    mismatch = i;
                    break;
                }
            }
        }

        std::printf("\nCase: %s\n", testCase.name);
        std::printf("dtype=%s, data_format=%s, padding=%s\n",
                    DataTypeName(testCase.dtype),
                    DataFormatName(testCase.dataFormat), testCase.padding);
        PrintShape("Input shape", resolved.xShape);
        PrintShape("Output shape", resolved.yShape);
        PrintValues("Output", output);
        if (!checkAccuracy) {
            std::printf("[Success] Operator execution completed; accuracy check skipped.\n");
            result = 0;
        } else {
            PrintValues("Golden", golden);
            if (mismatch == output.size()) {
                std::printf("[Success] Case accuracy check has passed.\n");
                result = 0;
            } else {
                std::printf("[Failed] First mismatch: index=%zu, output=%g, golden=%g, tolerance=%g\n",
                            mismatch, output[mismatch], golden[mismatch], tolerance);
            }
        }
    }

CLEANUP:
    if (ksize != nullptr) {
        aclDestroyIntArray(ksize);
    }
    if (strides != nullptr) {
        aclDestroyIntArray(strides);
    }
    if (pads != nullptr) {
        aclDestroyIntArray(pads);
    }
    if (dilation != nullptr) {
        aclDestroyIntArray(dilation);
    }
    if (x != nullptr) {
        aclDestroyTensor(x);
    }
    if (y != nullptr) {
        aclDestroyTensor(y);
    }
    if (xDevice != nullptr) {
        aclrtFree(xDevice);
    }
    if (yDevice != nullptr) {
        aclrtFree(yDevice);
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    return result;
}

void PrintUsage(const char *program)
{
    std::printf("Usage:\n");
    std::printf("  %s                              Run all sixteen cases\n", program);
    std::printf("  %s --list          List case names\n", program);
    std::printf("  %s --case <name> [--no-check]   Run one case\n", program);
    std::printf("  %s --no-check                   Run all cases without CPU golden\n", program);
}
}  // namespace

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--list") {
        for (const auto &testCase : CASES) {
            std::printf("%s\n", testCase.name);
        }
        return 0;
    }

    const MaxPool3DCase *selected = nullptr;
    bool checkAccuracy = true;
    std::string selectedName;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--no-check") {
            checkAccuracy = false;
        } else if (argument == "--case" && index + 1 < argc) {
            selectedName = argv[++index];
        } else {
            PrintUsage(argv[0]);
            return 2;
        }
    }
    if (!selectedName.empty()) {
        for (const auto &testCase : CASES) {
            if (testCase.name == selectedName) {
                selected = &testCase;
                break;
            }
        }
        if (selected == nullptr) {
            std::printf("Unknown case: %s\n", selectedName.c_str());
            PrintUsage(argv[0]);
            return 2;
        }
    }

    constexpr int32_t DEVICE_ID = 0;
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::printf("aclInit failed, error=%d\n", static_cast<int>(ret));
        return ret;
    }
    ret = aclrtSetDevice(DEVICE_ID);
    if (ret != ACL_SUCCESS) {
        std::printf("aclrtSetDevice failed, error=%d\n", static_cast<int>(ret));
        aclFinalize();
        return ret;
    }

    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::printf("aclrtCreateStream failed, error=%d\n", static_cast<int>(ret));
        aclrtResetDevice(DEVICE_ID);
        aclFinalize();
        return ret;
    }

    uint32_t failed = 0;
    if (selected != nullptr) {
        failed += RunCase(*selected, stream, checkAccuracy);
    } else {
        for (const auto &testCase : CASES) {
            failed += RunCase(testCase, stream, checkAccuracy);
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(DEVICE_ID);
    aclFinalize();

    if (failed == 0) {
        std::printf("\n[Success] All selected MaxPool3d cases passed.\n");
        return 0;
    }
    std::printf("\n[Failed] %u MaxPool3d case(s) failed.\n", failed);
    return 1;
}
