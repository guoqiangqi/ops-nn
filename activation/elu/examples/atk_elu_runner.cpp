#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "../op_api/aclnn_elu.h"

#define CHECK_RET(cond, msg)          \
    do {                              \
        if (!(cond)) {                \
            std::cerr << msg << "\n"; \
            return 1;                 \
        }                             \
    } while (0)

namespace {

enum class DType {
    kFloat16,
    kBFloat16,
    kFloat32,
    kFloat64,
};

enum class TensorMode {
    kNd,
    kNan,
    kPosInf,
    kNegInf,
};

struct TensorSpec {
    TensorMode mode = TensorMode::kNd;
    double meanLo = -3.0;
    double meanHi = 3.0;
    double stdLo = 1.0;
    double stdHi = 5.0;
};

std::vector<int64_t> ParseShape(const std::string &text)
{
    if (text.empty() || text == "-") {
        return {};
    }
    std::vector<int64_t> shape;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            shape.push_back(std::stoll(item));
        }
    }
    return shape;
}

int64_t Numel(const std::vector<int64_t> &shape)
{
    if (shape.empty()) {
        return 1;
    }
    int64_t numel = 1;
    for (auto dim : shape) {
        numel *= dim;
    }
    return numel;
}

std::vector<int64_t> MakeStrides(const std::vector<int64_t> &shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

DType ParseDType(const std::string &text)
{
    if (text == "fp16" || text == "float16") {
        return DType::kFloat16;
    }
    if (text == "bf16" || text == "bfloat16") {
        return DType::kBFloat16;
    }
    if (text == "fp32" || text == "float32") {
        return DType::kFloat32;
    }
    if (text == "fp64" || text == "float64") {
        return DType::kFloat64;
    }
    throw std::runtime_error("unsupported dtype: " + text);
}

aclDataType ToAclDataType(DType dtype)
{
    switch (dtype) {
        case DType::kFloat16:
            return ACL_FLOAT16;
        case DType::kBFloat16:
            return ACL_BF16;
        case DType::kFloat32:
            return ACL_FLOAT;
        case DType::kFloat64:
            return ACL_DOUBLE;
    }
    throw std::runtime_error("bad acl dtype");
}

size_t TypeSize(DType dtype)
{
    switch (dtype) {
        case DType::kFloat16:
        case DType::kBFloat16:
            return 2;
        case DType::kFloat32:
            return 4;
        case DType::kFloat64:
            return 8;
    }
    throw std::runtime_error("bad dtype size");
}

uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16BitsToFloat(uint16_t bits)
{
    uint32_t full = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &full, sizeof(value));
    return value;
}

uint16_t FloatToFp16Bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    uint32_t mantissa = bits & 0x007FFFFFU;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa = (mantissa | 0x00800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mantissa + 0x00001000U) >> 13));
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mantissa + 0x00001000U) >> 13));
}

float Fp16BitsToFloat(uint16_t bits)
{
    uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
    uint32_t exp = (bits >> 10) & 0x1FU;
    uint32_t mantissa = bits & 0x03FFU;
    uint32_t full = 0;
    if (exp == 0) {
        if (mantissa == 0) {
            full = sign;
        } else {
            exp = 1;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1;
                --exp;
            }
            mantissa &= 0x03FFU;
            full = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exp == 0x1F) {
        full = sign | 0x7F800000U | (mantissa << 13);
    } else {
        full = sign | ((exp + 127 - 15) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &full, sizeof(value));
    return value;
}

TensorSpec ParseTensorSpec(const std::string &text)
{
    TensorSpec spec;
    if (text == "nan") {
        spec.mode = TensorMode::kNan;
        return spec;
    }
    if (text == "inf") {
        spec.mode = TensorMode::kPosInf;
        return spec;
    }
    if (text == "-inf") {
        spec.mode = TensorMode::kNegInf;
        return spec;
    }
    if (text.rfind("nd:", 0) == 0) {
        spec.mode = TensorMode::kNd;
        std::stringstream ss(text.substr(3));
        std::string item;
        std::vector<double> values;
        while (std::getline(ss, item, ':')) {
            values.push_back(std::stod(item));
        }
        if (values.size() == 4) {
            spec.meanLo = values[0];
            spec.meanHi = values[1];
            spec.stdLo = values[2];
            spec.stdHi = values[3];
        }
        return spec;
    }
    throw std::runtime_error("unsupported tensor spec: " + text);
}

double ParseScalarValue(const std::string &text)
{
    if (text == "nan") {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (text == "inf") {
        return std::numeric_limits<double>::infinity();
    }
    if (text == "-inf") {
        return -std::numeric_limits<double>::infinity();
    }
    return std::stod(text);
}

bool IsTensorSupported(DType dtype)
{
    return dtype == DType::kFloat16 || dtype == DType::kBFloat16 || dtype == DType::kFloat32;
}

void StoreByDType(std::vector<uint8_t> &buffer, DType dtype, int64_t index, double value)
{
    uint8_t *base = buffer.data() + static_cast<size_t>(index) * TypeSize(dtype);
    switch (dtype) {
        case DType::kFloat16: {
            uint16_t bits = FloatToFp16Bits(static_cast<float>(value));
            std::memcpy(base, &bits, sizeof(bits));
            break;
        }
        case DType::kBFloat16: {
            uint16_t bits = FloatToBf16Bits(static_cast<float>(value));
            std::memcpy(base, &bits, sizeof(bits));
            break;
        }
        case DType::kFloat32: {
            float v = static_cast<float>(value);
            std::memcpy(base, &v, sizeof(v));
            break;
        }
        case DType::kFloat64: {
            std::memcpy(base, &value, sizeof(value));
            break;
        }
    }
}

double LoadByDType(const std::vector<uint8_t> &buffer, DType dtype, int64_t index)
{
    const uint8_t *base = buffer.data() + static_cast<size_t>(index) * TypeSize(dtype);
    switch (dtype) {
        case DType::kFloat16: {
            uint16_t bits = 0;
            std::memcpy(&bits, base, sizeof(bits));
            return static_cast<double>(Fp16BitsToFloat(bits));
        }
        case DType::kBFloat16: {
            uint16_t bits = 0;
            std::memcpy(&bits, base, sizeof(bits));
            return static_cast<double>(Bf16BitsToFloat(bits));
        }
        case DType::kFloat32: {
            float v = 0.0f;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kFloat64: {
            double v = 0.0;
            std::memcpy(&v, base, sizeof(v));
            return v;
        }
    }
    throw std::runtime_error("bad load dtype");
}

void FillTensor(
    std::vector<uint8_t> &buffer, const std::vector<int64_t> &shape, DType dtype, const TensorSpec &spec, uint32_t seed)
{
    int64_t numel = Numel(shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> meanDist(spec.meanLo, spec.meanHi);
    std::uniform_real_distribution<double> stdDist(spec.stdLo, spec.stdHi);
    double mean = meanDist(rng);
    double stdev = std::max(1e-6, stdDist(rng));
    std::normal_distribution<double> nd(mean, stdev);

    for (int64_t i = 0; i < numel; ++i) {
        double value = 0.0;
        switch (spec.mode) {
            case TensorMode::kNan:
                value = std::numeric_limits<double>::quiet_NaN();
                break;
            case TensorMode::kPosInf:
                value = std::numeric_limits<double>::infinity();
                break;
            case TensorMode::kNegInf:
                value = -std::numeric_limits<double>::infinity();
                break;
            case TensorMode::kNd:
                value = nd(rng);
                break;
        }
        StoreByDType(buffer, dtype, i, value);
    }
}

aclTensor *CreateTensor(const std::vector<int64_t> &shape, void *deviceAddr, aclDataType dataType)
{
    auto strides = MakeStrides(shape);
    return aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
}

double Golden(double x, double alpha, double scale, double inputScale)
{
    if (std::isnan(x) || std::isnan(alpha) || std::isnan(scale) || std::isnan(inputScale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x > 0.0) {
        return scale * x;
    }
    return alpha * scale * (std::exp(inputScale * x) - 1.0);
}

bool BothNan(double a, double b)
{
    return std::isnan(a) && std::isnan(b);
}

bool BothInfSameSign(double a, double b)
{
    return std::isinf(a) && std::isinf(b) && std::signbit(a) == std::signbit(b);
}

double AllowedError(DType tensorDtype, double golden)
{
    if (tensorDtype == DType::kFloat32) {
        return 1e-4 + 1e-4 * std::fabs(golden);
    }
    return 8e-3 + 8e-3 * std::fabs(golden);
}

} // namespace

int main(int argc, char **argv)
{
    CHECK_RET(
        argc >= 12,
        "usage: atk_elu_runner shape tensor_dtype tensor_spec alpha_dtype alpha_value scale_dtype scale_value "
        "input_scale_dtype input_scale_value warmup repeat [seed] [case_id]");

    std::vector<int64_t> shape = ParseShape(argv[1]);
    DType tensorDtype = ParseDType(argv[2]);
    TensorSpec tensorSpec = ParseTensorSpec(argv[3]);
    DType alphaDtype = ParseDType(argv[4]);
    double alphaValue = ParseScalarValue(argv[5]);
    DType scaleDtype = ParseDType(argv[6]);
    double scaleValue = ParseScalarValue(argv[7]);
    DType inputScaleDtype = ParseDType(argv[8]);
    double inputScaleValue = ParseScalarValue(argv[9]);
    int warmup = std::atoi(argv[10]);
    int repeat = std::atoi(argv[11]);
    uint32_t seed = (argc >= 13) ? static_cast<uint32_t>(std::strtoul(argv[12], nullptr, 10)) : 1234;
    int caseId = (argc >= 14) ? std::atoi(argv[13]) : -1;

    CHECK_RET(IsTensorSupported(tensorDtype), "tensor dtype not supported by aclnnElu");
    int64_t numel = Numel(shape);

    std::vector<uint8_t> selfHost(static_cast<size_t>(numel) * TypeSize(tensorDtype));
    std::vector<uint8_t> outHost(static_cast<size_t>(numel) * TypeSize(tensorDtype), 0);
    FillTensor(selfHost, shape, tensorDtype, tensorSpec, seed);

    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice failed");
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream failed");

    void *selfDev = nullptr;
    void *outDev = nullptr;
    CHECK_RET(
        aclrtMalloc(&selfDev, selfHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc self failed");
    CHECK_RET(aclrtMalloc(&outDev, outHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc out failed");
    CHECK_RET(
        aclrtMemcpy(selfDev, selfHost.size(), selfHost.data(), selfHost.size(), ACL_MEMCPY_HOST_TO_DEVICE) ==
            ACL_SUCCESS,
        "copy self failed");
    CHECK_RET(
        aclrtMemcpy(outDev, outHost.size(), outHost.data(), outHost.size(), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
        "copy out init failed");

    aclTensor *self = CreateTensor(shape, selfDev, ToAclDataType(tensorDtype));
    aclTensor *out = CreateTensor(shape, outDev, ToAclDataType(tensorDtype));
    CHECK_RET(self != nullptr && out != nullptr, "create tensor failed");

    uint16_t alphaFp16 = FloatToFp16Bits(static_cast<float>(alphaValue));
    uint16_t alphaBf16 = FloatToBf16Bits(static_cast<float>(alphaValue));
    float alphaFp32 = static_cast<float>(alphaValue);
    double alphaFp64 = alphaValue;
    const void *alphaPtr = nullptr;
    switch (alphaDtype) {
        case DType::kFloat16:
            alphaPtr = &alphaFp16;
            break;
        case DType::kBFloat16:
            alphaPtr = &alphaBf16;
            break;
        case DType::kFloat32:
            alphaPtr = &alphaFp32;
            break;
        case DType::kFloat64:
            alphaPtr = &alphaFp64;
            break;
    }

    uint16_t scaleFp16 = FloatToFp16Bits(static_cast<float>(scaleValue));
    uint16_t scaleBf16 = FloatToBf16Bits(static_cast<float>(scaleValue));
    float scaleFp32 = static_cast<float>(scaleValue);
    double scaleFp64 = scaleValue;
    const void *scalePtr = nullptr;
    switch (scaleDtype) {
        case DType::kFloat16:
            scalePtr = &scaleFp16;
            break;
        case DType::kBFloat16:
            scalePtr = &scaleBf16;
            break;
        case DType::kFloat32:
            scalePtr = &scaleFp32;
            break;
        case DType::kFloat64:
            scalePtr = &scaleFp64;
            break;
    }

    uint16_t inputScaleFp16 = FloatToFp16Bits(static_cast<float>(inputScaleValue));
    uint16_t inputScaleBf16 = FloatToBf16Bits(static_cast<float>(inputScaleValue));
    float inputScaleFp32 = static_cast<float>(inputScaleValue);
    double inputScaleFp64 = inputScaleValue;
    const void *inputScalePtr = nullptr;
    switch (inputScaleDtype) {
        case DType::kFloat16:
            inputScalePtr = &inputScaleFp16;
            break;
        case DType::kBFloat16:
            inputScalePtr = &inputScaleBf16;
            break;
        case DType::kFloat32:
            inputScalePtr = &inputScaleFp32;
            break;
        case DType::kFloat64:
            inputScalePtr = &inputScaleFp64;
            break;
    }

    aclScalar *alpha = aclCreateScalar(alphaPtr, ToAclDataType(alphaDtype));
    aclScalar *scale = aclCreateScalar(scalePtr, ToAclDataType(scaleDtype));
    aclScalar *inputScale = aclCreateScalar(inputScalePtr, ToAclDataType(inputScaleDtype));
    CHECK_RET(alpha != nullptr && scale != nullptr && inputScale != nullptr, "create scalar failed");

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto ret = aclnnEluGetWorkspaceSize(self, alpha, scale, inputScale, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::string("aclnnEluGetWorkspaceSize failed, ret=") + std::to_string(ret));

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc workspace failed");
    }

    auto runOnce = [&]() -> bool {
        auto runRet = aclnnElu(workspace, workspaceSize, executor, stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclnnElu failed, ret=" << runRet << "\n";
            return false;
        }
        runRet = aclrtSynchronizeStream(stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclrtSynchronizeStream failed, ret=" << runRet << "\n";
            return false;
        }
        return true;
    };

    for (int i = 0; i < warmup; ++i) {
        CHECK_RET(runOnce(), "warmup run failed");
    }

    std::vector<double> times;
    times.reserve(repeat);
    for (int i = 0; i < repeat; ++i) {
        auto begin = std::chrono::high_resolution_clock::now();
        CHECK_RET(runOnce(), "measured run failed");
        auto end = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(end - begin).count();
        times.push_back(us);
    }

    CHECK_RET(
        aclrtMemcpy(outHost.data(), outHost.size(), outDev, outHost.size(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "copy out failed");

    double maxDiff = 0.0;
    int64_t badCount = 0;
    for (int64_t i = 0; i < numel; ++i) {
        double x = LoadByDType(selfHost, tensorDtype, i);
        double actual = LoadByDType(outHost, tensorDtype, i);
        double golden = Golden(x, alphaValue, scaleValue, inputScaleValue);
        if (BothNan(actual, golden) || BothInfSameSign(actual, golden)) {
            continue;
        }
        double diff = std::fabs(actual - golden);
        maxDiff = std::max(maxDiff, diff);
        if (std::isnan(actual) != std::isnan(golden) || std::isinf(actual) != std::isinf(golden) ||
            diff > AllowedError(tensorDtype, golden)) {
            ++badCount;
        }
    }

    double sum = 0.0;
    for (double t : times) {
        sum += t;
    }
    double avgUs = sum / static_cast<double>(times.size());

    std::cout << "{"
              << "\"case_id\":" << caseId << ","
              << "\"avg_us\":" << avgUs << ","
              << "\"max_abs_diff\":" << maxDiff << ","
              << "\"bad_count\":" << badCount << ","
              << "\"numel\":" << numel << "}" << std::endl;

    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclDestroyScalar(alpha);
    aclDestroyScalar(scale);
    aclDestroyScalar(inputScale);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(selfDev);
    aclrtFree(outDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
