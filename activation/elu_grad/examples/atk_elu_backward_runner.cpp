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
#include "aclnnop/aclnn_elu_backward.h"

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
};

enum class TensorMode {
    kRange,
    kNd,
};

struct TensorSpec {
    TensorMode mode = TensorMode::kRange;
    double low = -10.0;
    double high = 10.0;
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
    if (text.rfind("range:", 0) == 0) {
        spec.mode = TensorMode::kRange;
        std::stringstream ss(text.substr(6));
        std::string item;
        std::vector<double> values;
        while (std::getline(ss, item, ':')) {
            values.push_back(std::stod(item));
        }
        if (values.size() == 2) {
            spec.low = values[0];
            spec.high = values[1];
        }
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
            return;
        }
        case DType::kBFloat16: {
            uint16_t bits = FloatToBf16Bits(static_cast<float>(value));
            std::memcpy(base, &bits, sizeof(bits));
            return;
        }
        case DType::kFloat32: {
            float f = static_cast<float>(value);
            std::memcpy(base, &f, sizeof(f));
            return;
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
            float f = 0.0f;
            std::memcpy(&f, base, sizeof(f));
            return static_cast<double>(f);
        }
    }
    return 0.0;
}

void FillTensor(
    std::vector<uint8_t> &buffer, const std::vector<int64_t> &shape, DType dtype, const TensorSpec &spec, uint32_t seed)
{
    std::mt19937 rng(seed);
    int64_t numel = Numel(shape);
    if (spec.mode == TensorMode::kRange) {
        std::uniform_real_distribution<double> dist(spec.low, spec.high);
        for (int64_t i = 0; i < numel; ++i) {
            StoreByDType(buffer, dtype, i, dist(rng));
        }
        return;
    }
    std::uniform_real_distribution<double> meanDist(spec.meanLo, spec.meanHi);
    std::uniform_real_distribution<double> stdDist(spec.stdLo, spec.stdHi);
    double mean = meanDist(rng);
    double stddev = stdDist(rng);
    std::normal_distribution<double> dist(mean, stddev);
    for (int64_t i = 0; i < numel; ++i) {
        StoreByDType(buffer, dtype, i, dist(rng));
    }
}

aclTensor *CreateTensor(const std::vector<int64_t> &shape, void *deviceAddr, aclDataType dataType)
{
    auto strides = MakeStrides(shape);
    return aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
}

double Golden(double gradOutput, double selfOrResult, double alpha, double scale, double inputScale, bool isResult)
{
    if (std::isnan(gradOutput) || std::isnan(selfOrResult)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (isResult) {
        if (selfOrResult <= 0.0) {
            return gradOutput * inputScale * (selfOrResult + alpha * scale);
        }
        return gradOutput * scale;
    }
    if (selfOrResult <= 0.0) {
        return gradOutput * inputScale * alpha * scale * std::exp(selfOrResult * inputScale);
    }
    return gradOutput * scale;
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
        argc >= 11,
        "usage: atk_elu_backward_runner grad_shape tensor_dtype grad_spec alpha scale input_scale is_result self_spec warmup repeat [seed] [case_id]");

    std::vector<int64_t> shape = ParseShape(argv[1]);
    DType tensorDtype = ParseDType(argv[2]);
    TensorSpec gradSpec = ParseTensorSpec(argv[3]);
    float alpha = std::stof(argv[4]);
    float scale = std::stof(argv[5]);
    float inputScale = std::stof(argv[6]);
    bool isResult = std::string(argv[7]) == "true";
    TensorSpec selfSpec = ParseTensorSpec(argv[8]);
    int warmup = std::atoi(argv[9]);
    int repeat = std::atoi(argv[10]);
    uint32_t seed = (argc >= 12) ? static_cast<uint32_t>(std::strtoul(argv[11], nullptr, 10)) : 1234;
    int caseId = (argc >= 13) ? std::atoi(argv[12]) : -1;

    CHECK_RET(IsTensorSupported(tensorDtype), "tensor dtype not supported by aclnnEluBackward");
    int64_t numel = Numel(shape);

    std::vector<uint8_t> gradOutputHost(static_cast<size_t>(numel) * TypeSize(tensorDtype));
    std::vector<uint8_t> selfOrResultHost(static_cast<size_t>(numel) * TypeSize(tensorDtype));
    std::vector<uint8_t> gradInputHost(static_cast<size_t>(numel) * TypeSize(tensorDtype), 0);
    FillTensor(gradOutputHost, shape, tensorDtype, gradSpec, seed);
    FillTensor(selfOrResultHost, shape, tensorDtype, selfSpec, seed + 17);

    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice failed");
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream failed");

    void *gradOutputDev = nullptr;
    void *selfOrResultDev = nullptr;
    void *gradInputDev = nullptr;
    size_t tensorBytes = gradOutputHost.size();
    CHECK_RET(aclrtMalloc(&gradOutputDev, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc gradOutput failed");
    CHECK_RET(aclrtMalloc(&selfOrResultDev, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc selfOrResult failed");
    CHECK_RET(aclrtMalloc(&gradInputDev, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc gradInput failed");

    CHECK_RET(aclrtMemcpy(gradOutputDev, tensorBytes, gradOutputHost.data(), tensorBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy gradOutput failed");
    CHECK_RET(aclrtMemcpy(selfOrResultDev, tensorBytes, selfOrResultHost.data(), tensorBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy selfOrResult failed");
    CHECK_RET(aclrtMemcpy(gradInputDev, tensorBytes, gradInputHost.data(), tensorBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy gradInput init failed");

    aclTensor *gradOutput = CreateTensor(shape, gradOutputDev, ToAclDataType(tensorDtype));
    aclTensor *selfOrResult = CreateTensor(shape, selfOrResultDev, ToAclDataType(tensorDtype));
    aclTensor *gradInput = CreateTensor(shape, gradInputDev, ToAclDataType(tensorDtype));
    CHECK_RET(gradOutput != nullptr && selfOrResult != nullptr && gradInput != nullptr, "create tensor failed");

    aclScalar *alphaScalar = aclCreateScalar(&alpha, ACL_FLOAT);
    aclScalar *scaleScalar = aclCreateScalar(&scale, ACL_FLOAT);
    aclScalar *inputScaleScalar = aclCreateScalar(&inputScale, ACL_FLOAT);
    CHECK_RET(alphaScalar != nullptr && scaleScalar != nullptr && inputScaleScalar != nullptr, "create scalar failed");

    auto runOnce = [&]() -> bool {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        void *workspace = nullptr;
        auto cleanup = [&]() {
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
            if (executor != nullptr) {
                aclDestroyAclOpExecutor(executor);
            }
        };

        auto wsRet = aclnnEluBackwardGetWorkspaceSize(
            gradOutput, alphaScalar, scaleScalar, inputScaleScalar, isResult, selfOrResult, gradInput,
            &workspaceSize, &executor);
        if (wsRet != ACL_SUCCESS) {
            std::cerr << "aclnnEluBackwardGetWorkspaceSize failed, ret=" << wsRet << "\n";
            const char *recentErr = aclGetRecentErrMsg();
            if (recentErr != nullptr) {
                std::cerr << "acl recent err: " << recentErr << "\n";
            }
            cleanup();
            return false;
        }

        if (workspaceSize > 0) {
            if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                std::cerr << "malloc workspace failed\n";
                cleanup();
                return false;
            }
        }

        auto runRet = aclnnEluBackward(workspace, workspaceSize, executor, stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclnnEluBackward failed, ret=" << runRet << "\n";
            const char *recentErr = aclGetRecentErrMsg();
            if (recentErr != nullptr) {
                std::cerr << "acl recent err: " << recentErr << "\n";
            }
            cleanup();
            return false;
        }
        runRet = aclrtSynchronizeStream(stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclrtSynchronizeStream failed, ret=" << runRet << "\n";
            cleanup();
            return false;
        }
        cleanup();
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
        aclrtMemcpy(gradInputHost.data(), tensorBytes, gradInputDev, tensorBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
        "copy gradInput failed");

    double maxDiff = 0.0;
    int64_t badCount = 0;
    for (int64_t i = 0; i < numel; ++i) {
        double grad = LoadByDType(gradOutputHost, tensorDtype, i);
        double self = LoadByDType(selfOrResultHost, tensorDtype, i);
        double actual = LoadByDType(gradInputHost, tensorDtype, i);
        double golden = Golden(grad, self, alpha, scale, inputScale, isResult);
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

    aclDestroyScalar(alphaScalar);
    aclDestroyScalar(scaleScalar);
    aclDestroyScalar(inputScaleScalar);
    aclDestroyTensor(gradOutput);
    aclDestroyTensor(selfOrResult);
    aclDestroyTensor(gradInput);
    aclrtFree(gradOutputDev);
    aclrtFree(selfOrResultDev);
    aclrtFree(gradInputDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
