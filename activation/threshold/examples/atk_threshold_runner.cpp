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
#include "aclnnop/aclnn_threshold.h"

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
    kInt8,
    kUint8,
    kInt16,
    kInt32,
    kInt64,
};

struct RangeSpec {
    double low = -10.0;
    double high = 10.0;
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
    if (text == "int8") {
        return DType::kInt8;
    }
    if (text == "uint8") {
        return DType::kUint8;
    }
    if (text == "int16") {
        return DType::kInt16;
    }
    if (text == "int32") {
        return DType::kInt32;
    }
    if (text == "int64") {
        return DType::kInt64;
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
        case DType::kInt8:
            return ACL_INT8;
        case DType::kUint8:
            return ACL_UINT8;
        case DType::kInt16:
            return ACL_INT16;
        case DType::kInt32:
            return ACL_INT32;
        case DType::kInt64:
            return ACL_INT64;
    }
    throw std::runtime_error("bad acl dtype");
}

size_t TypeSize(DType dtype)
{
    switch (dtype) {
        case DType::kFloat16:
        case DType::kBFloat16:
        case DType::kInt16:
            return 2;
        case DType::kFloat32:
        case DType::kInt32:
            return 4;
        case DType::kInt8:
        case DType::kUint8:
            return 1;
        case DType::kInt64:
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

RangeSpec ParseRangeSpec(const std::string &text)
{
    RangeSpec spec;
    if (text.rfind("range:", 0) != 0) {
        throw std::runtime_error("unsupported range spec: " + text);
    }
    std::stringstream ss(text.substr(6));
    std::string item;
    std::vector<double> values;
    while (std::getline(ss, item, ':')) {
        values.push_back(std::stod(item));
    }
    if (values.size() == 2) {
        spec.low = values[0];
        spec.high = values[1];
    } else if (values.size() == 1) {
        spec.low = values[0];
        spec.high = values[0];
    }
    return spec;
}

double ClampToDType(double value, DType dtype)
{
    switch (dtype) {
        case DType::kUint8:
            return std::min(255.0, std::max(0.0, std::round(value)));
        case DType::kInt8:
            return std::min(127.0, std::max(-128.0, std::round(value)));
        case DType::kInt16:
            return std::min(32767.0, std::max(-32768.0, std::round(value)));
        case DType::kInt32:
            return std::min(static_cast<double>(std::numeric_limits<int32_t>::max()),
                            std::max(static_cast<double>(std::numeric_limits<int32_t>::min()), std::round(value)));
        case DType::kInt64:
            return std::round(value);
        case DType::kFloat16:
        case DType::kBFloat16:
        case DType::kFloat32:
            return value;
    }
    return value;
}

void StoreByDType(std::vector<uint8_t> &buffer, DType dtype, int64_t index, double value)
{
    uint8_t *base = buffer.data() + static_cast<size_t>(index) * TypeSize(dtype);
    double castValue = ClampToDType(value, dtype);
    switch (dtype) {
        case DType::kFloat16: {
            uint16_t bits = FloatToFp16Bits(static_cast<float>(castValue));
            std::memcpy(base, &bits, sizeof(bits));
            return;
        }
        case DType::kBFloat16: {
            uint16_t bits = FloatToBf16Bits(static_cast<float>(castValue));
            std::memcpy(base, &bits, sizeof(bits));
            return;
        }
        case DType::kFloat32: {
            float v = static_cast<float>(castValue);
            std::memcpy(base, &v, sizeof(v));
            return;
        }
        case DType::kInt8: {
            int8_t v = static_cast<int8_t>(castValue);
            std::memcpy(base, &v, sizeof(v));
            return;
        }
        case DType::kUint8: {
            uint8_t v = static_cast<uint8_t>(castValue);
            std::memcpy(base, &v, sizeof(v));
            return;
        }
        case DType::kInt16: {
            int16_t v = static_cast<int16_t>(castValue);
            std::memcpy(base, &v, sizeof(v));
            return;
        }
        case DType::kInt32: {
            int32_t v = static_cast<int32_t>(castValue);
            std::memcpy(base, &v, sizeof(v));
            return;
        }
        case DType::kInt64: {
            int64_t v = static_cast<int64_t>(castValue);
            std::memcpy(base, &v, sizeof(v));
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
            float v = 0.0f;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kInt8: {
            int8_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kUint8: {
            uint8_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kInt16: {
            int16_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kInt32: {
            int32_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kInt64: {
            int64_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
    }
    return 0.0;
}

double GenerateValue(DType dtype, const RangeSpec &spec, uint32_t seed)
{
    std::mt19937 rng(seed);
    if (dtype == DType::kFloat16 || dtype == DType::kBFloat16 || dtype == DType::kFloat32) {
        std::uniform_real_distribution<double> dist(spec.low, spec.high);
        return dist(rng);
    }
    int64_t lo = static_cast<int64_t>(std::llround(spec.low));
    int64_t hi = static_cast<int64_t>(std::llround(spec.high));
    if (dtype == DType::kUint8) {
        lo = std::max<int64_t>(0, lo);
        hi = std::max<int64_t>(0, hi);
    }
    if (lo > hi) {
        std::swap(lo, hi);
    }
    std::uniform_int_distribution<int64_t> dist(lo, hi);
    return static_cast<double>(dist(rng));
}

void FillTensor(std::vector<uint8_t> &buffer, const std::vector<int64_t> &shape, DType dtype, const RangeSpec &spec, uint32_t seed)
{
    int64_t numel = Numel(shape);
    std::mt19937 rng(seed);
    if (dtype == DType::kFloat16 || dtype == DType::kBFloat16 || dtype == DType::kFloat32) {
        std::uniform_real_distribution<double> dist(spec.low, spec.high);
        for (int64_t i = 0; i < numel; ++i) {
            StoreByDType(buffer, dtype, i, dist(rng));
        }
        return;
    }
    int64_t lo = static_cast<int64_t>(std::llround(spec.low));
    int64_t hi = static_cast<int64_t>(std::llround(spec.high));
    if (dtype == DType::kUint8) {
        lo = std::max<int64_t>(0, lo);
        hi = std::max<int64_t>(0, hi);
    }
    if (lo > hi) {
        std::swap(lo, hi);
    }
    std::uniform_int_distribution<int64_t> dist(lo, hi);
    for (int64_t i = 0; i < numel; ++i) {
        StoreByDType(buffer, dtype, i, static_cast<double>(dist(rng)));
    }
}

std::vector<uint8_t> MakeScalarStorage(DType dtype, double value)
{
    std::vector<uint8_t> storage(TypeSize(dtype), 0);
    StoreByDType(storage, dtype, 0, value);
    return storage;
}

aclTensor *CreateTensor(const std::vector<int64_t> &shape, void *deviceAddr, aclDataType dataType)
{
    auto strides = MakeStrides(shape);
    return aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
}

double Golden(double self, double threshold, double value)
{
    return self > threshold ? self : value;
}

double AllowedError(DType dtype, double golden)
{
    if (dtype == DType::kFloat32) {
        return 1e-5 + 1e-5 * std::fabs(golden);
    }
    if (dtype == DType::kFloat16 || dtype == DType::kBFloat16) {
        return 8e-3 + 8e-3 * std::fabs(golden);
    }
    return 0.0;
}

} // namespace

int main(int argc, char **argv)
{
    CHECK_RET(
        argc >= 8,
        "usage: atk_threshold_runner self_shape tensor_dtype self_spec threshold_spec value_spec warmup repeat [seed] [case_id]");

    std::vector<int64_t> shape = ParseShape(argv[1]);
    DType dtype = ParseDType(argv[2]);
    RangeSpec selfSpec = ParseRangeSpec(argv[3]);
    RangeSpec thresholdSpec = ParseRangeSpec(argv[4]);
    RangeSpec valueSpec = ParseRangeSpec(argv[5]);
    int warmup = std::atoi(argv[6]);
    int repeat = std::atoi(argv[7]);
    uint32_t seed = (argc >= 9) ? static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)) : 1234;
    int caseId = (argc >= 10) ? std::atoi(argv[9]) : -1;

    int64_t numel = Numel(shape);
    std::vector<uint8_t> selfHost(static_cast<size_t>(numel) * TypeSize(dtype));
    std::vector<uint8_t> outHost(static_cast<size_t>(numel) * TypeSize(dtype), 0);
    FillTensor(selfHost, shape, dtype, selfSpec, seed);
    double thresholdValue = GenerateValue(dtype, thresholdSpec, seed + 17);
    double valueValue = GenerateValue(dtype, valueSpec, seed + 29);
    auto thresholdStorage = MakeScalarStorage(dtype, thresholdValue);
    auto valueStorage = MakeScalarStorage(dtype, valueValue);

    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, "aclrtSetDevice failed");
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream failed");

    void *selfDev = nullptr;
    void *outDev = nullptr;
    size_t tensorBytes = selfHost.size();
    CHECK_RET(aclrtMalloc(&selfDev, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc self failed");
    CHECK_RET(aclrtMalloc(&outDev, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, "malloc out failed");
    CHECK_RET(aclrtMemcpy(selfDev, tensorBytes, selfHost.data(), tensorBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy self failed");
    CHECK_RET(aclrtMemcpy(outDev, tensorBytes, outHost.data(), tensorBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
              "copy out init failed");

    aclTensor *self = CreateTensor(shape, selfDev, ToAclDataType(dtype));
    aclTensor *out = CreateTensor(shape, outDev, ToAclDataType(dtype));
    CHECK_RET(self != nullptr && out != nullptr, "create tensor failed");

    aclScalar *threshold = aclCreateScalar(thresholdStorage.data(), ToAclDataType(dtype));
    aclScalar *value = aclCreateScalar(valueStorage.data(), ToAclDataType(dtype));
    CHECK_RET(threshold != nullptr && value != nullptr, "create scalar failed");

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

        auto wsRet = aclnnThresholdGetWorkspaceSize(self, threshold, value, out, &workspaceSize, &executor);
        if (wsRet != ACL_SUCCESS) {
            std::cerr << "aclnnThresholdGetWorkspaceSize failed, ret=" << wsRet << "\n";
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

        auto runRet = aclnnThreshold(workspace, workspaceSize, executor, stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclnnThreshold failed, ret=" << runRet << "\n";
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

    CHECK_RET(aclrtMemcpy(outHost.data(), tensorBytes, outDev, tensorBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              "copy out failed");

    double thresholdAsDouble = LoadByDType(thresholdStorage, dtype, 0);
    double valueAsDouble = LoadByDType(valueStorage, dtype, 0);
    double maxDiff = 0.0;
    int64_t badCount = 0;
    for (int64_t i = 0; i < numel; ++i) {
        double input = LoadByDType(selfHost, dtype, i);
        double actual = LoadByDType(outHost, dtype, i);
        double golden = Golden(input, thresholdAsDouble, valueAsDouble);
        double diff = std::fabs(actual - golden);
        maxDiff = std::max(maxDiff, diff);
        if (diff > AllowedError(dtype, golden)) {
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
              << "\"threshold\":" << thresholdAsDouble << ","
              << "\"value\":" << valueAsDouble << ","
              << "\"max_abs_diff\":" << maxDiff << ","
              << "\"bad_count\":" << badCount << ","
              << "\"numel\":" << numel << "}" << std::endl;

    aclDestroyScalar(threshold);
    aclDestroyScalar(value);
    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclrtFree(selfDev);
    aclrtFree(outDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
