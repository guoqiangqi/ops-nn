#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#ifdef USE_OFFICIAL_ACLNN_THRESHOLD
#include "aclnnop/aclnn_threshold_v2.h"
#else
#include "../op_host/op_api/aclnn_threshold_v2.h"
#endif

#define CHECK_RET(cond, msg)          \
    do {                              \
        if (!(cond)) {                \
            std::cerr << msg << "\n"; \
            return 1;                 \
        }                             \
    } while (0)

namespace {

enum class RunMode {
    kRun,
    kWorkspaceOnly,
};

enum class DType {
    kFloat16,
    kBFloat16,
    kFloat32,
    kInt8,
    kUInt8,
    kInt16,
    kInt32,
    kInt64,
};

enum class TensorMode {
    kRange,
    kConstant,
    kNd,
};

struct TensorSpec {
    TensorMode mode = TensorMode::kRange;
    double low = -10.0;
    double high = 10.0;
    double constant = 0.0;
    double meanLo = -3.0;
    double meanHi = 3.0;
    double stdLo = 1.0;
    double stdHi = 5.0;
};

double SampleSpecValue(const TensorSpec &spec, uint32_t seed)
{
    std::mt19937 rng(seed);
    switch (spec.mode) {
        case TensorMode::kRange: {
            std::uniform_real_distribution<double> dist(spec.low, spec.high);
            return dist(rng);
        }
        case TensorMode::kConstant:
            return spec.constant;
        case TensorMode::kNd: {
            std::uniform_real_distribution<double> meanDist(spec.meanLo, spec.meanHi);
            std::uniform_real_distribution<double> stdDist(spec.stdLo, spec.stdHi);
            double mean = meanDist(rng);
            double stdev = std::max(1e-6, stdDist(rng));
            std::normal_distribution<double> nd(mean, stdev);
            return nd(rng);
        }
    }
    return 0.0;
}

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

bool NumelWithOverflowCheck(const std::vector<int64_t> &shape, int64_t &numel)
{
    numel = 1;
    if (shape.empty()) {
        return true;
    }
    for (auto dim : shape) {
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            numel = 0;
            continue;
        }
        if (numel > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        numel *= dim;
    }
    return true;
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
        return DType::kUInt8;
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

RunMode ParseRunMode(const std::string &text)
{
    if (text == "run") {
        return RunMode::kRun;
    }
    if (text == "workspace" || text == "getws") {
        return RunMode::kWorkspaceOnly;
    }
    throw std::runtime_error("unsupported run mode: " + text);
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
        case DType::kUInt8:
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
        case DType::kUInt8:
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
    if (text.rfind("const:", 0) == 0) {
        spec.mode = TensorMode::kConstant;
        spec.constant = std::stod(text.substr(6));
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
        case DType::kInt8: {
            int8_t v = static_cast<int8_t>(std::llround(value));
            std::memcpy(base, &v, sizeof(v));
            break;
        }
        case DType::kUInt8: {
            uint8_t v = static_cast<uint8_t>(std::llround(value));
            std::memcpy(base, &v, sizeof(v));
            break;
        }
        case DType::kInt16: {
            int16_t v = static_cast<int16_t>(std::llround(value));
            std::memcpy(base, &v, sizeof(v));
            break;
        }
        case DType::kInt32: {
            int32_t v = static_cast<int32_t>(std::llround(value));
            std::memcpy(base, &v, sizeof(v));
            break;
        }
        case DType::kInt64: {
            int64_t v = static_cast<int64_t>(std::llround(value));
            std::memcpy(base, &v, sizeof(v));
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
        case DType::kInt8: {
            int8_t v = 0;
            std::memcpy(&v, base, sizeof(v));
            return static_cast<double>(v);
        }
        case DType::kUInt8: {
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
    throw std::runtime_error("bad load dtype");
}

void FillTensor(
    std::vector<uint8_t> &buffer, const std::vector<int64_t> &shape, DType dtype, const TensorSpec &spec, uint32_t seed)
{
    int64_t numel = 1;
    NumelWithOverflowCheck(shape, numel);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniformDist(spec.low, spec.high);
    std::uniform_real_distribution<double> meanDist(spec.meanLo, spec.meanHi);
    std::uniform_real_distribution<double> stdDist(spec.stdLo, spec.stdHi);
    double mean = meanDist(rng);
    double stdev = std::max(1e-6, stdDist(rng));
    std::normal_distribution<double> nd(mean, stdev);

    for (int64_t i = 0; i < numel; ++i) {
        double value = 0.0;
        switch (spec.mode) {
            case TensorMode::kRange:
                value = uniformDist(rng);
                break;
            case TensorMode::kConstant:
                value = spec.constant;
                break;
            case TensorMode::kNd:
                value = nd(rng);
                break;
        }
        StoreByDType(buffer, dtype, i, value);
    }
}

double CastScalarForCompute(DType dtype, double value)
{
    switch (dtype) {
        case DType::kFloat16:
            return static_cast<double>(Fp16BitsToFloat(FloatToFp16Bits(static_cast<float>(value))));
        case DType::kBFloat16:
            return static_cast<double>(Bf16BitsToFloat(FloatToBf16Bits(static_cast<float>(value))));
        case DType::kFloat32:
            return static_cast<double>(static_cast<float>(value));
        case DType::kInt8:
            return static_cast<double>(static_cast<int8_t>(std::llround(value)));
        case DType::kUInt8:
            return static_cast<double>(static_cast<uint8_t>(std::llround(value)));
        case DType::kInt16:
            return static_cast<double>(static_cast<int16_t>(std::llround(value)));
        case DType::kInt32:
            return static_cast<double>(static_cast<int32_t>(std::llround(value)));
        case DType::kInt64:
            return static_cast<double>(static_cast<int64_t>(std::llround(value)));
    }
    return value;
}

double Golden(double x, double threshold, double value)
{
    return x <= threshold ? value : x;
}

double AllowedError(DType tensorDtype, double golden)
{
    switch (tensorDtype) {
        case DType::kFloat32:
            return 1e-4 + 1e-4 * std::fabs(golden);
        case DType::kFloat16:
        case DType::kBFloat16:
            return 8e-3 + 8e-3 * std::fabs(golden);
        default:
            return 0.0;
    }
}

aclScalar *CreateScalar(DType dtype, double value)
{
    switch (dtype) {
        case DType::kFloat16: {
            uint16_t bits = FloatToFp16Bits(static_cast<float>(value));
            return aclCreateScalar(&bits, ACL_FLOAT16);
        }
        case DType::kBFloat16: {
            uint16_t bits = FloatToBf16Bits(static_cast<float>(value));
            return aclCreateScalar(&bits, ACL_BF16);
        }
        case DType::kFloat32: {
            float v = static_cast<float>(value);
            return aclCreateScalar(&v, ACL_FLOAT);
        }
        case DType::kInt8: {
            int8_t v = static_cast<int8_t>(std::llround(value));
            return aclCreateScalar(&v, ACL_INT8);
        }
        case DType::kUInt8: {
            uint8_t v = static_cast<uint8_t>(std::llround(value));
            return aclCreateScalar(&v, ACL_UINT8);
        }
        case DType::kInt16: {
            int16_t v = static_cast<int16_t>(std::llround(value));
            return aclCreateScalar(&v, ACL_INT16);
        }
        case DType::kInt32: {
            int32_t v = static_cast<int32_t>(std::llround(value));
            return aclCreateScalar(&v, ACL_INT32);
        }
        case DType::kInt64: {
            int64_t v = static_cast<int64_t>(std::llround(value));
            return aclCreateScalar(&v, ACL_INT64);
        }
    }
    return nullptr;
}

aclTensor *CreateTensor(const std::vector<int64_t> &shape, void *deviceAddr, aclDataType dataType)
{
    auto strides = MakeStrides(shape);
    return aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
}

} // namespace

struct RuntimeContext {
    aclrtStream stream = nullptr;
};

bool InitRuntime(RuntimeContext &ctx)
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "aclInit failed\n";
        return false;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed\n";
        aclFinalize();
        return false;
    }
    if (aclrtCreateStream(&ctx.stream) != ACL_SUCCESS) {
        std::cerr << "aclrtCreateStream failed\n";
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }
    return true;
}

void FinalizeRuntime(RuntimeContext &ctx)
{
    if (ctx.stream != nullptr) {
        aclrtDestroyStream(ctx.stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
}

bool RunSingleCase(
    RuntimeContext &ctx,
    const std::vector<int64_t> &shape,
    DType tensorDtype,
    const TensorSpec &tensorSpec,
    const TensorSpec &thresholdSpec,
    const TensorSpec &valueSpec,
    int warmup,
    int repeat,
    uint32_t seed,
    int caseId,
    RunMode mode,
    bool inplace)
{
    int64_t numel = 0;
    if (!NumelWithOverflowCheck(shape, numel)) {
        std::cerr << "shape numel overflow\n";
        return false;
    }

    constexpr size_t kMaxAllocBytes = static_cast<size_t>(512) << 20;
    const size_t typeSize = TypeSize(tensorDtype);
    bool useWorkspaceOnly = mode == RunMode::kWorkspaceOnly;
    size_t bufferBytes = 0;
    if (!useWorkspaceOnly) {
        if (numel < 0 || static_cast<unsigned long long>(numel) > std::numeric_limits<size_t>::max() / typeSize) {
            useWorkspaceOnly = true;
        } else {
            bufferBytes = static_cast<size_t>(numel) * typeSize;
            if (bufferBytes > kMaxAllocBytes) {
                useWorkspaceOnly = true;
            }
        }
    }

    std::vector<uint8_t> selfHost;
    std::vector<uint8_t> outHost;
    if (!useWorkspaceOnly) {
        selfHost.resize(bufferBytes);
        outHost.resize(bufferBytes, 0);
        FillTensor(selfHost, shape, tensorDtype, tensorSpec, seed);
    }

    double thresholdValue = SampleSpecValue(thresholdSpec, seed + 17U);
    double valueValue = SampleSpecValue(valueSpec, seed + 29U);

    void *selfDev = nullptr;
    void *outDev = nullptr;
    if (!useWorkspaceOnly) {
        if (!selfHost.empty()) {
            if (aclrtMalloc(&selfDev, selfHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                std::cerr << "malloc self failed\n";
                return false;
            }
            if (aclrtMalloc(&outDev, outHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                std::cerr << "malloc out failed\n";
                aclrtFree(selfDev);
                return false;
            }
            if (aclrtMemcpy(selfDev, selfHost.size(), selfHost.data(), selfHost.size(), ACL_MEMCPY_HOST_TO_DEVICE) !=
                ACL_SUCCESS) {
                std::cerr << "copy self failed\n";
                aclrtFree(selfDev);
                aclrtFree(outDev);
                return false;
            }
            if (aclrtMemcpy(outDev, outHost.size(), outHost.data(), outHost.size(), ACL_MEMCPY_HOST_TO_DEVICE) !=
                ACL_SUCCESS) {
                std::cerr << "copy out init failed\n";
                aclrtFree(selfDev);
                aclrtFree(outDev);
                return false;
            }
        }
    }

    aclTensor *self = CreateTensor(shape, selfDev, ToAclDataType(tensorDtype));
    aclTensor *out = CreateTensor(shape, outDev, ToAclDataType(tensorDtype));
    aclScalar *threshold = CreateScalar(tensorDtype, thresholdValue);
    aclScalar *value = CreateScalar(tensorDtype, valueValue);
    if (!(self != nullptr && out != nullptr && threshold != nullptr && value != nullptr)) {
        std::cerr << "create tensor or scalar failed\n";
        if (self != nullptr) {
            aclDestroyTensor(self);
        }
        if (out != nullptr) {
            aclDestroyTensor(out);
        }
        if (threshold != nullptr) {
            aclDestroyScalar(threshold);
        }
        if (value != nullptr) {
            aclDestroyScalar(value);
        }
        if (selfDev != nullptr) {
            aclrtFree(selfDev);
        }
        if (outDev != nullptr) {
            aclrtFree(outDev);
        }
        return false;
    }

    auto runOnce = [&](bool execute, uint64_t &workspaceSizeOut, int &getwsRetOut, int &runRetOut) -> bool {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        void *workspace = nullptr;
        getwsRetOut = -1;
        runRetOut = 0;
        auto cleanup = [&]() {
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
        };

        aclnnStatus wsRet = static_cast<aclnnStatus>(0);
        if (inplace) {
            wsRet = aclnnInplaceThresholdV2GetWorkspaceSize(self, threshold, value, &workspaceSize, &executor);
        } else {
            wsRet = aclnnThresholdV2GetWorkspaceSize(self, threshold, value, out, &workspaceSize, &executor);
        }
        getwsRetOut = static_cast<int>(wsRet);
        workspaceSizeOut = workspaceSize;
        if (wsRet != ACL_SUCCESS) {
            const char *recentErr = aclGetRecentErrMsg();
            std::cerr << "get workspace failed, ret=" << wsRet;
            if (recentErr != nullptr) {
                std::cerr << ", acl recent err: " << recentErr;
            }
            std::cerr << "\n";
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

        if (!execute) {
            cleanup();
            return true;
        }

        aclnnStatus runRet = static_cast<aclnnStatus>(0);
        if (inplace) {
            runRet = aclnnInplaceThresholdV2(workspace, workspaceSize, executor, ctx.stream);
        } else {
            runRet = aclnnThresholdV2(workspace, workspaceSize, executor, ctx.stream);
        }
        runRetOut = static_cast<int>(runRet);
        if (runRet != ACL_SUCCESS) {
            const char *recentErr = aclGetRecentErrMsg();
            std::cerr << "run failed, ret=" << runRet;
            if (recentErr != nullptr) {
                std::cerr << ", acl recent err: " << recentErr;
            }
            std::cerr << "\n";
            cleanup();
            return false;
        }
        aclError syncRet = aclrtSynchronizeStream(ctx.stream);
        if (syncRet != ACL_SUCCESS) {
            std::cerr << "aclrtSynchronizeStream failed, ret=" << syncRet << "\n";
            cleanup();
            return false;
        }
        cleanup();
        return true;
    };

    uint64_t lastWorkspaceSize = 0;
    int lastGetwsRet = 0;
    int lastRunRet = 0;
    bool executeKernel = !useWorkspaceOnly;

    for (int i = 0; i < warmup; ++i) {
        if (!runOnce(executeKernel, lastWorkspaceSize, lastGetwsRet, lastRunRet)) {
            aclDestroyTensor(self);
            aclDestroyTensor(out);
            aclDestroyScalar(threshold);
            aclDestroyScalar(value);
            if (selfDev != nullptr) {
                aclrtFree(selfDev);
            }
            if (outDev != nullptr) {
                aclrtFree(outDev);
            }
            return false;
        }
    }

    std::vector<double> times;
    times.reserve(repeat);
    for (int i = 0; i < repeat; ++i) {
        auto begin = std::chrono::high_resolution_clock::now();
        if (!runOnce(executeKernel, lastWorkspaceSize, lastGetwsRet, lastRunRet)) {
            aclDestroyTensor(self);
            aclDestroyTensor(out);
            aclDestroyScalar(threshold);
            aclDestroyScalar(value);
            if (selfDev != nullptr) {
                aclrtFree(selfDev);
            }
            if (outDev != nullptr) {
                aclrtFree(outDev);
            }
            return false;
        }
        auto end = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(end - begin).count();
        times.push_back(us);
    }

    if (!useWorkspaceOnly && !outHost.empty()) {
        void *copyDev = inplace ? selfDev : outDev;
        if (aclrtMemcpy(outHost.data(), outHost.size(), copyDev, outHost.size(), ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS) {
            std::cerr << "copy out failed\n";
            aclDestroyTensor(self);
            aclDestroyTensor(out);
            aclDestroyScalar(threshold);
            aclDestroyScalar(value);
            if (selfDev != nullptr) {
                aclrtFree(selfDev);
            }
            if (outDev != nullptr) {
                aclrtFree(outDev);
            }
            return false;
        }
    }

    double thresholdCast = CastScalarForCompute(tensorDtype, thresholdValue);
    double valueCast = CastScalarForCompute(tensorDtype, valueValue);
    double maxDiff = 0.0;
    int64_t badCount = 0;
    if (!useWorkspaceOnly) {
        for (int64_t i = 0; i < numel; ++i) {
            double x = LoadByDType(selfHost, tensorDtype, i);
            double actual = LoadByDType(outHost, tensorDtype, i);
            double golden = Golden(x, thresholdCast, valueCast);
            double diff = std::fabs(actual - golden);
            maxDiff = std::max(maxDiff, diff);
            if (diff > AllowedError(tensorDtype, golden)) {
                ++badCount;
            }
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
              << "\"workspace_size\":" << lastWorkspaceSize << ","
              << "\"getws_ret\":" << lastGetwsRet << ","
              << "\"run_ret\":" << lastRunRet << ","
              << "\"workspace_only\":" << (useWorkspaceOnly ? "true" : "false") << ","
              << "\"inplace\":" << (inplace ? "true" : "false") << ","
              << "\"max_abs_diff\":" << maxDiff << ","
              << "\"bad_count\":" << badCount << ","
              << "\"numel\":" << numel << "}" << std::endl;

    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclDestroyScalar(threshold);
    aclDestroyScalar(value);
    if (selfDev != nullptr) {
        aclrtFree(selfDev);
    }
    if (outDev != nullptr) {
        aclrtFree(outDev);
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc >= 5 && std::string(argv[1]) == "--batch") {
        const std::string specPath = argv[2];
        const int warmup = std::atoi(argv[3]);
        const int repeat = std::atoi(argv[4]);
        std::ifstream fin(specPath);
        CHECK_RET(fin.is_open(), "cannot open batch spec");
        RuntimeContext ctx;
        CHECK_RET(InitRuntime(ctx), "runtime init failed");
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) {
                continue;
            }
            std::stringstream ss(line);
            std::string caseIdText;
            std::string shapeText;
            std::string dtypeText;
            std::string specText;
            std::string thresholdText;
            std::string valueText;
            std::string modeText;
            std::string inplaceText;
            std::getline(ss, caseIdText, '\t');
            std::getline(ss, shapeText, '\t');
            std::getline(ss, dtypeText, '\t');
            std::getline(ss, specText, '\t');
            std::getline(ss, thresholdText, '\t');
            std::getline(ss, valueText, '\t');
            std::getline(ss, modeText, '\t');
            std::getline(ss, inplaceText, '\t');
            int caseId = std::stoi(caseIdText);
            bool ok = RunSingleCase(
                ctx,
                ParseShape(shapeText),
                ParseDType(dtypeText),
                ParseTensorSpec(specText),
                ParseTensorSpec(thresholdText),
                ParseTensorSpec(valueText),
                warmup,
                repeat,
                static_cast<uint32_t>(1000 + caseId),
                caseId,
                modeText.empty() ? RunMode::kRun : ParseRunMode(modeText),
                inplaceText == "1");
            if (!ok) {
                FinalizeRuntime(ctx);
                return 1;
            }
        }
        FinalizeRuntime(ctx);
        return 0;
    }

    CHECK_RET(
        argc >= 8,
        "usage: atk_threshold_runner shape tensor_dtype tensor_spec threshold value warmup repeat [seed] [case_id] [mode] [inplace]");

    RuntimeContext ctx;
    CHECK_RET(InitRuntime(ctx), "runtime init failed");
    bool ok = RunSingleCase(
        ctx,
        ParseShape(argv[1]),
        ParseDType(argv[2]),
        ParseTensorSpec(argv[3]),
        ParseTensorSpec(argv[4]),
        ParseTensorSpec(argv[5]),
        std::atoi(argv[6]),
        std::atoi(argv[7]),
        (argc >= 9) ? static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)) : 1234,
        (argc >= 10) ? std::atoi(argv[9]) : -1,
        (argc >= 11) ? ParseRunMode(argv[10]) : RunMode::kRun,
        (argc >= 12) ? (std::string(argv[11]) == "1") : false);
    FinalizeRuntime(ctx);
    return ok ? 0 : 1;
}
