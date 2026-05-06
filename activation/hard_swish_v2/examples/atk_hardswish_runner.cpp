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
#include <fstream>

#include "acl/acl.h"
#ifdef USE_OFFICIAL_ACLNN_HARDSWISH
#include "aclnnop/aclnn_hard_swish_v2.h"
#else
#include "../op_host/op_api/aclnn_hard_swish_v2.h"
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
    kFloat64,
};

enum class TensorMode {
    kRange,
    kNd,
    kNan,
    kPosInf,
    kNegInf,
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
    if (text == "fp64" || text == "float64") {
        return DType::kFloat64;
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
            case TensorMode::kNd:
                value = nd(rng);
                break;
            case TensorMode::kNan:
                value = std::numeric_limits<double>::quiet_NaN();
                break;
            case TensorMode::kPosInf:
                value = std::numeric_limits<double>::infinity();
                break;
            case TensorMode::kNegInf:
                value = -std::numeric_limits<double>::infinity();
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

double Golden(double x)
{
    if (std::isnan(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return x * std::min(std::max(x + 3.0, 0.0), 6.0) / 6.0;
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
    int warmup,
    int repeat,
    uint32_t seed,
    int caseId,
    RunMode mode)
{
    if (!IsTensorSupported(tensorDtype)) {
        std::cerr << "tensor dtype not supported by aclnnHardSwishV2\n";
        return false;
    }
    int64_t numel = 0;
    if (!NumelWithOverflowCheck(shape, numel)) {
        std::cerr << "shape numel overflow\n";
        return false;
    }
    const size_t typeSize = TypeSize(tensorDtype);
    constexpr size_t kMaxAllocBytes = static_cast<size_t>(512) << 20;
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

    void *selfDev = nullptr;
    void *outDev = nullptr;
    if (!useWorkspaceOnly) {
        if (aclrtMalloc(&selfDev, selfHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr << "malloc self failed\n";
            return false;
        }
        if (aclrtMalloc(&outDev, outHost.size(), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr << "malloc out failed\n";
            aclrtFree(selfDev);
            return false;
        }
        if (!selfHost.empty()) {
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
    if (!(self != nullptr && out != nullptr)) {
        std::cerr << "create tensor failed\n";
        if (self != nullptr) {
            aclDestroyTensor(self);
        }
        if (out != nullptr) {
            aclDestroyTensor(out);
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

        auto wsRet = aclnnHardSwishV2GetWorkspaceSize(self, out, &workspaceSize, &executor);
        getwsRetOut = static_cast<int>(wsRet);
        workspaceSizeOut = workspaceSize;
        if (wsRet != ACL_SUCCESS) {
            std::cerr << "aclnnHardSwishV2GetWorkspaceSize failed, ret=" << wsRet << "\n";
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

        if (!execute) {
            cleanup();
            return true;
        }

        auto runRet = aclnnHardSwishV2(workspace, workspaceSize, executor, ctx.stream);
        runRetOut = static_cast<int>(runRet);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclnnHardSwishV2 failed, ret=" << runRet << "\n";
            const char *recentErr = aclGetRecentErrMsg();
            if (recentErr != nullptr) {
                std::cerr << "acl recent err: " << recentErr << "\n";
            }
            cleanup();
            return false;
        }
        runRet = aclrtSynchronizeStream(ctx.stream);
        if (runRet != ACL_SUCCESS) {
            std::cerr << "aclrtSynchronizeStream failed, ret=" << runRet << "\n";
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
            std::cerr << "warmup run failed\n";
            aclDestroyTensor(self);
            aclDestroyTensor(out);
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
            std::cerr << "measured run failed\n";
            aclDestroyTensor(self);
            aclDestroyTensor(out);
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
        if (aclrtMemcpy(outHost.data(), outHost.size(), outDev, outHost.size(), ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS) {
            std::cerr << "copy out failed\n";
            aclDestroyTensor(self);
            aclDestroyTensor(out);
            if (selfDev != nullptr) {
                aclrtFree(selfDev);
            }
            if (outDev != nullptr) {
                aclrtFree(outDev);
            }
            return false;
        }
    }

    double maxDiff = 0.0;
    int64_t badCount = 0;
    if (!useWorkspaceOnly) {
        for (int64_t i = 0; i < numel; ++i) {
            double x = LoadByDType(selfHost, tensorDtype, i);
            double actual = LoadByDType(outHost, tensorDtype, i);
            double golden = Golden(x);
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
              << "\"max_abs_diff\":" << maxDiff << ","
              << "\"bad_count\":" << badCount << ","
              << "\"numel\":" << numel << "}" << std::endl;

    aclDestroyTensor(self);
    aclDestroyTensor(out);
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
            std::string modeText;
            std::getline(ss, caseIdText, '\t');
            std::getline(ss, shapeText, '\t');
            std::getline(ss, dtypeText, '\t');
            std::getline(ss, specText, '\t');
            std::getline(ss, modeText, '\t');
            int caseId = std::stoi(caseIdText);
            bool ok = RunSingleCase(
                ctx,
                ParseShape(shapeText),
                ParseDType(dtypeText),
                ParseTensorSpec(specText),
                warmup,
                repeat,
                static_cast<uint32_t>(1000 + caseId),
                caseId,
                modeText.empty() ? RunMode::kRun : ParseRunMode(modeText));
            if (!ok) {
                FinalizeRuntime(ctx);
                return 1;
            }
        }
        FinalizeRuntime(ctx);
        return 0;
    }

    CHECK_RET(
        argc >= 6,
        "usage: atk_hardswish_runner shape tensor_dtype tensor_spec warmup repeat [seed] [case_id] [mode]");

    RuntimeContext ctx;
    CHECK_RET(InitRuntime(ctx), "runtime init failed");
    bool ok = RunSingleCase(
        ctx,
        ParseShape(argv[1]),
        ParseDType(argv[2]),
        ParseTensorSpec(argv[3]),
        std::atoi(argv[4]),
        std::atoi(argv[5]),
        (argc >= 7) ? static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10)) : 1234,
        (argc >= 8) ? std::atoi(argv[7]) : -1,
        (argc >= 9) ? ParseRunMode(argv[8]) : RunMode::kRun);
    FinalizeRuntime(ctx);
    return ok ? 0 : 1;
}
