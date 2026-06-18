/*
 * End-to-end ACLNN correctness and benchmark test for aclnnAddRmsNorm.
 *
 * This intentionally lives outside ops-nn's unit-test tree. It exercises the
 * installed custom operator through the public ACLNN API, which is the path
 * used by downstream applications.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm.h"

namespace {

enum class TestDtype {
    FP32,
    BF16,
};

struct Options {
    int32_t device = 0;
    int64_t rows = 2;
    int64_t cols = 16;
    int32_t warmup = 10;
    int32_t iters = 100;
    double epsilon = 1e-6;
    double atol = 1e-4;
    double rtol = 1e-4;
    bool atolSet = false;
    bool rtolSet = false;
    bool skipCorrectness = false;
    TestDtype dtype = TestDtype::FP32;
};

struct TensorBuffer {
    void* deviceAddr = nullptr;
    aclTensor* tensor = nullptr;
    std::vector<int64_t> shape;
    size_t byteSize = 0;
    TestDtype dtype = TestDtype::FP32;

    void Destroy()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
            tensor = nullptr;
        }
        if (deviceAddr != nullptr) {
            aclrtFree(deviceAddr);
            deviceAddr = nullptr;
        }
    }
};

struct DiffStats {
    double maxAbs = 0.0;
    double maxRel = 0.0;
    int64_t maxIndex = 0;
    int64_t failures = 0;
};

const char* DtypeName(TestDtype dtype)
{
    return dtype == TestDtype::BF16 ? "bf16" : "fp32";
}

aclDataType ToAclDataType(TestDtype dtype)
{
    return dtype == TestDtype::BF16 ? aclDataType::ACL_BF16 : aclDataType::ACL_FLOAT;
}

size_t ElementSize(TestDtype dtype)
{
    return dtype == TestDtype::BF16 ? sizeof(uint16_t) : sizeof(float);
}

void PrintUsage(const char* argv0)
{
    std::cout
        << "Usage: " << argv0 << " [options]\n"
        << "Options:\n"
        << "  --device N           Ascend device id, default 0\n"
        << "  --rows N             Leading dimension flattened into rows, default 2\n"
        << "  --cols N             Hidden size / gamma size, default 16\n"
        << "  --dtype fp32|bf16    Tensor dtype for x1/x2/gamma/y/xOut, default fp32\n"
        << "  --warmup N           Warmup iterations, default 10\n"
        << "  --iters N            Benchmark iterations, default 100\n"
        << "  --epsilon X          RMSNorm epsilon, default 1e-6\n"
        << "  --atol X             Absolute tolerance, default fp32=1e-4, bf16=1e-2\n"
        << "  --rtol X             Relative tolerance, default fp32=1e-4, bf16=1e-2\n"
        << "  --skip-correctness   Run benchmark only\n"
        << "  --help               Show this help\n";
}

int64_t ParseInt64(const std::string& value, const std::string& name)
{
    size_t used = 0;
    int64_t parsed = std::stoll(value, &used);
    if (used != value.size()) {
        throw std::runtime_error("Invalid integer for " + name + ": " + value);
    }
    return parsed;
}

double ParseDouble(const std::string& value, const std::string& name)
{
    size_t used = 0;
    double parsed = std::stod(value, &used);
    if (used != value.size()) {
        throw std::runtime_error("Invalid number for " + name + ": " + value);
    }
    return parsed;
}

TestDtype ParseDtype(const std::string& value)
{
    if (value == "fp32" || value == "float" || value == "float32") {
        return TestDtype::FP32;
    }
    if (value == "bf16" || value == "bfloat16") {
        return TestDtype::BF16;
    }
    throw std::runtime_error("Invalid dtype: " + value + ". Expected fp32 or bf16.");
}

Options ParseArgs(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto nextValue = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + name);
            }
            return argv[++i];
        };

        if (arg == "--device") {
            options.device = static_cast<int32_t>(ParseInt64(nextValue(arg), arg));
        } else if (arg == "--rows") {
            options.rows = ParseInt64(nextValue(arg), arg);
        } else if (arg == "--cols") {
            options.cols = ParseInt64(nextValue(arg), arg);
        } else if (arg == "--dtype") {
            options.dtype = ParseDtype(nextValue(arg));
        } else if (arg == "--warmup") {
            options.warmup = static_cast<int32_t>(ParseInt64(nextValue(arg), arg));
        } else if (arg == "--iters") {
            options.iters = static_cast<int32_t>(ParseInt64(nextValue(arg), arg));
        } else if (arg == "--epsilon") {
            options.epsilon = ParseDouble(nextValue(arg), arg);
        } else if (arg == "--atol") {
            options.atol = ParseDouble(nextValue(arg), arg);
            options.atolSet = true;
        } else if (arg == "--rtol") {
            options.rtol = ParseDouble(nextValue(arg), arg);
            options.rtolSet = true;
        } else if (arg == "--skip-correctness") {
            options.skipCorrectness = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (options.rows <= 0 || options.cols <= 0 || options.warmup < 0 || options.iters < 0) {
        throw std::runtime_error("rows/cols must be positive and warmup/iters must be non-negative");
    }
    if (options.dtype == TestDtype::BF16) {
        if (!options.atolSet) {
            options.atol = 1e-2;
        }
        if (!options.rtolSet) {
            options.rtol = 1e-2;
        }
    }
    return options;
}

uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1U;
    const uint32_t roundingBias = 0x7FFFU + lsb;
    bits += roundingBias;
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float QuantizeScalarForDtype(float value, TestDtype dtype)
{
    if (dtype == TestDtype::BF16) {
        return Bf16ToFloat(FloatToBf16(value));
    }
    return value;
}

std::vector<float> QuantizeForDtype(const std::vector<float>& data, TestDtype dtype)
{
    std::vector<float> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        result[i] = QuantizeScalarForDtype(data[i], dtype);
    }
    return result;
}

std::vector<uint16_t> ToBf16Storage(const std::vector<float>& data)
{
    std::vector<uint16_t> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        result[i] = FloatToBf16(data[i]);
    }
    return result;
}

int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t total = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            throw std::runtime_error("Tensor shape contains a non-positive dimension");
        }
        if (total > std::numeric_limits<int64_t>::max() / dim) {
            throw std::runtime_error("Tensor shape is too large");
        }
        total *= dim;
    }
    return total;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

int CheckAcl(aclError ret, const std::string& message)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << message << " failed, ret=" << ret << "\n";
        return static_cast<int>(ret);
    }
    return 0;
}

int InitAcl(int32_t device, aclrtStream* stream)
{
    int ret = CheckAcl(aclInit(nullptr), "aclInit");
    if (ret != 0) {
        return ret;
    }
    ret = CheckAcl(aclrtSetDevice(device), "aclrtSetDevice");
    if (ret != 0) {
        return ret;
    }
    ret = CheckAcl(aclrtCreateStream(stream), "aclrtCreateStream");
    if (ret != 0) {
        return ret;
    }
    return 0;
}

int CreateTensorFromFloatData(
    const std::vector<float>& hostData, const std::vector<int64_t>& shape, TestDtype dtype, TensorBuffer* out)
{
    const int64_t elements = Numel(shape);
    if (elements != static_cast<int64_t>(hostData.size())) {
        std::cerr << "CreateTensorFromFloatData shape/data size mismatch\n";
        return 1;
    }

    out->shape = shape;
    out->dtype = dtype;
    out->byteSize = hostData.size() * ElementSize(dtype);

    int ret = CheckAcl(aclrtMalloc(&out->deviceAddr, out->byteSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    if (ret != 0) {
        return ret;
    }

    if (dtype == TestDtype::BF16) {
        std::vector<uint16_t> storage = ToBf16Storage(hostData);
        ret = CheckAcl(
            aclrtMemcpy(out->deviceAddr, out->byteSize, storage.data(), out->byteSize, ACL_MEMCPY_HOST_TO_DEVICE),
            "aclrtMemcpy bf16 host to device");
    } else {
        ret = CheckAcl(
            aclrtMemcpy(out->deviceAddr, out->byteSize, hostData.data(), out->byteSize, ACL_MEMCPY_HOST_TO_DEVICE),
            "aclrtMemcpy fp32 host to device");
    }
    if (ret != 0) {
        return ret;
    }

    std::vector<int64_t> strides = ContiguousStrides(shape);
    out->tensor = aclCreateTensor(
        shape.data(), shape.size(), ToAclDataType(dtype), strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(),
        shape.size(), out->deviceAddr);
    if (out->tensor == nullptr) {
        std::cerr << "aclCreateTensor failed\n";
        return 1;
    }
    return 0;
}

int CopyTensorToFloatHost(const TensorBuffer& tensor, std::vector<float>* hostData)
{
    const size_t elements = static_cast<size_t>(Numel(tensor.shape));
    hostData->assign(elements, 0.0f);
    if (tensor.dtype == TestDtype::BF16) {
        std::vector<uint16_t> storage(elements, 0);
        int ret = CheckAcl(
            aclrtMemcpy(storage.data(), tensor.byteSize, tensor.deviceAddr, tensor.byteSize, ACL_MEMCPY_DEVICE_TO_HOST),
            "aclrtMemcpy bf16 device to host");
        if (ret != 0) {
            return ret;
        }
        for (size_t i = 0; i < elements; ++i) {
            (*hostData)[i] = Bf16ToFloat(storage[i]);
        }
        return 0;
    }

    return CheckAcl(
        aclrtMemcpy(hostData->data(), tensor.byteSize, tensor.deviceAddr, tensor.byteSize, ACL_MEMCPY_DEVICE_TO_HOST),
        "aclrtMemcpy fp32 device to host");
}

std::vector<float> MakeInput(int64_t size, float phase)
{
    std::vector<float> data(static_cast<size_t>(size));
    for (int64_t i = 0; i < size; ++i) {
        const float a = std::sin(static_cast<float>(i) * 0.013f + phase);
        const float b = std::cos(static_cast<float>(i) * 0.017f - phase) * 0.25f;
        data[static_cast<size_t>(i)] = a + b;
    }
    return data;
}

std::vector<float> MakeGamma(int64_t cols)
{
    std::vector<float> gamma(static_cast<size_t>(cols));
    for (int64_t i = 0; i < cols; ++i) {
        gamma[static_cast<size_t>(i)] = 0.75f + static_cast<float>(i % 23) * 0.01f;
    }
    return gamma;
}

void ComputeReference(
    const std::vector<float>& x1, const std::vector<float>& x2, const std::vector<float>& gamma, int64_t rows,
    int64_t cols, double epsilon, bool timerS1Epsilon, std::vector<float>* yRef, std::vector<float>* rstdRef,
    std::vector<float>* xRef)
{
    yRef->assign(static_cast<size_t>(rows * cols), 0.0f);
    rstdRef->assign(static_cast<size_t>(rows), 0.0f);
    xRef->assign(static_cast<size_t>(rows * cols), 0.0f);

    for (int64_t row = 0; row < rows; ++row) {
        double squareSum = 0.0;
        const int64_t rowOffset = row * cols;
        for (int64_t col = 0; col < cols; ++col) {
            const int64_t index = rowOffset + col;
            const double x = static_cast<double>(x1[static_cast<size_t>(index)]) +
                static_cast<double>(x2[static_cast<size_t>(index)]);
            (*xRef)[static_cast<size_t>(index)] = static_cast<float>(x);
            squareSum += x * x;
        }

        const double meanSquare = squareSum / static_cast<double>(cols);
        const double rstd = timerS1Epsilon ? 1.0 / (std::sqrt(meanSquare) + epsilon)
                                           : 1.0 / std::sqrt(meanSquare + epsilon);
        (*rstdRef)[static_cast<size_t>(row)] = static_cast<float>(rstd);

        for (int64_t col = 0; col < cols; ++col) {
            const int64_t index = rowOffset + col;
            const double x = static_cast<double>((*xRef)[static_cast<size_t>(index)]);
            const double g = static_cast<double>(gamma[static_cast<size_t>(col)]);
            (*yRef)[static_cast<size_t>(index)] = static_cast<float>(x * rstd * g);
        }
    }
}

DiffStats Compare(
    const std::vector<float>& actual, const std::vector<float>& expected, double atol, double rtol,
    const std::string& name)
{
    DiffStats stats;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double e = static_cast<double>(expected[i]);
        const double absDiff = std::abs(a - e);
        const double relDiff = absDiff / std::max(std::abs(e), 1e-12);
        if (absDiff > stats.maxAbs) {
            stats.maxAbs = absDiff;
            stats.maxRel = relDiff;
            stats.maxIndex = static_cast<int64_t>(i);
        }
        if (absDiff > atol + rtol * std::abs(e)) {
            ++stats.failures;
        }
    }

    std::cout << name << ": max_abs=" << stats.maxAbs << ", max_rel=" << stats.maxRel
              << ", max_index=" << stats.maxIndex << ", failures=" << stats.failures << "\n";
    return stats;
}

void PrintDeltaOnly(const std::vector<float>& left, const std::vector<float>& right, const std::string& name)
{
    DiffStats stats;
    for (size_t i = 0; i < left.size(); ++i) {
        const double l = static_cast<double>(left[i]);
        const double r = static_cast<double>(right[i]);
        const double absDiff = std::abs(l - r);
        const double relDiff = absDiff / std::max(std::abs(r), 1e-12);
        if (absDiff > stats.maxAbs) {
            stats.maxAbs = absDiff;
            stats.maxRel = relDiff;
            stats.maxIndex = static_cast<int64_t>(i);
        }
    }

    std::cout << name << ": max_abs=" << stats.maxAbs << ", max_rel=" << stats.maxRel
              << ", max_index=" << stats.maxIndex << "\n";
}

int RunAddRmsNorm(
    const TensorBuffer& x1, const TensorBuffer& x2, const TensorBuffer& gamma, double epsilon, const TensorBuffer& y,
    const TensorBuffer& rstd, const TensorBuffer& x, void** workspaceAddr, uint64_t* workspaceCapacity,
    aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAddRmsNormGetWorkspaceSize(
        x1.tensor, x2.tensor, gamma.tensor, epsilon, y.tensor, rstd.tensor, x.tensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnAddRmsNormGetWorkspaceSize failed, ret=" << ret << "\n";
        return static_cast<int>(ret);
    }

    if (workspaceSize > *workspaceCapacity) {
        if (*workspaceAddr != nullptr) {
            aclrtFree(*workspaceAddr);
            *workspaceAddr = nullptr;
            *workspaceCapacity = 0;
        }
        int allocRet = CheckAcl(aclrtMalloc(workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace malloc");
        if (allocRet != 0) {
            return allocRet;
        }
        *workspaceCapacity = workspaceSize;
    }

    void* workspace = workspaceSize > 0 ? *workspaceAddr : nullptr;
    ret = aclnnAddRmsNorm(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnAddRmsNorm failed, ret=" << ret << "\n";
        return static_cast<int>(ret);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    Options options;
    try {
        options = ParseArgs(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        PrintUsage(argv[0]);
        return 2;
    }

    const int64_t elements = options.rows * options.cols;
    std::vector<int64_t> xShape = {options.rows, options.cols};
    std::vector<int64_t> gammaShape = {options.cols};
    std::vector<int64_t> rstdShape = {options.rows, 1};

    const std::vector<float> x1HostRaw = MakeInput(elements, 0.25f);
    const std::vector<float> x2HostRaw = MakeInput(elements, -0.5f);
    const std::vector<float> gammaHostRaw = MakeGamma(options.cols);
    const std::vector<float> x1Host = QuantizeForDtype(x1HostRaw, options.dtype);
    const std::vector<float> x2Host = QuantizeForDtype(x2HostRaw, options.dtype);
    const std::vector<float> gammaHost = QuantizeForDtype(gammaHostRaw, options.dtype);
    std::vector<float> outputInit(static_cast<size_t>(elements), 0.0f);
    std::vector<float> rstdInit(static_cast<size_t>(options.rows), 0.0f);

    aclrtStream stream = nullptr;
    TensorBuffer x1;
    TensorBuffer x2;
    TensorBuffer gamma;
    TensorBuffer y;
    TensorBuffer rstd;
    TensorBuffer x;
    void* workspaceAddr = nullptr;
    uint64_t workspaceCapacity = 0;
    bool aclInitialized = false;
    bool streamCreated = false;

    int ret = InitAcl(options.device, &stream);
    if (ret != 0) {
        return ret;
    }
    aclInitialized = true;
    streamCreated = true;

    auto cleanup = [&]() {
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
            workspaceAddr = nullptr;
        }
        x1.Destroy();
        x2.Destroy();
        gamma.Destroy();
        y.Destroy();
        rstd.Destroy();
        x.Destroy();
        if (streamCreated) {
            aclrtDestroyStream(stream);
        }
        if (aclInitialized) {
            aclrtResetDevice(options.device);
            aclFinalize();
        }
    };

    ret = CreateTensorFromFloatData(x1Host, xShape, options.dtype, &x1);
    if (ret != 0) {
        cleanup();
        return ret;
    }
    ret = CreateTensorFromFloatData(x2Host, xShape, options.dtype, &x2);
    if (ret != 0) {
        cleanup();
        return ret;
    }
    ret = CreateTensorFromFloatData(gammaHost, gammaShape, options.dtype, &gamma);
    if (ret != 0) {
        cleanup();
        return ret;
    }
    ret = CreateTensorFromFloatData(outputInit, xShape, options.dtype, &y);
    if (ret != 0) {
        cleanup();
        return ret;
    }
    ret = CreateTensorFromFloatData(rstdInit, rstdShape, TestDtype::FP32, &rstd);
    if (ret != 0) {
        cleanup();
        return ret;
    }
    ret = CreateTensorFromFloatData(outputInit, xShape, options.dtype, &x);
    if (ret != 0) {
        cleanup();
        return ret;
    }

    std::cout << "aclnnAddRmsNorm " << DtypeName(options.dtype) << " test\n"
              << "shape=(" << options.rows << ", " << options.cols << "), epsilon=" << options.epsilon
              << ", warmup=" << options.warmup << ", iters=" << options.iters << ", atol=" << options.atol
              << ", rtol=" << options.rtol << "\n";

    if (!options.skipCorrectness) {
        ret = RunAddRmsNorm(x1, x2, gamma, options.epsilon, y, rstd, x, &workspaceAddr, &workspaceCapacity, stream);
        if (ret != 0) {
            cleanup();
            return ret;
        }
        ret = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream correctness");
        if (ret != 0) {
            cleanup();
            return ret;
        }

        std::vector<float> yActual;
        std::vector<float> rstdActual;
        std::vector<float> xActual;
        ret = CopyTensorToFloatHost(y, &yActual);
        if (ret != 0) {
            cleanup();
            return ret;
        }
        ret = CopyTensorToFloatHost(rstd, &rstdActual);
        if (ret != 0) {
            cleanup();
            return ret;
        }
        ret = CopyTensorToFloatHost(x, &xActual);
        if (ret != 0) {
            cleanup();
            return ret;
        }

        std::vector<float> yCannRef;
        std::vector<float> rstdCannRef;
        std::vector<float> xRef;
        ComputeReference(
            x1Host, x2Host, gammaHost, options.rows, options.cols, options.epsilon, false, &yCannRef, &rstdCannRef,
            &xRef);

        std::vector<float> yTimerS1Ref;
        std::vector<float> rstdTimerS1Ref;
        std::vector<float> xTimerS1Ref;
        ComputeReference(
            x1Host, x2Host, gammaHost, options.rows, options.cols, options.epsilon, true, &yTimerS1Ref,
            &rstdTimerS1Ref, &xTimerS1Ref);

        std::vector<float> yExpected = QuantizeForDtype(yCannRef, options.dtype);
        std::vector<float> xExpected = QuantizeForDtype(xRef, options.dtype);

        std::cout << std::scientific << std::setprecision(6);
        DiffStats yDiff = Compare(yActual, yExpected, options.atol, options.rtol, "y_vs_cann_formula");
        DiffStats rstdDiff = Compare(rstdActual, rstdCannRef, options.atol, options.rtol, "rstd_vs_cann_formula");
        DiffStats xDiff = Compare(xActual, xExpected, options.atol, options.rtol, "xOut_vs_add");
        PrintDeltaOnly(yCannRef, yTimerS1Ref, "cann_formula_vs_timer_s1_formula_y");
        PrintDeltaOnly(rstdCannRef, rstdTimerS1Ref, "cann_formula_vs_timer_s1_formula_rstd");

        if (yDiff.failures != 0 || rstdDiff.failures != 0 || xDiff.failures != 0) {
            std::cerr << "CORRECTNESS FAIL\n";
            cleanup();
            return 1;
        }
        std::cout << "CORRECTNESS PASS\n";
    }

    for (int32_t i = 0; i < options.warmup; ++i) {
        ret = RunAddRmsNorm(x1, x2, gamma, options.epsilon, y, rstd, x, &workspaceAddr, &workspaceCapacity, stream);
        if (ret != 0) {
            cleanup();
            return ret;
        }
    }
    ret = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream warmup");
    if (ret != 0) {
        cleanup();
        return ret;
    }

    const auto start = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < options.iters; ++i) {
        ret = RunAddRmsNorm(x1, x2, gamma, options.epsilon, y, rstd, x, &workspaceAddr, &workspaceCapacity, stream);
        if (ret != 0) {
            cleanup();
            return ret;
        }
    }
    ret = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream benchmark");
    if (ret != 0) {
        cleanup();
        return ret;
    }
    const auto end = std::chrono::steady_clock::now();

    if (options.iters > 0) {
        const double totalUs = std::chrono::duration<double, std::micro>(end - start).count();
        const double avgUs = totalUs / static_cast<double>(options.iters);
        const double tensorBytes = static_cast<double>(ElementSize(options.dtype));
        const double approxBytes =
            5.0 * static_cast<double>(elements) * tensorBytes + static_cast<double>(options.rows) * sizeof(float);
        const double gbps = approxBytes / (avgUs * 1e-6) / 1e9;
        std::cout << std::fixed << std::setprecision(3)
                  << "BENCHMARK avg_us=" << avgUs << ", total_us=" << totalUs
                  << ", approx_bandwidth_gbps=" << gbps << ", workspace_bytes=" << workspaceCapacity << "\n";
    }

    cleanup();
    return 0;
}
