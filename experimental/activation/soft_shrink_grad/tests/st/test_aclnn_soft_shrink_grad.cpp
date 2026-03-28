#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstring>
#include <random>
#include <numeric>
#include <algorithm>
#include <cassert>
#include <sstream>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_soft_shrink_grad.h"

// ============================================================================
// BF16 conversion helpers
// ============================================================================
static uint16_t F32ToBF16(float val) {
    uint32_t f32;
    memcpy(&f32, &val, sizeof(float));
    uint32_t rounding_bias = ((f32 >> 16) & 1) + 0x7FFF;
    f32 += rounding_bias;
    return static_cast<uint16_t>(f32 >> 16);
}

static float BF16ToF32(uint16_t val) {
    uint32_t f32 = static_cast<uint32_t>(val) << 16;
    float result;
    memcpy(&result, &f32, sizeof(float));
    return result;
}

// ============================================================================
// Helper functions
// ============================================================================
static bool ElementMatch(float golden, float actual, double rtol, double atol) {
    if (std::isnan(golden) && std::isnan(actual)) return true;
    if (std::isnan(golden) || std::isnan(actual)) return false;
    if (std::isinf(golden) && std::isinf(actual))
        return (std::signbit(golden) == std::signbit(actual));
    if (std::isinf(golden) || std::isinf(actual)) return false;
    double diff = std::abs(static_cast<double>(golden) - static_cast<double>(actual));
    return diff <= atol + rtol * std::abs(static_cast<double>(golden));
}

static std::string FmtFloat(float v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "+inf" : "-inf";
    char buf[32]; snprintf(buf, sizeof(buf), "%f", v); return buf;
}

static std::string ShapeStr(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); i++) {
        if (i) r += ",";
        r += std::to_string(s[i]);
    }
    return r + "]";
}

// ============================================================================
// Compare NPU results with CPU golden
// ============================================================================
static bool CompareResults(const float* golden, const float* actual,
    int64_t count, double rtol, double atol,
    const float* gradOut = nullptr, const float* self = nullptr)
{
    int failCount = 0;
    bool showDetail = (count <= 16);

    for (int64_t i = 0; i < count; i++) {
        bool match = ElementMatch(golden[i], actual[i], rtol, atol);
        if (showDetail && !match) {
            if (gradOut && self) {
                printf("  [%ld] grad_out=%s self=%s | expect=%s actual=%s [FAIL]\n",
                    i, FmtFloat(gradOut[i]).c_str(), FmtFloat(self[i]).c_str(),
                    FmtFloat(golden[i]).c_str(), FmtFloat(actual[i]).c_str());
            } else {
                printf("  [%ld] expect=%s actual=%s [FAIL]\n",
                    i, FmtFloat(golden[i]).c_str(), FmtFloat(actual[i]).c_str());
            }
        }
        if (!match) {
            failCount++;
            if (!showDetail && failCount <= 5) {
                printf("  [MISMATCH] idx=%ld golden=%s actual=%s\n",
                    i, FmtFloat(golden[i]).c_str(), FmtFloat(actual[i]).c_str());
            }
        }
    }

    if (failCount == 0) {
        printf("  [PASS] %ld elements match\n", count);
        return true;
    } else {
        printf("  [FAIL] %d/%ld mismatch\n", failCount, count);
        return false;
    }
}

// ============================================================================
// Test case structure
// ============================================================================
struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    float lambd;
    std::vector<float> gradOutputData;
    std::vector<float> selfData;
};

// ============================================================================
// Run a single test case on NPU
// ============================================================================
static bool RunTestCase(const TestCase& tc) {
    int64_t totalSize = 1;
    for (auto d : tc.shape) totalSize *= d;

    std::vector<float> gradOutHost(totalSize), selfHost(totalSize);

    if (!tc.gradOutputData.empty()) {
        assert((int64_t)tc.gradOutputData.size() == totalSize);
        gradOutHost = tc.gradOutputData;
    } else {
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int64_t i = 0; i < totalSize; i++) gradOutHost[i] = dist(gen);
    }

    if (!tc.selfData.empty()) {
        assert((int64_t)tc.selfData.size() == totalSize);
        selfHost = tc.selfData;
    } else {
        std::mt19937 gen(123);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int64_t i = 0; i < totalSize; i++) selfHost[i] = dist(gen);
    }

    // Compute CPU golden (if/else, not multiply, to avoid inf*0=nan)
    std::vector<float> goldenHost(totalSize);
    for (int64_t i = 0; i < totalSize; i++) {
        float s = selfHost[i];
        if (std::isnan(s) || std::fabs(s) <= tc.lambd) {
            goldenHost[i] = 0.0f;
        } else {
            goldenHost[i] = gradOutHost[i];
        }
    }

    int64_t elemSize = (tc.dtype == ACL_FLOAT) ? 4 : 2;
    int64_t bufSize = totalSize * elemSize;

    // Convert to fp16 if needed
    std::vector<aclFloat16> gradOutFp16, selfFp16;
    if (tc.dtype == ACL_FLOAT16) {
        gradOutFp16.resize(totalSize);
        selfFp16.resize(totalSize);
        for (int64_t i = 0; i < totalSize; i++) {
            gradOutFp16[i] = aclFloatToFloat16(gradOutHost[i]);
            selfFp16[i] = aclFloatToFloat16(selfHost[i]);
            float gOut16 = aclFloat16ToFloat(gradOutFp16[i]);
            float self16 = aclFloat16ToFloat(selfFp16[i]);
            if (std::isnan(self16) || std::fabs(self16) <= tc.lambd) {
                goldenHost[i] = 0.0f;
            } else {
                goldenHost[i] = gOut16;
            }
        }
    }

    // Convert to bf16 if needed
    std::vector<uint16_t> gradOutBf16, selfBf16;
    if (tc.dtype == ACL_BF16) {
        gradOutBf16.resize(totalSize);
        selfBf16.resize(totalSize);
        for (int64_t i = 0; i < totalSize; i++) {
            gradOutBf16[i] = F32ToBF16(gradOutHost[i]);
            selfBf16[i] = F32ToBF16(selfHost[i]);
            float gOutBf = BF16ToF32(gradOutBf16[i]);
            float selfBf = BF16ToF32(selfBf16[i]);
            if (std::isnan(selfBf) || std::fabs(selfBf) <= tc.lambd) {
                goldenHost[i] = 0.0f;
            } else {
                goldenHost[i] = gOutBf;
            }
        }
    }

    // Allocate device memory
    void *devGradOut = nullptr, *devSelf = nullptr, *devGradIn = nullptr;
    aclrtMalloc(&devGradOut, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devSelf, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devGradIn, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);

    if (tc.dtype == ACL_FLOAT16) {
        aclrtMemcpy(devGradOut, bufSize, gradOutFp16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(devSelf, bufSize, selfFp16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else if (tc.dtype == ACL_BF16) {
        aclrtMemcpy(devGradOut, bufSize, gradOutBf16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(devSelf, bufSize, selfBf16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        aclrtMemcpy(devGradOut, bufSize, gradOutHost.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(devSelf, bufSize, selfHost.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // Create tensors
    int64_t ndim = tc.shape.size();
    std::vector<int64_t> strides(ndim);
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) strides[i] = strides[i + 1] * tc.shape[i + 1];

    auto* gradOutTensor = aclCreateTensor(tc.shape.data(), ndim, tc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, tc.shape.data(), ndim, devGradOut);
    auto* selfTensor = aclCreateTensor(tc.shape.data(), ndim, tc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, tc.shape.data(), ndim, devSelf);
    auto* gradInTensor = aclCreateTensor(tc.shape.data(), ndim, tc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, tc.shape.data(), ndim, devGradIn);

    // Execute
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    auto ret = aclnnSoftShrinkGradGetWorkspaceSize(
        gradOutTensor, selfTensor, static_cast<double>(tc.lambd), gradInTensor,
        &workspaceSize, &executor);
    if (ret != 0) {
        printf("  [FAIL] GetWorkspaceSize ret=%d\n", ret);
        aclDestroyTensor(gradOutTensor); aclDestroyTensor(selfTensor);
        aclDestroyTensor(gradInTensor);
        aclrtFree(devGradOut); aclrtFree(devSelf); aclrtFree(devGradIn);
        aclrtDestroyStream(stream);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnSoftShrinkGrad(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // Read back results
    std::vector<float> resultHost(totalSize);
    if (tc.dtype == ACL_FLOAT16) {
        std::vector<aclFloat16> resultFp16(totalSize);
        aclrtMemcpy(resultFp16.data(), bufSize, devGradIn, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
        for (int64_t i = 0; i < totalSize; i++)
            resultHost[i] = aclFloat16ToFloat(resultFp16[i]);
    } else if (tc.dtype == ACL_BF16) {
        std::vector<uint16_t> resultBf16(totalSize);
        aclrtMemcpy(resultBf16.data(), bufSize, devGradIn, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
        for (int64_t i = 0; i < totalSize; i++)
            resultHost[i] = BF16ToF32(resultBf16[i]);
    } else {
        aclrtMemcpy(resultHost.data(), bufSize, devGradIn, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    // Compare
    double rtol = (tc.dtype == ACL_FLOAT) ? 1e-5 : 1e-3;
    double atol = (tc.dtype == ACL_FLOAT) ? 1e-5 : 1e-3;
    if (tc.dtype == ACL_BF16) { rtol = 1e-2; atol = 1e-2; }
    bool pass = CompareResults(goldenHost.data(), resultHost.data(),
        totalSize, rtol, atol,
        (totalSize <= 16) ? gradOutHost.data() : nullptr,
        (totalSize <= 16) ? selfHost.data() : nullptr);

    // Cleanup
    aclDestroyTensor(gradOutTensor);
    aclDestroyTensor(selfTensor);
    aclDestroyTensor(gradInTensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(devGradOut);
    aclrtFree(devSelf);
    aclrtFree(devGradIn);
    aclrtDestroyStream(stream);

    return pass;
}

// ============================================================================
// Helper: add a random-data test case
// ============================================================================
static void AddCase(std::vector<TestCase>& v, const std::string& name,
    std::vector<int64_t> shape, aclDataType dtype, float lambd)
{
    v.push_back({name, std::move(shape), dtype, lambd, {}, {}});
}

// ============================================================================
// Helper: add an explicit-data test case
// ============================================================================
static void AddExplicit(std::vector<TestCase>& v, const std::string& name,
    std::vector<int64_t> shape, aclDataType dtype, float lambd,
    std::vector<float> gradOut, std::vector<float> self)
{
    v.push_back({name, std::move(shape), dtype, lambd, std::move(gradOut), std::move(self)});
}

// ============================================================================
// Build all test cases
// ============================================================================
static std::vector<TestCase> BuildTestCases() {
    std::vector<TestCase> tc;
    const float INF = std::numeric_limits<float>::infinity();
    const float NAN_V = std::numeric_limits<float>::quiet_NaN();

    // ======================================================================
    // Group 1: FP32 1D shapes - small, aligned, non-aligned (30 cases)
    // ======================================================================
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17, 23, 29,
                      31, 32, 33, 37, 63, 64, 65, 127, 128, 129,
                      255, 256, 257, 511, 512}) {
        std::string name = "FP32 1D [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_FLOAT, 0.5f);
    }

    // ======================================================================
    // Group 2: FP32 1D larger non-aligned sizes (10 cases)
    // ======================================================================
    for (int64_t n : {513, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096}) {
        std::string name = "FP32 1D [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_FLOAT, 0.5f);
    }

    // ======================================================================
    // Group 3: FP32 large shapes (5 cases)
    // ======================================================================
    for (int64_t n : {8191, 8192, 16384, 65536, 131072}) {
        std::string name = "FP32 1D large [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_FLOAT, 0.5f);
    }

    // ======================================================================
    // Group 4: FP16 1D shapes - aligned and non-aligned (20 cases)
    // ======================================================================
    for (int64_t n : {1, 3, 7, 8, 9, 15, 16, 17, 31, 32,
                      33, 63, 64, 65, 128, 255, 256, 1023, 1024, 1025}) {
        std::string name = "FP16 1D [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_FLOAT16, 0.5f);
    }

    // ======================================================================
    // Group 5: FP16 large shapes (5 cases)
    // ======================================================================
    for (int64_t n : {2048, 4096, 8192, 65536, 131072}) {
        std::string name = "FP16 1D large [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_FLOAT16, 0.5f);
    }

    // ======================================================================
    // Group 6: FP32 multi-dimensional shapes (15 cases)
    // ======================================================================
    AddCase(tc, "FP32 2D [1,1]",       {1, 1},       ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [1,7]",       {1, 7},       ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [7,1]",       {7, 1},       ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [3,5]",       {3, 5},       ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [7,13]",      {7, 13},      ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [32,64]",     {32, 64},     ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [128,128]",   {128, 128},   ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [1,1024]",    {1, 1024},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [1024,1]",    {1024, 1},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [13,17]",     {13, 17},     ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 3D [2,3,4]",     {2, 3, 4},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 3D [4,8,16]",    {4, 8, 16},   ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 3D [3,5,7]",     {3, 5, 7},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 4D [2,3,4,5]",   {2, 3, 4, 5}, ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 4D [1,1,1,1]",   {1, 1, 1, 1}, ACL_FLOAT, 0.5f);

    // ======================================================================
    // Group 7: FP16 multi-dimensional shapes (8 cases)
    // ======================================================================
    AddCase(tc, "FP16 2D [3,5]",       {3, 5},       ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 2D [32,64]",     {32, 64},     ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 2D [7,13]",      {7, 13},      ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 2D [128,128]",   {128, 128},   ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 3D [2,3,4]",     {2, 3, 4},    ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 3D [3,5,7]",     {3, 5, 7},    ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 4D [2,3,4,5]",   {2, 3, 4, 5}, ACL_FLOAT16, 0.5f);
    AddCase(tc, "FP16 2D [1024,1]",    {1024, 1},    ACL_FLOAT16, 0.5f);

    // ======================================================================
    // Group 8: lambd variations with FP32 (15 cases)
    // ======================================================================
    for (float l : {0.0f, 1e-6f, 0.001f, 0.01f, 0.1f, 0.25f, 0.5f, 0.75f,
                    1.0f, 2.0f, 5.0f, 10.0f, 50.0f, 100.0f, 1000.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "FP32 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_FLOAT, l);
    }

    // ======================================================================
    // Group 9: lambd variations with FP16 (6 cases)
    // ======================================================================
    for (float l : {0.0f, 0.1f, 0.5f, 1.0f, 5.0f, 10.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "FP16 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_FLOAT16, l);
    }

    // ======================================================================
    // Group 10: lambd + non-aligned size combinations (8 cases)
    // ======================================================================
    AddCase(tc, "FP32 lambd=0 size=7",      {7},    ACL_FLOAT, 0.0f);
    AddCase(tc, "FP32 lambd=0 size=33",     {33},   ACL_FLOAT, 0.0f);
    AddCase(tc, "FP32 lambd=1 size=17",     {17},   ACL_FLOAT, 1.0f);
    AddCase(tc, "FP32 lambd=1 size=127",    {127},  ACL_FLOAT, 1.0f);
    AddCase(tc, "FP32 lambd=10 size=65",    {65},   ACL_FLOAT, 10.0f);
    AddCase(tc, "FP32 lambd=10 size=513",   {513},  ACL_FLOAT, 10.0f);
    AddCase(tc, "FP16 lambd=0 size=33",     {33},   ACL_FLOAT16, 0.0f);
    AddCase(tc, "FP16 lambd=10 size=65",    {65},   ACL_FLOAT16, 10.0f);

    // ======================================================================
    // Group 11: Boundary values - explicit data (12 cases)
    // ======================================================================

    // At exact ±lambd boundary
    AddExplicit(tc, "FP32 boundary lambd=0.5", {8}, ACL_FLOAT, 0.5f,
        {1, 1, 1, 1, 1, 2, 0.5f, -1},
        {-5, -0.5f, -0.4999f, 0, 0.4999f, 0.5f, 5, -0.5f});

    // All inside threshold
    AddExplicit(tc, "FP32 all-inside lambd=0.5", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0, 0.1f, -0.1f, 0.49f, -0.49f, 0.5f, -0.5f, 0.3f});

    // All outside threshold
    AddExplicit(tc, "FP32 all-outside lambd=0.5", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 3, 4, -1, -2, -3, -4},
        {1, -1, 5, -5, 0.51f, -0.51f, 100, -100});

    // lambd=0 boundary
    AddExplicit(tc, "FP32 boundary lambd=0", {8}, ACL_FLOAT, 0.0f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0.001f, -0.001f, 1, -1, 5, -5, 0, 0.5f});

    // lambd=10 boundary
    AddExplicit(tc, "FP32 boundary lambd=10", {8}, ACL_FLOAT, 10.0f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0, 5, -5, 9.99f, -9.99f, 10.01f, -10.01f, 100});

    // lambd=1.0 boundary
    AddExplicit(tc, "FP32 boundary lambd=1.0", {8}, ACL_FLOAT, 1.0f,
        {1, -1, 2, -2, 3, -3, 4, -4},
        {-1.0f, 1.0f, -0.999f, 0.999f, -1.001f, 1.001f, 0, 0.5f});

    // All zeros grad_output
    AddExplicit(tc, "FP32 zero-grad", {8}, ACL_FLOAT, 0.5f,
        {0, 0, 0, 0, 0, 0, 0, 0},
        {-5, -0.5f, 0, 0.5f, 5, -1, 1, 3});

    // All zeros self
    AddExplicit(tc, "FP32 zero-self", {8}, ACL_FLOAT, 0.5f,
        {1, -1, 2, -2, 3, -3, 0.5f, -0.5f},
        {0, 0, 0, 0, 0, 0, 0, 0});

    // Very small self values
    AddExplicit(tc, "FP32 tiny-self", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {1e-7f, -1e-7f, 1e-10f, -1e-10f, 1e-20f, -1e-20f, 1e-30f, -1e-30f});

    // Very large self values
    AddExplicit(tc, "FP32 large-self", {8}, ACL_FLOAT, 0.5f,
        {1, -1, 0.5f, -0.5f, 1, -1, 1, -1},
        {1e6f, -1e6f, 1e10f, -1e10f, 1e20f, -1e20f, 1e30f, -1e30f});

    // Alternating inside/outside
    AddExplicit(tc, "FP32 alternating", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0.1f, 1, 0.2f, 2, 0.3f, 3, 0.4f, 4});

    // Negative grad_output with outside self
    AddExplicit(tc, "FP32 neg-grad outside", {8}, ACL_FLOAT, 0.5f,
        {-1, -2, -3, -4, -5, -6, -7, -8},
        {1, -1, 5, -5, 0.51f, -0.51f, 100, -100});

    // ======================================================================
    // Group 12: Special values - explicit data (12 cases)
    // ======================================================================

    // Inf in self
    AddExplicit(tc, "FP32 inf-self", {8}, ACL_FLOAT, 0.5f,
        {1, 1, 2, -1, 0.5f, 1, 1, 1},
        {INF, -INF, INF, -INF, 0, 3, -3, 1});

    // NaN in self
    AddExplicit(tc, "FP32 nan-self", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 0.5f, 1, 1, 1, 1, 1},
        {NAN_V, 0, NAN_V, -3, 3, NAN_V, 1, -1});

    // Inf in grad_output
    AddExplicit(tc, "FP32 inf-grad", {8}, ACL_FLOAT, 0.5f,
        {INF, -INF, INF, 0, 1, -INF, INF, 0},
        {0, 1, -4, 1, -1, 4, 0.5001f, -INF});

    // NaN in grad_output
    AddExplicit(tc, "FP32 nan-grad", {8}, ACL_FLOAT, 0.5f,
        {NAN_V, NAN_V, NAN_V, 1, 1, NAN_V, 1, 1},
        {1, -1, 0, 3, -3, 0.3f, NAN_V, -0.3f});

    // Mixed inf and nan
    AddExplicit(tc, "FP32 mixed-special", {12}, ACL_FLOAT, 0.5f,
        {1, 0, INF, -INF, NAN_V, 1, 2, 0.5f, 1, 1, 0, INF},
        {NAN_V, INF, 0, 0, 1, INF, -INF, NAN_V, -3, 3, NAN_V, -INF});

    // All NaN self
    AddExplicit(tc, "FP32 all-nan-self", {8}, ACL_FLOAT, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V});

    // All Inf self
    AddExplicit(tc, "FP32 all-inf-self", {8}, ACL_FLOAT, 0.5f,
        {1, -1, 2, -2, 3, -3, 4, -4},
        {INF, INF, -INF, -INF, INF, -INF, INF, -INF});

    // All NaN grad
    AddExplicit(tc, "FP32 all-nan-grad", {8}, ACL_FLOAT, 0.5f,
        {NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V, NAN_V},
        {0, 1, -1, 0.5f, -0.5f, INF, NAN_V, -INF});

    // Inf grad with inside-threshold self
    AddExplicit(tc, "FP32 inf-grad inside", {8}, ACL_FLOAT, 0.5f,
        {INF, -INF, INF, -INF, INF, -INF, INF, -INF},
        {0, 0, 0.1f, -0.1f, 0.5f, -0.5f, 0.49f, -0.49f});

    // Inf grad with outside-threshold self
    AddExplicit(tc, "FP32 inf-grad outside", {8}, ACL_FLOAT, 0.5f,
        {INF, -INF, INF, -INF, INF, -INF, INF, -INF},
        {1, -1, 5, -5, 0.51f, -0.51f, 100, -100});

    // FP16 special values
    AddExplicit(tc, "FP16 inf-self", {8}, ACL_FLOAT16, 0.5f,
        {1, 1, 2, -1, 0.5f, 1, 1, 1},
        {INF, -INF, INF, -INF, 0, 3, -3, 1});

    AddExplicit(tc, "FP16 nan-self", {8}, ACL_FLOAT16, 0.5f,
        {1, 2, 0.5f, 1, 1, 1, 1, 1},
        {NAN_V, 0, NAN_V, -3, 3, NAN_V, 1, -1});

    // ======================================================================
    // Group 13: FP16 boundary - explicit data (4 cases)
    // ======================================================================
    AddExplicit(tc, "FP16 boundary lambd=0.5", {8}, ACL_FLOAT16, 0.5f,
        {1, 1, 1, 1, 1, 2, 0.5f, -1},
        {-5, -0.5f, -0.499f, 0, 0.499f, 0.5f, 5, -0.5f});

    AddExplicit(tc, "FP16 all-inside", {8}, ACL_FLOAT16, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0, 0.1f, -0.1f, 0.49f, -0.49f, 0.5f, -0.5f, 0.3f});

    AddExplicit(tc, "FP16 all-outside", {8}, ACL_FLOAT16, 0.5f,
        {1, 2, 3, 4, -1, -2, -3, -4},
        {1, -1, 5, -5, 0.51f, -0.51f, 100, -100});

    AddExplicit(tc, "FP16 alternating", {8}, ACL_FLOAT16, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0.1f, 1, 0.2f, 2, 0.3f, 3, 0.4f, 4});

    // ======================================================================
    // Group 14: BF16 1D shapes - aligned and non-aligned (15 cases)
    // ======================================================================
    for (int64_t n : {1, 3, 7, 8, 16, 17, 32, 33, 64, 128,
                      255, 256, 512, 1023, 1024}) {
        std::string name = "BF16 1D [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_BF16, 0.5f);
    }

    // ======================================================================
    // Group 15: BF16 large shapes (3 cases)
    // ======================================================================
    for (int64_t n : {2048, 8192, 65536}) {
        std::string name = "BF16 1D large [" + std::to_string(n) + "]";
        AddCase(tc, name, {n}, ACL_BF16, 0.5f);
    }

    // ======================================================================
    // Group 16: BF16 multi-dimensional shapes (5 cases)
    // ======================================================================
    AddCase(tc, "BF16 2D [3,5]",       {3, 5},       ACL_BF16, 0.5f);
    AddCase(tc, "BF16 2D [32,64]",     {32, 64},     ACL_BF16, 0.5f);
    AddCase(tc, "BF16 2D [7,13]",      {7, 13},      ACL_BF16, 0.5f);
    AddCase(tc, "BF16 3D [2,3,4]",     {2, 3, 4},    ACL_BF16, 0.5f);
    AddCase(tc, "BF16 4D [2,3,4,5]",   {2, 3, 4, 5}, ACL_BF16, 0.5f);

    // ======================================================================
    // Group 17: BF16 lambd variations (5 cases)
    // ======================================================================
    for (float l : {0.0f, 0.1f, 0.5f, 1.0f, 10.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "BF16 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_BF16, l);
    }

    // ======================================================================
    // Group 18: BF16 boundary - explicit data (5 cases)
    // ======================================================================
    AddExplicit(tc, "BF16 boundary lambd=0.5", {8}, ACL_BF16, 0.5f,
        {1, 1, 1, 1, 1, 2, 0.5f, -1},
        {-5, -0.5f, -0.4f, 0, 0.4f, 0.5f, 5, -0.5f});

    AddExplicit(tc, "BF16 all-inside", {8}, ACL_BF16, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0, 0.1f, -0.1f, 0.49f, -0.49f, 0.5f, -0.5f, 0.3f});

    AddExplicit(tc, "BF16 all-outside", {8}, ACL_BF16, 0.5f,
        {1, 2, 3, 4, -1, -2, -3, -4},
        {1, -1, 5, -5, 0.51f, -0.51f, 100, -100});

    AddExplicit(tc, "BF16 zero-grad", {8}, ACL_BF16, 0.5f,
        {0, 0, 0, 0, 0, 0, 0, 0},
        {-5, -0.5f, 0, 0.5f, 5, -1, 1, 3});

    AddExplicit(tc, "BF16 alternating", {8}, ACL_BF16, 0.5f,
        {1, 2, 3, 4, 5, 6, 7, 8},
        {0.1f, 1, 0.2f, 2, 0.3f, 3, 0.4f, 4});

    // ======================================================================
    // Group 19: BF16 special values (3 cases)
    // ======================================================================
    AddExplicit(tc, "BF16 inf-self", {8}, ACL_BF16, 0.5f,
        {1, 1, 2, -1, 0.5f, 1, 1, 1},
        {INF, -INF, INF, -INF, 0, 3, -3, 1});

    AddExplicit(tc, "BF16 nan-self", {8}, ACL_BF16, 0.5f,
        {1, 2, 0.5f, 1, 1, 1, 1, 1},
        {NAN_V, 0, NAN_V, -3, 3, NAN_V, 1, -1});

    AddExplicit(tc, "BF16 large-self", {8}, ACL_BF16, 0.5f,
        {1, -1, 0.5f, -0.5f, 1, -1, 1, -1},
        {1e6f, -1e6f, 1e10f, -1e10f, 1e20f, -1e20f, 1e30f, -1e30f});

    return tc;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    printf("\n========================================\n");
    printf("soft_shrink_grad ST (>= 150 cases)\n");
    printf("========================================\n");

    aclInit(nullptr);
    aclrtSetDevice(0);

    auto testCases = BuildTestCases();
    int totalTests = (int)testCases.size();
    int passed = 0;

    printf("Total cases: %d\n\n", totalTests);

    for (int idx = 0; idx < totalTests; idx++) {
        auto& tc = testCases[idx];
        int64_t totalSize = 1;
        for (auto d : tc.shape) totalSize *= d;
        std::string dtypeStr = (tc.dtype == ACL_FLOAT) ? "FP32" :
                               (tc.dtype == ACL_FLOAT16) ? "FP16" : "BF16";
        printf("[%d/%d] %s | %s shape=%s size=%ld lambd=%.6g\n",
            idx + 1, totalTests, tc.name.c_str(), dtypeStr.c_str(),
            ShapeStr(tc.shape).c_str(), totalSize, tc.lambd);

        if (RunTestCase(tc)) {
            passed++;
        }
    }

    printf("\n========================================\n");
    printf("Test Report\n");
    printf("========================================\n");
    printf("Total:  %d\n", totalTests);
    printf("Passed: %d\n", passed);
    printf("Failed: %d\n", totalTests - passed);
    printf("========================================\n");

    aclrtResetDevice(0);
    aclFinalize();

    return (passed == totalTests) ? 0 : 1;
}

#else
int main() {
    printf("SoftShrinkGrad ST: Mock mode not implemented\n");
    return 0;
}
#endif
