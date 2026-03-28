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
#include "aclnn_softshrink.h"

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
// CPU golden for SoftShrink forward
// ============================================================================
static float SoftShrinkGolden(float x, float lambd) {
    if (x > lambd) return x - lambd;
    if (x < -lambd) return x + lambd;
    return 0.0f;
}

// ============================================================================
// Compare NPU results with CPU golden
// ============================================================================
static bool CompareResults(const float* golden, const float* actual,
    int64_t count, double rtol, double atol, const float* inputX = nullptr)
{
    int failCount = 0;
    bool showDetail = (count <= 16);

    for (int64_t i = 0; i < count; i++) {
        bool match = ElementMatch(golden[i], actual[i], rtol, atol);
        if (showDetail && !match) {
            if (inputX) {
                printf("  [%ld] x=%s | expect=%s actual=%s [FAIL]\n",
                    i, FmtFloat(inputX[i]).c_str(),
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
    std::vector<float> inputData;  // explicit data (empty = random)
};

// ============================================================================
// Run a single test case on NPU
// ============================================================================
static bool RunTestCase(const TestCase& tc) {
    int64_t totalSize = 1;
    for (auto d : tc.shape) totalSize *= d;

    std::vector<float> inputHost(totalSize);

    if (!tc.inputData.empty()) {
        assert((int64_t)tc.inputData.size() == totalSize);
        inputHost = tc.inputData;
    } else {
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int64_t i = 0; i < totalSize; i++) inputHost[i] = dist(gen);
    }

    // Compute CPU golden
    std::vector<float> goldenHost(totalSize);
    for (int64_t i = 0; i < totalSize; i++) {
        goldenHost[i] = SoftShrinkGolden(inputHost[i], tc.lambd);
    }

    int64_t elemSize = (tc.dtype == ACL_FLOAT) ? 4 : 2;
    int64_t bufSize = totalSize * elemSize;

    // Convert to fp16 if needed
    std::vector<aclFloat16> inputFp16;
    if (tc.dtype == ACL_FLOAT16) {
        inputFp16.resize(totalSize);
        for (int64_t i = 0; i < totalSize; i++) {
            inputFp16[i] = aclFloatToFloat16(inputHost[i]);
            float x16 = aclFloat16ToFloat(inputFp16[i]);
            goldenHost[i] = SoftShrinkGolden(x16, tc.lambd);
        }
    }

    // Convert to bf16 if needed
    std::vector<uint16_t> inputBf16;
    if (tc.dtype == ACL_BF16) {
        inputBf16.resize(totalSize);
        for (int64_t i = 0; i < totalSize; i++) {
            inputBf16[i] = F32ToBF16(inputHost[i]);
            float xBf = BF16ToF32(inputBf16[i]);
            goldenHost[i] = SoftShrinkGolden(xBf, tc.lambd);
        }
    }

    // Allocate device memory
    void *devInput = nullptr, *devOutput = nullptr;
    aclrtMalloc(&devInput, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOutput, bufSize, ACL_MEM_MALLOC_HUGE_FIRST);

    if (tc.dtype == ACL_FLOAT16) {
        aclrtMemcpy(devInput, bufSize, inputFp16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else if (tc.dtype == ACL_BF16) {
        aclrtMemcpy(devInput, bufSize, inputBf16.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        aclrtMemcpy(devInput, bufSize, inputHost.data(), bufSize, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // Create tensors
    int64_t ndim = tc.shape.size();
    std::vector<int64_t> strides(ndim);
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--) strides[i] = strides[i + 1] * tc.shape[i + 1];

    auto* inputTensor = aclCreateTensor(tc.shape.data(), ndim, tc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, tc.shape.data(), ndim, devInput);
    auto* outputTensor = aclCreateTensor(tc.shape.data(), ndim, tc.dtype,
        strides.data(), 0, ACL_FORMAT_ND, tc.shape.data(), ndim, devOutput);

    // Execute
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    auto ret = aclnnSoftshrinkGetWorkspaceSize(
        inputTensor, static_cast<double>(tc.lambd), outputTensor,
        &workspaceSize, &executor);
    if (ret != 0) {
        printf("  [FAIL] GetWorkspaceSize ret=%d\n", ret);
        aclDestroyTensor(inputTensor);
        aclDestroyTensor(outputTensor);
        aclrtFree(devInput); aclrtFree(devOutput);
        aclrtDestroyStream(stream);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnSoftshrink(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // Read back results
    std::vector<float> resultHost(totalSize);
    if (tc.dtype == ACL_FLOAT16) {
        std::vector<aclFloat16> resultFp16(totalSize);
        aclrtMemcpy(resultFp16.data(), bufSize, devOutput, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
        for (int64_t i = 0; i < totalSize; i++)
            resultHost[i] = aclFloat16ToFloat(resultFp16[i]);
    } else if (tc.dtype == ACL_BF16) {
        std::vector<uint16_t> resultBf16(totalSize);
        aclrtMemcpy(resultBf16.data(), bufSize, devOutput, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
        for (int64_t i = 0; i < totalSize; i++)
            resultHost[i] = BF16ToF32(resultBf16[i]);
    } else {
        aclrtMemcpy(resultHost.data(), bufSize, devOutput, bufSize, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    // Compare
    double rtol = (tc.dtype == ACL_FLOAT) ? 1e-5 : 1e-3;
    double atol = (tc.dtype == ACL_FLOAT) ? 1e-5 : 1e-3;
    if (tc.dtype == ACL_BF16) { rtol = 1e-2; atol = 1e-2; }
    bool pass = CompareResults(goldenHost.data(), resultHost.data(),
        totalSize, rtol, atol,
        (totalSize <= 16) ? inputHost.data() : nullptr);

    // Cleanup
    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outputTensor);
    if (workspace) aclrtFree(workspace);
    aclrtFree(devInput);
    aclrtFree(devOutput);
    aclrtDestroyStream(stream);

    return pass;
}

// ============================================================================
// Helpers
// ============================================================================
static void AddCase(std::vector<TestCase>& v, const std::string& name,
    std::vector<int64_t> shape, aclDataType dtype, float lambd)
{
    v.push_back({name, std::move(shape), dtype, lambd, {}});
}

static void AddExplicit(std::vector<TestCase>& v, const std::string& name,
    std::vector<int64_t> shape, aclDataType dtype, float lambd,
    std::vector<float> data)
{
    v.push_back({name, std::move(shape), dtype, lambd, std::move(data)});
}

// ============================================================================
// Build test cases
// ============================================================================
static std::vector<TestCase> BuildTestCases() {
    std::vector<TestCase> tc;
    const float INF = std::numeric_limits<float>::infinity();
    const float NAN_V = std::numeric_limits<float>::quiet_NaN();

    // Group 1: FP32 1D small/aligned/non-aligned (30 cases)
    for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17, 23, 29,
                      31, 32, 33, 37, 63, 64, 65, 127, 128, 129,
                      255, 256, 257, 511, 512}) {
        AddCase(tc, "FP32 1D [" + std::to_string(n) + "]", {n}, ACL_FLOAT, 0.5f);
    }

    // Group 2: FP32 1D larger (10 cases)
    for (int64_t n : {513, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096}) {
        AddCase(tc, "FP32 1D [" + std::to_string(n) + "]", {n}, ACL_FLOAT, 0.5f);
    }

    // Group 3: FP32 large (5 cases)
    for (int64_t n : {8191, 8192, 16384, 65536, 131072}) {
        AddCase(tc, "FP32 1D large [" + std::to_string(n) + "]", {n}, ACL_FLOAT, 0.5f);
    }

    // Group 4: FP16 1D (20 cases)
    for (int64_t n : {1, 3, 7, 8, 9, 15, 16, 17, 31, 32,
                      33, 63, 64, 65, 128, 255, 256, 1023, 1024, 1025}) {
        AddCase(tc, "FP16 1D [" + std::to_string(n) + "]", {n}, ACL_FLOAT16, 0.5f);
    }

    // Group 5: FP16 large (5 cases)
    for (int64_t n : {2048, 4096, 8192, 65536, 131072}) {
        AddCase(tc, "FP16 1D large [" + std::to_string(n) + "]", {n}, ACL_FLOAT16, 0.5f);
    }

    // Group 6: FP32 multi-dimensional (10 cases)
    AddCase(tc, "FP32 2D [3,5]",       {3, 5},       ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [32,64]",     {32, 64},     ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [128,128]",   {128, 128},   ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 2D [7,13]",      {7, 13},      ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 3D [2,3,4]",     {2, 3, 4},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 3D [3,5,7]",     {3, 5, 7},    ACL_FLOAT, 0.5f);
    AddCase(tc, "FP32 4D [2,3,4,5]",   {2, 3, 4, 5}, ACL_FLOAT, 0.5f);

    // Group 7: FP32 lambd variations (10 cases)
    for (float l : {0.0f, 1e-6f, 0.01f, 0.1f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f, 100.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "FP32 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_FLOAT, l);
    }

    // Group 8: FP16 lambd variations (5 cases)
    for (float l : {0.0f, 0.1f, 0.5f, 1.0f, 5.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "FP16 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_FLOAT16, l);
    }

    // Group 9: Boundary values - explicit data
    // All in threshold (output all zeros)
    AddExplicit(tc, "FP32 all-inside lambd=0.5", {8}, ACL_FLOAT, 0.5f,
        {0, 0.1f, -0.1f, 0.49f, -0.49f, 0.5f, -0.5f, 0.3f});

    // All outside threshold (positive)
    AddExplicit(tc, "FP32 all-outside positive", {8}, ACL_FLOAT, 0.5f,
        {1.0f, 2.0f, 3.0f, 5.0f, 10.0f, 0.51f, 100.0f, 0.6f});

    // All outside threshold (negative)
    AddExplicit(tc, "FP32 all-outside negative", {8}, ACL_FLOAT, 0.5f,
        {-1.0f, -2.0f, -3.0f, -5.0f, -10.0f, -0.51f, -100.0f, -0.6f});

    // Mixed positive/negative/zero branches
    AddExplicit(tc, "FP32 mixed branches", {8}, ACL_FLOAT, 0.5f,
        {1.0f, -1.0f, 0.3f, -0.3f, 0.5f, -0.5f, 2.0f, -2.0f});

    // Exact boundary values (lambd=0.5)
    AddExplicit(tc, "FP32 exact boundary", {8}, ACL_FLOAT, 0.5f,
        {-5.0f, -0.5001f, -0.5f, -0.4999f, 0.4999f, 0.5f, 0.5001f, 5.0f});

    // lambd=0 (all non-zero values shifted)
    AddExplicit(tc, "FP32 lambd=0 boundary", {8}, ACL_FLOAT, 0.0f,
        {0.0f, 0.001f, -0.001f, 1.0f, -1.0f, 5.0f, -5.0f, 0.5f});

    // Zero input
    AddExplicit(tc, "FP32 all-zero", {8}, ACL_FLOAT, 0.5f,
        {0, 0, 0, 0, 0, 0, 0, 0});

    // Large values
    AddExplicit(tc, "FP32 large values", {8}, ACL_FLOAT, 0.5f,
        {1e6f, -1e6f, 1e10f, -1e10f, 1e20f, -1e20f, 1e30f, -1e30f});

    // Small values (all inside)
    AddExplicit(tc, "FP32 tiny values", {8}, ACL_FLOAT, 0.5f,
        {1e-7f, -1e-7f, 1e-10f, -1e-10f, 1e-20f, -1e-20f, 1e-30f, -1e-30f});

    // Special: Inf values
    AddExplicit(tc, "FP32 inf values", {8}, ACL_FLOAT, 0.5f,
        {INF, -INF, INF, -INF, 0.0f, 3.0f, -3.0f, 1.0f});

    // Special: NaN values
    AddExplicit(tc, "FP32 nan values", {8}, ACL_FLOAT, 0.5f,
        {NAN_V, 0.0f, NAN_V, -3.0f, 3.0f, NAN_V, 1.0f, -1.0f});

    // Group 10: BF16 coverage (15 cases)
    for (int64_t n : {1, 3, 8, 16, 32, 64, 128, 256, 512, 1024}) {
        AddCase(tc, "BF16 1D [" + std::to_string(n) + "]", {n}, ACL_BF16, 0.5f);
    }
    for (int64_t n : {2048, 8192, 65536}) {
        AddCase(tc, "BF16 1D large [" + std::to_string(n) + "]", {n}, ACL_BF16, 0.5f);
    }
    AddCase(tc, "BF16 2D [32,64]", {32, 64}, ACL_BF16, 0.5f);
    AddCase(tc, "BF16 3D [2,3,4]", {2, 3, 4}, ACL_BF16, 0.5f);

    // Group 11: BF16 lambd + boundary
    for (float l : {0.0f, 0.5f, 1.0f, 10.0f}) {
        char buf[64]; snprintf(buf, sizeof(buf), "BF16 lambd=%.6g [1024]", l);
        AddCase(tc, buf, {1024}, ACL_BF16, l);
    }
    AddExplicit(tc, "BF16 mixed branches", {8}, ACL_BF16, 0.5f,
        {1.0f, -1.0f, 0.3f, -0.3f, 0.5f, -0.5f, 2.0f, -2.0f});
    AddExplicit(tc, "BF16 all-zero", {8}, ACL_BF16, 0.5f,
        {0, 0, 0, 0, 0, 0, 0, 0});

    return tc;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    printf("\n========================================\n");
    printf("softshrink ST Test\n");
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
    printf("Softshrink ST: Mock mode not implemented\n");
    return 0;
}
#endif
