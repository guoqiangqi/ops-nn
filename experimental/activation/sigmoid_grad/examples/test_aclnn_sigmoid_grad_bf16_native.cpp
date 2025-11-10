/**
 * Native BF16 test for aclnnSigmoidGrad using bfloat16_t
 * All inputs are hardcoded as BF16 bit patterns (no float32 conversion)
 */
#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_grad.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)

// 定义 bfloat16_t 类型（16位无符号整数表示）
using bfloat16_t = uint16_t;

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (int64_t dim : shape) size *= dim;
    return size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    size_t sizeBytes = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, sizeBytes, hostData.data(), sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(),
        dataType,
        strides.data(), 0,
        ACL_FORMAT_ND,
        shape.data(), shape.size(),
        *deviceAddr
    );
    return 0;
}

// Convert float32 to bfloat16 by truncating lower 16 bits of IEEE754 representation
inline bfloat16_t FloatToBFloat16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    // BF16: 取高16位（符号位 + 8位指数 + 7位尾数）
    return static_cast<bfloat16_t>(bits >> 16);
}

// Convert bfloat16 to float32 by zero-extending mantissa
inline float BFloat16ToFloat(bfloat16_t bf16) {
    // BF16 -> FP32: 低16位补零
    uint32_t f32_bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &f32_bits, sizeof(f));
    return f;
}

// 验证结果
// Precision requirements: float: 1e-4, float16: 1e-3, bfloat16: 1e-3
bool VerifyResult(const std::vector<bfloat16_t>& result, const std::vector<float>& expected, float tolerance = 1e-3f) {
    if (result.size() != expected.size()) {
        LOG_PRINT("Size mismatch: result=%zu, expected=%zu\n", result.size(), expected.size());
        return false;
    }
    bool allMatch = true;
    for (size_t i = 0; i < result.size(); i++) {
        float resultFloat = BFloat16ToFloat(result[i]);
        float diff = std::abs(resultFloat - expected[i]);
        if (diff > tolerance) {
            LOG_PRINT("Mismatch at index %zu: result=%.6f, expected=%.6f, diff=%.6f\n", 
                      i, resultFloat, expected[i], diff);
            allMatch = false;
        }
    }
    return allMatch;
}

// 测试用例结构
struct TestCaseBF16 {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<bfloat16_t> gradOutput;
    std::vector<bfloat16_t> output;
    std::vector<float> expected;
};

int RunTestCase(const TestCaseBF16& testCase, int32_t deviceId, aclrtStream stream) {
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Running Test: %s\n", testCase.name.c_str());
    LOG_PRINT("========================================\n");

    void *gradOutDev = nullptr, *outDev = nullptr, *gradInDev = nullptr;
    aclTensor *gradOutT = nullptr, *outT = nullptr, *gradInT = nullptr;
    
    int64_t size = GetShapeSize(testCase.shape);
    std::vector<bfloat16_t> gradInputHost(size, 0);

    auto ret = CreateAclTensor(testCase.gradOutput, testCase.shape, &gradOutDev, ACL_BF16, &gradOutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(testCase.output, testCase.shape, &outDev, ACL_BF16, &outT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHost, testCase.shape, &gradInDev, ACL_BF16, &gradInT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSigmoidGradGetWorkspaceSize(gradOutT, outT, gradInT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Malloc workspace failed: %d\n", ret); return ret);
    }

    ret = aclnnSigmoidGrad(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGrad failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Sync stream failed: %d\n", ret); return ret);

    std::vector<bfloat16_t> result(size);
    ret = aclrtMemcpy(result.data(), size * sizeof(bfloat16_t), gradInDev,
                      size * sizeof(bfloat16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy result failed: %d\n", ret); return ret);

    LOG_PRINT("Results:\n");
    for (int64_t i = 0; i < size; i++) {
        float f = BFloat16ToFloat(result[i]);
        LOG_PRINT("  result[%ld] = %.6f (expected: %.6f)\n", i, f, testCase.expected[i]);
    }

    bool passed = VerifyResult(result, testCase.expected);
    LOG_PRINT("\nTest %s: %s\n", testCase.name.c_str(), passed ? "PASSED ✓" : "FAILED ✗");

    aclDestroyTensor(gradOutT); aclDestroyTensor(outT); aclDestroyTensor(gradInT);
    aclrtFree(gradOutDev); aclrtFree(outDev); aclrtFree(gradInDev);
    if (workspace) aclrtFree(workspace);

    return passed ? 0 : 1;
}

int main() {
    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 定义测试用例 (BF16)
    // Precision requirements: float: 1e-4, float16: 1e-3, bfloat16: 1e-3
    // Formula: grad_input = grad_output * output * (1 - output)
    std::vector<TestCaseBF16> testCases = {
        // 测试1: 混合sigmoid输出值
        {
            "Mixed Sigmoid Outputs BF16",
            {2, 3},
            {FloatToBFloat16(2.0f), FloatToBFloat16(1.5f), FloatToBFloat16(0.8f), 
             FloatToBFloat16(1.2f), FloatToBFloat16(0.6f), FloatToBFloat16(1.8f)},
            {FloatToBFloat16(0.3f), FloatToBFloat16(0.6f), FloatToBFloat16(0.85f), 
             FloatToBFloat16(0.15f), FloatToBFloat16(0.45f), FloatToBFloat16(0.73f)},
            // grad_input = grad_output * output * (1 - output)
            {0.42f, 0.36f, 0.102f, 0.153f, 0.1485f, 0.35478f}
        },
        // 测试2: 极端sigmoid输出值
        {
            "Extreme Sigmoid Outputs BF16",
            {5},
            {FloatToBFloat16(1.0f), FloatToBFloat16(1.0f), FloatToBFloat16(1.0f), 
             FloatToBFloat16(1.0f), FloatToBFloat16(1.0f)},
            {FloatToBFloat16(0.05f), FloatToBFloat16(0.2f), FloatToBFloat16(0.5f), 
             FloatToBFloat16(0.8f), FloatToBFloat16(0.95f)},
            // grad_input = 1.0 * output * (1 - output)
            {0.0475f, 0.16f, 0.25f, 0.16f, 0.0475f}
        },
        // 测试3: 多样化梯度和输出组合
        {
            "Diverse Gradients and Outputs BF16",
            {2, 2},
            {FloatToBFloat16(3.0f), FloatToBFloat16(-1.5f), 
             FloatToBFloat16(0.25f), FloatToBFloat16(2.5f)},
            {FloatToBFloat16(0.4f), FloatToBFloat16(0.65f), 
             FloatToBFloat16(0.55f), FloatToBFloat16(0.28f)},
            // grad_input = grad_output * output * (1 - output)
            {0.72f, -0.34125f, 0.061875f, 0.504f}
        }
    };

    // 运行所有测试
    int totalTests = testCases.size();
    int passedTests = 0;
    
    for (const auto& testCase : testCases) {
        ret = RunTestCase(testCase, deviceId, stream);
        if (ret == 0) {
            passedTests++;
        }
    }

    // 打印总结
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("BF16 Test Summary\n");
    LOG_PRINT("========================================\n");
    LOG_PRINT("Total Tests: %d\n", totalTests);
    LOG_PRINT("Passed: %d\n", passedTests);
    LOG_PRINT("Failed: %d\n", totalTests - passedTests);
    LOG_PRINT("Success Rate: %.1f%%\n", (passedTests * 100.0 / totalTests));
    LOG_PRINT("========================================\n");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (passedTests == totalTests) ? 0 : 1;
}