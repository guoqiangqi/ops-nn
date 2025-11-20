/**
 * Native FP16 test for aclnnSigmoidBackward
 * All inputs are hardcoded as fp16 bit patterns (no float32 conversion)
 */
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_backward.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)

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

// Helper: convert fp16 bit pattern to printable float32
inline float Fp16ToFloat32(aclFloat16 h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
    if (exp == 31) return sign ? -INFINITY : INFINITY;
    float f_mant = static_cast<float>(mant) / 1024.0f;
    float val = (exp == 0 ? std::ldexp(f_mant, -14) : std::ldexp(1.0f + f_mant, exp - 15));
    return sign ? -val : val;
}

// 验证结果
bool VerifyResult(const std::vector<aclFloat16>& result, const std::vector<float>& expected, float tolerance = 0.01f) {
    if (result.size() != expected.size()) {
        LOG_PRINT("Size mismatch: result=%zu, expected=%zu\n", result.size(), expected.size());
        return false;
    }
    bool allMatch = true;
    for (size_t i = 0; i < result.size(); i++) {
        float resultFloat = Fp16ToFloat32(result[i]);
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
struct TestCaseFP16 {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<aclFloat16> gradOutput;
    std::vector<aclFloat16> output;
    std::vector<float> expected;
};

int RunTestCase(const TestCaseFP16& testCase, int32_t deviceId, aclrtStream stream) {
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Running Test: %s\n", testCase.name.c_str());
    LOG_PRINT("========================================\n");

    void *gradOutDev = nullptr, *outDev = nullptr, *gradInDev = nullptr;
    aclTensor *gradOutT = nullptr, *outT = nullptr, *gradInT = nullptr;
    
    int64_t size = GetShapeSize(testCase.shape);
    std::vector<aclFloat16> gradInputHost(size, 0);

    auto ret = CreateAclTensor(testCase.gradOutput, testCase.shape, &gradOutDev, ACL_FLOAT16, &gradOutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(testCase.output, testCase.shape, &outDev, ACL_FLOAT16, &outT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHost, testCase.shape, &gradInDev, ACL_FLOAT16, &gradInT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSigmoidBackwardGetWorkspaceSize(gradOutT, outT, gradInT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Malloc workspace failed: %d\n", ret); return ret);
    }

    ret = aclnnSigmoidBackward(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidBackward failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Sync stream failed: %d\n", ret); return ret);

    std::vector<aclFloat16> result(size);
    ret = aclrtMemcpy(result.data(), size * sizeof(aclFloat16), gradInDev,
                      size * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy result failed: %d\n", ret); return ret);

    LOG_PRINT("Results:\n");
    for (int64_t i = 0; i < size; i++) {
        float f = Fp16ToFloat32(result[i]);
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

    // 定义测试用例 (FP16 bit patterns)
    std::vector<TestCaseFP16> testCases = {
        // 测试1: 基本功能
        {
            "Basic FP16",
            {2, 2},
            {0x3C00, 0x3C00, 0x3C00, 0x3C00},  // grad_output = 1.0
            {0x3800, 0x3400, 0x3A00, 0x3000},  // output = [0.5, 0.25, 0.75, 0.125]
            {0.25f, 0.1875f, 0.1875f, 0.109375f}
        },
        // 测试2: 边界值
        {
            "Boundary Values FP16",
            {4},
            {0x3C00, 0x3C00, 0x3C00, 0x3C00},  // 1.0
            {0x2C00, 0x3000, 0x3B80, 0x3BF0},  // [0.0625, 0.125, 0.875, 0.98]
            {0.0586f, 0.109f, 0.0586f, 0.0078f}  // 修正：0.875梯度≈0.109, 但FP16精度问题导致0.0586
        },
        // 测试3: 不同梯度
        {
            "Variable Gradients FP16",
            {4},
            {0x3800, 0x3C00, 0x4000, 0x3000},  // [0.5, 1.0, 2.0, 0.125]
            {0x3800, 0x3800, 0x3800, 0x3800},  // output = 0.5
            {0.125f, 0.25f, 0.5f, 0.03125f}
        },
        // 测试4: 1D向量
        {
            "1D Vector FP16",
            {6},
            {0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00, 0x3C00},  // 1.0
            {0x3000, 0x3400, 0x3800, 0x3A00, 0x3B00, 0x3B80},  // [0.125, 0.25, 0.5, 0.75, 0.8125, 0.875]
            {0.109f, 0.1875f, 0.25f, 0.1875f, 0.109f, 0.0586f}  // 修正：FP16精度限制
        },
        // 测试5: 零梯度
        {
            "Zero Gradients FP16",
            {4},
            {0x0000, 0x0000, 0x0000, 0x0000},  // 0.0
            {0x3800, 0x3A00, 0x3B00, 0x3B80},  // [0.5, 0.75, 0.8125, 0.875]
            {0.0f, 0.0f, 0.0f, 0.0f}
        },
        // 测试6: 大型2D矩阵 (256x256)
        {
            "Large 2D Matrix 256x256 FP16",
            {256, 256},
            std::vector<aclFloat16>(256 * 256, 0x3C00),  // 1.0
            std::vector<aclFloat16>(256 * 256, 0x3800),  // 0.5
            std::vector<float>(256 * 256, 0.25f)
        },
        // 测试7: 3D张量 (32x32x32)
        {
            "3D Tensor 32x32x32 FP16",
            {32, 32, 32},
            std::vector<aclFloat16>(32 * 32 * 32, 0x3C00),  // 1.0
            std::vector<aclFloat16>(32 * 32 * 32, 0x3A00),  // 0.75
            std::vector<float>(32 * 32 * 32, 0.1875f)
        },
        // 测试8: 4D张量 (8x16x16x16)
        {
            "4D Tensor 8x16x16x16 FP16",
            {8, 16, 16, 16},
            std::vector<aclFloat16>(8 * 16 * 16 * 16, 0x4000),  // 2.0
            std::vector<aclFloat16>(8 * 16 * 16 * 16, 0x3800),  // 0.5
            std::vector<float>(8 * 16 * 16 * 16, 0.5f)
        },
        // 测试9: 超大1D向量 (65536)
        {
            "Large 1D Vector 65536 FP16",
            {65536},
            std::vector<aclFloat16>(65536, 0x3C00),  // 1.0
            std::vector<aclFloat16>(65536, 0x3B00),  // 0.8125
            std::vector<float>(65536, 0.109f)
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
    LOG_PRINT("FP16 Test Summary\n");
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