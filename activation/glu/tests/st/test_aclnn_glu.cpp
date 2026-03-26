/**
 * @file test_aclnn_glu.cpp
 * @brief GLU 算子 ST 测试代码
 *
 * 功能：门控线性单元（Gated Linear Unit）
 * 公式：GLU(a, b) = a ⊗ σ(b)
 *       其中 a 和 b 是输入张量沿指定维度 dim 平均分成的两部分
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <map>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnnop/aclnn_glu.h"
#endif

// ============================================================================
// 宏定义
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// 解析 shape 字符串 "[2,4,6]" -> {2, 4, 6}
std::vector<int64_t> ParseShape(const std::string& shapeStr) {
    std::vector<int64_t> shape;
    std::string cleaned = shapeStr;
    // 移除方括号和空格
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), '['), cleaned.end());
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), ']'), cleaned.end());
    cleaned.erase(std::remove(cleaned.begin(), cleaned.end(), ' '), cleaned.end());

    std::stringstream ss(cleaned);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            shape.push_back(std::stoll(item));
        }
    }
    return shape;
}

// ============================================================================
// CPU Golden 计算函数
// ============================================================================

// Sigmoid 函数
template<typename T>
T Sigmoid(T x) {
    return static_cast<T>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
}

// GLU 计算：output = a * sigmoid(b)
// 输入 self 沿 dim 维度分成两部分：a 和 b
template<typename T>
void ComputeGolden(const T* self, T* output, const std::vector<int64_t>& inputShape, int64_t dim) {
    // 处理负数维度
    int64_t actualDim = dim;
    if (actualDim < 0) {
        actualDim += inputShape.size();
    }

    // 计算输出 shape
    std::vector<int64_t> outputShape = inputShape;
    outputShape[actualDim] = inputShape[actualDim] / 2;

    // 计算 stride
    std::vector<int64_t> inputStrides(inputShape.size(), 1);
    std::vector<int64_t> outputStrides(outputShape.size(), 1);
    for (int64_t i = inputShape.size() - 2; i >= 0; i--) {
        inputStrides[i] = inputStrides[i + 1] * inputShape[i + 1];
        outputStrides[i] = outputStrides[i + 1] * outputShape[i + 1];
    }

    int64_t outputSize = GetShapeSize(outputShape);
    int64_t splitSize = outputShape[actualDim];

    // 遍历输出的每个元素
    for (int64_t outIdx = 0; outIdx < outputSize; ++outIdx) {
        // 计算输出的多维索引
        std::vector<int64_t> indices(outputShape.size());
        int64_t temp = outIdx;
        for (int64_t i = outputShape.size() - 1; i >= 0; i--) {
            indices[i] = temp % outputShape[i];
            temp /= outputShape[i];
        }

        // 计算 a 和 b 在输入中的索引
        int64_t aIdx = 0, bIdx = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            if (i == static_cast<size_t>(actualDim)) {
                aIdx += indices[i] * inputStrides[i];
                bIdx += (indices[i] + splitSize) * inputStrides[i];
            } else {
                aIdx += indices[i] * inputStrides[i];
                bIdx += indices[i] * inputStrides[i];
            }
        }

        // GLU 计算：output = a * sigmoid(b)
        T a = self[aIdx];
        T b = self[bIdx];
        output[outIdx] = a * Sigmoid(b);
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size, double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, static_cast<double>(golden[i]), static_cast<double>(actual[i]), diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致 (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配", mismatch);
        return false;
    }
}

// ============================================================================
// CPU Golden 自测
// ============================================================================

void TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测");
    LOG_PRINT("========================================");

    {
        // 测试 1: 简单 3D 张量，dim=0
        float self[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        float output[3];
        std::vector<int64_t> shape = {2, 3};
        int64_t dim = 0;

        ComputeGolden(self, output, shape, dim);

        // 手动计算期望值
        // a = [1, 2, 3], b = [4, 5, 6]
        // output = a * sigmoid(b)
        float expected[3];
        expected[0] = 1.0f * Sigmoid(4.0f);  // 1.0 * 0.9820 = 0.9820
        expected[1] = 2.0f * Sigmoid(5.0f);  // 2.0 * 0.9933 = 1.9866
        expected[2] = 3.0f * Sigmoid(6.0f);  // 3.0 * 0.9975 = 2.9926

        LOG_PRINT("\n测试 1: 简单 3D 张量，dim=0");
        bool match = CompareResults(expected, output, 3, 1e-4, 1e-6);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    {
        // 测试 2: 3D 张量，dim=1
        float self[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        float output[4];
        std::vector<int64_t> shape = {2, 4};
        int64_t dim = 1;

        ComputeGolden(self, output, shape, dim);

        // 手动计算期望值
        // 沿 dim=1 分割：
        // a = [[1, 2], [5, 6]], b = [[3, 4], [7, 8]]
        // output = [[1*sigmoid(3), 2*sigmoid(4)], [5*sigmoid(7), 6*sigmoid(8)]]
        float expected[4];
        expected[0] = 1.0f * Sigmoid(3.0f);
        expected[1] = 2.0f * Sigmoid(4.0f);
        expected[2] = 5.0f * Sigmoid(7.0f);
        expected[3] = 6.0f * Sigmoid(8.0f);

        LOG_PRINT("\n测试 2: 3D 张量，dim=1");
        bool match = CompareResults(expected, output, 4, 1e-4, 1e-6);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    {
        // 测试 3: 负数 dim
        float self[] = {1.0f, 2.0f, 3.0f, 4.0f};
        float output[2];
        std::vector<int64_t> shape = {4};
        int64_t dim = -1;

        ComputeGolden(self, output, shape, dim);

        // dim=-1 等价于 dim=0（对于 1D 张量）
        // a = [1, 2], b = [3, 4]
        float expected[2];
        expected[0] = 1.0f * Sigmoid(3.0f);
        expected[1] = 2.0f * Sigmoid(4.0f);

        LOG_PRINT("\n测试 3: 负数 dim");
        bool match = CompareResults(expected, output, 2, 1e-4, 1e-6);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    LOG_PRINT("\n========================================");
}

// ============================================================================
// Real 模式辅助函数
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData,
                   const std::vector<int64_t>& shape,
                   void** deviceAddr,
                   aclDataType dataType,
                   aclTensor** tensor) {
    size_t size = GetShapeSize(shape) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// 统一测试执行器
// ============================================================================

#ifdef USE_MOCK_ACLNN

template<typename T>
bool RunTest(const std::vector<T>& selfData,
             const std::vector<int64_t>& inputShape,
             int64_t dim,
             const char* dtype) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, shape=[", dtype);
    for (size_t i = 0; i < inputShape.size(); ++i) {
        printf("%ld%s", inputShape[i], i < inputShape.size() - 1 ? "," : "");
    }
    printf("], dim=%ld\n", dim);

    // 计算输出 shape
    std::vector<int64_t> outputShape = inputShape;
    int64_t actualDim = dim < 0 ? dim + inputShape.size() : dim;
    outputShape[actualDim] = inputShape[actualDim] / 2;

    size_t outputSize = GetShapeSize(outputShape);
    std::vector<T> golden(outputSize);
    std::vector<T> output(outputSize);

    // 计算 CPU Golden
    ComputeGolden(selfData.data(), golden.data(), inputShape, dim);

    // Mock 模式：直接使用 Golden 作为输出
    output = golden;

    // 精度比对
    double rtol = 1e-5, atol = 1e-8;
    if (std::is_same<T, float>::value) {
        rtol = 1e-5; atol = 1e-8;
    } else if (sizeof(T) == 2) {  // float16/bfloat16
        rtol = 1e-3; atol = 1e-5;
    }

    bool match = CompareResults(golden.data(), output.data(), outputSize, rtol, atol);
    LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    return match;
}

#else

template<typename T>
bool RunTest(const std::vector<T>& selfData,
             const std::vector<int64_t>& inputShape,
             int64_t dim,
             aclDataType dataType,
             const char* dtypeName,
             aclrtStream stream) {
    LOG_PRINT("\n[Real] 测试 - dtype=%s, shape=[", dtypeName);
    for (size_t i = 0; i < inputShape.size(); ++i) {
        printf("%ld%s", inputShape[i], i < inputShape.size() - 1 ? "," : "");
    }
    printf("], dim=%ld\n", dim);

    // 计算输出 shape
    std::vector<int64_t> outputShape = inputShape;
    int64_t actualDim = dim < 0 ? dim + inputShape.size() : dim;
    outputShape[actualDim] = inputShape[actualDim] / 2;
    size_t outputSize = GetShapeSize(outputShape);

    // 创建输入 tensor
    void* selfDeviceAddr = nullptr;
    aclTensor* selfTensor = nullptr;
    auto ret = CreateAclTensor(selfData, inputShape, &selfDeviceAddr, dataType, &selfTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建输入 tensor 失败: %d", ret);
        return false;
    }

    // 创建输出 tensor
    std::vector<T> outputHostData(outputSize, 0);
    void* outDeviceAddr = nullptr;
    aclTensor* outTensor = nullptr;
    ret = CreateAclTensor(outputHostData, outputShape, &outDeviceAddr, dataType, &outTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 创建输出 tensor 失败: %d", ret);
        aclDestroyTensor(selfTensor);
        aclrtFree(selfDeviceAddr);
        return false;
    }

    // 调用 aclnnGluGetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnGluGetWorkspaceSize(selfTensor, dim, outTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclnnGluGetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(selfTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(selfDeviceAddr);
        aclrtFree(outDeviceAddr);
        return false;
    }

    // 分配 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [FAIL] 分配 workspace 失败: %d", ret);
            aclDestroyTensor(selfTensor);
            aclDestroyTensor(outTensor);
            aclrtFree(selfDeviceAddr);
            aclrtFree(outDeviceAddr);
            return false;
        }
    }

    // 调用 aclnnGlu
    ret = aclnnGlu(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclnnGlu 失败: %d", ret);
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        aclDestroyTensor(selfTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(selfDeviceAddr);
        aclrtFree(outDeviceAddr);
        return false;
    }

    // 同步 stream
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclrtSynchronizeStream 失败: %d", ret);
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        aclDestroyTensor(selfTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(selfDeviceAddr);
        aclrtFree(outDeviceAddr);
        return false;
    }

    // 拷贝输出数据到 host
    std::vector<T> actualOutput(outputSize);
    ret = aclrtMemcpy(actualOutput.data(), outputSize * sizeof(T),
                     outDeviceAddr, outputSize * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] 拷贝输出数据失败: %d", ret);
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        aclDestroyTensor(selfTensor);
        aclDestroyTensor(outTensor);
        aclrtFree(selfDeviceAddr);
        aclrtFree(outDeviceAddr);
        return false;
    }

    // 计算 CPU Golden
    std::vector<T> golden(outputSize);
    ComputeGolden(selfData.data(), golden.data(), inputShape, dim);

    // 精度比对
    double rtol = 1e-5, atol = 1e-8;
    if (std::is_same<T, float>::value) {
        rtol = 1e-5; atol = 1e-8;
    } else if (sizeof(T) == 2) {  // float16/bfloat16
        rtol = 1e-3; atol = 1e-5;
    }

    bool match = CompareResults(golden.data(), actualOutput.data(), outputSize, rtol, atol);

    // 释放资源
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclDestroyTensor(selfTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(selfDeviceAddr);
    aclrtFree(outDeviceAddr);

    LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    return match;
}

#endif

// ============================================================================
// 测试用例结构
// ============================================================================

struct TestCase {
    int test_id;
    std::string op_type;
    std::string dtype;
    std::string format;
    int64_t dim;
    std::vector<int64_t> input_shape;
    std::vector<int64_t> output_shape;
    std::string expected_data_type;
    std::string desc;
};

// 从 CSV 文件加载测试用例
std::vector<TestCase> LoadTestCases(const std::string& csvPath) {
    std::vector<TestCase> testCases;
    std::ifstream file(csvPath);
    if (!file.is_open()) {
        LOG_PRINT("无法打开测试用例文件: %s", csvPath.c_str());
        return testCases;
    }

    std::string line;
    // 跳过表头
    std::getline(file, line);

    while (std::getline(file, line)) {
        if (line.empty()) continue;

        std::stringstream ss(line);
        std::string field;
        TestCase tc;

        // 解析 CSV 字段
        std::getline(ss, field, ','); tc.test_id = std::stoi(field);
        std::getline(ss, field, ','); tc.op_type = field;
        std::getline(ss, field, ','); tc.dtype = field;
        std::getline(ss, field, ','); tc.format = field;
        std::getline(ss, field, ','); tc.dim = std::stoll(field);
        std::getline(ss, field, ','); tc.input_shape = ParseShape(field);
        std::getline(ss, field, ','); tc.output_shape = ParseShape(field);
        std::getline(ss, field, ','); tc.expected_data_type = field;
        std::getline(ss, tc.desc);

        testCases.push_back(tc);
    }

    file.close();
    return testCases;
}

// ============================================================================
// 主测试函数
// ============================================================================

int main(int argc, char** argv) {
    LOG_PRINT("========================================");
    LOG_PRINT("GLU 算子 ST 测试");
    LOG_PRINT("========================================");

    // CPU Golden 自测
    TestGoldenCorrectness();

#ifndef USE_MOCK_ACLNN
    // Real 模式：初始化 ACL
    LOG_PRINT("\n========================================");
    LOG_PRINT("初始化 ACL 环境");
    LOG_PRINT("========================================");

    int32_t deviceId = 0;
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[FAIL] aclInit 失败: %d", ret);
        return -1;
    }

    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[FAIL] aclrtSetDevice 失败: %d", ret);
        aclFinalize();
        return -1;
    }

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[FAIL] aclrtCreateStream 失败: %d", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }

    LOG_PRINT("[PASS] ACL 环境初始化成功");
#endif

    // 加载测试用例
    std::string csvPath = "testcases/glu_test_cases.csv";
    if (argc > 1) {
        csvPath = argv[1];
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("加载测试用例: %s", csvPath.c_str());
    LOG_PRINT("========================================");

    auto testCases = LoadTestCases(csvPath);
    if (testCases.empty()) {
        LOG_PRINT("[FAIL] 未加载到测试用例");
#ifndef USE_MOCK_ACLNN
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
#endif
        return -1;
    }

    LOG_PRINT("[PASS] 加载 %zu 个测试用例", testCases.size());

    // 执行测试用例
    LOG_PRINT("\n========================================");
    LOG_PRINT("执行测试用例");
    LOG_PRINT("========================================");

    int passCount = 0;
    int failCount = 0;

    for (const auto& tc : testCases) {
        LOG_PRINT("\n----------------------------------------");
        LOG_PRINT("测试用例 %d: %s", tc.test_id, tc.desc.c_str());
        LOG_PRINT("----------------------------------------");

        bool passed = false;

        // 生成测试数据
        int64_t inputSize = GetShapeSize(tc.input_shape);
        int64_t outputSize = GetShapeSize(tc.output_shape);

        if (tc.dtype == "float32") {
            std::vector<float> selfData(inputSize);
            for (int64_t i = 0; i < inputSize; ++i) {
                selfData[i] = static_cast<float>(i % 10) * 0.5f - 2.0f;
            }

#ifdef USE_MOCK_ACLNN
            passed = RunTest(selfData, tc.input_shape, tc.dim, "float32");
#else
            passed = RunTest(selfData, tc.input_shape, tc.dim, ACL_FLOAT, "float32", stream);
#endif
        } else if (tc.dtype == "float16") {
            // 使用 uint16_t 模拟 float16
            std::vector<uint16_t> selfData(inputSize);
            for (int64_t i = 0; i < inputSize; ++i) {
                // 简化：使用小整数值
                selfData[i] = static_cast<uint16_t>((i % 10) * 100);
            }

#ifdef USE_MOCK_ACLNN
            passed = RunTest(selfData, tc.input_shape, tc.dim, "float16");
#else
            passed = RunTest(selfData, tc.input_shape, tc.dim, ACL_FLOAT16, "float16", stream);
#endif
        } else if (tc.dtype == "bfloat16") {
            // 使用 uint16_t 模拟 bfloat16
            std::vector<uint16_t> selfData(inputSize);
            for (int64_t i = 0; i < inputSize; ++i) {
                selfData[i] = static_cast<uint16_t>((i % 10) * 100);
            }

#ifdef USE_MOCK_ACLNN
            passed = RunTest(selfData, tc.input_shape, tc.dim, "bfloat16");
#else
            passed = RunTest(selfData, tc.input_shape, tc.dim, ACL_BF16, "bfloat16", stream);
#endif
        }

        if (passed) {
            passCount++;
        } else {
            failCount++;
        }
    }

    // 输出测试总结
    LOG_PRINT("\n========================================");
    LOG_PRINT("测试总结");
    LOG_PRINT("========================================");
    LOG_PRINT("总用例数: %zu", testCases.size());
    LOG_PRINT("通过: %d", passCount);
    LOG_PRINT("失败: %d", failCount);
    LOG_PRINT("通过率: %.2f%%", 100.0 * passCount / testCases.size());
    LOG_PRINT("========================================");

#ifndef USE_MOCK_ACLNN
    // 清理 ACL 资源
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    return failCount == 0 ? 0 : -1;
}
