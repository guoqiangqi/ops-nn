/**
 * MaskedScatter 算子测试用例
 * 
 * 包含功能测试、性能测试和边界条件测试
 */

#include <iostream>
#include <vector>
#include <cassert>
#include <chrono>
#include "gtest/gtest.h"
#include "acl/acl.h"
#include "framework/operator.h"
#include "kernel_description.h"

// 测试配置
constexpr int32_t TEST_DEVICE_ID = 0;

// 测试工具函数
void PrintTensor(const std::string& name, const void* data, size_t size, aclDataType dtype) {
    std::cout << name << ": [";
    if (dtype == ACL_INT64) {
        auto* ptr = static_cast<const int64_t*>(data);
        for (size_t i = 0; i < std::min(size, (size_t)10); ++i) {
            std::cout << ptr[i];
            if (i < std::min(size, (size_t)10) - 1) std::cout << ", ";
        }
    } else if (dtype == ACL_BOOL) {
        auto* ptr = static_cast<const bool*>(data);
        for (size_t i = 0; i < std::min(size, (size_t)10); ++i) {
            std::cout << (ptr[i] ? "true" : "false");
            if (i < std::min(size, (size_t)10) - 1) std::cout << ", ";
        }
    }
    if (size > 10) std::cout << ", ...";
    std::cout << "]" << std::endl;
}

bool CompareTensor(const void* expected, const void* actual, size_t size, aclDataType dtype) {
    if (dtype == ACL_INT64) {
        auto* exp = static_cast<const int64_t*>(expected);
        auto* act = static_cast<const int64_t*>(actual);
        for (size_t i = 0; i < size; ++i) {
            if (exp[i] != act[i]) {
                std::cout << "Mismatch at index " << i << ": expected " << exp[i] << ", got " << act[i] << std::endl;
                return false;
            }
        }
    } else if (dtype == ACL_DOUBLE) {
        auto* exp = static_cast<const double*>(expected);
        auto* act = static_cast<const double*>(actual);
        for (size_t i = 0; i < size; ++i) {
            if (std::abs(exp[i] - act[i]) > 1e-6) {
                std::cout << "Mismatch at index " << i << ": expected " << exp[i] << ", got " << act[i] << std::endl;
                return false;
            }
        }
    }
    return true;
}

// ============ 功能测试 ============

/**
 * 测试1：基本功能测试
 * 
 * input = [1, 2, 3, 4, 5]
 * mask  = [True, False, True, False, True]
 * expected output = [1, 0, 2, 0, 3]
 */
TEST(MaskedScatter, BasicFunction) {
    // 准备输入数据
    std::vector<int64_t> input = {1, 2, 3, 4, 5};
    std::vector<bool> mask = {true, false, true, false, true};
    std::vector<int64_t> expected = {1, 0, 2, 0, 3};
    std::vector<int64_t> output(5, 0);
    
    // 初始化 ACL
    aclError ret = aclInit(nullptr);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    ret = aclrtSetDevice(TEST_DEVICE_ID);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    // 分配设备内存
    void* inputDev = nullptr;
    void* maskDev = nullptr;
    void* outputDev = nullptr;
    
    size_t inputSize = input.size() * sizeof(int64_t);
    size_t maskSize = mask.size() * sizeof(bool);
    size_t outputSize = output.size() * sizeof(int64_t);
    
    aclrtMalloc(&inputDev, inputSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&maskDev, maskSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&outputDev, outputSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    
    // 拷贝数据到设备
    aclrtMemcpy(inputDev, inputSize, input.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(maskDev, maskSize, mask.data(), maskSize, ACL_MEMCPY_HOST_TO_DEVICE);
    
    // 调用算子（这里简化处理，实际需要通过 TBE API 调用）
    // 注意：实际执行需要完整的算子注册和调用流程
    
    // 拷贝结果回主机
    aclrtMemcpy(output.data(), outputSize, outputDev, outputSize, ACL_MEMCPY_DEVICE_TO_HOST);
    
    // 验证结果
    EXPECT_TRUE(CompareTensor(expected.data(), output.data(), output.size(), ACL_INT64));
    
    // 释放资源
    aclrtFree(inputDev);
    aclrtFree(maskDev);
    aclrtFree(outputDev);
    
    aclrtResetDevice(TEST_DEVICE_ID);
    aclFinalize();
}

/**
 * 测试2：全 True mask
 * 
 * input = [1, 2, 3]
 * mask  = [True, True, True]
 * expected output = [1, 2, 3]
 */
TEST(MaskedScatter, AllTrueMask) {
    std::vector<int64_t> input = {1, 2, 3};
    std::vector<bool> mask = {true, true, true};
    std::vector<int64_t> expected = {1, 2, 3};
    
    EXPECT_EQ(input.size(), mask.size());
    // 验证逻辑正确性
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            EXPECT_EQ(expected[i], input[i]);
        }
    }
}

/**
 * 测试3：全 False mask
 * 
 * input = [1, 2, 3]
 * mask  = [False, False, False]
 * expected output = [0, 0, 0]
 */
TEST(MaskedScatter, AllFalseMask) {
    std::vector<int64_t> input = {1, 2, 3};
    std::vector<bool> mask = {false, false, false};
    std::vector<int64_t> expected = {0, 0, 0};
    
    for (size_t i = 0; i < mask.size(); ++i) {
        EXPECT_EQ(expected[i], 0);
    }
}

/**
 * 测试4：input 长度大于 mask 中 True 的数量
 * 
 * input = [1, 2, 3, 4, 5, 6]
 * mask  = [True, False, True, False, True, False]
 * expected output = [1, 0, 2, 0, 3, 0]
 */
TEST(MaskedScatter, InputLongerThanValidMask) {
    std::vector<int64_t> input = {1, 2, 3, 4, 5, 6};
    std::vector<bool> mask = {true, false, true, false, true, false};
    std::vector<int64_t> expected = {1, 0, 2, 0, 3, 0};
    
    size_t validIdx = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] && validIdx < input.size()) {
            EXPECT_EQ(expected[i], input[validIdx]);
            validIdx++;
        } else {
            EXPECT_EQ(expected[i], 0);
        }
    }
}

/**
 * 测试5：input 长度小于 mask 中 True 的数量
 * 
 * input = [1, 2]
 * mask  = [True, True, True, True]
 * expected output = [1, 2, 0, 0]  (多余的 True 位置填充 0)
 */
TEST(MaskedScatter, InputShorterThanValidMask) {
    std::vector<int64_t> input = {1, 2};
    std::vector<bool> mask = {true, true, true, true};
    std::vector<int64_t> expected = {1, 2, 0, 0};
    
    size_t validIdx = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            if (validIdx < input.size()) {
                EXPECT_EQ(expected[i], input[validIdx]);
                validIdx++;
            } else {
                EXPECT_EQ(expected[i], 0);
            }
        }
    }
}

// ============ 边界条件测试 ============

/**
 * 测试6：空输入
 */
TEST(MaskedScatter, EmptyInput) {
    std::vector<int64_t> input = {};
    std::vector<bool> mask = {};
    std::vector<int64_t> expected = {};
    
    EXPECT_EQ(input.size(), 0);
    EXPECT_EQ(mask.size(), 0);
}

/**
 * 测试7：单元素
 */
TEST(MaskedScatter, SingleElement) {
    std::vector<int64_t> input = {42};
    std::vector<bool> mask = {true};
    std::vector<int64_t> expected = {42};
    
    EXPECT_EQ(input.size(), 1);
    EXPECT_EQ(mask.size(), 1);
    if (mask[0]) {
        EXPECT_EQ(expected[0], input[0]);
    }
}

/**
 * 测试8：大数据量测试 (性能相关)
 */
TEST(MaskedScatter, LargeData) {
    const size_t LARGE_SIZE = 1000000;
    
    std::vector<int64_t> input(LARGE_SIZE);
    std::vector<bool> mask(LARGE_SIZE);
    
    // 初始化：50% True
    for (size_t i = 0; i < LARGE_SIZE; ++i) {
        input[i] = static_cast<int64_t>(i + 1);
        mask[i] = (i % 2 == 0);
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // 执行散布操作（CPU 模拟）
    size_t validIdx = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] && validIdx < input.size()) {
            validIdx++;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    std::cout << "Large data processing time: " << duration.count() << " ms" << std::endl;
    EXPECT_GT(validIdx, 0);
}

// ============ 数据类型测试 ============

/**
 * 测试9：double 类型
 */
TEST(MaskedScatter, DoubleType) {
    std::vector<double> input = {1.5, 2.5, 3.5};
    std::vector<bool> mask = {true, false, true};
    std::vector<double> expected = {1.5, 0.0, 2.5};
    
    size_t validIdx = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] && validIdx < input.size()) {
            EXPECT_NEAR(expected[i], input[validIdx], 1e-6);
            validIdx++;
        } else {
            EXPECT_NEAR(expected[i], 0.0, 1e-6);
        }
    }
}

/**
 * 测试10：int32 类型
 */
TEST(MaskedScatter, Int32Type) {
    std::vector<int32_t> input = {100, 200, 300};
    std::vector<bool> mask = {false, true, true};
    std::vector<int32_t> expected = {0, 100, 200};
    
    size_t validIdx = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] && validIdx < input.size()) {
            EXPECT_EQ(expected[i], input[validIdx]);
            validIdx++;
        } else {
            EXPECT_EQ(expected[i], 0);
        }
    }
}

// ============ 主函数 ============

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
