/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <map>
#include <string>
#include <cstdint>
#include "acl/acl.h"
#include "aclnn_sigmoid_cross_entropy_with_logits.h"

// float16 类型定义
#ifndef HAVE_FLOAT16_TYPE
#if defined(__GNUC__) || defined(__clang__)
using float16 = __fp16;
#else
using float16 = uint16_t;
#endif
#define HAVE_FLOAT16_TYPE
#endif

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            LOG_PRINT("CHECK_RET failed: %s ret=%d %s\n", #cond, (int)ret, aclGetRecentErrMsg()); \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
        fflush(stdout);                 \
    } while (0)

// 测试结果结构体
struct TestResult {
    std::string name;
    std::string dtype;
    bool passed;
    int64_t total_elements;
    int64_t correct_count;
    double accuracy;
    double max_diff;
};

std::vector<TestResult> g_test_results;

// ============ 工具函数 ============
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// ============ CPU 参考实现（修正版）============
template<typename T>
std::vector<T> cpu_sigmoid_cross_entropy_with_logits(
    const std::vector<T>& logits,
    const std::vector<T>& labels,
    const std::vector<int64_t>& shape,
    int64_t reduction = 0)  // 0: none, 1: mean, 2: sum
{
    int64_t total_elements = GetShapeSize(shape);
    std::vector<T> loss(total_elements, 0);
    
    // 数值稳定版本: max(x,0) - x*z + log(1 + exp(-abs(x)))
    for (int64_t i = 0; i < total_elements; ++i) {
        float x = static_cast<float>(logits[i]);
        float z = static_cast<float>(labels[i]);
        
        // 方法1: 标准公式 (数值稳定版本)
        float max_x_0;
        float xz_term;
        float log_term;
        
        if (x >= 0) {
            // 对于 x >= 0: loss = x - x*z + log(1 + exp(-x))
            max_x_0 = x;
            xz_term = x * z;
            
            // 计算 log(1 + exp(-x))
            if (x > 30.0f) {
                // 当 x 很大时，exp(-x) 接近0，log(1+exp(-x)) ≈ exp(-x)
                log_term = expf(-x);
            } else {
                log_term = log1pf(expf(-x));
            }
        } else {
            // 对于 x < 0: loss = 0 - x*z + log(1 + exp(x))
            max_x_0 = 0.0f;
            xz_term = x * z;
            
            // 计算 log(1 + exp(x)) 其中 x < 0
            if (x < -30.0f) {
                // 当 x 很小时，exp(x) 接近0，log(1+exp(x)) ≈ exp(x)
                log_term = expf(x);
            } else {
                log_term = log1pf(expf(x));
            }
        }
        
        float loss_f = max_x_0 - xz_term + log_term;
        
        // 检查 NaN 或 Inf
        if (std::isnan(loss_f) || std::isinf(loss_f)) {
            // 回退到原始公式但使用双精度
            double x_d = static_cast<double>(logits[i]);
            double z_d = static_cast<double>(labels[i]);
            
            // 使用更稳定的方法
            double sigmoid = 1.0 / (1.0 + exp(-x_d));
            double loss_d = -z_d * log(sigmoid) - (1.0 - z_d) * log(1.0 - sigmoid);
            
            // 检查数值范围
            if (loss_d < 0) loss_d = 0;
            
            loss_f = static_cast<float>(loss_d);
        }
        
        // 确保结果在合理范围内
        if (loss_f < 0) loss_f = 0;
        if (loss_f > 100.0f) loss_f = 100.0f;  // 限制最大值
        
        loss[i] = static_cast<T>(loss_f);
    }
    
    // 根据 reduction 处理
    if (reduction == 1) {  // mean
        double sum = 0.0;
        for (int64_t i = 0; i < total_elements; ++i) {
            sum += static_cast<double>(loss[i]);
        }
        double mean = sum / total_elements;
        loss.assign(total_elements, static_cast<T>(mean));
    } else if (reduction == 2) {  // sum
        double sum = 0.0;
        for (int64_t i = 0; i < total_elements; ++i) {
            sum += static_cast<double>(loss[i]);
        }
        loss.assign(total_elements, static_cast<T>(sum));
    }
    
    return loss;
}

// ============ 验证函数（修正版）============
template<typename T>
TestResult verify_sigmoid_cross_entropy(
    const std::vector<T>& logits_data,
    const std::vector<T>& labels_data,
    const std::vector<int64_t>& input_shape,
    const std::vector<T>& acl_output,
    const std::vector<int64_t>& output_shape,
    const std::string& test_name,
    const std::string& dtype_name,
    int64_t reduction = 0)
{
    TestResult result;
    result.name = test_name;
    result.dtype = dtype_name;
    
    LOG_PRINT("\n=== 验证 Sigmoid Cross Entropy: %s (%s) reduction=%ld ===\n", 
              test_name.c_str(), dtype_name.c_str(), reduction);
    
    // 计算CPU参考结果
    auto cpu_output = cpu_sigmoid_cross_entropy_with_logits(logits_data, labels_data, input_shape, reduction);
    
    // 验证所有位置
    int64_t total_elements = GetShapeSize(output_shape);
    int64_t correct_count = 0;
    double max_diff = 0.0;
    double sum_diff = 0.0;
    double sum_rel_diff = 0.0;
    std::vector<int64_t> error_positions;
    
    // 动态阈值
    float threshold;
    if (sizeof(T) == 2) {  // float16
        threshold = 1e-1f;  // 放宽阈值
    } else {  // float32
        threshold = 1e-3f;
    }
    
    LOG_PRINT("\n验证参数: total_elements=%ld, threshold=%.6f\n", total_elements, threshold);
    
    // 打印前几个值用于调试
    LOG_PRINT("\n前5个值的对比:\n");
    for (int64_t i = 0; i < std::min<int64_t>(5, total_elements); ++i) {
        float acl_val = static_cast<float>(acl_output[i]);
        float cpu_val = static_cast<float>(cpu_output[i]);
        float diff = std::abs(acl_val - cpu_val);
        float rel_diff = (cpu_val != 0) ? diff / std::abs(cpu_val) : diff;
        
        LOG_PRINT("  [%ld]: logits=%.4f, labels=%.4f, ACL=%.6f, CPU=%.6f, diff=%.6f, rel_diff=%.6f\n", 
                 i, 
                 static_cast<float>(logits_data[i]),
                 static_cast<float>(labels_data[i]),
                 acl_val, cpu_val, diff, rel_diff);
    }
    
    for (int64_t i = 0; i < total_elements; ++i) {
        float acl_val = static_cast<float>(acl_output[i]);
        float cpu_val = static_cast<float>(cpu_output[i]);
        float diff = std::abs(acl_val - cpu_val);
        float rel_diff = (cpu_val != 0) ? diff / std::abs(cpu_val) : diff;
        
        // 使用绝对误差和相对误差组合判断
        bool is_correct;
        if (cpu_val == 0) {
            is_correct = (diff < threshold);
        } else {
            is_correct = (diff < threshold) || (rel_diff < 0.05f);  // 5% 相对误差
        }
        
        if (is_correct) {
            correct_count++;
        } else {
            error_positions.push_back(i);
            max_diff = std::max(max_diff, static_cast<double>(diff));
            sum_diff += diff;
            sum_rel_diff += rel_diff;
        }
    }
    
    result.total_elements = total_elements;
    result.correct_count = correct_count;
    result.accuracy = static_cast<double>(correct_count) * 100.0 / total_elements;
    result.max_diff = max_diff;
    result.passed = (correct_count == total_elements);
    
    LOG_PRINT("\n=== 验证统计 ===\n");
    LOG_PRINT("总验证位置数: %ld\n", total_elements);
    LOG_PRINT("正确位置数: %ld\n", correct_count);
    LOG_PRINT("错误位置数: %zu\n", error_positions.size());
    LOG_PRINT("正确率: %.2f%%\n", result.accuracy);
    
    if (result.passed) {
        LOG_PRINT("✓ 测试通过！所有位置正确\n");
    } else {
        LOG_PRINT("✗ 测试失败！有 %zu 个错误位置\n", error_positions.size());
    }
    
    if (error_positions.size() > 0) {
        LOG_PRINT("平均误差: %.6f\n", sum_diff / error_positions.size());
        LOG_PRINT("平均相对误差: %.6f\n", sum_rel_diff / error_positions.size());
        LOG_PRINT("最大误差: %.6f\n", max_diff);
        
        // 打印前10个错误位置的详细信息
        LOG_PRINT("\n前10个错误位置详情:\n");
        for (size_t i = 0; i < std::min<size_t>(10, error_positions.size()); ++i) {
            int64_t idx = error_positions[i];
            float acl_val = static_cast<float>(acl_output[idx]);
            float cpu_val = static_cast<float>(cpu_output[idx]);
            float diff = std::abs(acl_val - cpu_val);
            float rel_diff = (cpu_val != 0) ? diff / std::abs(cpu_val) : diff;
            
            LOG_PRINT("  [%ld]: logits=%.4f, labels=%.4f, ACL=%.6f, CPU=%.6f, diff=%.6f, rel_diff=%.6f\n", 
                     idx,
                     static_cast<float>(logits_data[idx]),
                     static_cast<float>(labels_data[idx]),
                     acl_val, cpu_val, diff, rel_diff);
        }
    }
    
    return result;
}

// ============ ACL Tensor 创建函数 ============
template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, 
    const std::vector<int64_t>& shape, 
    void** deviceAddr, 
    aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    if (shape.size() == 4) {
        strides[3] = 1; // W
        strides[2] = shape[3]; // H stride = W
        strides[1] = shape[2] * strides[2]; // C stride = H * W
        strides[0] = shape[1] * strides[1]; // N stride = C * H * W
    } else {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = shape[i + 1] * strides[i + 1];
        }
    }
    std::vector<int64_t> storageDims = shape;

    *tensor = aclCreateTensor(
        shape.data(), shape.size(),
        dataType,
        strides.data(), 0,
        aclFormat::ACL_FORMAT_ND,
        storageDims.data(), storageDims.size(),
        *deviceAddr
    );

    if (*tensor == nullptr) {
        LOG_PRINT("Failed to create tensor\n");
        return ACL_ERROR_FAILURE;
    }

    LOG_PRINT("Created tensor: shape=[");
    for (size_t i = 0; i < shape.size(); ++i) {
        LOG_PRINT("%ld", shape[i]);
        if (i < shape.size() - 1) LOG_PRINT(", ");
    }
    LOG_PRINT("], dataType=%d, deviceAddr=%p\n", dataType, *deviceAddr);

    return ACL_SUCCESS;
}

// ============ 测试用例生成函数 ============
template<typename T>
std::vector<T> generate_0_15_sequence(const std::vector<int64_t>& shape) {
    int64_t total = GetShapeSize(shape);
    std::vector<T> data(total);
    for (int64_t i = 0; i < total; ++i) {
        data[i] = static_cast<T>(i);
    }
    return data;
}

template<typename T>
std::vector<T> generate_binary_labels(const std::vector<int64_t>& shape) {
    int64_t total = GetShapeSize(shape);
    std::vector<T> data(total);
    for (int64_t i = 0; i < total; ++i) {
        data[i] = static_cast<T>((i % 3 == 0) ? 1 : 0);  // 1/3 概率为1
    }
    return data;
}

template<typename T>
std::vector<T> generate_random_logits(const std::vector<int64_t>& shape) {
    int64_t total = GetShapeSize(shape);
    std::vector<T> data(total);
    
    // float16 用小范围，float32 用大范围
    float max_val = (sizeof(T) == 2) ? 5.0f : 10.0f;
    float min_val = (sizeof(T) == 2) ? -5.0f : -10.0f;
    
    for (int64_t i = 0; i < total; ++i) {
        float r = static_cast<float>(rand()) / RAND_MAX;
        data[i] = static_cast<T>(min_val + r * (max_val - min_val));
    }
    return data;
}

template<typename T>
std::vector<T> generate_extreme_values(const std::vector<int64_t>& shape) {
    int64_t total = GetShapeSize(shape);
    std::vector<T> data(total);
    
    float values[] = {-100.0f, -50.0f, -10.0f, -5.0f, -1.0f, -0.5f, -0.1f, 
                      0.0f, 0.1f, 0.5f, 1.0f, 5.0f, 10.0f, 50.0f, 100.0f};
    
    for (int64_t i = 0; i < total; ++i) {
        data[i] = static_cast<T>(values[i % 15]);
    }
    return data;
}

template<typename T>
std::vector<T> generate_near_zero_values(const std::vector<int64_t>& shape) {
    int64_t total = GetShapeSize(shape);
    std::vector<T> data(total);
    
    for (int64_t i = 0; i < total; ++i) {
        float r = static_cast<float>(rand()) / RAND_MAX * 0.2f - 0.1f;  // [-0.1, 0.1]
        data[i] = static_cast<T>(r);
    }
    return data;
}

// ============ 测试执行函数 ============
template<typename T>
bool run_test_case(
    const std::vector<T>& logits_data,
    const std::vector<T>& labels_data,
    const std::vector<int64_t>& input_shape,
    aclrtStream stream,
    aclDataType acl_dtype,
    const std::string& test_name)
{
    std::string dtype_name = (sizeof(T) == 2) ? "float16" : "float32";
    int64_t reduction = 0;  // 固定为 none 模式
    
    LOG_PRINT("\n%s\n", std::string(80, '=').c_str());
    LOG_PRINT("开始测试: %s (%s) reduction=%ld\n", test_name.c_str(), dtype_name.c_str(), reduction);
    LOG_PRINT("输入形状: [");
    for (size_t i = 0; i < input_shape.size(); ++i) {
        LOG_PRINT("%ld", input_shape[i]);
        if (i < input_shape.size() - 1) LOG_PRINT(", ");
    }
    LOG_PRINT("]\n");
    
    // 输出形状与输入相同 (reduction=none)
    std::vector<int64_t> output_shape = input_shape;
    
    // 创建logits tensor
    aclTensor* logits = nullptr;
    void* logitsDeviceAddr = nullptr;
    auto ret = CreateAclTensor(logits_data, input_shape, &logitsDeviceAddr, acl_dtype, &logits);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    // 创建labels tensor
    aclTensor* labels = nullptr;
    void* labelsDeviceAddr = nullptr;
    ret = CreateAclTensor(labels_data, input_shape, &labelsDeviceAddr, acl_dtype, &labels);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    // 创建输出tensor
    std::vector<T> output_host_data(GetShapeSize(output_shape), 0);
    aclTensor* loss = nullptr;
    void* lossDeviceAddr = nullptr;
    ret = CreateAclTensor(output_host_data, output_shape, &lossDeviceAddr, acl_dtype, &loss);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    // 获取workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSigmoidCrossEntropyWithLogitsGetWorkspaceSize(
        logits, labels, reduction,loss, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSigmoidCrossEntropyWithLogitsGetWorkspaceSize failed: %d %s\n", ret,aclGetRecentErrMsg());
        return false;
    }
    LOG_PRINT("workspaceSize=%lu\n", workspaceSize);
    
    // 执行算子
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return false);
    }
    
    ret = aclnnSigmoidCrossEntropyWithLogits(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    // 读取输出结果
    std::vector<T> acl_output_data(GetShapeSize(output_shape), 0);
    ret = aclrtMemcpy(
        acl_output_data.data(), acl_output_data.size() * sizeof(T),
        lossDeviceAddr, acl_output_data.size() * sizeof(T),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    
    // 验证结果
    TestResult result = verify_sigmoid_cross_entropy(
        logits_data, labels_data, input_shape, 
        acl_output_data, output_shape, 
        test_name, dtype_name);
    g_test_results.push_back(result);
    
    // 清理
    aclDestroyTensor(logits);
    aclDestroyTensor(labels);
    aclDestroyTensor(loss);
    if (logitsDeviceAddr) aclrtFree(logitsDeviceAddr);
    if (labelsDeviceAddr) aclrtFree(labelsDeviceAddr);
    if (lossDeviceAddr) aclrtFree(lossDeviceAddr);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    
    LOG_PRINT("%s 测试完成\n", std::string(80, '=').c_str());
    return result.passed;
}

// ============ 测试用例包装函数 ============
template<typename T>
void run_test_suite_for_type(
    aclrtStream stream,
    aclDataType acl_dtype,
    const std::string& type_name)
{
    // 基础序列测试
    {
        std::vector<int64_t> shape = {2, 3, 4};
        auto logits = generate_0_15_sequence<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "基础序列测试 (0-15 sequence)");
    }
    
    // 随机数据测试
    {
        std::vector<int64_t> shape = {2, 3, 4, 5};
        auto logits = generate_random_logits<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "随机数据测试");
    }
    
    // 极端值测试
    {
        std::vector<int64_t> shape = {1, 3, 4, 4};
        auto logits = generate_extreme_values<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "极端值测试 (large/small logits)");
    }
    
    // 近零值测试
    {
        std::vector<int64_t> shape = {1, 3, 4, 4};
        auto logits = generate_near_zero_values<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "近零值测试 (logits near zero)");
    }
    
    // 全正logits测试
    {
        std::vector<int64_t> shape = {2, 2, 3, 3};
        auto logits = generate_0_15_sequence<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "全正logits测试 (positive only)");
    }
    
    // 全负logits测试
    {
        std::vector<int64_t> shape = {2, 2, 3, 3};
        auto logits = generate_0_15_sequence<T>(shape);
        for (auto& v : logits) {
            v = static_cast<T>(-static_cast<float>(v));
        }
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "全负logits测试 (negative only)");
    }
    
    // 2D张量测试
    {
        std::vector<int64_t> shape = {10, 5};  // 10样本，5类别
        auto logits = generate_random_logits<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "2D张量测试 (batch_size=10, num_classes=5)");
    }
    
    // 1D张量测试
    {
        std::vector<int64_t> shape = {8};  // 单个样本的多标签
        auto logits = generate_random_logits<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "1D张量测试 (single sample)");
    }
    
    // 4D张量小尺寸测试
    {
        std::vector<int64_t> shape = {1, 3, 8, 8};
        auto logits = generate_random_logits<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "4D小尺寸测试 (1,3,8,8)");
    }
    
    // 4D张量大尺寸测试
    {
        std::vector<int64_t> shape = {2, 16, 16, 16};
        auto logits = generate_random_logits<T>(shape);
        auto labels = generate_binary_labels<T>(shape);
        run_test_case<T>(logits, labels, shape, stream, acl_dtype, 
                        "4D大尺寸测试 (2,16,16,16)");
    }
}

// ============ 主函数 ============
int main() {
    LOG_PRINT("\n%s\n", std::string(100, '=').c_str());
    LOG_PRINT("Sigmoid Cross Entropy With Logits 算子验证测试 (仅 reduction=none 模式)\n");
    LOG_PRINT("%s\n\n", std::string(100, '=').c_str());
    
    // 清空测试结果
    g_test_results.clear();
    
    // 初始化随机种子
    srand(42);
    
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    
    // 初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return -1);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return -1);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return -1);
    
    // ============ float32 测试 ============
    LOG_PRINT("\n%s\n", std::string(100, '=').c_str());
    LOG_PRINT("float32 测试 (reduction=none)\n");
    LOG_PRINT("%s\n", std::string(100, '=').c_str());
    
    run_test_suite_for_type<float>(stream, ACL_FLOAT, "float32");
    
    // ============ float16 测试 ============
    LOG_PRINT("\n%s\n", std::string(100, '=').c_str());
    LOG_PRINT("float16 测试 (reduction=none)\n");
    LOG_PRINT("%s\n", std::string(100, '=').c_str());
    
    run_test_suite_for_type<float16>(stream, ACL_FLOAT16, "float16");
    
    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    // ============ 打印最终测试结果汇总 ============
    LOG_PRINT("\n%s\n", std::string(100, '=').c_str());
    LOG_PRINT("测试结果汇总 (reduction=none)\n");
    LOG_PRINT("%s\n", std::string(100, '=').c_str());
    
    int total_tests = 0;
    int passed_tests = 0;
    int float32_passed = 0, float32_total = 0;
    int float16_passed = 0, float16_total = 0;
    
    for (const auto& result : g_test_results) {
        total_tests++;
        if (result.passed) {
            passed_tests++;
            if (result.dtype == "float32") float32_passed++;
            else float16_passed++;
        }
        
        if (result.dtype == "float32") float32_total++;
        else float16_total++;
        
        LOG_PRINT("%s [%s] %s\n", 
                 result.passed ? "✓" : "✗",
                 result.dtype.c_str(),
                 result.name.c_str());
        LOG_PRINT("   正确率: %.2f%% (%ld/%ld), 最大误差: %.6f\n", 
                 result.accuracy, result.correct_count, result.total_elements, result.max_diff);
    }
    
    LOG_PRINT("\n%s\n", std::string(100, '=').c_str());
    LOG_PRINT("最终统计 (reduction=none):\n");
    LOG_PRINT("  float32: %d/%d 通过 (%.2f%%)\n", 
             float32_passed, float32_total, 
             float32_total > 0 ? static_cast<float>(float32_passed) * 100 / float32_total : 0);
    LOG_PRINT("  float16: %d/%d 通过 (%.2f%%)\n", 
             float16_passed, float16_total,
             float16_total > 0 ? static_cast<float>(float16_passed) * 100 / float16_total : 0);
    LOG_PRINT("  总计: %d/%d 通过 (%.2f%%)\n", 
             passed_tests, total_tests,
             static_cast<float>(passed_tests) * 100 / total_tests);
    
    if (passed_tests == total_tests) {
        LOG_PRINT("\n✓ 所有测试通过！Sigmoid Cross Entropy With Logits 算子实现正确！\n");
    } else {
        LOG_PRINT("\n✗ 有 %d 个测试失败，请检查算子实现\n", total_tests - passed_tests);
    }
    LOG_PRINT("%s\n", std::string(100, '=').c_str());
    
    return (passed_tests == total_tests) ? 0 : -1;
}