/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
 
/**
 * @file relu6_example.cpp
 * @brief Relu6 算子调用示例
 *
 * 本示例展示如何使用 aclnnRelu6 接口执行 Relu6 激活函数计算。
 * Relu6 计算公式：y = min(max(x, 0), 6)
 *
 * 编译方式：
 *   g++ -o relu6_example relu6_example.cpp \
 *       -I${DDK_PATH}/include \
 *       -I../op_api \
 *       -L${DDK_PATH}/lib64 \
 *       -lascendcl -laclnn_op \
 *       -Wl,-rpath=${DDK_PATH}/lib64
 *
 * 运行方式（需要 NPU 环境）：
 *   ./relu6_example
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "acl/acl.h"
#include "aclnn_relu6.h"

// 打印分割线
#define PRINT_SEPARATOR() std::cout << "========================================" << std::endl

// 安全宏：检查 ACL 状态
#define ACL_CHECK(call)                                                   \
    do {                                                                  \
        aclError ret = (call);                                            \
        if (ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ERROR] " << #call << " failed, ret = " << ret  \
                      << ", file = " << __FILE__                          \
                      << ", line = " << __LINE__ << std::endl;            \
            goto cleanup;                                                 \
        }                                                                 \
    } while (0)

// 安全宏：检查 ACLNN 状态
#define ACLNN_CHECK(call)                                                 \
    do {                                                                  \
        aclnnStatus ret = (call);                                         \
        if (ret != OK) {                                       \
            std::cerr << "[ERROR] " << #call << " failed, ret = " << ret  \
                      << ", file = " << __FILE__                          \
                      << ", line = " << __LINE__ << std::endl;            \
            goto cleanup;                                                 \
        }                                                                 \
    } while (0)

/**
 * @brief 在 CPU 上计算 Relu6 参考结果
 * @param input 输入数据
 * @param output 输出数据（参考结果）
 * @param size 元素数量
 */
void relu6_cpu_reference(const float* input, float* output, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        float val = input[i];
        // y = min(max(x, 0), 6)
        if (val < 0.0f) {
            output[i] = 0.0f;
        } else if (val > 6.0f) {
            output[i] = 6.0f;
        } else {
            output[i] = val;
        }
    }
}

/**
 * @brief 打印张量内容（前 N 个元素）
 * @param name 张量名称
 * @param data 数据指针
 * @param size 元素数量
 * @param max_print 最大打印元素数 
 */
template <typename T>
void print_tensor(const char* name, const T* data, size_t size, size_t max_print = 16)
{
    std::cout << name << " [size=" << size << "]: ";
    size_t print_num = (size < max_print) ? size : max_print;
    for (size_t i = 0; i < print_num; ++i) {
        std::cout << data[i] << " ";
    }
    if (size > max_print) {
        std::cout << "...";
    }
    std::cout << std::endl;
}

/**
 * @brief 验证 NPU 输出与 CPU 参考结果是否一致
 * @param npu_output NPU 输出数据
 * @param cpu_output CPU 参考输出数据
 * @param size 元素数量
 * @param tolerance 容差阈值
 * @return 是否通过
 */
bool verify_results(const float* npu_output, const float* cpu_output, size_t size, float tolerance = 1e-2)
{
    bool pass = true;
    for (size_t i = 0; i < size; ++i) {
        float diff = std::fabs(npu_output[i] - cpu_output[i]);
        if (diff > tolerance) {
            std::cerr << "[ERROR] Mismatch at index " << i
                      << ": NPU=" << npu_output[i]
                      << ", CPU=" << cpu_output[i]
                      << ", diff=" << diff << std::endl;
            pass = false;
            // 只打印前几个错误，避免输出过长
            int error_count = 0;
            if (++error_count > 5) {
                std::cerr << "... (more errors omitted)" << std::endl;
                break;
            }
        }
    }
    return pass;
}

/**
 * @brief 运行 Relu6 算子示例
 * @return 是否成功
 */
bool run_relu6_example()
{
    PRINT_SEPARATOR();
    std::cout << "Relu6 算子调用示例" << std::endl;
    PRINT_SEPARATOR();

    // ========================================================================
    // 1. 初始化 ACL 环境
    // ========================================================================
    std::cout << "\n[Step 1] 初始化 ACL 环境..." << std::endl;

    ACL_CHECK(aclInit(nullptr));

    int32_t deviceId = 0;
    ACL_CHECK(aclrtSetDevice(deviceId));
    std::cout << "  - 设置设备 ID: " << deviceId << std::endl;

    aclrtContext context = nullptr;
    ACL_CHECK(aclrtCreateContext(&context, deviceId));
    std::cout << "  - 创建 Context 成功" << std::endl;

    // 创建运行流
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    std::cout << "  - 创建 Stream 成功" << std::endl;

    // ========================================================================
    // 2. 准备输入数据
    // ========================================================================
    std::cout << "\n[Step 2] 准备输入数据..." << std::endl;

    // 定义输入 shape: [2, 4]，共 8 个元素
    // 包含典型 Relu6 测试值：负数、0、正数、大于 6 的数
    std::vector<float> h_input = {-2.0f, 0.0f, 3.0f, 7.0f,
                                   1.5f, -0.5f, 6.0f, 10.0f};
    size_t elementCount = h_input.size();
    size_t tensorSize = elementCount * sizeof(float);

    // 计算 CPU 参考结果
    std::vector<float> h_cpu_output(elementCount);
    relu6_cpu_reference(h_input.data(), h_cpu_output.data(), elementCount);

    std::cout << "  - 输入 shape: [2, 4], 元素数量: " << elementCount << std::endl;
    print_tensor("  - 输入 (Host)", h_input.data(), elementCount);
    print_tensor("  - CPU 参考输出", h_cpu_output.data(), elementCount);

    // ========================================================================
    // 3. 分配设备内存并拷贝数据
    // ========================================================================
    std::cout << "\n[Step 3] 分配设备内存..." << std::endl;

    void* d_input = nullptr;
    void* d_output = nullptr;

    ACL_CHECK(aclrtMalloc(&d_input, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&d_output, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::cout << "  - 分配输入内存: " << tensorSize << " bytes" << std::endl;
    std::cout << "  - 分配输出内存: " << tensorSize << " bytes" << std::endl;

    // 将输入数据从 Host 拷贝到 Device
    ACL_CHECK(aclrtMemcpy(d_input, tensorSize, h_input.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    std::cout << "  - 输入数据已拷贝到 Device" << std::endl;

    // ========================================================================
    // 4. 创建 aclTensor 描述符
    // ========================================================================
    std::cout << "\n[Step 4] 创建 aclTensor 描述符..." << std::endl;

    int64_t shape[] = {2, 4};
    size_t shapeSize = 2;  // 2 维

    // 创建输入 Tensor 描述符
    int64_t storageShape[] = {static_cast<int64_t>(elementCount)};
    aclTensor* x = aclCreateTensor(
        shape, shapeSize,           // shape: [2, 4]
        ACL_FLOAT,                  // 数据类型: float
        nullptr,                    // strides (nullptr 表示连续)
        0,                          // storage offset
        ACL_FORMAT_ND,              // 格式: ND
        storageShape, 1,            // storage shape: [8]
        d_input                     // 设备内存地址
    );
    if (x == nullptr) {
        std::cerr << "[ERROR] 创建输入 Tensor 描述符失败" << std::endl;
        goto cleanup;
    }
    std::cout << "  - 输入 Tensor 描述符创建成功" << std::endl;

    // 创建输出 Tensor 描述符
    aclTensor* y = aclCreateTensor(
        shape, shapeSize,           // shape: [2, 4]
        ACL_FLOAT,                  // 数据类型: float（与输入一致）
        nullptr,                    // strides
        0,                          // storage offset
        ACL_FORMAT_ND,              // 格式: ND
        storageShape, 1,            // storage shape: [8]
        d_output                    // 设备内存地址
    );
    if (y == nullptr) {
        std::cerr << "[ERROR] 创建输出 Tensor 描述符失败" << std::endl;
        goto cleanup;
    }
    std::cout << "  - 输出 Tensor 描述符创建成功" << std::endl;

    // ========================================================================
    // 5. 第一段：获取 workspace 大小
    // ========================================================================
    std::cout << "\n[Step 5] 调用 aclnnRelu6GetWorkspaceSize..." << std::endl;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ACLNN_CHECK(aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor));
    std::cout << "  - workspaceSize: " << workspaceSize << " bytes" << std::endl;

    // 分配 workspace 内存
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        std::cout << "  - workspace 内存已分配" << std::endl;
    } else {
        std::cout << "  - workspaceSize 为 0，无需分配" << std::endl;
    }

    // ========================================================================
    // 6. 第二段：执行 Relu6 计算
    // ========================================================================
    std::cout << "\n[Step 6] 调用 aclnnRelu6 执行计算..." << std::endl;

    ACLNN_CHECK(aclnnRelu6(workspace, workspaceSize, executor, stream));
    std::cout << "  - aclnnRelu6 调用成功" << std::endl;

    // 同步流，等待计算完成
    ACL_CHECK(aclrtSynchronizeStream(stream));
    std::cout << "  - 流同步完成，计算已执行" << std::endl;

    // ========================================================================
    // 7. 拷贝结果回 Host
    // ========================================================================
    std::cout << "\n[Step 7] 拷贝结果回 Host..." << std::endl;

    std::vector<float> h_npu_output(elementCount);
    ACL_CHECK(aclrtMemcpy(h_npu_output.data(), tensorSize, d_output, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    print_tensor("  - NPU 输出", h_npu_output.data(), elementCount);

    // ========================================================================
    // 8. 验证结果
    // ========================================================================
    std::cout << "\n[Step 8] 验证结果..." << std::endl;

    bool result_pass = verify_results(h_npu_output.data(), h_cpu_output.data(), elementCount);
    if (result_pass) {
        std::cout << "  - 结果验证通过！NPU 输出与 CPU 参考结果一致" << std::endl;
    } else {
        std::cerr << "  - 结果验证失败！" << std::endl;
    }

    // ========================================================================
    // 9. 释放资源
    // ========================================================================
cleanup:
    std::cout << "\n[Step 9] 释放资源..." << std::endl;

    // 释放 Tensor 描述符（若已创建）
    if (x != nullptr) {
        aclDestroyTensor(x);
    }
    if (y != nullptr) {
        aclDestroyTensor(y);
    }
    if (x != nullptr || y != nullptr) {
        std::cout << "  - Tensor 描述符已释放" << std::endl;
    }

    // 释放 workspace（若已分配）
    if (workspace != nullptr) {
        aclrtFree(workspace);
        std::cout << "  - workspace 已释放" << std::endl;
    }

    // 释放设备内存（若已分配）
    if (d_input != nullptr) {
        aclrtFree(d_input);
    }
    if (d_output != nullptr) {
        aclrtFree(d_output);
    }
    if (d_input != nullptr || d_output != nullptr) {
        std::cout << "  - 设备内存已释放" << std::endl;
    }

    // 销毁流（若已创建）
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
        std::cout << "  - Stream 已销毁" << std::endl;
    }

    // 销毁 Context（若已创建）
    if (context != nullptr) {
        aclrtDestroyContext(context);
        std::cout << "  - Context 已销毁" << std::endl;
    }

    // 释放设备（若已设置）
    aclrtResetDevice(deviceId);
    std::cout << "  - 设备已重置" << std::endl;

    // 反初始化 ACL
    aclFinalize();
    std::cout << "  - ACL 已反初始化" << std::endl;

    PRINT_SEPARATOR();
    if (result_pass) {
        std::cout << "Relu6 算子示例执行成功！" << std::endl;
    } else {
        std::cerr << "Relu6 算子示例执行失败！" << std::endl;
    }
    PRINT_SEPARATOR();

    return result_pass;
}

int main()
{
    bool success = run_relu6_example();
    return success ? 0 : 1;
}
