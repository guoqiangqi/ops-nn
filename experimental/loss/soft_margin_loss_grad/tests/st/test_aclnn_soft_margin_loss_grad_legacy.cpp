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
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file test_aclnn_soft_margin_loss_grad_legacy.cpp
 * @brief SoftMarginLossGrad 算子 ST 测试代码 (CANN 8.5.0 Legacy API)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include "acl/acl.h"
#include "aclnn_soft_margin_loss_grad_legacy.h"

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

template<typename T>
void ComputeGolden(const T* grad_output, const T* predict, const T* target,
                   T* grad_input, size_t size, int64_t reduction) {
    T scale = static_cast<T>(1.0);
    if (reduction == 1) {  // mean
        scale = static_cast<T>(1.0) / static_cast<T>(size);
    }

    for (size_t i = 0; i < size; ++i) {
        T tp = target[i] * predict[i];
        T exp_tp = std::exp(tp);
        T denom = static_cast<T>(1.0) + exp_tp;
        grad_input[i] = grad_output[0] * scale * (-target[i]) / denom;
    }
}

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                   double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, static_cast<double>(golden[i]),
                         static_cast<double>(actual[i]), diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致", size);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配", mismatch);
        return false;
    }
}

bool TestNPUExecution() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("NPU 执行测试 (Legacy API)");
    LOG_PRINT("========================================");

    // 初始化ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit 失败: %d", ret);
        return false;
    }

    // 设置设备
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice 失败: %d", ret);
        aclFinalize();
        return false;
    }

    // 创建stream
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream 失败: %d", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }

    // 测试数据
    std::vector<int64_t> shape = {4};
    int64_t size = GetShapeSize(shape);
    int64_t reduction = 1;  // mean

    float grad_output_host[] = {1.0f};
    float predict_host[] = {0.5f, -0.5f, 1.0f, -1.0f};
    float target_host[] = {1.0f, 1.0f, -1.0f, -1.0f};
    float grad_input_host[4] = {0};
    float golden[4] = {0};

    // 计算golden
    ComputeGolden(grad_output_host, predict_host, target_host, golden, size, reduction);

    // 分配设备内存
    void *grad_output_dev, *predict_dev, *target_dev, *grad_input_dev;
    aclrtMalloc(&grad_output_dev, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&predict_dev, size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&target_dev, size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&grad_input_dev, size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);

    // 拷贝数据到设备
    aclrtMemcpy(grad_output_dev, sizeof(float), grad_output_host, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(predict_dev, size * sizeof(float), predict_host, size * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(target_dev, size * sizeof(float), target_host, size * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    // 创建tensor描述符
    std::vector<int64_t> scalar_shape = {1};
    aclTensorDesc* grad_output_desc = aclCreateTensorDesc(ACL_FLOAT, scalar_shape.size(), scalar_shape.data(), ACL_FORMAT_ND);
    aclTensorDesc* predict_desc = aclCreateTensorDesc(ACL_FLOAT, shape.size(), shape.data(), ACL_FORMAT_ND);
    aclTensorDesc* target_desc = aclCreateTensorDesc(ACL_FLOAT, shape.size(), shape.data(), ACL_FORMAT_ND);
    aclTensorDesc* grad_input_desc = aclCreateTensorDesc(ACL_FLOAT, shape.size(), shape.data(), ACL_FORMAT_ND);

    // 创建data buffer
    aclDataBuffer* grad_output_buf = aclCreateDataBuffer(grad_output_dev, sizeof(float));
    aclDataBuffer* predict_buf = aclCreateDataBuffer(predict_dev, size * sizeof(float));
    aclDataBuffer* target_buf = aclCreateDataBuffer(target_dev, size * sizeof(float));
    aclDataBuffer* grad_input_buf = aclCreateDataBuffer(grad_input_dev, size * sizeof(float));

    // 获取workspace大小
    uint64_t workspaceSize = 0;
    ret = aclnnSoftMarginLossGradGetWorkspaceSizeLegacy(
        grad_output_desc, grad_output_buf,
        predict_desc, predict_buf,
        target_desc, target_buf,
        reduction,
        grad_input_desc, grad_input_buf,
        &workspaceSize);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftMarginLossGradGetWorkspaceSizeLegacy 失败: %d", ret);
        goto cleanup;
    }

    // 执行算子
    ret = aclnnSoftMarginLossGradLegacy(
        nullptr, workspaceSize,
        grad_output_desc, grad_output_buf,
        predict_desc, predict_buf,
        target_desc, target_buf,
        reduction,
        grad_input_desc, grad_input_buf,
        stream);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftMarginLossGradLegacy 失败: %d", ret);
        goto cleanup;
    }

    // 同步stream
    aclrtSynchronizeStream(stream);

    // 拷贝结果回主机
    aclrtMemcpy(grad_input_host, size * sizeof(float), grad_input_dev, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // 比较结果
    {
        LOG_PRINT("\n测试: NPU执行结果");
        bool pass = CompareResults(golden, grad_input_host, size);
        if (!pass) {
            ret = ACL_ERROR_FAILURE;
        }
    }

cleanup:
    // 清理资源
    aclDestroyDataBuffer(grad_output_buf);
    aclDestroyDataBuffer(predict_buf);
    aclDestroyDataBuffer(target_buf);
    aclDestroyDataBuffer(grad_input_buf);

    aclDestroyTensorDesc(grad_output_desc);
    aclDestroyTensorDesc(predict_desc);
    aclDestroyTensorDesc(target_desc);
    aclDestroyTensorDesc(grad_input_desc);

    aclrtFree(grad_output_dev);
    aclrtFree(predict_dev);
    aclrtFree(target_dev);
    aclrtFree(grad_input_dev);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return (ret == ACL_SUCCESS);
}

int main() {
    LOG_PRINT("SoftMarginLossGrad 算子 ST 测试 (CANN 8.5.0 Legacy API)");

    bool pass = TestNPUExecution();

    LOG_PRINT("\n========================================");
    if (pass) {
        LOG_PRINT("测试结果: PASS");
        return 0;
    } else {
        LOG_PRINT("测试结果: FAIL");
        return 1;
    }
}
