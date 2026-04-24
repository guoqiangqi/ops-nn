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

/*!
 * @file test_aclnn_apply_adagrad_da.cpp
 * @brief ApplyAdagradDA 算子 aclnn 两段式调用示例（Inplace 语义）
 *
 * 接口签名（见 op_api/aclnn_apply_adagrad_da.h）：
 *   aclnnApplyAdagradDAGetWorkspaceSize(
 *       const aclTensor* var,
 *       const aclTensor* gradientAccumulator,
 *       const aclTensor* gradientSquaredAccumulator,
 *       const aclTensor* grad,
 *       double lr, double l1, double l2, int64_t globalStep,
 *       const aclTensor* varOutOut,
 *       const aclTensor* gradientAccumulatorOutOut,
 *       const aclTensor* gradientSquaredAccumulatorOutOut,
 *       uint64_t* workspaceSize, aclOpExecutor** executor);
 *
 * 公式（L1==0 简化分支；本示例演示）：
 *   ga_new  = ga + grad
 *   gsa_new = gsa + grad * grad
 *   denom   = sqrt(gsa_new) + l2 * global_step * lr
 *   var_new = -lr * ga_new / denom
 *
 * 若 l1 > 0，则走软阈值分支：
 *   var_new = lr * sign(ga_new) * max(|ga_new| - l1*T, 0) / denom
 *
 * 编译运行：参见同目录 run.sh（bash run.sh --eager）
 *
 * Real 模式前置条件：
 *   1. 已执行 `bash ../build.sh --soc=ascend950` 构建自定义算子包
 *   2. 已安装 custom_opp_*.run（vendor 名：apply_adagrad_da_custom）
 *   3. 已 source CANN 环境（ASCEND_HOME_PATH 可用）
 *
 * Mock 模式（USE_MOCK_ACLNN）：跳过 NPU 调用，仅演示 CPU Golden 计算与数据打印，
 * 便于在无 NPU 环境下快速验证示例代码逻辑。
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_apply_adagrad_da.h"
#endif

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// -----------------------------------------------------------------------------
// 工具函数
// -----------------------------------------------------------------------------
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) size *= d;
    return size;
}

// CPU Golden（fp32，用于与 NPU 结果比对，或 Mock 模式下直接演示计算）
void ComputeApplyAdagradDAGoldenFP32(
    const std::vector<float>& var_in,
    const std::vector<float>& ga_in,
    const std::vector<float>& gsa_in,
    const std::vector<float>& grad,
    double lr, double l1, double l2, int64_t global_step,
    std::vector<float>& var_out,
    std::vector<float>& ga_out,
    std::vector<float>& gsa_out)
{
    size_t n = var_in.size();
    var_out.resize(n);
    ga_out.resize(n);
    gsa_out.resize(n);
    const double T = static_cast<double>(global_step);
    const double l2Tlr = l2 * T * lr;
    const double l1T = l1 * T;

    for (size_t i = 0; i < n; ++i) {
        double g = grad[i];
        double ga_new = static_cast<double>(ga_in[i]) + g;
        double gsa_new = static_cast<double>(gsa_in[i]) + g * g;
        double denom = l2Tlr + std::sqrt(gsa_new);

        double var_new = 0.0;
        if (l1 > 0.0) {
            double sgn = (ga_new > 0.0) ? 1.0 : ((ga_new < 0.0) ? -1.0 : 0.0);
            double abs_shr = std::fabs(ga_new) - l1T;
            if (abs_shr < 0.0) abs_shr = 0.0;
            var_new = lr * sgn * abs_shr / denom;
        } else {
            var_new = -lr * ga_new / denom;
        }

        ga_out[i] = static_cast<float>(ga_new);
        gsa_out[i] = static_cast<float>(gsa_new);
        var_out[i] = static_cast<float>(var_new);
    }
}

#ifndef USE_MOCK_ACLNN
// -----------------------------------------------------------------------------
// Real 模式：ACL 初始化
// -----------------------------------------------------------------------------
int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// 通用 aclTensor 创建（fp32 示例）
int CreateAclTensor(const std::vector<float>& hostData,
                    const std::vector<int64_t>& shape,
                    void** deviceAddr,
                    aclDataType dataType,
                    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // strides（rank=0 时 strides 为空）
    std::vector<int64_t> strides;
    if (!shape.empty()) {
        strides.assign(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = shape[i + 1] * strides[i + 1];
        }
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.empty() ? nullptr : strides.data(),
                              0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}
#endif  // !USE_MOCK_ACLNN

// -----------------------------------------------------------------------------
// 主函数
// -----------------------------------------------------------------------------
int main()
{
    LOG_PRINT("=================================================\n");
    LOG_PRINT("ApplyAdagradDA aclnn 调用示例 (Inplace, fp32)\n");
    LOG_PRINT("=================================================\n");

    // ------------------ 1. 构造输入数据（fp32） ------------------
    std::vector<int64_t> shape = {16};  // 小 shape 便于打印
    int64_t n = GetShapeSize(shape);

    std::vector<float> var_host(n), ga_host(n), gsa_host(n), grad_host(n);
    for (int64_t i = 0; i < n; ++i) {
        var_host[i]  = static_cast<float>(1.0 + 0.1 * i);       // 1.0 ~ 2.5
        ga_host[i]   = static_cast<float>(0.05 * i);            // 0.0 ~ 0.75
        gsa_host[i]  = static_cast<float>(0.02 + 0.01 * i);     // 0.02 ~ 0.17
        grad_host[i] = static_cast<float>(0.5 - 0.05 * (i % 8));
    }
    const double  lr          = 0.01;
    const double  l1          = 0.0;   // 本示例演示 L1==0 简化分支
    const double  l2          = 0.001;
    const int64_t global_step = 1;

    LOG_PRINT("输入 shape = [%ld]，dtype = fp32\n", static_cast<long>(shape[0]));
    LOG_PRINT("scalar 参数：lr=%.4f l1=%.4f l2=%.4f global_step=%ld\n\n",
              lr, l1, l2, static_cast<long>(global_step));

    // ------------------ 2. 计算 CPU Golden（用于对比 / Mock 展示） ------------------
    std::vector<float> var_gold, ga_gold, gsa_gold;
    ComputeApplyAdagradDAGoldenFP32(var_host, ga_host, gsa_host, grad_host,
                                    lr, l1, l2, global_step,
                                    var_gold, ga_gold, gsa_gold);

#ifdef USE_MOCK_ACLNN
    // --- Mock 模式：直接打印 CPU Golden，验证示例代码逻辑 ---
    LOG_PRINT("[Mock 模式] 未调用 NPU，直接展示 CPU Golden 结果：\n");
    for (int64_t i = 0; i < n; ++i) {
        LOG_PRINT("  i=%ld  var=%.6f -> %.6f   ga=%.6f -> %.6f   gsa=%.6f -> %.6f\n",
                  static_cast<long>(i),
                  var_host[i], var_gold[i],
                  ga_host[i],  ga_gold[i],
                  gsa_host[i], gsa_gold[i]);
    }
    LOG_PRINT("\n[Mock 模式] 示例流程演示完成。\n");
    return 0;
#else
    // ------------------ 3. ACL 初始化 ------------------
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        // Init 失败时各句柄/资源可能已部分初始化，由 Init 内自身返回前的局部保证；此处直接返回。
        return ret;
    }

    // ------------------ 4. 构造 aclTensor（4 tensor 输入 + 3 tensor 输出占位） ------------------
    aclTensor *var_t = nullptr, *ga_t = nullptr, *gsa_t = nullptr, *grad_t = nullptr;
    aclTensor *var_out_t = nullptr, *ga_out_t = nullptr, *gsa_out_t = nullptr;
    void *var_dev = nullptr, *ga_dev = nullptr, *gsa_dev = nullptr, *grad_dev = nullptr;
    void *var_out_dev = nullptr, *ga_out_dev = nullptr, *gsa_out_dev = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    int mismatch = 0;
    int final_ret = 0;

    // RAII cleanup：确保任何出错路径都释放已申请的资源（修复 ISSUE-001）
    auto cleanup = [&]() {
        if (var_t)     aclDestroyTensor(var_t);
        if (ga_t)      aclDestroyTensor(ga_t);
        if (gsa_t)     aclDestroyTensor(gsa_t);
        if (grad_t)    aclDestroyTensor(grad_t);
        if (var_out_t) aclDestroyTensor(var_out_t);
        if (ga_out_t)  aclDestroyTensor(ga_out_t);
        if (gsa_out_t) aclDestroyTensor(gsa_out_t);
        if (var_dev)     aclrtFree(var_dev);
        if (ga_dev)      aclrtFree(ga_dev);
        if (gsa_dev)     aclrtFree(gsa_dev);
        if (grad_dev)    aclrtFree(grad_dev);
        if (var_out_dev) aclrtFree(var_out_dev);
        if (ga_out_dev)  aclrtFree(ga_out_dev);
        if (gsa_out_dev) aclrtFree(gsa_out_dev);
        if (workspaceAddr != nullptr) aclrtFree(workspaceAddr);
        if (stream) aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
    };

    ret = CreateAclTensor(var_host, shape, &var_dev, ACL_FLOAT, &var_t);
    if (ret != 0) { cleanup(); return ret; }
    ret = CreateAclTensor(ga_host, shape, &ga_dev, ACL_FLOAT, &ga_t);
    if (ret != 0) { cleanup(); return ret; }
    ret = CreateAclTensor(gsa_host, shape, &gsa_dev, ACL_FLOAT, &gsa_t);
    if (ret != 0) { cleanup(); return ret; }
    ret = CreateAclTensor(grad_host, shape, &grad_dev, ACL_FLOAT, &grad_t);
    if (ret != 0) { cleanup(); return ret; }

    // 3 个输出 tensor（用 zero 初始化）
    std::vector<float> out_zero(n, 0.0f);
    ret = CreateAclTensor(out_zero, shape, &var_out_dev, ACL_FLOAT, &var_out_t);
    if (ret != 0) { cleanup(); return ret; }
    ret = CreateAclTensor(out_zero, shape, &ga_out_dev,  ACL_FLOAT, &ga_out_t);
    if (ret != 0) { cleanup(); return ret; }
    ret = CreateAclTensor(out_zero, shape, &gsa_out_dev, ACL_FLOAT, &gsa_out_t);
    if (ret != 0) { cleanup(); return ret; }

    // ------------------ 5. 调用 aclnnApplyAdagradDA 第一段接口 ------------------
    aclOpExecutor* executor = nullptr;
    ret = aclnnApplyAdagradDAGetWorkspaceSize(
        var_t, ga_t, gsa_t, grad_t,
        lr, l1, l2, global_step,
        var_out_t, ga_out_t, gsa_out_t,
        &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnApplyAdagradDAGetWorkspaceSize failed. ERROR: %d\n", ret);
        cleanup();
        return ret;
    }

    // ------------------ 6. 根据 workspaceSize 申请 device 内存 ------------------
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            workspaceAddr = nullptr;
            cleanup();
            return ret;
        }
    }

    // ------------------ 7. 调用 aclnnApplyAdagradDA 第二段接口（执行 Kernel） ------------------
    ret = aclnnApplyAdagradDA(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnApplyAdagradDA failed. ERROR: %d\n", ret);
        cleanup();
        return ret;
    }

    // ------------------ 8. Stream 同步 ------------------
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        cleanup();
        return ret;
    }

    // ------------------ 9. 将输出拷回 Host ------------------
    std::vector<float> var_out(n), ga_out(n), gsa_out(n);
    aclrtMemcpy(var_out.data(), n * sizeof(float), var_out_dev, n * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(ga_out.data(),  n * sizeof(float), ga_out_dev,  n * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gsa_out.data(), n * sizeof(float), gsa_out_dev, n * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // ------------------ 10. 打印结果并与 CPU Golden 比对 ------------------
    LOG_PRINT("[Real 模式] inplace 更新后的 var / ga / gsa（NPU 结果，与 CPU Golden 对照）：\n");
    for (int64_t i = 0; i < n; ++i) {
        double dv = std::abs(var_out[i] - var_gold[i]);
        double dg = std::abs(ga_out[i]  - ga_gold[i]);
        double ds = std::abs(gsa_out[i] - gsa_gold[i]);
        if (dv > 1e-3 || dg > 1e-3 || ds > 1e-3) mismatch++;
        LOG_PRINT("  i=%ld  var=%.6f (gold %.6f)  ga=%.6f (gold %.6f)  gsa=%.6f (gold %.6f)\n",
                  static_cast<long>(i),
                  var_out[i], var_gold[i],
                  ga_out[i],  ga_gold[i],
                  gsa_out[i], gsa_gold[i]);
    }
    LOG_PRINT("\n不一致元素数 (|delta| > 1e-3): %d / %ld\n",
              mismatch, static_cast<long>(n));

    // ------------------ 11. 资源释放（通过 cleanup 统一释放） ------------------
    final_ret = (mismatch == 0) ? 0 : 1;
    cleanup();

    LOG_PRINT("\nApplyAdagradDA aclnn 调用示例执行完成。\n");
    return final_ret;
#endif  // USE_MOCK_ACLNN
}
