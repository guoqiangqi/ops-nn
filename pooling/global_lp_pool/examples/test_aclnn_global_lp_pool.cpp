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
 * @file test_aclnn_global_lp_pool.cpp
 * @brief GlobalLpPool aclnn 两段式接口调用示例
 *
 * 算子功能：y = ( Σ|x|^p )^(1/p)  沿空间维度求和，keepdims=True
 * 输入：x (4D NCHW 或 5D NCD0D1D2), p (float, 默认2.0)
 * 输出：y (4D->(N,C,1,1); 5D->(N,C,1,1,1))
 *
 * 两段式调用：
 *   1. aclnnGlobalLpPoolGetWorkspaceSize(x, p, out, &workspaceSize, &executor)
 *   2. aclnnGlobalLpPool(workspace, workspaceSize, executor, stream)
 *
 * 编译（在安装了 CANN 和算子包的环境中）：
 *   g++ -std=c++17 -O2 -g \
 *       -I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/include/acl \
 *       -I${ASCEND_HOME_PATH}/include/aclnn \
 *       -I${ASCEND_HOME_PATH}/opp/vendors/global_lppool_custom/op_api/include \
 *       -o test_aclnn_global_lp_pool test_aclnn_global_lp_pool.cpp \
 *       -L${ASCEND_HOME_PATH}/opp/vendors/global_lppool_custom/op_api/lib \
 *       -L${ASCEND_HOME_PATH}/lib64 \
 *       -lcust_opapi -lnnopbase -lascendcl -lacl_rt \
 *       -lexe_graph -lregister -lgraph -lmetadef -lruntime \
 *       -lssl -lcrypto -lpthread -ldl
 */

#include <cstdio>
#include <cmath>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_global_lp_pool.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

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

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

/**
 * CPU Golden: y[n,c] = ( sum_{h,w} |x[n,c,h,w]|^p )^(1/p)
 */
std::vector<float> ComputeGolden(const std::vector<float>& x, const std::vector<int64_t>& shape, double p)
{
    int64_t N = shape[0], C = shape[1];
    int64_t spatial = 1;
    for (size_t i = 2; i < shape.size(); i++)
        spatial *= shape[i];
    std::vector<float> golden(N * C);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t c = 0; c < C; c++) {
            double sum = 0.0;
            for (int64_t s = 0; s < spatial; s++) {
                double val = x[(n * C + c) * spatial + s];
                sum += std::pow(std::fabs(val), p);
            }
            golden[n * C + c] = static_cast<float>(std::pow(sum, 1.0 / p));
        }
    }
    return golden;
}

int main()
{
    // 1. device/stream 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出
    // Test case 1: FP32, 4D (N=2, C=3, H=4, W=4), p=2.0 (L2 pooling)
    std::vector<int64_t> xShape = {2, 3, 4, 4};
    std::vector<int64_t> yShape = {2, 3, 1, 1};
    double p = 2.0;

    int64_t xSize = GetShapeSize(xShape);
    int64_t ySize = GetShapeSize(yShape);

    std::vector<float> xHostData(xSize);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = 0.5f + static_cast<float>(i % 100) * 0.1f;
    }
    std::vector<float> yHostData(ySize, 0.0f);

    // 创建 x aclTensor
    void* xDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 y aclTensor
    void* yDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 两段式 ACLNN 调用
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 第一段：获取 workspace 大小
    ret = aclnnGlobalLpPoolGetWorkspaceSize(xTensor, p, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGlobalLpPoolGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("workspaceSize: %lu\n", workspaceSize);

    // 根据第一段接口计算出的 workspaceSize 申请 device 内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 第二段：执行算子
    ret = aclnnGlobalLpPool(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGlobalLpPool failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将 Device 侧内存上的结果拷贝至 Host 侧
    std::vector<float> resultData(ySize, 0);
    ret = aclrtMemcpy(resultData.data(), ySize * sizeof(float), yDeviceAddr, ySize * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    // 6. 验证结果（与 CPU Golden 比对）
    auto golden = ComputeGolden(xHostData, xShape, p);

    // 打印结果并比对
    int mismatches = 0;
    for (int64_t i = 0; i < ySize && mismatches < 10; i++) {
        float diff = std::fabs(resultData[i] - golden[i]);
        float relErr = diff / std::fmax(std::fabs(golden[i]), 1e-5f);
        LOG_PRINT("result[%ld]: NPU=%f, Golden=%f", i, resultData[i], golden[i]);
        if (diff > 1e-3f && relErr > 1e-3f) {
            LOG_PRINT("  <-- MISMATCH (diff=%e, rel=%e)\n", diff, relErr);
            mismatches++;
        } else {
            LOG_PRINT("\n");
        }
    }

    // 7. 释放 aclTensor
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);

    // 8. 释放 device 资源
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    // 9. 输出测试结论
    if (mismatches == 0) {
        LOG_PRINT("\n=== PASS: all %ld outputs match golden ===\n", ySize);
        return 0;
    } else {
        LOG_PRINT("\n=== FAIL: %d/%ld mismatches ===\n", mismatches, ySize);
        return 1;
    }
}
