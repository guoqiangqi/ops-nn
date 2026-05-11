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
 * @file test_aclnn_in_training_reduce_grad.cpp
 * @brief InTrainingReduceGrad 算子 aclnn 两段式调用示例
 *
 * 算子语义（per CANN reg_op.h + dynamic TBE）：
 *   inputs : dy(NCHW), x(NCHW), variance(NC11), mean(NC11),
 *            res_gamma(NC11), res_beta(NC11), gamma(NC11)
 *   output : pd_x（NCHW，shape/dtype 与 dy 同步）
 *   EPSLON = 1e-6（hardcoded）
 *
 * 计算（per (n,c) 标量 + (h,w) 逐元素）：
 *   data_sqrt   = sqrt(variance + 1e-6)
 *   multiplier  = (-res_gamma / HW) / data_sqrt
 *   addend      = (mean / data_sqrt) * (res_gamma / HW) + (-res_beta / HW)
 *   mul_scale   = gamma / data_sqrt
 *   pd_x        = (dy + multiplier * x + addend) * mul_scale
 *
 * 运行前置条件：
 *   1. bash build.sh --pkg --ops=in_training_reduce_grad --experimental --soc=ascend950 -j16
 *   2. bash build_out/cann-ops-nn-custom_linux-aarch64.run --install-path=opp --quiet
 *   3. source opp/vendors/custom_nn/bin/set_env.bash
 *   4. 编译 aclnn 测试：参考 references/aclnn-cpp-testing.md
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_in_training_reduce_grad.h"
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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) size *= d;
    return size;
}

// CPU Golden（fp32，per (n,c) 标量 + (h,w) 逐元素）
void ComputeInTrainingReduceGradGolden(
    const std::vector<float>& dy,
    const std::vector<float>& x,
    const std::vector<float>& variance,
    const std::vector<float>& mean,
    const std::vector<float>& res_gamma,
    const std::vector<float>& res_beta,
    const std::vector<float>& gamma,
    int64_t N, int64_t C, int64_t H, int64_t W,
    std::vector<float>& pd_x)
{
    const int64_t HW = H * W;
    const int64_t totalRows = N * C;
    pd_x.resize(totalRows * HW);
    const float invHW = 1.0f / static_cast<float>(HW);
    constexpr float EPSLON = 1e-6f;

    for (int64_t row = 0; row < totalRows; ++row) {
        const float varVal  = variance[row];
        const float meanVal = mean[row];
        const float rgVal   = res_gamma[row];
        const float rbVal   = res_beta[row];
        const float gVal    = gamma[row];

        const float dataSqrt   = std::sqrt(varVal + EPSLON);
        const float scaleInv   = rgVal * invHW;
        const float multiplier = -scaleInv / dataSqrt;
        const float addendDiv  = meanVal / dataSqrt;
        const float addend     = addendDiv * scaleInv + (-(rbVal * invHW));
        const float mulScale   = gVal / dataSqrt;

        for (int64_t k = 0; k < HW; ++k) {
            const int64_t idx = row * HW + k;
            const float coef = (dy[idx] + multiplier * x[idx] + addend) * mulScale;
            pd_x[idx] = coef;
        }
    }
}

#ifndef USE_MOCK_ACLNN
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

int CreateAclTensorFp32(const std::vector<float>& hostData,
                        const std::vector<int64_t>& shape,
                        void** deviceAddr,
                        aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}
#endif

int main()
{
    LOG_PRINT("============================================\n");
    LOG_PRINT("InTrainingReduceGrad aclnn 调用示例 (fp32, NCHW)\n");
    LOG_PRINT("============================================\n");

    const int64_t N = 2, C = 4, H = 8, W = 8;
    const int64_t HW = H * W;
    const int64_t totalRows = N * C;
    const int64_t totalElems = totalRows * HW;
    const std::vector<int64_t> dyShape  = {N, C, H, W};
    const std::vector<int64_t> auxShape = {N, C, 1, 1};

    LOG_PRINT("dy/x/pd_x shape = (%ld,%ld,%ld,%ld)  aux shape = (%ld,%ld,1,1)\n",
              static_cast<long>(N), static_cast<long>(C),
              static_cast<long>(H), static_cast<long>(W),
              static_cast<long>(N), static_cast<long>(C));

    std::vector<float> dy(totalElems), xv(totalElems);
    std::vector<float> variance(totalRows), mean(totalRows);
    std::vector<float> res_gamma(totalRows), res_beta(totalRows), gamma(totalRows);

    for (int64_t i = 0; i < totalElems; ++i) {
        dy[i] = static_cast<float>(0.05 * std::sin(0.1 * i));
        xv[i] = static_cast<float>(0.5 + 0.01 * std::cos(0.07 * i));
    }
    for (int64_t r = 0; r < totalRows; ++r) {
        variance[r]  = 0.1f + 0.01f * static_cast<float>(r % 8);
        mean[r]      = 0.2f + 0.005f * static_cast<float>(r);
        res_gamma[r] = 0.3f - 0.002f * static_cast<float>(r);
        res_beta[r]  = 0.05f + 0.001f * static_cast<float>(r);
        gamma[r]     = 1.0f - 0.01f * static_cast<float>(r % 4);
    }

    std::vector<float> pdxGolden;
    ComputeInTrainingReduceGradGolden(dy, xv, variance, mean,
                                       res_gamma, res_beta, gamma,
                                       N, C, H, W, pdxGolden);

#ifdef USE_MOCK_ACLNN
    double sum = 0, sqrSum = 0;
    for (auto v : pdxGolden) { sum += v; sqrSum += static_cast<double>(v) * v; }
    LOG_PRINT("[Mock] CPU Golden mean=%.6e   l2=%.6e  (n=%ld)\n",
              sum / static_cast<double>(totalElems), std::sqrt(sqrSum),
              static_cast<long>(totalElems));
    return 0;
#else
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    aclTensor *dy_t = nullptr, *x_t = nullptr, *var_t = nullptr, *mean_t = nullptr;
    aclTensor *rg_t = nullptr, *rb_t = nullptr, *gamma_t = nullptr, *pdx_t = nullptr;
    void *dy_dev = nullptr, *x_dev = nullptr, *var_dev = nullptr, *mean_dev = nullptr;
    void *rg_dev = nullptr, *rb_dev = nullptr, *gamma_dev = nullptr, *pdx_dev = nullptr;

    ret = CreateAclTensorFp32(dy,        dyShape,  &dy_dev,    &dy_t);    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(xv,        dyShape,  &x_dev,     &x_t);     CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(variance,  auxShape, &var_dev,   &var_t);   CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(mean,      auxShape, &mean_dev,  &mean_t);  CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(res_gamma, auxShape, &rg_dev,    &rg_t);    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(res_beta,  auxShape, &rb_dev,    &rb_t);    CHECK_RET(ret == 0, return ret);
    ret = CreateAclTensorFp32(gamma,     auxShape, &gamma_dev, &gamma_t); CHECK_RET(ret == 0, return ret);

    std::vector<float> pdx_zero(totalElems, 0.0f);
    ret = CreateAclTensorFp32(pdx_zero,  dyShape, &pdx_dev, &pdx_t);  CHECK_RET(ret == 0, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnInTrainingReduceGradGetWorkspaceSize(
        dy_t, x_t, var_t, mean_t, rg_t, rb_t, gamma_t,
        pdx_t, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnInTrainingReduceGradGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnInTrainingReduceGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnInTrainingReduceGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<float> pdx(totalElems);
    aclrtMemcpy(pdx.data(), totalElems * sizeof(float), pdx_dev,
                totalElems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    int mismatch = 0;
    double maxAbs = 0.0, maxRel = 0.0;
    for (int64_t i = 0; i < totalElems; ++i) {
        const double abs_e = std::abs(static_cast<double>(pdx[i]) - pdxGolden[i]);
        const double rel_e = abs_e / (std::abs(pdxGolden[i]) + 1e-7);
        if (abs_e > maxAbs) maxAbs = abs_e;
        if (rel_e > maxRel) maxRel = rel_e;
        if (abs_e > 1e-3 && rel_e > 1e-3) mismatch++;
    }
    LOG_PRINT("[Real] NPU vs CPU Golden  max_abs=%.6e  max_rel=%.6e  mismatch=%d/%ld\n",
              maxAbs, maxRel, mismatch, static_cast<long>(totalElems));

    aclDestroyTensor(dy_t); aclDestroyTensor(x_t); aclDestroyTensor(var_t);
    aclDestroyTensor(mean_t); aclDestroyTensor(rg_t); aclDestroyTensor(rb_t);
    aclDestroyTensor(gamma_t); aclDestroyTensor(pdx_t);
    aclrtFree(dy_dev); aclrtFree(x_dev); aclrtFree(var_dev); aclrtFree(mean_dev);
    aclrtFree(rg_dev); aclrtFree(rb_dev); aclrtFree(gamma_dev); aclrtFree(pdx_dev);
    if (workspaceSize > 0 && workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("InTrainingReduceGrad aclnn 调用示例执行完成。\n");
    return mismatch == 0 ? 0 : 1;
#endif
}
