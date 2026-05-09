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

// Minimal two-phase ACLNN call demo for aclnnFusedMulApplyKerasMomentum.
//
// 场景：shape=[16] / fp32 / use_nesterov=false。一步 fused Keras-momentum 后
// 与 CPU golden 比较（subtractive form：
//   g         = x1 * x2
//   accum_new = mu * accum - lr * g
//   var_new   = var + accum_new
// ）。
//
// NOTE: aclnn 自动生成的接口依然会要求 var_out / accum_out 两个占位 tensor；
// 为观察 in-place 更新，每个占位 tensor 直接复用同一块 device buffer。

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_fused_mul_apply_keras_momentum.h"

namespace {

#define CHECK_ACL(expr)                                                       \
    do {                                                                      \
        aclError __err = (expr);                                              \
        if (__err != ACL_SUCCESS) {                                           \
            std::fprintf(stderr, "ACL error %d at %s:%d: %s\n", __err,        \
                         __FILE__, __LINE__, #expr);                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

#define CHECK_ACLNN(expr)                                                     \
    do {                                                                      \
        aclnnStatus __s = (expr);                                             \
        if (__s != ACL_SUCCESS) {                                             \
            std::fprintf(stderr, "ACLNN error %d at %s:%d: %s\n", __s,        \
                         __FILE__, __LINE__, #expr);                          \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

void* DevAlloc(size_t bytes) {
    void* p = nullptr;
    CHECK_ACL(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    return p;
}

aclTensor* MakeTensor(void* ptr, const std::vector<int64_t>& shape,
                      aclDataType dt) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(
        shape.empty() ? nullptr : shape.data(), shape.size(), dt,
        strides.empty() ? nullptr : strides.data(), 0, ACL_FORMAT_ND,
        shape.empty() ? nullptr : shape.data(), shape.size(), ptr);
}

struct Golden {
    std::vector<float> var, accum;
};

Golden ComputeGolden(std::vector<float> var, std::vector<float> accum,
                     const std::vector<float>& x1,
                     float lr, float momentum, float x2,
                     bool useNesterov)
{
    size_t n = var.size();
    for (size_t i = 0; i < n; ++i) {
        float g  = x1[i] * x2;
        float an = momentum * accum[i] - lr * g;
        if (useNesterov) {
            var[i] = var[i] + (momentum * an - lr * g);
        } else {
            var[i] = var[i] + an;
        }
        accum[i] = an;
    }
    return {std::move(var), std::move(accum)};
}

bool Compare(const std::vector<float>& actual,
             const std::vector<float>& expect,
             const char* name)
{
    constexpr float kRtol = 1e-4f;
    constexpr float kAtol = 1e-5f;
    int passed = 0;
    float maxAbs = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        float diff = std::fabs(actual[i] - expect[i]);
        float thr  = kAtol + kRtol * std::fabs(expect[i]);
        if (diff > maxAbs) maxAbs = diff;
        if (diff <= thr) ++passed;
    }
    std::printf("Result (%s): %d/%zu passed, max_abs_err=%.6e\n",
                name, passed, actual.size(), maxAbs);
    return passed == static_cast<int>(actual.size());
}

}  // namespace

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    const int64_t N = 16;
    std::vector<int64_t> shape = {N};

    std::vector<float> var(N), accum(N), x1(N);
    for (int64_t i = 0; i < N; ++i) {
        var[i]   = 0.10f * (i + 1);
        accum[i] = 0.05f * (i + 1);
        x1[i]    = 0.02f * ((i % 5) - 2);
    }
    float lr = 1e-2f, momentum = 0.9f, x2 = 0.99f;
    bool useNesterov = false;

    auto golden = ComputeGolden(var, accum, x1, lr, momentum, x2, useNesterov);

    size_t main_bytes = N * sizeof(float);
    size_t scal_bytes = sizeof(float);
    void* d_var   = DevAlloc(main_bytes);
    void* d_accum = DevAlloc(main_bytes);
    void* d_x1    = DevAlloc(main_bytes);
    void* d_lr    = DevAlloc(scal_bytes);
    void* d_momc  = DevAlloc(scal_bytes);
    void* d_x2    = DevAlloc(scal_bytes);

    CHECK_ACL(aclrtMemcpy(d_var,   main_bytes, var.data(),   main_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_accum, main_bytes, accum.data(), main_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_x1,    main_bytes, x1.data(),    main_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_lr,    scal_bytes, &lr,          scal_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_momc,  scal_bytes, &momentum,    scal_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(d_x2,    scal_bytes, &x2,          scal_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> scalar_shape;  // 0-D
    aclTensor* t_var   = MakeTensor(d_var,   shape,        ACL_FLOAT);
    aclTensor* t_accum = MakeTensor(d_accum, shape,        ACL_FLOAT);
    aclTensor* t_lr    = MakeTensor(d_lr,    scalar_shape, ACL_FLOAT);
    aclTensor* t_x1    = MakeTensor(d_x1,    shape,        ACL_FLOAT);
    aclTensor* t_momc  = MakeTensor(d_momc,  scalar_shape, ACL_FLOAT);
    aclTensor* t_x2    = MakeTensor(d_x2,    scalar_shape, ACL_FLOAT);
    aclTensor* t_var_o   = MakeTensor(d_var,   shape, ACL_FLOAT);
    aclTensor* t_accum_o = MakeTensor(d_accum, shape, ACL_FLOAT);

    bool useLocking = false;

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnFusedMulApplyKerasMomentumGetWorkspaceSize(
        t_var, t_accum, t_lr, t_x1, t_momc, t_x2,
        useLocking, useNesterov,
        t_var_o, t_accum_o, &ws_size, &executor));

    void* ws_ptr = nullptr;
    if (ws_size > 0) ws_ptr = DevAlloc(ws_size);

    CHECK_ACLNN(aclnnFusedMulApplyKerasMomentum(ws_ptr, ws_size, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<float> out_var(N), out_accum(N);
    CHECK_ACL(aclrtMemcpy(out_var.data(),   main_bytes, d_var,   main_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(out_accum.data(), main_bytes, d_accum, main_bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    ok &= Compare(out_var,   golden.var,   "var");
    ok &= Compare(out_accum, golden.accum, "accum");
    std::printf("%s\n", ok ? "ALL PASS" : "FAIL");

    for (aclTensor* t : {t_var, t_accum, t_lr, t_x1, t_momc, t_x2,
                          t_var_o, t_accum_o}) {
        if (t) aclDestroyTensor(t);
    }
    if (ws_ptr) aclrtFree(ws_ptr);
    for (void* p : {d_var, d_accum, d_x1, d_lr, d_momc, d_x2}) {
        aclrtFree(p);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
