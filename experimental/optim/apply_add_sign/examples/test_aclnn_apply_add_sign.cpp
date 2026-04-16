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
 * @file test_aclnn_apply_add_sign.cpp
 * @brief ACLNN calling example for ApplyAddSign custom operator.
 *
 * This example demonstrates how to call the ApplyAddSign operator through the
 * two-phase ACLNN interface (aclnnApplyAddSignGetWorkspaceSize + aclnnApplyAddSign).
 *
 * The L2 API uses aclScalar* for scalar parameters (lr, signDecay, alpha, beta).
 * var and m are inplace -- they are updated in-place on device memory.
 *
 * Prerequisites:
 *   - Operator package installed to CANN OPP vendors directory
 *   - LD_LIBRARY_PATH includes the custom op_api lib path
 *
 * Compile and run:
 *   bash run.sh
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_apply_add_sign.h"

// ---------------------------------------------------------------------------
// Macro helpers
// ---------------------------------------------------------------------------
#define CHECK_ACL(expr)                                                       \
    do {                                                                      \
        auto _ret = (expr);                                                   \
        if (_ret != 0) {                                                      \
            printf("[ERROR] %s failed with code %d at %s:%d\n",               \
                   #expr, static_cast<int>(_ret), __FILE__, __LINE__);        \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define CHECK_PTR(ptr)                                                        \
    do {                                                                      \
        if ((ptr) == nullptr) {                                               \
            printf("[ERROR] %s is nullptr at %s:%d\n",                        \
                   #ptr, __FILE__, __LINE__);                                 \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Helper: create an aclTensor backed by device memory
// ---------------------------------------------------------------------------
static aclTensor *CreateDeviceTensor(const int64_t *shape, int64_t ndim,
                                     aclDataType dtype,
                                     const void *hostData, size_t dataBytes,
                                     void **devAddr)
{
    // Compute strides (row-major contiguous)
    std::vector<int64_t> strides(ndim);
    if (ndim > 0) {
        strides[ndim - 1] = 1;
        for (int64_t i = ndim - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }

    // Allocate device memory
    aclError ret = aclrtMalloc(devAddr, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclrtMalloc failed: %d\n", static_cast<int>(ret));
        return nullptr;
    }

    // Copy host data to device
    ret = aclrtMemcpy(*devAddr, dataBytes, hostData, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        printf("[ERROR] aclrtMemcpy H2D failed: %d\n", static_cast<int>(ret));
        return nullptr;
    }

    // Create aclTensor descriptor
    aclTensor *tensor = aclCreateTensor(shape, static_cast<uint64_t>(ndim), dtype,
                                        strides.data(), 0, ACL_FORMAT_ND,
                                        shape, static_cast<uint64_t>(ndim),
                                        *devAddr);
    return tensor;
}

// ---------------------------------------------------------------------------
// CPU reference: ApplyAddSign golden computation
// ---------------------------------------------------------------------------
static void CpuGolden(float *var, float *m, float lr, float signDecay,
                      float alpha, float beta, const float *grad, int64_t n)
{
    for (int64_t i = 0; i < n; ++i) {
        // m_new = beta * m + (1 - beta) * grad
        float mNew = beta * m[i] + (1.0f - beta) * grad[i];
        // sign(grad) * sign(m_new)
        float sGrad = (grad[i] > 0.0f) ? 1.0f : ((grad[i] < 0.0f) ? -1.0f : 0.0f);
        float sMNew = (mNew > 0.0f) ? 1.0f : ((mNew < 0.0f) ? -1.0f : 0.0f);
        // update = (alpha + sign_decay * sign(grad) * sign(m_new)) * grad
        float update = (alpha + signDecay * sGrad * sMNew) * grad[i];
        // var = var - lr * update
        var[i] = var[i] - lr * update;
        m[i] = mNew;
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main()
{
    // --- Configuration ---
    const int64_t shape[] = {2, 4};
    const int64_t ndim = 2;
    const int64_t totalNum = 8;  // 2 * 4
    const aclDataType dtype = ACL_FLOAT;
    const size_t dataBytes = totalNum * sizeof(float);
    const int32_t deviceId = 0;

    // Scalar parameters
    float lrVal = 0.01f;
    float signDecayVal = 0.9f;
    float alphaVal = 1.0f;
    float betaVal = 0.9f;

    // --- Prepare host data ---
    float hostVar[8]  = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float hostM[8]    = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    float hostGrad[8] = {0.5f, -0.5f, 0.3f, -0.3f, 0.1f, -0.1f, 0.7f, -0.7f};

    // Golden computation
    float goldenVar[8], goldenM[8];
    memcpy(goldenVar, hostVar, dataBytes);
    memcpy(goldenM, hostM, dataBytes);
    CpuGolden(goldenVar, goldenM, lrVal, signDecayVal, alphaVal, betaVal, hostGrad, totalNum);

    // --- ACL resources (initialized to null for cleanup safety) ---
    aclrtStream stream = nullptr;
    void *devVar = nullptr, *devM = nullptr, *devGrad = nullptr;
    void *workspace = nullptr;
    aclTensor *tensorVar = nullptr, *tensorM = nullptr, *tensorGrad = nullptr;
    aclScalar *scalarLr = nullptr, *scalarSignDecay = nullptr;
    aclScalar *scalarAlpha = nullptr, *scalarBeta = nullptr;
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;
    int exitCode = 1;

    // --- ACL initialization ---
    printf("[INFO] Initializing ACL...\n");
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    // --- Create tensor inputs ---
    printf("[INFO] Creating tensors (shape=[2,4], dtype=FLOAT)...\n");
    tensorVar = CreateDeviceTensor(shape, ndim, dtype, hostVar, dataBytes, &devVar);
    CHECK_PTR(tensorVar);

    tensorM = CreateDeviceTensor(shape, ndim, dtype, hostM, dataBytes, &devM);
    CHECK_PTR(tensorM);

    tensorGrad = CreateDeviceTensor(shape, ndim, dtype, hostGrad, dataBytes, &devGrad);
    CHECK_PTR(tensorGrad);

    // --- Create scalar parameters ---
    printf("[INFO] Creating scalar parameters...\n");
    scalarLr = aclCreateScalar(&lrVal, ACL_FLOAT);
    CHECK_PTR(scalarLr);
    scalarSignDecay = aclCreateScalar(&signDecayVal, ACL_FLOAT);
    CHECK_PTR(scalarSignDecay);
    scalarAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    CHECK_PTR(scalarAlpha);
    scalarBeta = aclCreateScalar(&betaVal, ACL_FLOAT);
    CHECK_PTR(scalarBeta);

    // --- Phase 1: GetWorkspaceSize ---
    printf("[INFO] Calling aclnnApplyAddSignGetWorkspaceSize...\n");
    CHECK_ACL(aclnnApplyAddSignGetWorkspaceSize(
        tensorVar, tensorM, scalarLr, scalarSignDecay, scalarAlpha, scalarBeta,
        tensorGrad, &workspaceSize, &executor));
    printf("[INFO] workspaceSize = %lu\n", workspaceSize);

    // Allocate workspace on device
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // --- Phase 2: Execute ---
    printf("[INFO] Calling aclnnApplyAddSign...\n");
    CHECK_ACL(aclnnApplyAddSign(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    printf("[INFO] Execution completed.\n");

    // --- Read back results (inplace: var and m updated in devVar and devM) ---
    {
        float resultVar[8], resultM[8];
        CHECK_ACL(aclrtMemcpy(resultVar, dataBytes, devVar, dataBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(resultM, dataBytes, devM, dataBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        printf("\n[RESULT] var (updated):\n  ");
        for (int64_t i = 0; i < totalNum; ++i) {
            printf("%.6f ", resultVar[i]);
        }
        printf("\n[RESULT] m (updated):\n  ");
        for (int64_t i = 0; i < totalNum; ++i) {
            printf("%.6f ", resultM[i]);
        }
        printf("\n");

        // --- Verify against golden ---
        printf("\n[VERIFY] Comparing with CPU golden...\n");
        float maxVarErr = 0.0f, maxMErr = 0.0f;
        for (int64_t i = 0; i < totalNum; ++i) {
            float vErr = std::fabs(resultVar[i] - goldenVar[i]);
            float mErr = std::fabs(resultM[i] - goldenM[i]);
            if (vErr > maxVarErr) maxVarErr = vErr;
            if (mErr > maxMErr) maxMErr = mErr;
        }
        printf("[VERIFY] var max abs error: %.9f\n", maxVarErr);
        printf("[VERIFY] m   max abs error: %.9f\n", maxMErr);

        const float tolerance = 1e-3f;
        if (maxVarErr < tolerance && maxMErr < tolerance) {
            printf("[VERIFY] PASSED (tolerance=%.0e)\n", tolerance);
            exitCode = 0;
        } else {
            printf("[VERIFY] FAILED - error exceeds tolerance %.0e\n", tolerance);
        }
    }

cleanup:
    // --- Release resources ---
    printf("\n[INFO] Releasing resources...\n");
    if (tensorVar) aclDestroyTensor(tensorVar);
    if (tensorM) aclDestroyTensor(tensorM);
    if (tensorGrad) aclDestroyTensor(tensorGrad);
    if (scalarLr) aclDestroyScalar(scalarLr);
    if (scalarSignDecay) aclDestroyScalar(scalarSignDecay);
    if (scalarAlpha) aclDestroyScalar(scalarAlpha);
    if (scalarBeta) aclDestroyScalar(scalarBeta);
    if (workspace) aclrtFree(workspace);
    if (devVar) aclrtFree(devVar);
    if (devM) aclrtFree(devM);
    if (devGrad) aclrtFree(devGrad);
    if (stream) aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    printf("[INFO] Done. Exit code: %d\n", exitCode);
    return exitCode;
}
