/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/**
 * @file test_geir_bnll.cpp
 * @brief GE IR (graph mode) invocation example for BNLL operator
 *
 * Demonstrates single-operator model execution via aclopExecuteV2:
 *   1. Use ATC tool to compile operator description JSON into om model
 *   2. Load om model via aclopSetModelDir
 *   3. Execute operator via aclopExecuteV2
 *
 * Prerequisites:
 *   - CANN toolkit installed (ASCEND_HOME_PATH set)
 *   - BNLL operator package installed to vendors/
 *   - NPU device available
 *   - bnll.json compiled to om file via ATC (see run.sh --geir)
 *
 * Build:
 *   cd examples && mkdir -p build && cd build
 *   cmake .. && make
 *   ./test_geir_bnll
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl_base.h"
#include "acl/acl_rt.h"
#include "acl/acl_op.h"

#define CHECK_ACL(expr)                                                                                 \
    do {                                                                                                \
        auto __ret = (expr);                                                                            \
        int32_t __code = static_cast<int32_t>(__ret);                                                   \
        if (__code != 0) {                                                                              \
            fprintf(stderr, "[ERROR] %s failed at %s:%d, ret=%d\n", #expr, __FILE__, __LINE__, __code); \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

/**
 * @brief CPU reference implementation of BNLL (numerically stable softplus)
 */
static float bnllReference(float x)
{
    if (x > 0.0f) {
        return x + std::log(1.0f + std::exp(-x));
    } else {
        return std::log(1.0f + std::exp(x));
    }
}

int32_t main(int32_t argc, char** argv)
{
    printf("=== BNLL GE IR (graph mode) invocation example ===\n");

    // 1. Initialize
    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    // Load single-op om model directory (expects compiled om files in current dir)
    CHECK_ACL(aclopSetModelDir("."));

    // 2. Define operator type and tensor descriptors
    const char* opType = "Bnll";
    const aclDataType dataType = ACL_FLOAT;
    const aclFormat format = ACL_FORMAT_ND;
    const std::vector<int64_t> shape = {4, 256};
    const int64_t elementCount = shape[0] * shape[1];
    const size_t bufferSize = elementCount * sizeof(float);

    // Create tensor descriptors
    std::vector<aclTensorDesc*> inputDesc;
    std::vector<aclTensorDesc*> outputDesc;

    auto* xDesc = aclCreateTensorDesc(dataType, shape.size(), shape.data(), format);
    auto* yDesc = aclCreateTensorDesc(dataType, shape.size(), shape.data(), format);
    inputDesc.push_back(xDesc);
    outputDesc.push_back(yDesc);

    // Create op attribute (BNLL has no extra attributes)
    aclopAttr* opAttr = aclopCreateAttr();

    // 3. Allocate device memory and create data buffers
    std::vector<aclDataBuffer*> inputBuffers;
    std::vector<aclDataBuffer*> outputBuffers;

    void* xDeviceMem = nullptr;
    CHECK_ACL(aclrtMalloc(&xDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    auto* xBuffer = aclCreateDataBuffer(xDeviceMem, bufferSize);
    inputBuffers.push_back(xBuffer);

    void* yDeviceMem = nullptr;
    CHECK_ACL(aclrtMalloc(&yDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    auto* yBuffer = aclCreateDataBuffer(yDeviceMem, bufferSize);
    outputBuffers.push_back(yBuffer);

    // 4. Prepare host data: mix of positive, negative, and zero values
    std::vector<float> xHostData(elementCount);
    for (int64_t i = 0; i < elementCount; i++) {
        xHostData[i] = -5.0f + 10.0f * static_cast<float>(i) / static_cast<float>(elementCount - 1);
    }

    // Compute golden reference on CPU
    std::vector<float> goldenData(elementCount);
    for (int64_t i = 0; i < elementCount; i++) {
        goldenData[i] = bnllReference(xHostData[i]);
    }

    // Copy input to device
    CHECK_ACL(aclrtMemcpy(xDeviceMem, bufferSize, xHostData.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. Execute BNLL operator via aclopExecuteV2
    CHECK_ACL(aclopExecuteV2(opType,
                             inputDesc.size(), inputDesc.data(), inputBuffers.data(),
                             outputDesc.size(), outputDesc.data(), outputBuffers.data(),
                             opAttr, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 6. Copy output back to host
    std::vector<float> yHostData(elementCount);
    CHECK_ACL(aclrtMemcpy(yHostData.data(), bufferSize, yDeviceMem, bufferSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));

    // 7. Verify results
    printf("Input/Output preview (first 10 elements):\n");
    const int64_t previewCount = std::min<int64_t>(elementCount, 10);
    for (int64_t i = 0; i < previewCount; i++) {
        printf("  x[%ld]=%.4f  y[%ld]=%.4f  golden=%.4f\n",
               (long)i, xHostData[i], (long)i, yHostData[i], goldenData[i]);
    }

    // Check precision (float32 on NPU: rtol = 1e-3, atol = 1e-3)
    const float rtol = 1e-3f;
    const float atol = 1e-3f;
    bool pass = true;
    for (int64_t i = 0; i < elementCount; i++) {
        float diff = std::fabs(yHostData[i] - goldenData[i]);
        float threshold = atol + rtol * std::fabs(goldenData[i]);
        if (diff > threshold) {
            printf("[MISMATCH] index=%ld, y=%.6f, golden=%.6f, diff=%.6e\n",
                   (long)i, yHostData[i], goldenData[i], diff);
            pass = false;
        }
    }
    printf("\ntest %s\n", pass ? "pass" : "failed");

    // 8. Cleanup
    CHECK_ACL(aclDestroyDataBuffer(xBuffer));
    CHECK_ACL(aclDestroyDataBuffer(yBuffer));
    CHECK_ACL(aclrtFree(xDeviceMem));
    CHECK_ACL(aclrtFree(yDeviceMem));
    aclDestroyTensorDesc(xDesc);
    aclDestroyTensorDesc(yDesc);
    aclopDestroyAttr(opAttr);
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return pass ? 0 : 1;
}
