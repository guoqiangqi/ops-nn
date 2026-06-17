/**
 * test_aclnn_upsample_linear1d_sim_mini.cpp
 * Minimal simulation test for UpsampleLinear1d - 3 small test cases for fast cannsim verification.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <cstdint>
#include <algorithm>
#include <cstdio>

#include "acl/acl.h"
#include "aclnn_upsample_linear1d.h"

// ====================== Helpers ======================
static int64_t TotalElements(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (auto d : shape) total *= d;
    return total;
}

// ====================== Golden function ======================
static void UpsampleLinear1dGolden(
    const float* input, float* golden_out,
    int64_t N, int64_t C, int64_t inputLength, int64_t outputLength,
    bool alignCorners, double scale)
{
    double rwidthD = 0.0;
    if (alignCorners) {
        if (outputLength > 1) {
            rwidthD = static_cast<double>(inputLength - 1) / static_cast<double>(outputLength - 1);
        } else {
            rwidthD = 0.0;
        }
    } else {
        if (scale > 0.0) {
            rwidthD = 1.0 / scale;
        } else {
            rwidthD = static_cast<double>(inputLength) / static_cast<double>(outputLength);
        }
    }

    double srcOffsetD = 0.0;
    if (!alignCorners) {
        srcOffsetD = rwidthD * 0.5 - 0.5;
    }

    // If inputLength == outputLength, just copy (MODE_COPY)
    if (inputLength == outputLength) {
        for (int64_t idx = 0; idx < N * C * outputLength; idx++) {
            golden_out[idx] = input[idx];
        }
        return;
    }

    // MODE_INTERP: linear interpolation
    for (int64_t nc = 0; nc < N * C; nc++) {
        for (int64_t w2 = 0; w2 < outputLength; w2++) {
            double srcIdxF = rwidthD * static_cast<double>(w2) + srcOffsetD;
            if (srcIdxF < 0.0) srcIdxF = 0.0;

            int64_t w1 = static_cast<int64_t>(srcIdxF);
            int64_t w1p = (w1 < inputLength - 1) ? 1 : 0;
            double lambda = srcIdxF - static_cast<double>(w1);
            double w0lambda = 1.0 - lambda;

            int64_t inputOffset = nc * inputLength;
            float v0 = input[inputOffset + w1];
            float v1 = input[inputOffset + w1 + w1p];

            golden_out[nc * outputLength + w2] = static_cast<float>(w0lambda * v0 + lambda * v1);
        }
    }
}

// ====================== Tensor creation ======================
static aclTensor* CreateAclTensorWithData(const std::vector<float>& data,
                                           const std::vector<int64_t>& shape,
                                           aclDataType dtype,
                                           void** outDeviceBuf) {
    int64_t totalElements = TotalElements(shape);
    size_t dataSize = totalElements * sizeof(float);  // FP32 only for mini test

    void* deviceData = nullptr;
    aclError ret = aclrtMalloc(&deviceData, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        printf("aclrtMalloc failed: %d\n", ret);
        return nullptr;
    }
    aclrtMemcpy(deviceData, dataSize, data.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i > 0; i--) {
        strides[i-1] = stride;
        stride *= shape[i-1];
    }

    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, deviceData);
    *outDeviceBuf = deviceData;
    return tensor;
}

static aclTensor* CreateEmptyAclTensor(const std::vector<int64_t>& shape,
                                        aclDataType dtype,
                                        void** outDeviceBuf) {
    int64_t totalElements = TotalElements(shape);
    size_t dataSize = totalElements * sizeof(float);  // FP32 only for mini test

    void* deviceData = nullptr;
    aclError ret = aclrtMalloc(&deviceData, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        printf("aclrtMalloc failed: %d\n", ret);
        return nullptr;
    }
    aclrtMemset(deviceData, dataSize, 0, dataSize);

    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i > 0; i--) {
        strides[i-1] = stride;
        stride *= shape[i-1];
    }

    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, deviceData);
    *outDeviceBuf = deviceData;
    return tensor;
}

static std::vector<float> GetTensorDataAsFloat(void* deviceBuf, int64_t totalElements) {
    std::vector<float> result(totalElements);
    size_t dataSize = totalElements * sizeof(float);
    void* hostBuf = malloc(dataSize);
    aclrtMemcpy(hostBuf, dataSize, deviceBuf, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    memcpy(result.data(), hostBuf, dataSize);
    free(hostBuf);
    return result;
}

// ====================== Main ======================
int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        printf("aclInit failed: %d\n", ret);
        return -1;
    }

    int32_t deviceId = 0;
    aclrtContext context;
    ret = aclrtCreateContext(&context, deviceId);
    if (ret != ACL_SUCCESS) {
        printf("aclrtCreateContext failed: %d\n", ret);
        aclFinalize();
        return -1;
    }
    ret = aclrtSetCurrentContext(context);

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        printf("aclrtCreateStream failed: %d\n", ret);
        aclrtDestroyContext(context);
        aclFinalize();
        return -1;
    }

    printf("\n===== UpsampleLinear1d Mini Simulation Test =====\n");
    printf("Total test cases: 3 (minimal for fast cannsim)\n\n");

    // ===== Test case definitions =====
    // Case 1: Copy mode (inputLength == outputLength)
    // shape=[1,1,3], outLen=3, ac=False, scale=0
    // Case 2: Interp mode, ac=False
    // shape=[1,1,4], outLen=8, ac=False, scale=0
    // Case 3: Interp mode, ac=True
    // shape=[1,1,4], outLen=6, ac=True, scale=0

    struct MiniCase {
        std::string name;
        std::vector<int64_t> shape;
        int64_t outLen;
        bool alignCorners;
        double scale;
        std::vector<float> inputData;
    };

    std::vector<MiniCase> cases = {
        {"copy_1x1x3", {1, 1, 3}, 3, false, 0.0, {1.0f, 2.0f, 3.0f}},
        {"interp_acF_1x1x4_out8", {1, 1, 4}, 8, false, 0.0, {1.0f, 3.0f, 5.0f, 7.0f}},
        {"interp_acT_1x1x4_out6", {1, 1, 4}, 6, true, 0.0, {1.0f, 3.0f, 5.0f, 7.0f}},
    };

    int passCount = 0;
    int failCount = 0;

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto& tc = cases[ci];
        int64_t N = tc.shape[0], C = tc.shape[1], L = tc.shape[2];
        int64_t outputTotal = N * C * tc.outLen;
        std::vector<int64_t> outShape = {N, C, tc.outLen};

        printf("[CASE %zu] %s: shape=[%ld,%ld,%ld] -> [%ld,%ld,%ld] ac=%s\n",
               ci, tc.name.c_str(), N, C, L, N, C, tc.outLen,
               tc.alignCorners ? "T" : "F");

        void* xDeviceBuf = nullptr;
        aclTensor* xTensor = CreateAclTensorWithData(tc.inputData, tc.shape, ACL_FLOAT, &xDeviceBuf);
        if (!xTensor) {
            printf("  [FAIL] Failed to create input tensor\n");
            failCount++;
            continue;
        }

        void* outDeviceBuf = nullptr;
        aclTensor* outTensor = CreateEmptyAclTensor(outShape, ACL_FLOAT, &outDeviceBuf);
        if (!outTensor) {
            printf("  [FAIL] Failed to create output tensor\n");
            failCount++;
            aclrtFree(xDeviceBuf);
            aclDestroyTensor(xTensor);
            continue;
        }

        std::vector<int64_t> outputSizeVec = {tc.outLen};
        aclIntArray* outputSizeArray = aclCreateIntArray(outputSizeVec.data(), outputSizeVec.size());

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        aclnnStatus wsRet = aclnnUpsampleLinear1dGetWorkspaceSize(
            xTensor, outputSizeArray, tc.alignCorners, tc.scale,
            outTensor, &workspaceSize, &executor);

        if (wsRet != 0) {
            printf("  [FAIL] GetWorkspaceSize returned %d\n", wsRet);
            failCount++;
            aclDestroyIntArray(outputSizeArray);
            aclrtFree(xDeviceBuf);
            aclDestroyTensor(xTensor);
            aclrtFree(outDeviceBuf);
            aclDestroyTensor(outTensor);
            continue;
        }

        printf("  workspaceSize=%lu\n", (unsigned long)workspaceSize);

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        aclnnStatus execRet = aclnnUpsampleLinear1d(workspace, workspaceSize, executor, stream);
        if (execRet != 0) {
            printf("  [FAIL] aclnnUpsampleLinear1d returned %d\n", execRet);
            failCount++;
            if (workspace) aclrtFree(workspace);
            aclDestroyIntArray(outputSizeArray);
            aclrtFree(xDeviceBuf);
            aclDestroyTensor(xTensor);
            aclrtFree(outDeviceBuf);
            aclDestroyTensor(outTensor);
            continue;
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            printf("  [FAIL] SynchronizeStream returned %d\n", ret);
            failCount++;
            if (workspace) aclrtFree(workspace);
            aclDestroyIntArray(outputSizeArray);
            aclrtFree(xDeviceBuf);
            aclDestroyTensor(xTensor);
            aclrtFree(outDeviceBuf);
            aclDestroyTensor(outTensor);
            continue;
        }

        std::vector<float> actualData = GetTensorDataAsFloat(outDeviceBuf, outputTotal);

        // Compute golden
        std::vector<float> goldenData(outputTotal);
        UpsampleLinear1dGolden(tc.inputData.data(), goldenData.data(),
                               N, C, L, tc.outLen, tc.alignCorners, tc.scale);

        // Precision comparison
        float maxAbsErr = 0.0f;
        float maxRelErr = 0.0f;
        double sumSqErr = 0.0;
        int64_t mismatches = 0;
        constexpr float TOL_ABS = 1e-3f;
        constexpr float TOL_REL = 1e-3f;

        for (int64_t i = 0; i < outputTotal; i++) {
            float diff = std::fabs(actualData[i] - goldenData[i]);
            float rel = (std::fabs(goldenData[i]) > 1e-6f) ? diff / std::fabs(goldenData[i]) : diff;
            maxAbsErr = std::max(maxAbsErr, diff);
            maxRelErr = std::max(maxRelErr, rel);
            sumSqErr += static_cast<double>(diff) * static_cast<double>(diff);
            if (diff > TOL_ABS && rel > TOL_REL) {
                mismatches++;
                if (mismatches <= 3) {
                    printf("    MISMATCH[%ld]: actual=%.6f golden=%.6f absErr=%.6e\n",
                           (long)i, actualData[i], goldenData[i], diff);
                }
            }
        }

        double rmse = std::sqrt(sumSqErr / static_cast<double>(outputTotal));
        const char* status = (mismatches == 0) ? "PASS" : "FAIL";

        printf("  [%s] maxAbsErr=%.6e maxRelErr=%.6e rmse=%.6e mismatches=%ld/%ld\n",
               status, maxAbsErr, maxRelErr, rmse, (long)mismatches, (long)outputTotal);

        // Print sample values
        printf("  Samples: ");
        for (int64_t i = 0; i < std::min(outputTotal, (int64_t)8); i++) {
            printf("[%ld]=%.4f(g=%.4f) ", (long)i, actualData[i], goldenData[i]);
        }
        printf("\n");

        if (mismatches == 0) passCount++;
        else failCount++;

        // Cleanup
        if (workspace) aclrtFree(workspace);
        aclDestroyIntArray(outputSizeArray);
        aclrtFree(xDeviceBuf);
        aclDestroyTensor(xTensor);
        aclrtFree(outDeviceBuf);
        aclDestroyTensor(outTensor);

        printf("\n");
    }

    printf("===== Summary =====\n");
    printf("Total: %zu  PASS: %d  FAIL: %d\n", cases.size(), passCount, failCount);

    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclFinalize();

    return (failCount > 0) ? 1 : 0;
}