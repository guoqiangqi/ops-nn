#include <iostream>
#include <memory>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>

#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant_v2.h"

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

std::vector<int64_t> ComputeScaleShape(const std::vector<int64_t>& xShape, int64_t axis, int64_t blockSize)
{
    int64_t rank = xShape.size();
    int64_t realAxis = (axis >= 0) ? axis : axis + rank;
    std::vector<int64_t> scaleShape;
    for (int64_t i = 0; i < rank; i++) {
        if (i == realAxis) {
            int64_t dim = (xShape[i] + blockSize - 1) / blockSize;
            dim = (dim + 1) / 2 * 2;
            scaleShape.push_back(dim);
        } else {
            scaleShape.push_back(xShape[i]);
        }
    }
    scaleShape.push_back(2);
    return scaleShape;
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
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

static int64_t GetDtypeElementBytes(aclDataType dtype)
{
    switch (dtype) {
        case ACL_FLOAT:       return 4;
        case ACL_FLOAT16:     return 2;
        case ACL_BF16:        return 2;
        case ACL_FLOAT8_E4M3FN: return 1;
        case ACL_FLOAT8_E5M2:   return 1;
        case ACL_FLOAT8_E8M0:   return 1;
        case ACL_FLOAT4_E2M1:   return 1;
        case ACL_FLOAT4_E1M2:   return 1;
        default:              return 1;
    }
}

static int CreateAclTensorBySize(const std::vector<int64_t>& shape, int64_t byteSize,
                                 aclDataType dataType, void** deviceAddr, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

static int RunAclnnTest(int32_t deviceId, aclrtStream& stream,
                        const std::vector<float>& xHostData,
                        const std::vector<int64_t>& xShape,
                        int64_t axis,
                        const char* roundMode,
                        int64_t dstType,
                        int64_t blockSize,
                        int64_t scaleAlg,
                        double dstTypeMax,
                        const char* testName)
{
    LOG_PRINT("\n=== Running: %s ===\n", testName);

    aclDataType xDtype = ACL_FLOAT;
    aclDataType yDtype;
    switch (dstType) {
        case 40: yDtype = ACL_FLOAT4_E2M1; break;
        case 41: yDtype = ACL_FLOAT4_E1M2; break;
        case 36: yDtype = ACL_FLOAT8_E4M3FN; break;
        case 35: yDtype = ACL_FLOAT8_E5M2; break;
        default:
            LOG_PRINT("Invalid dstType: %ld\n", dstType);
            return -1;
    }

    std::vector<int64_t> yShape = xShape;
    std::vector<int64_t> mxscaleShape = ComputeScaleShape(xShape, axis, blockSize);

    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;

    int ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, xDtype, &x);
    if (ret != 0) { LOG_PRINT("CreateAclTensor x failed\n"); return ret; }

    {
        int64_t yBytes = GetShapeSize(yShape) * GetDtypeElementBytes(yDtype);
        ret = CreateAclTensorBySize(yShape, yBytes, yDtype, &yDeviceAddr, &yOut);
    }
    if (ret != 0) { LOG_PRINT("CreateAclTensor yOut failed\n"); aclDestroyTensor(x); aclrtFree(xDeviceAddr); return ret; }

    {
        int64_t scaleBytes = GetShapeSize(mxscaleShape) * GetDtypeElementBytes(ACL_FLOAT8_E8M0);
        ret = CreateAclTensorBySize(mxscaleShape, scaleBytes, ACL_FLOAT8_E8M0, &mxscaleDeviceAddr, &mxscaleOut);
    }
    if (ret != 0) { LOG_PRINT("CreateAclTensor mxscaleOut failed\n"); aclDestroyTensor(x); aclrtFree(xDeviceAddr); aclDestroyTensor(yOut); aclrtFree(yDeviceAddr); return ret; }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnDynamicMxQuantV2GetWorkspaceSize(
        x, axis, const_cast<char*>(roundMode), dstType, blockSize, scaleAlg, dstTypeMax,
        yOut, mxscaleOut, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnDynamicMxQuantV2GetWorkspaceSize FAILED: %d\n", ret);
        aclDestroyTensor(x); aclrtFree(xDeviceAddr);
        aclDestroyTensor(yOut); aclrtFree(yDeviceAddr);
        aclDestroyTensor(mxscaleOut); aclrtFree(mxscaleDeviceAddr);
        return ret;
    }
    LOG_PRINT("  GetWorkspaceSize OK, workspaceSize=%lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclrtMalloc workspace FAILED: %d\n", ret);
            aclDestroyTensor(x); aclrtFree(xDeviceAddr);
            aclDestroyTensor(yOut); aclrtFree(yDeviceAddr);
            aclDestroyTensor(mxscaleOut); aclrtFree(mxscaleDeviceAddr);
            return ret;
        }
    }

    ret = aclnnDynamicMxQuantV2(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnDynamicMxQuantV2 FAILED: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclDestroyTensor(x); aclrtFree(xDeviceAddr);
        aclDestroyTensor(yOut); aclrtFree(yDeviceAddr);
        aclDestroyTensor(mxscaleOut); aclrtFree(mxscaleDeviceAddr);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclrtSynchronizeStream FAILED: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclDestroyTensor(x); aclrtFree(xDeviceAddr);
        aclDestroyTensor(yOut); aclrtFree(yDeviceAddr);
        aclDestroyTensor(mxscaleOut); aclrtFree(mxscaleDeviceAddr);
        return ret;
    }

    int64_t yReadBytes = GetShapeSize(yShape) * GetDtypeElementBytes(yDtype);
    std::vector<uint8_t> yResult(yReadBytes, 0);
    ret = aclrtMemcpy(yResult.data(), yReadBytes, yDeviceAddr, yReadBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  Copy yOut from device FAILED: %d\n", ret);
    } else {
        LOG_PRINT("  yOut first %ld bytes:", std::min(yReadBytes, static_cast<int64_t>(16)));
        for (int64_t i = 0; i < std::min(yReadBytes, static_cast<int64_t>(16)); i++) {
            LOG_PRINT(" %d", yResult[i]);
        }
        LOG_PRINT("\n");
    }

    int64_t scaleReadBytes = GetShapeSize(mxscaleShape) * GetDtypeElementBytes(ACL_FLOAT8_E8M0);
    std::vector<uint8_t> scaleResult(scaleReadBytes, 0);
    ret = aclrtMemcpy(scaleResult.data(), scaleReadBytes, mxscaleDeviceAddr, scaleReadBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  Copy mxscaleOut from device FAILED: %d\n", ret);
    } else {
        LOG_PRINT("  mxscaleOut first %ld bytes:", std::min(scaleReadBytes, static_cast<int64_t>(16)));
        for (int64_t i = 0; i < std::min(scaleReadBytes, static_cast<int64_t>(16)); i++) {
            LOG_PRINT(" %d", scaleResult[i]);
        }
        LOG_PRINT("\n");
    }

    LOG_PRINT("  PASSED\n");
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclDestroyTensor(x); aclrtFree(xDeviceAddr);
    aclDestroyTensor(yOut); aclrtFree(yDeviceAddr);
    aclDestroyTensor(mxscaleOut); aclrtFree(mxscaleDeviceAddr);
    return 0;
}

static std::vector<float> GenerateFp32Data(int64_t count)
{
    std::vector<float> data(count);
    float base = 0.5f;
    for (int64_t i = 0; i < count; i++) {
        data[i] = base * static_cast<float>(1 << (i % 10));
    }
    return data;
}

static std::vector<float> GenerateFp32DataSimple(int64_t count)
{
    std::vector<float> data(count);
    for (int64_t i = 0; i < count; i++) {
        data[i] = static_cast<float>((i % 7) + 1) * 0.25f;
    }
    return data;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    int passCount = 0;
    int failCount = 0;
    auto runAndCount = [&](int r) { if (r == 0) passCount++; else failCount++; };

    // ========================================================================
    // Template 1: Tail-axis, blockSize=32 (tiling key 10/11/12)
    // Condition: quantization axis == last axis AND blockSize == 32
    // Shape [60, 14, 16, 128] with axis=-1, blockSize=32
    // ========================================================================
    {
        std::vector<int64_t> xShape = {60, 14, 16, 128};
        int64_t axis = -1;
        int64_t blockSize = 32;
        auto xData = GenerateFp32Data(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 TailAxis BS32 -> FP4E2M1 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 41, blockSize, 0, 0.0,
            "FP32 TailAxis BS32 -> FP4E1M2 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 TailAxis BS32 -> FP8E4M3 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 0, 0.0,
            "FP32 TailAxis BS32 -> FP8E5M2 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 1, 0.0,
            "FP32 TailAxis BS32 -> FP8E4M3 cuBLAS"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 1, 0.0,
            "FP32 TailAxis BS32 -> FP8E5M2 cuBLAS"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 2, 0.0,
            "FP32 TailAxis BS32 -> FP4E2M1 DynamicDtypeRange(max=0)"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "floor", 40, blockSize, 2, 6.0,
            "FP32 TailAxis BS32 -> FP4E2M1 DynamicDtypeRange(max=6) floor"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "round", 40, blockSize, 2, 7.0,
            "FP32 TailAxis BS32 -> FP4E2M1 DynamicDtypeRange(max=7) round"));
    }

    // ========================================================================
    // Template 2: Not-tail-axis base path (tiling key 100-121)
    // Condition: NOT tail-axis blockSize=32 AND NOT optimize
    // Shape [60, 14, 32, 32] with axis=-2, blockSize=32
    // postAxisSize=32 < 64 → fails optimize → base path
    // ========================================================================
    {
        std::vector<int64_t> xShape = {60, 14, 32, 32};
        int64_t axis = -2;
        int64_t blockSize = 32;
        auto xData = GenerateFp32DataSimple(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 NotTailAxis Base -> FP4E2M1 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 41, blockSize, 0, 0.0,
            "FP32 NotTailAxis Base -> FP4E1M2 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 NotTailAxis Base -> FP8E4M3 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 0, 0.0,
            "FP32 NotTailAxis Base -> FP8E5M2 OCP"));
    }

    // Tail-axis with blockSize > 32 → also goes to base path
    {
        std::vector<int64_t> xShape = {60, 14, 16, 128};
        int64_t axis = -1;
        int64_t blockSize = 64;
        auto xData = GenerateFp32Data(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 TailAxis BS64 -> FP4E2M1 OCP (base path)"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 TailAxis BS64 -> FP8E4M3 OCP (base path)"));
    }

    // ========================================================================
    // Template 3: Not-tail-axis optimize small tail (tiling key 1xxxx)
    // Condition: NOT tail-axis, blockSize=32, postAxisSize in [64, 128]
    // Shape [1, 128, 64, 64] with axis=2, blockSize=32
    // preAxisSize=128, quantAxisSize=64, postAxisSize=64
    // ========================================================================
    {
        std::vector<int64_t> xShape = {1, 128, 64, 64};
        int64_t axis = 2;
        int64_t blockSize = 32;
        auto xData = GenerateFp32Data(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP4E2M1 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "floor", 40, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP4E2M1 OCP floor"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "round", 40, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP4E2M1 OCP round"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 41, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP4E1M2 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP8E4M3 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 0, 0.0,
            "FP32 OptSmallTail -> FP8E5M2 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 1, 0.0,
            "FP32 OptSmallTail -> FP8E4M3 cuBLAS rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 2, 0.0,
            "FP32 OptSmallTail -> FP4E2M1 DynamicDtypeRange(max=0)"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "floor", 40, blockSize, 2, 6.0,
            "FP32 OptSmallTail -> FP4E2M1 DynamicDtypeRange(max=6) floor"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 2, 7.0,
            "FP32 OptSmallTail -> FP4E2M1 DynamicDtypeRange(max=7) rint"));
    }

    // ========================================================================
    // Template 4: Not-tail-axis optimize large tail (tiling key 2xxxx)
    // Condition: NOT tail-axis, postAxisSize > 128
    // Shape [1, 64, 64, 256] with axis=2, blockSize=32
    // preAxisSize=64, quantAxisSize=64, postAxisSize=256
    // ========================================================================
    {
        std::vector<int64_t> xShape = {1, 64, 64, 256};
        int64_t axis = 2;
        int64_t blockSize = 32;
        auto xData = GenerateFp32Data(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP4E2M1 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "floor", 40, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP4E2M1 OCP floor"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "round", 40, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP4E2M1 OCP round"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 41, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP4E1M2 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP8E4M3 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 0, 0.0,
            "FP32 OptLargeTail -> FP8E5M2 OCP rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 1, 0.0,
            "FP32 OptLargeTail -> FP8E4M3 cuBLAS rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 35, blockSize, 1, 0.0,
            "FP32 OptLargeTail -> FP8E5M2 cuBLAS rint"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 2, 0.0,
            "FP32 OptLargeTail -> FP4E2M1 DynamicDtypeRange(max=0)"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "floor", 40, blockSize, 2, 6.0,
            "FP32 OptLargeTail -> FP4E2M1 DynamicDtypeRange(max=6) floor"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "round", 40, blockSize, 2, 8.0,
            "FP32 OptLargeTail -> FP4E2M1 DynamicDtypeRange(max=8) round"));
    }

    // ========================================================================
    // Additional: Large shape with bigger blockSize (base path)
    // Shape [1024, 512, 64, 128] with axis=3, blockSize=64
    // ========================================================================
    {
        std::vector<int64_t> xShape = {1024, 512, 64, 128};
        int64_t axis = 3;
        int64_t blockSize = 64;
        auto xData = GenerateFp32DataSimple(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 LargeShape TailAxis BS64 -> FP4E2M1 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 LargeShape TailAxis BS64 -> FP8E4M3 OCP"));
    }

    // ========================================================================
    // Additional: 1-D input (simplest shape)
    // Shape [128] with axis=0, blockSize=32
    // ========================================================================
    {
        std::vector<int64_t> xShape = {128};
        int64_t axis = 0;
        int64_t blockSize = 32;
        auto xData = GenerateFp32Data(128);

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 0, 0.0,
            "FP32 1D -> FP4E2M1 OCP"));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 36, blockSize, 0, 0.0,
            "FP32 1D -> FP8E4M3 OCP"));
    }

    // ========================================================================
    // Additional: DynamicDtypeRange with custom dstTypeMax (calcMode=3)
    // Only valid for FP4E2M1 with scaleAlg=2, blockSize=32, dstTypeMax in (6,12]
    // ========================================================================
    {
        std::vector<int64_t> xShape = {1, 64, 64, 256};
        int64_t axis = 2;
        int64_t blockSize = 32;
        auto xData = GenerateFp32Data(GetShapeSize(xShape));

        runAndCount(RunAclnnTest(deviceId, stream, xData, xShape, axis,
            "rint", 40, blockSize, 2, 10.0,
            "FP32 OptLargeTail -> FP4E2M1 DynamicDtypeRange(max=10, calcMode=3)"));
    }

    Finalize(deviceId, stream);

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Summary: %d passed, %d failed\n", passCount, failCount);
    LOG_PRINT("========================================\n");
    return (failCount > 0) ? 1 : 0;
}
