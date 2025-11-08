/**
 * Native FP16 test for aclnnSigmoidGrad
 * All inputs are hardcoded as fp16 bit patterns (no float32 conversion)
 */
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_grad.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(fmt, ...) printf(fmt, ##__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (int64_t dim : shape) size *= dim;
    return size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    size_t sizeBytes = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, sizeBytes, hostData.data(), sizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(),
        dataType,
        strides.data(), 0,
        ACL_FORMAT_ND,
        shape.data(), shape.size(),
        *deviceAddr
    );
    return 0;
}

// Helper: convert fp16 bit pattern to printable float32
inline float Fp16ToFloat32(aclFloat16 h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    if (exp == 0 && mant == 0) return sign ? -0.0f : 0.0f;
    if (exp == 31) return sign ? -INFINITY : INFINITY;
    float f_mant = static_cast<float>(mant) / 1024.0f;
    float val = (exp == 0 ? std::ldexp(f_mant, -14) : std::ldexp(1.0f + f_mant, exp - 15));
    return sign ? -val : val;
}

int main() {
    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> shape = {2, 2}; // 4 elements

    // Native FP16 bit patterns (NO float32 conversion!)
    std::vector<aclFloat16> gradOutputHost = {
        0x3C00, // 1.0
        0x3C00,
        0x3C00,
        0x3C00
    };
    std::vector<aclFloat16> outputHost = {
        0x3800, // 0.5
        0x3400, // 0.25
        0x3A00, // 0.75
        0x3000  // 0.125
    };
    std::vector<aclFloat16> gradInputHost(4, 0);

    void *gradOutDev = nullptr, *outDev = nullptr, *gradInDev = nullptr;
    aclTensor *gradOutT = nullptr, *outT = nullptr, *gradInT = nullptr;

    ret = CreateAclTensor(gradOutputHost, shape, &gradOutDev, ACL_FLOAT16, &gradOutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outputHost, shape, &outDev, ACL_FLOAT16, &outT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHost, shape, &gradInDev, ACL_FLOAT16, &gradInT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSigmoidGradGetWorkspaceSize(gradOutT, outT, gradInT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Malloc workspace failed: %d\n", ret); return ret);
    }

    ret = aclnnSigmoidGrad(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGrad failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Sync stream failed: %d\n", ret); return ret);

    // Copy result back
    std::vector<aclFloat16> result(4);
    ret = aclrtMemcpy(result.data(), 4 * sizeof(aclFloat16), gradInDev,
                      4 * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy result failed: %d\n", ret); return ret);

    // Print as float32 for readability
    for (int i = 0; i < 4; ++i) {
        float f = Fp16ToFloat32(result[i]);
        LOG_PRINT("result[%d] is: %.6f\n", i, f);
    }

    // Cleanup
    aclDestroyTensor(gradOutT); aclDestroyTensor(outT); aclDestroyTensor(gradInT);
    aclrtFree(gradOutDev); aclrtFree(outDev); aclrtFree(gradInDev);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}