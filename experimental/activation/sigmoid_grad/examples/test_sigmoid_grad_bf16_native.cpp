/**
 * Native BF16 test for aclnnSigmoidGrad using bfloat16_t
 * All inputs are hardcoded as BF16 bit patterns (no float32 conversion)
 */
#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "acl/base.h"          // 👈 必须包含以使用 bfloat16_t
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

// Convert float32 to bfloat16 by truncating lower 16 bits of IEEE754 representation
inline bfloat16_t FloatToBFloat16(float val) {
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    // Round-to-nearest-even is omitted here; simple truncation
    uint16_t bf16_bits = static_cast<uint16_t>(bits >> 16);
    bfloat16_t result;
    std::memcpy(&result, &bf16_bits, sizeof(result));
    return result;
}

// Convert bfloat16 to float32 by zero-extending mantissa
inline float BFloat16ToFloat(bfloat16_t bf16) {
    uint16_t bits;
    std::memcpy(&bits, &bf16, sizeof(bits));
    uint32_t f32_bits = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &f32_bits, sizeof(f));
    return f;
}

int main() {
    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> shape = {2, 2}; // 4 elements

    // Native BF16 bit patterns as float values, then converted via FloatToBFloat16
    // But we can also hardcode bit patterns directly if needed.
    // Here we use exact representable values: 1.0, 0.5, 0.25, 0.75, 0.125
    std::vector<bfloat16_t> gradOutputHost = {
        FloatToBFloat16(1.0f),
        FloatToBFloat16(1.0f),
        FloatToBFloat16(1.0f),
        FloatToBFloat16(1.0f)
    };
    std::vector<bfloat16_t> outputHost = {
        FloatToBFloat16(0.5f),   // y = 0.5 → grad = 0.25
        FloatToBFloat16(0.25f),  // y = 0.25 → grad = 0.1875
        FloatToBFloat16(0.75f),  // y = 0.75 → grad = 0.1875
        FloatToBFloat16(0.125f)  // y = 0.125 → grad = 0.109375
    };
    std::vector<bfloat16_t> gradInputHost(4);

    void *gradOutDev = nullptr, *outDev = nullptr, *gradInDev = nullptr;
    aclTensor *gradOutT = nullptr, *outT = nullptr, *gradInT = nullptr;

    ret = CreateAclTensor(gradOutputHost, shape, &gradOutDev, ACL_BF16, &gradOutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outputHost, shape, &outDev, ACL_BF16, &outT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHost, shape, &gradInDev, ACL_BF16, &gradInT);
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
    std::vector<bfloat16_t> result(4);
    ret = aclrtMemcpy(result.data(), 4 * sizeof(bfloat16_t), gradInDev,
                      4 * sizeof(bfloat16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy result failed: %d\n", ret); return ret);

    // Print as float32 for readability
    for (int i = 0; i < 4; ++i) {
        float f = BFloat16ToFloat(result[i]);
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