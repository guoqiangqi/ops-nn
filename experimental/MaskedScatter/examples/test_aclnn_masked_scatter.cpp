/**
 * MaskedScatter 算子 aclnn 调用测试
 *
 * 功能验证：根据布尔掩码 mask，将 updates 的元素按顺序散布到 x 中 mask 为 True 的位置
 *
 * 测试用例：
 *   x       = [1.0, 2.0, 3.0, 4.0, 5.0]
 *   mask    = [true, false, true, false, true]
 *   updates = [10.0, 20.0, 30.0]
 *   y       = [10.0, 2.0, 20.0, 4.0, 30.0]
 *
 * NOTE: CANN 8.5.0 provides aclnnInplaceMaskedScatter (in-place scatter).
 * This example uses the built-in ACLNN API. Once the custom operator is
 * deployed to OPP, replace with aclnnMaskedScatter from the generated header.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_masked_scatter.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto d : shape) size *= d;
    return size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    // 1. 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入数据
    std::vector<int64_t> xShape       = {5};
    std::vector<int64_t> maskShape    = {5};
    std::vector<int64_t> updatesShape = {3};
    std::vector<int64_t> yShape       = {5};

    std::vector<float>   xData       = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<uint8_t> maskData    = {1, 0, 1, 0, 1};   // true, false, true, false, true
    std::vector<float>   updatesData = {10.0f, 20.0f, 30.0f};
    std::vector<float>   yData(5, 0.0f);

    // 期望输出：[10.0, 2.0, 20.0, 4.0, 30.0]

    // 3. 创建 aclTensor
    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr;
    aclTensor *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData,       xShape,       &xDev,       ACL_FLOAT, &xTensor)       == 0, return -1);
    CHECK_RET(CreateAclTensor(maskData,    maskShape,    &maskDev,    ACL_BOOL,  &maskTensor)    == 0, return -1);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return -1);
    CHECK_RET(CreateAclTensor(yData,       yShape,       &yDev,       ACL_FLOAT, &yTensor)       == 0, return -1);

    // 4. 获取 workspace 大小 (使用 aclnnInplaceMaskedScatter — 内置 API)
    // 注意: aclnnInplaceMaskedScatter 修改 xTensor 本身，不接受独立的 yTensor
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnInplaceMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor,
                                                    &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnInplaceMaskedScatterGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 5. 分配 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 6. 执行算子 (使用内置 aclnnInplaceMaskedScatter — Inplace 版本直接修改 x)
    //    结果在 xDev 中，用 yData 拷贝出来验证
    ret = aclnnInplaceMaskedScatter(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnInplaceMaskedScatter failed. ERROR: %d\n", ret); return ret);

    // 7. 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 8. 拷回结果并验证（inplace: 结果在 xDev 中）
    ret = aclrtMemcpy(yData.data(), yData.size() * sizeof(float),
                      xDev, yData.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("MaskedScatter result:\n");
    std::vector<float> expected = {10.0f, 2.0f, 20.0f, 4.0f, 30.0f};
    bool pass = true;
    for (size_t i = 0; i < yData.size(); i++) {
        LOG_PRINT("  y[%zu] = %.4f  (expected %.4f)\n", i, yData[i], expected[i]);
        if (std::abs(yData[i] - expected[i]) > 1e-5f) pass = false;
    }
    LOG_PRINT("Test %s\n", pass ? "PASSED" : "FAILED");

    // 9. 释放资源
    aclDestroyTensor(xTensor);
    aclDestroyTensor(maskTensor);
    aclDestroyTensor(updatesTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDev); aclrtFree(maskDev); aclrtFree(updatesDev); aclrtFree(yDev);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return pass ? 0 : -1;
}
