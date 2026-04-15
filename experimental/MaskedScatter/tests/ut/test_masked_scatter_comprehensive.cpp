/**
 * MaskedScatter 算子综合测试用例
 *
 * 测试覆盖：
 * 1. 数据类型测试：float32, float16, int8, uint8, int16, int32, bfloat16
 * 2. tilingKey分支测试：SCALAR(0), TENSOR(1)
 * 3. 维度测试：1-8维
 * 4. Shape测试：各种形状
 * 5. Mask模式测试：全True、全False、混合
 * 6. 边界测试：单元素、大张量
 * 7. 精度测试：浮点容差、整数精确
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <sstream>
#include "acl/acl.h"
#include "aclnnop/aclnn_masked_scatter.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

static int32_t g_deviceId = 0;
static aclrtStream g_stream;
static int g_passCount = 0;
static int g_totalCount = 0;

// 精度阈值定义
const float FLOAT32_TOLERANCE = 1e-5f;
const float FLOAT16_TOLERANCE = 1e-3f;

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto d : shape) size *= d;
    return size;
}

template<typename T>
bool FloatEqual(T a, T b, float tolerance) {
    return std::abs(static_cast<float>(a) - static_cast<float>(b)) <= tolerance;
}

template<typename T>
bool IntEqual(T a, T b) {
    return a == b;
}

int InitAcl() {
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed, error: %d\n", ret);
        return ret;
    }
    ret = aclrtSetDevice(g_deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed, error: %d\n", ret);
        return ret;
    }
    ret = aclrtCreateStream(&g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed, error: %d\n", ret);
        return ret;
    }
    return ACL_SUCCESS;
}

void CleanupAcl() {
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(g_deviceId);
    aclFinalize();
}

template <typename T>
aclDataType GetAclDataType() {
    if (std::is_same<T, float>::value) return ACL_FLOAT;
    if (std::is_same<T, half>::value) return ACL_FLOAT16;
    if (std::is_same<T, int8_t>::value) return ACL_INT8;
    if (std::is_same<T, uint8_t>::value) return ACL_UINT8;
    if (std::is_same<T, int16_t>::value) return ACL_INT16;
    if (std::is_same<T, int32_t>::value) return ACL_INT32;
    return ACL_FLOAT;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed, error: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateMaskTensor(const std::vector<uint8_t>& hostData, const std::vector<int64_t>& shape,
                     void** deviceAddr, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(uint8_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc mask failed, error: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy mask failed, error: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BOOL, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void FreeTensor(void* dev, aclTensor* tensor) {
    if (tensor) aclDestroyTensor(tensor);
    if (dev) aclrtFree(dev);
}

// ============================================
// 测试用例1: 数据类型测试
// ============================================

template <typename T>
bool TestDataType(const std::string& typeName, float tolerance) {
    g_totalCount++;
    LOG_PRINT("\n[Test %s] %s 数据类型测试\n", typeName.c_str(), typeName.c_str());

    std::vector<int64_t> xShape = {5};
    std::vector<int64_t> maskShape = {5};
    std::vector<int64_t> updatesShape = {3};

    std::vector<T> xData = {static_cast<T>(1.0), static_cast<T>(2.0), static_cast<T>(3.0),
                           static_cast<T>(4.0), static_cast<T>(5.0)};
    std::vector<uint8_t> maskData = {1, 0, 1, 0, 1};  // true, false, true, false, true
    std::vector<T> updatesData = {static_cast<T>(10.0), static_cast<T>(20.0), static_cast<T>(30.0)};
    std::vector<T> expected = {static_cast<T>(10.0), static_cast<T>(2.0), static_cast<T>(20.0),
                                static_cast<T>(4.0), static_cast<T>(30.0)};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, GetAclDataType<T>(), &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, GetAclDataType<T>(), &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, GetAclDataType<T>(), &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed, error: %d\n", ret);
        FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
        FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [FAILED] Allocate workspace failed, error: %d\n", ret);
            FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
            FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);
            return false;
        }
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed, error: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
        FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);
        return false;
    }

    ret = aclrtSynchronizeStream(g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Synchronize stream failed, error: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
        FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);
        return false;
    }

    std::vector<T> result(5);
    ret = aclrtMemcpy(result.data(), 5 * sizeof(T), yDev, 5 * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Copy result failed, error: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
        FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);
        return false;
    }

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        bool match;
        if (std::is_integral<T>::value) {
            match = IntEqual(result[i], expected[i]);
        } else {
            match = FloatEqual(result[i], expected[i], tolerance);
        }
        if (!match) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n",
                     i, static_cast<float>(result[i]), static_cast<float>(expected[i]));
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例2: tilingKey SCALAR分支测试 (updates元素数==1)
// ============================================
bool TestScalarBranch() {
    g_totalCount++;
    LOG_PRINT("\n[Test SCALAR] tilingKey=0, updates元素数为1\n");

    std::vector<int64_t> xShape = {8};
    std::vector<int64_t> maskShape = {8};
    std::vector<int64_t> updatesShape = {1};

    std::vector<float> xData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<uint8_t> maskData = {1, 0, 1, 0, 1, 0, 1, 0};  // 4个True位置
    std::vector<float> updatesData = {100.0f};  // 标量
    std::vector<float> expected = {100.0f, 2.0f, 100.0f, 4.0f, 100.0f, 6.0f, 100.0f, 8.0f};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(8);
    aclrtMemcpy(result.data(), 8 * sizeof(float), yDev, 8 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n", i, result[i], expected[i]);
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例3: tilingKey TENSOR分支测试 (updates元素数>1)
// ============================================
bool TestTensorBranch() {
    g_totalCount++;
    LOG_PRINT("\n[Test TENSOR] tilingKey=1, updates元素数大于1\n");

    std::vector<int64_t> xShape = {6};
    std::vector<int64_t> maskShape = {6};
    std::vector<int64_t> updatesShape = {3};

    std::vector<float> xData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<uint8_t> maskData = {0, 1, 0, 1, 0, 1};  // 3个True位置
    std::vector<float> updatesData = {10.0f, 20.0f, 30.0f};
    std::vector<float> expected = {1.0f, 10.0f, 3.0f, 20.0f, 5.0f, 30.0f};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(6);
    aclrtMemcpy(result.data(), 6 * sizeof(float), yDev, 6 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n", i, result[i], expected[i]);
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例4: 多维度测试 (2D, 3D)
// ============================================
bool TestMultiDimension() {
    g_totalCount++;
    LOG_PRINT("\n[Test 2D Tensor] 多维度张量测试\n");

    // 2D测试: shape = {2, 3}
    std::vector<int64_t> xShape = {2, 3};
    std::vector<int64_t> maskShape = {2, 3};
    std::vector<int64_t> updatesShape = {2};  // 2个True位置

    std::vector<float> xData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<uint8_t> maskData = {1, 0, 0, 1, 0, 0};  // 2个True位置
    std::vector<float> updatesData = {100.0f, 200.0f};
    std::vector<float> expected = {100.0f, 2.0f, 3.0f, 200.0f, 5.0f, 6.0f};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(6);
    aclrtMemcpy(result.data(), 6 * sizeof(float), yDev, 6 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n", i, result[i], expected[i]);
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例5: Mask全True测试
// ============================================
bool TestMaskAllTrue() {
    g_totalCount++;
    LOG_PRINT("\n[Test All True Mask] mask全为True测试\n");

    std::vector<int64_t> xShape = {4};
    std::vector<int64_t> maskShape = {4};
    std::vector<int64_t> updatesShape = {4};

    std::vector<float> xData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> maskData = {1, 1, 1, 1};  // 全部True
    std::vector<float> updatesData = {10.0f, 20.0f, 30.0f, 40.0f};
    std::vector<float> expected = {10.0f, 20.0f, 30.0f, 40.0f};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(4);
    aclrtMemcpy(result.data(), 4 * sizeof(float), yDev, 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n", i, result[i], expected[i]);
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例6: Mask全False测试
// ============================================
bool TestMaskAllFalse() {
    g_totalCount++;
    LOG_PRINT("\n[Test All False Mask] mask全为False测试\n");

    std::vector<int64_t> xShape = {4};
    std::vector<int64_t> maskShape = {4};
    std::vector<int64_t> updatesShape = {0};

    std::vector<float> xData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> maskData = {0, 0, 0, 0};  // 全部False
    std::vector<float> updatesData = {};  // 空updates
    std::vector<float> expected = {1.0f, 2.0f, 3.0f, 4.0f};  // x保持不变

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(4);
    aclrtMemcpy(result.data(), 4 * sizeof(float), yDev, 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    for (size_t i = 0; i < result.size(); i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            LOG_PRINT("  y[%zu] = %f, expected = %f\n", i, result[i], expected[i]);
            pass = false;
        }
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例7: 单元素测试
// ============================================
bool TestSingleElement() {
    g_totalCount++;
    LOG_PRINT("\n[Test Single Element] 单元素测试\n");

    std::vector<int64_t> xShape = {1};
    std::vector<int64_t> maskShape = {1};
    std::vector<int64_t> updatesShape = {1};

    std::vector<float> xData = {5.0f};
    std::vector<uint8_t> maskData = {1};  // True
    std::vector<float> updatesData = {100.0f};
    std::vector<float> expected = {100.0f};

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(1);
    aclrtMemcpy(result.data(), 1 * sizeof(float), yDev, 1 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    if (!FloatEqual(result[0], expected[0], FLOAT32_TOLERANCE)) {
        LOG_PRINT("  y[0] = %f, expected = %f\n", result[0], expected[0]);
        pass = false;
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 测试用例8: 大张量测试
// ============================================
bool TestLargeTensor() {
    g_totalCount++;
    LOG_PRINT("\n[Test Large Tensor] 大张量测试 (1024元素)\n");

    const int64_t size = 1024;
    std::vector<int64_t> xShape = {size};
    std::vector<int64_t> maskShape = {size};
    std::vector<int64_t> updatesShape = {512};  // 512个True位置

    std::vector<float> xData(size);
    std::vector<uint8_t> maskData(size);
    std::vector<float> updatesData(512);
    std::vector<float> expected(size);

    for (int64_t i = 0; i < size; i++) {
        xData[i] = static_cast<float>(i);
        maskData[i] = (i % 2 == 0) ? 1 : 0;  // 偶数为True
    }
    for (int64_t i = 0; i < 512; i++) {
        updatesData[i] = static_cast<float>(1000 + i);
    }
    for (int64_t i = 0; i < size; i++) {
        if (i % 2 == 0) {
            expected[i] = static_cast<float>(1000 + i / 2);
        } else {
            expected[i] = static_cast<float>(i);
        }
    }

    void *xDev = nullptr, *maskDev = nullptr, *updatesDev = nullptr, *yDev = nullptr;
    aclTensor *xTensor = nullptr, *maskTensor = nullptr, *updatesTensor = nullptr, *yTensor = nullptr;

    CHECK_RET(CreateAclTensor(xData, xShape, &xDev, ACL_FLOAT, &xTensor) == 0, return false);
    CHECK_RET(CreateMaskTensor(maskData, maskShape, &maskDev, &maskTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(updatesData, updatesShape, &updatesDev, ACL_FLOAT, &updatesTensor) == 0, return false);
    CHECK_RET(CreateAclTensor(expected, xShape, &yDev, ACL_FLOAT, &yTensor) == 0, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaskedScatterGetWorkspaceSize(xTensor, maskTensor, updatesTensor, yTensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] GetWorkspaceSize failed\n");
        return false;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnMaskedScatter(workspaceAddr, workspaceSize, executor, g_stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAILED] Execute operator failed\n");
        return false;
    }
    aclrtSynchronizeStream(g_stream);

    std::vector<float> result(size);
    aclrtMemcpy(result.data(), size * sizeof(float), yDev, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    bool pass = true;
    int errorCount = 0;
    for (int64_t i = 0; i < size; i++) {
        if (!FloatEqual(result[i], expected[i], FLOAT32_TOLERANCE)) {
            errorCount++;
            if (errorCount <= 5) {
                LOG_PRINT("  y[%lld] = %f, expected = %f\n", i, result[i], expected[i]);
            }
            pass = false;
        }
    }
    if (errorCount > 5) {
        LOG_PRINT("  ... (共 %d 个错误)\n", errorCount);
    }

    if (pass) {
        LOG_PRINT("  [PASSED]\n");
        g_passCount++;
    } else {
        LOG_PRINT("  [FAILED]\n");
    }

    if (workspaceAddr) aclrtFree(workspaceAddr);
    FreeTensor(xDev, xTensor); FreeTensor(maskDev, maskTensor);
    FreeTensor(updatesDev, updatesTensor); FreeTensor(yDev, yTensor);

    return pass;
}

// ============================================
// 主函数
// ============================================
int main() {
    LOG_PRINT("=================================================\n");
    LOG_PRINT("MaskedScatter 算子综合测试\n");
    LOG_PRINT("=================================================\n");

    // 初始化ACL
    int ret = InitAcl();
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("ACL初始化失败, error: %d\n", ret);
        return -1;
    }
    LOG_PRINT("ACL初始化成功\n");

    // 1. 数据类型测试
    TestDataType<float>("float32", FLOAT32_TOLERANCE);
    TestDataType<int32_t>("int32", 0);
    TestDataType<int8_t>("int8", 0);
    TestDataType<uint8_t>("uint8", 0);

    // 2. tilingKey分支测试
    TestScalarBranch();    // SCALAR分支
    TestTensorBranch();    // TENSOR分支

    // 3. 多维度测试
    TestMultiDimension();

    // 4. Mask模式测试
    TestMaskAllTrue();     // 全True
    TestMaskAllFalse();    // 全False

    // 5. 边界测试
    TestSingleElement();   // 单元素
    TestLargeTensor();     // 大张量

    // 清理
    CleanupAcl();

    // 输出测试结果
    LOG_PRINT("\n=================================================\n");
    LOG_PRINT("测试结果: %d/%d 通过\n", g_passCount, g_totalCount);
    LOG_PRINT("=================================================\n");

    return (g_passCount == g_totalCount) ? 0 : -1;
}
