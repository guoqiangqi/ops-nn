/**
 * Example for aclnnLogSoftmaxBackward
 *  - ND 连续内存
 *  - 支持 ND / NCHW / NHWC 三种 format（kernel 仍按 ND 思路实现）
 *  - 多种 shape / dim 组合
 *  - CPU 上做 logsoftmax backward 校验
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>

#include "acl/acl.h"
#include "aclnnop/aclnn_logsoftmax_backward.h"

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

// 计算 shape 的总元素数
static int64_t GetElementCount(const std::vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto v : shape) {
        n *= v;
    }
    return n;
}

// 初始化 ACL / Device / Stream（参考 logsoftmax_v2 的 Init）
static int Init(int32_t deviceId, aclrtStream *stream)
{
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclInit failed, ret=%d\n", ret);
              return ret);

    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSetDevice failed, ret=%d\n", ret);
              return ret);

    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtCreateStream failed, ret=%d\n", ret);
              return ret);

    return ACL_SUCCESS;
}

// 生成简单数据：offset + i
static std::vector<float> GenData(const std::vector<int64_t> &shape, float offset)
{
    int64_t n = GetElementCount(shape);
    std::vector<float> data;
    data.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        data.push_back(offset + static_cast<float>(i));
    }
    return data;
}

// 创建带 format 的连续 tensor，并从 host 拷到 device
static int CreateAclTensorWithFormat(const std::vector<float> &hostData,
                                     const std::vector<int64_t> &shape,
                                     aclFormat format,
                                     void **deviceAddr,
                                     aclTensor **tensor)
{
    int64_t elemNum = GetElementCount(shape);
    size_t bytes = elemNum * sizeof(float);

    // 申请 device 内存
    aclError ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed, ret=%d\n", ret);
              return ret);

    // H2D 拷贝
    ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy H2D failed, ret=%d\n", ret);
              return ret);

    // 连续 strides
    std::vector<int64_t> strides(shape.size(), 1);
    if (!shape.empty()) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }

    *tensor = aclCreateTensor(shape.data(),           // dims
                              shape.size(),          // dimNum
                              ACL_FLOAT,             // dataType
                              strides.data(),        // strides
                              0,                     // offset
                              format,                // ⭐ ND / NCHW / NHWC
                              shape.data(),          // storage shape
                              shape.size(),
                              *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed\n");
        return ACL_ERROR_INVALID_PARAM;
    }

    return ACL_SUCCESS;
}

// D2H 拷贝
static int CopyTensorToHost(void *deviceAddr,
                            const std::vector<int64_t> &shape,
                            std::vector<float> &hostData)
{
    int64_t elemNum = GetElementCount(shape);
    size_t bytes = elemNum * sizeof(float);
    hostData.resize(elemNum);

    aclError ret = aclrtMemcpy(hostData.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy D2H failed, ret=%d\n", ret);
              return ret);

    return ACL_SUCCESS;
}

// CPU 参考实现：logsoftmax backward
// y = log_softmax(x) 已经给出（这里 API 输入 output 就是 y）
// 公式：dx_i = g_i - exp(y_i) * sum_j g_j（在 dim 维上求和）
static void LogSoftmaxBackwardCpu(const std::vector<float> &gradOutput,
                                  const std::vector<float> &output,
                                  const std::vector<int64_t> &shape,
                                  int64_t dim,
                                  std::vector<float> &gradInput)
{
    int64_t rank = static_cast<int64_t>(shape.size());
    if (rank == 0) {
        gradInput.clear();
        return;
    }

    if (dim < 0) {
        dim += rank;
    }
    int64_t axis = dim;

    int64_t axisSize = shape[axis];

    int64_t innerSize = 1;
    for (int64_t i = axis + 1; i < rank; ++i) {
        innerSize *= shape[i];
    }

    int64_t outerSize = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outerSize *= shape[i];
    }

    int64_t total = GetElementCount(shape);
    gradInput.resize(total);

    for (int64_t outer = 0; outer < outerSize; ++outer) {
        for (int64_t inner = 0; inner < innerSize; ++inner) {
            int64_t base = outer * axisSize * innerSize;

            double sumG = 0.0;
            // sum_j g_j
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = base + a * innerSize + inner;
                sumG += static_cast<double>(gradOutput[idx]);
            }

            // dx_i = g_i - exp(y_i) * sum_j g_j
            for (int64_t a = 0; a < axisSize; ++a) {
                int64_t idx = base + a * innerSize + inner;
                double softmax = std::exp(static_cast<double>(output[idx]));
                gradInput[idx] = static_cast<float>(
                    static_cast<double>(gradOutput[idx]) - softmax * sumG);
            }
        }
    }
}

// 近似比较
static bool AllClose(const std::vector<float> &a,
                     const std::vector<float> &b,
                     float rtol = 1e-3f,
                     float atol = 1e-4f)
{
    if (a.size() != b.size()) {
        LOG_PRINT("AllClose size mismatch: %zu vs %zu\n", a.size(), b.size());
        return false;
    }

    bool ok = true;
    size_t errCnt = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = std::fabs(a[i] - b[i]);
        float tol = atol + rtol * std::fabs(b[i]);
        if (diff > tol) {
            if (errCnt < 16) {
                LOG_PRINT("  Mismatch at %zu: got %f, expect %f, diff=%f, tol=%f\n",
                          i, a[i], b[i], diff, tol);
            }
            ok = false;
            ++errCnt;
        }
    }
    if (!ok) {
        LOG_PRINT("  Total mismatch count = %zu\n", errCnt);
    }
    return ok;
}

// 带 format 的单个用例
static bool RunSingleCaseFmt(const char *name,
                             const std::vector<int64_t> &shape,
                             int64_t dim,
                             aclFormat format,
                             aclrtStream stream)
{
    LOG_PRINT("========== Case %s ==========\n", name);
    LOG_PRINT("  shape = [");
    for (size_t i = 0; i < shape.size(); ++i) {
        LOG_PRINT("%ld%s", shape[i], (i + 1 == shape.size()) ? "" : ",");
    }
    LOG_PRINT("], dim = %ld, format = %d\n", dim, (int)format);

    // host 侧数据
    std::vector<float> gradOutputHost = GenData(shape, 0.0f);
    std::vector<float> outputHost     = GenData(shape, 1.0f);
    std::vector<float> gradInit(GetElementCount(shape), 0.0f);

    void *gDev  = nullptr;
    void *yDev  = nullptr;
    void *dxDev = nullptr;
    aclTensor *gTen  = nullptr;
    aclTensor *yTen  = nullptr;
    aclTensor *dxTen = nullptr;

    int ret = CreateAclTensorWithFormat(gradOutputHost, shape, format, &gDev, &gTen);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Create gradOutput tensor failed\n");
              return false);

    ret = CreateAclTensorWithFormat(outputHost, shape, format, &yDev, &yTen);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Create output tensor failed\n");
              return false);

    ret = CreateAclTensorWithFormat(gradInit, shape, format, &dxDev, &dxTen);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Create gradInput tensor failed\n");
              return false);

    // workspace 查询（对齐 logsoftmax_v2：检查 ret == ACL_SUCCESS）
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    auto nnRet = aclnnLogSoftmaxBackwardGetWorkspaceSize(
        gTen, yTen, dim, dxTen, &workspaceSize, &executor);
    CHECK_RET(nnRet == ACL_SUCCESS,
              LOG_PRINT("aclnnLogSoftmaxBackwardGetWorkspaceSize failed, ret=%d\n", nnRet);
              return false);

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        aclError wret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(wret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed, ret=%d\n", wret);
                  return false);
    }

    // 真正调用算子
    nnRet = aclnnLogSoftmaxBackward(workspace, workspaceSize, executor, stream);
    CHECK_RET(nnRet == ACL_SUCCESS,
              LOG_PRINT("aclnnLogSoftmaxBackward failed, ret=%d\n", nnRet);
              if (workspace) { aclrtFree(workspace); }
              return false);

    // 等待执行结束
    aclError sret = aclrtSynchronizeStream(stream);
    CHECK_RET(sret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed, ret=%d\n", sret);
              if (workspace) { aclrtFree(workspace); }
              return false);

    // 回读结果
    std::vector<float> dxDevice;
    ret = CopyTensorToHost(dxDev, shape, dxDevice);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("CopyTensorToHost failed, ret=%d\n", ret);
              if (workspace) { aclrtFree(workspace); }
              return false);

    // CPU 参考
    std::vector<float> dxRef;
    LogSoftmaxBackwardCpu(gradOutputHost, outputHost, shape, dim, dxRef);

    bool ok = AllClose(dxDevice, dxRef);

    if (workspace) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(gTen);
    aclDestroyTensor(yTen);
    aclDestroyTensor(dxTen);
    aclrtFree(gDev);
    aclrtFree(yDev);
    aclrtFree(dxDev);

    LOG_PRINT("  Case %s result: %s\n\n", name, ok ? "PASS" : "FAIL");
    return ok;
}

int main()
{
    // 1. 初始化 device / stream
    int32_t deviceId = 0;
    aclrtStream stream;
    int ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("Init failed, ret=%d\n", ret);
              return ret);

    bool allPass = true;

    // ===== ND 基础用例 =====
    allPass &= RunSingleCaseFmt("ND_1D_dim0", {8}, 0, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_1D_dim-1", {8}, -1, ACL_FORMAT_ND, stream);

    allPass &= RunSingleCaseFmt("ND_2D_dim0", {4, 5}, 0, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_2D_dim1", {4, 5}, 1, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_2D_dim-1", {4, 5}, -1, ACL_FORMAT_ND, stream);

    allPass &= RunSingleCaseFmt("ND_3D_dim0", {2, 3, 4}, 0, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_3D_dim1", {2, 3, 4}, 1, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_3D_dim2", {2, 3, 4}, 2, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_3D_dim-1", {2, 3, 4}, -1, ACL_FORMAT_ND, stream);

    allPass &= RunSingleCaseFmt("ND_4D_dim0", {2, 3, 4, 5}, 0, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_4D_dim1", {2, 3, 4, 5}, 1, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_4D_dim2", {2, 3, 4, 5}, 2, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_4D_dim3", {2, 3, 4, 5}, 3, ACL_FORMAT_ND, stream);
    allPass &= RunSingleCaseFmt("ND_4D_dim-1", {2, 3, 4, 5}, -1, ACL_FORMAT_ND, stream);

    // ===== NCHW 用例（shape = {N, C, H, W}）=====
    allPass &= RunSingleCaseFmt("NCHW_dimC", {2, 3, 4, 5}, 1, ACL_FORMAT_NCHW, stream);  // 沿 C
    allPass &= RunSingleCaseFmt("NCHW_dimH", {2, 3, 4, 5}, 2, ACL_FORMAT_NCHW, stream);  // 沿 H
    allPass &= RunSingleCaseFmt("NCHW_dimW", {2, 3, 4, 5}, 3, ACL_FORMAT_NCHW, stream);  // 沿 W

    // ===== NHWC 用例（shape = {N, H, W, C}）=====
    allPass &= RunSingleCaseFmt("NHWC_dimC", {2, 4, 5, 3}, 3, ACL_FORMAT_NHWC, stream);  // 沿 C
    allPass &= RunSingleCaseFmt("NHWC_dimH", {2, 4, 5, 3}, 1, ACL_FORMAT_NHWC, stream);  // 沿 H
    allPass &= RunSingleCaseFmt("NHWC_dimW", {2, 4, 5, 3}, 2, ACL_FORMAT_NHWC, stream);  // 沿 W

    // 3. 收尾
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (allPass) {
        LOG_PRINT("All logsoftmax_grad test cases PASS.\n");
        return 0;
    } else {
        LOG_PRINT("Some logsoftmax_grad test cases FAIL.\n");
        return 1;
    }
}
