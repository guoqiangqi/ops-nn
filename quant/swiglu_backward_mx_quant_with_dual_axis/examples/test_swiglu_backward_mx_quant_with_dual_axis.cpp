#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_backward_mx_quant_with_dual_axis.h"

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
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. device/stream 初始化
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出
  // x shape: [M, 2N] = [64, 256], yGrad shape: [M, N] = [64, 128]
  // 反向输出 y1_out/y2_out shape: [M, 2N] = [64, 256] (concat(gradA, gradB) 的量化结果)
  constexpr int64_t M = 64;
  constexpr int64_t TWO_N = 256;
  constexpr int64_t N = TWO_N / 2;  // 128

  std::vector<int64_t> xShape = {M, TWO_N};
  std::vector<int64_t> yGradShape = {M, N};
  std::vector<int64_t> groupIndexShape = {1};
  std::vector<int64_t> y1OutShape = {M, TWO_N};
  std::vector<int64_t> y2OutShape = {M, TWO_N};
  // mxscale1 shape: [M, ceil(2N/32), 2] = [64, 8, 2] (axis=-1, 每32个元素一个scale, 交织存储)
  std::vector<int64_t> mxscale1OutShape = {M, (TWO_N + 31) / 32, 2};
  // mxscale2 shape: [ceil(M/32) + G, 2N, 2] = [2 + 1, 256, 2] = [3, 256, 2]
  std::vector<int64_t> mxscale2OutShape = {(M + 31) / 32 + 1, TWO_N, 2};

  void* xDeviceAddr = nullptr;
  void* yGradDeviceAddr = nullptr;
  void* groupIndexDeviceAddr = nullptr;
  void* y1OutDeviceAddr = nullptr;
  void* mxscale1OutDeviceAddr = nullptr;
  void* y2OutDeviceAddr = nullptr;
  void* mxscale2OutDeviceAddr = nullptr;

  aclTensor* x = nullptr;
  aclTensor* yGrad = nullptr;
  aclTensor* groupIndex = nullptr;
  aclTensor* y1Out = nullptr;
  aclTensor* mxscale1Out = nullptr;
  aclTensor* y2Out = nullptr;
  aclTensor* mxscale2Out = nullptr;

  // 输入数据初始化（BF16）
  std::vector<uint16_t> xHostData(M * TWO_N, 0);
  for (int64_t i = 0; i < M * TWO_N; i++) {
    xHostData[i] = static_cast<uint16_t>(i % 100);
  }
  std::vector<uint16_t> yGradHostData(M * N, 0);
  for (int64_t i = 0; i < M * N; i++) {
    yGradHostData[i] = static_cast<uint16_t>(i % 50);
  }
  std::vector<int64_t> groupIndexHostData = {M};
  std::vector<uint8_t> y1OutHostData(GetShapeSize(y1OutShape), 0);
  std::vector<uint8_t> y2OutHostData(GetShapeSize(y2OutShape), 0);
  std::vector<uint8_t> mxscale1OutHostData(GetShapeSize(mxscale1OutShape), 0);
  std::vector<uint8_t> mxscale2OutHostData(GetShapeSize(mxscale2OutShape), 0);

  bool activateLeft = true;
  int64_t dstType = 36;  // FLOAT8_E4M3FN
  int64_t scaleAlg = 1;  // cuBLAS
  double maxDtypeValue = 0.0;

  // 创建 aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yGradHostData, yGradShape, &yGradDeviceAddr, aclDataType::ACL_BF16, &yGrad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(groupIndexHostData, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT64, &groupIndex);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(y1OutHostData, y1OutShape, &y1OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y1Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(mxscale1OutHostData, mxscale1OutShape, &mxscale1OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale1Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(y2OutHostData, y2OutShape, &y2OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y2Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(mxscale2OutHostData, mxscale2OutShape, &mxscale2OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale2Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用 aclnn 接口
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSwigluBackwardMxQuantWithDualAxisGetWorkspaceSize(x, yGrad, groupIndex, activateLeft, "rint",
      scaleAlg, dstType, maxDtypeValue, y1Out, mxscale1Out, y2Out, mxscale2Out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluBackwardMxQuantWithDualAxisGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnSwigluBackwardMxQuantWithDualAxis(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluBackwardMxQuantWithDualAxis failed. ERROR: %d\n", ret); return ret);

  // 4. 同步等待
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出
  auto size = GetShapeSize(y1OutShape);
  std::vector<uint8_t> y1ResultData(size, 0);
  ret = aclrtMemcpy(y1ResultData.data(), size, y1OutDeviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y1Out from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < 10 && i < size; i++) {
    LOG_PRINT("y1Out[%ld] is: %d\n", i, y1ResultData[i]);
  }

  size = GetShapeSize(y2OutShape);
  std::vector<uint8_t> y2ResultData(size, 0);
  ret = aclrtMemcpy(y2ResultData.data(), size, y2OutDeviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y2Out from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < 10 && i < size; i++) {
    LOG_PRINT("y2Out[%ld] is: %d\n", i, y2ResultData[i]);
  }

  // 6. 释放资源
  aclDestroyTensor(x);
  aclDestroyTensor(yGrad);
  aclDestroyTensor(groupIndex);
  aclDestroyTensor(y1Out);
  aclDestroyTensor(mxscale1Out);
  aclDestroyTensor(y2Out);
  aclDestroyTensor(mxscale2Out);
  aclrtFree(xDeviceAddr);
  aclrtFree(yGradDeviceAddr);
  aclrtFree(groupIndexDeviceAddr);
  aclrtFree(y1OutDeviceAddr);
  aclrtFree(mxscale1OutDeviceAddr);
  aclrtFree(y2OutDeviceAddr);
  aclrtFree(mxscale2OutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
