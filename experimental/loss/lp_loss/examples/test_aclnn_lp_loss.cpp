#include <iostream>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_lp_loss.h"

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
  // 固定写法，资源初始化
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
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  if (*tensor == nullptr) {
    LOG_PRINT("aclCreateTensor returned nullptr.\n");
    return -1;
  }
  return 0;
}

static void ComputeExpected(const std::vector<float>& predictHostData,
                            const std::vector<float>& labelHostData,
                            const char* reduction,
                            std::vector<float>& expected) {
  expected.resize(predictHostData.size());
  float sum = 0.0f;
  for (size_t i = 0; i < predictHostData.size(); ++i) {
    float diff = predictHostData[i] - labelHostData[i];
    float val = diff < 0.0f ? -diff : diff;
    expected[i] = val;
    sum += val;
  }
  if (strcmp(reduction, "none") != 0) {
    expected.resize(1);
    if (strcmp(reduction, "mean") == 0) {
      expected[0] = (predictHostData.size() > 0) ? (sum / static_cast<float>(predictHostData.size())) : 0.0f;
    } else { // sum
      expected[0] = sum;
    }
  }
}

static int RunLpLossCase(aclrtStream stream, const char* reduction) {
  std::vector<int64_t> inputShape = {2, 2};
  void* predictDeviceAddr = nullptr;
  void* labelDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* predict = nullptr;
  aclTensor* label = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> predictHostData = {0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<float> labelHostData = {2.0f, 0.5f, 2.0f, 2.5f};

  int64_t p = 1;

  std::vector<int64_t> outShape;
  if (strcmp(reduction, "none") == 0) {
    outShape = inputShape;
  } else {
    outShape = {1};
  }
  std::vector<float> outHostData(GetShapeSize(outShape), 0.0f);

  std::vector<float> expected;
  ComputeExpected(predictHostData, labelHostData, reduction, expected);
  for (size_t i = 0; i < expected.size(); ++i) {
    LOG_PRINT("expected[%zu] (%s) = %f\n", i, reduction, expected[i]);
  }

  auto ret = CreateAclTensor(predictHostData, inputShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predict);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(labelHostData, inputShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &label);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnLpLossGetWorkspaceSize(predict, label, p, const_cast<char*>(reduction), out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpLossGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  if (strcmp(reduction, "none") != 0) {
    auto size = GetShapeSize(outShape) * sizeof(float);
    ret = aclrtMemset(outDeviceAddr, size, 0, size);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnLpLoss(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpLoss failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("aclnnLpLoss result[%ld] (%s) is: %f\n", i, reduction, resultData[i]);
  }

  aclDestroyTensor(predict);
  aclDestroyTensor(label);
  aclDestroyTensor(out);
  aclrtFree(predictDeviceAddr);
  aclrtFree(labelDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("\n==== Run case: reduction=none ====\n");
  ret = RunLpLossCase(stream, "none");
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  LOG_PRINT("\n==== Run case: reduction=mean ====\n");
  ret = RunLpLossCase(stream, "mean");
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}