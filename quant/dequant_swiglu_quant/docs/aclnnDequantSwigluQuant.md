# aclnnDequantSwigluQuant

## Supported Products
- Ascend 910B AI Processor
## Prototype
Each operator has [two-phase API](common/two_phase_api.md) calls. First, aclnnDequantSwigluQuantGetWorkspaceSize is called to obtain the workspace size required for computation and the executor that contains the operator computation process. Then, aclnnDequantSwigluQuant is called to perform computation.

- `aclnnStatus aclnnDequantSwigluQuantGetWorkspaceSize(const aclTensor *x, const aclTensor *weightScaleOptional, const aclTensor *activationScaleOptional, const aclTensor *biasOptional, const aclTensor *quantScaleOptional, const aclTensor *quantOffsetOptional, const aclTensor *groupIndexOptional, bool activateLeft, char *quantModeOptional, const aclTensor *yOut, const aclTensor *scaleOut, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnDequantSwigluQuant(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## Function
- Description: Adds dequant and quant operations before and after the Swish gated linear unit activation function to implement DequantSwigluQuant computation of x. 
- Formula: 

$$
dequantOut_i = Dequant(x_i)
$$


$$
swigluOut_i = Swiglu(dequantOut_i)=Swish(A_i)*B_i
$$


$$
out_i = Quant(swigluOut_i)
$$

  where A<sub>i</sub> indicates the first half of dequantOut<sub>i</sub>, and B<sub>i</sub> indicates the second half of dequantOut<sub>i</sub>.

## aclnnDequantSwigluQuantGetWorkspaceSize
- **Parameters**:
  - x (aclTensor*, compute input): input data to be processed, aclTensor on the device. The data type can be FLOAT16, BFLOAT16, or INT32. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. The shape is (N..., H). The last dimension must be a multiple of 2, and the number of dimensions of x must be greater than 1.
  - weightScaleOptional (aclTensor*, compute input): dequantization scale of the weight. The data type is FLOAT. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. The shape supports one dimension. The shape is [H], and the value of H must be the same as the last dimension of x. This parameter is optional, and it can be set to a null pointer.
  - activationScaleOptional (aclTensor*, compute input): dequantization scale of the activation function. The data type is FLOAT. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. The shape is [N..., 1]. The last dimension is 1, and the rest is the same as that of x. This parameter is optional, and it can be set to a null pointer.
  - biasOptional (aclTensor*, compute input): bias of Matmul, which is aclTensor on the device. The data type can be FLOAT, FLOAT16, BFLOAT16, or INT32. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. The shape supports one dimension. The shape is [H], and the value of H must be the same as the last dimension of x. This parameter is optional, and it can be set to a null pointer.
  - quantScaleOptional (aclTensor*, compute input): quantization scale, aclTensor on the device. The data type can be FLOAT or FLOAT16. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. When quantModeOptional is static, the shape is 1-dimensional and the value is 1. The shape is represented as shape[1]. When quantModeOptional is dynamic, the shape is 1-dimensional and the value is half of the last dimension of x. The shape is represented as shape[H/2]. This parameter is optional, and it can be set to a null pointer.
  - quantOffsetOptional (aclTensor*, compute input): quantization offset, aclTensor on the device. The data type can be FLOAT. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. When quantModeOptional is static, the shape is 1-dimensional and the value is 1. The shape is represented as shape[1]. When quantModeOptional is dynamic, the shape is 1-dimensional and the value is half of the last dimension of x. The shape is represented as shape[H/2]. This parameter is optional, and it can be set to a null pointer.
  - groupIndexOptional (aclTensor*, compute input): group_index required for MoE grouping, which is an aclTensor on the device. The data type can be INT32 or INT64. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND. The shape supports 1-dimensional tensors. This parameter is optional, and it can be set to a null pointer.
  - activateLeft (bool, input): specifies whether to perform swiglu activation on the left half of the input. The data type can be bool. If the value is false, activation is performed on the right half of the input.
  - quantModeOptional (char*, input): supports dynamic and static, indicating whether to use dynamic quantization or static quantization. The data type can be string.
  - yOut (aclTensor*, compute output): aclTensor on the device. The data type can be INT8. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND.
  - scaleOut (aclTensor*, compute output): aclTensor on the device. The data type can be FLOAT. [Non-contiguous tensors](common/non_contiguous_tensors.md) are supported. The [data format](common/data_format.md) can be ND.
  - workspaceSize (uint64_t*, output): size of the workspace to be allocated on the device.
  - executor (aclOpExecutor**, output): operator executor, containing the operator computation process.
- **Returns**:
  aclnnStatus: status code. For details, see [aclnn Return Codes](common/aclnn_return_codes.md).

   ```
   The first-phase API implements input parameter verification. The following errors may be thrown:
   161001 (ACLNN_ERR_PARAM_NULLPTR): 1. The input x or yOut is a null pointer.
   161002 (ACLNN_ERR_PARAM_INVALID): 1. The input or output data type is not supported.
                                        2. The input or output parameter dimension is not supported.
                                        3. quantModeOptional is not within the specified range.
   ```


## aclnnDequantSwigluQuant
- **Parameters**:
  - workspace (void \*, input): address of the workspace to be allocated on the device.
  - workspaceSize (uint64_t, input): size of the workspace to be allocated on the device, which is obtained by the first-phase API aclnnDequantSwigluQuantGetWorkspaceSize.
  - executor (aclOpExecutor \*, input): operator executor, containing the operator computation process.
  - stream (aclrtStream, input): AscendCL stream for executing the task.

- **Returns**:
  aclnnStatus: status code. For details, see [aclnn Return Codes](common/aclnn_return_codes.md).


## Constraints
- The last dimension of x must be a multiple of 2, and x must be greater than 1D.
- When quantModeOptional is static, quantScaleOptional and quantOffsetOptional are 1D and the value is 1. When quantModeOptional is dynamic, quantScaleOptional and quantOffsetOptional are 1D and the value is the last dimension of x divided by 2.

## Example
The following example is for reference only. For details, see [Compilation and Running Sample](common/compilation_running_sample.md).

```C++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dequant_swiglu_quant.h"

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
  // (Fixed writing) Initialize AscendCL.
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
  // Call aclrtMalloc to allocate memory on the device.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy the data on the host to the memory on the device.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create an aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Fixed writing) Initialize the device and stream. For details, see the list of external AscendCL APIs.
  // Set the device ID in use.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output based on the API.
  std::vector<int64_t> xShape = {2, 32};
  std::vector<int64_t> scaleShape = {1};
  std::vector<int64_t> offsetShape = {1};
  std::vector<int64_t> outShape = {2, 16};
  std::vector<int64_t> scaleOutShape = {2};
  void* xDeviceAddr = nullptr;
  void* scaleDeviceAddr = nullptr;
  void* offsetDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* scaleOutDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* scale = nullptr;
  aclTensor* offset = nullptr;
  aclTensor* out = nullptr;
  aclTensor* scaleOut = nullptr;
  std::vector<float> xHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
                                    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
  std::vector<float> scaleHostData = {1};
  std::vector<float> offsetHostData = {1};
  std::vector<int8_t> outHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> scaleOutHostData = {0, 0};
  
  // Create an x aclTensor.
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
   // Create a scale aclTensor.
  ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
   // Create an offset aclTensor.
  ret = CreateAclTensor(offsetHostData, offsetShape, &offsetDeviceAddr, aclDataType::ACL_FLOAT, &offset);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create an out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_INT8, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create scaleOut aclTensor.
  ret = CreateAclTensor(scaleOutHostData, scaleOutShape, &scaleOutDeviceAddr, aclDataType::ACL_FLOAT, &scaleOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 3. Call the CANN operator library API, which needs to be replaced with the actual API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnDequantSwigluQuant.
  ret = aclnnDequantSwigluQuantGetWorkspaceSize(x, nullptr, nullptr, nullptr, scale, offset, nullptr, false, "static", out, scaleOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDequantSwigluQuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the computed workspaceSize.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnDequantSwigluQuant.
  ret = aclnnDequantSwigluQuant(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDequantSwigluQuant failed. ERROR: %d\n", ret); return ret);

  // 4. (Fixed writing) Wait until the task execution is complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from the device memory to the host. Modify the configuration based on the API definition.
  auto size = GetShapeSize(outShape);
  std::vector<int8_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
  }
  // 6. Release aclTensor and aclScalar. Modify the configuration based on the API definition.
  aclDestroyTensor(x);
  aclDestroyTensor(scale);
  aclDestroyTensor(offset);
  aclDestroyTensor(out);
  aclDestroyTensor(scaleOut);
  // 7. Release device resources. Modify the configuration based on the API definition.
  aclrtFree(xDeviceAddr);
  aclrtFree(scaleDeviceAddr);
  aclrtFree(offsetDeviceAddr);
  aclrtFree(outDeviceAddr);
  aclrtFree(scaleOutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
