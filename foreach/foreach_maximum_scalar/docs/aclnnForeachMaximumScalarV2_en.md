# aclnnForeachMaximumScalarV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-20T23:54:09.006Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Performs element-wise comparison between the tensor list and the scalar value, and computes the maximum value of each element. Compared with [aclnnForeachMaximumScalar](aclnnForeachMaximumScalar.md), this API changes the structure type of the input parameter scalar from aclTensor to aclScalar. Select an appropriate API based on your actual requirements.
- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \max(x_i, \text{scalar}) (i=0,1,...n-1)
  $$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). Call the "aclnnForeachMaximumScalarV2GetWorkspaceSize" API to obtain the workspace size required for computation and the executor containing the operator computation flow. Then call the "aclnnForeachMaximumScalarV2" API to execute the computation.

```Cpp
aclnnStatus aclnnForeachMaximumScalarV2GetWorkspaceSize(
  const aclTensorList *x,
  const aclScalar     *scalar,
  aclTensorList       *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```Cpp
aclnnStatus aclnnForeachMaximumScalarV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachMaximumScalarV2GetWorkspaceSize

- **Parameters**
  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 271px">
    <col style="width: 330px">
    <col style="width: 223px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 145px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
        <th>Instruction</th>
        <th>Data Type</th>
        <th>Data Format</th>
        <th>Dimension (shape)</th>
        <th>Non-contiguous Tensor</th>
      </tr></thead>
    <tbody>
    <tr>
      <td>x (aclTensorList*)</td>
      <td>Input</td>
      <td>Input tensor list that represents the maximum value operation. Corresponds to `x` in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>All tensors in this parameter must have the same data type.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalar (aclScalar*)</td>
      <td>Input</td>
      <td>Input scalar that represents the maximum value operation. Corresponds to `scalar` in the formula.</td>
      <td>Has a specific correspondence with the data type of input parameter `x`, and the values do not exceed the value range of the data type corresponding to input parameter `x`:
      <ul><li>If the data type of `x` is FLOAT32 or BFLOAT16, the supported data types are FLOAT32 and DOUBLE.</li>
      <li>If the data type of `x` is FLOAT16, the supported data types are FLOAT16 and DOUBLE.</li>
      <li>If the data type of `x` is INT32, the supported data types are INT32 and INT64.</li></ul></td>
      <td>FLOAT32, FLOAT16, INT32, DOUBLE, INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensorList*)</td>
      <td>Output</td>
      <td>Output tensor list that represents the maximum value operation, corresponding to `y` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>All tensors in this parameter have the same data type.</li><li>The list has the same number of tensors as `x`. Each output has the same data type, data format and complete shape as the corresponding input.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor containing the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>One of x, scalar or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data types of x, scalar, and out are not within the supported range.</td>
    </tr>
    <tr>
      <td>The data types of x and out are inconsistent.</td></tr>
    <tr><td>The shapes of x and out do not meet the constraints.</td></tr>
    <tr><td>The data types of tensors in x or out are inconsistent.</td></tr>
    <tr><td>The dimensions of tensors in x or out exceed 8.</td>
    </tr>
  </tbody></table>

## aclnnForeachMaximumScalarV2

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained by the first-phase API aclnnForeachMaximumScalarV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor that contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for task execution.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- On Ascend 950PR&950DT products, the input tensor list contains at most 256 tensors.

- Deterministic computation:
  - aclnnForeachMaximumScalarV2 defaults to a deterministic implementation.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_maximum_scalar_v2.h"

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

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据复制到device侧内存上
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
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return 1);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> selfShape1 = {2, 3};
    std::vector<int64_t> selfShape2 = {1, 3};
    std::vector<int64_t> outShape1 = {2, 3};
    std::vector<int64_t> outShape2 = {1, 3};
    void* input1DeviceAddr = nullptr;
    void* input2DeviceAddr = nullptr;
    void* out1DeviceAddr = nullptr;
    void* out2DeviceAddr = nullptr;
    aclTensor* input1 = nullptr;
    aclTensor* input2 = nullptr;
    aclScalar* alpha = nullptr;
    aclTensor* out1 = nullptr;
    aclTensor* out2 = nullptr;
    std::vector<float> input1HostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> input2HostData = {7, 8, 9};
    std::vector<float> out1HostData(6, 0);
    std::vector<float> out2HostData(3, 0);
    float alphaValue = 5.2f;
    aclTensorList* tensorListInput = nullptr;
    aclTensorList* tensorListOutput = nullptr;
    void* workspaceAddr = nullptr;
    aclOpExecutor* executor = nullptr;
    auto run = [&]() -> int {
        // 创建input1 aclTensor
        ret = CreateAclTensor(input1HostData, selfShape1, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        // 创建input2 aclTensor
        ret = CreateAclTensor(input2HostData, selfShape2, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        // 创建alpha aclScalar
        alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
        CHECK_RET(alpha != nullptr, LOG_PRINT("aclCreateScalar failed.\n"); return 1);
        // 创建out1 aclTensor
        ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        // 创建out2 aclTensor
        ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        std::vector<aclTensor*> tempInput{input1, input2};
        tensorListInput = aclCreateTensorList(tempInput.data(), tempInput.size());
        CHECK_RET(tensorListInput != nullptr, LOG_PRINT("aclCreateTensorList input failed.\n"); return 1);
        std::vector<aclTensor*> tempOutput{out1, out2};
        tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());
        CHECK_RET(tensorListOutput != nullptr, LOG_PRINT("aclCreateTensorList output failed.\n"); return 1);

        // 3. 调用CANN算子库API，需要修改为具体的API名称
        uint64_t workspaceSize = 0;
        // 调用aclnnForeachMaximumScalarV2第一段接口
        ret = aclnnForeachMaximumScalarV2GetWorkspaceSize(tensorListInput, alpha, tensorListOutput, &workspaceSize,
                                                          &executor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachMaximumScalarV2GetWorkspaceSize failed. ERROR: %d\n", ret);
                  return ret);
        // 根据第一段接口计算出的workspaceSize申请device内存
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        }
        // 调用aclnnForeachMaximumScalarV2第二段接口
        ret = aclnnForeachMaximumScalarV2(workspaceAddr, workspaceSize, executor, stream);
        executor = nullptr; // The second-stage call consumes the executor.
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachMaximumScalarV2 failed. ERROR: %d\n", ret); return ret);

        // 4. （固定写法）同步等待任务执行结束
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

        // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
        auto size = GetShapeSize(outShape1);
        std::vector<float> out1Data(size, 0);
        ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                          size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                  return ret);
        for (int64_t i = 0; i < size; i++) {
            LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
        }

        size = GetShapeSize(outShape2);
        std::vector<float> out2Data(size, 0);
        ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                          size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
                  return ret);
        for (int64_t i = 0; i < size; i++) {
            LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
        }

        return ACL_SUCCESS;
    };
    ret = run();
    // Keep the first failure while attempting every cleanup operation.
    auto cleanup = [&](int status, const char* operation) {
        if (status != ACL_SUCCESS) {
            LOG_PRINT("%s failed. ERROR: %d\n", operation, status);
            if (ret == ACL_SUCCESS) {
                ret = status;
            }
        }
    };
    cleanup(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    if (executor != nullptr) {
        cleanup(aclDestroyAclOpExecutor(executor), "aclDestroyAclOpExecutor");
    }
    // A successfully created TensorList owns its tensor descriptors.
    if (tensorListInput != nullptr) {
        cleanup(aclDestroyTensorList(tensorListInput), "aclDestroyTensorList input");
    } else {
        cleanup(aclDestroyTensor(input1), "aclDestroyTensor input1");
        cleanup(aclDestroyTensor(input2), "aclDestroyTensor input2");
    }
    if (tensorListOutput != nullptr) {
        cleanup(aclDestroyTensorList(tensorListOutput), "aclDestroyTensorList output");
    } else {
        cleanup(aclDestroyTensor(out1), "aclDestroyTensor out1");
        cleanup(aclDestroyTensor(out2), "aclDestroyTensor out2");
    }
    cleanup(aclDestroyScalar(alpha), "aclDestroyScalar");
    for (auto address : {input1DeviceAddr, input2DeviceAddr, out1DeviceAddr, out2DeviceAddr, workspaceAddr}) {
        if (address != nullptr) {
            cleanup(aclrtFree(address), "aclrtFree");
        }
    }
    cleanup(aclrtDestroyStream(stream), "aclrtDestroyStream");
    cleanup(aclrtResetDevice(deviceId), "aclrtResetDevice");
    cleanup(aclFinalize(), "aclFinalize");
    return ret;
}
```
