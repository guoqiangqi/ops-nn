# aclnnBnInferGrad

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/bn_infer_grad)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：计算BatchNorm在推理模式下输入数据关于损失函数的梯度，等价于PyTorch `batch_norm_backward(..., training=false, ...)` 中 `grad_input` 的子计算。

- 计算公式：

  $$
  x\_backprop = grads \times scale \times \frac{1}{\sqrt{batch\_variance + \epsilon}}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnBnInferGradGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnBnInferGrad”接口执行计算。

```Cpp
aclnnStatus aclnnBnInferGradGetWorkspaceSize(
  const aclTensor* grads,
  const aclTensor* scale,
  const aclTensor* batchVariance,
  float            epsilon,
  int64_t          formatMode,
  aclTensor*       xBackprop,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnBnInferGrad(
  void*            workspace,
  uint64_t         workspaceSize,
  aclOpExecutor*   executor,
  aclrtStream      stream)
```

## aclnnBnInferGradGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1390px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 220px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>grads（aclTensor*）</td>
      <td>输入</td>
      <td>上游梯度张量，公式中的grads。</td>
      <td>支持空Tensor。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0</td>
      <td>4-5</td>
      <td>√</td>
    </tr>
      <tr>
      <td>scale（aclTensor*）</td>
      <td>输入</td>
      <td>BatchNorm缩放参数gamma，公式中的scale。</td>
      <td><ul><li>长度需等于grads通道维C。</li><li>NC1HWC0格式下shape为(1, C1, 1, 1, C0)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND、NCHW、NHWC、NC1HWC0</td>
      <td>1或5</td>
      <td>√</td>
    </tr>
      <tr>
      <td>batchVariance（aclTensor*）</td>
      <td>输入</td>
      <td>推理阶段BatchNorm方差，公式中的batch_variance。</td>
      <td><ul><li>长度需等于grads通道维C。</li><li>NC1HWC0格式下shape为(1, C1, 1, 1, C0)。</li><li>shape需与scale一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND、NCHW、NHWC、NC1HWC0</td>
      <td>1或5</td>
      <td>√</td>
    </tr>
      <tr>
      <td>epsilon（float）</td>
      <td>输入</td>
      <td>防除零常数，公式中的ε。</td>
      <td>默认值为0.0001。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>formatMode（int64_t）</td>
      <td>输入</td>
      <td>数据排布模式：0=NCHW，1=NHWC，2=NC1HWC0。</td>
      <td>默认值为0。须与grads实际layout一致，否则channel维度计算错位。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>xBackprop（aclTensor*）</td>
      <td>输出</td>
      <td>BnInferGrad计算的出参。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需要与grads一致。</li><li>dtype需要与grads一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0</td>
      <td>4-5</td>
      <td>√</td>
    </tr>
      <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的grads、scale、batchVariance或xBackprop是空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>grads、scale、batchVariance或xBackprop的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>scale或batchVariance的dtype不是FLOAT。</td>
    </tr>
    <tr>
      <td>xBackprop与grads的dtype或shape不一致。</td>
    </tr>
    <tr>
      <td>scale与batchVariance的shape不一致。</td>
    </tr>
    <tr>
      <td>scale或batchVariance的长度与grads通道维C不一致。</td>
    </tr>
    <tr>
      <td>grads的维数不为4或5。</td>
    </tr>
  </tbody></table>

## aclnnBnInferGrad

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnBnInferGradGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - aclnnBnInferGrad默认确定性实现。
- FP16/BF16输入在Kernel内部提升为FP32计算后再转回原类型，以保证精度。
- formatMode须与grads实际数据排布保持一致：NHWC数据须显式设置formatMode=1，否则将按NCHW解析导致结果错位。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_bn_infer_grad.h"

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
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> gradsShape = {2, 4, 3, 3};
  std::vector<int64_t> scaleShape = {4};
  std::vector<int64_t> varianceShape = {4};
  std::vector<int64_t> outShape = {2, 4, 3, 3};
  void* gradsDeviceAddr = nullptr;
  void* scaleDeviceAddr = nullptr;
  void* varianceDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* grads = nullptr;
  aclTensor* scale = nullptr;
  aclTensor* batchVariance = nullptr;
  aclTensor* xBackprop = nullptr;
  std::vector<float> gradsHostData(2 * 4 * 3 * 3, 1.0f);
  std::vector<float> scaleHostData = {1.0f, 1.0f, 1.0f, 1.0f};
  std::vector<float> varianceHostData = {0.5f, 0.5f, 0.5f, 0.5f};
  std::vector<float> outHostData(2 * 4 * 3 * 3, 0.0f);
  float epsilon = 1e-4f;
  int64_t formatMode = 0;  // 0=NCHW

  // 创建grads aclTensor
  ret = CreateAclTensor(gradsHostData, gradsShape, &gradsDeviceAddr, aclDataType::ACL_FLOAT, &grads);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建scale aclTensor
  ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建batchVariance aclTensor
  ret = CreateAclTensor(varianceHostData, varianceShape, &varianceDeviceAddr, aclDataType::ACL_FLOAT, &batchVariance);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建xBackprop aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &xBackprop);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnBnInferGrad第一段接口
  ret = aclnnBnInferGradGetWorkspaceSize(grads, scale, batchVariance, epsilon, formatMode, xBackprop,
                                         &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBnInferGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnBnInferGrad第二段接口
  ret = aclnnBnInferGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBnInferGrad failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(grads);
  aclDestroyTensor(scale);
  aclDestroyTensor(batchVariance);
  aclDestroyTensor(xBackprop);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(gradsDeviceAddr);
  aclrtFree(scaleDeviceAddr);
  aclrtFree(varianceDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
