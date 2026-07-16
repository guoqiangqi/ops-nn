# aclnnSmoothL1LossGrad

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/loss/smooth_l1_loss_grad)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：计算SmoothL1Loss在`reduction='none'`语义下对预测值predict的梯度，并与上游梯度gradOutput相乘输出。为逐元素运算，无归约（mean/sum归约由前向SmoothL1Loss承担）。
- 计算公式：

  $$
  gradient = clamp\left(\frac{predict - label}{sigma}, -1, 1\right) \times gradOutput
  $$

  其中sigma等价于PyTorch `smooth_l1_loss`的`beta`参数。当差值`predict - label = 0`时gradient = 0。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSmoothL1LossGradGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSmoothL1LossGrad"接口执行计算。

```cpp
aclnnStatus aclnnSmoothL1LossGradGetWorkspaceSize(
    const aclTensor* predict,
    const aclTensor* label,
    const aclTensor* gradOutput,
    double            sigma,
    aclTensor*        gradient,
    uint64_t*         workspaceSize,
    aclOpExecutor**   executor)
```

```cpp
aclnnStatus aclnnSmoothL1LossGrad(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnSmoothL1LossGradGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 120px">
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
      <td>predict（aclTensor*）</td>
      <td>输入</td>
      <td>预测值，对应公式中predict。</td>
      <td><li>支持空Tensor。</li><li>数据类型需与label、gradOutput一致。</li><li>shape需与label、gradOutput一致。</li></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>label（aclTensor*）</td>
      <td>输入</td>
      <td>目标值，对应公式中label。</td>
      <td><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape与predict保持一致。</li></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradOutput（aclTensor*）</td>
      <td>输入</td>
      <td>上游梯度，对应公式中gradOutput。</td>
      <td><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape与predict保持一致。</li></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sigma（double）</td>
      <td>输入</td>
      <td>Smooth L1平滑阈值，对应公式中sigma，等价PyTorch的beta。</td>
      <td>取值需大于0，默认1.0。不支持sigma≤0降级为L1的语义。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradient（aclTensor*）</td>
      <td>输出</td>
      <td>输出梯度，对应公式中gradient。</td>
      <td><li>支持空Tensor。</li><li>数据类型需与predict一致。</li><li>shape需与predict一致。</li></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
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
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>predict、label、gradOutput、gradient存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>predict、label或gradOutput的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>predict、label、gradOutput的数据类型不一致。</td>
    </tr>
    <tr>
      <td>predict、label、gradOutput、gradient的shape不一致。</td>
    </tr>
    <tr>
      <td>sigma取值不大于0。</td>
    </tr>
  </tbody></table>

## aclnnSmoothL1LossGrad

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSmoothL1LossGradGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
    - aclnnSmoothL1LossGrad默认确定性实现。
- predict、label、gradOutput三者的数据类型必须一致，且均为FLOAT16、FLOAT、BFLOAT16之一；gradient的数据类型与predict一致。
- predict、label、gradOutput、gradient四者的shape必须一致（当前不支持broadcast），支持0-8维。
- sigma取值必须大于0（默认1.0），不实现sigma≤0降级为L1 Loss backward的语义。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_smooth_l1_loss_grad.h"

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
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> predictShape = {8};
  std::vector<int64_t> labelShape = {8};
  std::vector<int64_t> gradOutputShape = {8};
  std::vector<int64_t> gradientShape = {8};
  double sigma = 1.0;
  void* predictDeviceAddr = nullptr;
  void* labelDeviceAddr = nullptr;
  void* gradOutputDeviceAddr = nullptr;
  void* gradientDeviceAddr = nullptr;
  aclTensor* predict = nullptr;
  aclTensor* label = nullptr;
  aclTensor* gradOutput = nullptr;
  aclTensor* gradient = nullptr;
  std::vector<float> predictHostData = {2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, 5.0};
  std::vector<float> labelHostData =   {0.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0, 0.0};
  std::vector<float> gradOutputHostData =    {1.0, 1.0, 1.0, 1.0,  1.0,  1.0,  1.0, 1.0};
  std::vector<float> gradientHostData(8, 0);
  ret = CreateAclTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predict);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(labelHostData, labelShape, &labelDeviceAddr, aclDataType::ACL_FLOAT, &label);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gradientHostData, gradientShape, &gradientDeviceAddr, aclDataType::ACL_FLOAT, &gradient);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSmoothL1LossGradGetWorkspaceSize(predict, label, gradOutput, sigma, gradient, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSmoothL1LossGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnSmoothL1LossGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSmoothL1LossGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(gradientShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradientDeviceAddr,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  aclDestroyTensor(predict);
  aclDestroyTensor(label);
  aclDestroyTensor(gradOutput);
  aclDestroyTensor(gradient);
  aclrtFree(predictDeviceAddr);
  aclrtFree(labelDeviceAddr);
  aclrtFree(gradOutputDeviceAddr);
  aclrtFree(gradientDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
