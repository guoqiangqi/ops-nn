# aclnnSigmoidCrossEntropyWithLogitsGrad

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- **接口功能**：完成`SigmoidCrossEntropyWithLogits`（二分类/多标签sigmoid+BCE合并损失）的反向计算，输出logits的梯度。计算公式为`dx = (sigmoid(predict) - target) * dout`，对应PyTorch `BCEWithLogitsLoss.backward`与TensorFlow `tf.nn.sigmoid_cross_entropy_with_logits`的基础反向语义。
- **使用场景**：图像多标签分类、目标检测classification head、NLP多标签文本分类、推荐系统CTR模型、医学影像分割等任意BCE-with-logits损失函数的反向梯度计算。
- **计算公式**：

  设x为logits、z为target、dout为上游梯度、sigmoid(·)为sigmoid，则：

  ```
  dx = (sigmoid(x) - z) * dout
  ```

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSigmoidCrossEntropyWithLogitsGrad"接口执行计算。

```Cpp
aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize(
  const aclTensor  *predict,
  const aclTensor  *target,
  const aclTensor  *dout,
  aclTensor        *gradient,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGrad(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>表示前向sigmoid的logits输入x，对应公式中predict。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与target/dout/gradient必须一致。</li><li>shape与target必须一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>target（aclTensor*）</td>
      <td>输入</td>
      <td>表示标签z，对应公式中target。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape与predict一致。</li></ul></td>
      <td>数据类型与predict保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dout（aclTensor*）</td>
      <td>输入</td>
      <td>表示上游梯度grad_loss，对应公式中dout。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape需要与predict满足broadcast关系。</li></ul></td>
      <td>数据类型与predict保持一致。</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradient（aclTensor*）</td>
      <td>输出</td>
      <td>表示logits的梯度dx，对应公式中gradient。</td>
      <td><ul><li>不支持空Tensor写入。</li><li>数据类型与predict保持一致。</li><li>shape与predict一致。</li></ul></td>
      <td>数据类型与predict保持一致。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>predict、target、dout或gradient存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>predict、target、dout或gradient的数据类型不在支持的范围之内（FLOAT、FLOAT16、BFLOAT16）。</td>
    </tr>
    <tr>
      <td>predict、target、dout、gradient之间的数据类型不一致。</td>
    </tr>
    <tr>
      <td>predict/target/gradient的shape不一致，或shape维度超过8，或dout与predict不满足broadcast规则。</td>
    </tr>
  </tbody></table>

## aclnnSigmoidCrossEntropyWithLogitsGrad

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnSigmoidCrossEntropyWithLogitsGrad默认确定性实现（element-wise算子，无并行归约，结果与计算顺序无关）。
- **数据类型一致性**：predict/target/dout/gradient的数据类型必须完全一致；不一致返回`ACLNN_ERR_PARAM_INVALID`。
- **中间精度策略**：FP16/BF16输入在kernel内部强制走FP16/BF16→FP32→FP16/BF16中间精度路径以防止`exp/sigmoid`数值溢出（OpDef已声明`PrecisionReduceFlag(true)`）。
- **空Tensor/0-D标量**：均支持。
- **数值上下溢**：FP16 sigmoid在`|x| > 11.09`即饱和；FP16上界65504。kernel已通过FP32中间精度保证`|x|`较大时`dx`仍为finite值（NaN/Inf按IEEE 754传播）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_cross_entropy_with_logits_grad.h"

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

  std::vector<int64_t> predictShape = {2, 2};
  std::vector<int64_t> targetShape = {2, 2};
  std::vector<int64_t> doutShape = {2, 2};
  std::vector<int64_t> gradientShape = {2, 2};
  void* predictDeviceAddr = nullptr;
  void* targetDeviceAddr = nullptr;
  void* doutDeviceAddr = nullptr;
  void* gradientDeviceAddr = nullptr;
  aclTensor* predict = nullptr;
  aclTensor* target = nullptr;
  aclTensor* dout = nullptr;
  aclTensor* gradient = nullptr;
  std::vector<float> predictHostData = {0, 1, 2, 3};
  std::vector<float> targetHostData = {0.1, 0.1, 0.1, 0.1};
  std::vector<float> doutHostData = {1, 1, 1, 1};
  std::vector<float> gradientHostData = {0, 0, 0, 0};

  ret = CreateAclTensor(predictHostData, predictShape, &predictDeviceAddr, aclDataType::ACL_FLOAT, &predict);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &target);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(doutHostData, doutShape, &doutDeviceAddr, aclDataType::ACL_FLOAT, &dout);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gradientHostData, gradientShape, &gradientDeviceAddr, aclDataType::ACL_FLOAT, &gradient);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize(predict, target, dout, gradient, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnSigmoidCrossEntropyWithLogitsGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidCrossEntropyWithLogitsGrad failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(gradientShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradientDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  aclDestroyTensor(predict);
  aclDestroyTensor(target);
  aclDestroyTensor(dout);
  aclDestroyTensor(gradient);
  aclrtFree(predictDeviceAddr);
  aclrtFree(targetDeviceAddr);
  aclrtFree(doutDeviceAddr);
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
