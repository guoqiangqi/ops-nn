# aclnnFusedDenseGelu

## 产品支持情况

<table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 600px">
    <col style="width: 120px">
    </colgroup>
    <thread>
      <tr>
        <th>产品</th>
        <th>是否支持</th>
      </tr></thread>
    <tbody>
      <tr>
        <td><term>Ascend 950PR/Ascend 950DT</term></td>
        <td>×</td>
      </tr>
      <tr>
        <td><term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term></td>
        <td>×</td>
      </tr>
      <tr>
        <td><term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term></td>
        <td>√</td>
      </tr>
  </tbody></table>

## 功能说明

- 接口功能：Dense / Linear 与 GELU 激活组合计算。
- 计算公式：

  $$
  y = GELU(x1 @ x2 + bias)
  $$

  其中 `x1 @ x2` 表示矩阵乘计算，`bias` 为可选偏置输入。根据 `fusedOpType` 的取值，当前支持如下 GELU 模式：

  gelu_tanh 运算：

  $$
  y = gelu\_tanh(x1 @ x2 + bias)
  $$

  gelu_erf 运算：

  $$
  y = gelu\_erf(x1 @ x2 + bias)
  $$

  首版实现采用 ACLNN 组合算子方式，内部复用 `MatMulV3Nd` 与 `Gelu/GeluV2` 基础算子能力，用于完成 Dense + optional bias + GELU 计算模式的统一接口封装和框架接入验证。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnFusedDenseGeluGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnFusedDenseGelu”接口执行计算。

```cpp
aclnnStatus aclnnFusedDenseGeluGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *bias,
  const aclTensor *x3,
  const char      *fusedOpType,
  int8_t           cubeMathType,
  const aclTensor *y,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFusedDenseGelu(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

为适配 MindSpore `ops.Custom` 调用场景，额外提供固定 `gelu_tanh` 模式的两段式接口。该接口内部固定 `fusedOpType` 为 `"gelu_tanh"`，`cubeMathType` 为 `0`，`x3` 为空指针。

```cpp
aclnnStatus aclnnFusedDenseGeluTanhGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *bias,
  const aclTensor *y,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFusedDenseGeluTanh(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnFusedDenseGeluGetWorkspaceSize

- **参数说明：**
  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 330px">
    <col style="width: 212px">
    <col style="width: 100px">
    <col style="width: 190px">
    <col style="width: 145px">
    </colgroup>
    <thread>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度</th>
        <th>非连续</th>
      </tr></thread>
    <tbody>
      <tr>
        <td>x1</td>
        <td>输入</td>
        <td>表示矩阵乘的第一个矩阵，对应公式中的 x1。</td>
        <td><ul><li>数据类型需要与 x2 保持一致。</li><li>常见形状为 [M, K]。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2</td>
        <td>输入</td>
        <td>表示矩阵乘的第二个矩阵，对应公式中的 x2。</td>
        <td><ul><li>数据类型需要与 x1 保持一致。</li><li>常见形状为 [K, N]。</li></ul></td>
        <td>数据类型与 x1 保持一致</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>输入</td>
        <td>表示可选偏置项，对应公式中的 bias。</td>
        <td><ul><li>无 bias 场景可传入空指针。</li><li>存在 bias 时，常见形状为 [N]，需要能够与矩阵乘输出正确广播。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x3</td>
        <td>输入</td>
        <td>预留输入。</td>
        <td><ul><li>首版实现中不参与计算，可传入空指针。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>fusedOpType</td>
        <td>输入</td>
        <td>表示 GELU 计算模式。</td>
        <td><ul><li>当前仅支持 "gelu_tanh" 和 "gelu_erf"。</li></ul></td>
        <td>STRING</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>cubeMathType</td>
        <td>输入</td>
        <td>表示 Cube 单元的计算逻辑，Host 侧的整型。</td>
        <td><ul><li>当前版本支持输入 0。</li><li>0：KEEP_DTYPE，保持输入的数据类型进行计算。</li></ul></td>
        <td>INT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>y</td>
        <td>输出</td>
        <td>表示计算的输出矩阵，对应公式中的 y。</td>
        <td><ul><li>常见形状为 [M, N]。</li><li>数据类型需要与输入推导结果保持一致。</li></ul></td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回用户需要在 Device 侧申请的 workspace 大小。</td>
        <td><ul><li>-</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回 op 执行器，包含了算子计算流程。</td>
        <td><ul><li>-</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景报错：
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <thread>
      <tr>
        <th>返回值</th>
        <th>错误码</th>
        <th>描述</th>
      </tr></thread>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>传入的 x1、x2 或 y 是空指针。</td>
      </tr>
      <tr>
        <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="6">161002</td>
        <td>x1 和 x2 的数据类型不在支持范围内，或二者数据类型不一致。</td>
      </tr>
      <tr>
        <td>x1、x2 或 y 的数据格式不在支持范围内。</td>
      </tr>
      <tr>
        <td>x1 和 x2 的维度不是二维。</td>
      </tr>
      <tr>
        <td>x1 和 x2 的矩阵乘维度不匹配。</td>
      </tr>
      <tr>
        <td>传入的 fusedOpType 不属于 "gelu_tanh"、"gelu_erf" 中的一种。</td>
      </tr>
      <tr>
        <td>传入的 cubeMathType 不是 0。</td>
      </tr>
  </tbody></table>

## aclnnFusedDenseGelu

- **参数说明：**
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <thread>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
      </tr></thread>
    <tbody>
      <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 内存地址。</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 大小，由第一段接口 aclnnFusedDenseGeluGetWorkspaceSize 获取。</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输入</td>
        <td>op 执行器，包含了算子计算流程。</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的 Stream。</td>
      </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## aclnnFusedDenseGeluTanhGetWorkspaceSize

- **参数说明：**

  `aclnnFusedDenseGeluTanhGetWorkspaceSize` 是面向 MindSpore `ops.Custom` 场景提供的固定 `gelu_tanh` 入口。其参数包括 `x1`、`x2`、`bias`、`y`、`workspaceSize` 和 `executor`，含义与 `aclnnFusedDenseGeluGetWorkspaceSize` 中对应参数一致。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## aclnnFusedDenseGeluTanh

- **参数说明：**

  `aclnnFusedDenseGeluTanh` 是固定 `gelu_tanh` 模式的第二段执行接口。其参数包括 `workspace`、`workspaceSize`、`executor` 和 `stream`，含义与 `aclnnFusedDenseGelu` 中对应参数一致。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：
  - <term>Atlas 训练系列产品</term>、<term>Atlas 推理系列产品</term>：aclnnFusedDenseGelu 采用确定性实现。

- 当前支持 `fusedOpType` 取值为 `"gelu_tanh"` 和 `"gelu_erf"`。
- `x1` 和 `x2` 的数据类型需要保持一致。
- `x1` 和 `x2` 需要满足矩阵乘维度约束。
- `bias` 为可选输入；存在时需要能够与矩阵乘输出正确广播。
- `x3` 为预留输入，首版实现中不参与计算，可传入空指针。
- 当前首版实现为 ACLNN 组合算子方式，内部复用 `MatMulV3Nd` 与 `Gelu/GeluV2` 基础算子能力，后续可进一步演进为深度融合 AICore kernel 实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_dense_gelu.h"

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

  std::vector<int64_t> x1Shape = {16, 32};
  std::vector<int64_t> x2Shape = {32, 16};
  std::vector<int64_t> biasShape = {16};
  std::vector<int64_t> yShape = {16, 16};

  void* x1DeviceAddr = nullptr;
  void* x2DeviceAddr = nullptr;
  void* biasDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;

  aclTensor* x1 = nullptr;
  aclTensor* x2 = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* y = nullptr;

  std::vector<float> x1HostData(512, 1);
  std::vector<float> x2HostData(512, 1);
  std::vector<float> biasHostData(16, 1);
  std::vector<float> yHostData(256, 0);

  ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(biasHostData, biasShape, &biasDeviceAddr, aclDataType::ACL_FLOAT16, &bias);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  int8_t cubeMathType = 0;
  const char* fusedOpType = "gelu_tanh";
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  ret = aclnnFusedDenseGeluGetWorkspaceSize(x1, x2, bias, nullptr, fusedOpType, cubeMathType, y,
                                            &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedDenseGeluGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnFusedDenseGelu(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedDenseGelu failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(yShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  aclDestroyTensor(x1);
  aclDestroyTensor(x2);
  aclDestroyTensor(bias);
  aclDestroyTensor(y);

  aclrtFree(x1DeviceAddr);
  aclrtFree(x2DeviceAddr);
  aclrtFree(biasDeviceAddr);
  aclrtFree(yDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
