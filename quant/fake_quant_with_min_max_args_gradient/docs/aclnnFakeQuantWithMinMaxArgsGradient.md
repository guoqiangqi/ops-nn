# aclnnFakeQuantWithMinMaxArgsGradient

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：`FakeQuantWithMinMaxArgs` 的反向梯度算子。根据量化范围 `(min, max, numBits, narrowRange)` 在 host 端完成 Nudge 预计算得到 `(nudgedMin, nudgedMax)`，再在 kernel 端构造 0/1 mask 对上游梯度进行门控。

- 计算公式：

  **Nudge 预计算（host 端，与 FakeQuantWithMinMaxArgs 相同）：**

  $$qMin = narrowRange\ ?\ 1\ :\ 0$$

  $$qMax = 2^{numBits} - 1$$

  $$scale = (max - min) / (qMax - qMin)$$

  $$nudgedZeroPoint = clamp(round(qMin - min / scale),\ qMin,\ qMax)$$

  $$nudgedMin = (qMin - nudgedZeroPoint) \times scale$$

  $$nudgedMax = (qMax - nudgedZeroPoint) \times scale$$

  **梯度计算（kernel 端）：**

  $$mask = \begin{cases} 1, & nudgedMin \le x \le nudgedMax \\ 0, & \text{otherwise} \end{cases}$$

  $$y = gradients \times mask$$

  - 当 `x` 为 NaN 时，`mask = 0`（NaN 比较结果为 false）；当 `gradients` 为 NaN 时，NaN 通过乘法自然传播（IEEE754: NaN × 0/1 = NaN）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用 `aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize` 接口获取入参并根据流程计算所需 workspace 大小，再调用 `aclnnFakeQuantWithMinMaxArgsGradient` 接口执行计算。

```Cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize(
  const aclTensor   *gradients,
  const aclTensor   *x,
  const float       *min,
  const float       *max,
  const int64_t     *numBits,
  const bool        *narrowRange,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgsGradient(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1478px"><colgroup>
    <col style="width: 149px">
    <col style="width: 121px">
    <col style="width: 304px">
    <col style="width: 253px">
    <col style="width: 222px">
    <col style="width: 148px">
    <col style="width: 135px">
    <col style="width: 146px">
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
        <td>gradients</td>
        <td>输入</td>
        <td>公式中的 gradients，上游梯度 Tensor。</td>
        <td>shape 需与 x、out 完全一致。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>公式中的 x，前向输入 Tensor，用于构建 mask。</td>
        <td>shape 需与 gradients、out 完全一致。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>min</td>
        <td>输入</td>
        <td>公式中的 min，量化范围最小值（可选属性指针）。</td>
        <td>必须小于 max；传入 nullptr 时使用默认值 -6.0f。</td>
        <td>FLOAT32（指针，nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>max</td>
        <td>输入</td>
        <td>公式中的 max，量化范围最大值（可选属性指针）。</td>
        <td>必须大于 min；传入 nullptr 时使用默认值 6.0f。</td>
        <td>FLOAT32（指针，nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>numBits</td>
        <td>输入</td>
        <td>公式中的 numBits，量化位宽（可选属性指针）。</td>
        <td>取值范围 [2, 16]；传入 nullptr 时使用默认值 8。</td>
        <td>INT64（指针，nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>narrowRange</td>
        <td>输入</td>
        <td>公式中的 narrowRange，是否使用窄量化范围（可选属性指针）。</td>
        <td>true 时 qMin=1，false 时 qMin=0；传入 nullptr 时使用默认值 false。</td>
        <td>BOOL（指针，nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>公式中的 y，梯度输出。</td>
        <td>shape 需与 x 一致。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在 Device 侧申请的 workspace 大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回 op 执行器，包含了算子计算流程。</td>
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

  <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
  <col style="width: 267px">
  <col style="width: 124px">
  <col style="width: 775px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的 gradients、x 或 out 是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>gradients、x 或 out 的数据类型不为 FLOAT32。</td>
    </tr>
    <tr>
      <td>gradients、x、out 的 shape 不一致。</td>
    </tr>
    <tr>
      <td>min 大于等于 max。</td>
    </tr>
    <tr>
      <td>numBits 不在 [2, 16] 范围内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前芯片架构不是 Ascend 950PR/Ascend 950DT（DAV_3510）。</td>
    </tr>
  </tbody>
  </table>

## aclnnFakeQuantWithMinMaxArgsGradient

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
    <col style="width: 173px">
    <col style="width: 133px">
    <col style="width: 860px">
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
        <td>在 Device 侧申请的 workspace 内存地址。</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在 Device 侧申请的 workspace 大小，由第一段接口 aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize 获取。</td>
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
    </tbody>
    </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 输入 `gradients`、`x` 与输出 `out` 的数据类型仅支持 FLOAT32，shape 必须完全一致。
- `min`、`max`、`numBits`、`narrowRange` 均为可选属性指针，可传入 `nullptr` 使用默认值（-6.0f / 6.0f / 8 / false）；任意组合可混用。
- `min` 必须小于 `max`（在指针展开后的具体值上校验）。
- `numBits` 取值范围为 `[2, 16]`（在指针展开后的具体值上校验）。
- 仅支持 <term>Ascend 950PR/Ascend 950DT</term>；其他产品形态不支持。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fake_quant_with_min_max_args_gradient.h"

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

  std::vector<int64_t> shape = {2, 4};
  void* gradientsDev = nullptr;
  void* xDev = nullptr;
  void* outDev = nullptr;
  aclTensor* gradients = nullptr;
  aclTensor* x = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> gradientsHost(8, 1.0f);
  std::vector<float> xHost = {-7.0f, -3.0f, 0.0f, 1.0f, 2.5f, 5.0f, 6.0f, 8.0f};
  std::vector<float> outHost(8, 0.0f);

  float minVal = -6.0f;
  float maxVal = 6.0f;
  int64_t numBits = 8;
  bool narrowRange = false;

  ret = CreateAclTensor(gradientsHost, shape, &gradientsDev, aclDataType::ACL_FLOAT, &gradients);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(xHost, shape, &xDev, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHost, shape, &outDev, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 用法 A：显式传所有属性指针
  ret = aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize(
      gradients, x, &minVal, &maxVal, &numBits, &narrowRange, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 用法 B（可选）：全部使用默认值
  // ret = aclnnFakeQuantWithMinMaxArgsGradientGetWorkspaceSize(
  //     gradients, x, nullptr, nullptr, nullptr, nullptr, out, &workspaceSize, &executor);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnFakeQuantWithMinMaxArgsGradient(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnFakeQuantWithMinMaxArgsGradient failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDev,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] = %f\n", i, resultData[i]);
  }

  aclDestroyTensor(gradients);
  aclDestroyTensor(x);
  aclDestroyTensor(out);
  aclrtFree(gradientsDev);
  aclrtFree(xDev);
  aclrtFree(outDev);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
