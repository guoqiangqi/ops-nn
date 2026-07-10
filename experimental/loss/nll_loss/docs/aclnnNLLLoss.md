# aclnnNLLLoss

本接口为 `experimental/loss/nll_loss` 实验算子（ascend910b 原生 AscendC 实现）对外的 aclnn 调用入口。

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>（ascend910b） | √ |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 本实验算子仅声明并构建了 `AddConfig("ascend910b")` 的 AICore kernel，故仅在 Atlas A2（ascend910b）上受支持。

## 功能说明

- 接口功能：计算负对数似然损失（Negative Log-Likelihood Loss）值。

- 计算公式：

  当 `reduction` 为 `none` 时，

  $$
  \ell(x, y) = L = \{l_1,\dots,l_N\}^\top, \quad
  l_n = - w_{y_n} x_{n,y_n}, \quad
  w_{c} = \text{weight}[c] \cdot \mathbb{1}\{c \not= \text{ignoreIndex}\},
  $$

  其中 $x$ 是 self，$y$ 是 target，$w$ 是 weight，$N$ 是 batch 大小。若 `reduction` 不是 `none`，则：

  $$
  \ell(x, y) = \begin{cases}
      \dfrac{1}{\sum_{n=1}^N w_{y_n}} \sum_{n=1}^N l_n, & \text{if reduction} = \text{`mean'}\\
      \sum_{n=1}^N l_n, & \text{if reduction} = \text{`sum'}
  \end{cases}
  $$

  $$
  totalWeight = \sum_{n=1}^N w_{y_n}
  $$

  说明：`target` 等于 `ignoreIndex` 的样本不计入损失与 `totalWeight`；当 `reduction=mean` 且 `totalWeight=0`（全部样本被忽略）时，结果对齐 torch 取 0。

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnNLLLossGetWorkspaceSize` 接口获取计算所需 workspace 大小以及包含算子计算流程的执行器，再调用 `aclnnNLLLoss` 接口执行计算。

```cpp
aclnnStatus aclnnNLLLossGetWorkspaceSize(
    const aclTensor *self,
    const aclTensor *target,
    const aclTensor *weight,
    int64_t          reduction,
    int64_t          ignoreIndex,
    aclTensor       *out,
    aclTensor       *totalWeightOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnNLLLoss(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnNLLLossGetWorkspaceSize

- **参数说明**

  | 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | 维度(shape) |
  |---|---|---|---|---|---|
  | self（aclTensor*） | 输入 | 输入张量，公式中的 $x$。 | FLOAT、FLOAT16、BFLOAT16 | ND | (N, C) 或 (C)，N 为 batch size，C 为类别数。 |
  | target（aclTensor*） | 输入 | 真实标签，公式中的 $y$，每个元素取值 $[0, C-1]$ 或等于 ignoreIndex。 | INT32、INT64、UINT8 | ND | self 为 (N,C) 时为 (N)；self 为 (C) 时为 () 或 (1)。 |
  | weight（aclTensor*） | 输入 | 每个类别的缩放权重，公式中的 $w$。 | FLOAT、FLOAT16、BFLOAT16 | ND | (C)，数据类型需与 self 一致。 |
  | reduction（int64_t） | 输入 | 归约方式：0(none) \| 1(mean) \| 2(sum)。 | INT64 | - | - |
  | ignoreIndex（int64_t） | 输入 | 被忽略且不计入损失的目标值（默认 -100）。 | INT64 | - | - |
  | out（aclTensor*） | 输出 | 公式中的 $L$/损失值。reduction=0(none) 且 self 为 2 维时 shape 为 (N)，否则为 (1)。 | FLOAT、FLOAT16、BFLOAT16 | ND | (N) 或 (1) |
  | totalWeightOut（aclTensor*） | 输出 | 公式中的 totalWeight。reduction 为非 0(非 none) 时有效。 | FLOAT、FLOAT16、BFLOAT16 | ND | (1) |
  | workspaceSize（uint64_t*） | 输出 | 返回需要在 Device 侧申请的 workspace 大小。 | - | - | - |
  | executor（aclOpExecutor**） | 输出 | 返回 op 执行器，包含算子计算流程。 | - | - | - |

  说明：out、totalWeightOut 的数据类型与 self 一致。weight 的数据类型必须与 self 一致。

- **返回值**

  aclnnStatus：返回状态码。第一段接口完成入参校验，出现以下场景时报错：

  | 返回值 | 错误码 | 描述 |
  |---|---|---|
  | ACLNN_ERR_PARAM_NULLPTR | 161001 | 传入的 self、target、weight、out、totalWeightOut 为空指针。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | self、target、weight 的数据类型不在支持范围之内。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | self 与 weight 的数据类型不一致。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | self、target、weight、out、totalWeightOut 的 shape 不满足约束。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | reduction 值不在 0~2 范围之内。 |

## aclnnNLLLoss

- **参数说明**

  | 参数名 | 输入/输出 | 描述 |
  |---|---|---|
  | workspace | 输入 | 在 Device 侧申请的 workspace 内存地址。 |
  | workspaceSize | 输入 | Device 侧 workspace 大小，由第一段接口 aclnnNLLLossGetWorkspaceSize 获取。 |
  | executor | 输入 | op 执行器，包含算子计算流程。 |
  | stream | 输入 | 指定执行任务的 Stream。 |

- **返回值**

  aclnnStatus：返回状态码。

## 约束说明

- self 支持 1 维 (C) 或 2 维 (N, C)；target 相应为 0 维/1 维；weight 为 1 维 (C)，其数据类型必须与 self 一致。
- self 为 FLOAT16 时，kernel 侧按 FLOAT 精度计算；BFLOAT16 保持 BFLOAT16 语义、以 FLOAT 累加。
- 空 Tensor 场景在 L2 层短路处理（reduction=mean 输出 NaN 语义按 torch，sum/none 相应处理）。
- 确定性计算：默认非确定性实现。

## 调用示例

示例代码如下，仅供参考。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_nll_loss.h"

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

  // 构造输入与输出：self [2,3], target [2], weight [3], reduction=none -> out [2], totalWeight [1]
  std::vector<int64_t> selfShape = {2, 3};
  std::vector<int64_t> targetShape = {2};
  std::vector<int64_t> weightShape = {3};
  std::vector<int64_t> outShape = {2};
  std::vector<int64_t> totalWeightOutShape = {1};
  void* selfDeviceAddr = nullptr;
  void* targetDeviceAddr = nullptr;
  void* weightDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* totalWeightOutDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* target = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* out = nullptr;
  aclTensor* totalWeightOut = nullptr;
  std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5};
  std::vector<int32_t> targetHostData = {0, 2};
  std::vector<float> weightHostData = {1.1, 1.2, 1.3};
  std::vector<float> outHostData(2, 0);
  std::vector<float> totalWeightOutHostData(1, 0);
  int64_t reduction = 0;
  int64_t ignoreIndex = -100;
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_INT32, &target);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(totalWeightOutHostData, totalWeightOutShape, &totalWeightOutDeviceAddr, aclDataType::ACL_FLOAT,
                        &totalWeightOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnNLLLossGetWorkspaceSize(self, target, weight, reduction, ignoreIndex, out, totalWeightOut, &workspaceSize,
                                     &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNLLLossGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnNLLLoss(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNLLLoss failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  aclDestroyTensor(self);
  aclDestroyTensor(target);
  aclDestroyTensor(weight);
  aclDestroyTensor(out);
  aclDestroyTensor(totalWeightOut);
  aclrtFree(selfDeviceAddr);
  aclrtFree(targetDeviceAddr);
  aclrtFree(weightDeviceAddr);
  aclrtFree(outDeviceAddr);
  aclrtFree(totalWeightOutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
