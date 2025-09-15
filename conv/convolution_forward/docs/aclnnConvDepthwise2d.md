# aclnnConvDepthwise2d

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾 910_95 AI 处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |

## 功能说明

- 算子功能：DepthwiseConv2D 是一种二维深度卷积运算。在该运算中，每个输入通道都会与一个独立的卷积核（称为深度卷积核）进行卷积。

- 计算公式：

  假定输入 `self` 的 shape 是 $(N, C_{\text{in}}, H, W)$，输出 `out` 的 shape 是 $(N, N*C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$，那么每个卷积核的输出将被表示为：

  $$
  \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) + \text{weight}(C_{\text{out}_j}, C_{\text{in}_j}) \star \text{self}(N_i, C_{\text{in}_j})
  $$

  其中，$\star$ 表示卷积计算，$N$ 代表 batch size，$C$ 代表通道数，$W$ 和 $H$ 分别代表宽和高。

## 函数原型

每个算子分为[两段式接口](../../../docs/context/两段式接口.md)，必须先调用 `aclnnConvDepthwise2dGetWorkspaceSize` 接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用 `aclnnConvDepthwise2d` 接口执行计算。

```cpp
aclnnStatus aclnnConvDepthwise2dGetWorkspaceSize(
    const aclTensor *self,
    const aclTensor *weight,
    const aclIntArray *kernelSize,
    const aclTensor *bias,
    const aclIntArray *stride,
    const aclIntArray *padding,
    const aclIntArray *dilation,
    aclTensor *out,
    int8_t cubeMathType,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnConvDepthwise2d(
    void* workspace,
    const uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
```

## aclnnConvDepthwise2dGetWorkspaceSize

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） | 非连续 tensor |
  |--------|-----------|------|----------|----------|----------|---------------|----------------|
  | self | 输入 | 公式中的 `self`，表示卷积输入。 | - 支持[非连续的 Tensor](../../../docs/context/非连续的 Tensor.md)<br>- 支持空Tensor<br>- 数据类型与 weight 的数据类型需满足数据类型推导规则（参见[互推导关系](../../../docs/context/互推导关系.md)） | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8 | NCHW | 4维 | √ |
  | weight | 输入 | 公式中的 `weight`，表示卷积权重。 | - 支持[非连续的 Tensor](../../../docs/context/非连续的 Tensor.md)<br>- 支持空Tensor<br>- 数据类型与 self 的数据类型需满足数据类型推导规则（参见[互推导关系](../../../docs/context/互推导关系.md)） | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8 | NCHW | 4维 | √ |
  | kernelSize | 输入 | 卷积核尺寸。 | - | INT32 | - | - | - |
  | bias | 输入 | 公式中的 `bias`，表示卷积偏置。 | 支持[非连续的 Tensor](../../../docs/context/非连续的 Tensor.md) | FLOAT、FLOAT16、BFLOAT16 | ND | 1维 | √ |
  | stride | 输入 | 卷积扫描步长。 | - | INT32 | - | - | - |
  | padding | 输入 | 对 `self` 的填充。 | - | INT32 | - | - | - |
  | dilation | 输入 | 卷积核中元素的间隔。 | - | INT32 | - | - | - |
  | out | 输出 | 公式中的 `out`，表示卷积输出。 | - 支持[非连续的 Tensor](../../../docs/context/非连续的 Tensor.md)<br>- 不支持空tensor | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8 | NCHW | 4维 | √ |
  | cubeMathType | 输入 | 用于判断 Cube 单元应该使用哪种计算逻辑进行运算。 | - | INT8 | - | - | - |
  | workspaceSize | 输出 | 返回需要在 Device 侧申请的 workspace 大小。 | - | - | - | - | - |
  | executor | 输出 | 返回 op 执行器，包含算子计算流程。 | - | - | - | - | - |

  - `self`：N≥0，C≥1，H≥0，W≥0。
  - `weight`：所有维度≥1，H、W 维度应小于 `self` 的 H、W 维度。
  - `kernelSize`：(int32, int32) 型元组。
  - `bias`：一维且数值与 `weight` 第一维相等。
  - `stride`：数组长度=1 或 `self` 维度-2，strideH 和 strideW∈[1,63]。
  - `padding`：数组长度=1 或 `self` 维度-2，paddingH、paddingW∈[0,255]。
  - `dilation`：数组长度=1 或 `self` 维度-2，dilationH、dilationW∈[1,255]。
  - `out`：通道数等于 `weight` 第一维，H≥0，W≥0，其他维度≥1。
  - `cubeMathType`：支持枚举值：0(KEEP_DTYPE)、1(ALLOW_FP32_DOWN_PRECISION)、2(USE_FP16)、3(USE_HF32)。

  - Atlas A2 训练系列产品 / Atlas 800I A2 推理产品 / A200I A2 Box 异构组件、Atlas A3 训练系列产品 / Atlas A3 推理系列产品：
    - `self`、`weight` 数据类型不支持 HIFLOAT8。
    - `bias` 数据类型不支持 HIFLOAT8、FLOAT8_E4M3FN。数据类型与 `self`、`weight` 一致。
    - `cubeMathType` 为 0(KEEP_DTYPE) 时无限制。
    - `cubeMathType` 为 1(ALLOW_FP32_DOWN_PRECISION) 时，当输入是 FLOAT 允许转换为 HFLOAT32 计算。
    - `cubeMathType` 为 2(USE_FP16) 时，当输入是 BFLOAT16 不支持该选项。
    - `cubeMathType` 为 3(USE_HF32) 时，当输入是 FLOAT 转换为 HFLOAT32 计算。

  - Atlas 推理系列产品：
    - `self`、`weight` 数据类型不支持 BFLOAT16、HIFLOAT8。
    - `bias` 数据类型不支持 BFLOAT16、HIFLOAT8。
    - `cubeMathType` 为 0(KEEP_DTYPE) 时，当输入是 FLOAT 暂不支持。
    - `cubeMathType` 为 1(ALLOW_FP32_DOWN_PRECISION) 时，当输入是 FLOAT 允许转换为 FLOAT16 计算。
    - `cubeMathType` 为 2(USE_FP16) 时，当输入是 BFLOAT16 不支持该选项。
    - `cubeMathType` 为 3(USE_HF32) 时暂不支持。

  - Atlas 训练系列产品：
    - `self`、`weight` 数据类型不支持 BFLOAT16、HIFLOAT8。
    - `bias` 数据类型不支持 HIFLOAT8。
    - `cubeMathType` 为 0(KEEP_DTYPE) 时，当输入是 FLOAT 暂不支持。
    - `cubeMathType` 为 1(ALLOW_FP32_DOWN_PRECISION) 时，当输入是 FLOAT 允许转换为 FLOAT16 计算。
    - `cubeMathType` 为 2(USE_FP16) 时，当输入是 BFLOAT16 不支持该选项。
    - `cubeMathType` 为 3(USE_HF32) 时暂不支持。

  - 昇腾 910_95 AI 处理器：
    - 当 `self` 数据类型为 HIFLOAT8 时，`bias` 数据类型最终会转成 FLOAT 参与计算。
    - `cubeMathType` 为 0(KEEP_DTYPE) 时无限制。
    - `cubeMathType` 为 1(ALLOW_FP32_DOWN_PRECISION) 时，当输入是 FLOAT 允许转换为 HFLOAT32 计算。
    - `cubeMathType` 为 2(USE_FP16) 时，当输入是 BFLOAT16 不支持该选项。
    - `cubeMathType` 为 3(USE_HF32) 时，当输入是 FLOAT 转换为 HFLOAT32 计算。

- **返回值：**

  `aclnnStatus`：返回状态码，具体参见 [aclnn 返回码](../../../docs/context/aclnn返回码.md)。
  <table>
  <tr>
  <td align="center">返回值</td>
  <td align="center">错误码</td>
  <td align="center">描述</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_PARAM_NULLPTR</td>
  <td align="left">161001</td>
  <td align="left">传入的指针类型入参是空指针。</td>
  </tr>
  <tr>
  <td rowspan="6" align="left">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="6" align="left">161002</td>
  <td align="left">`self`，`weight`，`bias`，`out` 数据类型和数据格式不在支持的范围之内。</td>
  </tr>
  <tr><td align="left">`self`，`weight`，`out` 数据类型不一致。</td></tr>
  <tr><td align="left">stride, padding, dilation 输入 shape 不对。</td></tr>
  <tr><td align="left">`weight` 和 `self` 通道数不满足要求。</td></tr>
  <tr><td align="left">`out` 的 shape 不满足 infershape 结果。</td></tr>
  <tr><td align="left">`self`, `weight`，`bias`，`output` 为不支持的空 tensor 输入或输出。</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">API 内部校验错误，通常由于输入数据或属性的规格不在支持的范围之内导致。</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">API 调用 npu runtime 的接口异常，如 SocVersion 不支持。</td>
  </tr>
  </table>

## aclnnConvDepthwise2d

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 |
  |--------|-----------|------|
  | workspace | 输入 | 在 Device 侧申请的 workspace 内存地址。 |
  | workspaceSize | 输入 | 在 Device 侧申请的 workspace 大小，由第一段接口 `aclnnConvDepthwise2dGetWorkspaceSize` 获取。 |
  | executor | 输入 | op 执行器，包含了算子计算流程。 |
  | stream | 输入 | 指定执行任务的 Stream。 |

- **返回值：**

  `aclnnStatus`：返回状态码，具体参见 [aclnn 返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明
无

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考 [编译与运行样例](../../../docs/context/编译与运行样例.md)。
```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
  do {                                    \
    if (!(cond)) {                        \
      Finalize(deviceId, stream);         \
      return_expr;                        \
    }                                     \
  } while (0)

#define LOG_PRINT(message, ...)      \
  do {                               \
    printf(message, ##__VA_ARGS__);  \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i: shape) {
    shape_size *= i;
  }
  return shape_size;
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
  // 调用 aclrtMalloc 申请 device 侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // 调用 aclrtMemcpy 将 host 侧数据拷贝到 device 侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续 tensor 的 strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用 aclCreateTensor 接口创建 aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnConvDepthwise2dTest(int32_t deviceId, aclrtStream& stream)
{
  auto ret = Init(deviceId, &stream);
  // check 根据自己的需要处理
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据 API 的接口自定义构造
  std::vector<int64_t> shapeSelf = {2, 2, 2, 2};
  std::vector<int64_t> shapeWeight = {2, 1, 1, 1};
  std::vector<int64_t> shapeBias = {2};
  std::vector<int64_t> shapeResult = {2, 2, 2, 2};

  void* deviceDataSelf = nullptr;
  void* deviceDataWeight = nullptr;
  void* deviceDataBias = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* self = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* result = nullptr;
  aclIntArray* kernelSize = nullptr;
  aclIntArray* stride = nullptr;
  aclIntArray* padding = nullptr;
  aclIntArray* dilation = nullptr;

  std::vector<float> selfData(GetShapeSize(shapeSelf), 1);
  std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> biasData(GetShapeSize(shapeBias), 1);
  std::vector<float> outData(GetShapeSize(shapeResult), 1);
  std::vector<int64_t> kernelSizeData = {1, 1};
  std::vector<int64_t> strideData = {1, 1};
  std::vector<int64_t> paddingData = {0, 0};
  std::vector<int64_t> dilationData = {1, 1};

  // 创建 self aclTensor
  ret = CreateAclTensor(selfData, shapeSelf, &deviceDataSelf, aclDataType::ACL_FLOAT, &self);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> selfTensorPtr(self, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataSelfPtr(deviceDataSelf, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建 weight aclTensor
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataWeight, aclDataType::ACL_FLOAT, &weight);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataWeightPtr(deviceDataWeight, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建 bias aclTensor
  ret = CreateAclTensor(biasData, shapeBias, &deviceDataBias, aclDataType::ACL_FLOAT, &bias);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBiasPtr(deviceDataBias, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 创建 out aclTensor
  ret = CreateAclTensor(outData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  kernelSize = aclCreateIntArray(kernelSizeData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> kernelSizePtr(kernelSize, aclDestroyIntArray);
  CHECK_FREE_RET(kernelSize != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  stride = aclCreateIntArray(strideData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> stridePtr(stride, aclDestroyIntArray);
  CHECK_FREE_RET(stride != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  padding = aclCreateIntArray(paddingData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> paddingPtr(padding, aclDestroyIntArray);
  CHECK_FREE_RET(padding != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  dilation = aclCreateIntArray(dilationData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> dilationPtr(dilation, aclDestroyIntArray);
  CHECK_FREE_RET(dilation != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // 3. 调用 CANN 算子库 API，需要修改为具体的 API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用 aclnnConvDepthwise2d 第一段接口
  ret = aclnnConvDepthwise2dGetWorkspaceSize(self, weight, kernelSize, bias, stride, padding, dilation, result, 1,
                                             &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvDepthwise2dGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的 workspaceSize 申请 device 内存
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // 调用 aclnnConvDepthwise2d 第二段接口
  ret = aclnnConvDepthwise2d(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvDepthwise2d failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将 device 侧内存上的结果拷贝至 host 侧，需要根据具体 API 的接口定义修改
  auto size = GetShapeSize(shapeResult);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  return ACL_SUCCESS;
}

int main() {
  // 1. （固定写法）device/stream 初始化，参考 acl API 手册
  // 根据自己的实际 device 填写 deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclnnConvDepthwise2dTest(deviceId, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvDepthwise2dTest failed. ERROR: %d\n", ret); return ret);

  Finalize(deviceId, stream);
  return 0;
}
```
