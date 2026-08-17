# aclnnDequantSituQuant

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/quant/dequant_situ_quant)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：在Situ激活函数前后添加dequant和quant操作，实现x的DequantSituQuant计算。
- 计算公式：

  根据输入数据类型 x 的不同，反量化路径不同：

  **INT8 路径**：
  $$
  dequantOut = cast\_to\_float(x) \times weight\_scale + bias
  $$

  **INT32 路径**：
  $$
  dequantOut = cast\_to\_float(x) \times weight\_scale \times activation\_scale + bias
  $$

  **BF16/FP16 路径**（预反量化）：
  $$
  dequantOut = cast\_to\_float(x)
  $$

  **Situ 激活**：
  $$
  situOut = Situ(dequantOut) = \beta \times \tanh(gate / \beta) \times sigmoid(gate) \times up
  $$

  当activateLeft为true时，gate取dequantOut的前半部分，up取后半部分；当activateLeft为false时，gate取dequantOut的后半部分，up取前半部分。当linearBeta > 0时，up会被进一步变换为 $linear\_beta \times \tanh(up / linear\_beta)$。

  **量化**：
  - static 模式：$y = trunc(situOut / quant\_scale + quant\_offset)$
  - dynamic 模式：$scale = absmax(situOut) / 127$，$y = trunc(situOut / scale)$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnDequantSituQuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnDequantSituQuant"接口执行计算。

```Cpp
aclnnStatus aclnnDequantSituQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weightScaleOptional,
    const aclTensor *activationScaleOptional,
    const aclTensor *biasOptional,
    const aclTensor *quantScaleOptional,
    const aclTensor *quantOffsetOptional,
    const aclTensor *groupIndexOptional,
    float             beta,
    float             linearBeta,
    bool              activateLeft,
    char             *quantTypeOptional,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnDequantSituQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnDequantSituQuantGetWorkspaceSize

- **参数说明：**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 维度(shape) |
  |--------|-----------|------|----------|----------|-------------|
  | x | 输入 | 输入待处理的数据 | shape为(N...,2H)，最后一维需要是2的倍数。INT8维度≥2维，INT32/BF16/FLOAT16为2维。不支持空Tensor。 | INT8, INT32, BF16, FLOAT16 | 2-8 |
  | weightScaleOptional | 输入 | 反量化weight scale | shape为(2H,)或(1,)。INT8和INT32必选，BF16/FLOAT16不使用。 | FLOAT32 | 1 |
  | activationScaleOptional | 输入 | 反量化activation scale | shape为(1,)。仅INT32必选，其他类型不使用。 | FLOAT32 | 1 |
  | biasOptional | 输入 | 反量化bias | shape为(2H,)或(1,)。INT8和INT32可选，BF16/FLOAT16不使用。 | FLOAT32 | 1 |
  | quantScaleOptional | 输入 | 量化的scale | 当quantTypeOptional为static时，shape为(H,)或(1,)；当quantTypeOptional为dynamic时，shape为(H,)，作为smoothScale使用。INT8可选，INT32/BF16/FLOAT16不使用。 | FLOAT32 | 1 |
  | quantOffsetOptional | 输入 | 量化的offset | shape为(H,)或(1,)。仅当quantTypeOptional为static时有效。 | FLOAT32 | 1 |
  | groupIndexOptional | 输入 | MoE group索引 | shape为(K,)。INT32/BF16/FLOAT16可选，INT8不使用。 | INT64 | 1 |
  | beta | 输入 | Situ激活的beta参数 | 不能为0。默认4.0。 | Float | - |
  | linearBeta | 输入 | Situ激活的linear_beta参数 | 当值≤0时不启用linear_beta变换。默认25.0。 | Float | - |
  | activateLeft | 输入 | 是否对输入的左半部分做Situ激活 | 当值为false时，对输入的右半部分做激活。默认true。 | Bool | - |
  | quantTypeOptional | 输入 | 量化类型 | 支持"static"和"dynamic"。默认"dynamic"。 | String | - |
  | yOut | 输出 | 量化后的输出 | shape为(N...,H)或(M,H)。 | INT8 | - |
  | yScaleOut | 输出 | 动态量化的scale | INT8: shape为(N,...)；INT32/BF16/FLOAT16: shape为(M,)。 | FLOAT32 | - |

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x的最后一维需要是2的倍数。
- INT8: x维度≥2维；INT32/BF16/FLOAT16: x维度=2维。
- beta参数不能为0。
- INT8: 必须提供weight_scale，禁止activation_scale和group_index。
- INT32: 必须提供weight_scale和activation_scale，禁止quant_scale和quant_offset。
- BF16/FLOAT16: 所有可选输入均不使用（预反量化模式）。
- 当quantTypeOptional为static时，quantScaleOptional必须提供。
- 当quantTypeOptional为dynamic时，quantScaleOptional可选（作为smoothScale使用）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```C++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dequant_situ_quant.h"

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) { shapeSize *= dim; }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    // 1. Initialize device and stream
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    ret = aclrtSetDevice(deviceId);
    ret = aclrtCreateStream(&stream);

    // 2. Construct inputs: x=[16, 64], INT8, dynamic quant mode
    int64_t rowLen = 16;
    int64_t inDim = 64;
    int64_t outDim = 32;
    double beta = 4.0;
    double linearBeta = 25.0;
    bool activateLeft = true;

    std::vector<int64_t> xShape = {rowLen, inDim};
    std::vector<int64_t> weightScaleShape = {inDim};
    std::vector<int64_t> yShape = {rowLen, outDim};
    std::vector<int64_t> yScaleOutShape = {rowLen};

    auto xSize = GetShapeSize(xShape);
    std::vector<int8_t> xHostData(xSize);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = static_cast<int8_t>((i * 7 + 3) % 100);
    }
    std::vector<float> weightScaleHostData(inDim, 0.1f);
    std::vector<int8_t> yHostData(GetShapeSize(yShape), 0);
    std::vector<float> yScaleOutHostData(GetShapeSize(yScaleOutShape), 0.0f);

    void* xDeviceAddr = nullptr;
    void* wsDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* yScaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* weightScale = nullptr;
    aclTensor* y = nullptr;
    aclTensor* yScaleOut = nullptr;

    CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_INT8, &x);
    CreateAclTensor(weightScaleHostData, weightScaleShape, &wsDeviceAddr, aclDataType::ACL_FLOAT, &weightScale);
    CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_INT8, &y);
    CreateAclTensor(yScaleOutHostData, yScaleOutShape, &yScaleDeviceAddr, aclDataType::ACL_FLOAT, &yScaleOut);

    // 3. Call aclnnDequantSituQuantGetWorkspaceSize
    // INT8: weight_scale required, activation_scale/bias/quant_scale/quant_offset/group_index optional
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnDequantSituQuantGetWorkspaceSize(x, weightScale, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                 beta, linearBeta, activateLeft, const_cast<char*>("dynamic"),
                                                 y, yScaleOut, &workspaceSize, &executor);

    // 4. Allocate workspace and call aclnnDequantSituQuant
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnDequantSituQuant(workspaceAddr, workspaceSize, executor, stream);
    ret = aclrtSynchronizeStream(stream);

    // 5. Copy output and cleanup
    std::vector<int8_t> npuYResult(GetShapeSize(yShape), 0);
    aclrtMemcpy(npuYResult.data(), npuYResult.size() * sizeof(int8_t), yDeviceAddr,
                GetShapeSize(yShape) * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);

    aclDestroyTensor(x);
    aclDestroyTensor(weightScale);
    aclDestroyTensor(y);
    aclDestroyTensor(yScaleOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(wsDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(yScaleDeviceAddr);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
