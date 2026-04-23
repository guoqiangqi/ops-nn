# aclnnFakeQuantWithMinMaxArgs

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | x |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | x |
| <term>Atlas 200I/500 A2 推理产品</term> | x |
| <term>Atlas 推理系列产品</term> | x |
| <term>Atlas 训练系列产品</term> | x |

## 功能说明

- 接口功能：对输入浮点张量执行伪量化（fake quantization）操作。将输入值先量化到指定位宽的整数范围，再反量化回浮点数，模拟量化/反量化引入的精度损失。输出仍为float32类型，shape与输入一致。本算子对应TensorFlow的`tf.quantization.fake_quant_with_min_max_args`。

- 计算公式：

  计算流程分为两阶段：

  **阶段一：Nudge参数准备（基于属性min、max、num_bits、narrow_range计算常量）**

  $$
  \text{quant\_min} = \begin{cases} 1 & \text{narrow\_range=true} \\ 0 & \text{narrow\_range=false} \end{cases}
  $$

  $$
  \text{quant\_max} = 2^{\text{num\_bits}} - 1
  $$

  $$
  \text{scale} = \frac{\text{max} - \text{min}}{\text{quant\_max} - \text{quant\_min}}
  $$

  $$
  \text{zero\_point\_from\_min} = \text{quant\_min} - \frac{\text{min}}{\text{scale}}
  $$

  nudged_zero_point的计算：若zero_point_from_min < quant_min，则nudged_zero_point = quant_min；若zero_point_from_min > quant_max，则nudged_zero_point = quant_max；否则nudged_zero_point = round(zero_point_from_min)。

  $$
  \text{nudged\_min} = (\text{quant\_min} - \text{nudged\_zero\_point}) \times \text{scale}
  $$

  $$
  \text{nudged\_max} = (\text{quant\_max} - \text{nudged\_zero\_point}) \times \text{scale}
  $$

  **阶段二：逐元素计算**

  $$
  y = \lfloor (\text{clamp}(x,\ \text{nudged\_min},\ \text{nudged\_max}) - \text{nudged\_min}) \times \frac{1}{\text{scale}} + 0.5 \rfloor \times \text{scale} + \text{nudged\_min}
  $$

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnFakeQuantWithMinMaxArgs"接口执行计算。

```cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(
    const aclTensor  *x,
    float             min,
    float             max,
    int64_t           numBits,
    bool              narrowRange,
    aclTensor        *y,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgs(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream)
```

## aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize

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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>待伪量化的输入张量，对应公式中x。</td>
      <td><ul><li>支持空Tensor（0个元素时输出为相同shape的空Tensor）。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>min（float）</td>
      <td>输入</td>
      <td>量化范围最小值，对应公式中min。</td>
      <td><ul><li>要求min < max。</li><li>建议min <= 0（TensorFlow原始语义要求量化范围包含0）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max（float）</td>
      <td>输入</td>
      <td>量化范围最大值，对应公式中max。</td>
      <td><ul><li>要求max > min。</li><li>建议max >= 0（TensorFlow原始语义要求量化范围包含0）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numBits（int64_t）</td>
      <td>输入</td>
      <td>量化位数，对应公式中num_bits。</td>
      <td><ul><li>取值范围为[2, 16]。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrowRange（bool）</td>
      <td>输入</td>
      <td>是否使用窄量化范围，对应公式中narrow_range。</td>
      <td><ul><li>false时quant_min=0，true时quant_min=1。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>伪量化后的输出张量，对应公式中y。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与x一致。</li></ul></td>
      <td>FLOAT</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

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
      <td>x、y、workspaceSize、executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x或y的数据类型不为FLOAT。</td>
    </tr>
    <tr>
      <td>numBits不在[2, 16]范围内。</td>
    </tr>
    <tr>
      <td>min >= max。</td>
    </tr>
    <tr>
      <td>y的shape与x的shape不一致。</td>
    </tr>
  </tbody></table>

## aclnnFakeQuantWithMinMaxArgs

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- aclnnFakeQuantWithMinMaxArgs默认确定性实现。
- 输入x和输出y的数据类型仅支持FLOAT（float32）。
- 属性numBits取值范围为[2, 16]。
- 属性min必须小于max。
- TensorFlow原始语义建议min <= 0且max >= 0，即量化范围包含零值。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include <cstdint>
#include "acl/acl.h"
#include "aclnn_fake_quant_with_min_max_args.h"

// 计算连续 Tensor 的 strides
std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

int main() {
    // 1. 初始化 ACL 环境
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 2. 准备输入数据（示例：1D shape=[8]，float32）
    std::vector<int64_t> shape = {8};
    int64_t numElems = 8;
    std::vector<float> xHostData = {-10.0f, -6.0f, -3.0f, 0.0f, 1.5f, 3.0f, 6.0f, 10.0f};
    std::vector<float> yHostData(numElems, 0.0f);

    // 3. 在 Device 侧申请内存并拷贝输入数据
    void* xDevAddr = nullptr;
    void* yDevAddr = nullptr;
    size_t dataSize = numElems * sizeof(float);
    aclrtMalloc(&xDevAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&yDevAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(xDevAddr, dataSize, xHostData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. 创建 aclTensor（输入 x、输出 y）
    auto strides = ComputeStrides(shape);
    aclTensor* xTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                         strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                         shape.data(), shape.size(), xDevAddr);
    aclTensor* yTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                         strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                         shape.data(), shape.size(), yDevAddr);

    // 5. 设置算子属性
    float minVal = -6.0f;
    float maxVal = 6.0f;
    int64_t numBits = 8;
    bool narrowRange = false;

    // 6. 调用第一段接口：获取 workspace 大小和执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(
        xTensor, minVal, maxVal, numBits, narrowRange,
        yTensor, &workspaceSize, &executor);

    // 7. 申请 workspace 内存（如有需要）
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 8. 调用第二段接口：执行计算
    aclnnFakeQuantWithMinMaxArgs(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // 9. 拷贝结果到 Host 并打印
    aclrtMemcpy(yHostData.data(), dataSize, yDevAddr, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "FakeQuantWithMinMaxArgs 结果:" << std::endl;
    for (int64_t i = 0; i < numElems; i++) {
        std::cout << "  x[" << i << "]=" << xHostData[i]
                  << " -> y[" << i << "]=" << yHostData[i] << std::endl;
    }

    // 10. 释放资源
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDevAddr);
    aclrtFree(yDevAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
