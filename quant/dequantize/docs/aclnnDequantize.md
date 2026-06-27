# aclnnDequantize

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 接口功能：将量化后的整型输入tensor反量化为浮点输出tensor。支持三种反量化模式：MIN_COMBINED、MIN_FIRST和SCALED。
- 计算公式：

  **MIN_COMBINED模式**（mode=0）：

  对于有符号类型（int8/int32）：

  $$
  in\_float = cast(in) + 2^{num\_bits - 1}
  $$

  对于无符号类型（uint8）：

  $$
  in\_float = cast(in)
  $$

  统一计算：

  $$
  out = min\_range + in\_float \times \frac{max\_range - min\_range}{2^{num\_bits} - 1}
  $$

  **MIN_FIRST模式**（mode=1）：

  基础计算与MIN_COMBINED相同。对于8bit类型（int8/uint8），额外进行偏移校正：

  $$
  least\_quantize = -round\left(min\_range \times \frac{2^8 - 1}{max\_range - min\_range}\right)
  $$

  $$
  offset = min\_range + least\_quantize \times \frac{max\_range - min\_range}{2^8 - 1}
  $$

  $$
  result = base\_result - offset
  $$

  **SCALED模式**（mode=2）：

  对于有符号类型（int8/int32）：

  $$
  s = \frac{2 \times max\_range}{2 \times (2^{num\_bits-1} - 1)}
  $$

  对于无符号类型（uint8）：

  $$
  s = \frac{max\_range}{2^{num\_bits} - 1}
  $$

  统一计算：

  $$
  out = cast(in) \times s
  $$

  其中`num_bits = sizeof(T) × 8`，int8/uint8为8，int32为32。

## 函数原型

```cpp
aclnnStatus aclnnDequantizeGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *minRange,
  const aclTensor  *maxRange,
  int64_t           mode,
  aclTensor        *y,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnDequantize(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnDequantizeGetWorkspaceSize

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
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>量化后的整型输入tensor，对应公式中的in。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型限定为INT8、UINT8、INT32。</li><li>shape需要与minRange/maxRange满足broadcast关系。</li></ul></td>
      <td>INT8、UINT8、INT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
    </tr>
    <tr>
      <td>minRange（const aclTensor*）</td>
      <td>输入</td>
      <td>量化最小范围，对应公式中的min_range。SCALED模式下不参与计算。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型必须为FLOAT。</li><li>shape必须与maxRange相同。</li><li>shape需要与x满足broadcast关系。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxRange（const aclTensor*）</td>
      <td>输入</td>
      <td>量化最大范围，对应公式中的max_range。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型必须为FLOAT。</li><li>shape必须与minRange相同。</li><li>shape需要与x满足broadcast关系。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mode（int64_t）</td>
      <td>输入</td>
      <td>反量化模式。0=MIN_COMBINED，1=MIN_FIRST，2=SCALED。</td>
      <td>取值范围：{0, 1, 2}，默认值为0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>反量化后的浮点输出tensor，对应公式中的out。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型必须为FLOAT。</li><li>shape为x与range broadcast后的结果shape。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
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
      <td>x、minRange、maxRange、y存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x、minRange、maxRange或y的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>minRange与maxRange的shape不相同。</td>
    </tr>
    <tr>
      <td>x或range的shape维度不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x与minRange/maxRange的shape不满足broadcast规则。</td>
    </tr>
  </tbody></table>

## aclnnDequantize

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnDequantizeGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnDequantize默认确定性实现。
- <term>Ascend 950PR/Ascend 950DT</term>：x仅支持INT8、UINT8、INT32数据类型；minRange和maxRange仅支持FLOAT数据类型；y仅支持FLOAT数据类型。
- SCALED模式（mode=2）下，minRange不参与计算，但其shape仍需与maxRange相同。
- 输入x的rank范围为0-8维。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

完整示例工程源码请参考 [examples/test_aclnn_dequantize.cpp](../examples/test_aclnn_dequantize.cpp)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_dequantize.h"

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    if (shape.empty()) return 1;
    int64_t shapeSize = 1;
    for (auto i : shape) { shapeSize *= i; }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. 初始化 ACL 环境
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 2. 准备输入数据：int8 量化值，range 为 [-1.0, 1.0]
    std::vector<int64_t> xShape = {4, 8};
    int64_t xSize = GetShapeSize(xShape);
    std::vector<int8_t> xHostData(xSize);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = static_cast<int8_t>((i % 256) - 128);
    }

    std::vector<int64_t> rangeShape = {1};
    std::vector<float> minRangeData = {-1.0f};
    std::vector<float> maxRangeData = {1.0f};

    std::vector<int64_t> yShape = xShape;
    std::vector<float> yHostData(GetShapeSize(yShape), 0.0f);

    // 3. 创建 ACL Tensor
    aclTensor *x = nullptr, *minRange = nullptr, *maxRange = nullptr, *y = nullptr;
    void *xAddr = nullptr, *minAddr = nullptr, *maxAddr = nullptr, *yAddr = nullptr;
    CreateAclTensor(xHostData, xShape, &xAddr, ACL_INT8, &x);
    CreateAclTensor(minRangeData, rangeShape, &minAddr, ACL_FLOAT, &minRange);
    CreateAclTensor(maxRangeData, rangeShape, &maxAddr, ACL_FLOAT, &maxRange);
    CreateAclTensor(yHostData, yShape, &yAddr, ACL_FLOAT, &y);

    // 4. 获取 Workspace 大小并创建执行器
    int64_t mode = 0;  // 0=MIN_COMBINED, 1=MIN_FIRST, 2=SCALED
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnDequantizeGetWorkspaceSize(x, minRange, maxRange, mode, y, &workspaceSize, &executor);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 5. 执行算子
    aclnnDequantize(workspaceAddr, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // 6. 拷贝结果回 Host 并打印
    std::vector<float> resultData(GetShapeSize(yShape));
    aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float),
                yAddr, resultData.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    for (int64_t i = 0; i < 4; i++) {
        printf("x[%ld]=%d -> y[%ld]=%.6f\n", i, xHostData[i], i, resultData[i]);
    }

    // 7. 释放资源
    aclDestroyTensor(x);
    aclDestroyTensor(minRange);
    aclDestroyTensor(maxRange);
    aclDestroyTensor(y);
    aclrtFree(xAddr);
    aclrtFree(minAddr);
    aclrtFree(maxAddr);
    aclrtFree(yAddr);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```
