# aclnnQuantMax

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 说明：QuantMax 算子依赖 FP8 数据类型（FLOAT8_E5M2、FLOAT8_E4M3、HIFLOAT8），为 Ascend950（arch35）独有特性，因此仅支持 Atlas A5 系列产品。

## 功能说明

- 接口功能：对输入张量进行 FP8 量化，同时计算输入张量绝对值的最大值（per-tensor amax）。将量化（Elementwise Cast）与绝对值最大值计算（Reduction Max）融合为一个算子，减少 Global Memory 访问，提升推理性能。

- 计算公式：

  $$y = \text{Cast}(x \times scale, \text{dst\_type}, \text{round\_mode})$$

  $$amax = \max(|x|)$$

  其中，$x$ 表示输入张量，$scale$ 表示量化缩放因子，$\text{dst\_type}$ 指定输出的 FP8 量化类型，$\text{round\_mode}$ 指定浮点到 FP8 的舍入模式，$amax$ 为输入张量所有元素绝对值的最大值。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnQuantMaxGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnQuantMax"接口执行计算。

```cpp
aclnnStatus aclnnQuantMaxGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *scale,
  int64_t           dstType,
  const char       *roundMode,
  aclTensor        *y,
  aclTensor        *amax,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnQuantMax(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnQuantMaxGetWorkspaceSize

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
      <td>待量化的输入张量，对应公式中x。</td>
      <td><ul><li>不支持空Tensor。</li><li>不支持0元素Tensor。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale（aclTensor*）</td>
      <td>输入</td>
      <td>量化缩放因子，对应公式中scale。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型固定为FLOAT。</li><li>shape固定为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>指定输出量化数据类型。0=HIFLOAT8，1=FLOAT8_E5M2，2=FLOAT8_E4M3。</td>
      <td><ul><li>取值范围为{0, 1, 2}。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode（char*）</td>
      <td>输入</td>
      <td>FP32转FP8的舍入模式。</td>
      <td><ul><li>不支持空指针。</li><li>取值需为Cast API支持的有效舍入模式。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>量化后的输出张量，对应公式中y。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型由dstType决定。</li><li>shape与x一致。</li></ul></td>
      <td>HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>amax（aclTensor*）</td>
      <td>输出</td>
      <td>x绝对值的最大值（per-tensor标量），对应公式中amax。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型需与x一致。</li><li>shape固定为[1]。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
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

  aclnnStatus：返回状态码，具体参见aclnn返回码。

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
      <td>x、scale、y、amax存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>scale的数据类型不是FLOAT。</td>
    </tr>
    <tr>
      <td>dstType取值不在{0, 1, 2}范围之内。</td>
    </tr>
    <tr>
      <td>roundMode为空指针或无效值。</td>
    </tr>
    <tr>
      <td>x的shape维度不在1-8范围之内，或scale、amax的shape不是[1]。</td>
    </tr>
  </tbody></table>

## aclnnQuantMax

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnQuantMaxGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见aclnn返回码。

## 约束说明

- aclnnQuantMax默认确定性实现。Max归约操作满足交换律和结合律，并行归约结果天然确定性。
- <term>Ascend 950PR/Ascend 950DT</term>：仅支持此产品，FP8数据类型（FLOAT8_E5M2、FLOAT8_E4M3、HIFLOAT8）为Ascend950（arch35）独有特性。
- x乘以scale的中间结果以FP32精度计算，若x为FLOAT16或BFLOAT16，需先提升至FP32再乘以scale后Cast到目标FP8类型。
- scale的shape固定为[1]，仅支持per-tensor量化，不支持per-channel量化。
- 不支持空Tensor和0元素Tensor。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考编译与运行样例。完整代码参见 [examples/test_aclnn_quant_max.cpp](../examples/test_aclnn_quant_max.cpp)。

```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_quant_max.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    // 1. 初始化 ACL 环境
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);

    // 2. 构造输入数据
    // 输入 x: shape [4, 8], dtype float32
    std::vector<int64_t> xShape = {4, 8};
    int64_t totalSize = GetShapeSize(xShape);
    std::vector<float> xHostData(totalSize);
    for (int64_t i = 0; i < totalSize; i++) {
        xHostData[i] = static_cast<float>(i - totalSize / 2) * 0.1f;  // [-1.6, -1.5, ..., 1.5]
    }

    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);

    // 输入 scale: shape [1], dtype float32, value 1.0
    std::vector<int64_t> scaleShape = {1};
    std::vector<float> scaleHostData = {1.0f};
    aclTensor* scale = nullptr;
    void* scaleDeviceAddr = nullptr;
    CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);

    // 3. 构造输出 tensor
    // 输出 y: shape 与 x 相同, dtype HIFLOAT8 (dstType=0)
    std::vector<uint8_t> yHostData(totalSize, 0);
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_HIFLOAT8, &y);

    // 输出 amax: shape [1], dtype 与 x 一致 (float32)
    std::vector<float> amaxHostData = {0.0f};
    aclTensor* amax = nullptr;
    void* amaxDeviceAddr = nullptr;
    CreateAclTensor(amaxHostData, scaleShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT, &amax);

    // 4. 设置算子属性
    int64_t dstType = 0;              // 0 = HIFLOAT8
    char roundMode[] = "cast_round";  // 舍入模式

    // 5. 调用 aclnnQuantMax 第一段接口：获取 workspaceSize 和 executor
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnQuantMaxGetWorkspaceSize(x, scale, dstType, roundMode, y, amax, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnQuantMaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的 workspaceSize 申请 device 内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 6. 调用 aclnnQuantMax 第二段接口：执行计算
    ret = aclnnQuantMax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMax failed. ERROR: %d\n", ret); return ret);

    // 7. 同步等待任务执行结束
    aclrtSynchronizeStream(stream);

    // 8. 释放资源
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(y);
    aclDestroyTensor(amax);
    aclrtFree(xDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(amaxDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
