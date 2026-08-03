# aclnnBn3dTrainingUpdate

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/bn3d_training_update)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：Bn3dTrainingUpdate算子用于3D BatchNorm训练流程中的"更新"环节，接收前驱
  Bn3dTrainingReduce算子产出的逐通道统计量（sum、square_sum），结合scale、offset对输入x做
  批归一化得到输出y；同时计算当前batch的save统计量（batch_mean、batch_variance）供反向传播
  复用，并以factor（等价于PyTorch的momentum）为EMA权重更新running mean与running variance
  （inplace写回输入meanRef、varianceRef）。

- 计算公式：

  记通道数 `C = sum.shape[0]`，reduce域元素个数 `num = x.size / C`，逐通道有：

  $$
  \mu = \frac{sum}{num}
  $$

  $$
  \sigma^2_{biased} = \frac{square\_sum}{num} - \mu^2
  $$

  $$
  y = \frac{x - \mu}{\sqrt{\sigma^2_{biased} + \epsilon}} \cdot scale + offset
  $$

  $$
  mean\_out = factor \cdot \mu + (1 - factor) \cdot mean
  $$

  $$
  variance\_out = factor \cdot \sigma^2_{unbiased} + (1 - factor) \cdot variance
  $$

  其中 $\sigma^2_{unbiased} = \frac{num}{num - 1} \cdot \sigma^2_{biased}$（Bessel修正）；
  当 `num == 1` 时Bessel修正分母为0，running variance不更新（保留旧值），`batch_variance`（有偏）正常输出。

  $$
  batch\_mean = \mu, \quad batch\_variance = \sigma^2_{biased}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，两段式API签名如下：必须先调用`aclnnBn3dTrainingUpdateGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnBn3dTrainingUpdate`接口执行计算。

```Cpp
aclnnStatus aclnnBn3dTrainingUpdateGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *sum,
  const aclTensor *squareSum,
  const aclTensor *scale,
  const aclTensor *offset,
  aclTensor       *meanRef,
  aclTensor       *varianceRef,
  double           factor,
  double           epsilon,
  const aclTensor *yOut,
  const aclTensor *batchMeanOut,
  const aclTensor *batchVarianceOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnBn3dTrainingUpdate(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnBn3dTrainingUpdateGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 271px">
    <col style="width: 330px">
    <col style="width: 223px">
    <col style="width: 101px">
    <col style="width: 190px">
    <col style="width: 145px">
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
      <td>表示3D批归一化的源数据张量。对应公式中的x。</td>
      <td>不支持空Tensor。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
      <td>4-5</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sum（const aclTensor*）</td>
      <td>输入</td>
      <td>前驱Bn3dTrainingReduce产出的逐通道求和。对应公式中的sum。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape为(C,)，C为x的通道数。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>squareSum（const aclTensor*）</td>
      <td>输入</td>
      <td>前驱Bn3dTrainingReduce产出的逐通道平方和。对应公式中的square_sum。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale（const aclTensor*）</td>
      <td>输入</td>
      <td>批归一化的缩放系数。对应公式中的scale。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>offset（const aclTensor*）</td>
      <td>输入</td>
      <td>批归一化的偏置项。对应公式中的offset。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>meanRef（aclTensor*）</td>
      <td>输入</td>
      <td>running mean（历史均值），EMA更新后被原地写回。对应公式中的mean。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li><li>inplace输入输出：调用完成后原tensor内容被更新。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>varianceRef（aclTensor*）</td>
      <td>输入</td>
      <td>running variance（历史方差），EMA更新后被原地写回。对应公式中的variance。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li><li>inplace输入输出：调用完成后原tensor内容被更新。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>factor（double）</td>
      <td>输入</td>
      <td>EMA权重，等价于PyTorch的momentum。对应公式中的factor。</td>
      <td>取值范围(0, 1]，默认值0.1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>归一化分母的防除零小常数，参与sqrt(var + epsilon)。对应公式中的epsilon。</td>
      <td>必须大于0，默认值1e-5。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（const aclTensor*）</td>
      <td>输出</td>
      <td>批归一化输出。对应公式中的y。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型与shape需要与x保持一致。</li></ul></td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
      <td>4-5</td>
      <td>√</td>
    </tr>
    <tr>
      <td>batchMeanOut（const aclTensor*）</td>
      <td>输出</td>
      <td>当前batch的save mean（= sum / num），供反向传播复用。对应公式中的batch_mean。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>batchVarianceOut（const aclTensor*）</td>
      <td>输出</td>
      <td>当前batch的有偏save variance（= square_sum/num - mean²），供反向传播复用。对应公式中的batch_variance。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape与sum保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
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
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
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
      <td>x, sum, squareSum, scale, offset, meanRef, varianceRef, yOut, batchMeanOut, batchVarianceOut存在空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>调用tiling时发生异常。</td>
    </tr>
  </tbody></table>

## aclnnBn3dTrainingUpdate

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnBn3dTrainingUpdateGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码。（具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)）

## 约束限制

- 确定性计算：aclnnBn3dTrainingUpdate默认确定性实现。

- 输入shape限制：x支持rank 4（NCHW）与rank 5（NCDHW）两种形状，通道数C = sum.shape[0]，
  即x中通道维度的大小必须与sum的shape[0]一致。

- 输入数据类型限制：x支持FLOAT16、FLOAT32、BFLOAT16；sum、squareSum、scale、offset、meanRef、
  varianceRef及统计输出均为FLOAT32。

- inplace语义：meanRef、varianceRef为inplace输入输出，调用完成后原tensor内容被EMA更新后的
  running统计量覆盖，调用方不应再复用其旧值。

- 输入值域限制：factor取值范围(0, 1]；epsilon必须大于0。当`num == 1`（如x.shape为[1,C,1,1,1]）时，
  Bessel修正分母为0，running variance不更新，batchVarianceOut（有偏）正常输出。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_bn3d_training_update.h"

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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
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
                    aclDataType dataType, aclTensor** tensor)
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> xShape = {2, 3, 4, 5};  // NCHW, C=3
    std::vector<int64_t> statShape = {3};

    void* xDeviceAddr = nullptr;
    void* sumDeviceAddr = nullptr;
    void* squareSumDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* meanDeviceAddr = nullptr;
    void* varianceDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* batchMeanDeviceAddr = nullptr;
    void* batchVarianceDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* sum = nullptr;
    aclTensor* squareSum = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* offset = nullptr;
    aclTensor* meanRef = nullptr;
    aclTensor* varianceRef = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* batchMeanOut = nullptr;
    aclTensor* batchVarianceOut = nullptr;

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t statShapeSize = GetShapeSize(statShape);

    std::vector<aclFloat16> xHostData(xShapeSize, aclFloatToFloat16(0.5f));
    std::vector<float> sumHostData(statShapeSize, 8.0f);
    std::vector<float> squareSumHostData(statShapeSize, 16.0f);
    std::vector<float> scaleHostData(statShapeSize, 1.0f);
    std::vector<float> offsetHostData(statShapeSize, 0.0f);
    std::vector<float> meanHostData(statShapeSize, 0.0f);
    std::vector<float> varianceHostData(statShapeSize, 1.0f);

    std::vector<aclFloat16> yHostData(xShapeSize, aclFloatToFloat16(0.0f));
    std::vector<float> batchMeanHostData(statShapeSize, 0.0f);
    std::vector<float> batchVarianceHostData(statShapeSize, 0.0f);

    double factor = 0.1;
    double epsilon = 1.0e-5;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumHostData, statShape, &sumDeviceAddr, aclDataType::ACL_FLOAT, &sum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(squareSumHostData, statShape, &squareSumDeviceAddr, aclDataType::ACL_FLOAT, &squareSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, statShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, statShape, &offsetDeviceAddr, aclDataType::ACL_FLOAT, &offset);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(meanHostData, statShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &meanRef);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(varianceHostData, statShape, &varianceDeviceAddr, aclDataType::ACL_FLOAT, &varianceRef);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(batchMeanHostData, statShape, &batchMeanDeviceAddr, aclDataType::ACL_FLOAT, &batchMeanOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(batchVarianceHostData, statShape, &batchVarianceDeviceAddr, aclDataType::ACL_FLOAT,
                          &batchVarianceOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnBn3dTrainingUpdateGetWorkspaceSize(x, sum, squareSum, scale, offset, meanRef, varianceRef, factor,
                                                  epsilon, yOut, batchMeanOut, batchVarianceOut, &workspaceSize,
                                                  &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnBn3dTrainingUpdate(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBn3dTrainingUpdate failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<aclFloat16> yRet(xShapeSize);
    ret = aclrtMemcpy(yRet.data(), xShapeSize * sizeof(aclFloat16), yDeviceAddr, xShapeSize * sizeof(aclFloat16),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y failed. ERROR: %d\n", ret); return ret);

    aclDestroyTensor(x);
    aclDestroyTensor(sum);
    aclDestroyTensor(squareSum);
    aclDestroyTensor(scale);
    aclDestroyTensor(offset);
    aclDestroyTensor(meanRef);
    aclDestroyTensor(varianceRef);
    aclDestroyTensor(yOut);
    aclDestroyTensor(batchMeanOut);
    aclDestroyTensor(batchVarianceOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(sumDeviceAddr);
    aclrtFree(squareSumDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(meanDeviceAddr);
    aclrtFree(varianceDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(batchMeanDeviceAddr);
    aclrtFree(batchVarianceDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
