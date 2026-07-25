# aclnnInTrainingReduceV2

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/in_training_reduce_v2)

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：`INTrainingReduceV2` 是 Instance Normalization（实例归一化）训练前向的 reduce（规约）阶段算子，与 `INTrainingUpdateV2` 配对使用。对每个实例通道 (n, c)，在其空间轴上分别求和与求平方和，输出统计量 `sum`（Σx）与 `squareSum`（Σx²）。规约仅沿空间轴，N 与 C 保留；输出为原始和，不做 1/R 缩放（均值/方差在下游 `INTrainingUpdateV2` 阶段计算）。
- 计算公式：

  $$
  sum_{(n,c)} = \sum_{spatial} x_{(n,c,\dots)}
  $$

  $$
  squareSum_{(n,c)} = \sum_{spatial} x_{(n,c,\dots)}^2
  $$

  其中 $x$ 为输入特征图，$sum$、$squareSum$ 为 per-(N,C) 的统计量（保留 N、C，空间轴规约为 1）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnInTrainingReduceV2GetWorkspaceSize”接口获取入参并根据计算流程所需workspace大小，再调用“aclnnInTrainingReduceV2”接口执行计算。

```Cpp
aclnnStatus aclnnInTrainingReduceV2GetWorkspaceSize(
  const aclTensor *x,
  aclTensor       *sum,
  aclTensor       *squareSum,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```Cpp
aclnnStatus aclnnInTrainingReduceV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnInTrainingReduceV2GetWorkspaceSize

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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>表示需要规约的输入特征图，对应公式中的`x`。</td>
      <td><ul><li>支持空Tensor。</li><li>仅沿空间轴规约，N、C轴保留。</li><li>支持的shape和格式有：4维（对应的格式为NCHW），5维（对应的格式为NCDHW），2-8维（对应的格式为ND，其中第0维为N轴、第1维为C轴，第2维起为规约轴）。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>NCHW、NCDHW、ND</td>
      <td>2~8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sum（aclTensor*）</td>
      <td>输出</td>
      <td>表示对x沿空间轴求和的结果，对应公式中的`sum`。</td>
      <td><ul><li>数据类型固定为FLOAT32，与输入`x`的dtype无关。</li><li>shape与输入`x`同rank，dim0=N、dim1=C与`x`一致，其余空间轴置1。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>与x同rank</td>
      <td>√</td>
    </tr>
    <tr>
      <td>squareSum（aclTensor*）</td>
      <td>输出</td>
      <td>表示对x沿空间轴求平方和的结果，对应公式中的`squareSum`。</td>
      <td><ul><li>数据类型固定为FLOAT32，与输入`x`的dtype无关。</li><li>shape与`sum`保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>与x同rank</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>如果传入参数是必选输入或输出，且是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>输入或输出的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>输入或输出的数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>输入x与输出sum、squareSum的shape关系不符合预期（空间轴未置1或N、C未对齐）。</td>
    </tr>
  </tbody></table>

## aclnnInTrainingReduceV2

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInTrainingReduceV2GetWorkspaceSize获取。</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：aclnnInTrainingReduceV2默认确定性实现（相同输入产生相同输出）。
- 数据类型约束：输出`sum`、`squareSum`恒为FLOAT32，与输入`x`的dtype无关。
- 计算语义约束：输出为原始和（Σx、Σx²），不做1/R缩放；均值/方差由下游`INTrainingUpdateV2`计算。
- 数据格式约束：输入`x`支持NCHW、NCDHW、ND三种格式。NCHW要求4维，NCDHW要求5维，ND要求2~8维。
- shape约束：输出`sum`、`squareSum`与输入`x`同rank，dim0(N)、dim1(C)与`x`一致，其余空间轴置1。
- 边界值场景说明：当输入是Inf时，输出为Inf；当输入是NaN时，输出为NaN。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_in_training_reduce_v2.h"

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
                    aclDataType dataType, aclTensor** tensor, aclFormat format)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(),
                              shape.size(), *deviceAddr);
    return 0;
}

int main(int argc, char* argv[])
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    void* xDeviceAddr = nullptr;
    void* sumDeviceAddr = nullptr;
    void* squareSumDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* sum = nullptr;
    aclTensor* squareSum = nullptr;

    // 输入 x 为 4D NCHW，规约仅沿空间轴（H、W），N、C 保留；
    // 输出 sum/squareSum 的空间轴置 1（keepdims），即 [N, C, 1, 1]，dtype 恒 FLOAT。
    std::vector<int64_t> xShape = {1, 2, 3, 4};
    std::vector<int64_t> sumShape = {1, 2, 1, 1};
    std::vector<int64_t> squareSumShape = {1, 2, 1, 1};
    std::vector<float> xHostData(24, 1);
    std::vector<float> sumHostData(2, 0);
    std::vector<float> squareSumHostData(2, 0);

    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x, aclFormat::ACL_FORMAT_NCHW);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建sum aclTensor
    ret = CreateAclTensor(sumHostData, sumShape, &sumDeviceAddr, aclDataType::ACL_FLOAT, &sum,
                          aclFormat::ACL_FORMAT_ND);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建squareSum aclTensor
    ret = CreateAclTensor(squareSumHostData, squareSumShape, &squareSumDeviceAddr, aclDataType::ACL_FLOAT, &squareSum,
                          aclFormat::ACL_FORMAT_ND);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnInTrainingReduceV2第一段接口
    ret = aclnnInTrainingReduceV2GetWorkspaceSize(x, sum, squareSum, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInTrainingReduceV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    // 调用aclnnInTrainingReduceV2第二段接口
    ret = aclnnInTrainingReduceV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInTrainingReduceV2 failed. ERROR: %d\n", ret); return ret);
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto sumSize = GetShapeSize(sumShape);
    std::vector<float> sumResultData(sumSize, 0);
    ret = aclrtMemcpy(sumResultData.data(), sumResultData.size() * sizeof(sumResultData[0]), sumDeviceAddr,
                      sumSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy sum result from device to host failed. ERROR: %d\n", ret);
              return ret);
    auto squareSumSize = GetShapeSize(squareSumShape);
    std::vector<float> squareSumResultData(squareSumSize, 0);
    ret = aclrtMemcpy(squareSumResultData.data(), squareSumResultData.size() * sizeof(squareSumResultData[0]),
                      squareSumDeviceAddr, squareSumSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy squareSum result from device to host failed. ERROR: %d\n", ret);
              return ret);

    for (int64_t i = 0; i < sumSize; i++) {
        LOG_PRINT("sum[%ld] is: %f\n", i, sumResultData[i]);
    }
    for (int64_t i = 0; i < squareSumSize; i++) {
        LOG_PRINT("squareSum[%ld] is: %f\n", i, squareSumResultData[i]);
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(x);
    aclDestroyTensor(sum);
    aclDestroyTensor(squareSum);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(xDeviceAddr);
    aclrtFree(sumDeviceAddr);
    aclrtFree(squareSumDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
