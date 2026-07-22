# aclnnGroupedDynamicMxQuantWithDualAxis

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/quant/grouped_dynamic_mx_quant_with_dual_axis)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 接口功能：对二维输入 x 进行分组动态 MX 双轴量化。算子在单次调用中基于 groupIndex 完成 -1 轴和 -2 轴量化，输出 y1Out、mxscale1Out、y2Out 和 mxscale2Out。两个量化轴均依据 groupIndex 确定分组范围：在各分组内，-1 轴按列方向进行 MX 量化，-2 轴按行方向进行 MX 量化。
- 计算说明：量化以 32 个元素为一个 MX block。scaleAlg = 1 时，每个 block 生成 FLOAT8_E8M0 类型 scale，并使用该 scale 将 block 内元素转换为 dstDtype 指定的数据类型。

- 计算公式：

  对一个MX block内的输入数据：

  $$
  D^{b}=[d^{i}]_{i=1}^{k},\quad k=32
  $$

  计算block内元素的最大绝对值：

  $$
  Amax(D^{b})=\max_i(|d^{i}|)
  $$

  当scaleAlg=1时，根据目标FP8类型最大可表示值计算FP32 scale：

  $$
  S_{fp32}^{b}=\frac{Amax(D^{b})}{Amax(dstDtype)}
  $$

  从块缩放因子$S_{fp32}^{b}$中提取无偏指数$E_{int}^{b}$和尾数$M_{fixp}^{b}$。

  为保证量化时不溢出，对指数进行向上取整，且在FP8可表示的范围内：

  $$
  E_{int}^{b} = \begin{cases}
    E_{int}^{b} + 1, & \text{如果} S_{fp32}^{b} \text{为正规数，且} E_{int}^{b} < 254 \text{且} M_{fixp}^{b} > 0 \\
    E_{int}^{b} + 1, & \text{如果} S_{fp32}^{b} \text{为非正规数，且} M_{fixp}^{b} > 0.5 \\
    E_{int}^{b}, & \text{否则}
  \end{cases}
  $$

  计算块缩放因子：

  $$
  S_{ue8m0}^{b}=2^{E_{int}^{b}}
  $$

  计算块转换因子：

  $$
  R_{fp32}^{b}=\frac{1}{fp32(S_{ue8m0}^{b})}
  $$

  对block内每个元素执行量化：

  $$
  p_i=cast\_to\_dst\_type(d^{i}\times R_{fp32}^{b},roundMode)
  $$

  输出该block对应的scale和量化结果：

  $$
  (S_{ue8m0}^{b},[p_i]_{i=1}^{k})
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用aclnnGroupedDynamicMxQuantWithDualAxisGetWorkspaceSize接口获取计算所需workspace大小以及包含算子计算流程的执行器，再调用aclnnGroupedDynamicMxQuantWithDualAxis接口执行计算。

```cpp
aclnnStatus aclnnGroupedDynamicMxQuantWithDualAxisGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *groupIndex,
  char            *roundModeOptional,
  int64_t scaleAlg,
  int64_t dstDtype,
  double maxDtypeValue,
  const aclTensor *y1Out,
  const aclTensor *mxscale1Out,
  const aclTensor *y2Out,
  const aclTensor *mxscale2Out,
  uint64_t *workspaceSize,
  aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnGroupedDynamicMxQuantWithDualAxis(
  void *workspace,
  uint64_t workspaceSize,
  aclOpExecutor *executor,
  aclrtStream stream)
```

## aclnnGroupedDynamicMxQuantWithDualAxisGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>待量化的输入Tensor，对应公式中的输入数据D。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape为[M,N]。</li><li>N需要能被64整除。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndex（aclTensor*）</td>
      <td>输入</td>
      <td>量化分组索引，采用cumsum形式描述各group边界。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape为[G]。</li><li>每个元素表示一个group的结束行索引。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundModeOptional（char*）</td>
      <td>属性</td>
      <td>量化结果转换到目标输出y类型时使用的舍入模式。</td>
      <td><ul><li>可选参数，默认值为"rint"。</li><li>仅支持取值"rint"。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg（int64_t）</td>
      <td>属性</td>
      <td>mxscale1Out和mxscale2Out的scale计算算法。</td>
      <td><ul><li>可选参数。</li><li>取值为0代表场景1，取值为1代表场景2。</li><li>当y1Out/y2Out数据类型为FLOAT4_E2M1FN_X2、FLOAT4_E1M2FN_X2时仅支持取值为0。</li><li>当y1Out/y2Out数据类型为FLOAT8_E5M2、FLOAT8_E4M3FN2时仅支持取值为1。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstDtype（int64_t）</td>
      <td>属性</td>
      <td>y1Out和y2Out的目标输出数据类型。</td>
      <td><ul><li>类型范围为{35, 36, 40, 41}。</li><li>取值35表示FLOAT8_E5M2，36表示FLOAT8_E4M3FN，40表示FLOAT4_E2M1，41表示FLOAT4_E1M2。</li><li>仅支持35和36。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxDtypeValue（double）</td>
      <td>属性</td>
      <td>在scaleAlg=2时使用，指示计算scale时除的目标数据类型最大值。</td>
      <td><ul><li>可选参数，默认值为0.0。</li><li>为FLOAT4输出时的预留参数。</li></ul></td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示x量化-1轴后的对应结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需要与x一致，为[M,N]。</li><li>数据类型由调用者预分配Tensor时指定，且需要与dstDtype一致。</li></ul></td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mxscale1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示-1轴每个分组对应的量化尺度。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape为[M,ceil(N/64),2]。</li><li>最后一维每2个scale成对存放；N方向按32个元素生成一个scale，并进行偶数pad，pad填充值为0。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示x量化-2轴后的对应结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape需要与x一致，为[M,N]。</li><li>数据类型由调用者预分配Tensor时指定，且需要与dstDtype一致。</li></ul></td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mxscale2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示-2轴每个分组对应的量化尺度。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape为[floor(M/64)+G,N,2]，其中G为groupIndex元素个数。</li><li>倒数第二维方向按32个元素生成一个scale，并进行偶数pad。</li><li>mxscale2Out输出需要对每两行数据进行交织处理。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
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
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1056px"><colgroup>
  <col style="width: 253px">
  <col style="width: 126px">
  <col style="width: 677px">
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
      <td>x、groupIndex、y1Out、mxscale1Out、y2Out、mxscale2Out、workspaceSize或executor为空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x、groupIndex、y1Out、mxscale1Out、y2Out或mxscale2Out的数据类型、数据格式或shape不在支持范围内。</td>
    </tr>
    <tr>
      <td>x为空Tensor、不是2维ND Tensor，或x.shape[1]不能被64整除。</td>
    </tr>
    <tr>
      <td>groupIndex为空Tensor、不是1维ND Tensor、元素值不满足非递减要求，或最后一个元素不等于x.shape[0]。</td>
    </tr>
    <tr>
      <td>roundModeOptional、scaleAlg、dstDtype或maxDtypeValue不在支持取值范围内。</td>
    </tr>
    <tr>
      <td>输出Tensor的shape与接口要求不一致。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前平台不在支持的平台范围内。</td>
    </tr>
  </tbody></table>

## aclnnGroupedDynamicMxQuantWithDualAxis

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>Device侧workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>Device侧workspace大小，由第一段接口aclnnGroupedDynamicMxQuantWithDualAxisGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnGroupedDynamicMxQuantWithDualAxis支持确定性计算。
- N需要64对齐。
- y1Out和y2Out的shape需要与x一致，均为[M,N]齐；y1Out和y2Out的数据类型需要与dstDtype指定的目标类型一致。
- mxscale1Out的shape由x决定，需要为[M,ceil(N/64),2]；mxscale2Out的shape由x和groupIndex共同决定，需要为[floor(M/64)+G,N,2]，其中G为groupIndex元素个数。
- groupIndex的最后一个元素需要等于x.shape[0]，采用 cumsum 模式，每个值表示对应 group 的行数累积值，groupIndex的每个元素值需要大于0且最后一个元素值等于M。


## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参见[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <cstdio>
#include <limits>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_dynamic_mx_quant_with_dual_axis.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        if (i != 0 && shapeSize > INT64_MAX / i) {
            return -1;
        }
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    *stream = nullptr;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return ACL_SUCCESS;
}

class AclEnvironmentGuard {
public:
    AclEnvironmentGuard(int32_t deviceId, aclrtStream stream) : deviceId_(deviceId), stream_(stream) {}

    ~AclEnvironmentGuard()
    {
        aclrtDestroyStream(stream_);
        aclrtResetDevice(deviceId_);
        aclFinalize();
    }

private:
    int32_t deviceId_;
    aclrtStream stream_;
};

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    const int64_t shapeSize = GetShapeSize(shape);
    if (shapeSize <= 0 || hostData.size() != static_cast<size_t>(shapeSize) ||
        static_cast<uint64_t>(shapeSize) > std::numeric_limits<size_t>::max() / sizeof(T)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const size_t size = static_cast<size_t>(shapeSize) * sizeof(T);
    *deviceAddr = nullptr;
    *tensor = nullptr;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

int CopyAndPrintOutput(const char* name, std::vector<uint8_t>& hostData, void* deviceAddr)
{
    auto ret = aclrtMemcpy(hostData.data(), hostData.size() * sizeof(uint8_t), deviceAddr,
                           hostData.size() * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    constexpr size_t PRINT_COUNT = 10;
    std::printf("%s first 10 elements:\n", name);
    for (size_t i = 0; i < PRINT_COUNT && i < hostData.size(); i++) {
        std::printf("%s[%zu] = %u\n", name, i, static_cast<unsigned int>(hostData[i]));
    }
    return ACL_SUCCESS;
}

int aclnnGroupedDynamicMxQuantWithDualAxisTest(int32_t deviceId)
{
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclEnvironmentGuard environmentGuard(deviceId, stream);

    // x shape: [M, N] = [256, 1024], N must be 64-aligned
    constexpr int64_t M = 256;
    constexpr int64_t N = 1024;
    constexpr int64_t BLOCK_SIZE = 32;
    constexpr int64_t SCALE_PAIR = 2;
    constexpr int64_t SCALE_AXIS_UNIT = BLOCK_SIZE * SCALE_PAIR;
    constexpr int64_t G = 4; // 4 groups, each has 64 rows

    std::vector<int64_t> xShape = {M, N};
    std::vector<int64_t> groupIndexShape = {G};
    std::vector<int64_t> mxscale1OutShape = {M, N / SCALE_AXIS_UNIT, SCALE_PAIR};
    std::vector<int64_t> mxscale2OutShape = {M / SCALE_AXIS_UNIT + G, N, SCALE_PAIR};

    // groupIndex: cumsum, last element must equal M
    std::vector<int64_t> groupIndexHostData = {64, 128, 192, 256};

    // x data: BF16 (uint16_t storage), fill with deterministic pattern
    std::vector<uint16_t> xHostData(M * N, 0);
    for (int64_t i = 0; i < M * N; i++) {
        xHostData[i] = static_cast<uint16_t>((i % 200) - 100);
    }

    // output buffers
    std::vector<uint8_t> y1OutHostData(M * N, 0);
    std::vector<uint8_t> y2OutHostData(M * N, 0);
    std::vector<uint8_t> mxscale1OutHostData(GetShapeSize(mxscale1OutShape), 0);
    std::vector<uint8_t> mxscale2OutHostData(GetShapeSize(mxscale2OutShape), 0);

    // attributes
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t scaleAlg = 1;  // cuBLAS
    int64_t dstDtype = 36; // FLOAT8_E4M3FN
    double maxDtypeValue = 0.0;

    void* xDeviceAddr = nullptr;
    void* groupIndexDeviceAddr = nullptr;
    void* y1OutDeviceAddr = nullptr;
    void* mxscale1OutDeviceAddr = nullptr;
    void* y2OutDeviceAddr = nullptr;
    void* mxscale2OutDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* groupIndex = nullptr;
    aclTensor* y1Out = nullptr;
    aclTensor* mxscale1Out = nullptr;
    aclTensor* y2Out = nullptr;
    aclTensor* mxscale2Out = nullptr;

    // create x (BF16)
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(x, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // create groupIndex (INT64)
    ret = CreateAclTensor(groupIndexHostData, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT64,
                          &groupIndex);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> groupIndexTensorPtr(groupIndex, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> groupIndexDeviceAddrPtr(groupIndexDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // create y1Out (FLOAT8_E4M3FN)
    ret = CreateAclTensor(y1OutHostData, xShape, &y1OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y1Out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> y1OutTensorPtr(y1Out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> y1OutDeviceAddrPtr(y1OutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // create mxscale1Out (FLOAT8_E8M0)
    ret = CreateAclTensor(mxscale1OutHostData, mxscale1OutShape, &mxscale1OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                          &mxscale1Out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> mxscale1OutTensorPtr(mxscale1Out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> mxscale1OutDeviceAddrPtr(mxscale1OutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // create y2Out (FLOAT8_E4M3FN)
    ret = CreateAclTensor(y2OutHostData, xShape, &y2OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y2Out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> y2OutTensorPtr(y2Out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> y2OutDeviceAddrPtr(y2OutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // create mxscale2Out (FLOAT8_E8M0)
    ret = CreateAclTensor(mxscale2OutHostData, mxscale2OutShape, &mxscale2OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0,
                          &mxscale2Out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> mxscale2OutTensorPtr(mxscale2Out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> mxscale2OutDeviceAddrPtr(mxscale2OutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // first-stage API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnGroupedDynamicMxQuantWithDualAxisGetWorkspaceSize(x, groupIndex, roundModeOptional, scaleAlg, dstDtype,
                                                                 maxDtypeValue, y1Out, mxscale1Out, y2Out, mxscale2Out,
                                                                 &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // allocate workspace
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // second-stage API
    ret = aclnnGroupedDynamicMxQuantWithDualAxis(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // sync
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CopyAndPrintOutput("y1Out", y1OutHostData, y1OutDeviceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyAndPrintOutput("mxscale1Out", mxscale1OutHostData, mxscale1OutDeviceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyAndPrintOutput("y2Out", y2OutHostData, y2OutDeviceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyAndPrintOutput("mxscale2Out", mxscale2OutHostData, mxscale2OutDeviceAddr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    return ACL_SUCCESS;
}

int main() { return aclnnGroupedDynamicMxQuantWithDualAxisTest(0); }

```
