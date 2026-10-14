# aclnnDynamicHiF4Quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：对输入张量进行基于HiF4（HiFloat4）量化规范的动态量化，采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4）。

- 计算公式：

  对输入张量x沿指定axis方向按64个元素为一组（Block），计算三层缩放因子Ea/Eb/Ec，将输入值归一化后量化为S1P2格式的HiFloat4元素。

  最终数值通过三层缩放因子组合计算：

  `final_value = element_value × Ec × Eb × Ea`

  其中：
  - Ea: Block Scale，E6M2格式（8-bit），64元素共享
  - Eb: Sub-block Scale，E1M0格式（1-bit），8元素共享
  - Ec: Micro-block Scale，E1M0格式（1-bit），4元素共享

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnDynamicHiF4QuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnDynamicHiF4Quant"接口执行计算。

```Cpp
aclnnStatus aclnnDynamicHiF4QuantGetWorkspaceSize(
    const aclTensor* x,
    int64_t axis,
    int64_t scale_alg,
    const aclTensor* y,
    const aclTensor* scale,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
```

```Cpp
aclnnStatus aclnnDynamicHiF4Quant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
```

## aclnnDynamicHiF4QuantGetWorkspaceSize

- **参数说明**：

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
    </tr></thead>
  <tbody>
    <tr>
      <td>x (aclTensor*)</td>
      <td>输入</td>
      <td>表示算子输入的Tensor。计算公式中的输入x。</td>
      <td><ul><li>支持空Tensor。</li><li>输入x的维度范围为[2, 7]。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-7维</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis (int64_t)</td>
      <td>输入</td>
      <td>量化轴。</td>
      <td><ul><li>仅支持取值-1或-2。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>标量</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg</td>
      <td>输入</td>
      <td>Eb/Ec缩放因子比较阈值选择。</td>
      <td><ul><li>可选值0、1，默认0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>标量</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>输出</td>
      <td>表示量化后的输出Tensor。对应公式中的y。S1P2格式量化输出。</td>
      <td><ul><li>支持空Tensor。</li><li>shape的维度与x保持一致。</li><li>数据类型支持HIFLOAT4。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>与x相同</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale (aclTensor*)</td>
      <td>输出</td>
      <td>三层缩放因子拼接输出。</td>
      <td><ul><li>支持空Tensor。</li><li>rank(scale) = rank(x) + 1，先复制x完整shape，将axis那一维替换为ceil(dim / 64)，末尾追加维1。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>见形状推导</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **形状推导规则**：

  y.shape与x.shape相同（S1P2打包格式，元素个数一致）。

  `rank(scale) = rank(x) + 1`，先复制x完整shape，将axis那一维替换为 `ceil(dim / 64)`，末尾追加维1。

  以x.shape = [1024, 512] 为例：
  - axis=-1时：y.shape = [1024, 512]，scale.shape = [1024, ceil(512/64), 1] = [1024, 8, 1]
  - axis=-2时：y.shape = [1024, 512]，scale.shape = [ceil(1024/64), 512, 1] = [16, 512, 1]

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1048px"><colgroup>
  <col style="width: 319px">
  <col style="width: 108px">
  <col style="width: 621px">
  </colgroup>
  <thead>
  <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
  </tr></thead>
  <tbody>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>x、y、scale的数据类型不在支持的范围之内。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="9">561002</td>
      <td>x、y、scale的shape不满足校验条件。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>x的维度不在[2,7]范围内。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>axis不是-1或-2。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>axis=-1时，x尾轴不是64的倍数。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>axis=-2时，x的-1和-2轴不是64的倍数。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>scale_alg取值不是0或1。</td>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_RUNTIME_ERROR</td>
      <td rowspan="2">361001</td>
      <td>当前平台不在支持的平台范围内。</td>
  </tr>
  </tbody></table>

## aclnnDynamicHiF4Quant

- **参数说明**：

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDynamicHiF4QuantGetWorkspaceSize获取。</td>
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

## 约束说明

- 输入x的维度范围为[2, 7]
- axis仅支持-1和-2
- axis=-1时，输入x的尾轴（-1轴）大小必须为64的倍数
- axis=-2时，输入x的-1轴和-2轴大小都必须为64的倍数
- scale_alg仅支持0和1，默认0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8
- 输出scale为HIFLOAT4_SCALE格式，存储打包的三层缩放因子（每Block 4字节：Ea + Eb + Ec打包）

## 调用示例

```Cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_hi_f4_quant.h"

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
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // x shape: [2, 128], last dim is multiple of 64
    std::vector<int64_t> xShape = {2, 128};
    std::vector<int64_t> yShape = {2, 128};
    // scale shape: ceil(128/64)=2 on axis=-1, append dim 1 => [2, 2, 1]
    std::vector<int64_t> scaleShape = {2, 2, 1};

    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    aclTensor* scale = nullptr;

    // x: FP16, 2*128 elements, each 2 bytes
    int64_t xElementNum = GetShapeSize(xShape);
    std::vector<aclFloat16> xHostData(xElementNum, 0);
    for (int64_t i = 0; i < xElementNum; i++) {
        xHostData[i] = aclFloat16(i % 10 + 1);
    }

    // y: HIFLOAT4, each element 4-bit (0.5 byte), packed as uint8
    // aclrtMalloc size = elementCount * sizeof(element) = xElementNum * 0.5 = xElementNum / 2 bytes
    // Host side uses uint8_t vector, size = xElementNum / 2
    int64_t yElementNum = xElementNum;
    size_t yBytes = yElementNum / 2;
    std::vector<uint8_t> yHostData(yBytes, 0);

    // scale: HIFLOAT4_SCALE,本质上每个元素为 float32 (4 bytes)
    // scaleShape = [2, 2, 1], total elements = 4
    int64_t scaleElementNum = GetShapeSize(scaleShape);
    size_t scaleBytes = scaleElementNum * sizeof(float);
    std::vector<float> scaleHostData(scaleElementNum, 0.0f);

    size_t xBytes = xElementNum * sizeof(aclFloat16);
    ret = aclrtMalloc(&xDeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(xDeviceAddr, xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&yDeviceAddr, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc y failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(yDeviceAddr, yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy y failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&scaleDeviceAddr, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc scale failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(scaleDeviceAddr, scaleBytes, scaleHostData.data(), scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy scale failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> xStrides = {128, 1};
    std::vector<int64_t> yStrides = {128, 1};
    std::vector<int64_t> scaleStrides = {2, 1, 1};

    x = aclCreateTensor(
        xShape.data(), xShape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, xShape.data(), xShape.size(), xDeviceAddr);
    CHECK_RET(x != nullptr, LOG_PRINT("aclCreateTensor x failed.\n"); return 1);

    y = aclCreateTensor(
        yShape.data(), yShape.size(), aclDataType::ACL_HIFLOAT4, yStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, yShape.data(), yShape.size(), yDeviceAddr);
    CHECK_RET(y != nullptr, LOG_PRINT("aclCreateTensor y failed.\n"); return 1);

    scale = aclCreateTensor(
        scaleShape.data(), scaleShape.size(), aclDataType::ACL_HIFLOAT4_SCALE, scaleStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDeviceAddr);
    CHECK_RET(scale != nullptr, LOG_PRINT("aclCreateTensor scale failed.\n"); return 1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    int64_t axis = -1;
    int64_t scaleAlg = 0;

    ret = aclnnDynamicHiF4QuantGetWorkspaceSize(x, axis, scaleAlg, y, scale, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnDynamicHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicHiF4Quant failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Copy out y: HIFLOAT4, yBytes = yElementNum / 2
    std::vector<uint8_t> yResultData(yBytes, 0);
    ret = aclrtMemcpy(yResultData.data(), yBytes, yDeviceAddr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y result from device to host failed. ERROR: %d\n", ret); return ret);

    // Copy out scale: HIFLOAT4_SCALE, 本质float32
    std::vector<float> scaleResultData(scaleElementNum, 0.0f);
    ret = aclrtMemcpy(scaleResultData.data(), scaleBytes, scaleDeviceAddr, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scale result from device to host failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("---- y result (HIFLOAT4 packed as uint8) ----\n");
    for (int64_t i = 0; i < std::min(static_cast<int64_t>(yBytes), int64_t(16)); i++) {
        LOG_PRINT("y[%ld] = 0x%02x\n", i, yResultData[i]);
    }
    LOG_PRINT("---- scale result (HIFLOAT4_SCALE, float32) ----\n");
    for (int64_t i = 0; i < scaleElementNum; i++) {
        LOG_PRINT("scale[%ld] = %f\n", i, scaleResultData[i]);
    }

    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(scale);

    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
