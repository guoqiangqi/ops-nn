# aclnnDynamicBlockHiF4Quant

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/9.2.0/quant/dynamic_block_hi_f4_quant)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT</term>                                   |    √     |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：对输入张量进行基于HiF4（HiFloat4）量化规范的动态量化，采用三层分层缩放架构（Block=64×64 + Sub-block=8×8 + Micro-block=4×4），同时对-1轴和-2轴方向按64×64基本块进行在线量化，并将三层缩放因子组合为 scale1、scale2 输出。

- 计算公式：

  本算子将输入按 64×64 基本块（Block）、8×8 子块（Sub-block）、4×4 微块（Micro-block）三层粒度划分，逐层计算缩放因子 Ea/Eb/Ec，将输入值归一化后按 round_mode 量化为 S1P2（E1M2，4-bit）格式的 HiFloat4 元素，量化公式如下：
  $$
  y_{(i,j)} = \text{cast\_to\_s1p2}\left(\frac{x_{(i,j)}}{Ea_b \times Eb_{s} \times Ec_{m}},\ \text{round\_mode}\right)
  $$

  其中：
  - $Ea_b$：Block Scale（E6M2 格式，8-bit），每个 64×64 基本块共享一个，`Ea = (1 + M × 0.25) × 2^(E - 48)`；
  - $Eb_s$：Sub-block Scale（E1M0 格式，1-bit），每个 8×8 子块共享一个，取值 {1, 2}；
  - $Ec_m$：Micro-block Scale（E1M0 格式，1-bit），每个 4×4 微块共享一个，取值 {1, 2}；
  - $\text{cast\_to\_s1p2}(\cdot)$：按 round_mode 取整后转换为 S1P2（E1M2）4-bit 编码。

  具体计算分以下步骤：

  1. 将输入沿 -1、-2 轴方向划分为多个 64×64 的基本块，记基本块为 $Block_b$。

  2. 求每个基本块内所有元素的绝对值最大值：
     $$
     Vmax_b = \max_{(i,j)\,\in\,Block_b}\ |x_{(i,j)}|
     $$

  3. 将 $Vmax_b$ 归一化并转换为 E6M2 编码的块缩放因子 $Ea_b$，并计算其倒数：
     $$
     Ea_b = \text{cast\_e6m2}\left(Vmax_b \times \text{bias}\right),\qquad
     Ea_b = (1 + M \times 0.25) \times 2^{(E - 48)}
     $$
     $$
     Ea_b^{-1} = \frac{1}{Ea_b}
     $$

  4. 在每个 64×64 基本块内按 8×8 划分 64 个子块，求每个子块内元素的绝对值最大值 $Vmax_s$，并按如下规则计算子块缩放因子 $Eb_s \in \{1, 2\}$：
     $$
     Eb_s =
     \begin{cases}
     2, & Vmax_s \times \dfrac{1}{Ea_b} \ge thresh_{Eb} \\
     1, & \text{其它}
     \end{cases}
     $$

  5. 在每个 8×8 子块内按 4×4 划分 4 个微块，求每个微块内元素的绝对值最大值 $Vmax_m$，并按如下规则计算微块缩放因子 $Ec_m \in \{1, 2\}$：
     $$
     Ec_m =
     \begin{cases}
     2, & Vmax_m \times \dfrac{1}{Ea_b} \times \dfrac{1}{Eb_s} \ge thresh_{Ec} \\
     1, & \text{其它}
     \end{cases}
     $$

     Eb/Ec 的比较阈值由属性 `scale_alg` 决定：

     - `scale_alg = 0`（默认）：$thresh_{Eb} = 4$，$thresh_{Ec} = 2$；
     - `scale_alg = 1`：$thresh_{Eb} = 3.75$，$thresh_{Ec} = 1.875$。

  6. 计算每个微块的综合缩放因子 $tmpScale$，并将输入值与综合缩放因子相乘、按 round_mode 取整后转换为 S1P2 编码，得到量化输出 $y$：
     $$
     tmpScale = \frac{1}{Ea_b \times Eb_s \times Ec_m}
     $$
     $$
     y_{(i,j)} = \text{cast\_to\_s1p2}\left(x_{(i,j)} \times tmpScale,\ \text{round\_mode}\right)
     $$

  7. 将每个基本块的 $Ea_b$、各子块的 $Eb_s$、各微块的 $Ec_m$ 三级缩放因子打包为 HIFLOAT4_SCALE，沿 -1 轴方向输出 scale1、沿 -2 轴方向输出 scale2。

  量化过程与还原互为逆过程，反量化时数值通过三层缩放因子组合还原：
  $$
  x_{(i,j)} \approx y_{(i,j)} \times Ea_b \times Eb_s \times Ec_m
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnDynamicBlockHiF4QuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnDynamicBlockHiF4Quant"接口执行计算。

```Cpp
aclnnStatus aclnnDynamicBlockHiF4QuantGetWorkspaceSize(
    const aclTensor* x,
    char* round_mode,
    int64_t scale_alg,
    const aclTensor* y,
    const aclTensor* scale1,
    const aclTensor* scale2,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
```

```Cpp
aclnnStatus aclnnDynamicBlockHiF4Quant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
```

## aclnnDynamicBlockHiF4QuantGetWorkspaceSize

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
      <td><ul><li>支持空Tensor。</li><li>输入x的维度范围为[2, 7]。</li><li>输入x的-1轴和-2轴大小必须为64的倍数。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-7维</td>
      <td>√</td>
    </tr>
    <tr>
      <td>roundMode</td>
      <td>输入</td>
      <td>取整模式。</td>
      <td><ul><li>可选值"rint"、"trunc"，默认"rint"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg</td>
      <td>输入</td>
      <td>Eb/Ec 缩放因子比较阈值选择。</td>
      <td><ul><li>可选值0、1，默认0。0=mse_first（建议PTQ推理场景使用）；1=unbiased（建议训练场景使用）。</li></ul></td>
      <td>INT</td>
      <td>-</td>
      <td>-</td>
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
      <td>-</td>
    </tr>
    <tr>
      <td>scale1 (aclTensor*)</td>
      <td>输出</td>
      <td>三层缩放因子拼接输出（-1轴方向）。</td>
      <td><ul><li>支持空Tensor。</li><li>rank(scale1) = rank(x) + 1，先复制x完整shape，将-1轴那一维替换为ceil(dim / 64)，末尾追加维1。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>见形状推导</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale2 (aclTensor*)</td>
      <td>输出</td>
      <td>三层缩放因子拼接输出（-2轴方向）。</td>
      <td><ul><li>支持空Tensor。</li><li>rank(scale2) = rank(x) + 1，先复制x完整shape，将-2轴那一维替换为ceil(dim / 64)，末尾追加维1。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>见形状推导</td>
      <td>-</td>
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

  y.shape 与 x.shape 相同（S1P2打包格式，元素个数一致）。

  `rank(scale1) = rank(x) + 1`，先复制 x 完整 shape，将 -1 轴那一维替换为 `ceil(dim / 64)`，末尾追加维 1。

  `rank(scale2) = rank(x) + 1`，先复制 x 完整 shape，将 -2 轴那一维替换为 `ceil(dim / 64)`，末尾追加维 1。

  以 x.shape = [128, 128] 为例：
  - scale1.shape = [128, ceil(128/64), 1] = [128, 2, 1]
  - scale2.shape = [ceil(128/64), 128, 1] = [2, 128, 1]

  以 x.shape = [32, 128, 128] 为例：
  - scale1.shape = [32, 128, 2, 1]
  - scale2.shape = [32, 2, 128, 1]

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
      <td>x、y、scale1、scale2的数据类型不在支持的范围之内。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="9">561002</td>
      <td>x、y、scale1、scale2的shape不满足校验条件。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>x的维度不在[2,7]范围内。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>round_mode取值不是rint或trunc。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>scale_alg取值不是0或1。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>x的-1轴不是64的倍数。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td>x的-2轴不是64的倍数。</td>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_RUNTIME_ERROR</td>
      <td rowspan="2">361001</td>
      <td>当前平台不在支持的平台范围内。</td>
  </tr>
  </tbody></table>

## aclnnDynamicBlockHiF4Quant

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnDynamicBlockHiF4QuantGetWorkspaceSize获取。</td>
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
- 输入x的-1轴和-2轴大小必须为64的倍数
- round_mode仅支持"rint"和"trunc"，默认"rint"
- scale_alg仅支持0和1，默认0。默认0。0=mse_first（建议PTQ推理场景使用）；1=unbiased（建议训练场景使用）
- 输出y为HIFLOAT4格式（S1P2）
- 输出scale1/scale2为HIFLOAT4_SCALE格式，存储打包的三层缩放因子（每Block 4字节：Ea + Eb + Ec打包）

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
#include "aclnnop/aclnn_dynamic_block_hi_f4_quant.h"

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
        strides[i] = strides[i + 1] * shape[i + 1];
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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // x shape=[128, 128], bf16，-1轴和-2轴均为64的倍数
    std::vector<int64_t> xShape = {128, 128};
    int64_t xSize = GetShapeSize(xShape);
    std::vector<int16_t> xHostData(xSize, 1);
    void* xDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    CreateAclTensor(xHostData, xShape, &xDeviceAddr, ACL_BF16, &x);

    // y shape=[128, 128], 数据类型HIFLOAT4
    std::vector<int64_t> yShape = {128, 128};
    int64_t ySize = GetShapeSize(yShape);
    std::vector<uint8_t> yHostData(ySize, 0);
    void* yDeviceAddr = nullptr;
    aclTensor* y = nullptr;
    CreateAclTensor(yHostData, yShape, &yDeviceAddr, ACL_HIFLOAT4, &y);

    // scale1 shape=[128, 2, 1], HIFLOAT4_SCALE（-1轴方向）
    std::vector<int64_t> scale1Shape = {128, 2, 1};
    int64_t scale1Size = GetShapeSize(scale1Shape);
    std::vector<uint8_t> scale1HostData(scale1Size, 0);
    void* scale1DeviceAddr = nullptr;
    aclTensor* scale1 = nullptr;
    CreateAclTensor(scale1HostData, scale1Shape, &scale1DeviceAddr, ACL_HIFLOAT4_SCALE, &scale1);

    // scale2 shape=[2, 128, 1], HIFLOAT4_SCALE（-2轴方向）
    std::vector<int64_t> scale2Shape = {2, 128, 1};
    int64_t scale2Size = GetShapeSize(scale2Shape);
    std::vector<uint8_t> scale2HostData(scale2Size, 0);
    void* scale2DeviceAddr = nullptr;
    aclTensor* scale2 = nullptr;
    CreateAclTensor(scale2HostData, scale2Shape, &scale2DeviceAddr, ACL_HIFLOAT4_SCALE, &scale2);

    // 获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    int64_t scaleAlg = 0;
    ret = aclnnDynamicBlockHiF4QuantGetWorkspaceSize(x, "rint", scaleAlg, y, scale1, scale2, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnDynamicBlockHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 分配 workspace 并执行
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnDynamicBlockHiF4Quant(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicBlockHiF4Quant failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 释放资源
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(scale1DeviceAddr);
    aclrtFree(scale2DeviceAddr);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(scale1);
    aclDestroyTensor(scale2);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
