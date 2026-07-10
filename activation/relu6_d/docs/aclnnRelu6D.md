# aclnnRelu6D

> 本文档为从零重建的 Relu6D 算子 aclnn L2 接口说明。历史 Relu6D（TBE DSL 废弃算子）无 aclnn 接口，本接口为按 registry-invoke 工程规范**新增**设计，最终签名以 spec/设计阶段锁定为准。
>
> ✅ **CP1 交付定位（2026-07-07）**：本 aclnn 接口为 **aclnn_inner**——仅用于**内部 UT/ST 精度验收**调用，**不作为对外交付件上库**。本算子对外交付走 **GE IR** 通路（详见 `REQUIREMENTS.md`「调用方式」「图模式 IR 定义」）。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> ✅ **CP1 已确认平台（2026-07-07）**：目标平台 = **Ascend950（dav-3510 / arch35）单目标**，**不扩展** Atlas A2（Ascend910B）/ A3（Ascend910_93）。上表仅 <term>Ascend 950PR/Ascend 950DT</term> 支持（√），其余平台不支持（×）为最终结论。原需求分析产物中的 950 支持性矛盾（历史"不支持 950 仅 910b/910_93"）已由 CP1 消解——该表述为历史废弃 TBE DSL 交付件的构建状态、非数学约束，详见 `REQUIREMENTS.md`「芯片类型 → CP1 已确认结论」。

## 功能说明

- 接口功能：完成带 `scale` 参数的 ReLU6 激活（Relu6D），对输入张量逐元素先做下截断（负值置 0）、再做上截断（限制到 `6*scale`）。当 `scale=1.0`（默认语义）时等价于标准 Relu6。适用于 MobileNet 系列等轻量级网络的激活层，限制激活值范围、提升低精度量化数值稳定性。
- 计算公式：

  $$
  y = \min(\max(x, 0),\ 6 \cdot scale)
  $$

  其中 $x$ 为输入张量，$scale$ 为阈值缩放系数（默认 $1.0$），$y$ 为输出张量，值域 $[0,\ 6 \cdot scale]$。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnRelu6DGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnRelu6D"接口执行计算。

```cpp
aclnnStatus aclnnRelu6DGetWorkspaceSize(
  const aclTensor  *x,
  double            scale,
  aclTensor        *out,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnRelu6D(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnRelu6DGetWorkspaceSize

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
      <td>输入特征张量，对应公式中x。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与out保持一致。</li><li>shape与out保持一致（逐元素运算，无广播）。</li></ul></td>
      <td>FLOAT16、FLOAT、INT32、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale（double）</td>
      <td>输入</td>
      <td>阈值缩放系数，对应公式中scale，上界阈值=6*scale。</td>
      <td>默认语义值为1.0（对应标准Relu6）；调用方需显式传入。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，对应公式中y，值域[0, 6*scale]。</td>
      <td><ul><li>不可传入空指针；x为空Tensor时out为同shape空Tensor。</li><li>数据类型与x一致。</li><li>shape与x一致。</li></ul></td>
      <td>FLOAT16、FLOAT、INT32、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小（本算子无中间缓存，预期为0）。</td>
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
      <td>x、out存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>x或out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x与out的数据类型不一致。</td>
    </tr>
    <tr>
      <td>x与out的shape不一致，或shape维度不在支持的范围之内。</td>
    </tr>
  </tbody></table>

## aclnnRelu6D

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnRelu6DGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnRelu6D默认确定性实现（纯逐元素clamp，无并行累加/reduce/矩阵运算，相同输入必然产生相同输出）。
- 数据类型约束：out的数据类型与x一致，不做类型提升或转换。
- shape约束：out的shape与x一致（逐元素运算，无广播）。
- scale约束：阈值上界为6*scale；当scale≤0时上界≤0，与下界0叠加使输出恒为0（数学合法的边界语义）。
- NaN处理：不做显式NaN传播，NaN行为遵从底层min/max指令的硬件默认语义（与历史TBE DSL一致）。
- 平台约束：CP1 已确认目标平台为 <term>Ascend 950PR/Ascend 950DT</term>（dav-3510/arch35）单目标，不扩展 A2/A3，详见「产品支持情况」注记及 `REQUIREMENTS.md`「芯片类型 → CP1 已确认结论」。
- 交付定位：本 aclnn 接口为 **aclnn_inner**（内部 UT/ST 精度验收用，不对外上库）；对外交付走 GE IR。

## 调用示例

示例代码如下，仅供参考，展示 `aclnnRelu6DGetWorkspaceSize` + `aclnnRelu6D` 两段式调用流程（完整可编译版本见 `operators/relu6_d/examples/test_aclnn_relu6_d.cpp`，编译与运行参见 `examples/CMakeLists.txt` / `examples/run.sh`）。

```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_relu6_d.h"

// aclnn_relu6_d.h 仅含 aclnn_base.h，不引入 ACLNN_SUCCESS 宏，此处兜底定义（成功码为 0）
#ifndef ACLNN_SUCCESS
#define ACLNN_SUCCESS 0
#endif

#define ACL_CHECK(ret, msg)                                                   \
    do {                                                                      \
        if ((ret) != ACL_SUCCESS) {                                           \
            std::cerr << "[ERROR] " << (msg) << " ret=" << (ret) << std::endl; \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main()
{
    const int32_t deviceId = 0;
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(deviceId), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 1. 准备输入：y = min(max(x, 0), 6*scale)，覆盖 负/零/中段/上界拐点/饱和
    const double scale = 1.0;                        // 上界阈值 = 6*scale = 6.0
    std::vector<float> hX = {-8.f, -1.f, 0.f, 0.5f, 3.f, 6.f, 7.f, 1000.f};
    const int64_t numElements = static_cast<int64_t>(hX.size());
    std::vector<int64_t> shape = {numElements};      // ND，逐元素运算无广播
    std::vector<float> hOut(numElements, 0.0f);
    const int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    // 2. 分配 Device 内存并拷贝输入（out dtype/shape 与 x 一致）
    void* dX = nullptr;
    void* dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dX, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dX");
    ACL_CHECK(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut");
    ACL_CHECK(aclrtMemcpy(dX, tensorSize, hX.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dX");

    aclTensor* aclX = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                      nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), dX);
    aclTensor* aclOut = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                        nullptr, 0, ACL_FORMAT_ND, shape.data(), shape.size(), dOut);

    // 3. 第一段：获取 workspace 大小与执行器（本算子预期 workspaceSize=0）
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnRelu6DGetWorkspaceSize(aclX, scale, aclOut, &workspaceSize, &executor) != ACLNN_SUCCESS) {
        std::cerr << "[ERROR] aclnnRelu6DGetWorkspaceSize failed" << std::endl;
        return 1;
    }

    // 4. 按需申请 workspace（workspaceSize>0 时才分配）
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc workspace");
    }

    // 5. 第二段：执行计算
    if (aclnnRelu6D(workspace, workspaceSize, executor, stream) != ACLNN_SUCCESS) {
        std::cerr << "[ERROR] aclnnRelu6D failed" << std::endl;
        return 1;
    }
    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    // 6. 拷回输出并与 CPU golden（min(max(x,0), 6*scale)）比对
    ACL_CHECK(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOut");
    const double upper = 6.0 * scale;
    for (int64_t i = 0; i < numElements; ++i) {
        float expected = static_cast<float>(std::min(std::max(static_cast<double>(hX[i]), 0.0), upper));
        std::cout << "x=" << hX[i] << " -> y=" << hOut[i] << " (expected " << expected << ")" << std::endl;
    }

    // 7. 释放资源
    aclDestroyTensor(aclX);
    aclDestroyTensor(aclOut);
    if (workspace) { aclrtFree(workspace); }
    aclrtFree(dX);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
