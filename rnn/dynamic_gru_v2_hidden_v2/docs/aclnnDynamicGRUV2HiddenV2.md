# aclnnDynamicGRUV2HiddenV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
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

- 算子功能：DynamicGRUV2 的隐层半段。调用方预先算好输入侧门控 `x_weight_input = x·W_ih + b_ih`，本算子沿时间维串行递推，
  只算隐层贡献 `W_hn·h_{t-1} + b_hn`、三个门控和新隐状态。支持 FLOAT32 全程计算。
- 计算公式：`gate_order="zrh"` 时 `x_weight_input` 最后一维三等分为 `[z, r, n]`，`gate_order="rzh"` 时分为 `[r, z, n]`：

  $$
  zg = \sigma(xw_z + W_{hn,z} h + b_z)
  $$

  $$
  rg = \sigma(xw_r + W_{hn,r} h + b_r)
  $$

  $$
  hn = W_{hn,n} h + b_n
  $$

  $$
  ng = \tanh(xw_n + rg \cdot hn)
  $$

  $$
  h_t = ng + zg \cdot (h - ng)
  $$

  其中：
  - $\sigma$ 为 sigmoid 激活函数。
  - $h$ 为上一步隐状态（首步取 `init_h`，缺省为零）。
  - `hidden_new` 输出为 $hn$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnDynamicGRUV2HiddenV2GetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnDynamicGRUV2HiddenV2"接口执行计算。

```cpp
aclnnStatus aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(
  const aclTensor *xWeightInput,
  const aclTensor *weightHidden,
  const aclTensor *biasHiddenOptional,
  const aclTensor *seqLengthOptional,
  const aclTensor *initHOptional,
  const char      *direction,
  int64_t          cellDepth,
  double           keepProb,
  double           cellClip,
  int64_t          numProj,
  bool             timeMajor,
  const char      *activation,
  const char      *gateOrder,
  bool             resetAfter,
  bool             isTraining,
  aclTensor       *yOut,
  aclTensor       *outputHOut,
  aclTensor       *updateOut,
  aclTensor       *resetOut,
  aclTensor       *newOut,
  aclTensor       *hiddenNewOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnDynamicGRUV2HiddenV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDynamicGRUV2HiddenV2GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 150px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>xWeightInput</td>
      <td>输入</td>
      <td>输入侧门控预激活。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, B, 3H)</td>
    </tr>
    <tr>
      <td>weightHidden</td>
      <td>输入</td>
      <td>隐层权重，K×N 布局。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(H, 3H)</td>
    </tr>
    <tr>
      <td>biasHiddenOptional</td>
      <td>输入</td>
      <td>隐层偏置，空指针表���不使用（等价全零）。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(3H,)</td>
    </tr>
    <tr>
      <td>seqLengthOptional</td>
      <td>输入</td>
      <td>变长序列长度表，空指针表示定长。</td>
      <td>INT32、FLOAT16</td>
      <td>ND</td>
      <td>(B,)</td>
    </tr>
    <tr>
      <td>initHOptional</td>
      <td>输入</td>
      <td>初始隐状态，空指针表示零初值。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(1, B, H) 或 (B, H)</td>
    </tr>
    <tr>
      <td>direction</td>
      <td>属性</td>
      <td>"UNIDIRECTIONAL" 或 "REDIRECTIONAL"。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cellDepth</td>
      <td>属性</td>
      <td>必须为 1。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepProb</td>
      <td>属性</td>
      <td>必须为 1.0。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cellClip</td>
      <td>属性</td>
      <td>必须为 -1.0。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numProj</td>
      <td>属性</td>
      <td>必须为 0。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>timeMajor</td>
      <td>属性</td>
      <td>必须为 true。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activation</td>
      <td>属性</td>
      <td>仅支持 "tanh"。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gateOrder</td>
      <td>属性</td>
      <td>"zrh" 或 "rzh"。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>resetAfter</td>
      <td>属性</td>
      <td>必须为 true。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isTraining</td>
      <td>属性</td>
      <td>训练模式；false 时四个门控输出不写入。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>输出</td>
      <td>每个时间步隐状态。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>outputHOut</td>
      <td>输出</td>
      <td>同 yOut。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>updateOut</td>
      <td>输出</td>
      <td>更新门 zg。isTraining=false 时不写入。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>resetOut</td>
      <td>输出</td>
      <td>重置门 rg。isTraining=false 时不写入。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>newOut</td>
      <td>输出</td>
      <td>候选 ng。isTraining=false 时不写入。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>hiddenNewOut</td>
      <td>输出</td>
      <td>隐层新门 hn。isTraining=false 时不写入。</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1226px"><colgroup>
  <col style="width: 350px">
  <col style="width: 110px">
  <col style="width: 766px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的必选参数是空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>参数的数据类型、维度、形状或属性取值不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>内部执行器创建失败或下层 launcher 返回非成功状态。</td>
    </tr>
  </tbody>
  </table>

## aclnnDynamicGRUV2HiddenV2

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 220px">
  <col style="width: 110px">
  <col style="width: 670px">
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
      <td>在Device侧申请的workspace大小，需与第一段接口返回一致。</td>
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

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `xWeightInput` 恒为 FLOAT32；`weightHidden` 为 FLOAT32 时 bias/init_h/输出同为 FLOAT32，为 FLOAT16 时同为 FLOAT16（FLOAT16 在 FP32 中间精度计算后舍回）。
- `seqLengthOptional` 支持 INT32 长度表或 FLOAT16 逐元素掩码（shape 与输出一致），与计算 dtype 相互独立；
  op def 共声明 4 种实例组合：FLOAT32/FLOAT16 计算 × INT32 长度表/FLOAT16 掩码。
- `direction=BIDIRECTIONAL` 不支持，需拆成 `UNIDIRECTIONAL` 与 `REDIRECTIONAL` 两次调用。
- `cellDepth=1`、`keepProb=1.0`、`cellClip=-1.0`、`numProj=0`、`timeMajor=true`、`activation="tanh"`、`resetAfter=true`。
- `T`、`B`、`H` 必须为正。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_gru_v2_hidden_v2.h"

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);

    // 参数仅示意：T=4, B=2, H=8
    int64_t T = 4, B = 2, H = 8;
    // ... 构造 aclTensor（略，见 examples/test_aclnn_dynamic_gru_v2_hidden_v2.cpp）...

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(xw, w, bias, seq, initH, "UNIDIRECTIONAL", 1, 1.0, -1.0, 0, true,
                                              "tanh", "zrh", true, true, y, oh, upd, rst, nw, hn, &workspaceSize,
                                              &executor);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnDynamicGRUV2HiddenV2(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
