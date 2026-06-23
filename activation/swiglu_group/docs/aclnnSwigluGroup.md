# aclnnSwigluGroup

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/swiglu_group)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 接口功能：执行SwiGLU激活，输出与输入x相同数据类型的激活结果。
- 计算公式：
  令输入x的最后一维为D，左半部分为A，右半部分为B，计算：

  $$
  y=silu(A) \times B
  $$

  若传入`clampLimit`（大于0）：

  $$
  A=min(A, clampLimit)
  $$

  $$
  B=min(max(B, -clampLimit), clampLimit)
  $$

  若传入`weight`：

  $$
  y=y \times weight
  $$

  其中`groupIndex`为count模式的分组token数，控制实际处理的token数量（`realBs = min(sum(groupIndex), bs)`）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnSwigluGroupGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSwigluGroup”接口执行计算。

```Cpp
aclnnStatus aclnnSwigluGroupGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightOptional,
  const aclTensor *groupIndexOptional,
  double           clampLimit,
  const aclTensor *out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);
```

```Cpp
aclnnStatus aclnnSwigluGroup(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream);
```

## aclnnSwigluGroupGetWorkspaceSize

- **参数说明：**

  <table>
  <tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>使用说明</th><th>数据类型</th><th>数据格式</th></tr>
  <tr><td>x</td><td>输入</td><td>待计算的输入张量，最后一维被均分为两部分用于SwiGLU，需为正且能被2整除。</td><td>-</td><td>FLOAT16、BFLOAT16</td><td>ND</td></tr>
  <tr><td>weightOptional</td><td>输入</td><td>可选，每个token的权重，乘到SwiGLU结果上。元素个数需等于x除最后一维外的维度乘积。</td><td>可传入nullptr。</td><td>FLOAT32</td><td>ND</td></tr>
  <tr><td>groupIndexOptional</td><td>输入</td><td>可选，count模式下的分组token数量。</td><td>可传入nullptr。</td><td>INT64</td><td>ND</td></tr>
  <tr><td>clampLimit</td><td>输入</td><td>默认值-1.0，表示不进行clamp；若设置为正数，则在激活前对SwiGLU输入做clamp。</td><td>-</td><td>DOUBLE</td><td>-</td></tr>
  <tr><td>out</td><td>输出</td><td>SwiGLU计算结果，数据类型与x一致，最后一维为x最后一维的一半。</td><td>-</td><td>FLOAT16、BFLOAT16</td><td>ND</td></tr>
  <tr><td>workspaceSize</td><td>输出</td><td>返回需要在Device侧申请的workspace大小。</td><td>-</td><td>-</td><td>-</td></tr>
  <tr><td>executor</td><td>输出</td><td>返回op执行器，包含了算子计算流程。</td><td>-</td><td>-</td><td>-</td></tr>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：
  - 返回161001（ACLNN_ERR_PARAM_NULLPTR）：传入的x或out是空指针。
  - 返回161002（ACLNN_ERR_PARAM_INVALID）：x或out的数据类型不在支持的范围内，或x最后一维不满足约束。

## aclnnSwigluGroup

- **参数说明：**

  <table>
  <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
  <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluGroupGetWorkspaceSize获取。</td></tr>
  <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
  <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 输入x的最后一维需为正，且能被2整除（被均分为A、B两部分，输出最后一维为输入的一半）。
- 输入x的数据类型仅支持FLOAT16、BFLOAT16，且out的数据类型需与x一致。
- 当传入weight时，数据类型为FLOAT32，且元素个数需等于x除最后一维外的维度乘积。
- 当传入groupIndex时，数据类型为INT64，为count模式分组token数，实际处理行数为min(sum(groupIndex), bs)（bs为x除最后一维外的维度乘积）。

## 调用示例

详见[examples/test_aclnn_swiglu_group.cpp](../examples/test_aclnn_swiglu_group.cpp)。
