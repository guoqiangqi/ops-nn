# aclnnSoftsign

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | √ |
| Atlas 训练系列产品 | √ |

> 当前仅面向 Ascend 950PR/Ascend 950DT 平台开发。

## 功能说明

- 接口功能：完成 Softsign 激活函数计算，对输入张量的每个元素逐元素计算 softsign 值。
- 计算公式：

  $$
  y_i = \frac{x_i}{1 + |x_i|}
  $$

  其中 $x_i$ 为输入张量的第 $i$ 个元素，$y_i$ 为输出张量的第 $i$ 个元素，输出值域为 $(-1, 1)$。

- 数值特性：公式天然数值稳定，分母 $1 + |x| \geq 1$，无除零风险，无需 epsilon 保护。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnSoftsignGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnSoftsign"接口执行计算。

```cpp
aclnnStatus aclnnSoftsignGetWorkspaceSize(
  const aclTensor  *self,
  aclTensor        *out,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnSoftsign(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnSoftsignGetWorkspaceSize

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
      <td>self（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入张量，对应公式中x。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型为FLOAT、FLOAT16、BFLOAT16。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>表示输出张量，对应公式中y，值域为(-1, 1)。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型需要与self一致。</li><li>shape需要与self一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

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
      <td>self或out存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>self或out的数据类型不在支持的范围之内，或out的数据类型与self不一致。</td>
    </tr>
    <tr>
      <td>self或out的shape维度不在支持的范围之内（0-8维）。</td>
    </tr>
    <tr>
      <td>self与out的shape不一致。</td>
    </tr>
  </tbody></table>

## aclnnSoftsign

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSoftsignGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnSoftsign默认确定性实现。
- 输入维度限制：输入张量维度不超过8维。
- 数据类型限制：仅支持FLOAT、FLOAT16、BFLOAT16，不支持DOUBLE。
- FP16/BF16精度说明：FP16和BF16类型在内部通过Cast到FP32进行中间计算，再Cast回原始类型，以保证计算精度。

## 调用示例

> 调用示例参见 [test_aclnn_softsign.cpp](../examples/arch35/test_aclnn_softsign.cpp)。
