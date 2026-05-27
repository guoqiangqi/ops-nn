# aclnnApplyProximalAdagrad

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_proximal_adagrad)

## 产品支持情况


| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |

## 功能说明

- **接口功能：** 实现 FOBOS（Forward-Backward Splitting）+ Adagrad 自适应学习率优化器功能，与 `tf.raw_ops.ApplyProximalAdagrad` 对齐。基于梯度平方累加器自适应调整学习率，并通过 L1 软阈值与 L2 缩放对参数进行原地更新。`var`、`accum` 为 Ref Tensor，算子执行后原地更新。

- **计算公式：**

  $$
  \text{accum}_{t} = \text{accum}_{t-1} + \text{grad}_{t}^{2}
  $$

  $$
  \eta_{t} = \frac{\text{lr}}{\sqrt{\text{accum}_{t}}}
  $$

  $$
  \text{prox}_{t} = \text{var}_{t-1} - \eta_{t} \cdot \text{grad}_{t}
  $$

  当 $l_{1} > 0$：

  $$
  \text{var}_{t} = \frac{\text{sign}(\text{prox}_{t}) \cdot \max(|\text{prox}_{t}| - \eta_{t} \cdot l_{1},\ 0)}{1 + \eta_{t} \cdot l_{2}}
  $$

  当 $l_{1} = 0$：

  $$
  \text{var}_{t} = \frac{\text{prox}_{t}}{1 + \eta_{t} \cdot l_{2}}
  $$

- **数据类型说明：** 支持 `float32` / `float16` / `bfloat16` 三种数据类型。`float16` / `bfloat16` 输入在算子内部 Cast 为 `float32` 完成中间计算，输出再 Cast 回半精度，与 PyTorch / TensorFlow 实现约定一致。
- **关于 bf16 实现细节：** `bisheng` 编译器后端 scalar 路径不支持 bf16 类型转换（报错 `not support bf16 type cast`）。本算子 `bfloat16` 路径的 `lr` / `l1` / `l2` 标量加载与 `accum` tail padding `1.0` 构造均通过 `LocalTensor + Vector Cast` 借道实现，所有 bf16 标量值的产生都走 Vector 路径 Cast 指令，规避 scalar 路径的限制。

## 函数原型

```cpp
aclnnStatus aclnnApplyProximalAdagradGetWorkspaceSize(
    aclTensor* varRef, aclTensor* accumRef,
    const aclTensor* lr, const aclTensor* l1, const aclTensor* l2,
    const aclTensor* grad,
    aclTensor* varOut, aclTensor* accumOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnApplyProximalAdagrad(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream);
```

## aclnnApplyProximalAdagradGetWorkspaceSize 参数说明

<table>
<colgroup>
<col style="width: 140px">
<col style="width: 120px">
<col style="width: 360px">
<col style="width: 200px">
<col style="width: 80px">
<col style="width: 80px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出</th>
<th>描述</th>
<th>使用说明</th>
<th>数据类型</th>
<th>数据格式</th>
</tr>
</thead>
<tbody>
<tr>
<td>varRef</td>
<td>输入/输出</td>
<td>待更新的模型参数，Ref Tensor，原地更新。</td>
<td>shape 与 accumRef/grad 一致，连续 ND Tensor。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>accumRef</td>
<td>输入/输出</td>
<td>梯度平方累加器，Ref Tensor，原地更新。</td>
<td>shape 与 varRef/grad 一致，要求各元素非负。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>lr</td>
<td>输入</td>
<td>学习率，0-D 或 1 元素 1-D Tensor。</td>
<td>要求 lr &gt; 0；数据类型必须与 var 一致。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>l1</td>
<td>输入</td>
<td>L1 正则化强度，0-D 或 1 元素 1-D Tensor。</td>
<td>要求 l1 ≥ 0；数据类型必须与 var 一致。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>l2</td>
<td>输入</td>
<td>L2 正则化强度，0-D 或 1 元素 1-D Tensor。</td>
<td>要求 l2 ≥ 0；数据类型必须与 var 一致。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>grad</td>
<td>输入</td>
<td>当前步的梯度张量。</td>
<td>shape 与 varRef/accumRef 一致。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>varOut</td>
<td>输出</td>
<td>inplace 占位输出（用于 ACLNN 接口形参对齐）。</td>
<td>必须与 varRef 共享 Device 地址，以观察 inplace 更新效果。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>accumOut</td>
<td>输出</td>
<td>inplace 占位输出（用于 ACLNN 接口形参对齐）。</td>
<td>必须与 accumRef 共享 Device 地址，以观察 inplace 更新效果。</td>
<td>FLOAT32, FLOAT16, BFLOAT16</td>
<td>ND</td>
</tr>
<tr>
<td>workspaceSize</td>
<td>输出</td>
<td>计算所需 workspace 大小。</td>
<td>由算子框架填入。</td>
<td>uint64_t</td>
<td>-</td>
</tr>
<tr>
<td>executor</td>
<td>输出</td>
<td>op 执行句柄。</td>
<td>由算子框架返回，传给第二段接口。</td>
<td>aclOpExecutor*</td>
<td>-</td>
</tr>
</tbody>
</table>

## 约束说明

- 仅支持 <term>Ascend 950PR/Ascend 950DT</term>（arch35 / DAV_3510），不适配其他芯片代际。
- 支持 `float32` / `float16` / `bfloat16` 三种数据类型；所有 tensor（var / accum / lr / l1 / l2 / grad）数据类型必须严格一致。
- `var`、`accum`、`grad` 三者 shape 必须完全一致，且均为连续排布的 ND Tensor。
- `lr`、`l1`、`l2` 必须为 0-D 或 1 元素 1-D 的标量 Tensor。
- 调用方需保证 `accum ≥ 0`、`lr > 0`、`l1 ≥ 0`、`l2 ≥ 0`；算子内部不做运行时值域校验。
- `accum + grad^2 == 0` 时 `rsqrt` 输出 Inf/NaN，行为与 PyTorch / TensorFlow 原生实现一致，需由上游调用方规避。
- `var` 与 `accum` 为 Ref Tensor，Host aclnn 侧必须显式构造两个占位输出 Tensor（`varOut`、`accumOut`），并与各自输入共享 Device 地址以保证 inplace 语义。

## 调用样例

详见 [test_aclnn_apply_proximal_adagrad.cpp](../examples/test_aclnn_apply_proximal_adagrad.cpp)。
