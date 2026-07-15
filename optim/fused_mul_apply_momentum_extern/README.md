# FusedMulApplyMomentumExtern

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：CANN 图模式融合训练算子，将梯度缩放（Mul）与带动量的参数更新（ApplyMomentum）融合为单次逐元素更新，并**原地**更新主权重 `var`、动量缓冲 `accum` 及低精度权重副本 `var_copy`（inplace 语义）。由 `momentum_lossscale_fusion_pass` 融合 PASS 产生，对标 TensorFlow `ApplyMomentum` 的加号动量语义。`use_nesterov=True` 时采用 Nesterov 动量。

- **计算公式**：

  $$
  \begin{aligned}
  grad          &= x1 \times x2 \\
  accum_{t}     &= accum \times momentum + grad
  \end{aligned}
  $$

  - 若 use_nesterov = False（标准动量）：

    $$
    \Delta v = accum_{t} \times lr
    $$

  - 若 use_nesterov = True（Nesterov 动量）：

    $$
    \Delta v = grad \times lr + accum_{t} \times momentum \times lr
    $$

  - 参数更新：

    $$
    \begin{aligned}
    var_{t}       &= var - \Delta v \\
    var\_copy_{t} &= var\_copy - \text{Cast}(\Delta v) \\
    accum\_out    &= \text{Cast}(accum_{t})
    \end{aligned}
    $$

  其中 `x2` 为 LossScale 倒数缩放标量。主权重 `var` 恒为 FLOAT（FP32）全程高精度更新；低精度副本 `var_copy` 独立同步更新（减去 `Cast(Δv)` 而非 `Cast(var_out)`，避免二次精度损失）。低精度通路（FP16/BF16）内部升 FP32 计算，输出 Cast 回原低精度。

## 参数说明

<table style="table-layout: fixed; width: 1500px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 300px">
<col style="width: 200px">
<col style="width: 170px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>输入 / 输出 (inplace)</td>
    <td>待更新的主权重参数（master weight），对应公式中的 var。恒为 FP32；Kernel 内 inplace 更新，GE IR 输出视图 var_out 与输入 var 共享 Device 内存。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum</td>
    <td>输入 / 输出 (inplace)</td>
    <td>动量缓冲，对应公式中的 accum。跨调用持久，shape 必须与 var 一致；Kernel 内显式写回输入 GM 地址。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，对应公式中的 lr。shape={1} 的 1 元素 scalar Tensor，dtype 必须与 accum 一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x1</td>
    <td>输入</td>
    <td>梯度分量，对应公式中的 x1。shape/dtype 必须与 accum 一致，与 x2 相乘得到梯度 grad。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>momentum</td>
    <td>输入</td>
    <td>动量系数，对应公式中的 momentum。shape={1} 的 1 元素 scalar Tensor，dtype 必须与 accum 一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x2</td>
    <td>输入</td>
    <td>梯度缩放标量（LossScale 倒数），对应公式中的 x2。shape={1} 的 1 元素 scalar Tensor，dtype 必须与 accum 一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var_copy</td>
    <td>输入 / 输出 (inplace)</td>
    <td>低精度权重副本（compute copy），对应公式中的 var_copy。shape 必须与 var 一致；Kernel 内独立同步更新并写回输入 GM 地址。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用 Nesterov 动量。默认 false（标准动量）。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否在更新时加锁。默认 false。与 TF 语义对齐，当前实现不强制互斥锁，仅作语义占位，不影响数值结果。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>var_out</td>
    <td>输出</td>
    <td>更新后的主权重，与输入 var 共享 Device 内存（inplace）。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var_copy_out</td>
    <td>输出</td>
    <td>更新后的低精度权重副本，与输入 var_copy 共享 Device 内存（inplace）。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>accum_out</td>
    <td>输出</td>
    <td>更新后的动量缓冲，与输入 accum 共享 Device 内存（inplace）。</td>
    <td>FLOAT、FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

- **dtype 通路约束**：`var` 恒为 FLOAT；`accum`/`lr`/`x1`/`momentum`/`x2` 五者 dtype 必须一致，取值 {FLOAT, FLOAT16, BFLOAT16}；`var_copy` 恒为低精度（FP16/BF16），由 accum 通路推导（FP32 通路→FP16，FP16 通路→FP16，BF16 通路→BF16）。

## 约束说明

- `var`、`accum`、`x1`、`var_copy` 四张量 shape 必须严格一致（逐元素运算，张量间无 broadcast）。
- `lr`、`momentum`、`x2` 为 shape={1} 的标量，广播参与逐元素运算，不支持空 Tensor。
- 仅支持 Ascend 950PR/Ascend 950DT（DAV_3510 / arch35，RegBase 路线）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|----------|------|
| 图模式 | 通过 [算子 IR](./op_graph/fused_mul_apply_momentum_extern_proto.h) 构图方式调用 FusedMulApplyMomentumExtern 算子。 | 本算子为 CANN 图模式融合训练算子，由 `momentum_lossscale_fusion_pass` 融合 PASS 产生，通过 GE IR 图模式调用。 |
