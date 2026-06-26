# ApplyAdagradDAD

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |

## 功能说明

- 算子功能：ApplyAdagradDAD 是 Adagrad Dual Averaging 优化器的核心更新操作，用于深度学习模型训练中的参数更新。

- 计算公式：
  $$
  \begin{align}
  g_{out} &= g_{acc} + grad \\
  gg_{out} &= gg_{acc} + grad^2 \\
  T &= float(global\_step) \\
  tmp &= sign(g_{out}) \cdot \max(|g_{out}| - l1 \cdot T,\ 0) \quad &\text{if } l1 \neq 0 \\
  tmp &= g_{out} \quad &\text{if } l1 = 0 \\
  var_{out} &= \frac{-lr \cdot tmp}{l2 \cdot T \cdot lr + \sqrt{gg_{out}}}
  \end{align}
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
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
      <td>输入</td>
      <td>可变张量，待更新的模型参数。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradient_accumulator</td>
      <td>输入</td>
      <td>梯度累加器。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradient_squared_accumulator</td>
      <td>输入</td>
      <td>梯度平方累加器。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>梯度张量。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lr</td>
      <td>输入</td>
      <td>学习率标量。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>l1</td>
      <td>输入</td>
      <td>L1 正则化系数。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>l2</td>
      <td>输入</td>
      <td>L2 正则化系数。与"var"具有相同类型。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>global_step</td>
      <td>输入</td>
      <td>训练步数标量。float32 时为 INT32，float16/bfloat16 时为 INT64。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>use_locking</td>
      <td>属性</td>
      <td>是否使用锁。默认 False。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>var</td>
      <td>输出</td>
      <td>更新后的参数（In-place，与输入共享内存）。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradient_accumulator</td>
      <td>输出</td>
      <td>更新后的梯度累加器（In-place）。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gradient_squared_accumulator</td>
      <td>输出</td>
      <td>更新后的梯度平方累加器（In-place）。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 精度说明

- FLOAT32：bitwise 精确
- FLOAT16：rtol=1e-3, atol=1e-3（双千双万标准）
- BFLOAT16：rtol=1e-2, atol=1e-2（双千双万标准）

## 约束说明

- var/gradient_accumulator/gradient_squared_accumulator/grad/lr/l1/l2 的数据类型必须一致
- gradient_squared_accumulator 值应为非负（参与 sqrt 计算）
- lr/l2/global_step 值应为正数
- 支持 0~8 维输入，支持动态 Shape

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | [test_geir_apply_adagrad_dad.cpp](examples/arch35/test_geir_apply_adagrad_dad.cpp) | 通过[算子IR](op_graph/apply_adagrad_dad_proto.h)构图方式调用ApplyAdagradDAD算子。 |
