# LpNormUpdate

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算 Lp 范数的"开 p 次根"步骤。输入 x 为 LpNormReduce 的输出（即 $\sum|x_i|^p$），输出 y 为 Lp 范数归一化因子。该结果通常作为分母用于输入除法归一化，或直接作为 Lp 范数值输出。
- 计算公式：

  $$
  y = \max\left(x^{\frac{1}{p}},\ \varepsilon_{\text{eff}}\right)
  $$

  根据 $p$ 值不同，采用不同计算路径：
  - $p \in \{0, 1, +\infty, -\infty\}$：$y = \max(x,\ \varepsilon_{\text{eff}})$（恒等）
  - $p = 2$：$y = \max\left(\sqrt{x},\ \varepsilon_{\text{eff}}\right)$
  - 其他 $p$：$y = \max\left(x^{1/p},\ \varepsilon_{\text{eff}}\right)$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x</td>
      <td>输入</td>
      <td>表示LpNormReduce的输出$\sum|x_i|^p$，对应公式中x。输入值理论上非负。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>p</td>
      <td>属性</td>
      <td><ul><li>表示范数阶数，对应公式中p。</li><li>默认值2。</li><li>p=2时走Sqrt快速路径。</li><li>p∈{0,1,±∞}时走恒等路径。</li><li>±∞经INT_MAX/INT_MIN映射传入。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>属性</td>
      <td><ul><li>表示数值稳定常数，对应公式中$\varepsilon$。</li><li>默认值1e-12。</li><li>取值范围$\geq 0$。</li><li>FP16下自适应夹紧至1e-7防止下溢。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示Lp范数归一化因子$\max(x^{1/p}, \varepsilon_{\text{eff}})$，对应公式中y。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 调用方式

本算子**仅支持 GEIR 图模式调用**（通过 `REG_OP(LpNormUpdate)` 构图），不提供 aclnn 单算子 API 接口。图模式调用示例参见 `examples/test_geir_lp_norm_update.cpp`。

## 约束说明

- 确定性说明：默认确定性实现。
- x为LpNormReduce的输出（$\sum|x_i|^p$），非原始输入；调用方需先执行LpNormReduceV2。
- p为非负整数（INT类型）或特殊值（0/1/±∞，±∞经INT_MAX/INT_MIN映射传入）；p=2时走Sqrt快速路径，避免Power精度损失。
- epsilon取值范围$\geq 0$；FP16下epsilon$\leq 10^{-7}$时自适应夹紧至$10^{-7}$防止下溢。
- 空Tensor支持：p$\geq 0$时输出0；p$<0$时空tensor的范数无定义。
- x的输入值理论上非负（LpNormReduce输出$\geq 0$）；kernel内部对x做`max(x, 0)`兜底防止负值进入Sqrt/Power产生NaN。
