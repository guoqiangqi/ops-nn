# L2NormalizeGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：前向 L2Normalize（`y = x / max(sqrt(sum(x^2, dim)), eps)`）的反向算子。三输入 `x`（前向输入）、`y`（前向输出，即归一化后的 x）、`dy`（上游梯度），单输出 `dx`（对 x 的梯度）。

- 计算公式（沿属性 `dim` 指定的单个归一化轴归约，keepdims 广播回全形状）：

  $$
  n = \max\left(\sqrt{\sum_{dim} x^2}, \ eps\right)
  $$

  $$
  s = \sum_{dim} (y \cdot dy)
  $$

  $$
  dx = \frac{dy - y \cdot s}{n}
  $$

  即 `dx = (dy - y * sum(y*dy, dim)) / max(sqrt(sum(x^2, dim)), eps)`。fp16 全程转 fp32 做归约与计算再转回 fp16（fp32 累加，对齐 A2）。

## 参数说明

<table>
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
      <td>公式中的前向输入 x。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>公式中的前向输出 y（归一化后的 x），与 x 同形同类型。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dy</td>
      <td>输入</td>
      <td>公式中的上游梯度 dy，与 x 同形同类型。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>属性</td>
      <td>归约/归一化轴（ListInt，默认 [1]）。仅支持单个归一化轴（负轴归一化到正）；多轴（如历史 5HD [1,4]）不支持并报错。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>属性</td>
      <td>分母下限（Float，默认 1e-4），等价 torch clamp_min。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td>公式中的输出 dx（对 x 的梯度），与 x 同形同类型。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 无 bf16（对齐 A2）。x/y/dy/dx 同形同 dtype，format ND。
- `dim` 仅支持单归一化轴，与 A2 实证支持面（`dim=1` 通道轴 / `dim=last`）对齐；多轴 `dim` 报错。
- `x.numel()==0` 时 dx 为空、不进 compute、不报错（TilingKey 8000）。
- 近零行（`||x|| < eps`）取 `n=eps`（Maxs clamp），保留 `y·s` 项，为 A2 定义语义。

## 调用说明

| 调用方式 | 说明 |
|----------|------|
| GE 图 | 作为 GE 梯度图内部反向算子，由图层生成，无独立 aclnn/框架入口。 |
