# LpNormUpdateV2

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Ascend 350系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

> 说明：本目录仅交付 Ascend 950PR/950DT 与 Ascend 350 的 arch35 实现；Atlas A3/A2 的支持来自同版本 CANN 基线，不表示本目录新增了对应实现。

## 功能说明

- 算子功能：LpNormUpdateV2是Lp范数两步计算的"更新"（Update）阶段算子。接收LpNormReduceV2的归约结果`x = Σ|x|^p`（非负实数），按范数阶数`p`选择对应的取根分支计算`f_p(x)`，并与数值稳定常数`epsilon`取最大值，得到更新结果`y = max(f_p(x), ε_eff)`。

- 计算公式：

  $$
  y = \max\left(f_p(x),\ \varepsilon_{\text{eff}}\right)
  $$

  其中$f_p(x)$按$p$值分3个分支：

  | 分支 | 触发条件 | 计算公式 |
  |------|---------|---------|
  | 恒等分支 | p ∈ {0, 1, ±inf}；适配层 ±INT/±FLT_MAX 哨兵按 ±inf 处理 | f_p(x) = x |
  | sqrt分支 | p ≈ 2.0 | f_p(x) = √x |
  | 幂运算分支 | 其他p值 | f_p(x) = exp(ln(x)/p) |

  有效epsilon $\varepsilon_{\text{eff}}$ 受输入dtype影响：FP16下 $0 < \varepsilon \leq 10^{-7}$ 时提升到 $10^{-7}$（防下溢），$\varepsilon = 0$ 保持 0；FP32/BF16直接使用 $\varepsilon$。

- 使用场景：作为`torch.linalg.vector_norm`在Ascend NPU上的关键子步骤，与LpNormReduceV2配合使用。典型场景包括训练阶段梯度裁剪（`clip_grad_norm_`）、权重归一化（WeightNorm）等。

  端到端等价关系：

  ```text
  LpNormReduceV2(x, p) → LpNormUpdateV2(S, p, epsilon=0) ≡ linalg_vector_norm(x, ord=p)
  ```

## 参数说明

<table style="table-layout: fixed"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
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
    <td>x</td>
    <td>输入</td>
    <td>LpNormReduceV2的归约结果Σ|input|^p，非负实数。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>更新结果max(f_p(x), ε_eff)，与x同shape同dtype。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>p</td>
    <td>属性</td>
    <td><ul><li>范数阶数，默认值为2.0。</li><li>支持有限浮点值及±inf；NaN未定义。</li><li>适配层用±INT_MAX/±INT_MIN或±FLT_MAX编码±inf时，按±inf处理。</li></ul></td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>epsilon</td>
    <td>属性</td>
    <td><ul><li>数值稳定常数，默认值为1e-12。</li><li>支持有限 ε≥0；+inf、NaN 与负值未定义。</li><li>FP16下0&lt;ε≤1e-7时自动提升到1e-7；ε=0保持0。</li></ul></td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
</tbody></table>

GE IR定义：

```cpp
REG_OP(LpNormUpdateV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .ATTR(epsilon, Float, 1e-12)
    .OP_END_FACTORY_REG(LpNormUpdateV2)
```

## 约束说明

- 输入`x`必须为非负实数（来自LpNormReduceV2的归约结果Σ|input|^p ≥ 0）；若传入负值，Sqrt/Power 前会夹紧至 0（与 V1 行为一致）。
- 输出`y`与输入`x`完全同shape同dtype，无广播（逐元素操作）。
- dtype升精度策略：
  - FP16：中间计算提升到FP32（FP16→FP32→FP16），对齐PyTorch `opmath_type<Half>=float`。
  - BF16：中间计算提升到FP32（BF16→FP32→BF16），输出用四舍五入还原。
  - FP32：直接在FP32精度计算。
- epsilon保护：FP16下0&lt;ε≤1e-7时自动提升到1e-7（FP16最小亚正规数约6e-8，1e-12会下溢为0）；ε=0保持0；FP32/BF16直接使用传入值。
- p分支规则：
  - p ∈ {0, 1, ±inf}：走恒等分支（归约结果已是终值，无需取根）。适配层若用 ±INT_MAX/±INT_MIN 或 ±FLT_MAX 编码 ±inf，Host 按恒等处理；有限 p=±2^31 与内部哨兵不可区分，调用方应避免使用该有限值。
  - p ≈ 2.0：走sqrt分支（使用高精度sqrt指令）；判定为 `math.isclose(p, 2.0)` 默认参数（rel_tol=1e-9, abs_tol=0）。
  - 其他p值：走log-exp分支（exp(ln(x)/p)），大正值经exp可能溢出。
- `p=NaN`、`epsilon=NaN/±inf` 未定义，不建议传入；`p=±inf` 及适配层的 ±INT/±FLT_MAX 编码按恒等处理。
- 确定性说明：默认确定性实现（逐元素操作，无归约/矩阵运算，天然确定性）。
- 输入`x`的 rank 必须 ≤ 8，各维必须非负；动态 shape 的 `-1`（未知维）与 `-2`（未知 rank）需由框架先解析，Tiling 拒绝未解析的负维；0 维按标量 1 个元素处理。
- FP32 次正规输入在 Ascend 950PR（CANN 9.3.0）上会被硬件 FTZ 为 0，按 0 处理：p>0 时输出 ε_eff，有限负 p 且 x=0 时输出 +inf，恒等分支（含 p=-inf）按 x=0 处理；若业务依赖次正规精度，需要额外的缩放/软件处理，不在当前算子保证范围内。
- 支持空Tensor；本算子不提供 ACLNN 接口，Kernel/GEIR 输入按连续 ND 处理，非连续输入需由框架/调用方先转换为连续内存。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/arch35/test_geir_lp_norm_update_v2.cpp">test_geir_lp_norm_update_v2</a></td>
    <td>通过REG_OP(LpNormUpdateV2)入图，由GE调度执行；IR 定义见 <a href="./op_graph/lp_norm_update_v2_proto.h">lp_norm_update_v2_proto.h</a>。</td>
  </tr>
</tbody></table>
