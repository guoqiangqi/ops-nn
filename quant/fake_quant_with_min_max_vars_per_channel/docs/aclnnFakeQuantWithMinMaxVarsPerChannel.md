# aclnnFakeQuantWithMinMaxVarsPerChannel

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 说明：本接口当前仅适配 <term>Ascend 950PR/Ascend 950DT</term>（arch35 / DAV_3510 / RegBase 编程范式）。算子内部实现遵循 `ascend-quant-ops-design` 技能的 **静态量化 / 尾轴 per-channel / fake-quant（PER_MODE=2，Native PC）** 标准；其他芯片不支持。

## 功能说明

- **接口功能**：完成对输入张量 `x` 按 **尾轴（最后一维）** 进行 **per-channel 量化模拟（fake quantize）**。给定每个通道独立的 `min` / `max` 边界以及量化位宽 `numBits` 和窄范围标志 `narrowRange`，将 `x` 模拟量化到 `[quant_min, quant_max]` 区间后再反量化回 fp32 输出 `y`，保持 `y.shape == x.shape`、`y.dtype == FLOAT`。
- **使用场景**：模型量化感知训练（QAT）阶段，沿权重或激活的通道维度模拟量化效果，让前向计算包含量化误差，反向梯度仍可以通过 STE 等机制回传。
- **计算公式**：

  设 `C = x.shape[-1]`，`min.shape = max.shape = [C]`，`num_bits ∈ [2, 16]`。

  $$
  quant\_min = \begin{cases} 1.0 & narrow\_range = true \\ 0.0 & narrow\_range = false \end{cases}, \quad quant\_max = 2^{num\_bits} - 1
  $$

  对每个 channel `c`：

  $$
  scale[c] = \frac{max[c] - min[c]}{quant\_max - quant\_min}
  $$

  $$
  zero\_point\_from\_min[c] = quant\_min - \frac{min[c]}{scale[c]}
  $$

  $$
  nudged\_zero\_point[c] = \mathrm{clip\_round}(zero\_point\_from\_min[c], quant\_min, quant\_max)
  $$

  $$
  nudged\_min[c] = (quant\_min - nudged\_zero\_point[c]) \times scale[c]
  $$

  $$
  nudged\_max[c] = (quant\_max - nudged\_zero\_point[c]) \times scale[c]
  $$

  对每个元素 `x_i`（所在 channel `c = i \bmod C`）：

  $$
  clamped_i = \mathrm{clip}(x_i, nudged\_min[c], nudged\_max[c])
  $$

  $$
  out_i = \left\lfloor \frac{clamped_i - nudged\_min[c]}{scale[c]} + 0.5 \right\rfloor \times scale[c] + nudged\_min[c]
  $$

  特殊情况：当 `|min[c]| + |max[c]| = 0` 时，对应 channel 输出强制为 0。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnFakeQuantWithMinMaxVarsPerChannelGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnFakeQuantWithMinMaxVarsPerChannel"接口执行计算。

```cpp
aclnnStatus aclnnFakeQuantWithMinMaxVarsPerChannelGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *min,
  const aclTensor  *max,
  int64_t           numBits,
  bool              narrowRange,
  aclTensor        *y,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnFakeQuantWithMinMaxVarsPerChannel(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnFakeQuantWithMinMaxVarsPerChannelGetWorkspaceSize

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
      <td>待量化模拟的输入张量，对应公式中x。</td>
      <td><ul><li>本次范围不验证空Tensor。</li><li>尾轴长度C必须与min、max的长度一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>min（aclTensor*）</td>
      <td>输入</td>
      <td>每个通道的量化下界，对应公式中min。</td>
      <td><ul><li>本次范围不验证空Tensor。</li><li>shape必须为1维[C]，且C等于x.shape[-1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>max（aclTensor*）</td>
      <td>输入</td>
      <td>每个通道的量化上界，对应公式中max。</td>
      <td><ul><li>本次范围不验证空Tensor。</li><li>shape必须为1维[C]，且C等于x.shape[-1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>numBits（int64_t）</td>
      <td>输入</td>
      <td>量化位宽，对应公式中num_bits。</td>
      <td><ul><li>取值范围[2, 16]。</li><li>默认值8。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrowRange（bool）</td>
      <td>输入</td>
      <td>是否使用窄范围量化，对应公式中narrow_range。</td>
      <td><ul><li>true时quant_min=1.0，false时quant_min=0.0。</li><li>默认值false。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>量化模拟输出，对应公式中out。</td>
      <td><ul><li>shape必须与x完全一致。</li><li>数据类型必须为FLOAT。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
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

  - <term>Ascend 950PR/Ascend 950DT</term>：本接口仅支持该产品组合，其他产品组合下接口不可用。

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
      <td>x、min、max、y存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x、min、max、y的数据类型不为FLOAT。</td>
    </tr>
    <tr>
      <td>min、max的shape不是1维。</td>
    </tr>
    <tr>
      <td>min、max的长度与x.shape[-1]不一致。</td>
    </tr>
    <tr>
      <td>x.shape与y.shape不一致。</td>
    </tr>
    <tr>
      <td>numBits不在[2, 16]范围内。</td>
    </tr>
  </tbody></table>

## aclnnFakeQuantWithMinMaxVarsPerChannel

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnFakeQuantWithMinMaxVarsPerChannelGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnFakeQuantWithMinMaxVarsPerChannel默认确定性实现（本算子为Elementwise+per-channel广播，不含Reduce或矩阵运算，天然确定性）。
- **数据类型限制**：x、min、max、y均仅支持FLOAT（float32），不支持其他数据类型。
- **量化粒度限制**：仅支持 **尾轴 per-channel（Native PC，PER_MODE=2）** 量化粒度（通道维=x.shape[-1]），不支持 per-tensor / 非尾轴 per-axis（TPC）/ per-head / per-block 等其他粒度。算子内部 TilingKey 已为后续 PER_MODE 扩展预留占位。
- **shape 限制**：
  - <term>Ascend 950PR/Ascend 950DT</term>：min、max 的 shape 必须为 1 维 `[C]`，且 `C = x.shape[-1]`；min 与 max 的 shape 必须完全一致。
  - **支持任意 `C ≥ 1`**（算子内部通过尾轴二维切分保证 UB 容量，对 C 无人为硬限制）。
- **属性限制**：numBits 取值范围 `[2, 16]`（闭区间），越界返回 `ACLNN_ERR_PARAM_INVALID`。
- **特殊取值约束**：当某通道 `min[c] == max[c] == 0` 时，对应通道输出强制为 0（与参考语义一致）。
- **芯片支持**：本接口仅在 <term>Ascend 950PR/Ascend 950DT</term> 上可用，其他芯片不支持。

## 调用示例

> 本次开发不构建可运行调用示例，以下为占位，待后续扩展开发阶段补充。

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// TODO: 调用示例代码占位，待后续扩展开发阶段补充。
// 范围：本次开发"以编译通过为目标"，不实现 op_api 通路与可运行示例。
```
