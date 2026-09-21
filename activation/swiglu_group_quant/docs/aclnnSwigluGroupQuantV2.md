# aclnnSwigluGroupQuantV2

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/swiglu_group_quant)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

### 接口功能

`aclnnSwigluGroupQuantV2` 是 [aclnnSwigluGroupQuant](aclnnSwigluGroupQuant.md) 的 V2 接口，
对应 **`quantMode=5`（mx_quant_v2）** 这一独立量化模式，在 V1 的 MX 量化基础上新增：

- 新增 `alpha`、`bias` 两个属性，支持变体 ClippedSwiGLU 激活
  $A' \cdot \sigma(\alpha \cdot A') \cdot (B' + \beta)$；
- `weightOptional` 的数据类型由 FLOAT32 扩展为 **FLOAT16、BFLOAT16、FLOAT32**；
- 量化尺度采用 **CuBALS**（`scale_alg=1`，无 amax 下限），与双轴算子
  `swiglu_group_quant_with_dual_axis` 的第 1 路共享同一 MX kernel，
  因此训练（双轴）与推理（单轴 `quantMode=5`）的第 1 路量化数值保持一致。

> **与 V1 的关系**：`quantMode=5` 是独立模式，不由 V1 的参数组合推导。
> V1 的 `quantMode=0/1/2/3` 走 `aclnnSwigluGroupQuant`；只有 `quantMode=5` 走本接口。
> `alpha=1.0`、`bias=0.0` 且 weight 为 FLOAT32（或不传）时，本接口的激活与
> V1 的 `quantMode=1` 一致，但量化尺度编码不同（见“量化计算”）。

### 计算公式

**基础计算流程**

```txt
步骤一：输入切分
步骤二：Clamp处理（可选）
步骤三：变体SwiGLU激活
步骤四：Weight加权（可选）
步骤五：MX FP8量化（CuBALS）
```

> `quantMode=5` 不支持 `group_index` 与 `scale`，因此无分组截断与静态量化步骤；
> 输入 `x` 必须为二维，全部 `T` 行参与计算。

<details>
<summary><strong>步骤一：输入切分</strong></summary>

输入张量 $\mathbf{x} \in \mathbb{R}^{T \times D}$ 沿最后一维切分为两部分（$H = D/2$）：

$$
\mathbf{x}_0[t, h] = \mathbf{x}[t, h], \quad h \in [0, H)
$$

$$
\mathbf{x}_1[t, h] = \mathbf{x}[t, h + H], \quad h \in [0, H)
$$

</details>

<details>
<summary><strong>步骤二：Clamp处理（可选）</strong></summary>

当 `clampLimit > 0` 时，对输入进行限制：

$$
\mathbf{x}_0'[t, h] = \min(\mathbf{x}_0[t, h], c)
$$

$$
\mathbf{x}_1'[t, h] = \min(\max(\mathbf{x}_1[t, h], -c), c)
$$

其中 $c$ 为 `clampLimit`。`clampLimit = -1.0` 时不启用。

**Clamp的作用**：

- $\mathbf{x}_0$（门控分支）限制为正值范围 $[0, c]$，防止 sigmoid 梯度消失
- $\mathbf{x}_1$（线性分支）限制为对称范围 $[-c, c]$，防止数值溢出

</details>

<details>
<summary><strong>步骤三：变体SwiGLU激活</strong></summary>

激活函数（逐元素计算），带 `alpha`、`bias` 的变体形式：

$$
\mathbf{y}_{\text{swiglu}}[t, h] = \mathbf{x}_0'[t, h] \cdot \sigma\!\left(\alpha \cdot \mathbf{x}_0'[t, h]\right) \cdot \left(\mathbf{x}_1'[t, h] + \beta\right)
$$

其中：

- $\alpha$ 为 `alpha`，默认 $1.0$
- $\beta$ 为 `bias`，默认 $0.0$
- $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ 为 Sigmoid 函数

当 $\alpha = 1.0$、$\beta = 0.0$ 时退化为标准 SwiGLU：

$$
\mathbf{y}_{\text{swiglu}}[t, h] = \text{Swish}(\mathbf{x}_0'[t, h]) \cdot \mathbf{x}_1'[t, h],
\quad \text{Swish}(z) = z \cdot \sigma(z)
$$

**完整计算步骤分解**：

$$
\begin{aligned}
t_1[t, h] &= -\alpha \cdot \mathbf{x}_0'[t, h] \quad \text{(muls)} \\
t_2[t, h] &= e^{t_1[t, h]} = e^{-\alpha \cdot \mathbf{x}_0'[t, h]} \quad \text{(exp)} \\
t_3[t, h] &= t_2[t, h] + 1 = 1 + e^{-\alpha \cdot \mathbf{x}_0'[t, h]} \quad \text{(adds)} \\
t_4[t, h] &= \frac{\mathbf{x}_0'[t, h]}{t_3[t, h]} = \mathbf{x}_0'[t, h] \cdot \sigma\!\left(\alpha \cdot \mathbf{x}_0'[t, h]\right) \quad \text{(div)} \\
t_5[t, h] &= \mathbf{x}_1'[t, h] + \beta \quad \text{(adds)} \\
\mathbf{y}_{\text{swiglu}}[t, h] &= t_4[t, h] \cdot t_5[t, h] \quad \text{(mul)}
\end{aligned}
$$

**yOrigin输出**：

`outputOrigin` 设置为 True 时，`yOrigin` 输出 SwiGLU 的结果 $\mathbf{y}_{\text{swiglu}}$
（**weight 加权前**，但已包含 clamp、alpha、bias 的作用），可直接用于反向计算 `grad_weight`。

</details>

<details>
<summary><strong>步骤四：Weight加权（可选）</strong></summary>

当提供 `weight` 时，对 SwiGLU 输出进行加权：

$$
\mathbf{y}_{\text{weighted}}[t, h] = \mathbf{y}_{\text{swiglu}}[t, h] \cdot w[t]
$$

其中 $w[t]$ 为第 $t$ 个 token 的 weight 值，可按 FLOAT16、BFLOAT16、FLOAT32 传入，
参与计算时按 FP32 精度处理。

**MoE场景**：weight 来自专家路由器的 softmax 输出，表示该 token 对当前专家的权重。

</details>

<details>
<summary><strong>步骤五：MX FP8量化（CuBALS）</strong></summary>

**MX量化原理**：采用 **E8M0 Scale** + **FP8 Data** 的组合。

**分组方式**：每 **32 元素** 为一组，不足 32 的元素补 0 参与计算：

$$
\mathbf{y} = [\mathbf{g}_0, \mathbf{g}_1, \ldots, \mathbf{g}_K], \quad \mathbf{g}_i \in \mathbb{R}^{32}
$$

**Amax计算**（CuBALS 无下限）：

$$
a_i = \max_{j=0}^{31} |\mathbf{g}_i[j]|
$$

**原始Scale计算**：

$$
s_i^{\text{raw}} = \frac{a_i}{M_{\text{fp8}}}
$$

其中 $M_{\text{fp8}}$ 取值：

- FP8 E4M3FN：$M_{\text{fp8}} = 448.0$
- FP8 E5M2：$M_{\text{fp8}} = 57344.0$

**指数向上取整（CuBALS）**：从 $s_i^{\text{raw}}$ 提取无偏指数 $E_i$ 与尾数 $M_i$，
为保证量化不溢出对指数向上取整：

$$
E_i^{*} =
\begin{cases}
E_i + 1, & s_i^{\text{raw}} \text{为正规数，且 } E_i < 254 \text{ 且 } M_i > 0 \\
E_i + 1, & s_i^{\text{raw}} \text{为非正规数，且 } M_i > 0.5 \\
E_i, & \text{否则}
\end{cases}
$$

$$
s_i = 2^{E_i^{*}}
$$

**E8M0 Scale编码**：$s_i$ 以无偏指数形式存入 FLOAT8_E8M0：

$$
s_i^{\text{e8m0}} = E_i^{*} + 127
$$

**全零块处理**：$a_i = 0$ 时 $s_i^{\text{e8m0}} = 0$（无 amax 下限，与双轴算子一致）。

**量化计算**：

$$
\mathbf{y}_{\text{quant}}[t, j] = \text{cast\_fp8\_rint}\!\left(\mathbf{y}_{\text{weighted}}[t, j] \cdot \frac{1}{s_i}\right),
\quad j \in \text{group } i
$$

其中 `cast_fp8_rint` 为 FP32 到 FP8 的类型转换，采用 **RINT（就近舍入）** 模式。

</details>

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnSwigluGroupQuantV2GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSwigluGroupQuantV2”接口执行计算。

```Cpp
aclnnStatus aclnnSwigluGroupQuantV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightOptional,
  const aclTensor *groupIndexOptional,
  const aclTensor *scaleOptional,
  int64_t          dstType,
  int64_t          quantMode,
  int64_t          blockSize,
  bool             roundScale,
  double           clampLimit,
  double           dstTypeMax,
  bool             outputOrigin,
  double           alpha,
  double           bias,
  const aclTensor *yOut,
  const aclTensor *yScaleOut,
  const aclTensor *yOriginOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

> 与 V1 相比，本接口在 `outputOrigin` 之后新增 `alpha`、`bias` 两个入参，
> 其余参数的位置和含义与 `aclnnSwigluGroupQuant` 一致。

## aclnnSwigluGroupQuantV2GetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 260px">
  <col style="width: 110px">
  <col style="width: 220px">
  <col style="width: 420px">
  <col style="width: 180px">
  <col style="width: 90px">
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
      <td>SwiGLU输入。</td>
      <td><ul><li><b>必须为二维</b>，shape为[T, D]。</li><li>D须<b>大于等于64且能被64整除</b>。</li><li>不支持空Tensor（T须大于0）。</li><li>数据类型为FLOAT16、BFLOAT16。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weightOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>MOE权重张量，用于SwiGLU输出的加权计算。</td>
      <td><ul><li>可选参数。</li><li>不为空时，数据类型为<b>FLOAT16、BFLOAT16或FLOAT32</b>，元素个数需等于T。</li><li><b>FLOAT16、BFLOAT16为V2新增能力</b>。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>分组索引。</td>
      <td><ul><li><b>quantMode=5 不支持，必须传 nullptr。</b></li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scaleOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>静态量化invScale。</td>
      <td><ul><li><b>quantMode=5 不支持，必须传 nullptr。</b></li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>目标量化类型。</td>
      <td><ul><li>支持取值35、36，分别表示FLOAT8_E5M2、FLOAT8_E4M3FN。</li><li>不支持FP4类型（FLOAT4_E2M1/FLOAT4_E1M2）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td><ul><li><b>本接口仅支持取值5（mx_quant_v2）</b>。</li><li>取值0/1/2/3请使用 <a href="aclnnSwigluGroupQuant.md">aclnnSwigluGroupQuant</a>。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockSize（int64_t）</td>
      <td>输入</td>
      <td>量化块大小。</td>
      <td><ul><li>0表示使用当前量化模式的默认block大小。</li><li>quantMode为5时，支持0或32。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale（bool）</td>
      <td>输入</td>
      <td>是否将scale取整为2的幂。</td>
      <td><ul><li>quantMode为5时，roundScale必须为true。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit（double）</td>
      <td>输入</td>
      <td>SwiGLU计算前的clamp阈值。</td>
      <td><ul><li>-1.0表示不启用clamp。</li><li>启用clamp时，clampLimit必须大于0。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax（double）</td>
      <td>输入</td>
      <td>目标量化类型的最大有限值。</td>
      <td><ul><li>quantMode为5时该参数不生效，默认15.0。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOrigin（bool）</td>
      <td>输入</td>
      <td>是否输出weight加权前的SwiGLU结果。</td>
      <td><ul><li>true表示输出yOrigin，为false时yOrigin输出无效。</li><li><b>V2支持true</b>（V1仅在MX模式下支持）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha（double）</td>
      <td>输入</td>
      <td><b>V2新增。</b>SwiGLU激活中Sigmoid输入的缩放系数。</td>
      <td><ul><li>默认值为1.0，表示不缩放，退化为标准SwiGLU。</li><li>需为有限正数（alpha &gt; 0）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias（double）</td>
      <td>输入</td>
      <td><b>V2新增。</b>SwiGLU激活中线性分支的偏置。</td>
      <td><ul><li>默认值为0.0，表示无偏移。</li><li>需为有限数。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>量化输出。</td>
      <td><ul><li>shape为[T, D/2]。</li><li>数据类型需与dstType一致。</li></ul></td>
      <td>FLOAT8_E5M2、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yScaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>量化scale输出。</td>
      <td><ul><li>shape为[T, ceil(ceil((D/2)/32)/2), 2]，最后一维每2个scale成对存放。</li><li>数据类型为FLOAT8_E8M0。</li><li>未使用的padding位置填0。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yOriginOut（aclTensor*）</td>
      <td>输出</td>
      <td>weight加权前的SwiGLU结果。</td>
      <td><ul><li>shape为[T, D/2]。</li><li>数据类型需与x一致。</li><li>不支持空指针。</li><li>outputOrigin为false时不写入内容，但shape仍为[T, D/2]。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x、yOut、yScaleOut、yOriginOut、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>输入或输出的数据类型不在支持范围内。</td>
    </tr>
    <tr>
      <td>输入或输出的shape不满足约束（例如x非二维、D未按64对齐）。</td>
    </tr>
    <tr>
      <td>dstType、quantMode、blockSize、roundScale或clampLimit不符合当前支持的值。</td>
    </tr>
    <tr>
      <td>alpha不是有限正数，或bias不是有限数。</td>
    </tr>
    <tr>
      <td>weightOptional不满足可选输入约束，或非法传入了groupIndexOptional/scaleOptional。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>多个输入tensor之间的shape信息不匹配、输入属性不在取值范围（详见参数说明）。</td>
    </tr>
  </tbody></table>

## aclnnSwigluGroupQuantV2

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluGroupQuantV2GetWorkspaceSize获取。</td>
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
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：aclnnSwigluGroupQuantV2默认确定性实现。
- **量化模式**：仅支持 `quantMode=5`；`dstType` 支持35（FLOAT8_E5M2）与36（FLOAT8_E4M3FN）。
- **输入形状**：`x` 必须为二维 `[T, D]`，`T > 0`，`D >= 64` 且 `D % 64 == 0`。
- **blockSize** 支持0或32；**roundScale** 必须为true。
- **不支持** `groupIndexOptional`（分组截断）与 `scaleOptional`（静态量化），二者必须传 `nullptr`。
- **weightOptional** 支持 FLOAT16、BFLOAT16、FLOAT32，元素数为 `T`。
- **`yOriginOut` 语义**：输出的是 weight 加权前的 SwiGLU 激活结果（含 clamp、alpha、bias 的作用），
  与 `weight` 取值无关，可直接用于反向计算 `grad_weight`。
- **尺度算法**：固定 CuBALS（`scale_alg=1`），无 amax 下限；全零块的 scale 编码为0。
  该算法与双轴算子 `swiglu_group_quant_with_dual_axis` 的第 1 路复用同一 kernel，
  保证训练与推理的第 1 路量化数值一致。
- **与V1的差异**：`quantMode=5` 只在本接口支持；`aclnnSwigluGroupQuant` 的
  `quantMode=1` 保留了原有的 scale 编码（amax 下限 $10^{-4}$），二者在同一输入下的
  量化 scale 可能不同（全零块及 amax 极小的块）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_quant_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 构造输入与输出：x[T, D] 沿末维前后切分为 A/B，weight 为逐 token 权重。
    // quantMode=5 要求 D 大于等于 64 且能被 64 整除；H = D / 2。
    std::vector<int64_t> xShape = {64, 128};
    std::vector<int64_t> weightShape = {64};
    std::vector<int64_t> yShape = {64, 64};
    // MX 的 scale 以「两个一组」存放：shape = [T, ceil(ceil(H/32)/2), 2]
    std::vector<int64_t> yScaleShape = {64, 1, 2};
    std::vector<uint16_t> xHostData(GetShapeSize(xShape), 0x3C00);              // FP16 1.0
    std::vector<uint16_t> weightHostData(GetShapeSize(weightShape), 0x3C00);    // FP16 1.0
    std::vector<uint8_t> yHostData(GetShapeSize(yShape), 0);
    std::vector<uint8_t> yScaleHostData(GetShapeSize(yScaleShape), 0);
    std::vector<uint16_t> yOriginHostData(GetShapeSize(yShape), 0);

    void* xDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* yScaleDeviceAddr = nullptr;
    void* yOriginDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* y = nullptr;
    aclTensor* yScale = nullptr;
    aclTensor* yOrigin = nullptr;
    CHECK_RET(CreateAclTensor(xHostData, xShape, &xDeviceAddr, ACL_FLOAT16, &x) == ACL_SUCCESS, return 1);
    // FLOAT16/BFLOAT16 weight 是 V2 新增能力，仅在 quantMode=5 时支持。
    CHECK_RET(CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, ACL_FLOAT16, &weight) == ACL_SUCCESS,
              return 1);
    CHECK_RET(CreateAclTensor(yHostData, yShape, &yDeviceAddr, ACL_FLOAT8_E4M3FN, &y) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateAclTensor(yScaleHostData, yScaleShape, &yScaleDeviceAddr, ACL_FLOAT8_E8M0, &yScale) == ACL_SUCCESS,
              return 1);
    CHECK_RET(CreateAclTensor(yOriginHostData, yShape, &yOriginDeviceAddr, ACL_FLOAT16, &yOrigin) == ACL_SUCCESS,
              return 1);

    // alpha / bias 为 V2 新增参数；两者取默认值(1.0/0.0)时激活与 V1 的 quantMode=1 一致。
    constexpr int64_t dstType = 36;   // 36: FLOAT8_E4M3FN
    constexpr int64_t quantMode = 5;  // 5: MX quant V2
    constexpr int64_t blockSize = 32;
    constexpr bool roundScale = true;
    constexpr double clampLimit = 7.0;
    constexpr double dstTypeMax = 15.0;
    constexpr bool outputOrigin = true;
    constexpr double alpha = 1.702;
    constexpr double bias = 1.0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // groupIndexOptional 与 scaleOptional 在 quantMode=5 时必须传 nullptr
    ret = aclnnSwigluGroupQuantV2GetWorkspaceSize(x, weight, nullptr, nullptr, dstType, quantMode, blockSize,
                                                  roundScale, clampLimit, dstTypeMax, outputOrigin, alpha, bias, y,
                                                  yScale, yOrigin, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSwigluGroupQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnSwigluGroupQuantV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupQuantV2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> resultData(GetShapeSize(yShape), 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
                      resultData.size() * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("y result[0] is: %d\n", resultData[0]);

    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(y);
    aclDestroyTensor(yScale);
    aclDestroyTensor(yOrigin);
    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(yScaleDeviceAddr);
    aclrtFree(yOriginDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
