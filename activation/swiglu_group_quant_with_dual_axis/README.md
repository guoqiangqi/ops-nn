# SwigluGroupQuantWithDualAxis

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

该算子融合 Clipped-SwiGLU、可选逐行 weight 乘法以及**两个方向**的 MX FP8 量化，一次调用输出五路结果：

- `y1`、`mxScale1`：沿最后一维（-1 轴）量化，每个 token 行内每 32 个元素共享一个尺度。
- `y2`、`mxScale2`：沿行方向（-2 轴）量化；group 场景按 `group_index` 的分组边界，组内每 32 行、每列共享一个尺度；non-group 场景按全体行成块。
- `yOrigin`：可选的乘 weight 前激活结果。

第一路的量化数值与单轴算子 `SwigluGroupQuant` 的 `quantMode=5` **逐字节一致**（两者复用同一 MX kernel），
因此训练侧（本算子）与推理侧（单轴 `quantMode=5`）的第一路结果对齐。

### 计算公式

Clamped-SwiGLU 激活公式：

$$
F[t, h] = \text{clamp}_{max}(A[t, h], L) \times \sigma\!\left(\alpha \times \text{clamp}_{max}(A[t, h], L)\right)
\times \left(\text{clamp}(B[t, h], -L, L) + \beta\right)
$$

其中：

- $A = x[:, :H]$、$B = x[:, H:]$，$H = D/2$
- $L$ 为 `clampLimit`，`-1.0` 表示不启用 Clamp
- $\alpha$ 为 `alpha`，$\beta$ 为 `bias`
- $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ 为 Sigmoid

**基础计算流程**

```txt
步骤一：输入切分（沿末维前后切分为 A、B）
步骤二：Clamp处理（可选）
步骤三：变体SwiGLU激活
步骤四：Weight加权（可选）
步骤五：双轴MX FP8量化（第一路 -1 轴 / 第二路 -2 轴）
```

<details>
<summary><strong>步骤一：输入切分</strong></summary>

输入张量 $\mathbf{x} \in \mathbb{R}^{T \times D}$ 沿最后一维前后切分为两部分（$H = D/2$）：

$$
A[t, h] = \mathbf{x}[t, h], \quad h \in [0, H)
$$

$$
B[t, h] = \mathbf{x}[t, h + H], \quad h \in [0, H)
$$

</details>

<details>
<summary><strong>步骤二：Clamp处理（可选）</strong></summary>

当 `clampLimit > 0` 时：

$$
A'[t, h] = \min(A[t, h], L)
$$

$$
B'[t, h] = \min(\max(B[t, h], -L), L)
$$

**Clamp 的作用**：门控分支 $A$ 限制为 $[0, L]$，防止 sigmoid 饱和；线性分支 $B$ 限制为 $[-L, L]$，防止数值溢出。

</details>

<details>
<summary><strong>步骤三：变体SwiGLU激活</strong></summary>

$$
F[t, h] = A'[t, h] \cdot \sigma\!\left(\alpha \cdot A'[t, h]\right) \cdot \left(B'[t, h] + \beta\right)
$$

$\alpha = 1.0$、$\beta = 0.0$ 时退化为标准 SwiGLU。激活在 FP32 精度下计算，
最终结果舍入到输入 dtype（记为 $R_T(\cdot)$）：

$$
\text{yOrigin} = R_T(F)
$$

`output_origin=true` 时输出该值（不含 weight 影响），可直接用于反向计算 `grad_weight`。

</details>

<details>
<summary><strong>步骤四：Weight加权（可选）</strong></summary>

当提供 `weight` 时：

$$
u[t, h] = R_T\!\left(R_T(F[t, h]) \cdot w[t]\right)
$$

`weight` 缺省时 $u = R_T(F)$。$u$ 即两个量化分支共用的量化输入，在 `x.dtype`（FP16/BF16）下物化。

</details>

<details>
<summary><strong>步骤五：双轴MX FP8量化</strong></summary>

两路量化均遵循 CuBALS（`scaleAlg=1`）尺度算法，块大小固定 32，`round_scale` 固定生效。
量化前需先计算块内绝对值最大值，再映射到目标类型的可表示范围：

$$
s^{raw} = \frac{amax}{Amax(DType)}
$$

其中 $Amax(DType)$：FP8_E4M3FN 为 $448.0$，FP8_E5M2 为 $57344.0$。

从 $s^{raw}$ 提取无偏指数 $E$ 与尾数 $M$，为保证量化不溢出对指数向上取整：

$$
E^{*} =
\begin{cases}
E + 1, & s^{raw} \text{为正规数，且 } E < 254 \text{ 且 } M > 0 \\
E + 1, & s^{raw} \text{为非正规数，且 } M > 0.5 \\
E, & \text{否则}
\end{cases}
$$

$$
s = 2^{E^{*}}, \qquad mxScale = E^{*} + 127 \ (\text{FP8\_E8M0})
$$

块内数据按 $d = Q8(u / s)$ 量化，FP32→FP8 采用 **RINT（就近舍入）**。
若块内 $amax = 0$（全零块），$mxScale = 0$。

<details>
<summary><strong>第一路（-1 轴，`y1` / `mxScale1`）</strong></summary>

每个 token 行的行内，沿末维每 32 个元素成块，各行独立计算尺度：

$$
amax[t, c] = \max_{i=0}^{31} |u[t, 32c + i]|
$$

$$
mxScale1[t, c] = \text{CuBALS}(amax[t, c]), \qquad y1[t, j] = Q8\!\left(\frac{u[t, j]}{s[t, \lfloor j/32 \rfloor]}\right)
$$

`mxScale1` 物理排布为 `[T, ceil(ceil(H/32)/2), 2]`，最后一维每 2 个 scale 成对存放，不足处补 0。

</details>

<details>
<summary><strong>第二路（-2 轴，`y2` / `mxScale2`）</strong></summary>

**group 场景**：按 `group_index` 给出的分组边界，组内每 32 行成块，同一列共享一个尺度，
块不跨组（组末不足 32 行补 0）：

$$
amax[g, b, j] = \max_{i=0}^{31} |u[e_{g-1} + 32b + i,\ j]|
$$

$$
y2[t, j] = Q8\!\left(\frac{u[t, j]}{s\big[g(t),\ \lfloor (t - e_{g(t)-1})/32 \rfloor,\ j\big]}\right)
$$

**non-group 场景**：退化为全体行按 32 行成块，每列独立求尺度。

`mxScale2` 物理排布为 `[pair 数, H, 2]`，同一 `pair` 内的第二个 32 行块的 scale 写入最后一维的 `slot1`；
未使用的预留槽位补 0。

</details>

</details>

### 与单轴算子的一致性

二维输入下，本算子的第一路与单轴 `SwigluGroupQuant` 的 `quantMode=5` 复用同一 MX kernel
（[`swiglu_group_quant_mx_kernel.h`](op_kernel/arch35/swiglu_group_quant_mx_kernel.h)），
激活、第一路尺度与量化共用同一数值逻辑，相同输入和参数下第一路结果逐字节一致。
第二路为本算子独有（单轴 `quantMode=5` 不支持 `group_index`）。

## 接口

- ACLNN：[`aclnnSwigluGroupQuantWithDualAxis`](docs/aclnnSwigluGroupQuantWithDualAxis.md)
- Torch：[`swiglu_group_quant_with_dual_axis`](docs/torchapi_swiglu_group_quant_with_dual_axis.md)

## 参数说明

| 参数 | 输入/输出 | 数据类型 | 维度(shape) | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | FLOAT16、BFLOAT16 | 2 维 `[T, 2H]` | SwiGLU 输入，非空，`2H >= 64` 且能被 64 整除；支持非连续。 |
| `weight` | 可选输入 | FLOAT16、BFLOAT16、FLOAT32 | 1-8 维，元素数为 `T` | 逐 token 权重；**仅 group 场景支持**；支持非连续。 |
| `group_index` | 可选输入 | INT64 | 1 维 `[G]`，非空 | 累积组端索引（cumsum 语义）：元素非负、非递减、末元素等于 `T`；相邻相等表示空组；不传表示 non-group。支持非连续。 |
| `dst_type` | 属性 | INT64 | - | 目标量化类型：`35`=FLOAT8_E5M2，`36`=FLOAT8_E4M3FN（默认 `36`）。 |
| `quant_mode` | 属性 | INT64 | - | 量化模式，**仅支持 `1`**（双轴 MX FP8）。 |
| `clamp_limit` | 属性 | FLOAT | - | Clamp 阈值，默认 `-1.0` 表示不启用；启用时必须为有限正数。 |
| `output_origin` | 属性 | BOOL | - | 是否输出乘 weight 前的激活 `y_origin`，默认 `false`。 |
| `alpha` | 属性 | FLOAT | - | Sigmoid 输入缩放系数，默认 `1.0`，必须为有限正数。 |
| `bias` | 属性 | FLOAT | - | 线性分支偏置，默认 `0.0`，必须为有限数。 |

## 输出Shape

| 输出 | Shape | dtype |
| --- | --- | --- |
| `y1` | `[T, H]` | 与 `dst_type` 一致 |
| `mxScale1` | `[T, ceil(ceil(H/32)/2), 2]` | FLOAT8_E8M0 |
| `y2` | `[T, H]` | 与 `dst_type` 一致 |
| `mxScale2`（group） | `[floor(T/64) + G, H, 2]` | FLOAT8_E8M0 |
| `mxScale2`（non-group） | `[ceil(T/64), H, 2]` | FLOAT8_E8M0 |
| `yOrigin` | `output_origin=true` 时 `[T, H]`，否则为 `[0]` 占位 | 与 `x` 一致 |

其中 `H = D/2 = x.shape[-1]/2`，`G = group_index.numel()`。

## 规格约束

- `x` 仅支持二维 `[T, 2H]`、FLOAT16 或 BFLOAT16，非空，`2H >= 64` 且能被 64 整除。
- `quant_mode` 仅支持 `1`；`dst_type` 仅支持 FLOAT8_E4M3FN（默认）与 FLOAT8_E5M2。
- `weight` 仅在提供 `group_index` 时允许，元素数必须等于 `T`；non-group 场景传 `weight` 将被拒绝。
- `group_index` 为累积组端索引，元素值在**设备侧**执行时校验：非法值（负值、递减、越界、末元素不等于 `T`）
  会触发设备执行异常，异步调用可能在后续流同步时才报告失败；失败后所有输出均不可使用。
  `GetWorkspaceSize` 阶段只校验 dtype、维数与元素个数，不保证元素值合法。
- `clamp_limit = -1.0` 关闭 Clamp，否则必须为有限正数；`alpha` 必须为有限正数，`bias` 必须有限。
- 仅前向，不支持 autograd。
- 默认支持确定性计算。
- `x`、`weight`、`group_index` 均支持非连续 Tensor（内部自动转连续）。

## 调用示例

- ACLNN 示例：[`test_aclnn_swiglu_group_quant_with_dual_axis.cpp`](examples/test_aclnn_swiglu_group_quant_with_dual_axis.cpp)
- Torch 示例见 [Torch API 文档](docs/torchapi_swiglu_group_quant_with_dual_axis.md)。

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn((128, 768), dtype=torch.bfloat16, device="npu")
group_index = torch.tensor([32, 64, 96, 128], dtype=torch.int64, device="npu")

y1, mx_scale1, y2, mx_scale2, y_origin = cann_ops_nn.swiglu_group_quant_with_dual_axis(
    x,
    group_index=group_index,
    dst_type=292,          # float8_e4m3fn
    clamp_limit=7.0,
    output_origin=True,
    alpha=1.702,
    bias=1.0,
)
```
