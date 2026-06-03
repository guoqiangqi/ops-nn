# ClampedSwigluGrad算子需求分析与设计说明书

# 修改记录

| 时间 | 特性 | 修改人 | 涉及章节 |
| --- | --- | --- | --- |
| 2026年5月29日 | ClampedSwigluGrad算子Ascend950支持 | 刘闯 | 建档 |

# 1. 需求分析【SE】

## 1.1 需求背景

ClampedSwiglu 用于 MoE FFN 前向训练时，反向需要计算 `∂L/∂x`，并在使用 TopK 权重融合时同时回传 `∂L/∂weight`。前向涉及 SwiGLU、Clamp（gate 单侧 / up 双侧）、TopK 权重乘等多种非线性操作，反向穿过这些操作的链式法则，无法采用通用 elemwise 算子拼接得到等价梯度（Clamp 的 mask 与 SiLU 的导数耦合度高），需要一个专用融合反向算子。

**基线选择逻辑**：
1. PyTorch autograd 对 silu / mul / min / clamp 的标准求导规则（边界开区间约定与前向 clamp 对齐）
2. 论文公式（GLU Variants Improve Transformer，Shazeer 2020）
3. DeepSeek-V4-Flash Expert 前向实现（gate 单侧 clamp + up 双侧 clip + SwiGLU + 权重乘）

## 1.2 基准分析

### 1.2.1 梯度公式推导（链式法则）

#### 正向计算基本介绍

SwiGLU（Swish-Gated Linear Unit）是一种融合门控机制的激活函数，广泛应用于 Transformer 的 FFN 层。ClampedSwiglu 在标准 SwiGLU 上增加了数值稳定性约束。

**前向计算公式**：

设输入张量 $\mathbf{x} \in \mathbb{R}^{T \times 2H}$，沿最后一维切分为 gate 部分 $\mathbf{x}_0$ 和 up 部分 $\mathbf{x}_1$：

$$
\mathbf{x}_0[t, h] = \mathbf{x}[t, h], \quad h \in [0, H)
$$

$$
\mathbf{x}_1[t, h] = \mathbf{x}[t, h + H], \quad h \in [0, H)
$$

**Clamp 处理（可选）**：

当提供 `clamp_limit > 0` 时：

$$
\mathbf{x}_0'[t, h] = \min(\mathbf{x}_0[t, h], c)
$$

$$
\mathbf{x}_1'[t, h] = \min(\max(\mathbf{x}_1[t, h], -c), c)
$$

其中 $c$ 为 `clamp_limit`。

**SwiGLU 前向公式**：

$$
\text{Swish}(\mathbf{x}_0') = \mathbf{x}_0' \cdot \sigma(\mathbf{x}_0')
$$

$$
\mathbf{y}_{\text{swiglu}} = \text{Swish}(\mathbf{x}_0') \cdot \mathbf{x}_1'
$$

其中 $\sigma(\mathbf{x}) = \frac{1}{1 + e^{-\mathbf{x}}}$ 为 Sigmoid 函数。

**Weight 融合（可选）**：

当提供权重 $\mathbf{w}$ 时：

$$
\mathbf{y}[t, h] = \mathbf{y}_{\text{swiglu}}[t, h] \cdot \mathbf{w}[t]
$$

#### 反向梯度公式（链式法则展开）

**Sigmoid 计算**：

$$
\sigma(\mathbf{x}_0') = \frac{1}{1 + e^{-\mathbf{x}_0'}}
$$

**SiLU 计算**：

$$
\text{SiLU}(\mathbf{x}_0') = \mathbf{x}_0' \cdot \sigma(\mathbf{x}_0')
$$

**(a) SiLU 梯度公式**：

$$
\frac{d\text{SiLU}}{d\mathbf{x}_0'} = \sigma(\mathbf{x}_0') \cdot \left(1 + \mathbf{x}_0' \cdot (1 - \sigma(\mathbf{x}_0'))\right)
$$

**(b) Gate 梯度计算**：

$$
\mathbf{grad}_{x_0}[t, h] = \mathbf{grad}_{y_0}[t, h] \cdot \mathbf{x}_1'[t, h] \cdot \frac{d\text{SiLU}}{d\mathbf{x}_0'}[t, h]
$$

其中：
- 若提供 weight，则 $\mathbf{grad}_{y_0} = \mathbf{grad}_{\text{output}} \cdot \mathbf{w}$
- 若未提供 weight，则 $\mathbf{grad}_{y_0} = \mathbf{grad}_{\text{output}}$

**(c) Up 梯度计算**：

$$
\mathbf{grad}_{x_1}[t, h] = \mathbf{grad}_{y_0}[t, h] \cdot \text{SiLU}(\mathbf{x}_0'[t, h])
$$

**(d) Weight 梯度计算（可选）**：

$$
\mathbf{grad}_{\text{weight}}[t] = \sum_{h=0}^{H-1} \mathbf{grad}_{\text{output}}[t, h] \cdot \mathbf{y}_{\text{origin}}[t, h]
$$

其中 $\mathbf{y}_{\text{origin}}$ 为 SwiGLU 前向传播的原始激活值输出（不含量化），沿最后一维求和。

**(e) Clamp 反向掩码（可选）**：

当 `clamp_limit > 0` 时，应用梯度掩码：

$$
\mathbf{m}_{x_0}[t, h] = \mathbb{I}(\mathbf{x}_0[t, h] < c)
$$

$$
\mathbf{m}_{x_1}[t, h] = \mathbb{I}(-c < \mathbf{x}_1[t, h] < c)
$$

$$
\mathbf{grad}_{x_0}[t, h] = \mathbf{grad}_{x_0}[t, h] \cdot \mathbf{m}_{x_0}[t, h]
$$

$$
\mathbf{grad}_{x_1}[t, h] = \mathbf{grad}_{x_1}[t, h] \cdot \mathbf{m}_{x_1}[t, h]
$$

**(f) 梯度拼接**：

$$
\mathbf{grad}_x[t, h] = \begin{cases}
\mathbf{grad}_{x_0}[t, h] & h \in [0, H) \\
\mathbf{grad}_{x_1}[t, h-H] & h \in [H, 2H)
\end{cases}
$$

**(g) GroupIndex 处理（可选）**：

当提供 `groupIndex` 时，仅前 $\text{trunc} = \sum_{g=0}^{G-1} \text{groupIndex}[g]$ 行有效：

$$
\mathbf{grad}_x[t, :] = \mathbf{grad}_x[t, :] \cdot \mathbb{I}(t < \text{trunc})
$$


### 1.2.2 PyTorch autograd 求导规则

**PyTorch autograd 求导规则**：
- `silu'(x) = σ(x) + x·σ(x)·(1-σ(x))`，在 `x → +∞` 时出现 `(+∞)·0`，需改写为 `σ(x) + silu(x)·(1-σ(x))`
- `min(x, c)` 反向：`I(x < c)`（开区间，`x=c` 处 mask=0）
- `clip(x, -c, c)` 反向：`I(-c < x < c)`（双侧开区间）
- `weight · y` 反向：`grad_weight = Σ(grad_output · y_origin)`（沿 hidden 维 reduce）

### 1.2.3 DeepSeek-V4-Flash 正向代码参考
```python
class Expert(nn.Module):
    def forward(self, x, weights=None):
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))
```

## 1.3 竞品分析【SE】

### 1.3.1 接口实现分析

**PyTorch autograd（朴素方案）**：串联 silu_backward + mul_backward + clamp_backward + sum，多次 GM 往返，无法在单 kernel 内融合 mask 与 silu' 计算。

**本算子（融合方案）**：单 kernel 内完成 clamp mask、sigmoid 重算、silu 反向、TopK 权重梯度（hidden reduce），gradX 与 gradWeight 同步产出。

**重算策略**：从 `x` 重算 `g̃, ũ, s, silu(g̃), silu'(g̃)`，不依赖前向算子的 `y_bf16`。理由：
1. 反向必须用 `g̃` 重算 `σ(·)` 才能得到 `silu'`，sigmoid 是最贵的算子，y_bf16 救不了
2. 用 `silu(g̃) = y_bf16 / (ũ · w)` 反推会在 `ũ → 0` / `w == 0` 时引入除 0
3. 重算只多 1 次 sigmoid + 几次 Mul，比读一份 BF16 `y` 的 GM 流量小

### 1.3.2 性能验证

待补充（需测试 SE 提供性能数据）。

### 1.3.3 优劣势

| 方案 | 优势 | 劣势 |
| --- | --- | --- |
| PyTorch autograd 串联 | 逻辑简单、易维护 | 多次 GM 往返、mask 与 silu' 无法融合、性能差 |
| 本融合算子 | 单 kernel、mask 编译期剪枝、dw hidden reduce 融合 | 算子逻辑复杂、需专用 tiling |

## 1.4 客户需求分析

### 1.4.1 扫网需求

DeepSeek-V4-Flash MoE FFN 反向场景，T 维度为动态 token 数。

### 1.4.2 TOP客户需求

#### DeepSeek-V4-Flash 客户需求

##### 客户痛点
MoE FFN 反向中 Clamp mask 与 SiLU 导数耦合度高，通用算子拼接无法得到等价梯度；权重梯度需沿 hidden 维 reduce，串行实现多次 GM 往返。

##### 模型结构
MoE FFN：gate(w1) → clamp → silu → ×up(w3, clip) → ×weight → w2，反向需回传 ∂L/∂x 和 ∂L/∂weight。

##### 输入输出规格
- 输入：gradOutput `[T, H]`、x `[T, 2H]`、可选 weight/yOrigin/groupIndex
- 输出：gradX `[T, 2H]`、可选 gradWeight `[T, 1]`

##### 运行环境

| 类型 | 描述 |
| --- | --- |
| 芯片信息 | David |
| 调用方式 | ACLNN 单算子 / GE 图模式 / torch图模式 |
| 调用框架 | PyTorch |

##### 性能要求

| 类型 | 描述 |
| --- | --- |
| 计算耗时要求 | 相比 PyTorch autograd 串行实现加速 ≥ 1.5× |
| 利用率要求 | Vector ≥ 65%，HBM 带宽 ≥ 75%（T ≥ 2048, H ≥ 2048） |
| 性能基线 | 与 ClampedSwiglu 前向 1:1 对齐，反向单核耗时 ≤ 1.2 × 前向 |
| 内存要求 | 单核 UB ≤ 248 KB |

##### 交付方式

| 类型 | 描述 |
| --- | --- |
| 期望交付时间 | 2026.6.30 |
| 交付内容 | 算子包（含二进制） |
| 维护方式 | 直接使用 |

## 1.5 需求分析总结【SE】

### 1.5.1 运行环境

Ascend 950PR / Ascend 950DT（DAV_3510 / arch35）

### 1.5.2 调用方式

| 调用方式 | 是否支持 |
| --- | --- |
| ACLNN 调用 | Y |
| GE IR 构图 | Y |
| torch_npu 单算子 | Y |
| torch.compile 入图 | Y |
| torch.air 入图 | Y |
| GE 图模式-静态 shape | Y |
| GE 图模式-动态 shape | Y |

### 1.5.3 交付方式

**交付方式**：算子包（含二进制）

### 1.5.4 交付件

| 序号|交付件 | 是否需要|涉及变动 |备注|
| -------| ------------ | -------- |---|---|
|01|OpDef定义（信息库）|是|是|必选，手写|
|02|算子kernel实现|是|是|必选，手写|
|03|算子tiling函数|是|是|必选，手写|
|04|ACLNN直调|是|是|必选，有条件自动生成|
|05|Torch API适配 - 单算子|是|是|必选，手写|
|06|算子二进制配置|是|是|必选，有条件自动生成|
|07|自定义二进制查找key|否|否|必选，有条件自动生成|
|08|二进制知识库查找/解析|否|否|可选，手写|
|09|算子原型|是|是|必选，有条件自动生成|
|10|算子infershape|是|是|必选，有条件自动生成|
|11|算子inferdatatype|是|是|必选，有条件自动生成|
|12|TensorFlow插件|否|否|可选，手写|
|13|Onnx插件|否|否|可选，手写|
|14|Torch插件 - 图|是|是|必选，手写|
|15|算子infer axis type|否|否|可选，手写|
|16|算子infer format|否|否|可选，手写|
|17|ACLNN FALLBACK|否|否|可选，有条件自动生成|
|18|op_select_format|否|否|可选，手写|
|19|check_support|否|否|可选，手写|
|20|get_op_specific_info|否|否|可选，手写|
|21|Caffe插件|否|否|可选，手写|
|22|TF Scope融合PASS插件|否|否|可选，手写|
|23|图融合pass|否|否|可选，手写|
|24|ACLNN API头文件发布配置|是|是|必选，手写|

### 1.5.5 平台能力评估

当前平台能力已经支持

### 1.5.6 ACLNN API接口定义

#### 1.5.6.1 AtenIR参考

```yaml
- func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

#### 1.5.6.2 API接口定义

##### 功能介绍

ClampedSwigluGrad 算子实现 SwiGLU 激活函数反向传播计算。用于计算输入梯度 `grad_x` 和权重梯度 `grad_weight`。

##### 接口参数描述

```cpp
aclnnStatus aclnnClampedSwigluGradGetWorkspaceSize(
    const aclTensor *gradOutput,
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *yOrigin,
    const aclTensor *groupIndex,
    float            clampLimit,
    const aclTensor *gradX,
    const aclTensor *gradWeight,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);

aclnnStatus aclnnClampedSwigluGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

| 参数名 | 输入/输出 | 描述 | 数据类型 | 维度 |
| --- | --- | --- | --- | --- |
| gradOutput | 输入 | 上游梯度 | BFLOAT16/FLOAT16/FLOAT | [T,H]或[B,S,H] |
| x | 输入 | 前向输入 | BFLOAT16/FLOAT16/FLOAT | [T,2H]或[B,S,2H] |
| weight | 输入(可选) | MoE权重 | FLOAT | [T,1]或[B,S,1] |
| yOrigin | 输入(可选) | 前向激活输出 | BFLOAT16/FLOAT16/FLOAT | [T,H]或[B,S,H] |
| groupIndex | 输入(可选) | 分组索引 | INT64 | [G] |
| clampLimit | 输入 | 截断阈值 | FLOAT | ≥0.0 |
| gradX | 输出 | 输入梯度 | BFLOAT16/FLOAT16/FLOAT | [T,2H]或[B,S,2H] |
| gradWeight | 输出(可选) | 权重梯度 | FLOAT | [T,1]或[B,S,1] |

#### 1.5.6.3 接口约束

1. gradOutput、x、yOrigin、gradX 数据类型必须一致（FLOAT/FLOAT16/BFLOAT16）
2. weight、gradWeight 必须为 FLOAT 类型
3. groupIndex 必须为 INT64 类型
4. x最后一维必须为偶数（2H），gradOutput最后一维为 H
5. H 为正整数
6. weight 提供时，必须同时提供 yOrigin 才能计算 gradWeight
7. clampLimit ≥ 0.0，clampLimit=0 表示不启用 Clamp 反向传播掩码
8. 确定性说明：groupIndex 提供时前 trunc 行确定性，后 T-trunc 行不保证；未提供 groupIndex 时所有行确定性

#### 1.5.6.4 芯片支持

| 产品 | 是否支持 |
| --- | --- |
| Ascend 950PR/Ascend 950DT | √ |
| Ascend 910_96 | × |
| Atlas A3 训练/推理系列 | × |
| Atlas A2 训练/推理系列 | × |

#### 1.5.6.5 框架兼容性

PyTorch + torch_npu（ACLNN 单算子调用）

### 1.5.7 Torch NPU API 与 AtenIR定义

```python
torch_npu.npu_clamped_swiglu_grad(grad_output, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=0.0) -> (Tensor, Tensor?)
```

### 1.5.8 图模式IR

**GE IR 算子原型**：

```cpp
REG_OP(ClampedSwigluGrad)
    .INPUT(grad_output, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(y_origin, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OUTPUT(grad_x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_OUTPUT(grad_weight, TensorType({DT_FLOAT}))
    .ATTR(clamp_limit, Float, 0)
    .OP_END_FACTORY_REG(ClampedSwigluGrad)
```

### 1.5.9 需求列表

#### 功能影响列表

| 功能名称 | 功能描述 | 影响类型 | 影响描述 |
| --- | --- | --- | --- |
| 模型算子库-支持Ascend NN库 | 昇腾NN库 | 新增 | 新增算子 |
| 开发接口-CANN单算子接口 | ACLNN接口 | 新增 | 新增算子 |

#### SR需求列表

| 需求编号 | 需求描述 |
| --- | --- |
| SR_001 | 支持ClampedSwigluGrad算子 |

# 2. 方案设计【SE&MDE】


## 2.0 反向计算分解设计【SE&MDE】

### 2.0.1 反向分解（B0–B9）

反向梯度计算分解为以下步骤，每步对应一个计算操作：

| 编号 | 操作 | 表达式 | 备注 |
| ---- | ---- | ------ | ---- |
| B0 | group_index mask | m_r = I(r < trunc), trunc = Σ groupIndex[g] for g=0..G-1 | 可选，缺省 m_r≡1 |
| B1 | gate clamp mask | m_{x0} = I(g < c) | 开区间，g=c 时 m_{x0}=0；可选，缺省 m_{x0}≡1 |
| B2 | up clip mask | m_{x1} = I(-c < u < c) | 双侧开区间，u=±c 时 m_{x1}=0；可选，缺省 m_{x1}≡1 |
| B3 | clamp/clip 值变换 | g̃ = min(c, g), ũ = clip(u, -c, c) | in-place overwrite；可选，缺省 g̃=g, ũ=u |
| B4 | sigmoid 重算 | s = σ(g̃) = 1/(1+e^{−g̃}) | 从 g̃ 重算 sigmoid |
| B5 | silu 重算 | f = silu(g̃) = g̃ · s | 从 g̃, s 重算 silu |
| B6 | silu 导数 | silu'(g̃) = s + f − f · s | 反向专用，数值改写避免 ∞·0 |
| B7 | dg 计算 | dg = grad_output · silu'(g̃) · ũ · w_t · m_{x0} · m_r | 逐次乘入，w_t=1 时跳过权重项 |
| B8 | du 计算 | du = grad_output · f · w_t · m_{x1} · m_r | 逐次乘入，w_t=1 时跳过权重项 |
| B9 | grad_weight 累加 | dw_accum = grad_output · y_origin (per element), grad_weight = Σ(dw_accum) along H | 可选，仅 HTK=1 时计算；y_origin 缺省时用 f·ũ 重算 |

**梯度流分析**：
- **dg 通道**：grad_output → silu'(g̃) → ũ → weight → gate_mask → group_mask → dg
- **du 通道**：grad_output → f → weight → up_mask → group_mask → du
- **dw 通道**：grad_output → y_origin → ReduceSum → dw（沿 H 维累加）

### 2.0.2 技术细节补充

#### SiLU 导数数值改写

直接计算 `silu'(g̃) = s · (1 + g̃ · (1−s))` 在 `g̃ → +∞` 时会出现 `∞·0`。改写为：

```
silu'(g̃) = s + f − f · s,    f = silu(g̃) = g̃ · s
```

`f` 已在 du、dw 中算出，可零成本复用；该式只含 s, f 的有界乘加，FP32 下无溢出风险。

#### 指示函数（开区间约定）

- **m_{x0} = I(x0 < c)** — gate mask，开区间约定（x0 = c 时 m_{x0} = 0），与远程 aclnn 文档对齐
- **m_{x1} = I(-c < x1 < c)** — up mask，开区间约定（x1 = ±c 时 m_{x1} = 0），严格双边不等式
- **m_r = I(r < trunc)** — groupIndex mask，trunc = Σ groupIndex[g] for g=0..G-1

**实现原则（技术特殊性）**：

1. **silu' 数值改写（避免溢出）**：直接计算 `silu'(g̃) = s·(1+g̃·(1-s))` 在 g̃→+∞ 时出现 `(+∞)·0`。改写为 `s + f - f·s`，f 已在 du/dw 中算出可零成本复用，只含 s, f 的有界乘加，FP32 下无溢出风险。

2. **编译期剪枝（非运行时分支）**：通过模板参数 HC/HTK/HYO/HAT 实现 6 维 96 组合编译期分发，`if constexpr(HAS_CLAMP)` 完全消除无效代码路径。HAS_CLAMP=0 时整个 mask 子图不存在，无任何 CompareScalar 调用。

3. **yOrigin vs 重算 f·ũ（精度选择）**：HAS_Y_ORIGIN=1 直接读前向保存的 yOrigin（避免 Cast 误差累积），HAS_Y_ORIGIN=0 寄存器重算 f·ũ（FP32 精度最优）。dw 不乘 mask，因为 weight乘法与 clamp/clip无关。

4. **FP32 mask 比较精度（防止边界抖动）**：所有 mask 必须在 FP32 下计算，即使输入是 BF16。BF16 比较会导致 c 边界附近 ±1 精度抖动，开区间约定（x=c 时 mask=0）依赖 FP32 精度保证确定性。

5. **寄存器三阶段复用（节省UB）**：vG 从 LoadAlign(g) 开始，经 ClampClip(g→g̃)，到 Silu(g̃→f) 三阶段复用同一 RegTensor，直到 B7 Dg/B8 Du/DwAccum 完成才释放。vS/vSP/vFS 精心设计生命周期，s 被 B5/B6 消费，sp 被 B7 消费，fs 仅在 B6 内部临时。

## 2.1 API实现设计【SE】
## 2.2 图模式实现设计

```cpp
REG_OP(ClampedSwigluGrad)
    .INPUT(grad_output, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(y_origin, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OUTPUT(grad_x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_OUTPUT(grad_weight, TensorType({DT_FLOAT}))
    .ATTR(clamp_limit, Float, 0)
    .OP_END_FACTORY_REG(ClampedSwigluGrad)
```

### 2.2.1 插件设计

支持torch相关插件，暂不提供 ONNX/TensorFlow 插件。

### 2.2.2 融合规则设计

无融合规则。

### 2.2.3 切分规则设计

ND格式，多核切 BS 轴（row 维），H 维编译期已知。

### 2.2.4 信息库设计

```cpp
class ClampedSwigluGrad : public OpDef {
public:
    explicit ClampedSwigluGrad(const char* name) : OpDef(name)
    {
        // ── Required inputs ──────────────────────────────────────────────────
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // ── Optional inputs ──────────────────────────────────────────────────
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("y_origin")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("group_index")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // ── Required output ──────────────────────────────────────────────────
        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // ── Optional output ──────────────────────────────────────────────────
        this->Output("grad_weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // ── Attribute ────────────────────────────────────────────────────────
        this->Attr("clamp_limit").AttrType(OPTIONAL).Float(0);
    }
};
```


## 2.3 Torch NPU API 与 AtenIR设计

```yaml
- func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
    op_api: all_version
    exposed: all_version
```

## 2.4 Kernel实现设计【SE&MDE】

> 两条 Kernel 模板共存于 `clamped_swiglu_grad.cpp` 入口，通过 `ASCENDC_TPL_SEL_PARAM` 5 维 48 组合编译期分发，`if constexpr (SCH_MODE)` 模板参数选择路径。不再使用 `TILING_KEY_IS` 宏。


### 2.4.1 总体规格设计【SE】

| 模板 | 描述 | 准入条件 |
|---------|---------|---------|
| ClampedSwigluGradBase (模板1) | RegBase SIMD路径，使用 MicroAPI RegTensor + `__VEC_SCOPE__`，VL批量吞吐，UpdateMask支持任意H，文件：`arch35/clamped_swiglu_grad.hpp` | totalRows ≥ coreNumAll/2 且 H ≥ VL/2 (=32)，schMode=0 |
| ClampedSwigluGradSimt (模板2) | SIMT VF路径，per-thread 标量计算，GM直读写，无UB约束，天然处理非对齐H，文件：`arch35/clamped_swiglu_grad_simt.h` | totalRows < coreNumAll/2 或 H < VL/2 (=32)，schMode=1 |

---

**模板参数**：

| 选择维度 | 参数 | 值域 | 说明 |
| --- | --- | --- | --- |
| schMode | uint64_t | 0, 1 | 0=RegBase SIMD, 1=SIMT VF；编译期分发路径 |
| hasClamp | uint64_t | 0, 1 | 编译期剪枝 clamp/clip mask 子图 |
| isWeight | uint64_t | 0, 1 | 编译期剪枝 w_t broadcast + gradWeight |
| isGroupIndex | uint64_t | 0, 1 | 编译期剪枝 m_r mask + trunc |
| dType | typename | BF16/FP16/FP32 | 从 input[0] dtype 推导 |

**共享 TilingData**：两条路径共用简化后的 `ClampedSwigluGradTilingData` struct（10 字段）。路径选择由编译期模板参数 `schMode` 控制，无需运行时 `isSimt` 字段。

```cpp
struct ClampedSwigluGradTilingData {
    int64_t coreNumAll;      // total AIV core count
    int64_t totalRows;       // T (effective rows)
    int64_t H;               // H (gradOutput last dimension, kernel derives 2H = H*2)
    int64_t blkH;            // rows per UB tile (RegBase); 1 if splitHidden
    int64_t splitHidden;     // 1 if H too large for single-row UB, need chunk processing
    float   clampLimit;      // c — clamp scalar value
    int64_t blockFactor;     // rows per core, ceilDiv(T, coreNum) aligned to blkH
    int64_t groupIndexG;     // G — number of groups in group_index tensor
    int64_t ubChunkH;        // H elements per UB chunk (splitHidden); = HA if !splitHidden
    int64_t numChunksPerRow; // chunks per row (splitHidden); 1 if !splitHidden
};
```
#### dg 计算流程图（链式法则路径）

dg穿过前向步骤 `F0 → F1 → F3 → F4 → F5 → F6`：

```
┌──────────────────────────────────────────────────────┐
│                  输入 (GM)                          │
│  gradOutput[T,H]  x[T,2H]  weight[T,1]  groupIndex[G] │
│       (dy)       (g,u)      (w_t)        (GI)       │
└───────────────┬──────────────────────────────────────┘│
                │
┌───────────────▼──────────────────────────────────────┐
│  B0: RowMask        m_r = I(r < trunc)             │
│      trunc = Σ groupIndex[0..G-1]                  │
│      [if IS_GROUP_INDEX=0: m_r ≡ 1]               │
└───────────────┬──────────────────────────────────────┘
                │ m_r (row mask)
┌───────────────▼──────────────────────────────────────┐
│  B1: ClampMask      m_g = I(g < c)                 │
│      [open interval: g=c → m_g=0]                  │
│      [if HAS_CLAMP=0: m_g ≡ 1]                    │
└───────────────┬──────────────────────────────────────┘
                │ m_g
┌───────────────▼──────────────────────────────────────┐
│  B3: ClampClip   g̃ = min(c, g)               │
│                  ũ = clip(u, -c, c)            │
│      [in-place overwrite g→g̃, u→ũ]           │
│      [if HAS_CLAMP=0: g̃=g, ũ=u]             │
└───────────────┬──────────────────────────────────────┘
                 │ g̃, ũ
┌───────────────▼──────────────────────────────────────┐
│  B4: Sigmoid        s = 1 / (1 + exp(-g̃))         │
└───────────────┬──────────────────────────────────────┘
                │ s
┌───────────────▼──────────────────────────────────────┐
│  B5: Silu           f = g̃ · s                       │
└───────────────┬──────────────────────────────────────┘
                │ f
┌───────────────▼──────────────────────────────────────┐
│  B6: SiluPrime       sp = s + f − f·s                │
│      [数值改写: 避免 ∞·0]                           │
└───────────────┬──────────────────────────────────────┘
                │ sp
┌───────────────▼──────────────────────────────────────┐
│  B7: Dg             dg = dy·sp·ũ·w_t·m_g·m_r         │
│      (逐次乘入各因子)                                │
└───────────────┬──────────────────────────────────────┘
                │ dg
┌───────────────▼──────────────────────────────────────┐
│  输出 (GM): gradX[T,2H] dg∈[0:H]                  │
└──────────────────────────────────────────────────────┘

公式：dg = grad_output · silu'(g̃) · ũ · w_t · m_{x0} · m_r
```

**dg依赖链**：
- m_r: groupIndex mask (B0)
- m_g: gate clamp mask (B1)
- g̃: clamp后的gate值 (B3)
- s: sigmoid(g̃) (B4)
- f: silu(g̃) (B5)
- sp: silu'(g̃) (B6, 反向专用)
- ũ: clip后的up值 (B3)
- w_t: weight broadcast (F6)

---

#### du 计算流程图（链式法则路径）

du穿过前向步骤 `F0 → F2 → F5 → F6`：

```
┌──────────────────────────────────────────────────────┐
│                  输入 (GM)                          │
│  gradOutput[T,H]  x[T,2H]  weight[T,1]  groupIndex[G] │
│       (dy)       (g,u)      (w_t)        (GI)       │
└───────────────┬──────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────┐
│  B0: RowMask        m_r = I(r < trunc)             │
│      trunc = Σ groupIndex[0..G-1]                  │
│      [if IS_GROUP_INDEX=0: m_r ≡ 1]               │
└───────────────┬──────────────────────────────────────┘
                │ m_r (row mask)
┌───────────────▼──────────────────────────────────────┐
│  B2: ClipMask       m_u = I(-c < u < c)            │
│      [open interval: u=±c → m_u=0]                 │
│      [if HAS_CLAMP=0: m_u ≡ 1]                    │
└───────────────┬──────────────────────────────────────┘
                │ m_u
┌───────────────▼──────────────────────────────────────┐
│  B3: ClampClip   ũ = clip(u, -c, c)           │
│      [in-place overwrite u→ũ]                  │
│      [if HAS_CLAMP=0: ũ=u]                    │
└───────────────┬──────────────────────────────────────┘
                │ ũ
┌───────────────▼──────────────────────────────────────┐
│  B4: Sigmoid        s = 1 / (1 + exp(-g̃))         │
│      (g̃ 从 B3得到)                             │
└───────────────┬──────────────────────────────────────┘
                │ s
┌───────────────▼──────────────────────────────────────┐
│  B5: Silu           f = g̃ · s                       │
└───────────────┬──────────────────────────────────────┘
                │ f
┌───────────────▼──────────────────────────────────────┐
│  B8: Du             du = dy·f·w_t·m_u·m_r           │
│      (逐次乘入各因子)                                │
└───────────────┬──────────────────────────────────────┘
                │ du
┌───────────────▼──────────────────────────────────────┐
│  输出 (GM): gradX[T,2H] du∈[H:2H]                 │
└──────────────────────────────────────────────────────┘

公式：du = grad_output · f · w_t · m_{x1} · m_r
```

**du依赖链**：
- m_r: groupIndex mask (B0)
- m_u: up clip mask (B2)
- ũ: clip后的up值 (B3)
- s: sigmoid(g̃) (B4)
- f: silu(g̃) (B5)

**关键**：du不依赖 B6 (SiluPrime)，因为 du 只需要 f=silu(g̃)，不需要导数。

---

#### dw 计算流程图（gradWeight累加路径）

dw仅穿过前向步骤 `F6`（乘weight），沿hidden维reduce：

```
┌──────────────────────────────────────────────────────┐
│                  输入 (GM)                          │
│  gradOutput[T,H]  yOrigin[T,H]  weight[T,1]         │
│       (dy)       (可选)       (w_t)                │
└───────────────┬──────────────────────────────────────┘
                │
                ├───────────────┬──────────────────────┐
                │               │                      │
┌───────────────▼───────┐┌───────────────▼──────────┐ │
│  HAS_Y_ORIGIN=1       ││  HAS_Y_ORIGIN=0        │ │
│  B9: GradDw           ││  B9: GradDw           │ │
│  per-element:         ││  per-element:         │ │
│  dw_accum += dy·yOrigin ││  dw_accum += dy·f·ũ │ │
│  (从GM读yOrigin)      ││  (从寄存器重算f·ũ)   │ │
└───────────────┬───────┘└───────────────┬──────────┘ │
                │dw_accum                │dw_accum     │
                └───────────────┬────────┴─────────────┘
                                │
┌───────────────▼──────────────────────────────────────┐
│  行尾 ReduceSum(dw_accum)                           │
│  → gradWeight[r] = Σ(dw)                            │
│  [if HTK=1, 否则剪枝不计算]                        │
└───────────────┬──────────────────────────────────────┘
                │ gradWeight[T,1] (FP32)
┌───────────────▼──────────────────────────────────────┐
│  输出 (GM): gradWeight[T,1]                        │
└──────────────────────────────────────────────────────┘

公式：grad_weight = Σ(grad_output · y_origin)  along hidden dimension
```

**dw依赖链（HAS_Y_ORIGIN=1）**：
- dy: gradOutput (B8输入)
- yOrigin: 前向输出y (B8输入，从GM读)

**dw依赖链（HAS_Y_ORIGIN=0）**：
- dy: gradOutput (B8输入)
- f: silu(g̃) (B4产出)
- ũ: clip(u) (B3产出)

**关键差异**：
- **HAS_Y_ORIGIN=1**：从GM读yOrigin（BF16有精度损失，FP32无损）
- **HAS_Y_ORIGIN=0**：从寄存器重算f·ũ（FP32精度最优）

**dw无mask约束**：
- gradWeight不乘 m_g/m_u/m_r mask
- 原因：F6（乘weight）与clamp/clip无关

---

#### B0-B4 共享预处理步骤

dg/du/dw共享以下预处理步骤：

| 步骤 | 产出 | dg使用 | du使用 | dw使用 |
|------|------|--------|--------|--------|
| B0: RowMask | m_r | ✓ | ✓ | ✗ |
| B1: ClampMask | m_g | ✓ | ✗ | ✗ |
| B2: ClipMask | m_u | ✗ | ✓ | ✗ |
| B3: ClampClip | g̃, ũ | ✓(g̃) | ✓(ũ) | ✓(ũ, HYO=0) |
| B4: Sigmoid | s | ✓ | ✓ | ✗ |
| B5: Silu | f | ✓ | ✓ | ✓(HYO=0) |

**流程图合并点**：
- B0-B4步骤只执行一次，产物供dg/du/dw复用
- B5 (SiluPrime) 仅dg使用
- B6 (Dg) 和 B7 (Du) 并行执行
- B9 (GradDw) 与B6/B7/B8并行（在B5后分支）

---
### 2.4.2 模板1 — ClampedSwigluGradBase（RegBase SIMD）设计【SE(主)&MDE】


#### 2.4.2.1 计算流程图

### ProcessRowVf 核心计算（dg/du 统一逻辑）

**适用范围**：SIMD 路径下，Normal 和 Chunk 模式共用同一 ProcessRowVf 逻辑

**统一流程图**：

```
┌──────────────────────────────────────────────────────────┐
│  ProcessRowVf (per-row/chunk, __simd_vf__)               │
│  repeatTimes = CeilDiv(calCount, VL_FP32)                │
│  ┌────────────────────────────────────────────────────┐  │
│  │  for i = 0..repeatTimes-1:                         │  │
│  │    offset = i * VL_FP32                            │  │
│  │    mask = UpdateMask(calCount - offset)  // 尾部   │  │
│  │                                                    │  │
│  │    LoadAlign(vDy, dyAddr+offset)                   │  │
│  │    LoadAlign(vG,  gAddr+offset)                    │  │
│  │    LoadAlign(vU,  uAddr+offset)                    │  │
│  │                                                    │  │
│  │    [B1-B6] Clamp/Sigmoid/SiluPrime 计算            │  │
│  │    [B7] Dg = dy·silu'·ũ·w·m_g·m_r                 │  │
│  │    [B8] Du = dy·f·w·m_u·m_r                       │  │
│  │                                                    │  │
│  │    StoreAlign(dgAddr+offset, vDg, mask)            │  │
│  │    StoreAlign(duAddr+offset, vDu, mask)            │  │
│  └────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────┘
```

**关键机制**：
- **repeatTimes**：`CeilDiv(calCount, VL)` 自动适配任意元素数
  - Normal模式：calCount=H（整行）
  - Chunk模式：calCount=chunkCount（chunk 元素数）
- **UpdateMask**：自动处理尾部非 VL 对齐元素
- **VL 切分在行/chunk 内部**，不影响行间并行

---

### dw 计算分支

#### Normal 模式（splitHidden=0）

**触发条件**：单行可放入 UB

**流程图**：

```
┌──────────────────────────────────────────────────────────┐
│  ProcessRowVf (per-row, Normal模式)                       │
│  repeatTimes = CeilDiv(H, VL_FP32)                        │
│  vDwAccum 初始化为全0向量                                  │
│  ┌────────────────────────────────────────────────────┐  │
│  │  for i = 0..repeatTimes-1:                         │  │
│  │    ... [B1-B8] dg/du 计算（见上方统一逻辑）...      │  │
│  │    [if HTK] Add(vDwAccum, vDwAccum, vTmp)          │  │
│  └────────────────────────────────────────────────────┘  │
│  [if HTK] ReduceSum(vDwAccum) → dwOut                   │
│           DataCopy<DIST_FIRST_ELEMENT_B32> → dwOutAddr   │
└──────────────────────────────────────────────────────────┘
```

**两阶段累加**：
1. **向量级累加**（repeatTimes 循环内）：
   - `vDwAccum` 是 RegTensor<float>（VL=64 个元素向量），循环外初始化为全0
   - 每 VL：`Add(vDwAccum, vDwAccum, vTmp, mask)` → 向量加法
   - **跨 repeatTimes 累加**：vDwAccum 生命周期跨整个循环

2. **scalar 级累加**（行尾）：
   - `ReduceSum(vDwResult, vDwAccum, pregAll)` → Σ(dw[0..63]) = dwTotal（1 个 scalar）
   - `DataCopy<DIST_FIRST_ELEMENT_B32>(dwOutAddr, vDwResult)` → 写回 UB
---

#### Chunk 模式（splitHidden=1）

**触发条件**：`totalPerRowNormal > ubUsable`（单行无法放入 UB）

**判断逻辑**：
```cpp
if (totalPerRowNormal > ubUsable) {
    splitHidden = 1;  // 启用 chunk 模式
    ubChunkH = FloorAlign((ubUsable - chunkFixedOverhead) / bytesPerChunkElement, FP32_ALIGN);
    numChunksPerRow = CeilDiv(H, ubChunkH);
    blkH = 1;  // 每次处理 1 行（逐行 chunk 循环）
}
```

**处理策略**：splitHidden=1，逐行 chunk 切分（每次处理 ubChunkH 元素）

**简化流程图**：

```
┌──────────────────────────────────────────────────────────────┐
│  Process (per-row loop, splitHidden=1)                       │
│  for r = blockIdx..totalRows step coreNum:                  │
│    ┌──────────────────────────────────────────────────────┐  │
│    │  CopyIn weight [if HTK] → weightQ                    │  │
│    │  初始化 dwAccumBuf_[0] = 0.0                         │  │
│    │                                                      │  │
│    │  for chunk = 0..numChunksPerRow-1:                   │  │
│    │    chunkOff = chunk * ubChunkH                       │  │
│    │    chunkCount = (last) ? (H - chunkOff) : ubChunkH   │  │
│    │                                                      │  │
│    │    CopyInChunk → dyQ/xQ/yOriginQ                     │  │
│    │    CastAndSplit (BF16→FP32)                          │  │
│    │    ProcessRowVf (chunkCount)                         │  │
│    │      repeatTimes 循环 → vDwAccum 向量累加            │  │
│    │      ReduceSum → scalar partial sum                  │  │
│    │      LoadAlign(dwAccumBuf_[0]) → 读入旧值            │  │
│    │      Add → 累加到 dwAccumBuf_[0]                     │  │
│    │    CastOutChunk + CopyOutChunk → GM                 │  │
│    │  end for (chunk)                                    │  │
│    │                                                      │  │
│    │  GetValue(dwAccumBuf_[0]) → gradWeightGm[r]         │  │
│    └──────────────────────────────────────────────────────┘  │
│  end for (row)                                            │
└──────────────────────────────────────────────────────────────┘
```

**关键点**：
- **UB 切分在行间**，splitHidden=1 时 blkH=1（逐行处理）
- chunk 循环内仍有 VL 切分（ProcessRowVf 内 repeatTimes）
- **ReduceSum 直接累加**：每个 chunk ReduceSum → LoadAlign(dwAccumBuf_[0]) → Add → StoreAlign(dwAccumBuf_[0])
- **存储优化**：仅需 1 个 scalar（dwAccumBuf_[0]），省去 numChunksPerRow-1 个存储
- **行尾简化**：GetValue(dwAccumBuf_[0]) → gradWeightGm[r]（无需 Scalar 循环累加）

---

**ReduceSum 两阶段累加机制**：

1. **向量级累加**（ProcessRowVf repeatTimes 内，Vector 单元）：
   - vDwAccum 向量累加（calCount=chunkCount）

2. **scalar 级累加**（ProcessRowVf 行尾，Vector 单元）：
   ```cpp
   ReduceSum(vDwResult, vDwAccum);                // 向量 → scalar
   LoadAlign(vOldValue, dwAccumBuf_[0]);          // 读入旧值（跨 chunk 累加）
   Add(vDwResult, vDwResult, vOldValue);          // 累加
   StoreAlign(dwAccumBuf_[0], vDwResult);         // 写回 dwAccumBuf_[0]

#### Hidden 切分模式（T切核 + H切块）

**触发条件**：`T < coreNumAll` 且单行 UB 无法容纳

**判断逻辑**：
```cpp
bool needSplitHidden = (totalPerRowNormal > ubUsable);  // H过大，单行UB装不下
bool needDistributeT = (totalRows < coreNumAll);         // T小，无法填满所有核

if (needSplitHidden && needDistributeT && HAS_WEIGHT) {
    enableHiddenSplit = true;  // 启用 Hidden 切分模式
    rowsPerCore = 1;           // 每核处理 1 行（T切核）
}
```

**典型场景**：
- T = 8, H = 10000, coreNumAll = 32
- 单行 UB 需求：10000 × 2 × 4B = 80KB（超 UB 限制）
- T = 8 < coreNumAll = 32（8 个核各处理 1 行，24 个核空闲）

---

**Tiling 策略（两层切分）**：

**1. 核间切分（T切核）**：
- `rowsPerCore = 1`（每核仅处理 1 行）
- `coreNumActive = T`（实际活跃核数）
- `coreNumIdle = coreNumAll - T`（空闲核数）
- 核利用率低（无法利用多核并行优势）

**2. 核内切分（H切块）**：
- 与 Chunk 模式相同（逐行 chunk 循环）
- `ubChunkH = FloorAlign((ubUsable - chunkFixedOverhead) / bytesPerChunkElement, FP32_ALIGN)`
- `numChunksPerRow = CeilDiv(H, ubChunkH)`
- 每个 chunk 调用 ProcessRowVf（dg/du 计算统一逻辑）

**与 Chunk 模式的本质区别**：
- Chunk 模式：`T ≥ coreNumAll`，每核处理多行（blkH ≥ 1）
- Hidden 切分模式：`T < coreNumAll`，每核仅处理 1 行（rowsPerCore = 1），部分核空闲

---

**ReduceSum 两阶段机制**：

**问题**：gradWeight 需要沿 hidden 维 ReduceSum，但 T 被切分到不同核，每个核只拥有部分行的 dw 部分和。

**解决方案**：两阶段 ReduceSum + workspace 中转

**阶段1：核内 ReduceSum（寄存器 → workspace）**：
```cpp
// 每核完成 chunk 循环后（与 Chunk 模式相同）
ReduceSum(vDwResult, vDwAccum);                // 向量 → scalar
LoadAlign(vOldValue, dwAccumBuf_[0]);          // 读入旧值（跨 chunk 累加）
Add(vDwResult, vDwResult, vOldValue);          // 累加
StoreAlign(dwAccumBuf_[0], vDwResult);         // 写回 dwAccumBuf_[0]

// 写入 workspace（核间共享 GM）
SetValue(workspaceGm_[coreId], dwAccumBuf_[0].GetValue(0));  // 每核写 1 个 scalar
```

**阶段2：核间 ReduceSum（workspace → gradWeight GM）**：
```cpp
// 仅 Core 0 执行（主核归约）
if (coreId == 0) {
    float gradWeightTotal = 0.0f;
    for (int64_t c = 0; c < T; c++) {
        gradWeightTotal += workspaceGm_[c].GetValue(0);  // 读入各核部分和
    }
    SetValue(gradWeightGm_[0], gradWeightTotal);  // 写入 gradWeight[T,1]
}
```

**workspace 结构**：
- 类型：GM（核间共享）
- 大小：`T × FP32_BYTES`（每核写 1 个 scalar）
- 布局：`workspace[0:T-1]`，每核写 1 个 scalar
- 使用时机：仅在 `enableHiddenSplit = true` 时分配

---

**简化流程图**：

```
┌──────────────────────────────────────────────────────────────┐
│  Process (T切核 + H切块, enableHiddenSplit=1)                │
│  分配 workspaceGm_[T]（每核 1 个 scalar）                    │
│                                                              │
│  核间切分：Core 0..T-1 各处理 1 行                           │
│  Core T..coreNumAll-1 空闲                                   │
│                                                              │
│  for r = blockIdx (仅活跃核，blockIdx < T):                  │
│    ┌──────────────────────────────────────────────────────┐  │
│    │  CopyIn weight [if HTK] → weightQ                   │  │
│    │  初始化 dwAccumBuf_[0] = 0.0                        │  │
│    │                                                    │  │
│    │  for chunk = 0..numChunksPerRow-1:                 │  │
│    │    chunkOff = chunk * ubChunkH                      │  │
│    │    chunkCount = (last) ? (H - chunkOff) : ubChunkH  │  │
│    │                                                    │  │
│    │    CopyInChunk → dyQ/xQ/yOriginQ                    │  │
│    │    CastAndSplit (BF16→FP32)                         │  │
│    │    ProcessRowVf (chunkCount)                        │  │
│    │      repeatTimes → vDwAccum 向量累加                │  │
│    │      ReduceSum → LoadAlign(dwAccumBuf_[0]) → Add    │  │
│    │    CastOutChunk + CopyOutChunk → GM                 │  │
│    │  end for (chunk)                                   │  │
│    │                                                    │  │
│    │  SetValue(workspaceGm_[r], dwAccumBuf_[0].GetValue(0)) │
│    └──────────────────────────────────────────────────────┘  │
│  end for (row，仅活跃核)                                    │
│                                                              │
│  主核归约（Core 0）：                                        │
│    gradWeightTotal = Σ workspaceGm_[0..T-1]                 │
│    SetValue(gradWeightGm_[0], gradWeightTotal)               │
└──────────────────────────────────────────────────────────────┘
```

---

**存储结构**：
- `dwAccumBuf_`：VECCALC TBuf，1 个 FP32 scalar（与 Chunk 模式相同）
- `workspaceGm_`：GM，`T × FP32_BYTES`（新增，仅在 Hidden 切分模式分配）

**性能影响**：
- **GM 流量增加**：CopyIn/Out × T × numChunksPerRow + workspace × T
- **核利用率低**：部分核空闲（coreNumIdle = coreNumAll - T）
#### 2.4.2.2 Buffer分配

**Normal模式（splitHidden=0, RegBase 路径）**：

**BF16/FP16 dtype**（2~3 VECCALC TBuf, address-reuse）：

| Queue/Buf | Size (bytes) | 用途 |
| --- | --- | --- |
| dyQ | blkHA × HA × dt | gradOutput 输入 |
| xQ | blkHA × dim2HA × dt | x 输入(g+u) |
| dxOutQ | blkHA × dim2HA × dt | gradX 输出 |
| dyDgBuf | blkHA × HA × 4 | dy FP32 → dg FP32（地址复用） |
| xDxOutBuf | blkHA × dim2HA × 4 | x FP32(g+u) → dx FP32(dg+du)（地址复用） |
| yoBuf | blkHA × HA × 4 | yOrigin FP32（纯输入） [if HTK+HYO, 非FP32] |
| yOriginQ | blkHA × HA × dt | yOrigin 输入 [if HTK+HYO] |
| weightQ | blkHA × 4 | weight per row [if HTK=1] |
| dwOutQ | blkHA × 4 | gradWeight scalar [if HTK=1] |

**FP32 dtype**（0 VECCALC TBuf, Queue直接读写）：

| Queue/Buf | Size (bytes) | 用途 |
| --- | --- | --- |
| dyQ | blkHA × HA × 4 | dy FP32 输入/计算 |
| xQ | blkHA × dim2HA × 4 | x FP32(g+u) 输入/计算 |
| dxOutQ | blkHA × dim2HA × 4 | dx FP32(dg+du) 输出 |
| yOriginQ | blkHA × HA × 4 | yOrigin FP32 输入 [if HTK+HYO] |
| weightQ | blkHA × 4 | weight per row [if HTK=1] |
| dwOutQ | blkHA × 4 | gradWeight scalar [if HTK=1] |

**Chunk模式差异**（splitHidden=1）：
- dyQ/xQ：DB从2改为1（单缓冲）
- weightQ/dwOutQ：Size从"blkHA × 4"改为固定8B（AlignUp(1,8) × 4）
- dwAccumBuf：新增VECCALC，Size=AlignUp(numChunksPerRow × 4, 32)，用于累加chunk的dw partial sums

> dt = sizeof(inType)，HA = AlignUp(H, 8)，dim2HA = AlignUp(H*2, 8)，blkHA = AlignUp(blkH, 8)

**地址复用原理**（BF16/FP16）：
- `dyDgBuf_`：CastAndSplit 将 dy Cast 到 FP32 写入此 buffer，ProcessRowVf 的 LoadAlign 先将 dy 读入寄存器，然后 StoreAlign 将 dg 写回同一地址。
- `xDxOutBuf_`：CastAndSplit 将 x Cast 到 FP32 写入此 buffer（g 在 offset 0, u 在 offset HA_），ProcessRowVf 的 LoadAlign 先将 g/u 读入寄存器，然后 StoreAlign 将 du 写回 u 的地址。

**数据地址偏移公式（RegBase 路径）**：

| 数据 | GM偏移公式 | 说明 |
| --- | --- | --- |
| gradOutput | `gradOutputGm_[gmOff × H]` | gmOff = bOff + li×ubF |
| x | `xGm_[gmOff × dim2H]` | gmOff = bOff + li×ubF |
| weight | `weightGm_[gmOff]` | [if HTK=1] |
| yOrigin | `yOriginGm_[gmOff × H]` | [if HTK+HYO=1] |
| gradX | `dxOutGm_[gmOff × dim2H]` | gmOff = bOff + li×ubF |
| gradWeight | `gradWeightOutGm_[gmOff]` | [if HTK=1] |

| yOrigin | `yOriginGm_[gmOff × H]` | [if HTK+HYO=1] |

##### 2.4.2.3.2 核内Tiling策略和数据地址偏移计算

**UB预算计算（RegBase 路径，address-reuse layout）**：
- HA = AlignUp(H, 8)
- ubUsable = platformUB - 8KB margin - topkOverhead
- BF16/FP16 Normal模式（HYO=0）：
  - VECCALC per row: 3*HA*4 bytes (dyDgBuf HA*4 + xDxOutBuf dim2HA*4)
  - IO queues per row: 8*HA*dt bytes (dyQ DB=2 + xQ DB=2 + dxOutQ DB=1)
  - blkH = floorAlign(ubUsable / (3*HA*4 + 8*HA*dt), 8)
- BF16/FP16 Normal模式（HYO=1, HTK=1）：
  - VECCALC per row: 4*HA*4 bytes (dyDgBuf + xDxOutBuf + yoBuf)
  - IO queues per row: 9*HA*dt bytes (dyQ + xQ + dxOutQ + yOriginQ DB=1)
  - blkH = floorAlign(ubUsable / (4*HA*4 + 9*HA*dt), 8)
- FP32 Normal模式（HYO=0）：
  - VECCALC per row: 0 bytes (ProcessRowVf reads/writes Queue buffers directly)
  - IO queues per row: 8*HA*4 bytes (dyQ DB=2 + xQ DB=2 + dxOutQ DB=1, dt=4)
  - blkH = floorAlign(ubUsable / (8*HA*4), 8)
- FP32 Normal模式（HYO=1, HTK=1）：
  - VECCALC per row: 0 bytes
  - IO queues per row: 9*HA*4 bytes (+ yOriginQ DB=1)
  - blkH = floorAlign(ubUsable / (9*HA*4), 8)
- Chunk模式（splitHidden=1）：
  - BF16/FP16 HYO=0: bytesPerChunkElement = 3*4 + 5*dt
  - BF16/FP16 HYO=1: bytesPerChunkElement = 4*4 + 6*dt (+ yoBuf + yOriginQ)
  - FP32 HYO=0: bytesPerChunkElement = 0 + 5*4 = 20
  - FP32 HYO=1: bytesPerChunkElement = 0 + 6*4 = 24 (+ yOriginQ)
  - ubChunkH = floorAlign((ubUsable - chunkFixedOverhead) / bytesPerChunkElement, 8)；blkH=1

**调优参数**：
- `blkH`（Normal 模式）：每 UB tile 的行数，影响 DB 流水深度
- `ubChunkH`（Chunk 模式）：每 chunk 的 H 元素数，影响行内分块粒度

**TilingData设计**：

| 字段 | 类型 | 说明 | RegBase 用 | SIMT 用 |
| --- | --- | --- | --- | --- |
| coreNumAll | int64_t | 总 AIV 核数 | ✓ 多核切分 | ✓ 线程配置 |
| coreNumAll | int64_t | AIV 核数 | ✓ 多核切分 | — |
| totalRows | int64_t | T（有效行数） | ✓ 行范围 | ✓ stride loop |
| H | int64_t | H | ✓ hidden 维度 | ✓ H loop, dim2H=H*2 |
| blkH | int64_t | UB tile 行数 | ✓ | — |
| splitHidden | int64_t | 1=Chunk 模式 | ✓ | — |
| ubChunkH | int64_t | chunk H 元素数 | ✓ | — |
| numChunksPerRow | int64_t | 每行 chunk 数 | ✓ | — |
| groupIndexG | int64_t | G（group 数） | ✓ trunc 计算 | ✓ trunc 计算 |
| clampLimit | float | c（clamp 阈值） | ✓ | ✓ |

#### 2.4.2.4 性能指标拆解

| 指标 | 目标 | 测试条件 | 说明 |
| --- | --- | --- | --- |
| Vector利用率 | ≥ 65% | T≥2048, H≥2048 | __simd_vf__ VL=64 批量吞吐 |
| HBM带宽利用率 | ≥ 75% | T≥2048, H≥2048 | DB=2 流水线覆盖搬运延迟 |
| 加速比 | ≥ 1.5× vs PyTorch autograd | T≥2048, H≥2048 | 融合 kernel 减少多次 GM 往返 |
| 反向/前向比 | ≤ 1.2× | 同上 | 反向与前向吞吐比 |
| dw Reduce 延迟 | ≤ 1 VL ReduceSum per row | HTK=1 | ReduceSum + DIST_FIRST_ELEMENT_B32 |
| 溢出模式开销 | SetFloatOverflowModeForRegbase() save/restore ≤ 5 cycles | HC=1 | 仅在 ClampMask/ClipMask 比较前启用 |

#### 2.4.2.5 精度指标

**新精度标准**（双千分之一/双万分之一）：

| dtype | rtol | atol | 说明 |
|-------|------|------|------|
| BF16  | 1‰   | 1‰   | BF16 双千分之一（相对误差和绝对误差均为千分之一） |
| FP16  | 1‰   | 1‰   | FP16 双千分之一（相对误差和绝对误差均为千分之一） |
| FP32  | 0.1‰ | 0.1‰ | FP32 双万分之一（相对误差和绝对误差均为万分之一） |

**精度基线来源**：
- PyTorch autograd 对 silu/mul/min/clamp 的标准求导规则
- Ascend C 算子开发通用精度标准（elementwise 梯度算子）

#### 2.4.2.6 T 小 H 大分支方案（splitHidden + workspace ReduceSum）【补充】

**v1.1 状态澄清**：当前 splitHidden=1 的 chunk 模式**不需要 workspace ReduceSum**，原因如下：

- **chunk 模式本质**：每核处理整行的所有 chunks（chunk 循环在核内串行），不存在跨核 partial sum 合并
- **天然确定性**：每核完整计算 gradWeight[r] 并直接写入 GM，无需 workspace 中转
- **适用范围**：workspace ReduceSum 预留给未来 **hidden 维切分**（num_block_h > 1，多核处理同一行的不同 H 子块）

**当前实现（splitHidden=1）**：
- 触发条件：H 过大（单行 UB 无法容纳）
- 核间切分：每核处理 bLen_ 行（可能 > 1）
- 核内切分：每行切为 N 个 chunk，chunk 循环串行
- gradWeight 计算：chunk 循环累加 dwTotal → 直接写 gradWeightOutGm_[r]
- **不需要 workspace**

**未来迭代（hidden切分，num_block_h）**：
- 触发条件：T 极小 + H 极大，需要 hidden 维切分到不同核
- 核间切分：每核处理 (T, hBlkSize) 子块
- **需要 workspace**：多核处理同一行的不同 H 子块 → workspace 合并部分和

---

**以下为未来 hidden切分场景的设计（当前 v1.1 未实现）**：

当 `T < coreNumAll` 且 `H` 过大（单行 UB 无法容纳）**且需要 hidden 维切分**时，启用 **T切核 + hidden切块 + workspace ReduceSum** 分支方案。

---

##### 触发条件

```cpp
// Tiling 判断逻辑
bool needSplitHidden = (H * sizeof(float) * 2 > ubPerRowLimit);  // H太大，单行UB装不下
bool needDistributeT = (totalRows < coreNumAll);                 // T小，无法填满所有核

if (needSplitHidden && needDistributeT && HAS_WEIGHT) {
    // 启用本分支方案
    enableWorkspaceReduce = true;
}
```

**典型场景**：
- T = 8, H = 8192, coreNumAll = 32
- 单行 UB 需求：8192 × 2 × 4B = 64KB（超 UB 限制）
- T = 8 < coreNumAll = 32（8 个核各处理 1 行）

---

##### 核间切分策略（T切核）

| 核编号 | 处理行范围 | chunk范围 |
|--------|-----------|-----------|
| Core 0 | Row 0 | Chunk 0..N-1 |
| Core 1 | Row 1 | Chunk 0..N-1 |
| ... | ... | ... |
| Core 7 | Row 7 | Chunk 0..N-1 |
| Core 8..31 | **空闲** | — |

**特点**：
- 每核处理 1 行（T < coreNumAll）
- 每行内部切分为 N 个 chunk（splitHidden=1）
- 多核并行处理不同行，但同一行的所有 chunk 在同一核内串行处理

---

##### 核内 chunk 切分策略（H切chunk）

每行切分为 `numChunksPerRow` 个 chunk：

```
Row r:
  Chunk 0: H[0:ubChunkH]
  Chunk 1: H[ubChunkH:2*ubChunkH]
  ...
  Chunk N-1: H[(N-1)*ubChunkH:H]
```

**chunk 循环流程**（单核内）：

```
for (chunkIdx = 0; chunkIdx < numChunksPerRow; chunkIdx++) {
    // 1. CopyIn chunk
    LoadAlign(dyChunk[chunkIdx], ubChunkH);
    LoadAlign(gChunk[chunkIdx], ubChunkH);
    LoadAlign(uChunk[chunkIdx], ubChunkH);
    
    // 2. ProcessRowVf(chunk)
    ProcessRowVf(dyChunk, gChunk, uChunk, ..., ubChunkH);
    
    // 3. 累加 dw_accum（寄存器内）
    dw_accum_reg += dyChunk · yOriginChunk;  // 或 dyChunk · fChunk · uChunk
    
    // 4. CopyOut chunk
    StoreAlign(dgChunk[chunkIdx], ubChunkH);
    StoreAlign(duChunk[chunkIdx], ubChunkH);
}

// 5. chunk 循环结束 → dw_accum_reg 包含该行的部分和
```

---

##### workspace ReduceSum 方案

**问题**：gradWeight 需要沿 hidden 维 ReduceSum，但 T 被切分到不同核，每个核只拥有部分行的 dw_accum，无法直接合并。

**解决方案**：两阶段 ReduceSum + workspace 中转。

###### 阶段1：核内 ReduceSum（寄存器 → workspace）

```
// 每核完成 chunk 循环后
ReduceSum(dw_result_scalar, dw_accum_reg, pregAll);  // 寄存器 ReduceSum

// 写入 workspace（核间共享 GM 区域）
workspaceAddr[coreId] = dw_result_scalar;  // 每核写 1 个 float
```

**workspace布局**：

```
workspace[0:coreNumActive]  // 每核写 1 个 float
  [0]: Core 0 的 Row 0 的 gradWeight 部分和
  [1]: Core 1 的 Row 1 的 gradWeight 部分和
  ...
  [7]: Core 7 的 Row 7 的 gradWeight 部分和
```

**workspace 大小**：
```
workspaceSize = coreNumActive × sizeof(float) = T × 4B
```

###### 阶段2：核间 ReduceSum（workspace → gradWeight GM）

**方案A：主核归约（推荐）**

```cpp
// 仅 Core 0 执行（其他核跳过）
if (coreId == 0) {
    float gradWeightFinal = 0.0f;
    for (i = 0; i < coreNumActive; i++) {
        gradWeightFinal += workspace[i];
    }
    gradWeightAddr[0] = gradWeightFinal;  // 写入 gradWeight[T,1]
    // 或逐行写入：gradWeightAddr[r] = workspace[r];
}
```

**方案B：全核并行归约（可选）**

```cpp
// 所有核并行读取 workspace，各自累加
float gradWeightFinal = 0.0f;
for (i = 0; i < coreNumActive; i++) {
    gradWeightFinal += workspace[i];
}
gradWeightAddr[coreId] = gradWeightFinal;  // 每核写 1 个结果（冗余）
```

---

##### 流程图

```
┌─────────────────────────────────────────────────────────────┐
│  Tiling 判断：T < coreNumAll 且 H 过大 → 启用本方案         │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  分配 workspace（GM）: workspace[T × 4B]                    │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  核间切分：Core 0..T-1 各处理 1 行                          │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  核内循环（每核）                                            │
│  for (chunkIdx = 0..N-1):                                  │
│    CopyIn(chunk) → ProcessRowVf → 累加dw_accum_reg         │
│    CopyOut(chunk)                                          │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  核内 ReduceSum：dw_result = ReduceSum(dw_accum_reg)        │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  写入 workspace：workspace[coreId] = dw_result              │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│  阶段2：主核归约（Core 0）                                   │
│  gradWeight = Σ workspace[0..T-1]                           │
│  gradWeightAddr[r] = workspace[r]（逐行写入）               │
└─────────────────────────────────────────────────────────────┘
```

---

##### Buffer 分配

| Buffer | 类型 | 大小 | 说明 |
|--------|------|------|------|
| dyQ | TQue<VECIN, DB=2> | rowChunkH × sizeof(inType) × DB | dy chunk输入 |
| xQ | TQue<VECIN, DB=2> | rowChunkH × 2 × sizeof(inType) × DB | x chunk输入（g+u） |
| dxOutQ | TQue<VECOUT, DB=1> | rowChunkH × 2 × sizeof(inType) | dx chunk输出 |
| dyDgBuf | TBuf<VECCALC> | rowChunkH × sizeof(float) | dy→FP32 cast，地址复用 |
| xDxOutBuf | TBuf<VECCALC> | rowChunkH × 2 × sizeof(float) | x→FP32 cast，地址复用 |
| weightQ | TQue<VECIN, DB=1> | 1 × sizeof(float) | weight broadcast |
| yOriginQ | TQue<VECIN, DB=1> | rowChunkH × sizeof(inType) | yOrigin chunk |
| dwAccumReg | RegTensor<float> | 1 × VL | 寄存器累加器 |
| **workspace** | **GM** | **T × sizeof(float)** | **核间 ReduceSum 中转** |

**workspace 使用时机**：
- 仅在 `HAS_WEIGHT=1` 且 `splitHidden=1` 且 `T < coreNumAll` 时分配
- 其他场景 workspace=0

---

##### 与正常流程的区别

| 维度 | 正常流程（T 大 H 小） | 本方案（T 小 H 大） |
|------|----------------------|---------------------|
| T切分 | 多核并行，每核多行 | 多核并行，每核1行 |
| H切分 | 无（整行一次处理） | chunk切分，核内串行 |
| gradWeight ReduceSum | 核内直接 ReduceSum → GM | 两阶段：核内 ReduceSum → workspace → 主核归约 |
| workspace | 不需要 | **需要**（T × 4B） |
| 核利用率 | 高（T ≥ coreNumAll） | 低（T < coreNumAll，部分核空闲） |
| GM 流量 | CopyIn/Out × T | CopyIn/Out × T × N（chunk数）+ workspace × T |

---

##### 性能影响

| 因素 | 影响 |
|------|------|
| chunk 循环 | H 切分 → CopyIn/Out 次数 × N，GM 流量增加 |
| workspace 中转 | T × 4B GM 写 + T × 4B GM 读，额外流量 |
| 核利用率 | T < coreNumAll → 部分核空闲，并行度降低 |
| gradWeight 延迟 | 两阶段 ReduceSum → 增加同步开销 |

**适用场景**：
- H 极大（> 4KB/8KB），必须切 chunk
- T 极小（< 32），无法填满核
- HAS_WEIGHT=1（需要 gradWeight）

**不适用场景**：
- T ≥ coreNumAll → 正常流程更高效
- H 可整行 UB → 无需 chunk 切分
- HAS_WEIGHT=0 → 无 gradWeight，无需 workspace

---

##### 实现示例

```cpp
// ProcessChunk 分支（clamped_swiglu_grad.hpp）
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HYO, uint64_t HAT>
__aicore__ inline void ClampedSwigluGradBase<...>::ProcessChunk(int64_t r, int64_t trunc)
{
    // 1. chunk 循环
    float dwAccumReg = 0.0f;
    for (int64_t chunkIdx = 0; chunkIdx < td_->numChunksPerRow; chunkIdx++) {
        int64_t chunkOffset = chunkIdx * td_->ubChunkH;
        int64_t chunkCount = (chunkIdx == td_->numChunksPerRow - 1) ? 
                            (td_->H - chunkOffset) : td_->ubChunkH;
        
        // CopyIn chunk
        CopyInChunk(r, chunkIdx, chunkOffset, chunkCount);
        
        // ProcessRowVf(chunk)
        ProcessRowVf(dyChunkAddr, gChunkAddr, uChunkAddr, ..., chunkCount);
        
        // 累加 dw（寄存器）
        if constexpr (HTK) {
            if constexpr (HYO) {
                RegTensor<float> vYO, vDy;
                LoadAlign(vYO, yOriginChunkAddr + chunkOffset);
                LoadAlign(vDy, dyChunkAddr + chunkOffset);
                Mul(vTmp, vDy, vYO, mask);
                Add(dwAccumReg, dwAccumReg, ReduceSum(vTmp, mask));
            } else {
                // 从 ProcessRowVf 的 vF, vU 重算 f·ũ
                Add(dwAccumReg, dwAccumReg, ReduceSum(vDy · vF · vU, mask));
            }
        }
        
        // CopyOut chunk
        CopyOutChunk(r, chunkIdx, chunkOffset, chunkCount);
    }
    
    // 2. 核内 ReduceSum → 写入 workspace
    if constexpr (HTK) {
        float dwResult = dwAccumReg;  // scalar
        __gm__ float* workspaceAddr = workspaceGm_ + r;  // 每行 1 个 float
        *workspaceAddr = dwResult;
    }
    
    // 3. 阶段2：主核归约（仅 Core 0）
    if (GetBlockIdx() == 0) {
        for (int64_t i = 0; i < trunc; i++) {
            float dwFinal = 0.0f;
            for (int64_t j = 0; j < trunc; j++) {
                dwFinal += workspaceGm_[j];
            }
            gradWeightGm_[i] = dwFinal;  // 或逐行写入
        }
    }
}
```

---

##### 约束检查

| 约束 | 说明 |
|------|------|
| workspace 地址对齐 | 64B 对齐（GM 首地址） |
| workspace 大小 | T × sizeof(float)，tiling 传入 |
| 核间同步 | 阶段1完成后才能执行阶段2（隐式同步：所有核写完 workspace） |
| workspace 生命周期 | Init 分配，Process 写入，主核归约后释放 |

### 2.4.3 模板2 — ClampedSwigluGradSimt（SIMT VF）设计【SE(主)&MDE】

#### 2.4.3.1 计算流程图

```
for (r = 0; r < totalRows; r++):
  ┌── per-row ──────────────────────────────────────────────┐
│ B0: SimtRowMask(r, trunc) → mrVal   [if IS_GROUP_INDEX] │
   │ wtVal = weightAddr[r]               [if IS_WEIGHT]      │
   │ dwAccum = 0.0f                                           │
   │                                                          │
   │ for (h = 0; h < H; h++):                                │
   │   ┌── per-element ─────────────────────────────────────┐ │
   │   │ dyVal = PromoteToFloat(dyAddr[r*H+h])              │ │
   │   │ gVal  = PromoteToFloat(xAddr[r*dim2H+h])  // gate  │ │
   │   │ uVal  = PromoteToFloat(xAddr[r*dim2H+H+h]) // up   │ │
   │   │                                                      │ │
   │   │ [if HAS_CLAMP]:                                      │ │
   │   │   B1: SimtClampMask(g,c) → mg                      │ │
   │   │   B2: SimtClipMask(u,c) → mu                       │ │
   │   │   B3: SimtClampClip → g̃=min(c,g), ũ=clip(u)    │ │
   │   │                                                      │ │
   │   │ B3: SimtSigmoid(g̃) → s = 1/(1+expf(-g̃))          │ │
   │   │ B4: SimtSilu(g̃,s) → f = g̃·s                      │ │
   │   │ B5: SimtSiluPrime(s,f) → sp = s+f-f·s              │ │
   │   │ [if IS_WEIGHT]: SimtDwAccumYOrigin(dy,yo) → dwAccum +=  │ │
   │   │                  或 SimtDwAccumRecompute(dy,f,u)         │ │
   │   │ B6: SimtDg(dy,sp,ũ,wt,mg,mr) → dg                  │ │
   │   │ B7: SimtDu(dy,f,wt,mu,mr) → du                      │ │
  │   │                                                      │ │
  │   │ dxOutAddr[r*dim2H+h]       = CastFromFloat(dg)     │ │
  │   │ dxOutAddr[r*dim2H+H+h]     = CastFromFloat(du)     │ │
  │   └──────────────────────────────────────────────────────┘ │
  │                                                          │
  │ [if IS_WEIGHT]: gradWeightAddr[r] = dwAccum             │
  └──────────────────────────────────────────────────────────┘
```

**数据流特点**：
- **单 Stage**：直接 GM → scalar register → GM，无 CopyIn/CopyOut/Que/Buf 流水线
- **无 DB（double buffer）**，无 UB staging
- **线程级并行**：每线程独立处理不同行（stride loop），跨线程无数据交互
- **gradWeight 每行独立累加**：无跨核 reduce，天然确定性

#### 2.4.3.2 Buffer分配

调整dcache到128k

#### 2.4.3.3 Tiling策略和数据地址偏移计算

略

##### 2.4.3.3.1 核间tiling策略和数据地址偏移计算

不涉及

##### 2.4.3.3.2 核内Tiling策略和数据地址偏移计算

不涉及

#### 2.4.3.4 性能指标拆解

同simd

#### 2.4.3.5 精度指标拆解

同simd

## 2.5 代码结构【SE&MDE】

### 2.5.1 类结构

```
ClampedSwigluGradBase<inType, HC, HTK, HYO, HAT>
├── Init()              // GM 地址绑定 + Buffer Init + tiling 解析
├── Process()           // 主控流程（行循环 + chunk循环）
│   ├── CopyIn()        // MTE3: GM → Queue (dy, x, weight, yOrigin[if HTK+HYO])
│   ├── CastAndSplit()  // Vector: BF16→FP32 (dy→dyDgBuf, x→xDxOutBuf, yo→yoBuf[if HTK+HYO]), FP32 skips
│   ├── ProcessRowVf()  // __simd_vf__: F1~F7 融合计算
│   │   ├── ClampMask()     [if HC=1]
│   │   ├── ClipMask()      [if HC=1]
│   │   ├── ClampClip()     [if HC=1]
│   │   ├── Sigmoid()
│   │   ├── Silu()
│   │   ├── DwAccum()           [if HTK=1, HYO=0] — dy·f·ũ
│   │   ├── DwAccumYOrigin()    [if HTK=1, HYO=1] — dy·yOrigin
│   │   ├── SiluPrime()
│   │   ├── Dg()
│   │   ├── Du()
│   │   └── CastOutRowVf()
│   ├── CopyOut()       // MTE3: Queue → GM
│   └── dw ReduceSum    [if HTK=1]

ClampedSwigluGradSimt<inType, HC, HTK, HYO, HAT>
├── Init()              // GM 地址 reinterpret_cast + tiling 解析
├── Process()           // Simt::VF_CALL → ComputeGradSimt
│   └── ComputeTrunc()  // [if HAT=1] 计算 trunc
└── ComputeGradSimt()   // __simt_vf__ per-thread scalar
    ├── SimtRowMask()        F0 [if IS_GROUP_INDEX]
    ├── SimtClampMask()      F1 [if HAS_CLAMP]
    ├── SimtClipMask()       F2 [if HAS_CLAMP]
    ├── SimtClampClip()      F1+F2 [if HAS_CLAMP]
├── SimtSigmoid()        B3
    ├── SimtSilu()           B4
    ├── SimtSiluPrime()      B5
    ├── SimtDg()             B6
    └── SimtDu()             B7
```

**模板参数语义**：
- HC = HAS_CLAMP：0 或 1
- HTK = HAS_WEIGHT：0 或 1
- HYO = HAS_Y_ORIGIN：0 或 1（仅 HTK=1 时有意义；1=使用 yOrigin, 0=重算 dy·f·ũ）
- HAT = HAS_GROUP_INDEX：0 或 1
- inType = BF16/FP16/FP32

### 2.5.2 函数原型

```cpp
// Kernel入口
template <uint64_t SCH_MODE, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX, typename DType>
__global__ __aicore__ void clamped_swiglu_grad(
    GM_ADDR grad_output, GM_ADDR x, GM_ADDR weight, GM_ADDR y_origin,
    GM_ADDR group_index, GM_ADDR grad_x, GM_ADDR grad_weight,
    GM_ADDR workspace, GM_ADDR tiling);

## 2.6 需求AR列表

| 类型 | 支持的芯片 | 架构元素 | 需求标题 | 需求分解人 | 代码量(KLOC) |
| --- | --- | --- | --- | --- | --- |
| SR | Ascend950 | ops\|aicorevectorop | 支持ClampedSwigluGrad算子 | - | - |