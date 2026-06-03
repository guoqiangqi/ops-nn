# ClampedSwigluGrad 算子需求文档

## 1 需求背景

* **需求来源**：SwigluGroupQuant 用于 MoE FFN 前向训练时，反向需要计算 `∂L/∂x`，并在使用权重融合时同时回传 `∂L/∂weight`。前向涉及 SwiGLU、Clamp（gate 单侧 / up 双侧）、权重乘等多种非线性操作，反向穿过这些操作的链式法则，无法采用通用 elemwise 算子拼接得到等价梯度（Clamp 的 mask 与 SiLU 的导数耦合度高），需要一个专用融合反向算子。
* **基线对齐**：
  * [x] 框架 API（PyTorch autograd 对 silu / mul / min / clamp 的标准求导规则；边界开区间约定）
  * [x] 论文公式（GLU Variants Improve Transformer，Shazeer 2020）
  * [ ] 用户给定公式
* **正向代码**：DeepSeek-V4-Flash Expert 前向实现（gate 单侧 clamp + up 双侧 clip + SwiGLU + 权重乘）

### 模型结构分析

* **模型结构分析**：前向 `MoeSwiGLUQuant` 输出 `y_fp8` 喂给 GEMM2；GEMM2 反向产生的 `dy_fp8` 在上游已被 dequant 为 `gradOutput ∈ R^{T × H}`（BF16）后作为本算子输入。本算子接收 `gradOutput`、前向输入 `x`（保留 `gate/up` 原值用以重建 mask 与 sigmoid）、权重 `w`、clamp 标量 `c`，输出 `gradX ∈ R^{T × 2H}` 与可选 `gradWeight ∈ R^T`。
* **重算策略**：本算子选择从 `x` **重算** `g̃, ũ, s, silu(g̃), silu'(g̃)`，**不依赖** 前向算子的 `y_bf16`。理由：
  1. 反向必须用 `g̃` 重算 `σ(·)` 才能得到 `silu'`，sigmoid 是这条路径上最贵的算子，y_bf16 救不了它。
  2. 若试图用 `silu(g̃) = y_bf16 / (ũ · w)` 反推，会在 `ũ → 0` / `w == 0` 时引入除 0；得不偿失。
  3. 重算只多 1 次 sigmoid + 几次 Mul，比读一份 BF16 `y` 的 GM 流量小。
* **设计演进趋势**：
  1. 朴素：gradOutput → dsilu → 拆 gate/up → 写回 → 单独算 gradWeight（多次 GM 往返）。
  2. 本算子：单 kernel 内完成 clamp mask、sigmoid 重算、silu 反向、权重梯度（hidden reduce），gradX 与 gradWeight 同步产出。

## 2 运行环境

* **服务器型号**：Atlas A5 训练/推理系列（Ascend 950PR/950DT）
* **芯片号**：Ascend910PR、Ascend950DT
* **编译宏架构**：DAV_3510

## 3 调用方式

| 调用方式             | 是否支持 |
| ---------------------- | ---------- |
| ACLNN 调用           | Y        |
| GE IR 构图           | Y        |
| torch_npu 单算子    | Y        |
| torch.compile 入图   | Y        |
| GE 图模式-静态 shape | Y        |
| GE 图模式-动态 shape | Y        |

## 4 算子规格

### 4.1 基本信息

* **算子名称**：ClampedSwigluGrad
* **仓规划**：`activation/clamped_swiglu_grad/`

#### 4.1.1 前向回顾与符号约定

设 `x ∈ R^{T × 2H}`，按通道方向劈半得到 `gate, up ∈ R^{T × H}`，记作 `g, u`。可选标量 `c = clamp_limit > 0`，可选权重 `w`（形状 `[T, 1]` 或 `[B, S, 1]`，缺省取 1）。前向计算分解为如下七个原子步骤：

| 编号 | 操作            | 表达式                                                                          | 备注                                                     |
| ------ | ----------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| F0   | real_bs        | trunc = Σ groupIndex, real_bs = min(trunc, N); m_r = I(r < trunc) |                                                          |
| F1   | gate 单侧 clamp | `g̃ = min(c, g)`                                                           | 仅上侧（与基线源码 `T.min(clamp_limit, gate)` 一致） |
| F2   | up 双侧 clip    | `ũ = clip(u, -c, c)`                                                       | `T.min(c, T.max(-c, up))`                            |
| F3   | sigmoid         | `s = σ(g̃) = 1/(1+e^{-g̃})`                                              |                                                          |
| F4   | silu            | `f = silu(g̃) = g̃ · s`                                                  |                                                          |
| F5   | 与 up 相乘      | `p = f · ũ`                                                               |                                                          |
| F6   | 乘权重    | `y = p · w_t`                                                              | `y ∈ R^{T × H}`；当 `w` 缺省时跳过             |
| F7   | 量化            | `y_fp8 = Q(y)`                                                              | 反向通过 STE 透传，本算子不感知                          |

#### 4.1.2 上游梯度约定（量化 STE）

量化步骤 F7 用 **Straight-Through Estimator**：

$$\frac{\partial y}{\partial L} \equiv \frac{\partial y_{\text{bf16}}}{\partial L} \equiv \frac{\partial y_{\text{fp8}}}{\partial L}$$

调用方传入的 `gradOutput ∈ R^{T × H}`（BF16/FP16/FP32）即上式右端项，已包含从 GEMM2 反向回来的 `dequant(dy_fp8, sf)`。本算子从 `gradOutput` 出发，不再处理 dequant、不在 backward 内引入 STE 误差。

注：dL/dy 不需要乘 scale，因为 dL/dy 是后向 matmul 传过来的，matmul 已经反量化（*scale）过了。

#### 4.1.3 每个原子算子的局部导数

记单元素的雅可比为 `δop`：

- δF0: m_r = I(r < trunc)
- δF1: m_{x0} = I(g < c) — **开区间约定**，g = c 时 m_{x0} = 0
- δF2: m_{x1} = I(-c < u < c) — **开区间约定**，u = ±c 时 m_{x1} = 0
- δF3: ds/dg̃ = s(1 − s)
- δF4: silu'(g̃) = s + g̃·s(1−s) = s + f(1−s) = s + f − f·s（**数值改写**，避免 ∞·0）
- δF5: dp/df = ũ, dp/dũ = f
- δF6: dy/dp = w_t, dy/dw_t = p

**边界约定**：在 `g = c`、`u = ±c` 处取开区间，即 `m_{x0}, m_{x1}` 在边界取 0；梯度在边界处为零。

**clamp 缺省时的退化**：当属性 `clamp_limit` 未传入，前向跳过 F1/F2，等价于 `c = +∞`，故 `m_{x0} ≡ 1, m_{x1} ≡ 1`，反向公式自然退化。整个 mask 子图在编译期通过 `if constexpr (HAS_CLAMP)` 剪枝，不应残留任何 CompareScalar 调用。

#### 4.1.4 链式法则推导

目标：从上游 `grad_output_{ti} = ∂L/∂y_{ti}` 出发，分别求 `dg_{ti} = ∂L/∂g_{ti}`、`du_{ti} = ∂L/∂u_{ti}`、`grad_weight_t = ∂L/∂w_t`。

**(a) dg —— 穿过 F0 → F1 → F3 → F4 → F5 → F6**

$$dg_{ti} = \text{grad\_output}_{ti} \cdot \text{silu}'(\tilde{g}_{ti}) \cdot \tilde{u}_{ti} \cdot w_t \cdot m_{x0}(g_{ti}) \cdot m_r(r_{ti})$$

**(b) du —— 穿过 F0 → F2 → F5 → F6**

$$du_{ti} = \text{grad\_output}_{ti} \cdot \text{silu}(\tilde{g}_{ti}) \cdot w_t \cdot m_{x1}(u_{ti}) \cdot m_r(r_{ti})$$

**(c) grad_weight —— 仅穿过 F6，沿 hidden 维 reduce**

`w_t` 沿 hidden 维 broadcast 到每个 `y_{ti}`，故聚合是 hidden 维求和；`w_t` 与 F1/F2 无关，**因此 grad_weight 上不出现 m_{x0} 或 m_{x1}**。使用 yOrigin 替代重算 f·ũ：

$$\text{grad\_weight}_t = \sum_{i=0}^{H-1} (\text{grad\_output}_{ti} \cdot \text{yOrigin}_{ti})$$

#### 4.1.5 拼回 grad_x

grad_x 复用与 x 完全一致的劈半排布：

$$\text{grad\_x}_{t,0:H} = dg_t, \quad \text{grad\_x}_{t,H:2H} = du_t$$

#### 4.1.6 数值改写（实现层）

SiLU 导数直接按 `s·(1 + g̃·(1−s))` 计算在 `g̃ → +∞`、`s → 1` 时会出现 `(+∞)·0`。Kernel 实现中等价改写为：

$$\text{silu}'(\tilde{g}) = s + f - f \cdot s, \quad f = \text{silu}(\tilde{g}) = \tilde{g} \cdot s$$

`f` 已在 `du`、`grad_weight` 中算出，可零成本复用；同时该式只含 `s, f` 的有界乘加，FP32 下无溢出风险。

#### 4.1.7 mask 的实现约束

* `m_{x0}, m_{x1}, m_r` 必须在 **FP32** 上做 `CompareScalar`（vcmps 的 AscendC 接口），禁止在 BF16 上比较——因为 clamp_limit 是 FP32，如果在 BF16 上比较会将 clamp_limit cast 成 BF16 而丢失精度，BF16 在 `g ≈ c` 处的舍入会让 mask 抖动。
* mask 与梯度相乘时用 `Select` 或 `Mul`（mask 物理上以 0/1 的 FP32 形式存放）。
* 当 `clamp_limit` 未传入时，整个 mask 子图在编译期通过 `if constexpr (HAS_CLAMP)` 剪枝，反向退化为不含 `m_{x0}, m_{x1}, m_r` 的最小路径，不应残留任何 `CompareScalar` 调用。

#### 4.1.8 易错点小结

| 项                | 错误写法                | 正确写法            | 因                                                    |
| ------------------- | ------------------------- | --------------------- | --------------------------------------------------------- |
| gate mask         | I(g ≥ c)      | I(g < c) | 开区间约定                           |
| silu / silu' 入参 | silu(g)           | silu(g̃)     | 链式法则截断在 g̃ = min(c, g) 之后               |
| grad_weight 乘数           | f · ũ（重算） | yOrigin | gradWeight 使用 yOrigin = f · clip(u)，不需要重算                    |
| grad_weight mask           | 顺手加 m_{x1}        | 无 mask             | F6 与 clamp 无关；clip 的饱和效应已体现在 yOrigin 里 |
| silu' 数值        | s · (1 + g̃ · (1−s)) | s + f − f · s  | 避免 +∞ · 0 与 FP32 上溢                          |
| mask 计算 dtype   | BF16 直接比较           | Cast 到 FP32 后比较 | BF16 边界抖动会导致 mask 不稳定                |

### 4.2 输入输出规格

#### 输入

* `gradOutput`：`[T, H]` 或 `[B, S, H]`，BF16/FP16/FP32，必选；上游对 `y_bf16` 的梯度。
* `x`：`[T, 2H]` 或 `[B, S, 2H]`，BF16/FP16/FP32，必选；前向输入张量。
* `weightOptional`：`[T, 1]` 或 `[B, S, 1]`，FP32，可选；若前向使用过则必传，缺省视作全 1。
* `yOrigin`：`[T, H]` 或 `[B, S, H]`，同 gradOutput dtype，可选；若前向使用过则必传；计算 gradWeight 时必须与 weightOptional 同时提供。
* `groupIndexOptional`：`[G]`，INT64，可选；与前向语义一致，用于计算 trunc 行数。
* `clampLimitOptional`：标量 FP32 属性（aclScalar*），可选；缺省时禁用 clamp，与前向必须保持一致。

#### 输出

* `gradX`：`[T, 2H]` 或 `[B, S, 2H]`，与 gradOutput/x 同 dtype，必选。
* `gradWeightOptional`：`[T, 1]` 或 `[B, S, 1]`，FP32，可选；仅当 `weightOptional` 与 `yOrigin` 均非空时输出。

### 4.3 数据类型支持

* [x] BF16（gradOutput、x、gradX）
* [x] FP16（gradOutput、x、gradX）
* [x] FP32（gradOutput、x、gradX）
* [x] FP32（weightOptional、gradWeightOptional 专属）
* [x] INT64（groupIndexOptional 专属）

### 4.4 精度要求

* 中间 FP32 累计，与 PyTorch + `torch.autograd` 的 BF16/FP32 mixed-precision 基线对比：
  * `gradX` 双千分之一（BF16 输出）；FP32 输出双万分之一。
  * `gradWeightOptional` 双万分之一（FP32 输出，hidden reduce）。

## 5 ACLNN API 接口定义

### 5.1 接口声明

```cpp
aclnnStatus aclnnClampedSwigluGradGetWorkspaceSize(
    const aclTensor* gradOutput,
    const aclTensor* x,
    const aclTensor* weightOptional,          // 可空
    const aclTensor* yOrigin,                 // 可空
    const aclTensor* groupIndexOptional,      // 可空
    const aclScalar* clampLimitOptional,      // 可空，aclScalar* 类型
    aclTensor*       gradX,
    aclTensor*       gradWeightOptional,      // weightOptional 与 yOrigin 均非空时必填
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

aclnnStatus aclnnClampedSwigluGrad(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

### 5.2 参数说明

| 参数名                   | 类型              | 说明                                                                            |
| -------------------------- | ------------------- | --------------------------------------------------------------------------------- |
| gradOutput               | const aclTensor* | 上游梯度 `[T, H]` 或 `[B, S, H]`，BF16/FP16/FP32，对应公式 `grad_output`        |
| x                        | const aclTensor* | 前向输入 `[T, 2H]` 或 `[B, S, 2H]`，BF16/FP16/FP32，对应公式 `x`                |
| weightOptional           | const aclTensor* | 前向权重，FP32 `[T, 1]` 或 `[B, S, 1]`，可空；缺省视作全 1                      |
| yOrigin                  | const aclTensor* | 前向 yOrigin 输出，`[T, H]` 或 `[B, S, H]`，同 gradOutput dtype，可空；计算 gradWeight 时必须与 weightOptional 同时提供 |
| groupIndexOptional       | const aclTensor* | 前向 group_index，`[G]` INT64，可空；用于计算 trunc 行数                        |
| clampLimitOptional       | const aclScalar* | 前向 clamp 标量，FP32 aclScalar，可空；缺省时禁用 clamp                         |
| gradX                    | aclTensor*       | 输出 `grad_x`，`[T, 2H]` 或 `[B, S, 2H]`，同 gradOutput/x dtype                |
| gradWeightOptional       | aclTensor*       | 输出 `grad_weight`，`[T, 1]` 或 `[B, S, 1]` FP32；当 weightOptional 与 yOrigin 均非空时必传非空指针 |

### 5.3 约束与限制

* 类型推导：`gradOutput.dtype == x.dtype ∈ {BF16, FP16, FP32}`；`weightOptional.dtype == gradWeightOptional.dtype == FP32`；`groupIndexOptional.dtype == INT64`。
* shape 约束：
  * `gradOutput.shape ∈ {[T, H], [B, S, H]}`，`x.shape ∈ {[T, 2H], [B, S, 2H]}`，前导维度一致且 `H == gradOutput.shape[-1] == x.shape[-1] / 2`。
  * `gradX.shape == x.shape`，`gradWeightOptional.shape ∈ {[T, 1], [B, S, 1]}`（若提供），前导维度与 weightOptional 一致。
  * H 为正整数。
  * `weightOptional.shape ∈ {[T, 1], [B, S, 1]}`（若提供），前导维度与 x 一致。
  * `groupIndexOptional.shape == [G]`（若提供），dtype 为 INT64。
* 广播规则：本算子不涉及 broadcast。
* 边界情况：
  * `T == 0`：合法，所有输出为空 tensor，不实际执行 kernel。
  * `clampLimitOptional` 与前向不一致：调用方责任，本算子按当前传入值计算 mask；不做一致性校验。
  * `clampLimitOptional` 未传入：等价于禁用 clamp，m_{x0} ≡ 1, m_{x1} ≡ 1, m_r ≡ 1。
  * `weightOptional` 与 `yOrigin` 提供但 `gradWeightOptional` 为 nullptr：返回 `ACLNN_ERR_PARAM_NULLPTR`。
  * 仅提供 `weightOptional` 但 `yOrigin` 为 nullptr（需要计算 gradWeight 时）：返回 `ACLNN_ERR_PARAM_NULLPTR`。

## 6 图模式 IR 定义

### 6.1 算子注册原型

```cpp
class ClampedSwigluGrad : public OpDef {
public:
    explicit ClampedSwigluGrad(const char* name) : OpDef(name) {
        // 必选输入
        this->Input("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FP16, ge::DT_FP32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FP16, ge::DT_FP32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 可选输入
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("yOrigin")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_FP16, ge::DT_FP32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("group_index")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // 必选输出
        this->Output("grad_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FP16, ge::DT_FP32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 可选输出
        this->Output("grad_weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // 属性
        this->Attr("clamp_limit")
            .AttrType(OPTIONAL)
            .Float();   // 缺省时禁用 clamp，反向退化为不含 mask 的路径

        // 平台支持声明
        OpAICoreConfig aicore_config_910b;
        aicore_config_910b.DynamicCompileStaticFlag(true)
                          .DynamicFormatFlag(true)
                          .DynamicRankSupportFlag(false)
                          .DynamicShapeSupportFlag(true)
                          .NeedCheckSupportFlag(false)
                          .PrecisionReduceFlag(false);
        this->AICore().AddConfig("ascend910b",   aicore_config_910b);
        this->AICore().AddConfig("ascend910_93", aicore_config_910b);

        OpAICoreConfig aicore_config_arch35;
        aicore_config_arch35.DynamicCompileStaticFlag(true)
                            .DynamicFormatFlag(true)
                            .DynamicRankSupportFlag(false)
                            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950dt", aicore_config_arch35);
        this->AICore().AddConfig("ascend910pr", aicore_config_arch35);
    }
};
OP_ADD(ClampedSwigluGrad);
```

### 6.2 输入参数槽位

| IR 槽位 | 名称               | 类型 (DataType)              | 必选 | 对应 ACLNN 形参           | 说明                                                  |
| --------- | -------------------- | ------------------------------ | ------ | --------------------------- | ------------------------------------------------------- |
| in[0]   | grad_output   | DT_BF16, DT_FP16, DT_FP32 | √   | gradOutput          | `[T, H]` 或 `[B, S, H]`，上游对 `y_bf16` 的梯度              |
| in[1]   | x            | DT_BF16, DT_FP16, DT_FP32 | √   | x                   | `[T, 2H]` 或 `[B, S, 2H]`，前向输入，反向重算 mask / sigmoid 所需 |
| in[2]   | weight | DT_FLOAT                    | ×   | weightOptional | `[T, 1]` 或 `[B, S, 1]`；若前向使用过则必传，缺省视作全 1          |
| in[3]   | yOrigin      | DT_BF16, DT_FP16, DT_FP32 | ×   | yOrigin             | `[T, H]` 或 `[B, S, H]`；若前向使用过则必传；计算 gradWeight 时必须与 weight 同时提供 |
| in[4]   | group_index | DT_INT64                    | ×   | groupIndexOptional | `[G]` INT64，用于计算 trunc 行数                            |

### 6.3 输出参数槽位

| IR 槽位 | 名称           | 类型 (DataType)              | 必选 | 对应 ACLNN 形参               | 说明                                                                                     |
| --------- | ---------------- | ------------------------------ | ------ | ------------------------------- | ------------------------------------------------------------------------------------------ |
| out[0]  | grad_x    | DT_BF16, DT_FP16, DT_FP32 | √   | gradX                   | `[T, 2H]` 或 `[B, S, 2H]`                                                                            |
| out[1]  | grad_weight | DT_FLOAT                    | ×   | gradWeightOptional | `[T, 1]` 或 `[B, S, 1]`，FP32；**当且仅当** `weight` 与 `yOrigin` 输入均存在时连接此输出，否则不分配 |

### 6.4 属性定义

| IR 属性名         | 类型  | 必选 | 默认值 | 取值范围 | 说明                                                                                       |
| ------------------- | ------- | ------ | -------- | ---------- | -------------------------------------------------------------------------------------------- |
| clamp_limit | float | ×   | -      | (0, +∞) | 缺省（未在 attr map 中出现）等价于前向禁用 clamp；调用方需保证与前向一致，本算子不交叉校验 |

### 6.5 Shape & dtype 推导规则

```
约束：
  rank(gradOutput) ∈ {2, 3}, rank(x) ∈ {2, 3}
  x.shape[-1] % 2 == 0
  gradOutput.shape[-1] == x.shape[-1] / 2          // H
  gradOutput.shape[0:-1] == x.shape[0:-1]           // 前导维度一致
  x.shape[-1] / 2 > 0                             // H > 0
  if weight present: shape ∈ {[T,1], [B,S,1]} && 前导维度与 x 一致
  if group_index present: shape == [G] && dtype == int64
  if grad_weight connected:
    weight and yOrigin must both be present         // 一致性约束

输出 shape：
  grad_x.shape       = x.shape                       // [T, 2H] 或 [B, S, 2H]
  grad_weight.shape  = weight.shape                  // [T, 1] 或 [B, S, 1]

输出 dtype：
  grad_x       = gradOutput.dtype                    // 与输入同 dtype
  grad_weight  = DT_FLOAT
```

### 6.6 可选输入输出的耦合关系

| 场景                                  | weight (in[2]) | grad_weight (out[1]) | 备注                                               |
| --------------------------------------- | ---------------------------- | ------------------------------ | ---------------------------------------------------- |
| 前向未使用权重                  | 不连接                     | 不连接                       | grad_weight 路径整体编译期剪枝；UB 占用更小                 |
| 前向使用权重，反向需要 gradWeight       | 连接                       | 连接                         | 主流训练路径；需同时提供 yOrigin                                       |
| 前向使用权重，反向丢弃 gradWeight       | 连接                       | 不连接                       | 罕见（如冻结 router），允许；kernel 跳过 grad_weight reduce |
| 前向未使用，反向却连了 grad_weight | -                          | -                            | IR/InferShape 校验直接报错 PARAM_INVALID     |

### 6.7 动态 shape 支持

* 前导维度（T 或 B×S）允许动态 `-1`，与前向 Tiling 保持完全一致的切分策略。
* `H = x.shape[-1] / 2` 维度要求**编译期已知**（决定 `num_block_h`、`blk_h`、`SPLIT_HIDDEN` 等 TilingKey 维度）。

### 6.8 与 ACLNN 形参的完整映射

| ACLNN 形参                     | IR 槽位                    | 备注                                                            |
| -------------------------------- | ---------------------------- | ----------------------------------------------------------------- |
| gradOutput               | in[0] grad_output    | -                                                               |
| x                        | in[1] x              | -                                                               |
| weightOptional           | in[2] weight   | nullptr → 不连接输入边                                         |
| yOrigin                  | in[3] yOrigin        | nullptr → 不连接输入边；计算 gradWeight 时必须与 weightOptional 同时提供 |
| groupIndexOptional       | in[4] group_index   | nullptr → 不连接输入边                                         |
| clampLimitOptional       | attr[clamp_limit]    | aclScalar 在算子图中下沉为属性                                  |
| gradX                    | out[0] grad_x        | -                                                               |
| gradWeightOptional       | out[1] grad_weight | nullptr → 不连接输出边；与 weightOptional + yOrigin 必须共存或共不连 |

## 7 性能要求（可选）

* **利用率**： Vector ≥ 65%，HBM 带宽 ≥ 75%（`T ≥ 2048, H ≥ 2048`）。
* **延迟**：相比 "PyTorch autograd 重算 silu + mul + clamp_backward + sum" 串行实现加速 ≥ 1.5×。
* **性能基线**：与 MoeSwiGLUQuant 前向 1:1 对齐，反向单核耗时 ≤ 1.2 × 前向。

## 8 约束与要求

### 8.1 计算约束

* `s = σ(g̃)` 在反向中必须以 FP32 重算，禁止在 BF16 上计算 `silu'`，否则 `silu'` 在 `g̃ ≈ 0` 时精度急剧下降。
* `gradWeightOptional` 沿 hidden 维 reduce，若启用多核 hidden 切分（`num_block_h > 1`），需通过 workspace + 二阶段 reduce 完成跨核累加（确定性路径），或退化为 AtomicAdd 路径（非确定性）。
* mask `I(g < c)`、`I(-c < u < c)` 在边界 `g == c`、`u == ±c` 处取开区间语义（梯度在边界处为零）。

### 8.2 资源约束

* 单核 UB 占用 ≤ 248 KB。
* 当启用 hidden 切分且 `weightOptional != nullptr` 时需要 workspace：`workspace_size = numCtas × T × sizeof(float)`（用于 grad_weight 的二阶段 reduce），或退化为 AtomicAdd 路径（无 workspace，但有原子开销）。
* 输出按 32B 对齐。

### 8.3 确定性计算

* **默认支持确定性计算**：hidden 切分 + AtomicAdd 路径下 `gradWeightOptional` 累加顺序非确定，默认通过 workspace + 二阶段 reduce 实现确定性。
* 当 `num_block_h == 1`（hidden 不切核）时天然确定，二阶段不启用。
* 确定性路径多一次 GM 往返，性能下降约 5%~10%。
* 确定性路径无精度损失。

### 8.4 特殊约束

* 调用方需保证 `gradOutput` 已由 `y_fp8` 与 `y_sf` dequant 得到（或直接传 `y_bf16` 对应的梯度），本算子不参与 dequant。
* 当前向 `clampLimitOptional` 在数值上等于 0 时整层梯度为 0（gate 被钳到 ≤0 即 silu 输出 ≤0），算子仍按公式计算，不做短路。