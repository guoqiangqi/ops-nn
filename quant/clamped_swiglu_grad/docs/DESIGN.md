# ClampedSwigluGrad 算子详细设计文档

## 1 基本信息

| 项目 | 值 |
|------|---|
| 算子名称 | ClampedSwigluGrad |
| 芯片号 | Ascend910PR, Ascend950DT |
| 目标架构 | DAV_3510 (arch35) |
| 算子类别 | elementwise 梯度算子（含可选 Reduction，2-3维shape支持） |
| 编程框架 | RegBase / MicroAPI（arch35 SIMT 向量编程模型） |
| 技术路线决策 | 目标架构 DAV_3510 (arch35) → 全部走 RegBase 路线，使用 `__VEC_SCOPE__` + `MicroAPI::RegTensor` + `MicroAPI::*` 寄存器级计算；不使用 MemBase/SIMD 高层 API |

## 2 参数规格

| 参数 | 类型 | 必选/可选 | shape | dtype | 说明 |
|------|------|----------|-------|-------|------|
| gradOutput | aclTensor* | 必选输入 | [T, H] 或 [B, S, H] | BF16/FP16/FP32 | 上游梯度，dtype须与x一致 |
| x | aclTensor* | 必选输入 | [T, 2H] 或 [B, S, 2H] | BF16/FP16/FP32 | 前向输入，包含gate和up分支 |
| weight | aclTensor* | 可选输入 | [T, 1] 或 [B, S, 1] | FP32 | MoE路由权重；缺省视作全1 |
| yOrigin | aclTensor* | 可选输入 | [T, H] 或 [B, S, H] | 同gradOutput dtype | 前向输出y；weight提供时必须同时提供yOrigin才能计算gradWeight |
| groupIndex | aclTensor* | 可选输入 | [G] | INT64 | 各分组token/batch数量索引；缺省视作全部行有效 |
| clampLimit | float | 可选属性 | - | FP32 | 截断门限标量（非aclScalar）；缺省时禁用clamp（等价c=+∞） |
| gradX | aclTensor* | 必选输出 | [T, 2H] 或 [B, S, 2H] | 同gradOutput/x dtype | x的梯度 |
| gradWeight | aclTensor* | 可选输出 | [T, 1] 或 [B, S, 1] | FP32 | weight的梯度；仅weight不为空且yOrigin同时提供时计算 |

> **约束**：weight 和 yOrigin 必须同时提供才能计算 gradWeight。仅提供 weight 而无 yOrigin 时，gradWeight 输出全零。

> **GE IR 原型定义差异标注**（来源：`docs/GE IR原型定义-SwigluGroupQuant.xlsx`）：
>
> | 字段 | GE IR xlsx | aclnn 文档（权威） | 差异说明 |
> |------|-----------|-------------------|---------|
> | weight shape | `(T,H);(B,S,H)` | `(T,1);(B,S,1)` | **GE IR 错误**：前向 ClampedSwiglu 定义 weight 为 `(T,1)`，反向却写 `(T,H)`，前后不一致。aclnn 前后一致取 `(T,1)` |
> | y_origin shape | `(G,)` | `(T,H);(B,S,H)` | **GE IR 笔误**：y_origin 是前向输出 y，shape 应为 `(T,H)`，不可能只有 G 个元素。`(G,)` 是误抄了 group_Index 的 shape |
> | group_Index 命名 | `group_Index`（大写I） | `groupIndex`（camelCase） | GE IR 用 snake_case+大写I，aclnn 用 camelCase，各自语境下正确。前向定义用 `group_index`（小写i），反向用 `group_Index`（大写I），前后命名不一致 |
>
> **决策**：以 aclnn 文档为准。GE IR 中的 shape 差异视为定义错误，不采纳。

## 3 梯度公式

### 3.1 前向分解（F0–F7）

设 `x ∈ R^{T × 2H}`（2D）或 `x ∈ R^{B × S × 2H}`（3D），按通道方向劈半得到 `g, u ∈ R^{T × H}` 或 `R^{B × S × H}`。可选标量 `c = clampLimit > 0`，可选权重 `w ∈ R^{T × 1}` 或 `R^{B × S × 1}`，可选分组索引 `groupIndex ∈ R^{G}` (INT64)。

| 编号 | 操作            | 表达式                               | 备注                           |
| ---- | ----------------- | -------------------------------------- | ------------------------------ |
| F0   | group_index mask  | m_r = I(r < trunc), trunc = Σ groupIndex[g] for g=0..G-1 | 可选，缺省 m_r≡1 |
| F1   | gate 单侧 clamp  | g̃ = min(c, g)              | 仅上侧                |
| F2   | up 双侧 clip     | ũ = clip(u, −c, c)   | 双侧                  |
| F3   | sigmoid          | s = σ(g̃) = 1/(1+e^{−g̃}) |            |
| F4   | silu             | f = silu(g̃) = g̃ · s |            |
| F5   | 与 up 相乘       | p = f · ũ               |                                |
| F6   | 乘 weight        | y = p · w_t                     | w 缺省时 w_t = 1           |
| F7   | 量化             | y_fp8 = Q(y)                      | STE 透传，反向不感知           |

### 3.2 指示函数（开区间约定）

- **m_{x0} = I(x0 < c)** — gate mask，开区间约定（x0 = c 时 m_{x0} = 0），与远程 aclnn 文档对齐
- **m_{x1} = I(-c < x1 < c)** — up mask，开区间约定（x1 = ±c 时 m_{x1} = 0），严格双边不等式
- **m_r = I(r < trunc)** — groupIndex mask，trunc = Σ groupIndex[g] for g=0..G-1

**clamp 缺省退化**：clampLimit 未传入时，等价 c = +∞，m_{x0} ≡ 1, m_{x1} ≡ 1。整个 mask 子图通过 `if constexpr(HAS_CLAMP)` 编译期剪枝，不应残留任何 CompareScalar 调用。

### 3.3 SiLU 导数数值改写

直接计算 silu'(g̃) = s · (1 + g̃ · (1−s)) 在 g̃ → +∞ 时会出现 ∞·0。改写为：

```
silu'(g̃) = s + f − f · s,    f = silu(g̃) = g̃ · s
```

`f` 已在 du、dw 中算出，可零成本复用；该式只含 s, f 的有界乘加，FP32 下无溢出风险。

### 3.4 梯度公式（链式法则）

**(a) dg — 穿过 F0 → F1 → F3 → F4 → F5 → F6**

```
dg = grad_output · silu'(g̃) · ũ · w_t · m_{x0} · m_r
```

**(b) du — 穿过 F0 → F2 → F5 → F6**

```
du = grad_output · f · w_t · m_{x1} · m_r
```

**(c) grad_weight — 仅穿过 F6，沿 hidden 维 reduce**

```
grad_weight = Σ(grad_output · y_origin)   along hidden dimension
```

**关键**：grad_weight 使用 y_origin 而非 f·ũ。当 weight 提供时，必须同时提供 yOrigin 才能计算 gradWeight；否则 gradWeight 输出全零。

**(d) 拼回 gradX**

```
gradX[:, :H]  = dg
gradX[:, H:]  = du
```

**(e) weight 为空时（w_t = 1）**

```
dg = grad_output · silu'(g̃) · ũ · m_{x0} · m_r
du = grad_output · f · m_{x1} · m_r
grad_weight 不计算
```

### 3.5 yOrigin 依赖说明

**关键变更**：yOrigin 在新公式中不再是可选优化路径，而是 gradWeight 计算的必要输入。当 weight 提供时，必须同时提供 yOrigin 才能计算 gradWeight：

```
grad_weight = Σ(grad_output · y_origin)   along hidden dimension
```

**约束**："weight提供时，必须同时提供yOrigin才能计算gradWeight"。仅提供 weight 而无 yOrigin 时，gradWeight 输出全零。

**yOrigin 对 dg/du 的优化**：yOrigin 不为空时，从 yOrigin 可恢复部分中间值（如 f = silu(g̃)），但仍需 g̃、ũ、m_{x0}、m_{x1}、m_r，这些仍需从 x 重算。当前迭代暂不启用 yOrigin 优化路径（dg/du 计算），留待迭代四通过 `if constexpr(HAS_Y_ORIGIN)` 编译期控制。v1 设计中 yOrigin 传入但仅用于 gradWeight 计算。

### 3.6 groupIndex 场景

groupIndex 是 `[G]` INT64 张量，G 为分组数量。trunc = Σ groupIndex[g] for g=0..G-1。仅处理前 trunc 行（m_r = I(r < trunc) = 1），其余行 gradX 梯度为 0（m_r = 0）。

**Kernel 行为**：
- 在运行时从 GM 读取 groupIndex 张量，逐元素累加计算 trunc 值
- `trunc = min(trunc, totalRows)` — 保守截断
- 行 0..trunc-1 为有效行（m_r=1，确定性计算）
- 行 trunc..totalRows-1 为无效行（gradX/gradWeight 梯度为零，**非确定性**）

**groupIndex 缺省**：未传入时，m_r ≡ 1，所有行均为有效行，全部确定性计算。

### 3.7 易错点小结

| 项                | 错误写法                | 正确写法            | 原因                                                    |
| ------------------- | ------------------------- | --------------------- | --------------------------------------------------------- |
| gate mask         | I(x0 > c) 或 I(x0 ≤ c)  | I(x0 < c) | 开区间约定，与远程aclnn文档对齐；x0=c时m_{x0}=0         |
| up mask           | I(|x1| ≤ c)              | I(-c < x1 < c) | 开区间约定，严格双边不等式；x1=±c时m_{x1}=0             |
| silu / silu' 入参 | silu(g)           | silu(g̃)     | 链式法则截断在 g̃ = min(c, g) 之后               |
| gradWeight 公式   | Σ(grad_output · f · ũ)  | Σ(grad_output · y_origin) | 新公式使用 yOrigin，不再用 f·ũ              |
| gradWeight 依赖   | 仅提供 weight            | weight + yOrigin 必须同时提供 | weight提供时yOrigin必须存在才能计算gradWeight |
| gradWeight mask   | 顺手加 m_{x0}/m_{x1}    | 无 mask             | F6 与 clamp 无关；clip 的饱和效应已经体现在 ũ 里 |
| silu' 数值        | s · (1 + g̃ · (1−s)) | s + f − f · s  | 避免 +∞ · 0 与 FP32 上溢                          |
| mask 计算 dtype   | BF16 直接比较           | Cast 到 FP32 后比较 | BF16 边界抖动会破坏与远程文档的位级一致                |

---

## 4 Kernel 类设计

### 4.1 多个 Kernel 类的划分方案

本算子采用**单一 Kernel 类 + 多模板参数**方案，不拆分多个独立 Kernel 类。原因：

1. 梯度公式链路紧密耦合（dg 需要 f 和 ũ，du 需要 f，dw 需要 f 和 ũ），拆分为独立 Kernel 会增加 GM 往返和中间结果存储开销。
2. 可选参数组合通过 `if constexpr` 编译期剪枝，零运行时开销，不同组合实例化出不同二进制。
3. 单 Kernel 内完成全链路计算，符合融合反向算子设计目标。

可选参数组合矩阵如下：

| 组合维度 | 编译期模板参数 | 取值 | 影响范围 |
|---------|-------------|------|---------|
| 有/无 clamp | `HAS_CLAMP` | 0/1 | mask 子图 (m_{x0}, m_{x1})、MicroAPI::Mins/Maxs/Compare 调用 |
| 有/无 weight | `HAS_TOPK_WEIGHT` | 0/1 | w_t broadcast、gradWeight_buf 计算、MicroAPI::ReduceSum、gradWeightOut Queue |
| 有/无 groupIndex | `HAS_GROUP_INDEX` | 0/1 | m_r mask、trunc 截断 |
| 有/无 yOrigin | `HAS_Y_ORIGIN` | 0/1 | v1 仅用于 gradWeight 计算；后续迭代扩展到 dg/du 优化 |

> **注**：v1 迭代使用前 3 个模板参数（3 × 2³ = 24 种组合），HAS_Y_ORIGIN 留待迭代四启用后扩展为 3 × 2⁴ = 48 种组合。但 v1 中 HAS_Y_ORIGIN 仅影响 gradWeight 是否使用 yOrigin 计算，不影响 dg/du 路径。

### 4.2 模板参数设计

```cpp
template <typename inType, uint64_t HAS_CLAMP, uint64_t HAS_TOPK_WEIGHT, uint64_t HAS_GROUP_INDEX>
class ClampedSwigluGradBase {
    // ...
};
```

| 模板参数 | 类型 | 取值范围 | 语义 |
|---------|------|---------|------|
| `inType` | typename | bfloat16_t / half / float | 输入 dtype，由 ASCENDC_TPL_DATATYPE_SEL 从 input[0] dtype 推导 |
| `HAS_CLAMP` | uint64_t | 0 或 1 | 1=启用 clamp mask 子图 (F1/F2)；0=编译期剪枝，m_{x0}≡1, m_{x1}≡1 |
| `HAS_TOPK_WEIGHT` | uint64_t | 0 或 1 | 1=启用 w_t broadcast + gradWeight 计算；0=编译期剪枝，w_t≡1 |
| `HAS_GROUP_INDEX` | uint64_t | 0 或 1 | 1=启用 m_r mask + trunc 过滤；0=编译期剪枝，m_r≡1 |

> **HAS_Y_ORIGIN 扩展计划**：迭代四将添加 `uint64_t HAS_Y_ORIGIN` 参数。当 `HAS_Y_ORIGIN=1` 时，从 yOrigin 恢复 f = silu(g̃)，跳过步骤 D 中的 `f = g̃ · s` 计算，节省 1 次 Mul + UB 中 f 的存储（直接从 yOrigin Cast 得到 f）。v1 中 HAS_Y_ORIGIN 仅影响 gradWeight 计算路径：gradWeight = Σ(grad_output · y_origin)。

### 4.3 Kernel 类架构（RegBase / MicroAPI 模式）

```cpp
template <typename inType, uint64_t HC, uint64_t HTK, uint64_t HGI>
class ClampedSwigluGradBase {
    TPipe* pPipe_;
    GlobalTensor<inType> dyGm_;       // aclnn: gradOutput
    GlobalTensor<inType> xGm_;
    GlobalTensor<inType> dxOutGm_;    // aclnn: gradX
    GlobalTensor<float>  weightGm_;   // aclnn: weight (was topkWeightOptional)
    GlobalTensor<inType> yOriginGm_;
    GlobalTensor<float>  gradWeightGm_;  // aclnn: gradWeight (was dTopWeightsOutOptional)
    GlobalTensor<int64_t> groupIndexGm_;  // aclnn: groupIndex (was availTokenOptional, INT64)

    TQue<QuePosition::VECIN,  2> dyQ_;      // DB=2, aclnn: gradOutput
    TQue<QuePosition::VECIN,  2> xQ_;       // DB=2
    TQue<QuePosition::VECIN,  1> weightQ_;  // DB=1 (only HTK=1), aclnn: weight
    TQue<QuePosition::VECIN,  1> yOriginQ_; // DB=1 (only when needed for gradWeight)
    TQue<QuePosition::VECOUT, 1> dxOutQ_;   // aclnn: gradX
    TQue<QuePosition::VECOUT, 1> gradWeightOutQ_;  // only HTK=1, aclnn: gradWeight

    TBuf<QuePosition::VECCALC> dyF32Buf_;
    TBuf<QuePosition::VECCALC> xF32Buf_;    // Cast target, reused after split
    TBuf<QuePosition::VECCALC> tmp1Buf_;    // g̃ → f → dg lifecycle
    TBuf<QuePosition::VECCALC> tmp2Buf_;    // ũ → du lifecycle
    TBuf<QuePosition::VECCALC> tmp3Buf_;    // multi-sub-area buffer

    // Derived params
    int64_t H_, dim2H_, HA_, dim2HA_;
    int64_t bOff_, bLen_;
    int64_t trunc_;     // = Σ groupIndex[g] for g=0..G-1 (replaces realBs)
    float c_;           // clampLimit scalar (replaces clampValue)
    const ClampedSwigluGradTilingData* td_;

public:
    __aicore__ inline ClampedSwigluGradBase(TPipe* pipe) : pPipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR x, GM_ADDR weight,
                                GM_ADDR yOrigin, GM_ADDR groupIndex,
                                float clampLimit,
                                GM_ADDR gradX, GM_ADDR gradWeight,
                                GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();
};
```

**RegBase 关键特征**：

1. **`__VEC_SCOPE__` 计算区域**：所有 FP32 寄存器计算封装在 `__VEC_SCOPE__ { ... }` 块内，声明 `RegTensor<float>` / `MaskReg`，使用 `MicroAPI::DataCopy/Cast/Mul/Add/Sub/Div/Mins/Maxs/Exp/Duplicate/Compare/ReduceSum` 等寄存器级 API。
2. **`__local_mem__` 地址传递**：UB 中的 LocalTensor 通过 `GetPhyAddr()` 获取 `__local_mem__ T*` 地址，传给 MicroAPI::DataCopy 做寄存器↔UB 搬运。
3. **VL-based 循环**：`VL = VECTOR_REG_WIDTH / sizeof(float) = 64`，内层循环 `vfLoop = (calCount + VL - 1) / VL`，`UpdateMask` 处理尾部。
4. **`SetFloatOverflowModeForRegbase()`**：Init 首行调用，`.cpp` 中 save/restore overflow mode。

### 4.4 Kernel 入口函数（.cpp）

```cpp
template <uint64_t HC, uint64_t HTK, uint64_t HGI, typename inType>
__global__ __aicore__ void clamped_swiglu_grad(
    GM_ADDR gradOutput,       // aclnn: gradOutput (was dy)
    GM_ADDR x,
    GM_ADDR weight,           // aclnn: weight (was topkWeightOptional)
    GM_ADDR yOrigin,
    GM_ADDR groupIndex,       // aclnn: groupIndex (was availTokenOptional)
    float clampLimit,         // aclnn: clampLimit scalar (was aclScalar* clampValueOptional)
    GM_ADDR gradX,            // aclnn: gradX (was dxOut)
    GM_ADDR gradWeight,       // aclnn: gradWeight (was dTopWeightsOutOptional)
    GM_ADDR workspace, GM_ADDR tiling)
{
    #if (__NPU_ARCH__ == 3510)
        int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    #endif

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tData, tiling);
    const ClampedSwigluGradTilingData* __restrict td = &tData;

    if (td->totalRows == 0) { return; }

    ClampedSwigluGradBase<inType, HC, HTK, HGI> op(&pipe);
    op.Init(gradOutput, x, weight, yOrigin, groupIndex,
            clampLimit,
            gradX, gradWeight, workspace, tiling);
    op.Process();

    #if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
    #endif
}
```

**模板 dispatch**：由 ASCENDC_TPL_SEL 在 tiling.cpp 中生成 tilingKey，.cpp 通过 `GET_TPL_TILING_KEY` 解码后 `if constexpr` 选择对应的模板参数组合实例化 Kernel。具体实现在 `clamped_swiglu_grad_tiling_key.h` 中定义。

### 4.5 GM_ADDR 参数列表

与 aclnn 接口定义对齐，9 个 GM_ADDR 参数 + 1 个 float scalar：

| GM_ADDR | IR槽位 | 对应ACLNN形参 | Kernel中的GlobalTensor | 条件 |
|---------|--------|-------------|----------------------|------|
| gradOutput | in[0] | gradOutput | `dyGm_` | 始终 |
| x | in[1] | x | `xGm_` | 始终 |
| weight | in[2] | weight | `weightGm_` | `HAS_TOPK_WEIGHT=1` |
| yOrigin | in[3] | yOrigin | `yOriginGm_` | weight提供时必须同时提供（gradWeight依赖） |
| groupIndex | in[4] | groupIndex | `groupIndexGm_` | `HAS_GROUP_INDEX=1` |
| clampLimit | - (float scalar) | clampLimit | 存入 `c_` 成员变量 | `HAS_CLAMP=1` 时有效值；否则 c_=+∞ |
| gradX | out[0] | gradX | `dxOutGm_` | 始终 |
| gradWeight | out[1] | gradWeight | `gradWeightGm_` | `HAS_TOPK_WEIGHT=1` |
| workspace | - | workspace | v1 不使用（splitHidden=0） | splitHidden=1 时使用 |
| tiling | - | tiling | TilingData解析 | 始终 |

---

## 5 Tiling 详细设计

### 5.1 TilingData 结构体完整定义

采用**plain C++ struct**（与 RegBase 实践一致），仅包含 kernel 运行时必需的字段。编译期模板参数（hasClamp/isWeight/isYOrigin/isGroupIndex/schMode）已通过 `ASCENDC_TPL_UINT_SEL` 编码到 tiling key，无需在 struct 中冗余存储。可推导字段（dim2H=2H, ubMaxPair=blkH, totalElements=T×2H, ubFactor=blkH×HA）由 kernel 自行计算。

```cpp
#pragma pack(push, 8)
struct ClampedSwigluGradTilingData {
    int64_t coreNumAll;     // 总 AIV 核数
    int64_t totalRows;      // T — 乘积后总行数
    int64_t H;              // H — gradOutput.shape 最后一维
    int64_t blkH;           // UB tile 行数（AlignUp 到 8）
    int64_t splitHidden;    // 0=不切hidden；1=切hidden
    float   clampLimit;     // c — clamp 标量值（0.0f 表示无 clamp）
    int64_t blockFactor;    // 每核行数 ceilDiv(T, coreNum) align到blkH
    int64_t groupIndexG;    // G — groupIndex 张量元素个数（仅 isGroupIndex=1 时有效）
    int64_t ubChunkH;       // splitHidden=1 时每 chunk 的 H 对齐行数
    int64_t numChunksPerRow;// splitHidden=1 时每行的 chunk 数
};
#pragma pack(pop)
```

| 字段 | 含义 | 来源 |
|------|------|------|
| coreNumAll | AIV 核数 | `PlatformAscendC::GetCoreNumAiv()` |
| totalRows | x 总行数 | `gert::Shape::GetDim(0)` |
| H | gradOutput 最后一维 | `gert::Shape::GetDim(-1)` |
| blkH | UB tile 行数 | 由 UB 预算公式计算（见 §5.4） |
| splitHidden | hidden 切分 | UB 预算判定 |
| clampLimit | clamp 标量 | aclnn float 参数 |
| blockFactor | 每核行数 | ceilDiv(totalRows, coreNumAll) 向 blkH 对齐 |
| groupIndexG | groupIndex 元素数 | `GetInputShape(4)->GetShapeSize()` |
| ubChunkH | chunk H 行数 | UB 预算公式（仅 splitHidden=1 时非默认值） |
| numChunksPerRow | chunk 数 | ceilDiv(HA, ubChunkH)（仅 splitHidden=1 时非 1） |

**已移除的冗余字段**（由编译期模板参数或 kernel 自行推导替代）：

| 移除字段 | 原含义 | 替代方案 |
|---------|--------|---------|
| dim2H | x 最后一维 2H | kernel: `H_ * 2` |
| isWeight | weight 是否传入 | 编译期: `ASCENDC_TPL_UINT_SEL(isWeight)` |
| isYOrigin | yOrigin 是否传入 | 编译期: `ASCENDC_TPL_UINT_SEL(isYOrigin)` |
| isGroupIndex | groupIndex 是否传入 | 编译期: `ASCENDC_TPL_UINT_SEL(isGroupIndex)` |
| hasClamp | clamp 是否启用 | 编译期: `ASCENDC_TPL_UINT_SEL(hasClamp)` |
| ubMaxPair | UB tile 最大行数 | = blkH, kernel 直接用 blkH |
| totalElements | T × 2H | kernel 不需要, 可推导 |
| ubFactor | tile FP32 元素数 | = blkH × HA, kernel 自行计算 |
| availTokenRows | 可用行数 | = totalRows, 未被 kernel 使用 |
| isSimt | SIMT/RegBase 路径 | = schMode, 编译期: `ASCENDC_TPL_UINT_SEL(schMode)` |

**TilingData 拷入方式**（tiling.cpp）：

```cpp
ClampedSwigluGradTilingData tilingData_;
// ... fill tilingData_ fields ...
errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(),
                       context_->GetRawTilingData()->GetCapacity(),
                       &tilingData_, sizeof(ClampedSwigluGradTilingData));
context_->GetRawTilingData()->SetDataSize(sizeof(ClampedSwigluGradTilingData));
```

**Kernel 侧读取方式**：

```cpp
REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);
GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tData, tiling);
const ClampedSwigluGradTilingData* __restrict td_ = &tData;
```

### 5.2 Tiling Key 编码方案

使用 **ASCENDC_TPL_SEL_PARAM** 模式，定义在 `op_kernel/arch35/clamped_swiglu_grad_tiling_key.h`：

```cpp
ASCENDC_TPL_ARGS_DECL(
    ClampedSwigluGrad,
    ASCENDC_TPL_UINT_DECL(hasClamp,       1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(isWeight,   1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(isGroupIndex,   1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_DATATYPE_DECL(dType, C_DT_BF16, C_DT_FLOAT16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(..., ASCENDC_TPL_DATATYPE_SEL(dType, C_DT_BF16)),
    ASCENDC_TPL_ARGS_SEL(..., ASCENDC_TPL_DATATYPE_SEL(dType, C_DT_FLOAT16)),
    ASCENDC_TPL_ARGS_SEL(..., ASCENDC_TPL_DATATYPE_SEL(dType, C_DT_FLOAT)));
```

| 选择维度 | 参数 | 值域 | 说明 |
|---------|------|------|------|
| hasClamp | `uint64_t` | 0, 1 | 控制 HAS_CLAMP 模板参数 |
| isWeight | `uint64_t` | 0, 1 | 控制 HAS_TOPK_WEIGHT 模板参数 |
| isGroupIndex | `uint64_t` | 0, 1 | 控制 HAS_GROUP_INDEX 模板参数 |
| dType | `typename` | bfloat16_t / half / float | 控制 inType 模板参数，从 input[0] dtype 推导 |

**总组合数**：3 dtype × 2³ bool = **24** 种二进制实例。

**tiling.cpp 中的 tilingKey 生成**：

```cpp
int64_t tilingKey = GET_TPL_TILING_KEY(
    static_cast<uint32_t>(hasClamp_),
    static_cast<uint32_t>(isWeight_),
    static_cast<uint32_t>(isGroupIndex_),
    gradOutputDtype_);
context->SetTilingKey(tilingKey);
```

> **迭代四扩展**：添加 isYOrigin 维度后变为 3 × 2⁴ = 48 种组合。

### 5.3 多核切分策略

#### 5.3.1 batch 切分（BS 切分，主策略）

**适用场景**：T ≥ coreNumAll（主流训练场景，行数远大于核数）

**算法**：

```
1. rFB = ceilDiv(totalRows, coreNumAll)        // 每核基础行数
2. rFB = ceilDiv(rFB, blkH) × blkH            // 向 blkH 对齐
3. usedCoreNum = ceilDiv(totalRows, rFB)       // 实际使用核数
4. blockIdx 处理行范围: [blockIdx × rFB, min((blockIdx+1) × rFB, totalRows))
```

| 核 | 行范围 | 实际行数 |
|----|--------|---------|
| 0 | [0, rFB) | rFB 或 totalRows |
| 1 | [rFB, 2×rFB) | rFB 或剩余 |
| ... | ... | ... |
| usedCoreNum-1 | [...] | ≤ rFB |

**SetBlockDim(usedCoreNum)** — 未分配行的核在 `Process()` 中因 `bLen_ ≤ 0` 直接 return。

#### 5.3.2 hidden 切分（H 切分，辅助策略）

**适用场景**：T 很小（如 T=1~4）但 H 很大（如 H≥8192），BS 切分无法充分利用多核。

**v1.1 状态**：`splitHidden = 1` 已实现 chunk 模式，但 **hidden切分（num_block_h > 1）未实现**。当前 chunk 模式每核处理整行所有 chunks，不需要 workspace。

**设计方案（预留，未来迭代）**：

```
1. num_block_h = ceilDiv(H, hBlkSize)          // hidden 维切分块数
2. 每核处理 (T, hBlkSize) 子块
3. dg/du 子块独立计算，拼回时需要跨核收集
4. dw reduce: 需 workspace 二阶段累加
   workspace_size = numCtas × T × sizeof(float)
5. TilingData 新增字段: num_block_h, hBlkSize, hBlkOffset
```

#### 5.3.3 pair 切分（UB tile 切分）

每个核内部按 blkH 行逐 tile 处理 UB：

```
1. loops = ceilDiv(effLen, blkH)               // effLen = min(bLen, trunc - bOff)
2. for li = 0..loops-1:
     rows = (li == loops-1) ? (effLen - li×blkH) : blkH
     rowsA = AlignUp(rows, 8)                  // FP32 向量对齐
     // UB buffer 按 rowsA 分配，实际计算按 rows×H 元素
```

#### 5.3.4 SIMT/SIMD 双路分发（schMode）

反向梯度算子的 dg/du 计算不需要量化（无 ReduceMax/absmax/scale 步骤），属于纯 elementwise 梯度计算，因此可以根据 H 大小选择不同路径。

**设计动机**：

| 场景 | H 大小 | SIMD 效率 | SIMT 优势 |
|------|--------|-----------|-----------|
| H ≥ VL/2 (≥32) | 充分填充向量寄存器 | 高（每周期处理 VL=64 FP32 元素） | 无 |
| H < VL/2 (<32) | 向量寄存器利用率低，UpdateMask 大量屏蔽 | 低（有效元素 < VL/2） | 高（每线程独立处理 scalar，无需 mask） |
| T < coreNum/2 | 行数不足以填满半数核 | 低（大量核空转） | 高（按线程粒度分配，无空转） |

**分发条件**（tiling.cpp 中 CalcTilingStrategy）：

```
constexpr int64_t VL_FP32_ARCH35 = 64;  // arch35 FP32 向量长度
schMode = ((totalRows < coreNumAll / 2) || (H < VL_FP32_ARCH35 / 2))
           ? TPL_SIMT_KERNEL   // 1: SIMT scalar 路径
           : TPL_REGBASE_KERNEL; // 0: RegBase SIMD 路径
```

即：**行数不足半数核** 或 **H 维度不足半向量长度** → SIMT；否则 → RegBase SIMD。

**两条路径对比**：

| 特性 | RegBase SIMD (`__simd_vf__`) | SIMT VF (`__simt_vf__`) |
|------|------------------------------|--------------------------|
| 计算模型 | `ProcessRowVf`: 寄存器级向量融合（VL 循环 + UpdateMask） | `ComputeGradSimt`: 每 SIMT 线程 scalar 计算 |
| H 对齐要求 | 需要 `AlignUp(H, 8)` + UpdateMask 处理非对齐尾块 | 无对齐要求，逐元素处理 |
| UB 依赖 | 必须整行搬入 UB（dyQ/xQ/dxOutQ/yOriginQ + VECCALC buf） | 无 UB 约束，直接从 GM 读 |
| DwAccum | `__simd_callee__ DwAccum/DwAccumYOrigin`，寄存器级累加 + ReduceSum | `__simt_callee__ SimtDwAccum`，每线程 scalar 累加 |
| groupIndex | `if constexpr(HAT)` 编译时裁剪 m_r mask | `if constexpr(IS_GROUP_INDEX)` runtime trunc 计算 |
| yOrigin | `if constexpr(HYO)` 编译时选择 DwAccum 路径 | runtime `yOriginAddr != nullptr` 判断 |
| splitHidden | 支持（chunk 模式处理超长 H） | 不需要（无 UB 约束） |
| 多核切分 | 行均分，blkH 行/tile/核 | 行均分，每核处理 `rFB` 行，线程 stride-loop |

**HYO（HAS_Y_ORIGIN）在两条路径的实现差异**：

| 路径 | HYO 实现 | 原因 |
|------|----------|------|
| RegBase | 模板参数 `HYO`，`if constexpr(HYO)` 编译时裁剪 | RegBase 的 `ProcessRowVf` 是 `__simd_vf__`，需要编译时确定 DwAccum 路径 |
| SIMT | runtime `yOriginAddr != nullptr` 判断，`SimtDwAccum(dy, yo)` | SIMT 的 `ComputeGradSimt` 是 `__simt_vf__`，runtime 判断即可；HYO 不作为模板参数是为了避免 bisheng bf16 编译器在实例化新的 `__simt_callee__` 时崩溃 |

> 注：SIMT 路径不将 HYO 作为模板参数是经过验证的决策。实测表明，SIMT kernel 新增 `HAS_Y_ORIGIN` 模板参数会引入 `SimtDwAccumRecompute` `__simt_callee__` 函数，导致 bisheng 编译器在 BF16 模板实例化时发生 SIGSEGV（exit code 139）。因此 SIMT 使用 runtime null check，RegBase 使用编译时 `if constexpr`。

### 5.4 UB 空间预算与 ubMaxPair 计算

#### 5.4.1 UB 占用公式

设 `HA = AlignUp(H, 8)`，`dim2HA = 2 × HA`，`dt = sizeof(inType)`（BF16=2, FP16=2, FP32=4），`HC = HAS_CLAMP`，`HTK = HAS_TOPK_WEIGHT`，`HGI = HAS_GROUP_INDEX`。

**RegBase 模式下 UB 占用特征**：
- 输入输出仍使用 `TQue` + `LocalTensor` 做 GM↔UB搬运（DataCopyPad 高层 API）
- FP32 中间计算使用 `TBuf<VECCALC>` 分配 UB 空间，在 `__VEC_SCOPE__` 内通过 `GetPhyAddr()` 获取 `__local_mem__` 地址后做 `MicroAPI::DataCopy` 搬运到寄存器
- 寄存器计算不需要 UB 中间 buffer（直接在 RegTensor 上操作），但 sigmoid/silu'/mask 等中间值需要 UB 暂存以跨 VL 循环迭代复用

**tmp3 子区域布局单元数**：

```
tmp3Units = 3(base: s, du, scratch) + 2×HC(m_{x0}, m_{x1}) + 2×HTK(w_t, gradWeight_buf) + HGI(m_r)
```

| 路径 | tmp3Units | 子区域布局 |
|------|-----------|-----------|
| HC=0, HTK=0, HGI=0 | 3 | [s, du, scratch] |
| HC=1, HTK=0, HGI=0 | 5 | [s, du, m_{x0}, m_{x1}, scratch] |
| HC=0, HTK=1, HGI=0 | 5 | [s, du, w_t, gradWeight_buf, scratch] |
| HC=1, HTK=1, HGI=0 | 7 | [s, du, m_{x0}, m_{x1}, w_t, gradWeight_buf, scratch] |
| HC=1, HTK=1, HGI=1 | 8 | [s, du, m_{x0}, m_{x1}, w_t, gradWeight_buf, m_r, scratch] |

**单 tile（blkHA 行）总 UB 占用**：

```
TotalUB(blkHA) =
    dyQ   × 2 × blkHA × HA × dt       // VECIN, DB=2 (LocalTensor, DataCopyPad GM→UB) — aclnn: gradOutput
  + xQ    × 2 × blkHA × dim2HA × dt    // VECIN, DB=2
  + dxOutQ × 1 × blkHA × dim2HA × dt   // VECOUT, DB=1 (DataCopyPad UB→GM) — aclnn: gradX
  + dyF32  × 1 × blkHA × HA × 4        // VECCALC (__local_mem__ for MicroAPI load)
  + xF32   × 1 × blkHA × dim2HA × 4    // VECCALC (__local_mem__, reused after split)
  + tmp1   × 1 × blkHA × HA × 4        // VECCALC (g̃→f→dg)
  + tmp2   × 1 × blkHA × HA × 4        // VECCALC (ũ→du)
  + tmp3   × tmp3Units × blkHA × HA × 4 // VECCALC (multi-sub-area)
  + weightQ  × HTK × blkHA × 4         // VECIN, DB=1 — aclnn: weight
  + gradWeightOutQ × HTK × blkHA × 4   // VECOUT, DB=1 — aclnn: gradWeight
```

> **与 MemBase/SIMD 的差异**：MemBase 下 FP32 计算使用 `LocalTensor<float>` + 高层 AscendC API（Cast/Mul/Add），每步需要独立的 UB buffer。RegBase 下计算在 `RegTensor<float>` 上完成，只有需要跨 VL 迭代复用或跨步骤传递的中间值才需要 UB 暂存（tmp1/tmp2/tmp3 子区域），其余临时值（如 negGTilde、onesBuf）可在 scratch 区域中临时复用或完全在寄存器间周转（同一 `__VEC_SCOPE__` 内 RegTensor 可任意复用）。

**简化为每行字节开销**：

```
PerRowBytes =
    2×HA×dt + 2×dim2HA×dt + dim2HA×dt         // IO buffers (BF16: dt=2)
  + HA×4 + dim2HA×4 + HA×4 + HA×4             // FP32 UB buffers (__local_mem__)
  + tmp3Units×HA×4                              // tmp3
  + HTK×8                                       // weight/gradWeight per-row overhead
```

**具体数值示例（H=2048, HA=2048, BF16 dt=2）**：

| 路径 | tmp3Units | PerRowBytes | blkH=8 时 TotalUB |
|------|-----------|------------|-------------------|
| HC=0,HTK=0,HGI=0 | 3 | 88,192 B ≈ 86KB | 705KB |
| HC=1,HTK=0,HGI=0 | 5 | 104,448 B ≈ 102KB | 836KB |
| HC=1,HTK=1,HGI=1 | 8 | 128,000 B ≈ 125KB | 1024KB |

> **注**：arch35 UB 约 1.5MB，tiling 通过 `PlatformAscendC::GetCoreMemSize(UB)` 动态适配。

#### 5.4.2 blkH (ubMaxPair) 计算算法

```
1. ubAvailable = PlatformAscendC::GetCoreMemSize(UB)  // 平台提供
2. ubMargin = 8KB                                      // 保留队列管理开销
3. ubUsable = ubAvailable - ubMargin
4. topkOverhead = HTK × (2 × AlignUp(8,8) × 4)        // weightQ + gradWeightOutQ 每个 tile 的开销
5. ubUsable -= topkOverhead
6. blkH = floor(ubUsable / PerRowBytes)
7. blkH = floorAlign(blkH, 8)                          // 向 FP32_ALIGN=8 对齐
8. blkH = max(blkH, 8)                                 // 最少 8 行
9. blkH = min(blkH, totalRows)                         // 不超过总行数
10. blkH = floorAlign(blkH, 8)                         // 再次对齐
11. ubMaxPair = blkH
```

**极端情况处理**：
- `ubUsable ≤ PerRowBytes × 8`：强制 blkH=8，依赖 arch35 大 UB 承载
- `totalRows < 8`：blkH = AlignUp(totalRows, 8)，但仅处理 totalRows 行有效数据
- `totalRows == 0`：blkH=0，kernel 不执行

### 5.5 workspace 计算（dw 二阶段 reduce）

**v1.1 状态澄清**：当前 splitHidden=1 的 chunk 模式**不需要 workspace ReduceSum**。原因：
- 每核处理整行的所有 chunks（chunk 循环在核内串行），不存在跨核 partial sum 合并
- 每核完整计算 gradWeight[r] 并直接写入 GM，天然确定性
- workspace ReduceSum 预留给未来 **hidden 维切分**（num_block_h > 1）

**v1 状态**：`splitHidden = 0`，不使用 workspace。dw 的 ReduceSum 在单核内逐行完成，天然确定。

**未来迭代（hidden切分，num_block_h > 1）workspace 计算**：

```
workspace_size = usedCoreNum × totalRows × sizeof(float)
```

| 场景 | workspace 用途 | 大小 |
|------|---------------|------|
| splitHidden=0 | 不需要 | 0 |
| splitHidden=1, HTK=1 | 每核写入 partial gradWeight (T floats) → 第二次 kernel 全核 reduce | numCtas × T × 4 bytes |
| splitHidden=1, HTK=0 | 不需要（gradWeight 不计算） | 0 |

---

## 6 Buffer 规划详细设计

### 6.1 Queue/Buf 总览

| Queue/Buf | Position | DB数 | 元素类型 | 大小公式 | 用途 | RegBase 使用方式 |
|-----------|----------|------|---------|---------|------|----------------|
| dyQ | VECIN | 2 | inType | blkHA × HA × dt | gradOutput 输入拷入 | DataCopyPad GM→UB, `__local_mem__` addr for MicroAPI load |
| xQ | VECIN | 2 | inType | blkHA × dim2HA × dt | x 输入拷入 | 同 dyQ |
| weightQ | VECIN | 1 | float | blkHA × 4 | weight 输入拷入 | 同 dyQ [仅 HTK=1] |
| dxOutQ | VECOUT | 1 | inType | blkHA × dim2HA × dt | gradX 输出 | `__local_mem__` addr for MicroAPI store, DataCopyPad UB→GM |
| gradWeightOutQ | VECOUT | 1 | float | blkHA × 4 | gradWeight 输出 | 同 dxOutQ [仅 HTK=1] |
| dyF32 | VECCALC | — | float | blkHA × HA × 4 | gradOutput FP32 | `__local_mem__ float*` — MicroAPI::DataCopy load to RegTensor |
| xF32 | VECCALC | — | float | blkHA × dim2HA × 4 | x FP32 | `__local_mem__ float*` — MicroAPI load, split后可复用为 scratch |
| tmp1 | VECCALC | — | float | blkHA × HA × 4 | g̃ → f → dg | `__local_mem__ float*` — 跨步骤中间值暂存 |
| tmp2 | VECCALC | — | float | blkHA × HA × 4 | ũ → du | `__local_mem__ float*` — 跨步骤中间值暂存 |
| tmp3 | VECCALC | — | float | tmp3Units × blkHA × HA × 4 | 多子区域复用 | `__local_mem__ float*` — 子区域按偏移划分 |

**RegBase 数据搬运分层**：

```
GM ←→ UB:  DataCopyPad (高层 AscendC API, Queue 机制, 在 __VEC_SCOPE__ 外调用)
UB ←→ Reg: MicroAPI::DataCopy (__local_mem__ addr ↔ RegTensor, 在 __VEC_SCOPE__ 内调用)
Reg ←→ Reg: MicroAPI::Mul/Add/Sub/Div/Cast/Compare/... (寄存器间操作, 无 UB 交互)
```

### 6.2 __local_mem__ 地址获取与使用

RegBase 模式下，UB 中的 `LocalTensor` 通过 `GetPhyAddr()` 获取 `__local_mem__` 指针：

```cpp
// 在 __VEC_SCOPE__ 外获取 __local_mem__ 地址:
LocalTensor<float> dyF = dyF32Buf_.Get<float>();
__local_mem__ float* dyFAddr = (__local_mem__ float*)dyF.GetPhyAddr();

LocalTensor<float> tmp1F = tmp1Buf_.Get<float>();
__local_mem__ float* gTildeAddr = (__local_mem__ float*)tmp1F.GetPhyAddr();

// 带偏移的子区域地址 (tmp3):
LocalTensor<float> tmp3F = tmp3Buf_.Get<float>();
__local_mem__ float* sAddr       = (__local_mem__ float*)tmp3F.GetPhyAddr(0);
__local_mem__ float* duAddr      = (__local_mem__ float*)tmp3F.GetPhyAddr(cH * sizeof(float));
__local_mem__ float* mGAddr      = (__local_mem__ float*)tmp3F.GetPhyAddr(2 * cH * sizeof(float));
```

> **关键**：`GetPhyAddr()` 的偏移参数单位为**字节**（byte），不是元素数。`cH * sizeof(float)` 才是正确的字节偏移。

### 6.3 tmp3 子区域详细布局

tmp3 是一个大的 VECCALC TBuf，按字节偏移划分为多个子区域。每子区域大小 = cH × sizeof(float) = blkHA × HA × 4 字节。

```
tmp3 layout (字节偏移, 基于子区域大小 cHBytes = blkHA × HA × 4):

子区域          偧移(byte)                条件        内容                      生命周期
─────────────────────────────────────────────────────────────────────────────────
s              0                        始终        sigmoid(g̃) → silu'       步骤D→H (s被silu'覆写)
du             cHBytes                  始终        du = grad_output·f·w_t·m_{x1}·m_r    步骤G→J (J时拷到tmp2)
m_{x0}         2×cHBytes                HC=1        I(x0<c) mask              步骤B→I (I时乘入dg)
m_{x1}         3×cHBytes                HC=1        I(-c<x1<c) mask           步骤B→G (G时乘入du)
w_t            (2+2×HC)×cHBytes         HTK=1       weight broadcast          步骤E→I (乘入dg/du)
gradWeight_buf (2+2×HC+1)×cHBytes      HTK=1       grad_output·y_origin for ReduceSum  步骤F (reduce后释放)
m_r            (2+2×HC+2×HTK)×cHBytes  HGI=1       groupIndex mask           步骤B→I (乘入dg/du)
scratch        (2+2×HC+2×HTK+HGI)×cHBytes  始终    临时计算用                多步复用
```

**偏移量计算（字节）**：

```cpp
int64_t cHBytes = blkHA_ * HA_ * sizeof(float);
int64_t off_s       = 0;
int64_t off_du      = cHBytes;
int64_t off_mx0     = HC ? 2 * cHBytes : 0;
int64_t off_mx1     = HC ? 3 * cHBytes : 0;
int64_t off_wt      = HTK ? (2 + 2*HC) * cHBytes : 0;
int64_t off_gw      = HTK ? (2 + 2*HC + 1) * cHBytes : 0;
int64_t off_mr      = HGI ? (2 + 2*HC + 2*HTK) * cHBytes : 0;
int64_t off_scratch = (2 + 2*HC + 2*HTK + HGI) * cHBytes;
```

### 6.4 Buffer 生命周期与复用策略

#### 6.4.1 tmp1 生命周期

```
步骤A-C:  g̃ (gate clamp结果)   — 如果 HC=0 则 g̃ = g 原值
步骤D:    g̃ → f = g̃ · s       — MicroAPI::Mul 覆写, tmp1 变为 f
步骤I:    f → dg               — MicroAPI::Mul 覆写, tmp1 变为 dg
步骤K:    dg MicroAPI::Cast → dxOutQ[:,:H]
```

#### 6.4.2 tmp2 生命周期

```
步骤A-C:  ũ (up clip结果)      — 如果 HC=0 则 ũ = u 原值
步骤I:    ũ 乘入 dg            — dg = dg · ũ (tmp2 仍保留 ũ)
步骤J:    ũ 被 du 覆写         — MicroAPI::DataCopy du 从 tmp3[off_du] → tmp2
步骤K:    du MicroAPI::Cast → dxOutQ[:,H:]
```

#### 6.4.3 xF32 复用

xF32 在步骤 A（MicroAPI::Cast x → xF32）和步骤 A 后半（MicroAPI::DataCopy split g/u → tmp1/tmp2）后不再需要。xF32 的 `blkHA × dim2HA × 4` 字节空间可被后续计算作为额外 scratch 使用。

**v1 实现**：xF32 作为独立 TBuf 分配，未做显式复用。后续迭代可将其合并入 tmp3 的 scratch 区域。

#### 6.4.4 不同路径下的 Buffer 分配差异

| Buffer | HC=0,HTK=0,HGI=0 | HC=1,HTK=0,HGI=0 | HC=0,HTK=1,HGI=0 | HC=1,HTK=1,HGI=1 |
|--------|-------------------|-------------------|-------------------|-------------------|
| dyQ | ✓ | ✓ | ✓ | ✓ |
| xQ | ✓ | ✓ | ✓ | ✓ |
| weightQ | — | — | ✓ | ✓ |
| dxOutQ | ✓ | ✓ | ✓ | ✓ |
| gradWeightOutQ | — | — | ✓ | ✓ |
| dyF32 | ✓ | ✓ | ✓ | ✓ |
| xF32 | ✓ | ✓ | ✓ | ✓ |
| tmp1 | ✓ | ✓ | ✓ | ✓ |
| tmp2 | ✓ | ✓ | ✓ | ✓ |
| tmp3 | 3×cH | 5×cH | 5×cH | 8×cH |
| tmp3子区域 | s,du,scratch | +m_{x0},m_{x1} | +w_t,gradWeight_buf | +m_{x0},m_{x1},w_t,gradWeight_buf,m_r |

### 6.5 FP32 中间计算 Buffer 详细规划

| 中间值 | 公式 | Buffer位置 | 大小 | 生命周期 |
|--------|------|-----------|------|---------|
| dy_fp32 | Cast(dy) | dyF32 | cH | 步骤A→K（全 tile） |
| g_fp32 / g̃ | Cast(g) → clamp(g) | tmp1 | cH | 步骤A→D（被f覆写） |
| u_fp32 / ũ | Cast(u) → clip(u) | tmp2 | cH | 步骤A→I（被du覆写） |
| s | sigmoid(g̃) | tmp3[off_s] | cH | 步骤D→H（被silu'覆写） |
| f | silu(g̃) = g̃·s | tmp1 (覆写g̃) | cH | 步骤D→G（被dg覆写） |
| silu' | s + f − f·s | tmp3[off_s] (覆写s) | cH | 步骤H→I |
| m_{x0} | I(x0 < c) | tmp3[off_mx0] | cH | 步骤B→I [HC=1] |
| m_{x1} | I(-c < x1 < c) | tmp3[off_mx1] | cH | 步骤B→G [HC=1] |
| m_r | per-row scalar | Muls 逐行乘入 | — | 步骤B→I [HGI=1] |
| w_t | broadcast(weight) | tmp3[off_wt] | cH | 步骤E→I [HTK=1] |
| gradWeight_buf | grad_output·y_origin | tmp3[off_gw] | cH | 步骤F [HTK=1] |
| dg | grad_output·silu'·ũ·w_t·m_{x0}·m_r | tmp1 (覆写f) | cH | 步骤I→K |
| du | grad_output·f·w_t·m_{x1}·m_r | tmp3[off_du] → tmp2 | cH | 步骤G→K |
| neg_g̃ | −g̃ | scratch (寄存器内周转) | — | 步骤D（RegTensor临时） |
| ones_buf | 1.0 | scratch (寄存器内周转) | — | 步骤D（RegTensor临时） |
| f·s | f × s | scratch (寄存器内周转) | — | 步骤H（RegTensor临时） |

> **RegBase 临时值优化**：MemBase/SIMD 下 negGTilde、onesBuf、f·s 等临时值需要 UB scratch 区域暂存。RegBase 下这些值在 `__VEC_SCOPE__` 内通过 `RegTensor` 周转，同一 scope 内 RegTensor 可自由复用（声明即用，计算完即丢弃），仅跨 VL 迭代或跨步骤传递的中间值才需要 UB 暂存。

**UB scratch 区域实际使用时序**（仅跨 VL 迭代需要 UB 的中间值）：

```
步骤D: scratch UB = sigmoid 分母 (1 + e^{-g̃})  → 步骤D后: scratch UB 释放
步骤H: scratch UB 无需 (f·s 在 RegTensor 内完成)  → 步骤H后: scratch UB 释放
```
tmp3 layout (float 元素偏移, 基于子区域大小 cH = blkHA × HA):

子区域          偏移(float)         条件        内容                      生命周期
─────────────────────────────────────────────────────────────────────────────────
s              0                   始终        sigmoid(g̃) → silu'       步骤D→H（s被silu'覆写）
du             cH                  始终        du = grad_output·f·w_t·m_{x1}·m_r    步骤G→J（J时拷到tmp2）
m_{x0}         2×cH                HC=1        I(x0<c) mask              步骤B→I（I时乘入dg）
m_{x1}         3×cH                HC=1        I(-c<x1<c) mask           步骤B→G（G时乘入du）
w_t            (2+2×HC)×cH         HTK=1       weight broadcast          步骤E→I（乘入dg/du）
gradWeight_buf (2+2×HC+1)×cH      HTK=1       grad_output·y_origin for ReduceSum  步骤F（reduce后释放）
m_r            (2+2×HC+2×HTK)×cH  HGI=1       groupIndex mask           步骤B→I（乘入dg/du）
scratch        (2+2×HC+2×HTK+HGI)×cH  始终    临时计算用                多步复用
```

**偏移量计算公式**：

```cpp
int64_t off_s       = 0;
int64_t off_du      = cH;
int64_t off_mx0     = HC ? 2 * cH : 0;
int64_t off_mx1     = HC ? 3 * cH : 0;
int64_t off_wt      = HTK ? (2 + 2*HC) * cH : 0;
int64_t off_gw      = HTK ? (2 + 2*HC + 1) * cH : 0;
int64_t off_mr      = HGI ? (2 + 2*HC + 2*HTK) * cH : 0;
int64_t off_scratch = (2 + 2*HC + 2*HTK + HGI) * cH;
```

---

## 7 Kernel 计算流水线

### 7.1 CopyIn 阶段：GM → UB（高层 DataCopyPad）

CopyIn 在 `__VEC_SCOPE__` 外执行，使用高层 AscendC API（DataCopyPad + Queue）从 GM 搬入 UB。

#### 7.1.1 dy 拷入

```cpp
DataCopyExtParams dyParams = {static_cast<uint16_t>(rows),
                               static_cast<uint32_t>(H_ * sizeof(inType)), 0, 0, 0};
DataCopyPadExtParams<inType> dyPadParams{true, 0, rightPadding, 0};
LocalTensor<inType> dyD = dyQ_.AllocTensor<inType>();
DataCopyPad(dyD, dyGm_[gmOff * H_], dyParams, dyPadParams);
dyQ_.EnQue(dyD);
```

#### 7.1.2 x 拷入

```cpp
DataCopyExtParams xParams = {static_cast<uint16_t>(rows),
                              static_cast<uint32_t>(dim2H_ * sizeof(inType)), 0, 0, 0};
DataCopyPadExtParams<inType> xPadParams{true, 0, rightPadding2H, 0};
LocalTensor<inType> xD = xQ_.AllocTensor<inType>();
DataCopyPad(xD, xGm_[gmOff * dim2H_], xParams, xPadParams);
xQ_.EnQue(xD);
```

#### 7.1.3 weight 拷入 [仅 HTK=1]

```cpp
DataCopyParams tkParams = {1, static_cast<uint32_t>(rows * FP32_BYTES), 0, 0};
LocalTensor<float> tkD = weightQ_.AllocTensor<float>();
DataCopyPad(tkD, weightGm_[gmOff], tkParams, tkPadParams);
weightQ_.EnQue(tkD);
```

#### 7.1.4 groupIndex 预处理 [仅 HGI=1]

groupIndex 是 `[G]` INT64 张量，在 Process() 入口处一次性读取并累加计算 trunc：

```cpp
if constexpr (HGI) {
    // Read groupIndex tensor from GM, accumulate to compute trunc
    int64_t trunc = 0;
    for (int64_t g = 0; g < td_->groupIndexG; g++) {
        int64_t giVal = groupIndexGm_.GetValue(g);  // INT64 per element
        trunc += giVal;
    }
    trunc_ = min(max(trunc, 0), td_->totalRows);
}
```

- trunc 用于截断 effective rows：`effLen = min(bLen, trunc - bOff)`
- 若 bOff ≥ trunc，该核直接 return（全零行）

### 7.2 Compute 阶段：RegBase / MicroAPI 计算流程

所有 FP32 寄存器计算封装在 `__VEC_SCOPE__ { ... }` 内。每个步骤在 `__VEC_SCOPE__` 内声明 `RegTensor<float>` / `MaskReg`，通过 `MicroAPI::DataCopy` 从 `__local_mem__` 加载到寄存器，使用 MicroAPI 算术/Cast/Compare API 计算后，通过 `MicroAPI::DataCopy` 写回 `__local_mem__`。

**CastTrait 定义（BF16↔FP32 转换常量）**：

```cpp
constexpr static AscendC::MicroAPI::CastTrait castTraitB16ToB32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::MicroAPI::RoundMode::UNKNOWN};

constexpr static AscendC::MicroAPI::CastTrait castTraitB32ToB16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::MicroAPI::RoundMode::CAST_RINT};
```

**VL 定义**：

```cpp
constexpr uint16_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float);  // = 64
```

#### 7.2.1 步骤 A：Cast + Split

**Cast dy → dyF32, Cast x → xF32**（在 `__VEC_SCOPE__` 外做高层 Cast，或视实现策略在 `__VEC_SCOPE__` 内用 MicroAPI::Cast）：

**方案选择**：BF16/FP16 输入使用 `__VEC_SCOPE__` 内 MicroAPI::Cast（DIST_UNPACK_B16 加载 + Cast），FP32 输入直接 MicroAPI::DataCopy 加载。

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregDy;
    AscendC::MicroAPI::RegTensor<float> vregX;
    AscendC::MicroAPI::RegTensor<inType> vregDyIn;
    AscendC::MicroAPI::RegTensor<inType> vregXIn;
    AscendC::MicroAPI::MaskReg preg;

    // BF16/FP16: load with unpack, then Cast to FP32
    // FP32: load directly (Cast is identity)
    __local_mem__ float* dyFAddr = (__local_mem__ float*)dyF32Buf_.Get<float>().GetPhyAddr();
    __local_mem__ float* xFAddr  = (__local_mem__ float*)xF32Buf_.Get<float>().GetPhyAddr();

    __local_mem__ inType* dyInAddr = (__local_mem__ inType*)dyD.GetPhyAddr();
    __local_mem__ inType* xInAddr  = (__local_mem__ inType*)xD.GetPhyAddr();

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        // Load + Cast dy
        if constexpr (IsSameType<inType, float>::value) {
            AscendC::MicroAPI::DataCopy(vregDy, dyInAddr + j * VL);
        } else {
            AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregDyIn, dyInAddr + j * VL);
            AscendC::MicroAPI::Cast<float, inType, castTraitB16ToB32>(vregDy, vregDyIn, preg);
        }
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dyFAddr + j * VL, vregDy, preg);
    }

    sreg = rows * dim2HA_;
    vfLoop = (rows * dim2HA_ + VL - 1) / VL;
    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        // Load + Cast x
        if constexpr (IsSameType<inType, float>::value) {
            AscendC::MicroAPI::DataCopy(vregX, xInAddr + j * VL);
        } else {
            AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(vregXIn, xInAddr + j * VL);
            AscendC::MicroAPI::Cast<float, inType, castTraitB16ToB32>(vregX, vregXIn, preg);
        }
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(xFAddr + j * VL, vregX, preg);
    }
}
```

> **FP32 输入时**：`if constexpr (IsSameType<inType, float>::value)` 使 Cast 路径编译期剪枝，直接做 `MicroAPI::DataCopy<float>` 加载（identity Cast）。

**Split x → g, u（前后切分）**：在 `__VEC_SCOPE__` 内逐行 MicroAPI::DataCopy 分离：

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregG;
    AscendC::MicroAPI::RegTensor<float> vregU;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* gTildeAddr = (__local_mem__ float*)tmp1Buf_.Get<float>().GetPhyAddr();
    __local_mem__ float* uTildeAddr = (__local_mem__ float*)tmp2Buf_.Get<float>().GetPhyAddr();
    __local_mem__ float* xFAddr = (__local_mem__ float*)xF32Buf_.Get<float>().GetPhyAddr();

    for (int64_t r = 0; r < rows; r++) {
        uint32_t sreg = HA_;
        uint16_t vfLoop = (HA_ + VL - 1) / VL;
        for (uint16_t j = 0; j < vfLoop; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
            // Load gate: xF[r*dim2HA + j*VL]
            AscendC::MicroAPI::DataCopy(vregG, xFAddr + r * dim2HA_ + j * VL);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                gTildeAddr + r * HA_ + j * VL, vregG, preg);
            // Load up: xF[r*dim2HA + HA_ + j*VL]
            AscendC::MicroAPI::DataCopy(vregU, xFAddr + r * dim2HA_ + HA_ + j * VL);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                uTildeAddr + r * HA_ + j * VL, vregU, preg);
        }
    }
}
```

#### 7.2.2 步骤 B：Mask 计算（MicroAPI::Compare）

**m_{x0} = I(x0 < c) — 开区间约定** [仅 HC=1]：

RegBase 下使用 `MicroAPI::Compare` + `MicroAPI::Select` 生成 FP32 0/1 mask：

```cpp
if constexpr (HC) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregG;
        AscendC::MicroAPI::RegTensor<float> vregMX0;
        AscendC::MicroAPI::RegTensor<float> vregOne;
        AscendC::MicroAPI::RegTensor<float> vregZero;
        AscendC::MicroAPI::MaskReg preg;
        AscendC::MicroAPI::MaskReg cmpMask;

        __local_mem__ float* gTildeAddr = ...;
        __local_mem__ float* mX0Addr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_mx0);

        uint32_t sreg = rows * HA_;
        uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

        AscendC::MicroAPI::Duplicate(vregOne, (float)1.0);
        AscendC::MicroAPI::Duplicate(vregZero, (float)0.0);

        for (uint16_t j = 0; j < vfLoop; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
            AscendC::MicroAPI::DataCopy(vregG, gTildeAddr + j * VL);
            // Compare: cmpMask = (x0 < c) → per-element bool mask
            // 开区间约定：x0=c 时 m_{x0}=0
            AscendC::MicroAPI::Compare<float>(cmpMask, vregG, c_,
                AscendC::MicroAPI::CMPMODE::LT, preg);
            // Select: m_{x0} = cmpMask ? 1.0 : 0.0
            AscendC::MicroAPI::Select(vregMX0, vregOne, vregZero, cmpMask, preg);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                mX0Addr + j * VL, vregMX0, preg);
        }
    }
}
```

**m_{x1} = I(-c < x1 < c) — 开区间，严格双边不等式** [仅 HC=1]：

```cpp
if constexpr (HC) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregU;
        AscendC::MicroAPI::RegTensor<float> vregMX1;
        AscendC::MicroAPI::RegTensor<float> vregMgt;
        AscendC::MicroAPI::RegTensor<float> vregOne;
        AscendC::MicroAPI::RegTensor<float> vregZero;
        AscendC::MicroAPI::MaskReg preg;
        AscendC::MicroAPI::MaskReg cmpLt;
        AscendC::MicroAPI::MaskReg cmpGt;

        __local_mem__ float* uTildeAddr = ...;
        __local_mem__ float* mX1Addr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_mx1);

        uint32_t sreg = rows * HA_;
        uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

        AscendC::MicroAPI::Duplicate(vregOne, (float)1.0);
        AscendC::MicroAPI::Duplicate(vregZero, (float)0.0);

        for (uint16_t j = 0; j < vfLoop; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
            AscendC::MicroAPI::DataCopy(vregU, uTildeAddr + j * VL);

            // I(x1 < c) — 开区间：x1=c 时 m_{x1}=0
            AscendC::MicroAPI::Compare<float>(cmpLt, vregU, c_,
                AscendC::MicroAPI::CMPMODE::LT, preg);
            AscendC::MicroAPI::Select(vregMX1, vregOne, vregZero, cmpLt, preg);

            // I(x1 > -c) — 开区间：x1=-c 时 m_{x1}=0
            // 使用 CMPMODE::GT 比较 x1 与 -c
            AscendC::MicroAPI::Compare<float>(cmpGt, vregU, -c_,
                AscendC::MicroAPI::CMPMODE::GT, preg);
            AscendC::MicroAPI::Select(vregMgt, vregOne, vregZero, cmpGt, preg);

            // m_{x1} = I(x1 < c) · I(x1 > -c)
            AscendC::MicroAPI::Mul(vregMX1, vregMX1, vregMgt, preg);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                mX1Addr + j * VL, vregMX1, preg);
        }
    }
}
```

> **关键约束**：所有 MicroAPI::Compare 必须在 FP32 寄存器上执行。BF16 在 x0≈c 处的舍入会让 mask 抖动。clampLimit 是 FP32 标量，MicroAPI::Compare 接受 float scalar 参数。
> **CRITICAL: 开区间约定变更**：旧版使用 CMPMODE::LE（闭区间，g=c → m_g=1）。新版使用 CMPMODE::LT（开区间，x0=c → m_{x0}=0）。对于 m_{x1} 的 I(x1 > -c)，使用 CMPMODE::GT（而非旧的 CMPMODE::LE 对 -u ≤ c），确保 x1=-c 时 m_{x1}=0。

#### 7.2.3 步骤 C：Clamp g→g̃, clip u→ũ [仅 HC=1]

```cpp
if constexpr (HC) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregG;
        AscendC::MicroAPI::RegTensor<float> vregU;
        AscendC::MicroAPI::MaskReg preg;

        __local_mem__ float* gTildeAddr = ...;
        __local_mem__ float* uTildeAddr = ...;

        uint32_t sreg = rows * HA_;
        uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

        for (uint16_t j = 0; j < vfLoop; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
            // g̃ = min(c, g) — gate 单侧 clamp
            AscendC::MicroAPI::DataCopy(vregG, gTildeAddr + j * VL);
            AscendC::MicroAPI::Mins(vregG, vregG, c_, preg);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                gTildeAddr + j * VL, vregG, preg);

            // ũ = min(c, u) then max(-c, ũ) — up 双侧 clip
            AscendC::MicroAPI::DataCopy(vregU, uTildeAddr + j * VL);
            AscendC::MicroAPI::Mins(vregU, vregU, c_, preg);
            AscendC::MicroAPI::Maxs(vregU, vregU, -c_, preg);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                uTildeAddr + j * VL, vregU, preg);
        }
    }
}
```

#### 7.2.4 步骤 D：Sigmoid + Silu

**Sigmoid 计算 (s = σ(g̃) = 1/(1+e^{−g̃}))**：

采用 MicroAPI 寄存器级操作：Muls(-1) → Exp → Adds(1) → Div(1/result)：

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregGTilde;
    AscendC::MicroAPI::RegTensor<float> vregNegG;
    AscendC::MicroAPI::RegTensor<float> vregExpNegG;
    AscendC::MicroAPI::RegTensor<float> vregS;
    AscendC::MicroAPI::RegTensor<float> vregOne;
    AscendC::MicroAPI::RegTensor<float> vregF;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* gTildeAddr = ...;
    __local_mem__ float* sAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_s);

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    AscendC::MicroAPI::Duplicate(vregOne, (float)1.0);

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);

        // Load g̃
        AscendC::MicroAPI::DataCopy(vregGTilde, gTildeAddr + j * VL);

        // neg_g̃ = −g̃
        AscendC::MicroAPI::Muls(vregNegG, vregGTilde, (float)-1.0, preg);

        // exp_neg_g̃ = e^{−g̃}
        AscendC::MicroAPI::Exp(vregExpNegG, vregNegG, preg);

        // 1 + exp_neg_g̃
        AscendC::MicroAPI::Adds(vregS, vregExpNegG, (float)1.0, preg);

        // s = 1 / (1 + e^{−g̃})
        AscendC::MicroAPI::Div(vregS, vregOne, vregS, preg);

        // Store s to UB (needed for silu' computation later)
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            sAddr + j * VL, vregS, preg);

        // f = g̃ · s → store to tmp1 (overwrite g̃)
        AscendC::MicroAPI::Mul(vregF, vregGTilde, vregS, preg);
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            gTildeAddr + j * VL, vregF, preg);
    }
}
```

> **寄存器内周转**：negGTilde 和 onesBuf 在 MemBase/SIMD 下需要 UB scratch 区域暂存；RegBase 下直接在 RegTensor 内周转（vregNegG、vregOne 声明即用），同一 `__VEC_SCOPE__` 内 RegTensor 可自由复用，不需要额外 UB 空间。

#### 7.2.5 步骤 E：w_t broadcast [仅 HTK=1]

```cpp
if constexpr (HTK) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregWt;
        AscendC::MicroAPI::RegTensor<float> vregWtScalar;
        AscendC::MicroAPI::MaskReg preg;
        AscendC::MicroAPI::MaskReg pregFull = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();

        __local_mem__ float* wtAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_wt);
        __local_mem__ float* tkAddr = (__local_mem__ float*)tkD.GetPhyAddr();

        for (int64_t r = 0; r < rows; r++) {
            // Load 1 scalar: w_t for row r
            // Use DataCopy with VL1 mask to load 1 element, then Duplicate to broadcast
            float wval = tkD.GetValue(r);  // Read scalar from UB
            AscendC::MicroAPI::Duplicate(vregWtScalar, wval);

            uint32_t sregH = HA_;
            uint16_t vfLoopH = (HA_ + VL - 1) / VL;
            for (uint16_t j = 0; j < vfLoopH; j++) {
                preg = AscendC::MicroAPI::UpdateMask<float>(sregH);
                // Broadcast wval to all positions, store under mask
                AscendC::MicroAPI::Duplicate(vregWt, vregWtScalar, preg);
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                    wtAddr + r * HA_ + j * VL, vregWt, preg);
            }
        }
    }
}
```

#### 7.2.6 步骤 F：gradWeight_buf 计算 + ReduceSum [仅 HTK=1]

**关键变更**：gradWeight 公式从 `Σ(grad_output · f · ũ)` 变为 `Σ(grad_output · y_origin)`，使用 yOrigin 代替中间值 f·ũ。

```cpp
if constexpr (HTK) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregGradWeightBuf;
        AscendC::MicroAPI::RegTensor<float> vregGradOutput;
        AscendC::MicroAPI::RegTensor<float> vregYOrigin;
        AscendC::MicroAPI::MaskReg preg;

        __local_mem__ float* dyFAddr = ...;
        __local_mem__ float* gwBufAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_gw);

        // yOrigin needs to be loaded and cast to FP32 first
        // When HAS_Y_ORIGIN=1, yOrigin is available in UB; when HAS_Y_ORIGIN=0,
        // gradWeight is all zeros (weight provided without yOrigin → invalid config)
        __local_mem__ float* yOriginFAddr = ...;  // from yOriginQ or Cast result

        uint32_t sreg = rows * HA_;
        uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

        for (uint16_t j = 0; j < vfLoop; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
            AscendC::MicroAPI::DataCopy(vregGradOutput, dyFAddr + j * VL);
            AscendC::MicroAPI::DataCopy(vregYOrigin, yOriginFAddr + j * VL);

            // grad_weight_buf = grad_output · y_origin (NO m_{x0}/m_{x1} mask!)
            AscendC::MicroAPI::Mul(vregGradWeightBuf, vregGradOutput, vregYOrigin, preg);
            AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                gwBufAddr + j * VL, vregGradWeightBuf, preg);
        }
    }

    // ReduceSum per row: HA_ elements → 1 float per row
    // Uses separate __VEC_SCOPE__ block for reduce
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregGradWeightBufRow;
        AscendC::MicroAPI::RegTensor<float> vregGradWeightSum;
        AscendC::MicroAPI::UnalignReg uregGW;
        AscendC::MicroAPI::MaskReg preg;

        __local_mem__ float* gwBufAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_gw);
        __local_mem__ float* gradWeightOutAddr = (__local_mem__ float*)gradWeightOutLocal.GetPhyAddr();

        for (int64_t r = 0; r < rows; r++) {
            // ReduceSum: sum of gwBuf[r*HA_ ... (r+1)*HA_-1] → 1 float
            AscendC::MicroAPI::Duplicate(vregGradWeightSum, (float)0.0);
            uint32_t sregH = HA_;
            uint16_t vfLoopH = (HA_ + VL - 1) / VL;
            for (uint16_t j = 0; j < vfLoopH; j++) {
                preg = AscendC::MicroAPI::UpdateMask<float>(sregH);
                AscendC::MicroAPI::DataCopy(vregGradWeightBufRow, gwBufAddr + r * HA_ + j * VL);
                AscendC::MicroAPI::Add(vregGradWeightSum, vregGradWeightSum, vregGradWeightBufRow, preg);
            }
            // Store scalar result using unaligned store
            AscendC::MicroAPI::DataCopyUnAlign<float>(gradWeightOutAddr + r, vregGradWeightSum,
                uregGW, 1);
        }
    }
}
```

> **gradWeight 无 mask 约束**：gradWeight = Σ(grad_output · y_origin)，不含 m_{x0}/m_{x1}。F6 与 clamp 无关。
> **ReduceSum 实现**：RegBase 下不使用 `MicroAPI::ReduceSum`（该 API 适用于行内 max/min reduce），gradWeight 的 hidden 维求和使用逐 VL 块累加（`Add(vregSum, vregSum, vregBuf, preg)`）+ 最终 `DataCopyUnAlign` 存储单 scalar。

#### 7.2.7 步骤 G：du = grad_output · f · w_t · m_{x1} · m_r

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregDu;
    AscendC::MicroAPI::RegTensor<float> vregDy;
    AscendC::MicroAPI::RegTensor<float> vregF;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* duAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_du);
    __local_mem__ float* dyFAddr = ...;
    __local_mem__ float* gTildeAddr = ...;  // = f after step D

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        AscendC::MicroAPI::DataCopy(vregDy, dyFAddr + j * VL);
        AscendC::MicroAPI::DataCopy(vregF, gTildeAddr + j * VL);  // f
        AscendC::MicroAPI::Mul(vregDu, vregDy, vregF, preg);      // du = dy · f

        if constexpr (HTK) {
            AscendC::MicroAPI::RegTensor<float> vregWt;
            __local_mem__ float* wtAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_wt);
            AscendC::MicroAPI::DataCopy(vregWt, wtAddr + j * VL);
            AscendC::MicroAPI::Mul(vregDu, vregDu, vregWt, preg);  // du *= w_t
        }

        if constexpr (HC) {
            AscendC::MicroAPI::RegTensor<float> vregMX1;
            __local_mem__ float* mX1Addr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_mx1);
            AscendC::MicroAPI::DataCopy(vregMX1, mX1Addr + j * VL);
            AscendC::MicroAPI::Mul(vregDu, vregDu, vregMX1, preg);  // du *= m_{x1}
        }

        if constexpr (HGI) {
            // m_r: per-row scalar mask (from groupIndex trunc)
            // For rows where (gmOff + r) < trunc, multiply by 1.0; otherwise 0.0
            // Implemented by: after VL loop, post-process rows outside trunc
            // (see §9.2 for m_r implementation detail)
        }

        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            duAddr + j * VL, vregDu, preg);
    }
}
```

> **m_r 实现选择**：m_r 是 per-row 标量 mask。在 RegBase VL 循环内，m_r 无法直接按行过滤（VL 循环按 H 维度遍历，每 VL 个元素可能跨行）。m_r 的处理方式：先完成全部 du/dg 计算，再对超出 trunc 的行做零化处理（MicroAPI::Muls 乘 0.0 或 MicroAPI::Duplicate 0.0 覆写）。详见 §9.2。

#### 7.2.8 步骤 H：silu' = s + f − f · s

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregSiluPrime;
    AscendC::MicroAPI::RegTensor<float> vregS;
    AscendC::MicroAPI::RegTensor<float> vregF;
    AscendC::MicroAPI::RegTensor<float> vregFS;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* sAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_s);
    __local_mem__ float* gTildeAddr = ...;  // = f

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        AscendC::MicroAPI::DataCopy(vregS, sAddr + j * VL);
        AscendC::MicroAPI::DataCopy(vregF, gTildeAddr + j * VL);

        // f·s (computed in RegTensor, no UB scratch needed)
        AscendC::MicroAPI::Mul(vregFS, vregF, vregS, preg);

        // silu' = s + f
        AscendC::MicroAPI::Add(vregSiluPrime, vregS, vregF, preg);

        // silu' = s + f − f·s
        AscendC::MicroAPI::Sub(vregSiluPrime, vregSiluPrime, vregFS, preg);

        // Overwrite s in UB with silu'
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            sAddr + j * VL, vregSiluPrime, preg);
    }
}
```

> **数值改写核心**：`silu'(g̃) = s + f − f·s`，所有操作数为 s, f 的有界乘加，FP32 下无溢出。f·s 在 RegTensor vregFS 内周转，不需要 UB scratch。

#### 7.2.9 步骤 I：dg = grad_output · silu' · ũ · w_t · m_{x0} · m_r

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregDg;
    AscendC::MicroAPI::RegTensor<float> vregDy;
    AscendC::MicroAPI::RegTensor<float> vregSiluPrime;
    AscendC::MicroAPI::RegTensor<float> vregUTilde;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* gTildeAddr = ...;  // will be overwritten with dg
    __local_mem__ float* dyFAddr = ...;
    __local_mem__ float* sAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_s);  // = silu'
    __local_mem__ float* uTildeAddr = ...;

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        AscendC::MicroAPI::DataCopy(vregDy, dyFAddr + j * VL);
        AscendC::MicroAPI::DataCopy(vregSiluPrime, sAddr + j * VL);  // silu'
        AscendC::MicroAPI::DataCopy(vregUTilde, uTildeAddr + j * VL); // ũ

        // dg = dy · silu'
        AscendC::MicroAPI::Mul(vregDg, vregDy, vregSiluPrime, preg);

        // dg *= ũ
        AscendC::MicroAPI::Mul(vregDg, vregDg, vregUTilde, preg);

        if constexpr (HTK) {
            AscendC::MicroAPI::RegTensor<float> vregWt;
            __local_mem__ float* wtAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_wt);
            AscendC::MicroAPI::DataCopy(vregWt, wtAddr + j * VL);
            AscendC::MicroAPI::Mul(vregDg, vregDg, vregWt, preg);
        }

        if constexpr (HC) {
            AscendC::MicroAPI::RegTensor<float> vregMX0;
            __local_mem__ float* mX0Addr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_mx0);
            AscendC::MicroAPI::DataCopy(vregMX0, mX0Addr + j * VL);
            AscendC::MicroAPI::Mul(vregDg, vregDg, vregMX0, preg);
        }

        // m_r handling (see §9.2)

        // Store dg → tmp1 (overwrite f)
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            gTildeAddr + j * VL, vregDg, preg);
    }
}
```

#### 7.2.10 步骤 J：Copy du → tmp2（覆写 ũ）

ũ 在步骤 I 后不再需要，tmp2 可被 du 覆写：

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregDu;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* uTildeAddr = (__local_mem__ float*)tmp2Buf_.Get<float>().GetPhyAddr();
    __local_mem__ float* duAddr = (__local_mem__ float*)tmp3F.GetPhyAddr(off_du);

    uint32_t sreg = rows * HA_;
    uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

    for (uint16_t j = 0; j < vfLoop; j++) {
        preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
        AscendC::MicroAPI::DataCopy(vregDu, duAddr + j * VL);
        AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
            uTildeAddr + j * VL, vregDu, preg);
    }
}
```

#### 7.2.11 步骤 K：Cast dg, du → dxOutQ

逐行交错 Cast dg → dxOut[:,:H]，du → dxOut[:,H:]：

```cpp
__VEC_SCOPE__
{
    AscendC::MicroAPI::RegTensor<float> vregDg;
    AscendC::MicroAPI::RegTensor<float> vregDu;
    AscendC::MicroAPI::RegTensor<inType> vregDgOut;
    AscendC::MicroAPI::RegTensor<inType> vregDuOut;
    AscendC::MicroAPI::MaskReg preg;

    __local_mem__ float* gTildeAddr = ...;  // = dg
    __local_mem__ float* uTildeAddr = ...;  // = du (after step J)
    __local_mem__ inType* dxOutAddr = (__local_mem__ inType*)dxOutLocal.GetPhyAddr();

    for (int64_t r = 0; r < rows; r++) {
        uint32_t sregH = HA_;
        uint16_t vfLoopH = (HA_ + VL - 1) / VL;

        for (uint16_t j = 0; j < vfLoopH; j++) {
            preg = AscendC::MicroAPI::UpdateMask<float>(sregH);

            // Load dg (FP32), Cast to inType, Store to dxOut[:,:H]
            AscendC::MicroAPI::DataCopy(vregDg, gTildeAddr + r * HA_ + j * VL);
            if constexpr (IsSameType<inType, float>::value) {
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                    dxOutAddr + r * dim2HA_ + j * VL, vregDg, preg);
            } else {
                AscendC::MicroAPI::Cast<inType, float, castTraitB32ToB16>(vregDgOut, vregDg, preg);
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    dxOutAddr + r * dim2HA_ + j * VL, vregDgOut, preg);
            }

            // Load du (FP32), Cast to inType, Store to dxOut[:,H:]
            AscendC::MicroAPI::DataCopy(vregDu, uTildeAddr + r * HA_ + j * VL);
            if constexpr (IsSameType<inType, float>::value) {
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                    dxOutAddr + r * dim2HA_ + HA_ + j * VL, vregDu, preg);
            } else {
                AscendC::MicroAPI::Cast<inType, float, castTraitB32ToB16>(vregDuOut, vregDu, preg);
                AscendC::MicroAPI::DataCopy<inType, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                    dxOutAddr + r * dim2HA_ + HA_ + j * VL, vregDuOut, preg);
            }
        }
    }
}
```

> **FP32 输入时**：`if constexpr (IsSameType<inType, float>::value)` 使 Cast 路径编译期剪枝，直接 MicroAPI::DataCopy store（identity Cast）。
> **BF16/FP16 输出时**：使用 `castTraitB32ToB16`（SatMode::SAT, RoundMode::CAST_RINT）+ `DIST_PACK_B32` 存储模式。

#### 7.2.12 步骤 L：CopyOut（UB → GM）

在 `__VEC_SCOPE__` 外执行高层 DataCopyPad：

```cpp
// dxOut CopyOut
dxOutLocal = dxOutQ_.DeQue<inType>();
DataCopyExtParams dxOutParams = {static_cast<uint16_t>(rows),
    static_cast<uint32_t>(dim2H_ * sizeof(inType)), 0, 0, 0};
DataCopyPad(dxOutGm_[gmOff * dim2H_], dxOutLocal, dxOutParams);
dxOutQ_.FreeTensor(dxOutLocal);

// gradWeight CopyOut [仅 HTK=1]
if constexpr (HTK) {
    LocalTensor<float> gradWeightOutLocal = gradWeightOutQ_.DeQue<float>();
    DataCopyParams gwOutParams = {1, static_cast<uint32_t>(rows * FP32_BYTES), 0, 0};
    DataCopyPad(gradWeightGm_[gmOff], gradWeightOutLocal, gwOutParams);
    gradWeightOutQ_.FreeTensor(gradWeightOutLocal);
}
```

### 7.3 三链路数据流图

算子有三个梯度输出链路，各自有独立的计算路径，但共享部分中间计算节点。以下分别展示三条链路的数据流，并用 **【共享】** 标注被多个链路复用的计算节点。

#### 7.3.1 共享节点与链路归属表

| 计算节点 | dg 链路 | du 链路 | dw 链路 | 归属 |
|---------|---------|---------|---------|------|
| dyF32 = Cast(gradOutput)→FP32 | ✅ 使用 | ✅ 使用 | ✅ 使用 | **【共享】** 三链路 |
| xF32 = Cast(x)→FP32 | ✅ 使用(g,u) | ✅ 使用(u) | ❌ 不使用 | **【共享】** dg+du |
| Split x→g(tmp1), u(tmp2) | ✅ 使用(g,u) | ✅ 使用(u) | ❌ 不使用 | **【共享】** dg+du |
| g̃ = min(c, g) [HC] | ✅ 直接使用 | ✅ 间接(f=silu(g̃)) | ❌ | **【共享】** dg+du |
| ũ = clip(u,−c,c) [HC] | ✅ 使用 | ❌ **du公式不含ũ** | ❌ | 仅 dg |
| s = sigmoid(g̃) | ✅ 使用(silu') | ✅ 间接(f=g̃·s) | ❌ | **【共享】** dg+du |
| f = silu(g̃) = g̃·s | ✅ 使用(silu'=s+f−f·s) | ✅ 直接使用 | ❌ | **【共享】** dg+du |
| silu' = s+f−f·s | ✅ 使用 | ❌ | ❌ | 仅 dg |
| m_{x0} = I(g &lt; c) [HC] | ✅ 使用 | ❌ | ❌ | 仅 dg |
| m_{x1} = I(−c &lt; u &lt; c) [HC] | ❌ | ✅ 使用 | ❌ | 仅 du |
| w_t = broadcast(weight) [HTK] | ✅ 使用 | ✅ 使用 | ❌ | **【共享】** dg+du |
| m_r = I(r &lt; trunc) [HGI] | ✅ 使用 | ✅ 使用 | ❌ | **【共享】** dg+du |
| yOrigin (前向输出y) | ❌ | ❌ | ✅ 使用 | 仅 dw |
| gradWeight_buf = dy·y_origin | ❌ | ❌ | ✅ 使用 | 仅 dw |

> **关键区分**：du 链路公式 `du = dy·f·w_t·m_{x1}·m_r` 中**不含 ũ**；dw 链路公式 `gradWeight = Σ(dy·y_origin)` 中**不含任何 mask (m_{x0}/m_{x1}/m_r)**。

#### 7.3.2 三链路总览图（Mermaid）

```mermaid
graph TD
    GM_IN["CopyIn: DataCopyPad GM→UB<br/>__VEC_SCOPE__ 外"]

    DYF32["【共享】dyF32<br/>Cast(gradOutput)→FP32<br/>dg+du+dw 三链路使用"]
    XF32["【共享】xF32<br/>Cast(x)→FP32<br/>dg+du 链路使用"]
    SPLIT["【共享】Split x→g, u<br/>dg+du 链路使用"]

    G_TILDE["【共享】g̃=min(c,g)<br/>HC=1, 否则g̃=g<br/>dg+du 链路使用"]
    SIGMOID["【共享】s=sigmoid(g̃)<br/>dg+du 链路使用"]
    SILU_F["【共享】f=g̃·s=silu(g̃)<br/>dg+du 链路使用"]
    WT["【共享】w_t=broadcast(weight)<br/>HTK=1, 否则w_t=1<br/>dg+du 链路使用"]
    MR["【共享】m_r=I(r小于trunc)<br/>HGI=1, 否则m_r≡1<br/>dg+du 链路使用"]

    MX0["dg专有: m_{x0}=I(g小于c)<br/>HC=1, 开区间"]
    SILU_P["dg专有: silu'=s+f−f·s<br/>数值改写, 覆写s"]
    U_TILDE["dg专有: ũ=clip(u,−c,c)<br/>HC=1, du公式不含ũ"]
    DG["dg = dy·silu'·ũ·w_t·m_{x0}·m_r<br/>覆写tmp1 f→dg"]

    MX1["du专有: m_{x1}=I(−c小于u小于c)<br/>HC=1, 开区间"]
    DU["du = dy·f·w_t·m_{x1}·m_r<br/>存入tmp3_off_du"]

    YO["dw专有: yOrigin<br/>前向输出y, 仅dw使用"]
    GW_BUF["dw专有: gradWeight_buf=dy·y_origin<br/>无m_{x0}/m_{x1} mask"]
    GW_OUT["dw专有: gradWeight<br/>=Σ(dy·y_origin) ReduceSum along H"]

    CAST_OUT["Cast+合并输出<br/>dg→gradX[:,:H]<br/>du→gradX[:,H:]"]
    COPYOUT["CopyOut: DataCopyPad UB→GM<br/>__VEC_SCOPE__ 外"]

    GM_IN --> DYF32
    GM_IN --> XF32
    XF32 --> SPLIT

    SPLIT --> G_TILDE
    SPLIT --> U_TILDE
    SPLIT --> MX1

    G_TILDE --> MX0
    G_TILDE --> SIGMOID
    SIGMOID --> SILU_F
    SILU_F --> SILU_P

    DYF32 --> DG
    SILU_P --> DG
    U_TILDE --> DG
    MX0 --> DG
    WT --> DG
    MR --> DG

    DYF32 --> DU
    SILU_F --> DU
    MX1 --> DU
    WT --> DU
    MR --> DU

    DYF32 --> GW_BUF
    YO --> GW_BUF
    GW_BUF --> GW_OUT

    DG --> CAST_OUT
    DU --> CAST_OUT
    CAST_OUT --> COPYOUT
    GW_OUT --> COPYOUT

    classDef sharedNode fill:#FFE0B2,stroke:#F57C00,stroke-width:2px
    classDef dgNode fill:#BBDEFB,stroke:#1565C0,stroke-width:2px
    classDef duNode fill:#C8E6C9,stroke:#2E7D32,stroke-width:2px
    classDef dwNode fill:#FFCDD2,stroke:#C62828,stroke-width:2px
    classDef ioNode fill:#E0E0E0,stroke:#424242,stroke-width:1px

    class DYF32,XF32,SPLIT,G_TILDE,SIGMOID,SILU_F,WT,MR sharedNode
    class MX0,SILU_P,U_TILDE,DG dgNode
    class MX1,DU duNode
    class YO,GW_BUF,GW_OUT dwNode
    class GM_IN,CAST_OUT,COPYOUT ioNode
```

> **图例**：橙色=共享节点（多链路复用） | 蓝色=dg 链路专有 | 绿色=du 链路专有 | 红色=dw 链路专有 | 灰色=输入/输出

#### 7.3.3 dg 链路详细数据流（∂L/∂x_gate）

**公式**：`dg = grad_output · silu'(g̃) · ũ · w_t · m_{x0} · m_r`

**穿过前向操作**：F0(m_r) → F1(clamp g→g̃) → F3(sigmoid) → F4(silu) → F5(乘ũ) → F6(乘w_t)

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            共享输入处理                                       │
│                                                                              │
│  CopyIn(gradOutput, x, [weight])    ← DataCopyPad GM→UB (__VEC_SCOPE__ 外) │
│    │                                                                         │
│    ├─ Cast gradOutput→dyF32         【共享: dg+du+dw 三链路】                │
│    ├─ Cast x→xF32                  【共享: dg+du 链路】                     │
│    ├─ Split x→g(tmp1), u(tmp2)     【共享: dg+du 链路】                     │
│    │                                                                         │
│    ├─ [HC] m_{x0} = I(g < c)       ← Compare(LT)+Select 【仅dg, 开区间】  │
│    ├─ [HC] g̃ = min(c, g)          ← Mins (覆写tmp1 g→g̃)                  │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     dg 链路专有计算 + 共享中间值                               │
│                                                                              │
│    ├─ 【共享】s = sigmoid(g̃)       ← Muls(-1)+Exp+Adds(1)+Div(1/result)    │
│    │                                    【dg+du 链路共享】                   │
│    ├─ 【共享】f = g̃·s = silu(g̃)   ← Mul (覆写tmp1 g̃→f)                  │
│    │                                    【dg+du 链路共享】                   │
│    │                                                                         │
│    ├─ silu' = s + f − f·s          ← Mul+Add+Sub (覆写s)                  │
│    │                                    【仅dg链路使用, 数值改写无溢出】     │
│    │                                                                         │
│    ├─ [HC] ũ = clip(u,−c,c)        ← Mins+Maxs                             │
│    │                                    【仅dg使用, du公式不含ũ】           │
│    │                                                                         │
│    ├─ 【共享】w_t = broadcast(weight)← GetValue+Duplicate                   │
│    │                                    【dg+du 链路共享, HTK=1】           │
│    ├─ 【共享】m_r = I(r < trunc)    ← groupIndex mask                       │
│    │                                    【dg+du 链路共享, HGI=1】           │
│    │                                                                         │
│    ├─ dg = dy · silu' · ũ · w_t · m_{x0} · m_r                            │
│    │   ← MicroAPI::Mul 链 (覆写tmp1 f→dg)                                  │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
              Cast dg → gradX[:,:H] ← MicroAPI::Cast+DataCopy
```

#### 7.3.4 du 链路详细数据流（∂L/∂x_up）

**公式**：`du = grad_output · f · w_t · m_{x1} · m_r`

**穿过前向操作**：F0(m_r) → F2(clip u→ũ) → F5(乘f=silu(g̃)) → F6(乘w_t)

**关键特征**：du 链路**不使用 ũ 和 silu'**，而是直接使用 **f = silu(g̃)** 作为乘数。f 来自 dg 链路的 sigmoid+silu 计算（共享节点）。du 中的 m_{x1} 来自 u 分支（与 dg 的 ũ 共享计算来源 u，但 m_{x1} 是 du 独有的 mask）。

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            共享输入处理                                       │
│                                                                              │
│  CopyIn(gradOutput, x)              ← DataCopyPad GM→UB (__VEC_SCOPE__ 外) │
│    │                                                                         │
│    ├─ Cast gradOutput→dyF32         【共享: dg+du+dw 三链路】                │
│    ├─ Cast x→xF32                  【共享: dg+du 链路】                     │
│    ├─ Split x→g(tmp1), u(tmp2)     【共享: dg+du 链路】                     │
│    │                                                                         │
│    ├─ [HC] m_{x1} = I(-c<u<c)      ← Compare(LT/GT)+Select+Mul            │
│    │                                    【仅du, 开区间: u=±c→m=0】         │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     du 链路专有计算 + 共享中间值                               │
│                                                                              │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ du 链路直接使用 f = silu(g̃)，不需要 silu' 和 ũ                     │ │
│    │ (du = dy·f·w_t·m_{x1}·m_r, 注意公式中没有 ũ)                       │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│    ├─ 【共享】g̃ = min(c, g)         ← 来自dg链路                           │
│    │                                    【dg+du 链路共享】                   │
│    ├─ 【共享】s = sigmoid(g̃)         ← 来自dg链路                           │
│    │                                    【dg+du 链路共享】                   │
│    ├─ 【共享】f = g̃·s = silu(g̃)    ← 来自dg链路                           │
│    │                                    【dg+du 链路共享, du直接使用f】     │
│    │                                                                         │
│    ├─ 【共享】w_t = broadcast(weight)← GetValue+Duplicate                   │
│    │                                    【dg+du 链路共享, HTK=1】           │
│    ├─ 【共享】m_r = I(r < trunc)     ← groupIndex mask                       │
│    │                                    【dg+du 链路共享, HGI=1】           │
│    │                                                                         │
│    ├─ du = dy · f · w_t · m_{x1} · m_r                                     │
│    │   ← MicroAPI::Mul 链 (存入 tmp3[off_du])                               │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
              Copy du → tmp2         ← MicroAPI::DataCopy (覆写 ũ→du)
              Cast du → gradX[:,H:] ← MicroAPI::Cast+DataCopy
```

#### 7.3.5 dw 链路详细数据流（∂L/∂weight）

**公式**：`grad_weight = Σ(grad_output · y_origin) along hidden dimension`

**穿过前向操作**：仅穿过 F6（乘weight），沿 hidden 维 reduce

**关键特征**：dw 链路是最独立的链路——**不依赖 g̃、ũ、f、silu'、m_{x0}、m_{x1}、w_t、m_r**。仅依赖 dyF32 和 yOrigin。**gradWeight 公式不含任何 clamp mask**（F6 与 clamp 无关，clip 的饱和效应已体现在 ũ 里，但 gradWeight 使用 yOrigin 而非 f·ũ）。

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            共享输入处理                                       │
│                                                                              │
│  CopyIn(gradOutput, [yOrigin])      ← DataCopyPad GM→UB (__VEC_SCOPE__ 外) │
│    │                                                                         │
│    ├─ Cast gradOutput→dyF32         【共享: dg+du+dw 三链路】                │
│    ├─ CopyIn yOrigin→yOriginQ       [仅 HTK=1 且 HAS_Y_ORIGIN=1]           │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     dw 链路专有计算（最独立链路）                              │
│                                                                              │
│    ⚠️  dw 链路不使用以下共享节点:                                            │
│        g̃, ũ, s, f, silu', m_{x0}, m_{x1}, w_t, m_r                        │
│                                                                              │
│    ├─ gradWeight_buf = dyF32 · yOrigin                                       │
│    │   ← MicroAPI::Mul                                                       │
│    │   【无 m_{x0}/m_{x1} mask! F6与clamp无关】                              │
│    │                                                                         │
│    ├─ gradWeight = ReduceSum(gradWeight_buf) along hidden                    │
│    │   ← MicroAPI::Add 累加 + DataCopyUnAlign scalar store                  │
│    │   【每行一个 FP32 scalar, 沿H维求和】                                   │
│    │                                                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
              CopyOut(gradWeight)    ← DataCopyPad UB→GM (__VEC_SCOPE__ 外)
```

> **约束**：weight 和 yOrigin 必须同时提供才能计算 gradWeight。仅提供 weight 而无 yOrigin 时，gradWeight 输出全零。

#### 7.3.6 三链路合并输出

三条链路的最终输出在 Kernel 内合并写出：

```
  dg (tmp1) ──→ Cast ──→ gradX[:,:H]  ──┐
                                         │  ← 交错拼回 gradX[T,2H] 或 [B,S,2H]
  du (tmp2) ──→ Cast ──→ gradX[:,H:]  ──┤
                                         │
  gradWeight ──→ [仅 HTK=1] ───────────┘──→ CopyOut(gradX, [gradWeight])
                                         ← DataCopyPad UB→GM (__VEC_SCOPE__ 外)
```

- gmOff = bOff_ + li × ubF_（全局行偏移）
- DataCopyPad 处理非对齐行数（rows 可能 < blkHA，padding 区域不参与计算）

---

## 8 双缓冲流水线

### 8.1 MTE2→V→MTE3 流水线时序图

当前迭代采用**单 tile 同步流水线**（非双缓冲重叠），因为：
1. RegBase 计算链长达 14 步，UB buffer 生命周期复杂（tmp1/tmp2 需跨多步保留）
2. 双缓冲需要双份 FP32 compute buffer，在 UB 紧张时不可行
3. vector-bound 算子的瓶颈在 V 引擎，MTE2/MTE3 开销占比小

**时序图（单 tile 同步）**：

```
时间轴 →

┌────────────────────────────────────────────────────────────────────┐
│ MTE2  │ CopyIn dy │ CopyIn x │ [CopyIn topk] │                    │
│       │───────────│──────────│───────────────│                    │
│ V     │           │ [__VEC_SCOPE__] Cast+Split│Mask│Clamp│Sig│Silu│dw│du│silu'│dg│Cast│  │
│       │           │──────────│─────│─────│───│──│──│─────│──│────│  │
│ MTE3  │           │          │     │     │   │  │  │     │  │CopyOut││
│       │           │          │     │     │   │  │  │     │  │──────││
└────────────────────────────────────────────────────────────────────┘

tile 0                    tile 1                    tile 2
─────────────────────────────────────────────────────────────────────
```

> **后续迭代优化**：当 UB 资源允许（arch35 大 UB），可启用双缓冲重叠：tile N 的 `__VEC_SCOPE__` 计算与 tile N+1 的 MTE2 拷入并行执行。需要 dyQ/xQ 的 DB=2 支持两份输入 buffer 轮转。

### 8.2 __VEC_SCOPE__ 与 Pipeline 同步

**RegBase 同步机制**：

- **MTE2→V 切换**：通过 EnQue/DeQue 机制天然同步（EnQue 确保 MTE2 写入完成，DeQue 确保 V 读取前数据就绪）
- **V 内部**：`__VEC_SCOPE__` 内的 MicroAPI 操作是寄存器级同步，无需 PipeBarrier。同一 scope 内 RegTensor 操作天然顺序执行
- **V→MTE3 切换**：通过 EnQue/DeQue 机制天然同步（V 写完 UB 后 EnQue，MTE3 DeQue 后拷出 GM）

**关键点**：RegBase 下不再需要 `PipeBarrier<PIPE_V>()`（MemBase/SIMD 下的 Vector 引擎屏障）。`__VEC_SCOPE__` 内的 MicroAPI 寄存器操作天然串行完成。跨 scope 的数据传递通过 UB `__local_mem__` 地址访问保证一致性。

### 8.3 DB_BUFFER=2 的具体 Queue 配置

| Queue | DB数 | 原因 |
|-------|------|------|
| dyQ | 2 | 支持双缓冲轮转：tile N 的 gradOutput 在 buffer A，tile N+1 的 gradOutput 在 buffer B |
| xQ | 2 | 同 dyQ，支持双缓冲 |
| weightQ | 1 | weight 数据量小（rows × 4B），双缓冲收益低 |
| dxOutQ | 1 | 输出在 V→MTE3 后一次性写出，无需双缓冲 |
| gradWeightOutQ | 1 | 同 dxOutQ |

> **当前实现**：dyQ/xQ 的 DB=2 已在 InitBuffer 中配置，但真正的双缓冲重叠尚未启用（tile N 的 `__VEC_SCOPE__` 与 tile N+1 的 MTE2 并行需要额外的同步机制）。当前 DB=2 的作用是提供 buffer 轮转空间。

**双缓冲完整启用条件（迭代四）**：
1. UB 资源足以容纳双份 input/output buffer
2. `__VEC_SCOPE__` 计算可以与下一个 tile 的 DataCopyPad 并行
3. 需引入 `TPipe` 的 Event 同步机制

---

## 9 特殊路径处理

### 9.1 clamp 缺省时的 if constexpr 剪枝

当 `HAS_CLAMP = 0` 时，以下代码块通过 `if constexpr` 在编译期完全消除：

```cpp
if constexpr (HC) {   // HC = HAS_CLAMP
    // 整个 mask 子图被剪枝：
    // - MicroAPI::Compare(cmpMask, vregG, c_, CMPMODE::LT, preg) → 消除  (开区间: I(x0<c))
    // - MicroAPI::Select(vregMX0, vregOne, vregZero, cmpMask, preg) → 消除
    // - MicroAPI::Compare(cmpLt, vregU, c_, CMPMODE::LT, preg) → 消除   (开区间: I(x1<c))
    // - MicroAPI::Compare(cmpGt, vregU, -c_, CMPMODE::GT, preg) → 消除  (开区间: I(x1>-c))
    // - MicroAPI::Mul(vregMX1, vregMX1, vregMgt, preg) → 消除
    // - MicroAPI::Mins(vregG, vregG, c_, preg) → 消除
    // - MicroAPI::Mins(vregU, vregU, c_, preg) → 消除
    // - MicroAPI::Maxs(vregU, vregU, -c_, preg) → 消除
}

// dg 公式中 m_{x0} 乘入：
if constexpr (HC) {
    MicroAPI::Mul(vregDg, vregDg, vregMX0, preg);  → 消除（m_{x0}≡1）
}

// du 公式中 m_{x1} 乘入：
if constexpr (HC) {
    MicroAPI::Mul(vregDu, vregDu, vregMX1, preg);  → 消除（m_{x1}≡1）
}
```

**效果**：HAS_CLAMP=0 时，UB 中 tmp3 不分配 m_{x0}/m_{x1} 子区域（tmp3Units 减少 2），消除 3 次 MicroAPI::Compare + 3 次 MicroAPI::Select + 3 次 MicroAPI::Mins/Maxs + 2 次 MicroAPI::Mul = **11 次 API 调用**，以及对应的 RegTensor 声明。

### 9.2 groupIndex 的 m_r 过滤逻辑（RegBase 下 per-row 零化）

RegBase VL 循环按 H 维度遍历（每 VL=64 个元素可能跨行边界），无法在 VL 循环内按行过滤 m_r。采用**后置零化**策略：

```cpp
// Process() 入口
int64_t trunc_ = td_->totalRows;  // 默认全部行有效
if constexpr (HGI) {
    // Read groupIndex [G] INT64 tensor from GM, accumulate trunc
    int64_t trunc = 0;
    for (int64_t g = 0; g < td_->groupIndexG; g++) {
        trunc += groupIndexGm_.GetValue(g);
    }
    trunc_ = min(max(trunc, 0), td_->totalRows);
}

// 截断本核有效行数
if (bOff_ >= trunc_) return;
int64_t effLen = min(bLen_, trunc_ - bOff_);

// m_r 后置零化：对超出 trunc 的行，用 MicroAPI::Duplicate(0.0) 覆写 dg/du
if constexpr (HGI) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vregZero;
        AscendC::MicroAPI::MaskReg preg;
        AscendC::MicroAPI::Duplicate(vregZero, (float)0.0);

        for (int64_t r = effLen; r < rows; r++) {  // rows beyond trunc
            uint32_t sregH = HA_;
            uint16_t vfLoopH = (HA_ + VL - 1) / VL;
            for (uint16_t j = 0; j < vfLoopH; j++) {
                preg = AscendC::MicroAPI::UpdateMask<float>(sregH);
                // Zero out dg row r in tmp1
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                    gTildeAddr + r * HA_ + j * VL, vregZero, preg);
                // Zero out du row r in tmp2
                AscendC::MicroAPI::DataCopy<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(
                    uTildeAddr + r * HA_ + j * VL, vregZero, preg);
            }
        }
    }
}
```

> **与 MemBase/SIMD 的差异**：MemBase 下使用 Muls 逐行乘 mrVal (1.0/0.0)，在 du/dg 计算同时完成 m_r 乘入。RegBase 下 VL 循环无法按行过滤，改为后置零化（完成所有计算后，对超出 trunc 的行用 Duplicate(0.0) 覆写）。
> **确定性说明**：行 0..trunc-1 为确定性计算，行 trunc..totalRows-1 的梯度被零化但**不保证确定性**（groupIndex 提供时的约定）。

### 9.3 overflow mode 的 save/restore

RegBase 模式下，Init() 首行调用 `SetFloatOverflowModeForRegbase()`：

```cpp
// In kernel class Init():
#if (__NPU_ARCH__ == 3510)
    // For BF16/FP16 output (Cast from FP32), enable saturation mode
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    // Only needed when output dtype involves downcast (BF16/FP16)
    // FP32 output does not need overflow mode change
    if constexpr (!IsSameType<inType, float>::value) {
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }
#endif
```

**.cpp 中的 save/restore**：

```cpp
// Before kernel dispatch:
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

// After kernel dispatch:
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
```

> **FLOAT_OVERFLOW_MODE_CTRL** = 60（控制寄存器位位置）。设为 0 启用 Cast 操作的 Saturation 模式，防止 FP32→BF16/FP16 下溢出溢出。FP32 输出不需要此设置。

### 9.4 yOrigin 依赖路径

**关键变更**：yOrigin 在新公式中不再是可选优化，而是 gradWeight 计算的必要输入。

**v1 实现**：当 weight 提供时，yOrigin 必须同时提供才能计算 gradWeight：

```cpp
// gradWeight = Σ(grad_output · y_origin) along hidden dimension
if constexpr (HTK) {
    if constexpr (HAS_Y_ORIGIN) {
        // 正常路径：从 yOrigin 读取 FP32 值，计算 gradWeight_buf = grad_output · y_origin
        // yOrigin 已通过 yOriginQ 拷入 UB，Cast 到 FP32 后存储在 yOriginF32Buf
    } else {
        // weight 提供但 yOrigin 未提供：gradWeight 输出全零
        // （这是配置错误场景，aclnn层应做校验；kernel层兜底输出全零）
    }
}
```

> **v1 策略**：HAS_Y_ORIGIN 模板参数控制 yOrigin 是否用于 gradWeight 计算。当 HAS_Y_ORIGIN=0 且 HAS_TOPK_WEIGHT=1 时，gradWeight 输出全零。
> **迭代四扩展**：HAS_Y_ORIGIN=1 时，从 yOrigin 恢复 f = silu(g̃)，跳过步骤 D 中的 `f = g̃ · s` 计算，节省 1 次 Mul。

### 9.5 非对齐 shape 的处理

**H 维对齐**：不再约束 H % 16 == 0，H 维对齐由 kernel 内部 `AlignUp(H, FP32_ALIGN)` 处理。

**行数非对齐（最后 tile 的 rows < blkH）**：RegBase 下通过 `UpdateMask` 处理尾部：

```cpp
uint32_t sreg = rows * HA_;  // 实际有效元素数
uint16_t vfLoop = (rows * HA_ + VL - 1) / VL;

for (uint16_t j = 0; j < vfLoop; j++) {
    preg = AscendC::MicroAPI::UpdateMask<float>(sreg);
    // sreg 自动减 VL，最后一轮 preg 仅覆盖剩余元素
    // ...
}
```

> **与 MemBase 的差异**：MemBase 使用 DataCopyPad + AlignUp(rows, 8) + SetVectorMask 处理非对齐。RegBase 使用 `UpdateMask` 在寄存器级精确控制有效元素数，多余位置由 MaskMergeMode::ZEROING 自动填零。

**DataCopyPad GM→UB 输入拷入**：仍在 `__VEC_SCOPE__` 外使用高层 DataCopyPad 处理非对齐行数（rows 为实际有效行数）。

### 9.6 T=0 空 tensor 的早期退出

```cpp
// .cpp: totalRows == 0 → return directly
if (td->totalRows == 0) { return; }

// Kernel Process():
if (bLen_ <= 0) return;

// Tiling: totalRows == 0 → blkH=0, ubMaxPair=0
// SetBlockDim(1) — 仅 1 核，不执行
```

---

## 10 确定性计算路径

### 10.1 确定性需求

| 输出 | 确定性要求 | 原因 |
|------|-----------|------|
| gradX | 天然确定 | 逐元素计算（RegBase VL 循环），无跨核 reduce；但 groupIndex 提供时，行 trunc..totalRows-1 不保证确定性 |
| gradWeight | 需保证确定性 | hidden 维 ReduceSum，多核 hidden 切分时累加顺序非确定 |

### 10.2 num_block_h=1 时天然确定的判断

当前迭代 `splitHidden = 0`，即 `num_block_h = 1`（hidden 不切核）。

**在此条件下**：
- 每行的 gradWeight ReduceSum 在单核内完成（MicroAPI::Add 累加 + DataCopyUnAlign 存储单 scalar）
- 不同核处理不同行，核间无 gradWeight 累加依赖
- 每核的 gradWeight 输出独立写入 GM 的不同行区间
- **天然确定**：相同输入 → 相同输出，无需额外机制

```cpp
// splitHidden=0 时，每核独立计算本核行的 gradWeight
// __VEC_SCOPE__ { Add累加 + DataCopyUnAlign } → 单核内 reduce
// 写入 gradWeightGm_[gmOff + r] → 每行独立 GM 地址
// 无跨核累加 → 天然确定
```

### 10.3 gradWeight 二阶段 reduce 实现方案（splitHidden=1 时启用）

**方案选择**：workspace + 二阶段 reduce（默认确定性路径），不使用 AtomicAdd。

**方案 A：workspace + 第二次 Kernel 调用（推荐）**

```
阶段一（主 Kernel, RegBase __VEC_SCOPE__):
  1. 每核计算本核的 partial_gradWeight[T]（每行一个 float）
     — 使用 MicroAPI::Add 累加 + DataCopyUnAlign 存储 scalar
  2. 写入 workspace[blockIdx × T ... (blockIdx+1) × T - 1]

阶段二（reduce Kernel，单核执行，同样使用 RegBase）:
  1. 从 workspace 读取所有核的 partial_gradWeight
  2. 对每行 t：MicroAPI::Add 累加(partial_gradWeight[t] from all cores) → final_gradWeight[t]
  3. 写入 gradWeightGm_[t]
```

| 项目 | 值 |
|------|---|
| workspace 大小 | usedCoreNum × T × sizeof(float) |
| 阶段二核数 | 1 |
| 精度损失 | 无（FP32 累加） |
| 性能影响 | 多一次 GM 往返，约 5%~10% |

**方案 B：单 Kernel 内分阶段（替代方案）**

```
单 Kernel 内：
  1. 每核在 __VEC_SCOPE__ 计算 partial_dw[T]
  2. 写入 workspace[blockIdx × T]
  3. 核间同步等待所有核完成（AscendC 无原生跨核屏障，实现复杂）
  4. 核 0 负责读 workspace 并在 __VEC_SCOPE__ 做 final reduce
```

> **选择方案 A 的原因**：方案 B 需要核间同步，实现复杂度高。方案 A 利用 CANN runtime 的第二次 kernel 调用机制，天然提供核间同步。

### 10.4 确定性控制接口

```cpp
// Host 端通过 aclrtCtxSetSysParamOpt 开启确定性模式
// 默认即为确定性路径（splitHidden=0 时天然确定；splitHidden=1 时使用 workspace 二阶段）
// 无需额外环境变量控制
//
// groupIndex 确定性说明：
// - 当 groupIndex 提供时：行 0..trunc-1 确定性，行 trunc..totalRows-1 不保证确定性
// - 当 groupIndex 未提供时：所有行确定性
```

---

## 11 精度要求

新精度标准

---

## 12 边界处理

| 场景 | 处理 |
|------|------|
| g = c (clamp boundary) | m_{x0} = 0（开区间，x0=c 时 mask=0） |
| u = ±c (clip boundary) | m_{x1} = 0（开区间，x1=±c 时 mask=0） |
| dy = 0 | dxOut = 0, gradWeight = 0 |
| weight 为空 | w_t = 1, 不计算 gradWeight |
| clampLimit 未传入 | m_{x0}≡1, m_{x1}≡1, 编译期剪枝 |
| groupIndex 传入 | m_r mask：仅前 trunc 行为 1 |
| T = 0 (空tensor) | 所有输出为空tensor，不执行 kernel |
| clampLimit == 0 | gate 被钳到 ≤0, silu 输出 ≤0, 按公式计算不做短路 |
| 非对齐 rows (最后 tile) | DataCopyPad GM→UB + RegBase UpdateMask 处理尾部 |

---

## 13 spec.yaml 一致性映射

| spec.yaml 字段 | DESIGN.md 承接位置 | 说明 |
|----------------|-------------------|------|
| dtype_policy.supported_combinations | §2 参数规格（dtype列） | gradOutput/x/gradX 同 dtype，weight/gradWeight FP32，groupIndex INT64 |
| outputs[].shape_rule | §2 参数规格（shape列） | gradX=(T,2H) same as x, gradWeight=(T,1) derived |
| outputs[].dtype_rule | §2 参数规格（dtype列） | gradX=gradOutput.dtype, gradWeight=float32 fixed |
| broadcast | §2 参数规格 | none — 本算子不涉及 broadcast |
| math_semantics.formula | §3 梯度公式 + §7 计算流水线 | F0–F7分解 + dg/du/dw链式法则 + silu'改写 |
| boundary_conditions | §12 边界处理 | 开区间约定、clamp缺省、空tensor |
| extreme_inputs | §12 边界处理 | clampLimit=0, dy=0, g̃→+∞ |
| numerical_tolerance | §11 精度要求 | BF16双千分之一, FP32双万分之一 |
| determinism | §10 确定性计算 | 默认确定性，workspace二阶段reduce |
| numerical_stability.techniques | §3.3 + §7.2.8 + §7.2.2 | silu'改写 + MicroAPI::Compare FP32 mask + FP32 RegTensor 累计 |
| op.platform_constraints.supported_chips | §1 基本信息 | Ascend910PR/950DT |

---

## 14 SIMT Kernel 模板方案（arch35 Ascend950）

本章节描述 ClampedSwigluGrad 在 arch35 上除 RegBase SIMD（§4–§8）之外的另一种编程模型——**SIMT（Single Instruction Multiple Thread）**模板方案。两种模板共存于同一 `.cpp` 入口，通过 tiling key 选择路径。

### 14.1 两种模板对比

| 维度 | RegBase SIMD (`__simd_vf__`) | SIMT (`__simt_vf__`) |
|------|-------------------------------|----------------------|
| 执行模型 | 单指令驱动多数据通道（向量单元） | 多线程各自独立执行（线程级） |
| 计算粒度 | VL-sized 向量块（64 fp32 per VL） | per-thread 逐元素/逐行 |
| 数据搬运 | TPipe/TQue/TBuf + GM→UB→Register 三级 | `asc_ldcg/asc_stcg` 直接 GM per-thread |
| mask比较 | `MicroAPI::CompareScalar<CMPMode::LT/GT>` → `MaskReg` → `Select` | per-thread `if (val < c)` C 条件判断 |
| sigmoid/silu' | `MicroAPI::Exp/Div/Mul/Add/Sub` on RegTensor | `expf/1.0f/(1.0f+expf(-x))` scalar math |
| gradWeight reduce | `Add` accumulator loop + `DataCopyUnAlign` | Warp-level `asc_reduce_add` |
| UB 占用 | dyF32+xF32+tmp1+tmp2+tmp3 等多块 | 仅 groupIndex 读出（小量） |
| 溢出模式 | `SetFloatOverflowModeForRegbase()` + save/restore | 不需要 |
| H 对齐要求 | H 必须 AlignUp 到 VL=64 整数倍 | H 无对齐约束，自然处理尾部 |
| 调度方式 | `ASCENDC_TPL_SEL_PARAM` + `if constexpr (schMode)` | 同 RegBase，共享 `ASCENDC_TPL_SEL_PARAM` 48 组合 |
| Kernel task type | `KERNEL_TYPE_AIV_ONLY` | `KERNEL_TYPE_AIV_ONLY` |

**路径选择策略**（由 tiling schMode 决定）：
- **totalRows < coreNumAll/2 或 H < VL/2 (=32)** → schMode=1（SIMT），行数或H填不满一半并行度
- **totalRows ≥ coreNumAll/2 且 H ≥ VL/2** → schMode=0（RegBase SIMD），向量批量吞吐更高；UpdateMask 支持任意长度 H

### 14.2 SIMT Kernel 类设计

```cpp
template <typename inType, bool HAS_CLAMP, bool IS_WEIGHT, bool IS_GROUP_INDEX>
class ClampedSwigluGradSimt {
    // ── GM raw pointers（SIMT 不需要 GlobalTensor，直接 __gm__ T*）───
    __gm__ inType*  dyAddr_;
    __gm__ inType*  xAddr_;
    __gm__ float*   weightAddr_;
    __gm__ inType*  yOriginAddr_;
    __gm__ int64_t* groupIndexAddr_;
    __gm__ inType*  dxOutAddr_;
    __gm__ float*   gradWeightAddr_;

    // ── 参数 ──────────────────────────────────────────────────
    int64_t H_, dim2H_;
    int64_t totalRows_, trunc_;
    float c_;
    int64_t groupIndexG_;
    int64_t coreNumAll_;

    // ── 无 TPipe/TQue/TBuf ──────────────────────────────────
    // SIMT 直接 per-thread GM 访存，无需 UB staging
public:
    __aicore__ inline void Init(...);
    __aicore__ inline void Process();   // 调用 Simt::VF_CALL 启动 SIMT kernel
};
```

**与 RegBase SIMD 的关键差异**：
1. **无 TPipe/TQue/TBuf**：SIMT 不经 UB 中转，线程直接读写 GM
2. **GM 地址用 `__gm__ T*` raw pointer**：通过 `tensor.GetPhyAddr()` 获取后传入 SIMT kernel
3. **无溢出模式 save/restore**
4. **mask 用 C 条件判断**：`if (g < c)` 替代 `CompareScalar<CMPMode::LT>` → `MaskReg` → `Select`

### 14.3 SIMT Kernel 计算函数

```cpp
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREAD_NUM) inline void
ClampedSwigluGradSimtKernel(
    __gm__ inType* dyAddr, __gm__ inType* xAddr,
    __gm__ float* weightAddr, __gm__ inType* yOriginAddr,
    __gm__ inType* dxOutAddr, __gm__ float* gradWeightAddr,
    int64_t H, int64_t totalRows, int64_t trunc,
    float c, int64_t blockIdxOff, int64_t blockLen)
{
    // CUDA-style striding loop
    for (int64_t rowIdx = blockIdxOff + threadIdx.x;
         rowIdx < blockIdxOff + blockLen;
         rowIdx += blockDim.x) {

        float mrVal = 1.0f;
        if (IS_GROUP_INDEX) {
            mrVal = (rowIdx < trunc) ? 1.0f : 0.0f;
        }

        // ── per-row compute ────────────────────────────────────
        float wtVal = 1.0f;
        if (IS_WEIGHT) {
            wtVal = asc_ldcg(weightAddr + rowIdx);
        }

        float dwAccum = 0.0f;

        for (int64_t col = 0; col < H; col++) {
            // Load: per-thread GM read (with cache hint)
            float dyVal = (float)asc_ldcg(dyAddr + rowIdx * H + col);
            float gVal  = (float)asc_ldcg(xAddr  + rowIdx * dim2H + col);        // gate
            float uVal  = (float)asc_ldcg(xAddr  + rowIdx * dim2H + H + col);     // up

            // ── F1/F2: clamp/clip (open interval) ─────────────
            float mg = 1.0f, mu = 1.0f;
            if (HAS_CLAMP) {
                mg = (gVal < c) ? 1.0f : 0.0f;       // I(g < c), 开区间
                mu = (uVal < c && uVal > -c) ? 1.0f : 0.0f;  // I(-c < u < c)
                gVal = fminf(gVal, c);                 // g̃ = min(c, g)
                uVal = fminf(fmaxf(uVal, -c), c);      // ũ = clip(u, -c, c)
            }

            // ── F3: sigmoid s = 1/(1+exp(-g̃)) ───────────────
            float negG = -gVal;
            float expNegG = expf(negG);
            float s = 1.0f / (1.0f + expNegG);

            // ── F4: silu f = g̃ · s ────────────────────────────
            float f = gVal * s;

            // ── F5: silu' = s + f − f·s ────────────────────────
            float sp = s + f - f * s;

            // ── F6: dg = dy·silu'·ũ·w_t·m_{x0}·m_r ────────────
            float dg = dyVal * sp * uVal * wtVal * mg * mrVal;

            // ── F7: du = dy·f·w_t·m_{x1}·m_r ──────────────────
            float du = dyVal * f * wtVal * mu * mrVal;

            // ── F8: gradWeight = Σ(dy·y_origin) (NO mask!) ──
            if (IS_WEIGHT) {
                float yoVal = (float)asc_ldcg(yOriginAddr + rowIdx * H + col);
                dwAccum += dyVal * yoVal;
            }

            // ── Store: per-thread GM write ──────────────────────
            dxOutAddr[rowIdx * dim2H + col]      = (inType)dg;   // dg → gate slot
            dxOutAddr[rowIdx * dim2H + H + col]  = (inType)du;   // du → up slot
        }

        // ── gradWeight: warp-level reduce ──────────────────────
        if (IS_WEIGHT) {
            float gwVal = asc_reduce_add(dwAccum);  // warp-level sum
            // Only lane 0 writes; stride loop ensures each row covered by exactly one warp segment
            if (threadIdx.x % WARP_SIZE == 0) {
                asc_stcg(gradWeightAddr + rowIdx, gwVal);
            }
        }
    }
}
```

**关键设计点**：

1. **mask 用 C 条件判断**：`(gVal < c)` 直接判断，无需 CompareScalar + Select 流程
2. **sigmoid 用 scalar math**：`expf()` / `1.0f/(1.0f+expf(-x))` 替代 MicroAPI::Exp/Div
3. **clamp/clip 用 scalar math**：`fminf()` / `fmaxf()` 替代 MicroAPI::Mins/Maxs
4. **gradWeight 用 warp reduce**：`asc_reduce_add()` 替代 Add accumulator loop + DataCopyUnAlign
5. **GM 存取用 cache hint**：`asc_ldcg()` / `asc_stcg()` 替代 DataCopyPad GM↔UB 搬运
6. **类型转换**：`(inType)dg` implicit Cast 替代 MicroAPI::Cast + DataCopy<StoreDist::DIST_PACK_B32>

### 14.4 SIMT Kernel 启动方式

```cpp
// Process() 中调用 SIMT kernel
__aicore__ inline void ClampedSwigluGradSimt::Process()
{
    // 获取 GM raw pointer
    __gm__ inType* dyAddr   = (__gm__ inType*)dyGm_.GetPhyAddr();
    __gm__ inType* xAddr    = (__gm__ inType*)xGm_.GetPhyAddr();
    __gm__ float*  wAddr    = IS_WEIGHT ? (__gm__ float*)weightGm_.GetPhyAddr() : nullptr;
    __gm__ inType* yoAddr   = IS_WEIGHT ? (__gm__ inType*)yOriginGm_.GetPhyAddr() : nullptr;
    __gm__ inType* dxAddr   = (__gm__ inType*)dxOutGm_.GetPhyAddr();
    __gm__ float*  gwAddr   = IS_WEIGHT ? (__gm__ float*)gradWeightGm_.GetPhyAddr() : nullptr;

    // 计算线程配置
    int64_t threadNum = min(totalRows_, MAX_THREAD_NUM);
    int64_t blockLen  = (totalRows_ + coreNumAll_ - 1) / coreNumAll_;
    int64_t blockIdxOff = GetBlockIdx() * blockLen;

    // 启动 SIMT kernel
    Simt::VF_CALL<ClampedSwigluGradSimtKernel<inType, HAS_CLAMP, IS_WEIGHT, IS_GROUP_INDEX>>(
        Simt::Dim3(threadNum),
        dyAddr, xAddr, wAddr, yoAddr, dxAddr, gwAddr,
        H_, totalRows_, trunc_, c_, blockIdxOff, blockLen);
}
```

**注意**：`Simt::VF_CALL` 是 C++ 风格 SIMT kernel 启动，等价于 C 风格的 `asc_vf_call`。

### 14.5 .cpp 双路径 dispatch（if constexpr schMode 模板参数）

> **实际实现方案**：采用 `if constexpr (schMode)` 模板参数编译期分发，
> 参考 `avg_pool_v2_grad_apt.cpp` 的 `if constexpr (schMode == TPL_SIMT_KERNEL)` 模式。
> SIMT 和 RegBase 共享同一 `ASCENDC_TPL_SEL_PARAM` 框架（48 组合），
> 通过 tiling_key.h 中新增 `schMode` 维度（0=RegBase, 1=SIMT）区分路径。

```cpp
// tiling_key.h 新增 schMode 维度
#define TPL_REGBASE_KERNEL 0
#define TPL_SIMT_KERNEL 1

ASCENDC_TPL_ARGS_DECL(
    ClampedSwigluGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, 0, 1),  // ← 新增第五维
    ASCENDC_TPL_UINT_DECL(hasClamp, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(isWeight, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(isGroupIndex, 1, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_DATATYPE_DECL(dType, C_DT_BF16, C_DT_FLOAT16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)));

// clamped_swiglu_grad.cpp 入口
template <uint64_t SCH_MODE, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_GROUP_INDEX, typename DType>
__global__ __aicore__ void clamped_swiglu_grad(...)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);  // SIMT 和 RegBase 均用 AIV_ONLY
    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);

    if constexpr (SCH_MODE == TPL_SIMT_KERNEL) {
        ClampedSwigluGradSimt<DType, HAS_CLAMP, HAS_WEIGHT, HAS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    } else {
        ClampedSwigluGradBase<DType, HAS_CLAMP, HAS_WEIGHT, HAS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    }
}
```

**关键设计决策**：
1. **编译期分发**：`if constexpr` 确保每条路径独立编译，SIMT `.o` 和 RegBase `.o` 正确链接
2. **共享 TilingData**：SIMT 和 RegBase 使用同一个 `ClampedSwigluGradTilingData` struct
3. **共享 KERNEL_TYPE**：两条路径均使用 `KERNEL_TYPE_AIV_ONLY`（SIMT 通过 `Simt::VF_CALL` 启动）
4. **48 组合**：schMode(2) × hasClamp(2) × isWeight(2) × isGroupIndex(2) × dType(3) = 48

### 14.6 TilingData 扩展字段

SIMT/RegBase 双路径共用简化后的 `ClampedSwigluGradTilingData` struct（10 字段，见 §5.1）。路径选择由 `schMode_` 编译期模板参数控制（`ASCENDC_TPL_UINT_SEL(schMode)`），无需在 struct 中冗余存储 `isSimt` 字段。

**路径选择算法**（在 tiling.cpp CalcTilingStrategy 中）：

```cpp
constexpr int64_t VL_FP32_ARCH35 = 64;
schMode_ = ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2))
           ? TPL_SIMT_KERNEL : TPL_REGBASE_KERNEL;
```

**ASCENDC_TPL_SEL_PARAM 扩展**（SetTilingData 中）：

```cpp
ASCENDC_TPL_SEL_PARAM(
    tilingContext,
    static_cast<uint32_t>(schMode_),       // SIMT/RegBase 路径选择
    static_cast<uint32_t>(hasClamp_),
    static_cast<uint32_t>(isWeight_),
    static_cast<uint32_t>(isYOrigin_),
    static_cast<uint32_t>(isGroupIndex_),
    static_cast<uint32_t>(gradOutputDtype));
```

### 14.7 BF16/FP16 类型处理

SIMT 中 BF16/FP16 的读写需要特殊处理：

```cpp
// SIMT kernel 内部的 BF16/FP16 处理
// 读：asc_ldcg 返回 bfloat16_t/half → 需要 Cast 到 float
float dyVal;
if constexpr (IsSameType<inType, float>::value) {
    dyVal = asc_ldcg(dyAddr + rowIdx * H + col);
} else {
    // BF16/FP16 → FP32 Cast（使用 SIMT Cast helper）
    inType rawVal = asc_ldcg(dyAddr + rowIdx * H + col);
    dyVal = SimtCast<inType, float>(rawVal);  // 需定义 __simt_callee__ Cast helper
}

// 写：float → BF16/FP16 Cast 后 asc_stcg
if constexpr (IsSameType<inType, float>::value) {
    asc_stcg(dxOutAddr + ..., dg);
} else {
    inType outVal = SimtCast<float, inType>(dg);
    asc_stcg(dxOutAddr + ..., outVal);
}
```

**BF16/FP16 Cast helper**（需定义为 `__simt_callee__` 函数）：

```cpp
__simt_callee__ inline float B16ToB32(bfloat16_t val) { ... }
__simt_callee__ inline bfloat16_t B32ToB16(float val) { ... }
__simt_callee__ inline float F16ToB32(half val) { ... }
__simt_callee__ inline half B32ToF16(float val) { ... }
```

### 14.8 groupIndex 处理

SIMT 中 groupIndex 的处理：

```cpp
// Init 阶段：从 GM 读出 groupIndex，计算 trunc
__aicore__ inline int64_t ComputeTrunc()
{
    int64_t trunc = totalRows_;
    if (IS_GROUP_INDEX) {
        trunc = 0;
        for (int64_t g = 0; g < groupIndexG_; g++) {
            trunc += asc_ldcg(groupIndexAddr_ + g);
        }
        trunc = min(trunc, totalRows_);
        if (trunc < 0) trunc = 0;
    }
    return trunc;
}
```

**注意**：SIMT kernel 内的 mrVal 通过参数 `trunc` 传入，在 kernel 内用 `if (rowIdx < trunc)` 判断，不需要从 GM 再读 groupIndex。

### 14.9 gradWeight Warp Reduce 详解

```cpp
// SIMT kernel 内 gradWeight 的 warp-level reduce
if (IS_WEIGHT) {
    float dwAccum = 0.0f;
    for (int64_t col = 0; col < H; col++) {
        float dyVal = ...;
        float yoVal = asc_ldcg(yOriginAddr + rowIdx * H + col);
        dwAccum += dyVal * yoVal;  // Σ(dy · yOrigin)
    }

    // Warp-level reduce add
    float gwVal = asc_reduce_add(dwAccum);

    // 只有线程 0（或 warp 内 lane 0）写结果
    if (threadIdx.x % 32 == 0) {
        asc_stcg(gradWeightAddr + rowIdx, gwVal);
    }
}
```

**多 warp 处理**：当 `threadNum > 32`（多个 warp 处理同一行），需要跨 warp 同步：
- 方案 A：每行只分配 1 warp（`threadNum = min(rowsPerCore, 32)`），避免跨 warp 同步
- 方案 B：使用 `asc_syncthreads()` + 共享 UB buffer 做跨 warp 累加
- **推荐方案 A**：每行 1 warp，简单且无冲突

### 14.10 文件结构

```
op_kernel/
  arch35/
    clamped_swiglu_grad_regbase_tiling.h   ← 共享 TilingData（新增 useSimtPath + threadNumPerBlock）
    clamped_swiglu_grad_simt.h             ← SIMT kernel 类
    clamped_swiglu_grad_simd.h             ← RegBase SIMD kernel 类（替代旧 .hpp）
  clamped_swiglu_grad_tiling_key.h        ← RegBase SIMD template dispatch
  clamped_swiglu_grad.cpp             ← 双路径入口（SIMT + RegBase SIMD dispatch）
  CMakeLists.txt                          ← COMPUTE_UNITS ascend950
```

### 14.11 精度注意事项

| 注意点 | SIMT 处理方式 |
|--------|--------------|
| mask 在 FP32 下计算 | per-thread `if (val < c)` 天然在 float 精度，无 BF16 边界抖动 |
| silu' 数值改写 | `s + f - f*s` 与 RegBase 一致，per-thread scalar 无溢出风险 |
| BF16 Cast 精度 | `SimtCast` 使用 `CAST_RINT` 舍入模式，与 RegBase `castTraitB322B16` 一致 |
| gradWeight 精度 | warp reduce 累加在 FP32，与 RegBase FP32 RegTensor 累加一致 |

### 14.12 spec.yaml 一致性映射（SIMT 新增）

| spec.yaml 字段 | 对应章节 | SIMT 特殊说明 |
|----------------|---------|---------------|
| op.execution_paths | §14 | SIMT 路径在 H≤512 或 H 不对齐时自动选择 |
| numerical_stability.techniques | §14.11 | mask 用 C 条件判断（float 精度），silu' 改写一致 |
| op.platform_constraints.supported_chips | §1 + §14 | SIMT 和 RegBase SIMD 均仅支持 Ascend950 |

---

## 14 SIMT Kernel 模板方案（arch35 Ascend950）

本章节描述 ClampedSwigluGrad 算子在 arch35 上除 RegBase SIMD（§4-§8）之外的另一种编程模型——**SIMT（Single Instruction Multiple Thread）**模板方案。

### 14.1 为什么需要 SIMT 模板

| 场景 | RegBase SIMD (`__simd_vf__`) | SIMT (`__simt_vf__`) |
|------|-------------------------------|----------------------|
| 数据搬运 | 需要 TPipe/TQue/TBuf + GM→UB→Register 三级搬运 | 直接 `asc_ldcg/asc_stcg` per-thread GM 访存 |
| 计算粒度 | VL-sized 向量块（64 fp32 per VL） | 逐元素/逐行 per-thread |
| gradWeight reduce | MicroAPI::Add 累加器 loop + DataCopyUnAlign scalar store | Warp-level `asc_reduce_add` 一步完成 |
| UB 占用 | 需 dyF32/xF32/tmp1/tmp2/tmp3 等多块 UB buffer | 仅需 UB 存放 groupIndex 读出值（小量） |
| 溢出模式 | 需要 save/restore SetCtrlSpr<60> | 不需要 |
| 调度方式 | ASCENDC_TPL_SEL_PARAM 自动 24 组合 | TILING_KEY_IS 手动 24 分支 |
| 适用 H 范围 | H 必须对齐到 VL=64 的整数倍才能高效 | H 无对齐约束，per-thread 自然处理尾部 |

**核心优势**：SIMT 模板 UB 占用极低（几乎不占 UB），对 H 不对齐场景天然友好，gradWeight 的 warp reduce 更简洁。

**核心劣势**：per-thread 逐元素计算吞吐量低于 VL-sized 向量批量计算，大 H 场景下 RegBase SIMD 性能更优。

**选择策略**（tiling 决定）：
- H 小（H ≤ 512）或 H 不对齐时 → 选 SIMT 路径
- H 大且对齐（H ≥ 1024, H%64==0）时 → 选 RegBase SIMD 路径

### 14.2 SIMT Kernel 类架构

```cpp
template <typename inType, bool HAS_CLAMP, bool IS_WEIGHT, bool IS_GROUP_INDEX>
class ClampedSwigluGradSimt {
    // ── GM tensors ────────────────────────────────────────────
    __gm__ inType*  dyGmAddr_;       // gradOutput GM 地址
    __gm__ inType*  xGmAddr_;        // x GM 地址
    __gm__ float*   weightGmAddr_;   // weight GM 地址 (IS_WEIGHT=1)
    __gm__ inType*  yOriginGmAddr_;  // yOrigin GM 地址 (IS_WEIGHT=1)
    __gm__ int64_t* groupIndexGmAddr_; // groupIndex GM 地址 (IS_GROUP_INDEX=1)
    __gm__ inType*  dxOutGmAddr_;    // gradX GM 地址
    __gm__ float*   gradWeightGmAddr_; // gradWeight GM 地址 (IS_WEIGHT=1)

    // ── Tiling data ───────────────────────────────────────────
    int64_t H_, dim2H_;
    int64_t totalRows_;
    int64_t trunc_;
    float c_;            // clampLimit
    int64_t groupIndexG_;

    // ── 无 TPipe/TQue/TBuf ──────────────────────────────────
    // SIMT 模板直接 per-thread GM 访存，不需要 UB staging
public:
    __aicore__ inline ClampedSwigluGradSimt() {}

    __aicore__ inline void Init(
        GM_ADDR gradOutput, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
        float clampLimit, GM_ADDR gradX, GM_ADDR gradWeight,
        GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();
};
```

**与 RegBase SIMD 的关键差异**：
1. **无 TPipe/TQue/TBuf**：SIMT 不使用 UB staging，直接 `asc_ldcg/asc_stcg` per-thread GM 访存
2. **GM 地址存储为 `__gm__ T*` raw pointer**：通过 `GetPhyAddr()` 获取，传给 SIMT kernel
3. **无溢出模式 save/restore**：SIMT 不涉及 `SetFloatOverflowModeForRegbase()`

### 14.3 SIMT Kernel 入口函数

```cpp
extern "C" __global__ __aicore__ void clamped_swiglu_grad(
    GM_ADDR gradOutput, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
    float clampLimit, GM_ADDR gradX, GM_ADDR gradWeight,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);  // 混合 AIV 模式

    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tData, tiling);
    const ClampedSwigluGradTilingData* td = &tData;

    if (td->totalRows == 0) { return; }

    // TILING_KEY_IS 选择 SIMT 或 RegBase SIMD 路径
    if (TILING_KEY_IS(SIMT_PATH_KEY)) {
        ClampedSwigluGradSimt<...> op;
        op.Init(...);
        op.Process();
    } else if (TILING_KEY_IS(REGBASE_SIMD_PATH_KEY)) {
        // RegBase SIMD 路径（§4 方案）
        ...
    }
}
```

**KERNEL_TYPE 选择**：
- 纯 SIMT：`KERNEL_TYPE_AIV_ONLY`（与 RegBase 相同）
- 混合 SIMD+SIMT（SIMT 部分用 `asc_vf_call` 调用）：`KERNEL_TYPE_MIX_AIV_1_0`

### 14.4 SIMT 计算流水线

#### 14.4.1 Process() 主循环（__aicore__ host side）

```cpp
__aicore__ inline void Process()
{
    // 1. 从 GM 读取 groupIndex，计算 trunc（同 RegBase 方案）
    ComputeTrunc();

    // 2. 将所有 GM tensor 地址转换为 __gm__ raw pointer
    __gm__ inType*  dyAddr    = (__gm__ inType*)dyGm_.GetPhyAddr();
    __gm__ inType*  xAddr     = (__gm__ inType*)xGm_.GetPhyAddr();
    __gm__ inType*  dxOutAddr = (__gm__ inType*)dxOutGm_.GetPhyAddr();
    // ... weightAddr, yOriginAddr, gradWeightAddr

    // 3. Launch SIMT kernel
    //    每个线程处理一行：读 dy[r*H..], x[r*2H..], 计算 dg[r*H..], du[r*H..], 写 dxOut[r*2H..]
    //    gradWeight 用 warp-level reduce
    Simt::VF_CALL<ComputeGradSimt<inType, HAS_CLAMP, IS_WEIGHT, IS_GROUP_INDEX>>(
        Simt::Dim3(threadNum_, 1, 1),
        dyAddr, xAddr, dxOutAddr, weightAddr, yOriginAddr, gradWeightAddr,
        c_, trunc_, totalRows_, H_, dim2H_, groupIndexGmAddr_);
}
```

#### 14.4.2 ComputeGradSimt（__simt_vf__ kernel）

每个线程处理一行（或多行stride），核心逻辑：

```cpp
template <typename inType, bool HAS_CLAMP, bool IS_WEIGHT, bool IS_GROUP_INDEX>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREAD) inline void ComputeGradSimt(
    __gm__ inType*  dyAddr, __gm__ inType*  xAddr, __gm__ inType*  dxOutAddr,
    __gm__ float*   weightAddr, __gm__ inType* yOriginAddr, __gm__ float* gradWeightAddr,
    float c, int64_t trunc, int64_t totalRows, int64_t H, int64_t dim2H,
    __gm__ int64_t* groupIndexAddr)
{
    // ── Stride loop：每个线程按 stride=blockNum*blockDim.x 跨行 ──────────
    for (int64_t r = blockIdx.x * blockDim.x + threadIdx.x;
         r < totalRows;
         r += gridDim.x * blockDim.x) {

        // ── m_r 判定 ──────────────────────────────────────────
        float mrVal = 1.0f;
        if (IS_GROUP_INDEX) {
            mrVal = (r < trunc) ? 1.0f : 0.0f;
        }

        // ── 逐元素计算 dg/du ──────────────────────────────────
        // 每个线程遍历 H 个 hidden 维元素
        float dwAccum = 0.0f;  // gradWeight 累加器

        for (int64_t h = 0; h < H; h++) {
            // 直接 GM per-thread 读（asc_ldcg cache-hinted load）
            float dy_val  = LoadScalar(dyAddr, r * H + h);         // gradOutput[r, h]
            float g_val   = LoadScalar(xAddr, r * dim2H + h);      // x[r, h] (gate)
            float u_val   = LoadScalar(xAddr, r * dim2H + H + h);  // x[r, H+h] (up)

            // F1+F2: clamp/clip（if HAS_CLAMP）
            float mg = 1.0f, mu = 1.0f;
            if (HAS_CLAMP) {
                mg = (g_val < c) ? 1.0f : 0.0f;   // 开区间 I(g<c)
                float mu_lt = (u_val < c) ? 1.0f : 0.0f;   // I(u<c)
                float mu_gt = (u_val > -c) ? 1.0f : 0.0f;  // I(u>-c)
                mu = mu_lt * mu_gt;                       // I(-c<u<c)
                g_val = fminf(g_val, c);     // g̃ = min(c, g)
                u_val = fmaxf(fminf(u_val, c), -c);  // ũ = clip(u, -c, c)
            }

            // F3: sigmoid s = 1/(1+exp(-g̃))
            float neg_g = -g_val;
            float exp_neg_g = expf(neg_g);
            float s = 1.0f / (1.0f + exp_neg_g);

            // F4: silu f = g̃·s
            float f = g_val * s;

            // F5: silu' = s + f - f·s
            float sp = s + f - f * s;

            // F6: dg = dy·silu'·ũ·w_t·m_{x0}·m_r
            float wt = 1.0f;
            if (IS_WEIGHT) {
                wt = asc_ldcg(weightAddr + r);  // weight[r] scalar
            }
            float dg_val = dy_val * sp * u_val * wt * mg * mrVal;

            // F7: du = dy·f·w_t·m_{x1}·m_r
            float du_val = dy_val * f * wt * mu * mrVal;

            // ── 写出 dg/du ───────────────────────────────────
            StoreScalar(dxOutAddr, r * dim2H + h, dg_val);
            StoreScalar(dxOutAddr, r * dim2H + H + h, du_val);

            // ── gradWeight 累加（if IS_WEIGHT）──────────────
            if (IS_WEIGHT) {
                float yo_val = LoadScalar(yOriginAddr, r * H + h);
                dwAccum += dy_val * yo_val;  // Σ(dy·yOrigin)
            }
        }

        // ── gradWeight warp-level reduce + GM store ─────────────
        if (IS_WEIGHT) {
            float dwResult = WarpReduceAdd(dwAccum);
            if (threadIdx.x % WarpSize == 0) {
                asc_stcg(gradWeightAddr + r, dwResult);
            }
        }
    }
}
```

**LoadScalar / StoreScalar 辅助函数**：

```cpp
__simt_callee__ inline float LoadScalar(__gm__ inType* addr, int64_t idx) {
    if constexpr (IsSameType<inType, float>::value) {
        return asc_ldcg(addr + idx);
    } else if constexpr (IsSameType<inType, bfloat16_t>::value) {
        // BF16: ld → Cast to FP32
        bfloat16_t raw = asc_ldcg(addr + idx);
        return Bfloat16ToFloat(raw);  // SIMT cast helper
    } else {  // half
        half raw = asc_ldcg(addr + idx);
        return HalfToFloat(raw);
    }
}

__simt_callee__ inline void StoreScalar(__gm__ inType* addr, int64_t idx, float val) {
    if constexpr (IsSameType<inType, float>::value) {
        asc_stcg(addr + idx, val);
    } else if constexpr (IsSameType<inType, bfloat16_t>::value) {
        bfloat16_t raw = FloatToBfloat16(val);
        asc_stcg(addr + idx, raw);
    } else {  // half
        half raw = FloatToHalf(val);
        asc_stcg(addr + idx, raw);
    }
}
```

### 14.5 SIMT gradWeight Reduce 方案

RegBase SIMD 路径用 MicroAPI::Add 累加器 loop + DataCopyUnAlign scalar store。

SIMT 路径用 **warp-level reduce**：

```
方案 A（推荐）：WarpReduceAdd
  1. 每线程在 H 循环内累加 dwAccum = Σ(dy·yOrigin)
  2. WarpReduceAdd(dwAccum) → warp 内 32 线程 reduce 到 lane 0
  3. 仅 lane 0 执行 asc_stcg 写出

方案 B（备选）：原子累加到 workspace
  1. 每线程在 H 循环内计算 dw_buf = dy·yOrigin
  2. asc_atomic_add(workspace + r, dw_buf) per element
  3. 最后从 workspace 读回 reduce 结果写出
  → 更复杂，仅用于需要跨 warp reduce 的超大 H 场景
```

**方案 A 适用条件**：H ≤ WarpSize×32 = 1024（单 warp 内一次 reduce 完成一行）。超出时需方案 B 或改用 RegBase SIMD。

### 14.6 SIMT vs RegBase SIMD 路径选择策略

tiling.cpp 通过 `schMode_` 模板参数选择路径（`ASCENDC_TPL_SEL_PARAM` 编译期分发）：

| 条件 | schMode | 选 SIMT 路径 | 选 RegBase SIMD 路径 |
|------|---------|-------------|---------------------|
| totalRows < coreNumAll/2 | 1 (TPL_SIMT_KERNEL) | ✓（行数填不满一半核） | ✗ |
| H < VL/2 (=32 for arch35) | 1 (TPL_SIMT_KERNEL) | ✓（H 填不满一半向量宽度） | ✗ |
| totalRows ≥ coreNumAll/2 && H ≥ VL/2 | 0 (TPL_REGBASE_KERNEL) | ✗ | ✓（VL批量吞吐高，UpdateMask支持任意H） |

**tiling 决策逻辑**：

```cpp
constexpr int64_t VL_FP32_ARCH35 = 64;
schMode_ = ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2))
           ? TPL_SIMT_KERNEL : TPL_REGBASE_KERNEL;
```

**splitHidden 与 schMode 解耦**：`splitHidden` 是 UB 级决策（整行能否放入UB），仅控制 kernel 内 Normal/Chunk 分支；`schMode` 是调度级决策（SIMD/SIMT 路径），基于行数和H能否有效利用硬件并行度。两者独立判断，不再用 `splitHidden==1` 触发 SIMT。

**多核切分策略**（SIMT 与 RegBase 共用，只切行轴，不切 H 轴）：

```cpp
// RegBase SIMD:
rFB = CeilDiv(totalRows, coreNumAll);
blockFactor = CeilDiv(rFB, blkH) * blkH;  // 对齐到 blkH
usedCoreNum = CeilDiv(totalRows, blockFactor);

// SIMT: 同样只切行轴
rFB = CeilDiv(totalRows, coreNumAll);
blockOffset = blockIdx * rFB;
blockRows = min(rFB, totalRows - blockOffset);
// 核内: threads stride-loop over [blockOffset, blockOffset+blockRows)
```

### 14.7 SIMT Kernel 文件结构

```
op_kernel/
  arch35/
    clamped_swiglu_grad_regbase_tiling.h   ← 共享 TilingData（isSimt 字段指示路径）
    clamped_swiglu_grad_simt.h             ← SIMT kernel 类 + __simt_vf__ 函数
    clamped_swiglu_grad.hpp                ← RegBase SIMD kernel（现有方案，§4-§8）
  clamped_swiglu_grad_tiling_key.h         ← 5维 template dispatch（schMode+4维=48组合）
  clamped_swiglu_grad.cpp                 ← 双路径入口（if constexpr schMode 分发）
  CMakeLists.txt                           ← COMPUTE_UNITS ascend950
```

**关键**：SIMT 和 RegBase 共存于同一个 `.cpp` 入口，通过 `if constexpr (SCH_MODE == TPL_SIMT_KERNEL)` 编译期分发。不再使用 `TILING_KEY_IS` 手动分支，而是通过 `ASCENDC_TPL_SEL_PARAM` 的 `schMode` 维度自动完成 48 组合 dispatch。

### 14.8 SIMT TilingData 扩展字段

SIMT/RegBase 双路径共用简化后的 `ClampedSwigluGradTilingData` struct（10 字段，见 §5.1），无需 `isSimt` 字段。`schMode_` 已作为 `ASCENDC_TPL_UINT_SEL(schMode)` 编码到 tiling key，kernel 通过 `if constexpr (schMode == TPL_SIMT_KERNEL)` 编译期分发。

```cpp
struct ClampedSwigluGradTilingData {
    int64_t coreNumAll;
    int64_t totalRows;
    int64_t H;
    int64_t blkH;
    int64_t splitHidden;
    float   clampLimit;
    int64_t blockFactor;
    int64_t groupIndexG;
    int64_t ubChunkH;
    int64_t numChunksPerRow;
};
```

**tiling 选择逻辑**（在 tiling.cpp CalcTilingStrategy 中）：

```cpp
constexpr int64_t VL_FP32_ARCH35 = 64;
schMode_ = ((totalRows_ < coreNumAll_ / 2) || (H_ < VL_FP32_ARCH35 / 2))
           ? TPL_SIMT_KERNEL : TPL_REGBASE_KERNEL;
```

### 14.9 SIMT 特殊路径处理

| 路径 | SIMT 处理方式 | 与 RegBase 对比 |
|------|--------------|----------------|
| 空tensor (totalRows=0) | `if (totalRows == 0) return;` — 同 RegBase | 相同 |
| HAS_CLAMP=0 | `if constexpr (!HAS_CLAMP)` 编译期剪枝，无 CompareScalar | 相同 |
| IS_WEIGHT=0 | `if constexpr (!IS_WEIGHT)` 编译期剪枝，wt≡1 | 相同 |
| IS_GROUP_INDEX=0 | `if constexpr (!IS_GROUP_INDEX)` 编译期剪枝，mrVal≡1 | 相同 |
| BF16/FP16 dtype | `LoadScalar` / `StoreScalar` 中 Cast → 硬件无 BF16 per-thread compute，需 Cast 到 FP32 | RegBase 用 MicroAPI::Cast<RegTensor>；SIMT 用 C-style cast |
| groupIndex INT64 | `asc_ldcg((__gm__ int64_t*)groupIndexAddr + g)` per-thread 直接读 | RegBase 用 `groupIndexGm_.GetValue(g)` |
| 行 r ≥ trunc | mrVal=0 → dg=0, du=0, gradWeight 不写出（或写出0） | 相同（m_r mask） |
| 确定性 | SIMT 路径天然确定性（per-thread 无冲突） | RegBase 需 workspace 二阶段 reduce |

### 14.10 SIMT 精度要求

SIMT 路径所有计算在 FP32 下完成（同 RegBase），精度要求与 §11 相同：

| dtype | rtol | atol |
|-------|------|------|
| BF16  | 1‰   | 1‰   |
| FP16  | 1‰   | 1‰   |
| FP32  | 0.1‰ | 0.1‰ |

**BF16/FP16 per-thread Cast**：
- Load 时：`Bfloat16ToFloat()` / `HalfToFloat()` 将 B16→FP32（同 RegBase MicroAPI::Cast trait）
- Store 时：`FloatToBfloat16()` / `FloatToHalf()` 将 FP32→B16（rounding: CAST_RINT，同 RegBase）

### 14.11 SIMT 与 RegBase SIMD 共存的 .cpp 结构

> **实际实现**：采用 `if constexpr (SCH_MODE == TPL_SIMT_KERNEL)` 模板参数编译期分发，
> 参见 `clamped_swiglu_grad.cpp` 和 §14.5 详细说明。

```cpp
#include "arch35/clamped_swiglu_grad_regbase_tiling.h"
#include "arch35/clamped_swiglu_grad.hpp"     // RegBase SIMD kernel
#include "arch35/clamped_swiglu_grad_simt.h"  // SIMT kernel
#include "clamped_swiglu_grad_tiling_key.h"

REGISTER_TILING_DEFAULT(ClampedSwigluGradTilingData);

template <uint64_t SCH_MODE, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_GROUP_INDEX, typename DType>
__global__ __aicore__ void clamped_swiglu_grad(...)
{
    if (g_coreType == AIC) { return; }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(ClampedSwigluGradTilingData, tilingData, tiling);

    if constexpr (SCH_MODE == TPL_SIMT_KERNEL) {
        // SIMT 路径：per-thread scalar，Simt::VF_CALL 启动
        ClampedSwigluGradSimt<DType, HAS_CLAMP, HAS_WEIGHT, HAS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    } else {
        // RegBase SIMD 路径：向量批量计算
        ClampedSwigluGradBase<DType, HAS_CLAMP, HAS_WEIGHT, HAS_GROUP_INDEX> op;
        op.Init(grad_output, x, weight, y_origin, group_index, grad_x, grad_weight, workspace, &tilingData);
        op.Process();
    }
}
```

**关键差异**：
1. **SIMT 路径不需要 `SetFloatOverflowModeForRegbase()`**：SIMT 无溢出模式问题
2. **两条路径共享 `KERNEL_TYPE_AIV_ONLY`**：SIMT 通过 `Simt::VF_CALL` 在 AIV_ONLY 内启动线程
3. **编译期分发（`if constexpr`）**：非运行时判断（`tData.kernelPath`），确保 SIMT/RegBase 独立编译链接