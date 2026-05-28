# Ascend C 算子设计开发 Spec — swigluGroupQuantGrad (v1.0)

## 1. 算子基本信息

- **算子名称 (OpType)**: swigluGroupQuantGrad
- **功能描述**: SwiGLU Group Dynamic Quant 的反向传播算子。计算量化前 SwiGLU 激活函数对输入 x 和可选权重 topk_weight 的梯度。支持分组模式下对非有效 token 的梯度截断，以及 clamp 操作导致的梯度掩码处理。
- **计算公式**:

**前向传播回顾**:

$$
x_0 = x[:, :H], \quad x_1 = x[:, H:]
$$

$$
\text{if } clamp\_value \neq 0: \quad x_0 = \min(x_0, clamp\_value), \quad x_1 = \text{clip}(x_1, -clamp\_value, clamp\_value)
$$

$$
y = \text{silu}(x_0) \times x_1 = x_0 \times \text{sigmoid}(x_0) \times x_1
$$

$$
\text{if } topk\_weight \neq \text{None}: \quad y = y \times topk\_weight
$$

**非分组量化**:

$$
amax = \max(\text{absmax}(y), eps), \quad scale = \frac{amax}{dst\_type\_max\_finite}, \quad out = \text{hif8\_cast}(y / scale)
$$

**分组量化**:

$$
\text{for each group } g: \quad amax_g = \max(\text{absmax}(y_g), eps), \quad scale_g = \frac{amax_g}{dst\_type\_max\_finite}, \quad out_g = \text{hif8\_cast}(y_g / scale_g)
$$

**反向传播计算**:

**SiLU 激活函数梯度**:

$$
\text{silu}(x_0) = x_0 \times \text{sigmoid}(x_0) = \frac{x_0}{1 + e^{-x_0}}
$$

$$
\text{silu\_grad}(x_0) = \text{sigmoid}(x_0) \times (1 + x_0 \times (1 - \text{sigmoid}(x_0)))
$$

**梯度计算（无 topk_weight）**:

$$
\text{grad\_}x_0 = \text{grad\_}y \times x_1 \times \text{silu\_grad}(x_0)
$$

$$
\text{grad\_}x_1 = \text{grad\_}y \times \text{silu}(x_0)
$$

$$
\text{grad\_}x = [\text{grad\_}x_0, \text{grad\_}x_1]
$$

**梯度计算（有 topk_weight）**:

$$
\text{grad\_weight} = \sum_{H} (\text{grad\_}y \times y_{\text{origin}}, \text{dim}=-1)
$$

$$
\text{grad\_}y_0 = \text{grad\_}y \times topk\_weight
$$

$$
\text{grad\_}x_0 = \text{grad\_}y_0 \times x_1 \times \text{silu\_grad}(x_0)
$$

$$
\text{grad\_}x_1 = \text{grad\_}y_0 \times \text{silu}(x_0)
$$

**Clamp 梯度掩码**:

$$
\text{if } clamp\_value \neq 0:
$$

$$
\text{mask\_}x_0 = (x_0^{\text{truncated}} < clamp\_value)
$$

$$
\text{mask\_}x_1 = (-clamp\_value < x_1^{\text{truncated}} < clamp\_value)
$$

$$
\text{grad\_}x_0 = \text{grad\_}x_0 \times \text{mask\_}x_0, \quad \text{grad\_}x_1 = \text{grad\_}x_1 \times \text{mask\_}x_1
$$

**分组梯度截断**:

$$
\text{if } group\_index \neq \text{None}: \quad trunc = \sum(\text{group\_index})
$$

$$
\text{mask\_tokens} = (\text{row\_index} < trunc)
$$

$$
\text{grad\_}x_0 = \text{grad\_}x_0 \times \text{mask\_tokens}, \quad \text{grad\_}x_1 = \text{grad\_}x_1 \times \text{mask\_tokens}
$$

$$
\text{grad\_weight} = \text{grad\_weight} \times \text{mask\_tokens} \quad (\text{if } topk\_weight \neq \text{None})
$$

- **支持的数据类型**:
  - grad_y: float16 (half), bfloat16 (bfloat16_t), float32 (float)
  - x: float16, bfloat16, float32
  - topk_weight: float32 (可选)
  - y_origin: float16, bfloat16, float32 (可选)
  - group_index: int64 (可选)
  - grad_x: float16, bfloat16, float32 (与 x 同类型)
  - grad_weight: float32 (可选，仅当 topk_weight 存在时输出)
- **支持的格式**: ND
- **目标芯片**: 昇腾 950 (Ascend 950PR/950DT, A5 架构)

---

## 2. 输入输出定义

| 端口名称 | 角色 | 数据类型 | 数据布局 | 形状约束 |
| --- | --- | --- | --- | --- |
| grad_y | Input | float16 / bfloat16 / float32 | ND | [tokens, H] 或 [B, S, H]，反向传播的梯度输入 |
| x | Input | float16 / bfloat16 / float32 | ND | [tokens, 2H] 或 [B, S, 2H]，前向传播的原始输入，最后一维必须为偶数 |
| topk_weight | Optional Input | float32 | ND | [tokens, 1] 或 [B, S, 1]，与 grad_y 的 token 维度一致，可选的加权权重 |
| y_origin | Optional Input | float16 / bfloat16 / float32 | ND | [tokens, H] 或 [B, S, H]，前向传播的原始输出 y（量化前），用于计算 grad_weight |
| group_index | Optional Input | int64 | ND | [num_groups]，1 维向量，每个元素表示该 group 的 token 数量，用于分组截断 |
| clamp_value | Attribute | float | - | 标量，默认 0.0；为 0 时不做 clamp 相关的梯度掩码处理 |
| grad_x | Output | float16 / bfloat16 / float32 | ND | [tokens, 2H] 或 [B, S, 2H]，x 的梯度，数据类型与 x 一致 |
| grad_weight | Optional Output | float32 | ND | [tokens, 1] 或 [B, S, 1]，topk_weight 的梯度（仅当 topk_weight 存在时输出） |

---

## 3. 核心算法逻辑

### 3.1 内存空间布局

#### Global Memory (GM)

| 数据 | 地址 | 说明 |
| --- | --- | --- |
| gradYGm | GM_ADDR grad_y | 反向梯度输入，shape [tokens, H] |
| xGm | GM_ADDR x | 前向原始输入，shape [tokens, 2H] |
| topkWeightGm | GM_ADDR topk_weight | 可选输入，shape [tokens, 1] |
| yOriginGm | GM_ADDR y_origin | 可选输入，shape [tokens, H]，用于计算 grad_weight |
| groupIndexGm | GM_ADDR group_index | 可选输入，shape [num_groups] |
| gradXGm | GM_ADDR grad_x | 输出梯度，shape [tokens, 2H] |
| gradWeightGm | GM_ADDR grad_weight | 可选输出，shape [tokens, 1] |

#### Local Memory (UB)

| Buffer | TPosition | 大小估算 | 说明 |
| --- | --- | --- | --- |
| gradYQueue | VECIN | tileTokens × tileH × sizeof(float) | 反向梯度输入 |
| xQueue | VECIN | tileTokens × 2×tileH × sizeof(float) | 前向原始输入（包含x0和x1） |
| x0Buf | VECCALC | tileTokens × tileH × sizeof(float) | 拆分后的 x0 |
| x1Buf | VECCALC | tileTokens × tileH × sizeof(float) | 拆分后的 x1 |
| x0TruncatedBuf | VECCALC | tileTokens × tileH × sizeof(float) | clamp前的原始x0（用于掩码） |
| x1TruncatedBuf | VECCALC | tileTokens × tileH × sizeof(float) | clamp前的原始x1（用于掩码） |
| sigmoidX0Buf | VECCALC | tileTokens × tileH × sizeof(float) | sigmoid(x0) 结果 |
| siluX0Buf | VECCALC | tileTokens × tileH × sizeof(float) | silu(x0) 结果 |
| siluGradX0Buf | VECCALC | tileTokens × tileH × sizeof(float) | silu梯度结果 |
| gradY0Buf | VECCALC | tileTokens × tileH × sizeof(float) | gradY 或 gradY * topkWeight |
| gradX0Queue | VECOUT | tileTokens × tileH × sizeof(float) | x0 的梯度 |
| gradX1Queue | VECOUT | tileTokens × tileH × sizeof(float) | x1 的梯度 |
| topkQueue | VECIN | tileTokens × 1 × sizeof(float) | topkWeight（可选） |
| yOriginQueue | VECIN | tileTokens × tileH × sizeof(float) | yOrigin（可选） |
| gradWeightQueue | VECOUT | tileTokens × 1 × sizeof(float) | gradWeight 输出（可选） |
| groupQueue | VECIN | numGroups × sizeof(int64) 对齐 32B | groupIndex（可选） |
| tmpBuf | VECCALC | tileTokens × tileH × sizeof(float) | 中间计算临时空间 |
| maskX0Buf | VECCALC | tileTokens × tileH × sizeof(float) | x0 clamp掩码（可选，hasClamp时） |
| maskX1LeftBuf | VECCALC | tileTokens × tileH × sizeof(float) | x1左边界clamp掩码（可选，hasClamp时） |
| maskX1RightBuf | VECCALC | tileTokens × tileH × sizeof(float) | x1右边界clamp掩码（可选，hasClamp时） |
| maskX1Buf | VECCALC | tileTokens × tileH × sizeof(float) | x1最终clamp掩码（可选，hasClamp时） |

**UB 空间总量估算**（考虑Double Buffer）:

**Double Buffer队列（实际占用 × BUFFER_NUM=2）**:
- gradYQueue: `2 × tileTokens × tileH × sizeof(float)`
- xQueue: `2 × tileTokens × 2 × tileH × sizeof(float) = 4 × tileTokens × tileH × sizeof(float)`
- topkWeightQueue（可选）: `2 × tileTokens × sizeof(float)`
- yOriginQueue（可选）: `2 × tileTokens × tileH × sizeof(float)`

**单Buffer队列**:
- VECCALC buffer (x0Buf, x1Buf, sigmoidX0Buf, siluX0Buf, siluGradX0Buf, gradY0Buf, tmpBuf): `7 × tileTokens × tileH × sizeof(float)`
- VECOUT buffer (gradX0Queue, gradX1Queue): `2 × tileTokens × tileH × sizeof(float)`
- gradWeightQueue（可选）: `1 × tileTokens × sizeof(float)`

- **基础模式**（无clamp、无topkWeight）:

$$
\text{UB\_total} = (2 + 4 + 7 + 2) \times tileTokens \times tileH \times sizeof(float) = 15 \times tileTokens \times tileH \times sizeof(float)
$$

- **有clamp模式**（额外4个mask buffer）:

$$
\text{UB\_total\_clamp} = 19 \times tileTokens \times tileH \times sizeof(float)
$$

- **有topkWeight模式**（额外3个buffer，其中yOriginQueue和topkWeightQueue启用DB）:

$$
\text{UB\_total\_topk} = 15 + 2 \times tileTokens \times tileH \times sizeof(float) + 3 \times tileTokens \times sizeof(float)
$$

简化为：

$$
\text{UB\_total\_topk} = 17 \times tileTokens \times tileH \times sizeof(float) + 3 \times tileTokens \times sizeof(float)
$$

- **完整模式**（clamp + topkWeight）:

$$
\text{UB\_total\_full} = 19 + 2 \times tileTokens \times tileH \times sizeof(float) + 3 \times tileTokens \times sizeof(float)
$$

简化为：

$$
\text{UB\_total\_full} = 21 \times tileTokens \times tileH \times sizeof(float) + 3 \times tileTokens \times sizeof(float)
$$

**说明**:
- 当 H 较小（≤ 2048）时，tileH = H，UB 空间与 H 直接相关
- 当 H 较大（> 2048）时，tileH < H，需要核内循环处理多个 H-tile
- 所有 buffer 大小使用 tileH 而非 H，确保 UB 空间可控

**最大 H 值估算**（假设 A5 UB 可用空间 ≈ 230KB，tileTokens = 1）:

设 UB_available = 230KB = 230 × 1024 bytes ≈ 235520 bytes

- **基础模式**:
  
  tileH ≤ UB_available / (15 × 4) = 235520 / 60 ≈ **3925**

- **有clamp模式**:
  
  tileH ≤ UB_available / (19 × 4) = 235520 / 76 ≈ **3099**

- **有topkWeight模式**:
  
  tileH ≤ (UB_available - 3 × 4) / (17 × 4) = (235520 - 12) / 68 ≈ **3463**

- **完整模式（clamp + topkWeight）**:
  
  tileH ≤ (UB_available - 3 × 4) / (21 × 4) = (235520 - 12) / 84 ≈ **2806**

**结论**:
- 基础模式最大 H ≈ 3925，超过此值需 H 维度切分
- clamp 模式最大 H ≈ 3099
- topkWeight 模式最大 H ≈ 3463
- 完整模式最大 H ≈ 2806，最严格场景

**实际tileH切分阈值**:
- 为保守起见，建议设置 tileH_max = 2048（对齐8元素）
- 当 H > 2048 时自动启用 H 维度切分

### 3.2 搬运与计算流程

#### 整体流程图

```mermaid
flowchart TD
    A[输入: gradY, x, topkWeight?, yOrigin?, groupIndex?] --> A1{groupIndex != None?}
    A1 -- Yes --> A2[计算trunc = sum groupIndex]
    A2 --> A3[分核: 只处理有效token 0~trunc-1]
    A3 --> A4[初始化: 无效token输出置0]
    A1 -- No --> A5[分核: 处理全部token 0~totalTokens-1]
    A4 --> B[CopyIn: 拷入tile数据]
    A5 --> B
    B --> C[Cast to float32]
    C --> D[Split: x拆分为x0和x1]
    D --> E{clampValue != 0?}
    E -- Yes --> F[保存x0Truncated和x1Truncated]
    F --> G[对x0和x1执行clamp操作]
    E -- No --> H[跳过clamp保存]
    G --> I[计算sigmoid x0]
    H --> I
    I --> J[计算siluX0 = x0 * sigmoidX0]
    J --> K[计算siluGradX0 = sigmoidX0 * 1 + x0 * 1 - sigmoidX0]
    K --> L{topkWeight != None?}
    L -- Yes --> M[计算gradWeight = ReduceSum gradY * yOrigin dim=-1]
    M --> N[gradY0 = gradY * topkWeight]
    L -- No --> O[gradY0 = gradY]
    N --> P[计算gradX0 = gradY0 * x1 * siluGradX0]
    O --> P
    P --> Q[计算gradX1 = gradY0 * siluX0]
    Q --> R{clampValue != 0?}
    R -- Yes --> S[生成掩码: maskX0 = x0Truncated < clampValue]
    S --> T[生成掩码: maskX1 = -clampValue < x1Truncated < clampValue]
    T --> U[应用掩码: gradX0 *= maskX0, gradX1 *= maskX1]
    R -- No --> Z[Concat: gradX = cat gradX0, gradX1]
    U --> Z
    Z --> AA[Cast to input dtype]
    AA --> AB[CopyOut: 写gradX和gradWeight到GM]
```

#### 详细计算步骤

**Step 1-3: CopyIn + Cast + Split**

- 使用 `DataCopyPad` 从 GM 拷入 gradY、x 等数据
- 使用 `Cast` 将 fp16/bf16 输入转为 float32
- 使用偏移地址或 `Copy` 指令将 x 拆分为 x0（前 H 元素）和 x1（后 H 元素）

**Step 4-6: Clamp 处理（若 clampValue != 0）**

- 保存原始 x0Truncated 和 x1Truncated 用于后续掩码计算
- 使用 `Mins(x0, x0, clampValue)` 和 `Maxs(x1, x1, -clampValue)` + `Mins(x1, x1, clampValue)` 对 x0 和 x1 执行 clamp 操作

**Step 7-9: SiLU 相关计算**

- `Exp(tmp, -x0)` → `Adds(tmp, tmp, 1.0)` → `Div(sigmoidX0, 1.0, tmp)` 即 sigmoid(x0)
- `Mul(siluX0, x0, sigmoidX0)` → silu(x0)
- `Subs(tmp, 1.0, sigmoidX0)` → `Muls(tmp, tmp, x0)` → `Adds(tmp, tmp, 1.0)` → `Mul(siluGradX0, sigmoidX0, tmp)` 即 siluGrad(x0)

**Step 10-12: topkWeight 相关（若存在）**

- `Mul(tmp, gradY, yOrigin)` → `ReduceSum(gradWeight, tmp, H)` 沿最后一维求和
- `Mul(gradY0, gradY, topkWeight)` 注意 topkWeight 为 [tokens, 1] 需广播

**Step 13-14: 梯度计算**

- `Mul(gradX0, gradY0, x1)` → `Mul(gradX0, gradX0, siluGradX0)`
- `Mul(gradX1, gradY0, siluX0)`

**Step 15-16: Clamp 梯度掩码（若 clampValue != 0）**

- `Compare(maskX0, x0Truncated, clampValue, CMP_LT)` 生成布尔掩码
- `Compare(maskX1Left, x1Truncated, -clampValue, CMP_GT)` + `Compare(maskX1Right, x1Truncated, clampValue, CMP_LT)` → `And(maskX1, maskX1Left, maskX1Right)`
- `Mul(gradX0, gradX0, maskX0)` 和 `Mul(gradX1, gradX1, maskX1)` 应用掩码

**Step 17-18: groupIndex 优化处理（若 groupIndex != None）**

- **优化策略说明**：当 groupIndex 存在时，分核阶段已只处理有效 token（0 ~ trunc-1），无需在此步骤做 mask
- **无效 token 输出置 0**：
  - 有效 token（0 ~ trunc-1）：正常计算梯度并输出（已在前序步骤完成）
  - 无效 token（trunc ~ totalTokens-1）：直接在输出内存中置 0
- **置 0 实现方式**：
  - 方案 A：在 kernel 启动前，使用 `memset` 或初始化 kernel 将输出内存全置为 0
  - 方案 B：在 kernel 内，单独处理无效 token 范围，使用 `DataCopy` 写入 0 值（需准备一个全 0 的 UB buffer）
- **性能优势**：避免无效 token 的完整反向计算，减少计算量和内存带宽占用

**Step 19-20: Concat + Cast + CopyOut**

- 使用偏移地址将 gradX0 和 gradX1 写入 gradX 的前后两部分
- `Cast` 将 float32 转回原始输入类型（fp16/bf16）
- `DataCopyPad` 写出 gradX 和 gradWeight

---

## 4. Tiling 设计策略

### 4.1 切分维度

- **主切分维度**: 沿 token 维度切分（行切分）
- 每个 tile 处理 `tileTokens × tileH` 个元素
- 输入需读 `tileTokens × 2×tileH` 个 x 元素
- **无需两遍处理**: 反向算子不需要全局规约，可在单遍内完成所有计算
- **优势**: 可直接多核并行，各核独立处理不同的 token tile

**H 维度切分策略**:

当 H 较大时（如 4096），可能出现 UB 空间不足以容纳完整 H 维度的情况，需要考虑 H 维度切分：

- **判断条件**: 若 `tileTokens = 1` 时仍无法放入 UB，则需要切分 H 维度
- **tileH 计算**: 根据 UB 容量动态计算可容纳的 H 切分大小
- **切分模式**:
  - **模式 A（常规）**: 当 H 较小（≤ 2048）时，沿 token 维度切分，`tileH = H`
  - **模式 B（大 H）**: 当 H 较大（> 2048）时，同时沿 token 和 H 维度切分，`tileH < H`
- **切分优先级**: 优先保证 tileTokens ≥ 1，其次才考虑切分 H

### 4.2 对齐要求

- **32 字节对齐**: 所有 `DataCopyPad` 拷入拷出的数据块必须 32B 对齐
- **float32**: 每 tile 最少处理 8 个元素（8 × 4B = 32B）
- **float16/bfloat16**: 每 tile 最少处理 16 个元素（16 × 2B = 32B）
- **非对齐尾部**: 使用 `DataCopyPad` 的 pad 功能补齐
- **H 维度**: 最好为 8 的倍数（float32 32B 对齐）
- **tileH 对齐**: tileH 必须为 8 的倍数，确保 float32 数据块 32B 对齐
- **H 非对齐尾部处理**: 若 H 不是 tileH 的整数倍，最后一个 H-tile 需单独处理非对齐尾部

### 4.3 多核并行

- **切分策略**: 沿 token 维度切分到不同 AI Core
- **核数计算**:

$$
\text{usedCoreNum} = \min(\text{totalTokens}, \text{coreNumAll})
$$

- **每核处理**:

$$
\text{tokensPerCore} = \lceil \frac{\text{totalTokens}}{\text{usedCoreNum}} \rceil
$$

- **核间独立性**: 各核独立处理不同的 token tile，无需跨核同步或通信
- **groupIndex 优化策略**: 当 groupIndex 存在时，采用更高效的处理方式：
  - 计算有效 token 数：`trunc = sum(groupIndex)`
  - **优化分核**: 只对有效 token（0 到 trunc-1）分核计算，trunc 之后的部分直接输出置 0
  
  $$  
  \text{usedCoreNum} = \min(\text{trunc}, \text{coreNumAll}) \quad (\text{if groupIndex exists})
  $$  
  
  $$  
  \text{tokensPerCore} = \lceil \frac{\text{trunc}}{\text{usedCoreNum}} \rceil
  $$  
  
  - **输出初始化**: 
    - 有效 token 范围（0 ~ trunc-1）：正常计算梯度并输出
    - 无效 token 范围（trunc ~ totalTokens）：直接输出置 0（可通过初始化操作或单独 kernel）
  - **性能优势**: 避免无效 token 的完整反向计算和 mask 操作，减少计算量和内存操作
- **大 H 模式核内处理**: 当 H 需要切分时（tileH < H），核内需循环处理多个 H-tile：
  - 每个 token 的 H 维度被切分为 `numHTiles = ⌈H / tileH⌉` 个 H-tile
  - 核内循环：外层循环遍历 token，内层循环遍历 H-tile
  - 对于每个 H-tile，独立计算 gradX0 和 gradX1 的对应部分

### 4.4 Double Buffer

- **启用 Double Buffer**: True
- **DB Buffer 队列**:
  - `gradYQueue`: DB_BUFFER=2，掩盖 CopyIn 延迟
  - `xQueue`: DB_BUFFER=2，掩盖 CopyIn 延迟
  - `topkQueue`: DB_BUFFER=2（可选）
  - `yOriginQueue`: DB_BUFFER=2（可选）
- **单 Buffer 队列**:
  - `gradX0Queue`: BUFFER_NUM=1（输出依赖计算结果）
  - `gradX1Queue`: BUFFER_NUM=1
  - `gradWeightQueue`: BUFFER_NUM=1

### 4.5 TilingData 结构体定义

```cpp
BEGIN_TILING_DATA_DEF(SwigluGroupQuantGradTilingData)
    // 平台信息
    TILING_DATA_FIELD_DEF(int64_t, coreNumAll);       // 可用 AI Core 总数
    TILING_DATA_FIELD_DEF(int64_t, ubSize);            // UB 容量（字节）

    // 形状信息
    TILING_DATA_FIELD_DEF(int64_t, totalTokens);       // 总 token 数
    TILING_DATA_FIELD_DEF(int64_t, dim2H);             // 输入最后一维大小 (2H)
    TILING_DATA_FIELD_DEF(int64_t, dimH);              // 输出最后一维大小 (H)

    // 模式标志
    TILING_DATA_FIELD_DEF(int64_t, hasTopkWeight);     // 1=有 topkWeight, 0=无
    TILING_DATA_FIELD_DEF(int64_t, hasYOrigin);        // 1=有 yOrigin, 0=无
    TILING_DATA_FIELD_DEF(int64_t, hasGroupIndex);     // 1=有 groupIndex, 0=无
    TILING_DATA_FIELD_DEF(int64_t, hasClamp);          // 1=clampValue!=0, 0=不做 clamp
    TILING_DATA_FIELD_DEF(int64_t, needSplitH);        // 1=需要切分H维度, 0=不需要

    // 属性参数
    TILING_DATA_FIELD_DEF(float, clampValue);          // clamp 值

    // 分组信息
    TILING_DATA_FIELD_DEF(int64_t, groupNum);          // group 数量（可选）
    TILING_DATA_FIELD_DEF(int64_t, truncValue);        // 有效 token 数 = sum(groupIndex)，用于优化分核

    // Tile 参数
    TILING_DATA_FIELD_DEF(int64_t, tileTokens);        // 单次 tile 处理的 token 行数
    TILING_DATA_FIELD_DEF(int64_t, tileH);             // 单次 tile 处理的 H 维度大小
    TILING_DATA_FIELD_DEF(int64_t, numHTiles);         // H 维度的切分数量 = ceil(H / tileH)
    TILING_DATA_FIELD_DEF(int64_t, totalTiles);        // 总 tile 数（若无groupIndex: totalTokens * numHTiles；若有: truncValue * numHTiles）

    // 核间分配
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);       // 实际使用核数（若有groupIndex: min(truncValue, coreNumAll)）
    TILING_DATA_FIELD_DEF(int64_t, tokensPerCore);     // 每核处理 token 数
    TILING_DATA_FIELD_DEF(int64_t, coreTokenStart);    // 本核起始 token 索引
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwigluGroupQuantGrad, SwigluGroupQuantGradTilingData)
```

### 4.6 Tiling 计算逻辑

**步骤 1: 计算 UB 可用空间**

$$
\text{UB\_available} = \text{ubSize} - \text{overhead}
$$

**步骤 2: 判断是否需要切分 H 维度**

计算 tileTokens = 1 时的 UB 需求：

$$
\text{UB\_per\_token\_fullH} = 12 \times H \times sizeof(float)
$$

判断条件：

$$
\text{needSplitH} = (\text{UB\_per\_token\_fullH} > \text{UB\_available})
$$

**步骤 3: 计算 tileH**

- **若 needSplitH = false（H 较小）**:
  - tileH = H
  - numHTiles = 1
  - 继续计算 tileTokens

- **若 needSplitH = true（H 较大）**:
  
  计算可容纳的最大 tileH：
  
  $$  
  \text{UB\_per\_token\_minH} = 12 \times \text{tileH} \times sizeof(float)
  $$
  
  令 tileTokens = 1，求解 tileH：
  
  $$  
  \text{tileH} = \lfloor \frac{\text{UB\_available}}{12 \times sizeof(float)} \rfloor
  $$  
  
  对齐到 8 的倍数：
  
  $$  
  \text{tileH} = \lfloor \frac{\text{tileH}}{8} \rfloor \times 8
  $$  
  
  计算 H 维度切分数量：
  
  $$  
  \text{numHTiles} = \lceil \frac{H}{\text{tileH}} \rceil
  $$  

**步骤 4: 计算 tileTokens**

- **若 needSplitH = false**:

  $$  
  \text{tileTokens} = \lfloor \frac{\text{UB\_available}}{\text{UB\_per\_token\_fullH}} \rfloor
  $$  

- **若 needSplitH = true**:

  $$  
  \text{tileTokens} = 1 \quad (\text{固定为 1，因为 H 已切分})
  $$  

**步骤 5: 核间分配**

- **若无 groupIndex**:

$$
\text{usedCoreNum} = \min(\text{totalTokens}, \text{coreNumAll})
$$

$$
\text{tokensPerCore} = \lceil \frac{\text{totalTokens}}{\text{usedCoreNum}} \rceil
$$

$$
\text{coreTokenStart}[i] = i \times \text{tokensPerCore}
$$

- **若有 groupIndex（优化策略）**:

先计算有效 token 数：

$$
\text{trunc} = \sum(\text{groupIndex})
$$

只对有效 token 分核：

$$
\text{usedCoreNum} = \min(\text{trunc}, \text{coreNumAll})
$$

$$
\text{tokensPerCore} = \lceil \frac{\text{trunc}}{\text{usedCoreNum}} \rceil
$$

$$
\text{coreTokenStart}[i] = i \times \text{tokensPerCore}
$$

说明：
- 有效 token 范围：0 ~ trunc-1，各核正常计算梯度
- 无效 token 范围：trunc ~ totalTokens-1，输出直接置 0
- 需要在 kernel 启动前或 kernel 内初始化无效 token 的输出为 0

**步骤 6: 总 Tile 数计算**

- **若无 groupIndex**:

$$
\text{totalTiles} = \text{totalTokens} \times \text{numHTiles}
$$

- **若有 groupIndex（优化策略）**:

$$
\text{totalTiles} = \text{trunc} \times \text{numHTiles}
$$

说明：只计算有效 token 的 tile 数，无效 token 直接输出置 0，不参与计算。

**H 尾部处理**（若 needSplitH = true）:

- 最后一个 H-tile 的大小：`lastTileH = H - (numHTiles - 1) × tileH`
- 若 lastTileH 不是 8 的倍数，需使用 `DataCopyPad` 处理非对齐尾部

---

## 5. 约束与边界条件

### 5.1 规格约束

- **Batch 维度 (B)**: B < 32
- **Sequence 维度 (S)**: S < 128K (131072)
- **Hidden 维度 (H)**: 支持以下规格：
  - 512
  - 768
  - 1024
  - 1536
  - 1792
  - 2048
  - 2560
  - 4096
- **dstTypeMaxFinite**: 支持以下值：
  - 15 (对应 int4 量化)
  - 56 (对应 hifloat8 量化)
  - 224 (对应其他量化类型)
  - 32768 (对应 int16 量化)

### 5.2 数据量限制

- **最大 totalTokens**: 受 UB 容量和核数限制，需 Tiling 计算确认
- **最小 H**: 8（float32 32B 对齐要求）
- **输入最后一维 (2H)**: 必须为偶数，且最好为 16 的倍数
- **workspace 需求**: 无需 workspace（反向算子单遍处理）
- **输出内存初始化**: 当 groupIndex 存在时，无效 token 输出需要初始化为 0

### 5.3 特殊对齐处理

- **H 维度非对齐**: 当 H 不是 8 的倍数时，需使用 `DataCopyPad` 处理非对齐尾部
- **tileH 非对齐尾部**: 当 H > tileH 且 H 不是 tileH 的整数倍时，最后一个 H-tile 需特殊处理
  - 使用 `DataCopyPad` 的 pad 功能补齐到 32B
  - 计算使用实际元素数 `calCount`
  - 输出仅写出有效数据部分
- **token 尾部非对齐**: 最后一个 token-tile 的 token 数可能不足 tileTokens，需单独处理
- **gradWeight 尾部**: gradWeight 的最后一维为 1，需确保 32B 对齐

### 5.4 硬件限制

- **仅支持昇腾 950 (A5 架构)**:
  - **AIV (AI Vector Core) 特性**:
    - 使用 VEC 指令进行向量计算（Adds, Muls, Mul, Div, Exp, Cast等）
    - Double Buffer 支持：BUFFER_NUM=2，实现流水线优化
    - PipeBarrier 同步机制：`pipe.InitBuffer`, `pipe.Barrier`
    - TQue/TBuf 内存管理：VECCALC用于中间计算，VECIN/VECOUT用于输入输出
  - **支持的指令**:
    - `Mins`、`Maxs`: 标量向量操作，用于clamp处理
    - `Compare`: 比较指令，用于生成布尔掩码（CMPMODE::LT/GT/EQ）
    - `And`: 逻辑运算，用于组合掩码
    - `Cast`: 类型转换（fp16/bf16 ↔ float32）
    - `DataCopy`: 数据搬运（GM ↔ UB）
    - `Adds`, `Muls`, `Mul`, `Div`: 基本向量运算
    - `Exp`: 指数运算，用于sigmoid计算
    - `Subs`: 标量减法
    - `Copy`: UB内部数据复制
  - **不支持的操作**:
    - 不支持跨核通信（反向算子各核独立，无需同步）
    - 不支持动态 UB 分配（需在 Tiling 阶段静态分配）
    - 不支持Cube单元（纯VEC计算）
  - **UB 空间限制**:
    - A5 UB 容量约 256KB - 10%预留 ≈ 230KB可用
    - 需精算buffer大小：`tileTokens × tileH × sizeof(float) × buffer数量`
  - **核数限制**:
    - A5 最大核数：取决于具体芯片配置
    - 实际使用核数由Tiling计算：`usedCoreNum = min(truncValue, coreNumAll)`
  - 不支持动态 UB 分配（需在 Tiling 阶段静态分配）
- **核数限制**: 最大可用核数受平台限制，实际使用核数由 Tiling 计算

### 5.5 数据类型约束

- **输入数据类型一致性**: gradY 和 x 必须为相同数据类型
- **topkWeight 类型**: 必须为 float32
- **yOrigin 类型**: 与 gradY 和 x 可不同，但必须为 float16/bfloat16/float32
- **groupIndex 类型**: 必须为 int64
- **输出数据类型**: gradX 与输入 x 同类型，gradWeight 为 float32
- **中间计算类型**: 所有中间计算使用 float32，确保数值稳定性

### 5.6 边界值处理

- **clampValue = 0**: 跳过 clamp 相关的梯度掩码处理
- **topkWeight 不存在**: gradY0 = gradY，不计算 gradWeight
- **yOrigin 不存在**: 当 topkWeight 存在时需要 yOrigin 计算 gradWeight，否则报错
- **groupIndex 不存在**: 处理所有 token，无截断
- **groupIndex 存在但 trunc = 0**: 所有 token 输出置 0
- **数值稳定性**: 
  - SiLU 计算：使用 `sigmoid(x) * (1 + x * (1 - sigmoid(x)))` 公式，避免 exp 溢出
  - 梯度计算：所有计算在 float32 下进行，避免精度损失
- **零梯度处理**: 当输入梯度 gradY 全为 0 时，输出 gradX 和 gradWeight 自然为 0

---

## 6. 测试与验证需求

### 6.1 输入分布

- **正态分布**: gradY ~ N(0, 0.1)，模拟常见反向传播梯度
- **均匀分布**: gradY ~ U(-1, 1)，覆盖较大梯度范围
- **极端值测试**: 包含较大正值和负值，验证梯度计算稳定性
- **零值测试**: gradY 全为 0，验证输出正确性
- **小值测试**: gradY 接近 0，验证 SiLU 梯度的精度

### 6.2 粕度要求

- **SiLU 梯度精度**: float32 计算参考，输出 gradX 的相对误差阈值 ≤ 2%
- **gradWeight 精度**: float32 计算，与 CPU 参考值的绝对误差 ≤ 1e-5
- **整体梯度精度**: gradX 和 gradWeight 与 CPU PyTorch 参考的相对误差 ≤ 3%
- **数值稳定性**: 无溢出或异常值，梯度计算过程稳定

### 6.3 对比标杆

- **CPU PyTorch 实现**: 使用 CPU 上的 PyTorch 小算子拼接逻辑作为 golden 参考
- **具体实现步骤**:
  1. 将 gradY 转为 float32
  2. 拆分 x 为 x0 和 x1
  3. 对 x0 和 x1 执行 clamp（若 clampValue != 0）
  4. 计算 sigmoid(x0) 和 silu(x0) = x0 * sigmoid(x0)
  5. 计算 siluGrad(x0) = sigmoid(x0) * (1 + x0 * (1 - sigmoid(x0)))
  6. 计算 gradY0（若有 topkWeight 则乘以 topkWeight）
  7. 计算 gradX0 = gradY0 * x1 * siluGrad(x0)
  8. 计算 gradX1 = gradY0 * silu(x0)
  9. 应用 clamp 梯度掩码（若 clampValue != 0）
  10. 计算 gradWeight（若 topkWeight 存在）
  11. 应用 groupIndex 截断（若存在）
  12. 拼接 gradX0 和 gradX1 为 gradX
  13. 转换回原始数据类型

### 6.4 测试场景矩阵

| 场景 | gradY shape | x shape | clampValue | topkWeight | yOrigin | groupIndex | H |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基本场景 | [128, 1024] | [128, 2048] | 0 | None | None | None | 1024 |
| 带 clamp | [64, 1024] | [64, 2048] | 7.0 | None | None | None | 1024 |
| 带 topkWeight | [32, 1024] | [32, 2048] | 0 | [32, 1] | [32, 1024] | None | 1024 |
| 带 groupIndex | [128, 1024] | [128, 2048] | 0 | None | None | [4] | 1024 |
| 全功能组合 | [256, 1024] | [256, 2048] | 7.0 | [256, 1] | [256, 1024] | [8] | 1024 |
| 3D 输入 | [2, 64, 1024] | [2, 64, 2048] | 0 | None | None | None | 1024 |
| 小 H | [16, 512] | [16, 1024] | 0 | None | None | None | 512 |
| 大 H | [1, 4096] | [1, 8192] | 0 | None | None | None | 4096 |
| BF16 输入 | [128, 1024] | [128, 2048] | 0 | None | None | None | 1024 |
| FP16 输入 | [128, 1024] | [128, 2048] | 0 | None | None | None | 1024 |

### 6.5 验证脚本

- **gen_data.py**: 生成 gradY、x、topkWeight、yOrigin、groupIndex 的随机输入数据及 CPU golden 输出
- **gen_tiling.py**: 生成 Tiling 数据二进制文件
- **compare.py**: 对比 NPU 输出与 CPU golden，计算误差统计（max abs error, mean rel error）
- **验证流程**:
  1. 使用 gen_data.py 生成测试数据和 golden 参考
  2. 使用 gen_tiling.py 生成 Tiling 参数
  3. 运行 NPU kernel 生成输出
  4. 使用 compare.py 对比结果，验证精度

---

## 7. 实现参考

### 7.1 关键 Ascend C API 映射（A5 架构）

#### A5 VEC 指令集使用说明

| 计算步骤 | Ascend C API | 说明 | A5 特性 |
| --- | --- | --- | --- |
| Pipe 初始化 | `pipe.InitBuffer(queue, BUFFER_NUM, size)` | 初始化队列和buffer | Double Buffer流水线 |
| Pipe 同步 | `pipe.Barrier()` | 流水线同步点 | 必须在CopyOut前调用 |
| 输入 Cast | `Cast(dst, src, RoundMode::CAST_NONE, count)` | fp16/bf16 → float32 | VEC向量指令 |
| Clamp x0 上界 | `Mins(dst, src, clampValue, count)` | x0 = min(x0, clampValue) | 标量向量操作 |
| Clamp x1 上界 | `Mins(dst, src, clampValue, count)` | x1 = min(x1, clampValue) | 标量向量操作 |
| Clamp x1 下界 | `Maxs(dst, src, -clampValue, count)` | x1 = max(x1, -clampValue) | 标量向量操作 |
| SiLU: Exp | `Exp(dst, src, count)` | tmp = exp(-x0) | VEC向量指令 |
| SiLU: Adds | `Adds(dst, src, 1.0, count)` | tmp = 1 + exp(-x0) | 标量向量操作 |
| SiLU: Div | `Div(dst, (float)1.0, tmp, count)` | sigmoid(x0) = 1 / tmp | 标量除法 |
| SiLU: Mul | `Mul(dst, x0, sigmoidX0, count)` | silu(x0) = x0 * sigmoid(x0) | VEC向量乘法 |
| SiLU 梯度: Subs | `Subs(tmp, (float)1.0, sigmoidX0, count)` | tmp = 1 - sigmoid(x0) | 标量减法 |
| SiLU 梯度: Mul | `Mul(tmp, tmp, x0, count)` | tmp = x0 * (1 - sigmoid(x0)) | VEC向量乘法 |
| SiLU 梯度: Adds | `Adds(tmp, tmp, 1.0, count)` | tmp = 1 + x0 * (1 - sigmoid(x0)) | 标量向量操作 |
| SiLU 梯度: Mul | `Mul(dst, sigmoidX0, tmp, count)` | siluGrad(x0) | VEC向量乘法 |
| 梯度计算: Mul | `Mul(dst, src1, src2, count)` | 梯度乘法 | VEC向量乘法 |
| Clamp 掩码: Compare | `Compare(mask, src, value, CMPMODE::LT/GT, count)` | 生成布尔掩码 | VEC比较指令 |
| Clamp 掩码: And | `And(dst, mask1, mask2, count)` | 组合两个掩码 | VEC逻辑指令 |
| Clamp 掩码: Cast | `Cast(mask, mask, RoundMode::CAST_NONE, count)` | uint8 → float掩码 | 类型转换用于乘法 |
| 数据搬运 | `DataCopy(dst, srcGm[offset], count)` | GM → UB | A5高效搬运 |
| 输出 Cast | `Cast(dst, src, RoundMode::CAST_RINT, count)` | float32 → fp16/bf16 | 舍入模式转换 |
| UB 内复制 | `Copy(dst, src, count)` | UB内部数据复制 | 高效内存操作 |

#### A5 特殊注意事项

- **Double Buffer 使用**:
  - INPUT队列：BUFFER_NUM=2
  - OUTPUT队列：BUFFER_NUM=1（依赖计算结果）
  - 必须在CopyOut后调用`FreeTensor`释放buffer
  
- **PipeBarrier 位置**:
  - 在Compute完成后、CopyOut之前
  - 确保VEC计算完成后再搬运数据
  
- **Tiling参数获取**:
  - 使用`GET_TILING_DATA_WITH_STRUCT`宏
  - TilingData结构体必须与Host端一致
  
- **核间负载均衡**:
  - 每核处理`tokensPerCore`个token
  - 无需跨核同步（element-wise计算）
  - 核数由Tiling计算决定

### 7.2 参考算子实现

| 参考算子 | 路径 | 可借鉴点 |
| --- | --- | --- |
| swi_glu_quant | `ops-nn_7841/quant/swi_glu_quant/` | SwiGLU 前向实现、x0/x1 拆分、clamp 操作、groupIndex 处理 |
| clipped_swiglu | `ops-nn/activation/clipped_swiglu/` | clamp 逻辑、梯度掩码处理 |
| gelu_quant_grad | `ops-nn/activation/gelu_quant/` (若有) | 动态量化反向传播、梯度计算流程 |
| silu_grad | `ops-nn/activation/silu_grad/` (若有) | SiLU 激活函数梯度计算 |

---

## 8. 目录结构规划

```
ops-nn_7841/quant/swiglu_group_quant_grad/
├── CMakeLists.txt
├── README.md
├── swiglu_group_quant_grad_design.md
├── docs/
│   └── aclnnSwigluGroupQuantGrad.md
├── examples/
│   └── test_aclnn_swiglu_group_quant_grad.cpp
├── op_graph/
│   ├── CMakeLists.txt
│   └── swiglu_group_quant_grad_proto.h
├── op_host/
│   ├── CMakeLists.txt
│   ├── swiglu_group_quant_grad_def.cpp
│   ├── swiglu_group_quant_grad_infershape.cpp
│   ├── swiglu_group_quant_grad_tiling.cpp
│   ├── swiglu_group_quant_grad_tiling.h
│   ├── swiglu_group_quant_grad_tiling_utils.h
│   ├── config/
│   │   └── ascend950/
│   │       └── swiglu_group_quant_grad_binary.json
│   └── op_api/
│       ├── aclnn_swiglu_group_quant_grad.cpp
│       ├── aclnn_swiglu_group_quant_grad.h
│       ├── swiglu_group_quant_grad.cpp
│       └── swiglu_group_quant_grad.h
├── op_kernel/
│   ├── swiglu_group_quant_grad.cpp
│   ├── swiglu_group_quant_grad.h
│   └── swiglu_group_quant_grad_base.h
└── tests/
    ├── CMakeLists.txt
    ├── assets/
    │   └── golden.py
    ├── ut/
    │   ├── CMakeLists.txt
    │   ├── op_host/
    │   │   ├── CMakeLists.txt
    │   │   ├── test_swiglu_group_quant_grad_infershape.cpp
    │   │   └── test_swiglu_group_quant_grad_tiling.cpp
    │   └── op_kernel/
    │       ├── CMakeLists.txt
    │       ├── swiglu_group_quant_grad_tiling_def.h
    │       ├── test_swiglu_group_quant_grad.cpp
    │       └── swiglu_group_quant_grad_data/
    │           ├── gen_data.py
    │           ├── gen_tiling.py
    │           └── compare.py
    └ st/
        └ aclnnSwigluGroupQuantGrad/
            ├── atk_aclnnSwigluGroupQuantGrad.json
            └ executor_aclnnSwigluGroupQuantGrad.py
```

---

## 9. Kernel 实现概要（A5 架构）

### 9.1 Kernel 类设计

**SwigluGroupQuantGrad 类结构**:

```cpp
template <typename T>
class SwigluGroupQuantGrad {
    // Pipeline管理
    TPipe pipe;
    
    // Double Buffer队列（VECIN/VECOUT）
    TQue<QuePosition::VECIN, 2> gradYQueue;  // gradY输入
    TQue<QuePosition::VECIN, 2> xQueue;      // x输入（包含x0和x1）
    TQue<QuePosition::VECOUT, 1> gradX0Queue; // gradX0输出
    TQue<QuePosition::VECOUT, 1> gradX1Queue; // gradX1输出
    
    // VECCALC Buffer（中间计算）
    TBuf<QuePosition::VECCALC> x0Buf;           // x拆分后的x0
    TBuf<QuePosition::VECCALC> x1Buf;           // x拆分后的x1
    TBuf<QuePosition::VECCALC> sigmoidX0Buf;    // sigmoid(x0)
    TBuf<QuePosition::VECCALC> siluX0Buf;       // silu(x0)
    TBuf<QuePosition::VEPosition::VECCALC> siluGradX0Buf; // silu梯度
    TBuf<QuePosition::VECCALC> gradY0Buf;       // gradY0（加权后）
    TBuf<QuePosition::VECCALC> tmpBuf;          // 临时计算buffer
    
    // 可选队列（topkWeight存在时）
    TQue<QuePosition::VECIN, 1> topkWeightQueue;
    TQue<QuePosition::VECIN, 1> yOriginQueue;
    TQue<QuePosition::VECOUT, 1> gradWeightQueue;
    
    // Clamp专用buffer（hasClamp时）
    TBuf<QuePosition::VECCALC> x0TruncatedBuf;
    TBuf<QuePosition::VECCALC> x1TruncatedBuf;
};
```

### 9.2 Kernel 计算流程（A5 VEC流水线）

**主流程 Process()**:

```cpp
__aicore__ inline void Process() {
    // 1. 核间负载均衡检查
    if (blockIdx >= maxUsedCoreNum) return;
    
    // 2. Token循环处理
    for (tokenIdx = tokenStart; tokenIdx < tokenEnd; tokenIdx += tileTokens) {
        for (hTileIdx = 0; hTileIdx < numHTiles; hTileIdx++) {
            // 2.1 CopyIn阶段（Double Buffer）
            CopyInGradY(tokenIdx, hTileIdx);  // gradYQueue.EnQue
            CopyInX(tokenIdx, hTileIdx);      // xQueue.EnQue
            
            // 2.2 Compute阶段（VEC流水线）
            LocalTensor<float> gradYLocal = gradYQueue.DeQue();
            LocalTensor<float> xLocal = xQueue.DeQue();
            
            // 拆分x为x0和x1
            Copy(x0Buf.Get(), xLocal, computeSize);
            Copy(x1Buf.Get(), xLocal[computeSize], computeSize);
            
            // Clamp处理（若hasClamp）
            if (hasClamp) {
                Copy(x0TruncatedBuf.Get(), x0Buf.Get(), computeSize);
                Mins(x0Buf.Get(), x0Buf.Get(), clampValue, computeSize);
                Maxs(x1Buf.Get(), x1Buf.Get(), -clampValue, computeSize);
                Mins(x1Buf.Get(), x1Buf.Get(), clampValue, computeSize);
            }
            
            // SiLU梯度计算
            ComputeSiLUGrad(computeSize);
            
            // gradY0计算（加权）
            Copy(gradY0Buf.Get(), gradYLocal, computeSize);
            if (hasTopkWeight) {
                Mul(gradY0Buf.Get(), gradY0Buf.Get(), 
                    topkWeightQueue.DeQue(), computeSize);
            }
            
            // 梯度计算
            ComputeGradX(computeSize);
            
            // Clamp掩码（若hasClamp）
            if (hasClamp) {
                ApplyClampMask(computeSize);
            }
            
            // 2.3 CopyOut阶段
            CopyOutGradX(tokenIdx, hTileIdx);
            
            // 释放buffer
            gradYQueue.FreeTensor(gradYLocal);
            xQueue.FreeTensor(xLocal);
        }
    }
}
```

### 9.3 Kernel 入口函数（A5）

```cpp
extern "C" __global__ __aicore__ void swiglu_group_quant_grad(
    GM_ADDR gradY, GM_ADDR x, GM_ADDR topkWeight,
    GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
    GM_ADDR gradWeight, GM_ADDR workspace, GM_ADDR tiling)
{
    // A5 Tiling数据获取
    GET_TILING_DATA_WITH_STRUCT(SwigluGroupQuantGradTilingData, tilingData, tiling);
    
    // 根据tilingKey选择数据类型模板
    if (tilingData.tilingKey == 100) {
        SwigluGroupQuantGrad<half> op;
        op.Init(...);
        op.Process();
    } else if (tilingData.tilingKey == 200) {
        SwigluGroupQuantGrad<bfloat16_t> op;
        op.Init(...);
        op.Process();
    } else if (tilingData.tilingKey == 300) {
        SwigluGroupQuantGrad<float> op;
        op.Init(...);
        op.Process();
    }
}
```

### 9.4 关键实现细节

**SiLU 梯度计算（避免数值溢出）**:

```cpp
__aicore__ inline void ComputeSiLUGrad(uint32_t computeSize) {
    // sigmoid(x0) = 1 / (1 + exp(x0))，避免exp(-x0)溢出
    Exp(tmpBuf.Get(), x0Buf.Get(), computeSize);
    Adds(tmpBuf.Get(), tmpBuf.Get(), 1.0f, computeSize);
    Div(sigmoidX0Buf.Get(), (float)1.0, tmpBuf.Get(), computeSize);
    
    // silu(x0) = x0 * sigmoid(x0)
    Mul(siluX0Buf.Get(), x0Buf.Get(), sigmoidX0Buf.Get(), computeSize);
    
    // siluGrad(x0) = sigmoid(x0) * (1 + x0 * (1 - sigmoid(x0)))
    Subs(tmpBuf.Get(), (float)1.0, sigmoidX0Buf.Get(), computeSize);
    Mul(tmpBuf.Get(), tmpBuf.Get(), x0Buf.Get(), computeSize);
    Adds(tmpBuf.Get(), tmpBuf.Get(), 1.0f, computeSize);
    Mul(siluGradX0Buf.Get(), sigmoidX0Buf.Get(), tmpBuf.Get(), computeSize);
}
```

**Clamp 掩码生成与应用**:

```cpp
__aicore__ inline void ApplyClampMask(uint32_t computeSize) {
    // 生成掩码
    Compare(maskX0Buf.Get(), x0TruncatedBuf.Get(), clampValue, 
            CMPMODE::LT, computeSize);
    Compare(maskX1LeftBuf.Get(), x1TruncatedBuf.Get(), -clampValue,
            CMPMODE::GT, computeSize);
    Compare(maskX1RightBuf.Get(), x1TruncatedBuf.Get(), clampValue,
            CMPMODE::LT, computeSize);
    And(maskX1Buf.Get(), maskX1LeftBuf.Get(), maskX1RightBuf.Get(), computeSize);
    
    // uint8掩码转float用于乘法
    Cast(maskX0Buf.Get(), maskX0Buf.Get(), RoundMode::CAST_NONE, computeSize);
    Cast(maskX1Buf.Get(), maskX1Buf.Get(), RoundMode::CAST_NONE, computeSize);
    
    // 应用掩码
    Mul(gradX0Local, gradX0Local, maskX0Buf.Get(), computeSize);
    Mul(gradX1Local, gradX1Local, maskX1Buf.Get(), computeSize);
}
```

---

## 10. 风险与待确认项

| # | 风险/待确认 | 说明 | 建议 |
| --- | --- | --- | --- |
| 1 | SiLU 梯度数值稳定性 | exp(-x0) 对大正值可能溢出 float32 范围 | 使用 sigmoid(x) * (1 + x * (1 - sigmoid(x))) 公式，避免直接计算 exp |
| 2 | 大 H 模式性能 | 当 H > 2048 时，需要切分 H 维度，可能导致核内循环开销增加 | 优化 H-tile 的循环顺序，优先处理 token-tile 再处理 H-tile |
| 3 | groupIndex 截断实现 | 无效 token 输出置 0 的实现方式（初始化 vs 单独处理） | 建议在 kernel 启动前使用 memset 初始化输出为 0，性能更好 |
| 4 | gradWeight 计算 | topkWeight 存在时需要 yOrigin 计算 gradWeight，但 yOrigin 可能为 None | 在 ACL NN 接口层检查：若 topkWeight 存在但 yOrigin 为 None，报错 |
| 5 | Double Buffer 效率 | 多个 buffer 使用 Double Buffer，可能导致 UB 空间紧张 | 根据实际 UB 容量动态调整 tileTokens 和 tileH，避免 UB 不足 |
| 6 | 非对齐尾部处理 | H 维度非对齐、token 维度非对齐的尾部处理复杂度 | 使用 DataCopyPad 的 pad 功能简化处理，确保正确性和性能 |
| 7 | topkWeight 广播 | topkWeight shape 为 [tokens, 1]，需广播到 [tokens, H] | 使用 Muls 逐行乘法，或准备 UB buffer 存储广播后的数据 |
| 8 | 输入数据类型一致性 | gradY 和 x 必须同类型，但 yOrigin 类型可不同 | 在 ACL NN 接口层检查数据类型一致性，确保正确性 |
| 9 | 精度验证标准 | 反向传播的精度验证标准可能因应用场景不同而变化 | 建议使用相对误差 ≤ 3% 作为初始标准，后续可根据实际需求调整 |
| 10 | workspace 需求 | 当前设计无需 workspace，但大 H 模式可能需要临时存储 | 评估大 H 模式是否需要 workspace 存储中间结果，避免 UB 空间不足 |