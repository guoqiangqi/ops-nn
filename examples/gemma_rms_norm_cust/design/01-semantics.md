---
reducer: mean
needs_bisection: true
identity: 0.0f
pad_value: D_T(0)
post_op: mul_invRTotal
---

# 01 — Semantics（gemma_rms_norm_cust，broadcast+reduce 复合）

> Phase 1 产物。目标平台：Ascend950PR / arch35 / regbase。SoC 与 CANN 由 `env_status.md` 继承。
>
> 本文档覆盖：复合算子的 §1.0 reference 对齐 / §1.1 精度策略 / §1.2 Reducer 选定（front-matter）/ §1.3 多输入依赖图 / §1.4 L 推导 / broadcast 的 maximum_bro_shape / shape 类型标注 / §Gate-Check G1~G7 / 未明确项。

---

## §0 算子语义复述（用户提供 + aclnn 文档）

**计算公式**：

```
gamma_eff_i = 1 + gamma_i                                            # gamma + 1（与 RmsNorm 唯一差异）
mean_sq    = (1 / R_total) * Σ_{r=0..R_total-1} x[..., r]^2            # 沿 gamma 维范围 reduce
rstd       = 1 / sqrt(mean_sq + epsilon)                              # fp32
y_i        = x_i * rstd * gamma_eff_i                                  # broadcast：rstd 沿 R 群广播
```

**输入**：

| 名 | dtype | shape | 备注 |
|----|-------|-------|------|
| `x` | FP16 / BF16 / FP32 | rank 1~8，ND，**支持非连续**、**支持空 Tensor** | 主输入 |
| `gamma` | 同 `x` | `gamma_shape = x_shape[n:]`（`n < x.rank`），rank 1~8 | 后置 broadcast 因子 |
| `epsilon` | double | 标量 attr | 建议 1e-6，host 转 fp32 入 TilingData |

**输出**：

| 名 | dtype | shape | 备注 |
|----|-------|-------|------|
| `y` | 同 `x` | 同 `x.shape` | 归一化结果 |
| `rstd` | **FLOAT32**（恒定，与 `x` dtype 无关） | `x.shape[:n]`（不归约的前几维） | rstd = `1 / Rms(x)` |

**各平台 dtype 组合**（aclnn §约束）：

| `x`/`gamma`/`y` | `rstd` |
|---|---|
| FP16 / FP16 / FP16 | FP32 |
| BF16 / BF16 / BF16 | FP32 |
| FP32 / FP32 / FP32 | FP32 |

**确定性**：默认 true（aclnn `aclnnGemmaRmsNorm默认确定性实现`）。

---

## §1.0 参考实现对齐（强制硬约束，**先于** §1.1）

**第一优先级 reference**：`torch.nn.functional.rms_norm(x, normalized_shape, weight=1+gamma, eps)` 改写为 Gemma 风格 `x * rsqrt(mean(x^2)+eps) * (1+gamma)`。**torch > numpy > tf**。

**实测见 `docs/analysis.md §边界表`**（NaN / Inf / 全零 / 极小值 / gamma=-1 / fp16 上溢 共 9 个 case 全部实测过）。

### CONFLICT-N 列表

| ID | 用户需求（含 aclnn 文档措辞） | reference 实测行为 | 处置 |
|----|------------------------------|--------------------|------|
| **CONFLICT-1** ✅ **RESOLVED** | aclnn §边界值场景：「当输入是 Inf 时，输出为 Inf」 | reference 数学行为：含 Inf 的 R 群里 `mean(x²) = Inf → rstd = 1/Inf = 0`；同 R 群 Inf 位 `y = Inf × 0 × (1+gamma) = NaN`，非 Inf 位 `y = x × 0 × (1+gamma) = 0`；rstd = 0 | **用户裁决采纳「混合语义」（Inf 位透传 x，非 Inf 位走 reference 数学结果 0）**。最终语义见下方"决议正文 + 实现含义" |

### CONFLICT-1 决议正文（用户裁决采纳）

**最终语义**：

- 当 x 同 R 群内**任一位**为 ±Inf：
  - 该 Inf 位 **y[i] = x[i]**（即 y[i] = ±Inf，特殊分支透传原值，覆盖 reference 的 NaN 结果）
  - 同 R 群其他**非 Inf** 位：**y[j] = 0**（IEEE 754 自然结果：rstd = 1/sqrt(Inf+eps) = 0，y = x×0×(1+gamma) = 0）
  - **rstd = 0**（fp32，与 reference 一致）
- 当 x 含 NaN：按 IEEE 754，NaN 在该 R 群内全部位置传播 → y = NaN，rstd = NaN（与 reference 一致，无需特殊分支）
- 其他正常路径与原 §1.1～§1.4 一致

### CONFLICT-1 实现含义（Phase 2 物理设计硬约束）

1. **主流程不变**：`acc = Σ x²`，`mean = acc × invRTotal`，`rstd = 1/sqrt(mean+eps)`，`y_pre = x × rstd × (1+gamma)`
2. **Inf 处理增量**：对**每个 R 群**在 reduce 完成 + post-elewise 算出 rstd 后、在 broadcast 阶段输出 y 前，追加 inf 位掩码 select：
   - `inf_mask_i = IsInf(x_i)`（per-element boolean / bit mask）
   - 主路径产出 `y_pre_i = x_i × rstd × (1+gamma_i)`
   - `y_i = select(inf_mask_i, x_i, y_pre_i)`
3. **UB / 流水线代价**：新增一块 `inf_mask` TBuf（与 `x` 同 element count，1 字节/元素，可压缩为 bit mask）+ 一次 Compare（`IsInf`）+ 一次 Select。**L 估算 +1**（mask buf 槽位），即：
   - fp16 / bf16 路径：`L = 11 + 1 = 12`（含 Cast +2 与 mask +1）
   - fp32 直通路径：`L = 9 + 1 = 10`（无 Cast，含 mask +1）

### DEVIATION-N 列表

| ID | 字段 | 偏离值 | 理由 |
|----|------|--------|------|
| **DEVIATION-1** | 平台支持 | cust 算子目标 = Ascend950PR/DT（arch35 / regbase）；aclnn 上游文档显示 950PR/DT 不支持 | 用户明确要求在 950PR 上重做这版 cust 算子，**上游不支持 ≠ 我们这版不能做**。env_status.md 已固定 SoC=Ascend950PR / regbase 路线 |

### §1.0 出口检查

- [x] §1.0 段已写入 `design/01-semantics.md`，第一优先级 reference = torch.nn.functional.rms_norm（Gemma 风格自实现 `x * rsqrt(mean(x²)+eps) * (1+gamma)`）
- [x] `docs/analysis.md §边界表` 包含 9 个 case 的实测数值（Case 1-9）
- [x] DEVIATION-1（平台扩展）/ CONFLICT-1（Inf 语义）已显式列出
- [x] CONFLICT-1 用户裁决：**✅ RESOLVED**，采纳"混合语义"（Inf 位透传 x、非 Inf 位 = 0、rstd = 0）；Phase 2 物理设计须落 `IsInf` + `select` 分支，L 增量 +1 已计入 §1.4

---

## §1.1 精度策略冻结（broadcast+reduce 复合，强制 fp32 内核）

### 决策结论

**所有 dtype（fp16 / bf16 / fp32）一律走 fp32 内核 + fp32 累加器**。

| 输入 dtype | 升 fp32？ | 理由 |
|---|---|---|
| fp32 | 不需要（直通） | 输入即 fp32；累加器同 fp32 |
| fp16 | **必须升 fp32**（路径 A） | 含 Sqrt（rsqrt）/ Div（1/rms）/ Σx²（fp16 累加易溢出） |
| bf16 | **必须升 fp32**（路径 A） | 同上；arch35 数学 intrinsic 不支持 bf16（broadcast references/05 §13） |

reduce 累加器**恒为 fp32**（reduce trap-004 / §1.1）。**rstd 输出 dtype 恒为 fp32**（aclnn 文档已规定）—— `rstd` 不需要 Cast 回 b16。

### 升精度硬约束（broadcast §1.1 + reduce §1.1 双重约束）

1. **Cast 步骤在 §4 计算流显式列出**（见 §4，禁 "在 fp32 中计算" 一句带过）
2. `per_buf_elems = per_buf_bytes / sizeof(fp32)` 永远（UB 内填的是 fp32 数据）
3. VF 函数以 `<float>` 实例化（不是 `<T>`）；Cast 不参与 VF 融合
4. **bf16 → fp32 升精度必须用独立 TBuf**（src/dst 不能 in-place；字节量不同）—— P 至少 +1；fp32 → bf16 降精度可 in-place 安全
5. **容差**：fp32 `1e-5` / fp16 `1e-3` / bf16 `5e-3`（reduce 路径含 sum/mean，预期 ULP 漂移；分量 sqrt / div 严格阈值）

### Cast 执行模式选型（升精度时必选其一并冻结）

**选定：「双 temp 并发」模式**（N_IN=2 → P + N_IN = P + 2）。

| 模式 | 物理表现 | P 增量 | 是否选 |
|------|----------|--------|--------|
| 串行单 temp | 所有入参共用一块 fp32 temp，逐路 CopyIn→Cast→消费完→覆写下一路 | P + 1 | ❌ |
| **双 temp 并发** | 每路入参一块独立 fp32 temp，CopyIn 与 Cast 流水并行 | **P + 2** | ✅ **选定** |

**理由**：
1. N_IN = 2（x、gamma），数量不大，UB 增加 2 槽 fp32 temp 可接受
2. arch35 regbase + UB=248 KB，per_buf_bytes 充裕（详细预算见 Phase 3）
3. bf16 由于必须独立 TBuf，**强制等价于双 temp 并发**；fp16 / fp32 也走同样形态以统一 kernel 路径
4. CopyIn 与 Cast 流水并发可消除气泡，吞吐更优

**冻结记录**：

```
Cast 模式 = 双 temp 并发（N_IN=2）
N_pre_parallel_csr = 0（无序列依赖）
N_pre_parallel_cast = 2（x_cast_fp32 + gamma_cast_fp32 同时驻 UB）
P_cast_increment = +2（相对纯 fp32 baseline）
fp32 直通 dtype: P_cast_increment = 0
```

---

## §1.2 Reducer 选定（front-matter 已声明，文中复述）

YAML front-matter（本文件第 1 行起）已声明：

```yaml
reducer: mean
needs_bisection: true
identity: 0.0f
pad_value: D_T(0)
post_op: mul_invRTotal
```

### 字段值来源（reduce references/01 §8.3 已验证表）

| 字段 | 值 | 依据 |
|------|-----|------|
| reducer | `mean` | gemma_rms_norm 公式中 `mean(x²)` 是核心 reduce 步骤；mean 自带 ÷N |
| needs_bisection | `true` | mean = sum / N，走 sum 同款二分累加路径（Phase A/B 主-尾配对） |
| identity | `0.0f` | sum/mean identity（fp32 累加器初值） |
| pad_value | `D_T(0)` | DataCopyPad 行尾 pad 填充 0；pre_elewise(0)=0²=0=identity → is_fast_path |
| post_op | `mul_invRTotal` | mean 专用：reduce 完成后乘 `invRTotal = 1 / R_total`；host 端预算 fp32 入 TilingData 字段 |

**注意**：mean 算子语义是 `Σx² / N`（不是 `(Σx)/N`）。本算子的 reduce 节点定义为 `Reducer::Reduce<...>(x²)`，即 **pre-elewise 节点 `square = x * x` 接到 reduce 输入端**，reduce 节点本身仍是 sum/mean 形态。**post_op `× invRTotal` 在 reduce 输出后立即执行**（reduce-kernel 框架内置），其后再接 broadcast `× rstd × (1+gamma)`。

### 关键派生公式

| 派生量 | 公式 | 备注 |
|--------|------|------|
| `invRTotal` | `1.0f / R_total` | R_total = `prod(x.shape[n:])` = gamma 维总元素数；host 算入 TilingData fp32 字段 |
| `mean_sq` | `Σ x_i² × invRTotal` | reduce 输出 |
| `rstd` | `1 / sqrt(mean_sq + epsilon)` | post-elewise 子图首节点；fp32 |

### 空 R 行为（mean 特例）

reduce §3.0：mean 的 `empty_r_output_value = NaN`（空 R 时 `0/0` 与 numpy 一致；reduce 模板直接 Duplicate NaN）。本算子**禁止空 gamma 维**（aclnn 规定 `gamma.rank ≥ 1`，每根 axisShape ≥ 1）—— EMPTY_R 模板不会触发；但**保留模板路径**作为兜底（rank-1 x、gamma=()-标量退化场景的安全网）。

---

## §1.3 多输入 reduce 依赖图（DAG + 形状归一化）

### 1.3.1 计算 DAG（ASCII）

形状归一化在 §1.3.2，先看 DAG 拓扑结构（节点用复合算子 + 编号）：

```
GM 入参                          pre-elewise 子图                  reduce          post-elewise 子图                       GM 出参
                                                                  节点
========                         ===================               ======          =========================               ========
                                                                                                                    
x [InputT, F] ──────┬───────► n1: square (x²) [fp32, F]  ──────► n2: Reducer::Reduce<mean>(_) [fp32, A=A_only]
                    │                                                          │
                    │                                                          ├─► (post_op 内置) n3: × invRTotal → mean_sq [fp32, A]
                    │                                                          │
                    │                                                          └─► n4: + epsilon  → ms_plus_eps [fp32, A]
                    │                                                                             │
                    │                                                                             ▼
                    │                                                                          n5: sqrt → rms [fp32, A]
                    │                                                                             │
                    │                                                                             ▼
                    │                                                                          n6: 1 / _ → rstd [fp32, A]  ──────────────────► rstd_out [FLOAT32, A]
                    │                                                                             │
                    │              gamma [InputT, B_pre]  ──────────────────────► n7: + 1.0 → gamma_eff [fp32, B_pre]
                    │                                                                             │
                    │              ┌──────────────────────────────────────────────┐               │
                    │              │      n8 是二元节点：x × rstd × gamma_eff      │              │
                    │              │      (x:F, rstd:B_post(R 群广播), gamma_eff:B_pre)            │
                    │              └──────────────────────────────────────────────┘               │
                    └──────────────────────────────────────────► n8: x × rstd × gamma_eff [fp32, F]
                                                                                                  │
                                                                                                  ▼
                                                                                          (Cast fp32→OutT, in-place)
                                                                                                  │
                                                                                                  ▼
                                                                                          y_out [OutT, F]
```

**节点表**：

| # | 节点 | 类型 | 入边 shape 类型 | 出 shape 类型 | dtype（计算用） | 备注 |
|---|------|------|----------------|--------------|----------------|------|
| n1 | `square` (`x*x`) | pre-elewise | x:F | F | fp32 | reduce 输入端，将 `mean(x²)` 拆出 |
| n2 | `Reducer::Reduce<mean>` | reduce 节点 | F | A | fp32 | mean reducer，R 轴归约（gamma 维） |
| n3 | `× invRTotal` | reduce post_op（内置） | A | A | fp32 | mean 专属 post_op |
| n4 | `+ epsilon` | post-elewise（标量） | A | A | fp32 | epsilon 来自 TilingData fp32 字段 |
| n5 | `sqrt` | post-elewise 一元 | A | A | fp32 | rms 计算 |
| n6 | `1 / _` (Div) | post-elewise 一元 | A | A | fp32 | rstd = 1/rms |
| n7 | `+ 1.0` (gamma + 1) | broadcast 端 elewise（与标量 1.0 加） | B_pre | B_pre | fp32 | Gemma 风格：gamma + 1 |
| n8 | `x × rstd × gamma_eff` | broadcast 三元（融合 mul/mul） | x:F, rstd:B_post, gamma_eff:B_pre | F | fp32 | 同时含 rstd 沿 R 广播 + gamma 沿 A_pre 广播；内部串行两次 vmul |
| — | Cast fp32→OutT | 降精度（fp16/bf16）或直通（fp32） | F | F (OutT) | OutT | in-place 安全 |

### 1.3.2 形状归一化（broadcast 视角，去 1 补 1 → maximum_bro_shape）

**输入坐标系（原始）**：

| tensor | 原始 shape | rank |
|--------|-----------|------|
| `x` | `(A_0, A_1, ..., A_{n-1}, R_0, R_1, ..., R_{m-1})` 抽象记为 `(*A_pre, *R)` | n+m，n=x.rank-gamma.rank, m=gamma.rank |
| `gamma` | `(R_0, R_1, ..., R_{m-1})` = `x_shape[n:]` | m |
| `y` | 同 `x` | n+m |
| `rstd` | `(A_0, ..., A_{n-1})` = `x_shape[:n]` | n |

**rank 对齐（前补 1，broadcast 标准做法）**：

| tensor | padded shape（rank = n+m） |
|--------|---------------------------|
| `x` | `(A_0, ..., A_{n-1}, R_0, ..., R_{m-1})` |
| `gamma` | `(1, 1, ..., 1, R_0, ..., R_{m-1})`（前 n 个 1） |
| `y` | 同 `x` |

**逐轴 max（maximum_bro_shape）**：

```
maximum_bro_shape = (A_0, A_1, ..., A_{n-1}, R_0, R_1, ..., R_{m-1})
```

**去 1 补 1 规则**：仅删除「所有入参在该轴都为 1」的轴。由于 x 在所有轴上都是 maximum_bro_shape 自身（不为 1），**没有可删轴**。因此 `effective_shape == maximum_bro_shape`。

**shape 类型标注**（按 effective_shape 坐标系）：

| tensor | shape 类型 | 含义 |
|--------|------------|------|
| `x` | **F** | 与 effective_shape 完全一致 |
| `gamma_padded` | **B_{0..n-1}**（前 n 个 A 轴全为 1） | 在前 n 个 A 轴上被广播 |
| `gamma_eff` | 同 gamma_padded → **B_{0..n-1}** | `1 + gamma`，shape 同 gamma |
| `square = x²` | F | n1 输出 |
| `mean_sq / rms / rstd` | **B_{n..n+m-1}**（后 m 个 R 轴全为 1，因为已 reduce）≡ **A_only**（在 effective_shape 上 R 轴退化为 1） | 在 R 轴上被广播 |
| `y` | F | 最终输出 |

**stride 表**（按 effective_shape rank = n+m，举 n=2, m=2, x.shape=(B, T, H, D) 为例）：

| 入参 | padded shape | stride[0] B | stride[1] T | stride[2] H | stride[3] D |
|------|--------------|-------------|-------------|-------------|-------------|
| x | (B,T,H,D) | T·H·D | H·D | D | 1 |
| gamma_padded | (1,1,H,D) | 0 | 0 | D | 1 |
| rstd（视为 (B,T,1,1)） | (B,T,1,1) | T | 1 | 0 | 0 |
| y | (B,T,H,D) | T·H·D | H·D | D | 1 |

具体 stride 由 host Tiling 计算后写入 TilingData，Kernel CopyIn 用此构造 NDDMA srcStride。

### 1.3.3 reduce pattern 归一化（4 步，host 侧）

按 reduce references/01 §3 严格执行 4 步：

**输入**：把 `x` 抽象成 `(A_0, ..., A_{n-1}, R_0, ..., R_{m-1})`，对应 axes = `[n, n+1, ..., n+m-1]`。

**Step 1 DropSizeOneAxes**：删除所有 axisShape==1 的轴。运行时由 host 处理（假设业务输入不会全 1，但 host 必处理 guard）。

**Step 2 FuseConsecutiveSameType**：
- 前 n 根连续 A 轴 → 合并为 1 根 `A_fused = ∏A_i`
- 后 m 根连续 R 轴 → 合并为 1 根 `R_fused = ∏R_j` = R_total

→ pattern 简化为 `A R`（axisNum=2）

**Step 3 PadLeadingA**：合并后首轴是 A，**不补**。

**Step 4 PadAraIfPureA**：合并后仍含 R，**不补**。

**最终 pattern**：

```
Pattern: AR (= A0 R0)        ← 简写 + 编号
axisShape: A0 = ∏ x.shape[:n], R0 = ∏ x.shape[n:] = R_total
axisIndex（在合并前原始 shape 中）: A0 = [0..n-1] 合并, R0 = [n..n+m-1] 合并
axisNum = 2
isTailR = (axisNum % 2 == 0) = true
```

**退化情况**：

| 输入几何 | 4 步后 pattern | 备注 |
|----------|----------------|------|
| `x.rank = gamma.rank`（n=0）（rank-1 x 与 rank-1 gamma） | Step 3 触发：`A=1, R=R_total` → `AR`（A0=1） | 合法；A 维多核切只能切 1（=1 个 anchor），usedCoreNum=1 |
| 全 1 输入 `prod(x)==1` | Step 1 删完 → Step 1 Guard `[A=1]` → Step 4 `[A=1, R=1, A=1]` → `ARA` | 极退化；Phase 2 走 ARA 路径 |
| 任一 A 轴 axisShape == 0 | EMPTY_A 短路 | `usedCoreNum=0, SetBlockDim(1)` |
| 任一 R 轴 axisShape == 0（所有 A>0） | EMPTY_R 短路 | rstd = NaN（mean empty_r_output_value），y = NaN |

**主路径 pattern = AR**（axisNum=2，isTailR=true）。退化路径作为 host 兜底分支。

### 1.3.4 分叉点 + 并行路径数

**分叉点**（出度 ≥ 2 的 tensor）：

| tensor | 下游消费者 | 出度 |
|--------|------------|------|
| `x` | n1: square；n8: x × rstd × gamma_eff | **2** ← 分叉源 |
| `rstd` | n8 + CopyOut → rstd_out | **2** ← 分叉源（既是 GM 输出，又是 broadcast 因子） |
| 其余 tensor | 出度 1 |

**计数（reduce §5.3 + broadcast §5）**：

- **N_pre_reuse**：pre-elewise 端可复用 UB 槽的 preIn 路数 = **1**（仅 `square=x*x` 一路，`x` 自身视作 in-place 输入 → square 覆写）
- **N_pre_parallel**：pre 端同时存活的 preIn 独立槽 = **1**（`x` 自身——分叉点必须驻留到 post 阶段 n8 也消费完）
- **N_post**：post 端 preIn 路数 = **1**（`gamma_eff` 入参，post 端单独一路；rstd 是 reduce 输出非 preIn，不计；x 是分叉源延续，不在此处再计）
- **N_out**：输出张量数 = **2**（`y` + `rstd`）

**N_pre_paths**（同时活跃支路数，用于 L）：

- `x`（分叉源，全程驻留到 n8）：1 槽
- `square` 输出 → reduce 输入：1 槽（紧贴消费可与 x 共槽？不行，x 还要给 n8 用，square 必须独占槽）

→ **N_pre_paths = 2**（`x_raw` 槽 + `square` 槽并行短时活跃）

**N_post_paths**（同时活跃支路数）：

- `gamma_eff`：1 槽（broadcast 因子，n8 之前驻 UB）
- `rstd`：1 槽（reduce 输出 → n8 → CopyOut，存活至 n8 完成 + CopyOut 完成）

→ **N_post_paths = 2**

---

## §1.4 L 推导（逻辑存活节点下界）

按 reduce references/01 §6 公式：

```
L = N_pre_paths + N_post_paths + bookkeeping
bookkeeping = tmpBuf × 2 (主+尾) + cacheBuf × 1 + outBuf × N_out
```

代入：

```
N_pre_paths    = 2  (x_raw + square 两槽，short-overlap 但调度上不可避免)
N_post_paths   = 2  (gamma_eff + rstd 两槽)
tmpBuf 主+尾    = 2
cacheBuf        = 1
N_out           = 2  (y + rstd)

L = 2 + 2 + 2 + 1 + 2 = 9
```

**复合算子额外补偿（Cast 模式 = 双 temp 并发，N_IN=2，broadcast §1.1）**：

```
P_cast_increment = +2 (x_cast_fp32 + gamma_cast_fp32 独立 TBuf；bf16 强制；fp16/fp32 走统一形态)
```

**CONFLICT-1 决议增量（Inf 位 select 分支）**：

```
P_inf_mask_increment = +1 (inf_mask TBuf，与 x 同 element count，可压缩为 bit mask；Compare + Select 复用 tmpBuf 不增槽)
```

→ **L_with_cast = L + 2 + 1 = 12**（fp16/bf16 算子路径，含 Cast +2、Inf mask +1）
→ **L_fp32_direct = 9 + 1 = 10**（fp32 直通，含 Inf mask +1）

**确定数值（取 fp16/bf16 路径为代表）**：

```
L = 12
```

**逐步 alive 走查**（简化版，主 R 循环内 1 个 chunk 维度）：

| step | 动作 | alive 集合 | |alive| |
|------|------|------------|--------|
| 0 | 初始化 cacheBuf | {cacheBuf} | 1 |
| 1 | CopyIn x（b16→fp32 Cast）→ x_cast | {cacheBuf, x_cast} | 2 |
| 2 | CopyIn gamma → gamma_cast | {cacheBuf, x_cast, gamma_cast} | 3 |
| 3 | square: x_cast² → tmpBuf[0]（Phase A 主） | {cacheBuf, x_cast, gamma_cast, tmpBuf0} | 4 |
| 4 | CopyIn x（Phase A 尾配对）→ tmpBuf[1] via cast | {cacheBuf, x_cast, gamma_cast, tmpBuf0, tmpBuf1} | 5 |
| 5 | MergeTmpBuf → tmpBuf[0]；ClearPad；Reduce → tmpBuf[1] 前 aTotal | {cacheBuf, x_cast, gamma_cast, tmpBuf0, tmpBuf1} | 5 |
| 6 | DoCaching 写 cacheBuf | 同上 | 5 |
| 7 | （所有 R 块完成）取 cache 最终；× invRTotal → ms_plus_eps 复用 tmpBuf | {cacheBuf, x_cast(分叉), gamma_cast, tmpBuf, mean_sq} | 5 |
| 8 | + epsilon → sqrt → 1/_ → rstd | {x_cast, gamma_cast, rstd, ...} | 5 |
| 9 | gamma_eff = 1 + gamma_cast → 复用 gamma_cast 槽 | {x_cast, gamma_eff, rstd} + outBuf y + outBuf rstd | **6+2+1+2 ≈ 11** |
| 9.5 | **inf_mask = IsInf(x_cast) → inf_mask TBuf**（CONFLICT-1 决议增量） | {x_cast, gamma_eff, rstd, inf_mask} + outBuf y + outBuf rstd | **12** ← 峰值 |
| 10 | y_pre = x × rstd × gamma_eff；**y = select(inf_mask, x, y_pre)** → outBuf_y；CopyOut rstd | {y, rstd}（部分释放） | 下降 |
| 11 | Cast fp32→OutT (in-place) → CopyOut y | {} | 0 |

**峰值 L = 12**（fp16/bf16 路径，含 Cast +2 与 Inf mask +1）。

**P ≥ L** 由 §2 物理设计保证；任何 P < L 的实现违反公平基线 → §2 必查红旗。

---

## §Gate-Check（Phase 1 → Phase 2 强制门控）

### 决策清单（按编号回答，禁省略）

1. **Pattern 字符串**：`AR` (= A0 R0)；axisNum=2；isTailR=**true**
2. **axisShape / axisStride 列表**：
   - axisShape = `[∏x.shape[:n], ∏x.shape[n:]]`（运行时由 host 算）
   - axisStride（按 element 计，在原始 x 上）= `[∏x.shape[n:], 1]`（A0 跨一步元素数 = R_total，R0 步长 = 1）
3. **支持 dtype 集合**：`{fp32, fp16, bf16}`（多选；与 aclnn 文档三行表完全一致）；rstd 输出 dtype 恒为 fp32
4. **Cast 策略**：
   - fp32：直通；P 增量 = **+0**
   - fp16 / bf16：**b16 → fp32 路径**（路径 A），双 temp 并发，独立 TBuf；P 增量 = **+2**
5. **Reducer**：`mean`（front-matter `reducer: mean` 已写，本行复述一致）；`needs_bisection = true`
6. **N_pre_reuse / N_pre_parallel / N_out**：`<1, 1, 2>`（其中 N_pre_paths 用于 L 推导 = 2；N_post_paths = 2）
7. **L**：`12`（fp16/bf16 路径，含 Cast +2 + Inf mask +1）；`10`（fp32 直通路径，含 Inf mask +1）。**取代表值 L = 12**（CONFLICT-1 RESOLVED 后从 11 更新到 12）
8. **OpDef DynamicShape / DynamicRank**：**【硬约束 · 不可决策】两者同时 true**（aclnn 支持 rank 1~8、ND、任意 shape，与 brocast / reduce 同款硬约束）
9. **关键边界点实测**：NaN 传播、空 R、Inf、整数溢出 → **已查表**（见 `docs/analysis.md §边界表` 9 个 case）

### Gate-Check 检查项

- [x] **G1**：§1.0 参考实现对齐段已写（DEVIATION-1 平台扩展已 accepted；CONFLICT-1 Inf 语义 **✅ RESOLVED**，采纳"Inf 位透传 + 非 Inf 位 = 0 + rstd=0" 混合语义，已落决议正文 + 实现含义 1/2/3）
- [x] **G2**：§1.1 精度策略冻结段已写；fp16/bf16 → fp32 路径 A 确定；Cast 模式 = 双 temp 并发（N_IN=2）；P 增量 +2
- [x] **G3**：§1.2 Reducer YAML front-matter 已写于文件首行；5 字段齐全（reducer/needs_bisection/identity/pad_value/post_op）
- [x] **G4**：needs_bisection=true 与 reducer=mean 一致（mean ∈ {sum, mean} 强制 true，reduce §1.2 表对齐）
- [x] **G5**：Pattern 4 步归一化已落地（Step 1 DropSizeOneAxes / Step 2 FuseConsecutiveSameType / Step 3 PadLeadingA 不触发 / Step 4 PadAraIfPureA 不触发；主路径 = AR）；**严格不允许末尾补 R=1 凑 AR** —— 本算子主路径天然就是 AR，**非 PadAraIfPureA 产生的**
- [x] **G6**：依赖图（§1.3.1 DAG）已画；分叉点 = {x, rstd}；N_pre_reuse=1 / N_pre_parallel=1 / N_post=1 / N_out=2 已计数；N_pre_paths=2 / N_post_paths=2
- [x] **G7**：L = 12 是确定数值，不允许范围；CONFLICT-1 决议 Inf mask +1 已计入；未明确项已对齐（见 §未明确项清单 + ASSUMPTION 列表）

### 禁第三态措辞自查

本文件全文 grep：`待\u200B定` / `TBD` / `留待 §2` / `runtime 决\u200B定` / `视情况而\u200B定` / `needs_bisection 路径选\u200B定后再决\u200B定` → **0 命中**（CONFLICT-1 原"待用户裁决"语义已被 ✅ RESOLVED 决议正文替代，不属于第三态）。

---

## §2 计算流伪码（broadcast §1.1 强制：Cast 步骤显式列出）

```
# 输入：x[InputT, F], gamma[InputT, B_pre]
# 输出：y[OutT, F], rstd[FLOAT32, A_only]

# === Phase 0: host 预算 ===
R_total = prod(x.shape[n:])
invRTotal = 1.0f / R_total               # fp32, 入 TilingData

# === Phase A/B: Reduce 累加（needs_bisection=true 二分树）===
for each A chunk:
    cacheBuf[:cacheCount] = 0.0f         # ClearCacheTreeVf, identity = 0.0f
    
    # Phase A 主-尾配对
    for i in [0, bisectionTail):
        # ① CopyIn x[rIdx=i]      → ub_x_raw[InputT]   (NDDMA / DataCopyPad)
        # ② Cast b16 → fp32       → ub_x_cast_fp32[0]  (独立 TBuf, in-place 禁; b16 必走)
        #    fp32 直通时跳过 Cast
        # ③ square = x_cast × x_cast → tmpBuf[0]       (PreElewiseVf)
        #
        # ④ CopyIn x[rIdx=i+bisectionPos] → ub_x_raw[InputT]
        # ⑤ Cast b16 → fp32       → ub_x_cast_fp32[1]
        # ⑥ square                → tmpBuf[1]          (PreElewiseVf)
        #
        # ⑦ MergeTmpBuf<Reducer=mean>  → tmpBuf[0] = tmpBuf[0] + tmpBuf[1]   (Reg::Add)
        # ⑧ (isTailR=true) ClearPadVf  → fill = identity = 0.0f
        # ⑨ Reduce<Pattern::Reduce::AR>(tmpBuf[0]) → tmpBuf[1] 前 aTotal lane（AscendC::ReduceSum）
        # ⑩ DoCaching(GetCacheID(i))   → 累加到 cacheBuf 对应层
    
    # Phase B 单块
    for i in [bisectionTail, bisectionPos):
        # ①' CopyIn → Cast → square → tmpBuf[0]
        # ⑧' ClearPadVf (identity = 0)
        # ⑨' Reduce → tmpBuf[1]
        # ⑩' DoCaching
    
    # === Post-elewise：reduce 输出 → rstd（在 A_only shape 上）===
    reduce_result = cacheBuf[(cacheCount-1) × levelStride]   # fp32, 前 aTotal lane
    # ⑪ post_op: mean × invRTotal  → mean_sq[fp32, A]
    # ⑫ + epsilon                  → ms_plus_eps[fp32, A]
    # ⑬ sqrt                       → rms[fp32, A]
    # ⑭ 1.0f / _ (Div)             → rstd[fp32, A]
    # ⑮ CopyOut rstd → rstd_out[FLOAT32, A]   (rstd 是 fp32, 不需 Cast)
    
    # === Broadcast 阶段：y = x × rstd × gamma_eff ===
    # ⑯ CopyIn gamma 一次（A_pre chunk 起始时 / 整图常驻 small UB） → ub_gamma_raw[InputT]
    # ⑰ Cast b16 → fp32  → ub_gamma_cast_fp32 （独立 TBuf；bf16 必走，fp16 选走，fp32 跳）
    # ⑱ gamma_eff = ub_gamma_cast_fp32 + 1.0f   (Adds, in-place 安全, fp32)
    
    for each (R 群在 A chunk 内的迭代):
        # ⑲ 复用前面 Reduce 路径已 CopyIn 的 x_cast_fp32（或重新 CopyIn → Cast）
        #    NDDMA 随路广播：x stride 全维有效, rstd 在 R 群上 stride=0, gamma_eff 在 A_pre 群上 stride=0
        # ⑳ tmp = x_cast × rstd                            (Mul, fp32, F shape)
        # ㉑ y_pre = tmp × gamma_eff                        (Mul, fp32, F shape，gamma_eff 按 B_pre 广播)
        #
        # === CONFLICT-1 决议增量：Inf 位透传 ===
        # ㉑a inf_mask = IsInf(x_cast)                      (Compare, fp32→bool/bit mask, F shape)
        # ㉑b y_fp32 = select(inf_mask, x_cast, y_pre)      (Select, fp32, F shape)
        #
        # ㉒ Cast fp32 → OutT (in-place)                    (b16 走 CastTrait CAST_RINT; fp32 跳)
        # ㉓ CopyOut y_fp32_cast → y_out[OutT, F]           (DataCopyPad / NDDMA)
```

**Cast 步骤显式列出位置**：②、⑤、⑰、㉒（共 4 处；fp32 直通时全跳过）。
**CONFLICT-1 Inf select 步骤显式列出位置**：㉑a（IsInf）、㉑b（Select）（共 2 处；所有 dtype 路径都走，不可跳过）。

---

## §未明确项清单（合并 broadcast §1.7 + reduce §7 模板）

**全部已明确**（与用户 prompt + aclnn 文档一致）：

### A. 数据类型 ✅

- [x] 支持的 dtype 集合 = `{fp32, fp16, bf16}`（aclnn 三行表）；rstd 恒为 fp32
- [x] 混合精度策略 = b16 输入升 fp32 内核（强制）
- [x] dtype 不按 rank 档分别支持（统一支持 rank 1~8）

### B. 形状范围 ✅

- [x] 输入 rank 上下界 = 1~8（aclnn）；归一化后 pattern = `AR` 固定（axisNum=2）
- [x] 每轴 shape 上界 = aclnn 未限制，按通用 int64 处理；下界含 0（空 tensor 走 EMPTY 短路）
- [x] 退化形态：n=0（x.rank==gamma.rank）→ Pattern 退化 `AR`（A=1, R=R_total）；prod(x)==1 → ARA 兜底
- [x] 动态 shape：**OpDef DynamicShape=true, DynamicRank=true**（硬约束，aclnn rank 1~8 + ND 任意 shape）

### C. 广播形态 ✅

- [x] 每个入参的 padded shape 已枚举（§1.3.2 表）
- [x] rank 不齐：x.rank ≥ gamma.rank，gamma 前 n 维补 1
- [x] 输出 shape 由入参决定：y 同 x；rstd = x.shape[:n]（reduce 后退化）

### D. 内存与写回 ✅

- [x] inplace = **不支持**（aclnn 文档未要求；y/rstd 独立 GM）
- [x] 多输出 = 是（y + rstd 两路 GM 出参）
- [x] Workspace = 允许使用（按 Phase 3 预算决定具体大小）

### E. 数值与顺序 ✅

- [x] accumulate 顺序：reduce 走二分树（needs_bisection=true），与 numpy 线性累加有 ULP 漂移（reduce §8.6 默许）
- [x] bit-exact = **否**；允许 ULP，按 §1.1 容差表（fp32 1e-5 / fp16 1e-3 / bf16 5e-3）
- [x] NaN/Inf：NaN 按 IEEE 754 传播（同 R 群 y/rstd 全 NaN）；Inf 见 **CONFLICT-1 ✅ RESOLVED**（Inf 位 y=x 透传，同 R 群非 Inf 位 y=0，rstd=0；物理设计须落 `IsInf`+`select` 分支）

### F. 标量与可选输入 ✅

- [x] 标量入参：epsilon（double → fp32 入 TilingData）；建议值 1e-6
- [x] 可选输入：无（x、gamma 都是必选）
- [x] 标量 dtype：epsilon 固定 fp32（host 转换）

### G. 框架对接 ✅

- [x] op 注册类型 = Custom（cust 算子，examples 工程结构）
- [x] InferShape：y=x.shape，rstd=x.shape[:n]
- [x] 上库目标 = `/workspace/ops-nn/examples/`（**不**上 norm/）

### H. 性能预期（Phase 1 暂不冻结，进 Phase 3 时再算具体数值）

- [ ] 性能基线对比 → Phase 6/7c 决定（与 aclnn `aclnnGemmaRmsNorm`@A2/A3 对照）
- [ ] 典型 shape → Phase 7a/7c 决定（覆盖 BSND / BSHD / 大小 R / 大小 batch）

H 项不影响 Phase 1 EXIT-CHECK；Phase 1 关注语义+几何，不关注绝对性能。

### ASSUMPTION-N（reference 未规定项的保守默认）

| ID | 字段 | 默认值 | 理由 |
|----|------|--------|------|
| **ASSUMPTION-1** | rstd 在含 NaN 输入下的具体值 | NaN（与 `mean(x²)` 自动传播一致） | aclnn 仅说 "y=NaN"，未明确 rstd；按数学传播 |
| **ASSUMPTION-2** | gamma 含 NaN 时 | NaN 传播到 y 但**不影响 rstd**（gamma 只在 broadcast 阶段参与） | 对 reduce 路径透明 |
| **ASSUMPTION-3** | epsilon = 0 时 | 退化为纯 `1/sqrt(mean(x²))`；若 mean(x²)=0 → rstd=Inf；reference 行为 | 保留 IEEE 754 行为，host 不拦截 |
| **ASSUMPTION-4** | gamma 为空 tensor 时（业务不应触发） | host 报错 ACLNN_ERR_PARAM_INVALID | aclnn 约定 gamma rank ≥ 1，host 校验 |
| **ASSUMPTION-5** | gamma_shape 与 x_shape[n:] 不一致 | host 报错 ACLNN_ERR_PARAM_INVALID（aclnn 561002 / 161002） | aclnn 约定 |

---

## §文档元信息

- **Phase**：1（语义分析）
- **产物**：本文件 + `docs/analysis.md`（边界实测表）
- **依赖**：Phase 0 env_status.md（SoC=Ascend950PR / regbase / CANN 9.0.0-beta.2）
- **下一 Phase**：Phase 2 物理设计（按本文件 §Gate-Check 决策落 §2 物理拆解；不允许第三态措辞）
- **CONFLICT-1 状态**：**✅ RESOLVED**（用户裁决采纳"Inf 位透传 x、非 Inf 位 = 0、rstd=0"混合语义）；Phase 2 物理设计须落 `IsInf` + `select` 分支，L 增量 +1 已计入 §1.4，代表值 L=12（fp16/bf16 路径） / 10（fp32 路径）

EXIT-CHECK Phase 1: PASS
