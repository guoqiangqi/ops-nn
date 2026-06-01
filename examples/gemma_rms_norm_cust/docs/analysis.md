# analysis — gemma_rms_norm_cust

> Phase 1 同步产物，按 §1.0 硬约束实测 reference 行为，避免 "凭文档不实测"。
>
> reference baseline：`y_i = (1 / sqrt(mean(x²) + eps)) × x_i × (1 + gamma_i)`，参照 torch.nn.functional.rms_norm 改写为 Gemma 风格。所有边界值在 numpy 上跑过（CPU fp32 累加器；与 NPU fp32 kernel 同语义）。

---

## §边界表（实测数值）

实测脚本伪码：

```python
def gemma_rms_norm_ref(x, gamma, eps=1e-6):
    x_f = x.astype(np.float32)
    g_f = gamma.astype(np.float32)
    axes = tuple(range(x_f.ndim - gamma.ndim, x_f.ndim))
    mean_sq = np.mean(x_f * x_f, axis=axes, keepdims=True)
    rstd    = 1.0 / np.sqrt(mean_sq + eps)         # fp32
    y       = x_f * rstd * (1.0 + g_f)
    rstd_sq = np.squeeze(rstd, axis=axes)
    return y.astype(x.dtype), rstd_sq.astype(np.float32)
```

| # | case | x | gamma | eps | y（reference） | rstd | 备注 / 决策影响 |
|---|------|---|-------|-----|----------------|------|-----------------|
| 1 | 正常 fp32 | `[[1.764, 0.400, 0.979, 2.241]]` (2,4) seed=0 | `[1.494, ...]` (4,) | 1e-6 | `[1.040, 0.371, 0.736, 3.616]` | `[0.658, 0.863]` | baseline 通过 |
| 2 | **NaN 传播** | `[[1, NaN, 3, 4]]` | `[1,1,1,1]` | 1e-6 | `[NaN, NaN, NaN, NaN]` | `[NaN]` | NaN 进 reduce → mean_sq=NaN → rstd=NaN → y 全 NaN（同 R 群） |
| 3 | **Inf 输入（CONFLICT-1 ✅ RESOLVED）** | `[[Inf, 1, 2, 3]]` | `[1,1,1,1]` | 1e-6 | `[Inf, 0, 0, 0]` | `[0]` | **per user CONFLICT-1 resolution**：Inf 位 y=Inf（透传 x[i]，覆盖 reference 的 NaN）；同 R 群非 Inf 位 y=0；rstd=0（fp32）。物理实现：reduce 主流程产 reference 结果 `[NaN, 0, 0, 0]`，再用 `inf_mask = IsInf(x)` + `y = select(inf_mask, x, y_pre)` 把 Inf 位还原为 x。aclnn 文档措辞「y=Inf」按此口径生效（仅覆盖 Inf 位） |
| 4 | 全零 x | `[[0,0,0,0], [0,0,0,0]]` | `[0.5, 0.5, 0.5, 0.5]` | 1e-6 | `[[0,0,0,0], [0,0,0,0]]` | `[999.99994, 999.99994]` | rstd = 1/sqrt(eps) ≈ 1000；y = 0×rstd×1.5 = 0；**eps 防 0 起效** |
| 5 | gamma 含 -1（gamma+1=0） | `[[1,2,3,4]]` | `[-1, 0, 0.5, 1.0]` | 1e-6 | `[0, 0.730, 1.643, 2.921]` | `[0.365]` | gamma_eff = [0, 1, 1.5, 2]；y[0] 被 (1+gamma)=0 抹平 |
| 6 | 1 元素 R | `[[1, 2]]` | `[2]` | 1e-6 | `[1.897, 3.795]` | `[0.632]` | gamma rank=1 退化；mean(x²) over axis=1 仍正常；rstd shape=(1,) |
| 7 | 极小值 x，eps 主导 | `[[1e-20, 1e-20, 1e-20, 1e-20]]` | `[0,0,0,0]` | 1e-6 | `[1e-17, 1e-17, 1e-17, 1e-17]` | `[999.99994]` | mean(x²) ≈ 0 → 实际 = 1e-40 < eps → rstd≈1/sqrt(eps)；y=x×rstd≈x×1000；**ULP 安全** |
| 8 | fp16 上溢预防（实际 fp32 模拟） | `[[200,200,200,200]]` | `[0,0,0,0]` | 1e-6 | `[1, 1, 1, 1]` | `[0.005]` | mean(40000)=40000, sqrt=200, rstd=1/200=0.005；y=200×0.005×1=1；fp16 算 200×200=40000 在 fp32 内核安全（fp16 max=65504 不溢） |
| 9 | rank-1 x（n=0 → rstd 标量） | `[1, 2, 3, 4]` shape (4,) | `[0,0,0,0]` shape (4,) | 1e-6 | `[0.365, 0.730, 1.095, 1.461]` | `0.365` (scalar shape=()) | Pattern AR 退化为 A=1, R=4；usedCoreNum=1；rstd shape=()  |

### 关键观察（用于 Phase 2 路径决策）

1. **NaN 行为**：reduce 路径无须特殊处理；fp32 算术天然传播 NaN。`MergeTmpBuf` 走 `Reg::Add` 会把 NaN 与任何值合并为 NaN，再 `Reduce::ReduceSum` 把整 R 段折叠成 NaN，最终 `× invRTotal = NaN`、`sqrt(NaN + eps) = NaN`、`1/NaN = NaN`。后续 broadcast `x × rstd × gamma_eff`：含 NaN 输入位为 NaN，NaN R 群 rstd 是 NaN 让整群 y = NaN。
2. **Inf 行为（CONFLICT-1 ✅ RESOLVED）**：reduce 主路径仍按 IEEE 754 数学走 `Inf² → mean=Inf → sqrt=Inf → 1/Inf=0 → broadcast 得 [NaN, 0, 0, ...]`，rstd=0。**最终输出语义采纳"混合语义"**：Inf 位 y=x 透传（即 Inf），同 R 群非 Inf 位 y=0，rstd=0。物理实现：reduce 主流程不动；broadcast 阶段在产出 y_pre 后追加 `inf_mask = IsInf(x_cast)` + `y = select(inf_mask, x_cast, y_pre)`。L 增量 +1（mask buf）已计入 §1.4。
3. **空 R / 全零**：eps 保证 sqrt 不为 0；reduce 路径输出有限 fp32 值，可安全 Cast 回 b16。
4. **fp16 上溢风险**：本算子 reduce 在 fp32 内核累加，b16 输入算 `x² = 200×200 = 40000`，**仍在 fp32 范围内**（fp32 max ≈ 3.4e38）；最终 y = x×rstd×(1+gamma) 由于 rstd × x 之积理论受 sqrt(mean(x²)) 控制，**在 fp16 输出范围内**（max ≈ 65504）。极端情况：若 |1+gamma| 极大（例如 gamma=10000），y 可能超 fp16；按 aclnn 文档不限制 gamma 范围 → 走 ASSUMPTION：**业务侧保证 |1+gamma| 不致 y 超 fp16**。
5. **退化路径**：n=0（x.rank==gamma.rank）合法；A=1 → 多核只能用 1 个 core。Phase 2 host Tiling 必须支持 usedCoreNum=1 路径。

---

## §reference 对齐表（CONFLICT / DEVIATION 总览）

| ID | 字段 | 用户/aclnn 立场 | reference 实测 | 处置 | 状态 |
|----|------|----------------|----------------|------|------|
| **CONFLICT-1** | Inf 语义 | aclnn 文档：「输入 Inf → 输出 Inf」 | reference：`[NaN, 0, 0, ...]`（Inf 位置 NaN，同 R 群非 Inf 位置 0），rstd=0 | 用户裁决采纳"混合语义"：Inf 位 y=x（透传，与 aclnn 措辞对齐）、同 R 群非 Inf 位 y=0（与 reference 数学一致）、rstd=0；物理实现 `IsInf`+`select` 分支，L+=1 | ✅ **RESOLVED** |
| **DEVIATION-1** | 平台支持 | aclnn：Ascend 950PR/DT ✗ | 用户要求：Ascend950PR cust 算子 | cust 算子允许扩展 | ✅ accepted |

---

## §ASSUMPTION 表

| ID | 字段 | 默认值 | 理由 |
|----|------|--------|------|
| ASSUMPTION-1 | rstd 在含 NaN 输入下的值 | NaN（数学传播） | aclnn 未明确，按 IEEE 754 |
| ASSUMPTION-2 | gamma 含 NaN | y 含 NaN（broadcast 阶段引入），rstd 不变 | gamma 不入 reduce 路径 |
| ASSUMPTION-3 | epsilon = 0 + mean(x²)=0 | rstd = Inf | 保留 IEEE 754 行为，host 不拦截 |
| ASSUMPTION-4 | gamma 空 tensor | host 报 PARAM_INVALID | aclnn 约定 gamma.rank ≥ 1 |
| ASSUMPTION-5 | gamma_shape ≠ x_shape[n:] | host 报 PARAM_INVALID | aclnn 约定 |
| ASSUMPTION-6 | y 在 |1+gamma| 极大时超 fp16 | 业务侧保证；NPU 侧不主动 saturate | aclnn 不规定 |

---

## §下一阶段输入清单（→ Phase 2）

Phase 2 物理设计需要本文档的：

1. **Pattern = AR**（axisNum=2, isTailR=true）
2. **N_pre_paths=2, N_post_paths=2, L=12** （fp16/bf16 路径含 Cast +2 + Inf mask +1；fp32 路径 L=10，含 Inf mask +1）
3. **needs_bisection=true** → 走 bisection + cache tree 路径（references/02 §1-§6）
4. **Cast 模式 = 双 temp 并发**（N_IN=2，b16 路径必走，fp32 跳过）
5. **OpDef DynamicShape=true, DynamicRank=true**
6. **CONFLICT-1 ✅ RESOLVED**：Inf 位 y=x 透传（覆盖 reference 的 NaN）、同 R 群非 Inf 位 y=0、rstd=0；物理实现 `IsInf` + `select`，L +=1 已计入

EXIT-CHECK Phase 1 docs/analysis.md: PASS
