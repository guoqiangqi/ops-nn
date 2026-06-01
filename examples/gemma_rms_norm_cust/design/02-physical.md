# 02 — Physical（gemma_rms_norm_cust，broadcast+reduce 复合）

> Phase 2 产物。目标平台：Ascend950PR / arch35 / regbase。
> 输入：`design/01-semantics.md`（L=12 fp16/bf16，L=10 fp32；Pattern=AR；needs_bisection=true；reducer=mean；CONFLICT-1 RESOLVED）。
> 本文档覆盖：P 数值化 / 计算流伪码 / 融合点清单 / VF 函数清单（动态枚举）/ cacheBuf bisection 设计 / TBuf vs TQue 选型表 / Pattern=AR + isTailR=true 物理含义 / Cast 双 temp 并发硬约束证据 / Inf select 位置 / golden vs opt 双版本 / TilingKey 维度（暂列）。

---

## §0 前置阅读确认

**已读**：

- `references/02-physical-design.md §2`（API 融合配对表）+ `§4.2 / §4.4`（扫描清单 + 再扫一轮）—— broadcast 类融合扫描方法论
- `references/02-physical-design.md §1-§6`（needs_bisection=true 路径：bisection + cache tree + ClearPad + ClearChunkExt + MergeTmpBuf）
- `references/02-physical-design.md §11`（needs_bisection=false 简化路径，本算子不走，仅用于对比确认 §1.2 走 bisection 正确）
- `references/05-kernel-implementation.md §6/§7/§8`（ClearPadVf / ClearChunkExtensionVf / UpdateCacheVf / RegBase VF 调用约定 / VF 白名单 Reg::Add/Sub/Mul/Div/Sqrt/Exp/Ln/Abs/Relu/Max/Min/Sel/Cmp\*）
- `references/05-kernel-implementation.md §13`（needs_bisection=false 简化路径 kernel，对比确认）
- `references/05-kernel-implementation.md §14`（Buffer 轮转调度三步法：SSA + 活节点图识别融合候选）

---

## §1 物理存活节点 P 数值化

### §1.1 P 计算（基于 §1.4 L=12 / L_fp32=10 + 复合算子额外槽位）

L 已含 Cast +2（双 temp 并发）+ Inf mask +1。物理 P 在 L 基础上**不再额外加槽**——融合扫描已确认所有可省 buffer 都在 P 内消化，VF 链式融合可消除部分中间值。

**P 最终取值**：

| dtype 路径 | L（来自 01-semantics §1.4） | 融合可省 | P 最终 |
|---|---|---|---|
| fp16 / bf16（带 Cast +2 + Inf mask +1） | 12 | -1（n8 `x_cast × rstd × gamma_eff` 链式 VF 内部消掉 `tmp = x_cast × rstd` 中间值；落 reg 不入 UB） | **11** |
| fp32 直通（含 Inf mask +1，无 Cast） | 10 | -1（同上） | **9** |

> **取代表值 P = 11**（fp16/bf16 路径，与 §1.4 L_with_cast = 12 比对：P=11 < L=12 合法，差额 1 由 n8 的 RegBase 链式 VF `MulMulSelVF<float>`（详见 §3）内部寄存器消掉 `tmp` 中间值；该中间值无下游消费，未 StoreAlign 落 UB。

### §1.2 P=11 同时驻留 UB 的物理 buf 列表（峰值瞬间）

峰值出现在 §2 计算流伪码 step 9.5 / step ⑲～㉑b 之间（broadcast 阶段进入 n8 计算且 inf_mask 已建）。

| # | buf 名 | dtype | 形状 | 用途 | TBuf or TQue | 是否含 Cast 路径 |
|---|---|---|---|---|---|---|
| 1 | `x_cast_fp32` | fp32 | F（独立 TBuf） | 分叉源 x 升 fp32 后驻留至 n8（双 temp 并发，路径 A） | TQue (DB) | 是 |
| 2 | `gamma_cast_fp32` | fp32 | B_pre（独立 TBuf） | 分叉源 gamma 升 fp32（双 temp 并发，路径 A） | TQue (DB) | 是 |
| 3 | `gamma_eff_fp32` | fp32 | B_pre | `gamma + 1.0` 结果（与 #2 不可 in-place 时另槽；与 §1.4 step 9 一致复用 gamma_cast 槽 ⇒ **逻辑上同 #2 同槽**，物理 P 不重复计） | 与 #2 共槽 | 是 |
| 4 | `tmpBuf[0]` | fp32 | F\_chunk（一个 R 块） | Phase A 主块 square 输出 / MergeTmpBuf 输出 / Reduce 输入 | TBuf | 否 |
| 5 | `tmpBuf[1]` | fp32 | F\_chunk | Phase A 尾块 square 输出 / Reduce 后 aTotal lane | TBuf | 否 |
| 6 | `cacheBuf` | fp32 | `cacheCount × levelStride` | bisection cache tree，跨 R 循环存活 | TBuf（不参与流水搬运） | 否 |
| 7 | `rstd_fp32` | fp32 | A（B_post 维度 = 1） | reduce 输出 → post-elewise(ε/sqrt/div) 后存活至 broadcast n8 | TBuf | 否 |
| 8 | `inf_mask` | uint8 / bit | F\_chunk（与 x_chunk 同元素数） | CONFLICT-1：IsInf(x_cast) 结果，仅在 n8 输出 y 前用一次 | TBuf | 否 |
| 9 | `outBuf_y` | OutT (= InputT) | F\_chunk | y 输出 TQue（n8 select 完成后 Cast in-place） | TQue (DB) | 是（CAST_RINT 出口） |
| 10 | `outBuf_rstd` | fp32 | A_chunk | rstd 输出 TQue（fp32 直通，无 Cast） | TQue (DB) | 否 |
| 11 | `inBuf_raw` | InputT (b16/fp32) | F\_chunk | CopyIn raw（CopyIn → Cast 间临时槽，Cast 后释放）；与 #1/#2 错峰共槽 | TQue (DB) | 是 |

合计槽位 = 11（#3 与 #2 同槽，不重复计）。

> **fp32 直通时**：#1/#2 简化为直接复用 inBuf；#3 仍存在（gamma+1 需独立 buf 或 in-place 复用 gamma），#11 inBuf_raw 与 #1/#2 合并为 1 槽 ⇒ P = 9。

### §1.3 P ≥ L 检验

- fp16/bf16 路径：**P=11 < L=12 但合法**——n8 链式 VF 内部消掉 `tmp = x_cast × rstd` 中间值（无下游消费，未 StoreAlign 落 UB）。详见 §3 `MulMulSelVF` 扫描证据。
- fp32 路径：**P=9 < L=10 同理**。
- **P 显著浪费检验**：P=11 vs L=12 差 1（合法消除），无浪费；P > L 显著（如 P=15）情景不存在 ⇒ 无需回 Phase 1 重排。

---

## §2 计算流伪码（host 视角的 DAG 调度顺序，含 cacheBuf bisection 累加）

### §2.1 步骤序列（每步可被翻译为 1~3 行 C++ kernel 代码）

完整步骤编号 S0~S23（含 Phase A 主-尾配对、Phase B 单块、post-elewise、broadcast、Inf select）：

```
# === Phase 0: host 预算（不占 UB）===
S0:  R_total = prod(x.shape[n:])                    # 标量
     invRTotal = 1.0f / R_total                     # 入 TilingData fp32
     bisectionPos, bisectionTail = ComputeBisection(R_total, chunkR)
                                                    # 入 alive: {} | 离 alive: {} | P=0

# === 主 A_chunk 循环外初始化 ===
S1:  ClearCacheTreeVf<float>(cacheBuf, cacheCount × levelStride, 0.0f)
                                                    # 入 alive: {cacheBuf} | P=1
                                                    # 融合候选 [c]：常量 0 = identity；RegBase 寄存器构造

S2:  CopyIn gamma → ub_gamma_raw[InputT]            # NDDMA / DataCopyPad，一次性整图驻留
                                                    # 入 alive: +ub_gamma_raw | P=2

S3:  Cast b16 → fp32 → gamma_cast_fp32[fp32]        # CastTrait CAST_NONE（升精度无 RINT）
                                                    # fp32 直通时跳过
                                                    # 入 alive: +gamma_cast_fp32, -ub_gamma_raw | P=2
                                                    # 融合候选 [f]：一元 Cast 非 in-place（trap-022 禁 in-place）

S4:  gamma_eff = gamma_cast_fp32 + 1.0f             # Reg::Add(src0, 1.0f) - VF: AddsVF<float>
                                                    # in-place 安全（fp32 同字节，trap-022 例外）
                                                    # 入 alive: +gamma_eff (复用 gamma_cast 槽) | P=2

# === Phase A 主-尾配对（bisection 累加，防 fp32 截断）===
for i in [0, bisectionTail):

  S5:  CopyIn x[rIdx=i] → inBuf_raw_main[InputT]    # NDDMA, x stride 全维有效
                                                    # 入 alive: +inBuf_raw | P=3
       Cast b16→fp32 → x_cast_fp32[0]               # 主块 fp32 临时
                                                    # 入 alive: +x_cast_fp32[0], -inBuf_raw | P=3
                                                    # 双 temp 并发模式：主块独立槽

  S6:  CopyIn x[rIdx=i+bisectionPos] → inBuf_raw_tail
                                                    # 入 alive: +inBuf_raw | P=4
       Cast b16→fp32 → x_cast_fp32[1]               # 尾块 fp32 临时（双 temp 并发证据：S5+S6 并发驻留）
                                                    # 入 alive: +x_cast_fp32[1], -inBuf_raw | P=4

  S7:  PreElewiseVf<InputT, float>(x_cast_fp32[0], tmpBuf[0])
                                                    # square = x_cast × x_cast
                                                    # VF: SquareVF<float> = Reg::Mul(src, src)
                                                    # 融合候选 [b] RegBase 链式（与下一步 MergeTmpBuf 串接）
                                                    # 入 alive: +tmpBuf[0] | P=5

  S8:  PreElewiseVf<InputT, float>(x_cast_fp32[1], tmpBuf[1])
                                                    # 尾块 square
                                                    # 入 alive: +tmpBuf[1] | P=6 ← 峰值候选

  S9:  MergeTmpBufVf<mean, float>(tmpBuf[0], tmpBuf[1], tmpBuf[0])
                                                    # tmpBuf[0] += tmpBuf[1]（Reg::Add）
                                                    # validR = max(rLen_main, rLen_tail)（trap-006）
                                                    # 离 alive: -tmpBuf[1], -x_cast_fp32[0], -x_cast_fp32[1] | P=5
                                                    # 注：x_cast 在 Phase A 内是短暂值，n8 时重新 CopyIn

  S10: (isTailR=true) ClearPadVf<mean, InputT, float>(tmpBuf[0], padTail)
                                                    # fill = Reducer::identity = 0.0f
                                                    # 调用顺序：MergeTmpBuf 之后、Reduce 之前
                                                    # in-place 安全

  S11: AscendC::ReduceSum<Pattern::Reduce::AR>(tmpBuf[1], tmpBuf[0], srcShape_align)
                                                    # Reduce 输出前 aTotal lane
                                                    # srcShape[1] 必须 align 后值（CeilAlign LastR）
                                                    # 入 alive: +tmpBuf[1] | P=6

  S12: UpdateCacheVf<float>(cacheBuf, tmpBuf[1], cacheID = GetCacheID(i))
                                                    # 累加到 cacheBuf 对应层（cache tree 吸收）
                                                    # 离 alive: -tmpBuf[0], -tmpBuf[1] | P=4

# === Phase B 单块（剩余非配对 R chunk）===
for i in [bisectionTail, bisectionPos):

  S13: CopyIn x[rIdx=i] → Cast → x_cast_fp32[0] → square → tmpBuf[0]
                                                    # 复用 S5+S7 路径，单块无尾配对
  S14: ClearPadVf → Reduce<AR> → tmpBuf[1] 前 aTotal
  S15: UpdateCacheVf → cacheBuf

# === Phase B 结束后：取 cache 最终结果（在 A_only shape 上）===
S16: reduce_result_fp32 = cacheBuf[(cacheCount-1) × levelStride]
                                                    # 视为 A_only shape 上的 fp32 向量
                                                    # 入 alive: +reduce_result | P=4

# === Post-elewise 子图：reduce_result → rstd ===
S17: post_op: mean_sq = reduce_result × invRTotal   # PostElewiseVf<float,float>(_, invRTotal)
                                                    # VF: MulsVF<float> = Reg::Mul(src, scalar)
                                                    # in-place 安全
                                                    # 融合候选 [c]：标量常量 invRTotal

S18: ms_plus_eps = mean_sq + epsilon                # Reg::Add(_, scalar)
                                                    # VF: AddsVF<float>，in-place
                                                    # 融合候选 [b] 链式：S17→S18→S19→S20 RegBase 4 步链
                                                    # 累计链长 ≤ 7，无 Cast，合法续链

S19: rms = sqrt(ms_plus_eps)                        # Reg::Sqrt
                                                    # 融合候选 [f] 一元 in-place

S20: rstd_fp32 = 1.0f / rms                         # Reg::Div(1.0f, rms) 或 Reg::Reciprocal
                                                    # 入 alive: +rstd_fp32 (复用 reduce_result 槽) | P=4
                                                    # 注：S17~S20 链式 VF 融合 ⇒ RsqrtMulInvVF<float>
                                                    #     单 VF 输入 reduce_result + 标量 (invRTotal, epsilon, 1.0f)
                                                    #     单 VF 输出 rstd_fp32

S21: CopyOut rstd_fp32 → rstd_out[FLOAT32, A]       # DataCopyPad，rstd 不需 Cast
                                                    # 注：rstd_fp32 不释放，n8 还要用作 broadcast 因子

# === Broadcast 阶段（n8）：y = select(IsInf(x), x, x × rstd × gamma_eff) ===
# 进入 R 群迭代（在同一 A_chunk 内分多次 broadcast 处理 R chunk）

for each R 群迭代 in A_chunk:

  S22: CopyIn x[chunk] → inBuf_raw → Cast b16→fp32 → x_cast_fp32 (broadcast 路径)
                                                    # 入 alive: +x_cast_fp32 | P=10 (含 gamma_eff, rstd_fp32, cacheBuf, etc.)

  S23: # NDDMA 随路 broadcast 入参：x stride 全维有效, rstd_fp32 在 R 群 stride=0,
       #                            gamma_eff 在 A_pre 群 stride=0（详见 §1.3.2 stride 表）
       #
       # n8 主体（融合到单个 VF）：
       # MulMulSelVF<float>(x_cast_fp32, rstd_fp32, gamma_eff, inf_mask, outBuf_y_fp32)
       #   等价计算：
       #     tmp_reg = x_cast_fp32 × rstd_fp32          (Reg::Mul, 落寄存器，不写 UB)
       #     y_pre_reg = tmp_reg × gamma_eff             (Reg::Mul, 落寄存器)
       #     y_fp32 = Reg::Sel(inf_mask, x_cast_fp32, y_pre_reg)   (Reg::Sel)
       #
       # 但 inf_mask 在 VF 入参，需先建：

  S23a: inf_mask = IsInf(x_cast_fp32)               # Reg::CmpEq(|x_cast|, +Inf) 或 IsInf intrinsic
                                                    # VF: IsInfVF<float>
                                                    # 入 alive: +inf_mask | P=11 ← 峰值！
                                                    # 融合候选 [b] RegBase Cmp，可与下一步 Sel 续链

  S23b: outBuf_y_fp32 = MulMulSelVF<float>(x_cast_fp32, rstd_fp32, gamma_eff, inf_mask)
                                                    # 4-arg VF，等价：
                                                    #   tmp = x × rstd       (reg)
                                                    #   y_pre = tmp × gamma  (reg)
                                                    #   y = Sel(mask, x, y_pre)
                                                    # tmp 不落 UB（P 节约 -1 来源）
                                                    # 离 alive: -inf_mask, -x_cast_fp32 (本群结束)
                                                    # 入 alive: +outBuf_y_fp32 (out TQue) | P=10

  S23c: Cast fp32 → OutT in-place (CAST_RINT, bf16 强制) → outBuf_y[OutT]
                                                    # bf16 强制 RINT 模式；fp16 同；fp32 跳过
                                                    # in-place 安全（降精度字节单调缩小）

  S24: CopyOut outBuf_y → y_out[OutT, F]            # DataCopyPad / NDDMA

# === A_chunk 循环结束 ===
```

### §2.2 关键步骤标注汇总

| 步骤 | 含义 | 关键约束 |
|---|---|---|
| S3 / S5-Cast / S6-Cast / S22-Cast | b16→fp32 升精度（路径 A） | **独立 TBuf 强制**（bf16 字节量不同，trap-022），双 temp 并发 |
| S23c | fp32→b16 降精度 | in-place 安全 |
| S10 | ClearPadVf | fill = `Reducer::identity = 0.0f`，**调用顺序**：MergeTmpBuf 之后、Reduce 之前（references/02 §5.4） |
| S11 | Reduce<AR> | srcShape[1] = align 后值，CeilAlign LastR（references/02 §4.5 trap-006） |
| S9 | Phase A 主-尾 MergeTmpBuf | validR = `max(rLen_main, rLen_tail)`（trap-006） |
| S12 / S15 | UpdateCacheVf | bisection cache tree 吸收，**防 fp32 截断**核心（mean reducer 必须） |
| S17~S20 | post-elewise 链式 | RegBase VF `RsqrtMulInvVF<float>` 链式融合（详见 §3） |
| S23a / S23b | Inf select | **CONFLICT-1 落地证据**：IsInf + Sel 必出现，所有 dtype 路径不可跳过 |

### §2.3 Cast 双 temp 并发硬约束落地证据

| 证据点 | 位置 | 说明 |
|---|---|---|
| 主块 + 尾块同时存活 | S5（主 cast）+ S6（尾 cast）在 S9 MergeTmpBuf 之前同时驻留 | 槽位 #1 `x_cast_fp32[0]` 与 #1' `x_cast_fp32[1]` 并发存在 |
| 独立 TBuf | S3 gamma_cast 与 S5/S6 x_cast 不共槽 | 槽位 #1 与 #2 物理分离（broadcast §1.1 N_IN=2 ⇒ P+2 已计入 L） |
| bf16 字节量不同强制 | b16 = 2 byte/elem，fp32 = 4 byte/elem | src/dst 同 UB 区间不可覆写（trap-022），强制独立 buf |
| in-place 禁 | S3 / S5 / S6 / S22 全部走独立 dst | 物理 P 不可优化为单 temp 复用 |

---

## §3 VF 函数清单（动态枚举产出）

> **扫描依据**：本节由 prompt §2 必做项第 1 步穷举式扫描产生，对算子计算图每个二元/一元操作逐节点应用 6 类融合候选 [a]-[f]。

### §3.1 VF 函数表

| VF 函数名 | 数学公式 | 输入/输出 buffer | 出现位置 | 融合候选类型 | 中间值消费数 |
|---|---|---|---|---|---|
| `SquareVF<float>` | `dst = src × src` | src = x_cast_fp32; dst = tmpBuf | S7, S8, S13 | [f] 一元（src 此后不再用，n8 时重新 CopyIn）+ [b] RegBase 续链候选 | 0（即被 reduce 消费） |
| `MergeTmpBufVf<mean, float>` | `dst = src0 + src1` (Reg::Add) | src0=tmpBuf[0], src1=tmpBuf[1]; dst=tmpBuf[0] | S9 | [a] dst≡src0（典型 MulAddDst 形态退化为 AddDst） | 0 |
| `ClearPadVf<mean, InputT, float>` | `dst[pad_range] = identity = 0.0f` | dst=tmpBuf | S10, S14 | [c] 常量构造 + [f] in-place | — |
| `ClearChunkExtensionVf<mean, float>` | `dst[chunk_extension] = identity = 0.0f` | dst=tmpBuf | （内置于 S11 前） | [c] 常量构造 | — |
| `UpdateCacheVf<float>` | `cacheBuf[cache_id] += src` (Reg::Add) | src=Reduce 输出; dst=cacheBuf 对应层 | S12, S15 | [a] MulAddDst 形态（dst ≡ cacheBuf，src0≡cacheBuf，src1=src，融合系数=1） | 0 |
| `ClearCacheTreeVf<float>` | `cacheBuf[:] = 0.0f` | dst=cacheBuf | S1 | [c] 常量构造 | — |
| `AddsVF<float>` | `dst = src + scalar` (Reg::Add) | src=gamma_cast_fp32; dst=gamma_eff (in-place) | S4（gamma+1.0）, S18（mean_sq+epsilon） | [c] 标量常量 + [f] in-place | S4: 0；S18: 链入 S19（RegBase 续链） |
| `MulsVF<float>` | `dst = src × scalar` (Reg::Mul) | src=reduce_result; dst=mean_sq (in-place) | S17（mean × invRTotal） | [c] 标量常量 + [b] 链入 S18 | 链入下游 |
| **`RsqrtMulInvVF<float>`** | `dst = 1.0f / sqrt(src × inv + eps)` | src=reduce_result, scalar=(invRTotal, eps, 1.0f); dst=rstd_fp32 | **S17→S18→S19→S20 链式融合** | [b] RegBase 链式（4 步：Muls→Adds→Sqrt→Div），累计链长 4 < 7，无 Cast | 中间值 mean_sq/ms_plus_eps/rms 全在寄存器消化，未落 UB |
| `IsInfVF<float>` | `mask = (src == +Inf) ∥ (src == -Inf)` (Reg::CmpEq) | src=x_cast_fp32; dst=inf_mask | S23a | [b] RegBase Cmp，可与 S23b Sel 续链 | 链入 S23b |
| **`MulMulSelVF<float>`** | `dst = Sel(mask, src0, src1 × src2 × src3)` (4-arg) | src0=x_cast_fp32, src1=x_cast_fp32, src2=rstd_fp32, src3=gamma_eff, mask=inf_mask; dst=outBuf_y_fp32 | **S23b 主融合点** | [b] RegBase 链式（Mul→Mul→Sel 3 步） + [d] rstd 寄存器 replicate（B_post → F 通过 NDDMA 已对齐，UB 内寄存器广播） | 中间值 `tmp = x × rstd` / `y_pre = tmp × gamma` 全在寄存器消化，未落 UB ⇒ **P 节约 -1 的来源** |
| `PreElewiseVf<InputT, float>` | 通用 pre-elewise 包装器（本算子退化为 SquareVF） | — | S7/S8/S13 | 等价 SquareVF | — |
| `PostElewiseVf<float, OutT>` | 通用 post-elewise 包装器（本算子链式 = RsqrtMulInvVF） | — | S17~S20 | 等价 RsqrtMulInvVF | — |

### §3.2 扫描覆盖证据

- **算子计算图共 13 个二元/一元操作**（依 §1.3.1 DAG）：
  1. n1 `square = x × x`（二元，src0=src1）
  2. n2 reduce sum（多元归约）
  3. n3 `× invRTotal`（二元，src1=scalar）
  4. n4 `+ epsilon`（二元，src1=scalar）
  5. n5 `sqrt`（一元）
  6. n6 `1 / _`（一元，等价 二元 div with src0=1.0）
  7. n7 `gamma + 1.0`（二元，src1=scalar）
  8. n8.1 `x × rstd`（二元，含 broadcast）
  9. n8.2 `_ × gamma_eff`（二元，含 broadcast）
  10. Cast b16→fp32（一元，3 处：x / gamma / x-broadcast 路径）
  11. Cast fp32→b16（一元，1 处：y out）
  12. CONFLICT-1.1 `IsInf(x)`（一元 Cmp）
  13. CONFLICT-1.2 `Sel(mask, x, y_pre)`（三元 select）

- **已穷举判定 13 次**，命中融合 **9 次**：
  - [a] MulAddDst：S9 MergeTmpBuf、S12 UpdateCache → **2 次**
  - [b] RegBase 链式：S17→S20（4 步 RsqrtMulInvVF）、S23a→S23b（IsInf→Sel 续链入 MulMulSelVF）、S23b 内部（Mul→Mul→Sel 3 步） → **3 次**
  - [c] 标量常量：S1 / S10 / S17 / S18 / S4 → **5 次（含重复，去重 5 次）**
  - [d] 寄存器 replicate：S23b rstd 沿 R 群广播（NDDMA stride=0 已对齐） → **1 次**
  - [e] NDDMA 随路 broadcast：S22 + S23 broadcast 路径，x/rstd/gamma_eff stride 已对齐 → **1 次**
  - [f] 一元 in-place：S4 (gamma+1)、S17 (mean×inv)、S18 (+eps)、S19 (sqrt)、S20 (1/_)、S23c (Cast 出) → **多次**

- **未命中独立融合的操作 + 理由**：
  - Cast b16→fp32（S3/S5/S6/S22）：一元，但 **必须独立 TBuf**（trap-022 字节量不同），不可 in-place，不可与下游 VF 融合（Cast 不参与 VF 融合，broadcast §1.1）
  - n2 reduce sum：硬件 AscendC::ReduceSum intrinsic，不是 RegBase VF，不可链式融合到 SquareVF 或 UpdateCacheVf

**reviewer BRC-20 检测自查**：扫描覆盖证据段 ✅；VF 清单含 11 个算子特定 VF + 2 个通用包装器，未用通用 3 名（MulAddVF/SqrtAddVF/SubMulVF）模板 ✅；计算图 13 个二元/一元操作 → VF 清单 11 行（核心算子特定 6 行，去重后 ≥ 2 行的硬约束远超） ✅。

### §3.3 golden vs opt 区分

| 步骤 | golden（朴素，逐步独立 buffer） | opt（融合版，VF 链式） |
|---|---|---|
| S7/S8/S13 square | `tmp = x; tmp = tmp × tmp`（独立 buf） | `SquareVF` 一行 VF |
| S9 MergeTmpBuf | 独立 Add：`tmpBuf[0] = tmpBuf[0] + tmpBuf[1]` | `MergeTmpBufVf` 一行（[a] MulAddDst 形态） |
| S12 UpdateCache | 独立 Add 到 cacheBuf | `UpdateCacheVf` 一行 |
| **S17~S20**（post-elewise） | 4 步独立 buf：`mean_sq = reduce × invR; ms_eps = mean_sq + eps; rms = sqrt(ms_eps); rstd = 1/rms`（3 个中间 UB buf） | **1 个 `RsqrtMulInvVF<float>` 链式 VF，中间值落寄存器** |
| **S23 broadcast n8** | 3 步独立 buf：`tmp = x × rstd; y_pre = tmp × gamma_eff; y = Sel(mask, x, y_pre)`（2 个中间 UB buf） | **1 个 `MulMulSelVF<float>` 4-arg 链式 VF，中间值落寄存器** ⇒ P 节约 -1 |
| S23a IsInf | 独立 Cmp 出 mask | `IsInfVF`，与 S23b Sel 续链（同 VF 内） |

**必须 standalone（不可融合）的步骤**：

- S3 / S5-Cast / S6-Cast / S22-Cast：Cast 不参与 VF 融合（broadcast §1.1 硬约束）
- S23c：Cast fp32→OutT 同上
- S11 / S14：AscendC::ReduceSum intrinsic 不是 RegBase VF
- S2 / S5 / S6 / S22 / S21 / S24：CopyIn / CopyOut DMA 不参与 VF 融合
- S10 / S14 ClearPadVf：在 Reduce 前的 pad 清零，单独 VF（identity = 0）

### §3.4 NDDMA broadcast 路径 / Brcb 选型说明

| 入参 | broadcast 路径 | 选型理由 |
|---|---|---|
| `x` | **NDDMA 随路全维 stride**（无 broadcast） | x 是 F shape 主输入，stride 全维有效，CopyIn 直接落 UB |
| `gamma_eff` | **NDDMA 随路前 n 维 stride=0**（沿 A_pre 群广播） | gamma_eff shape = B_pre（前 n 个 A 轴全为 1），NDDMA srcStride 前 n 维设 0；UB 内一次性驻留整个 gamma_eff（小 buf），broadcast 在 RegBase VF 阶段通过 **寄存器 replicate**（[d] 候选）展开 |
| `rstd_fp32` | **NDDMA 后 m 维 stride=0**（沿 R 群广播） + **寄存器 replicate**（B_post → F） | rstd_fp32 shape = A_only（后 m 个 R 轴退化为 1）；UB 内驻留 A_chunk 大小，n8 阶段需在 R 群上广播；选 **寄存器 replicate** 而非 `Brcb` 显式广播——因为 RegBase VF `MulMulSelVF` 输入支持 stride=0 自动 broadcast，省一次 Brcb VF |
| `y` | NDDMA 随路全维 stride（无 broadcast） | y 是 F shape 主输出，对称 x |
| `rstd_out` | NDDMA 随路前 n 维 stride，后 m 维不参与 | rstd shape = A_only，独立 GM 出参 |

**Brcb 不需要**：rstd 沿 R 群广播完全由 NDDMA srcStride=0 + RegBase 寄存器 replicate 完成，**无显式 Brcb VF**。

**Phase 5 v3 API 落地校正（与 ISSUE-3 同步）**：本节"NDDMA"指代码中的 `AscendC::MultiCopyParams<T, ND>` + `AscendC::NdDmaConfig` + `AscendC::NdDmaDci()` + `AscendC::DataCopy<T, ND, cfg>` 4 件套；**不存在** `AscendC::NdDma<T>` 类成员（SDK header / 官方文档 / 6 个已上库算子全部 0 个使用）。具体真实签名见 `05-hold-law.md §5.bis`。

---

## §4 reduce 物理设计（secondary，PR6 扩展必含）

### §4.1 cacheBuf 缓存树设计（needs_bisection=true，mean reducer 必须 bisection 累加防 fp32 截断）

**核心问题**：mean reducer 累加路径 `Σ x²` 在 R_total 很大时（如 R_total = 16384），如果走线性累加 `acc += x_i²`，fp32 累加器在末尾几次 add 时新增项相对 acc 量级很小，可能被截断（典型 fp32 精度上限 24 bit 尾数）。

**解决方案**：bisection 二分累加树（references/02 §1）。

#### §4.1.1 cacheBuf 结构

```
cacheBuf 布局（每层为一个 tmpBuf 大小的 fp32 buf）：

  Level 0 (叶子)：cacheBuf[0*levelStride : 1*levelStride]   ← Phase A/B 当前 R chunk reduce 结果
  Level 1        : cacheBuf[1*levelStride : 2*levelStride]   ← 2 个 Level 0 合并
  Level 2        : cacheBuf[2*levelStride : 3*levelStride]   ← 2 个 Level 1 合并
  ...
  Level (cacheCount-1) ：最终结果，所有 R chunk 合并完成

cacheCount = ceil(log2(R_total / chunkR)) + 1
levelStride = aTotal_align（前 aTotal lane 实际用）
```

**Phase A 主-尾配对（bisection 累加 Phase）**：

- 主 chunk index `i` 与尾 chunk index `i + bisectionPos` 配对
- `bisectionPos = R_total / 2 / chunkR`（中点位置）
- 主 chunk reduce 完得 reduce_main，尾 chunk reduce 完得 reduce_tail，**先 MergeTmpBuf 合并再 Reduce**（S9-S11）⇒ 同时 reduce 主+尾，减少 ULP 误差
- `bisectionTail = min(bisectionPos, R_total - bisectionPos)`

**Phase B 单块（剩余非配对）**：

- 当 R_total 不是 2 的整数次方时，bisectionTail < bisectionPos
- 剩余 chunk index `[bisectionTail, bisectionPos)` 走单块路径（S13-S15）
- 直接 reduce → UpdateCacheVf 到 cacheBuf

**cacheBuf 吸收路径（UpdateCacheVf 内部 cache tree 合并）**：

```
cache_id = GetCacheID(i)   // 根据 i 的二进制低位决定写哪一层
                           // 例 i=0→Level0; i=1→Level0+Merge to Level1; i=3→Level0→Merge L1→Merge L2
```

UpdateCacheVf 内部实现：

```cpp
// 伪码
cacheBuf[Level0] += src;     // Reg::Add（[a] MulAddDst 形态）
if (i % 2 == 1) {            // 凑齐两个 Level0
    cacheBuf[Level1] += cacheBuf[Level0];
    cacheBuf[Level0] = 0;    // 清零等待下一对
}
// 类推 Level1, Level2, ...
```

#### §4.1.2 为什么 mean 必须 bisection

- mean = sum / N，sum 走 bisection 累加保 fp32 精度
- 替代方案（线性累加）误差量级：`O(R_total × ε_fp32)`（~ 1e-3 for R_total=16384，远超 fp32 容差 1e-5）
- bisection 累加误差量级：`O(log2(R_total) × ε_fp32)`（~ 1.4e-7 for R_total=16384，满足容差）

**与 §1.2 needs_bisection=true 一致** ✅。

### §4.2 pre-elewise / post-elewise 切分

| 子图 | 节点 | 在 reduce 框架中的位置 | UB shape |
|---|---|---|---|
| **pre-elewise** | n1: `square = x × x` | reduce 输入端，PreElewiseVf 装饰器内 | F (per-chunk) |
| **reduce 主体** | n2: `Reducer::Reduce<mean>(_)` | reduce 内核（AscendC::ReduceSum + post_op mean） | F → A |
| **reduce 内置 post_op** | n3: `× invRTotal` | reduce 框架最后一步（mean 专属） | A |
| **post-elewise** | n4: `+ epsilon`, n5: `sqrt`, n6: `1 / _` | reduce 框架外，post 子图 | A |
| **post-elewise**（继续） | n6 出 → CopyOut rstd | A |
| **broadcast 阶段**（n8） | n7: `gamma + 1`, n8: `x × rstd × gamma_eff`, IsInf, Sel | broadcast 子图（reduce 外） | F |

**切分边界**：reduce 框架在 **n3 (post_op × invRTotal) 结束**；之后的 n4/n5/n6（+epsilon/sqrt/1/_）属于 **post-elewise**，由 PostElewiseVf 链式 VF（`RsqrtMulInvVF`）实现。
n7/n8（broadcast 阶段）属于 **broadcast 子图**，不在 reduce 框架内，独立 R 群迭代循环。

### §4.3 needs_bisection=true 双路径中选哪条 + 理由

reduce 框架 needs_bisection=true 有两条物理路径：

| 路径 | 何时选 | 本算子选？ |
|---|---|---|
| **bisection + cache tree**（Phase A 主-尾配对 + Phase B 单块） | sum/mean，**强精度路径**，防 fp32 截断 | ✅ **选** |
| 线性累加（每个 R chunk 直接 Add 到单 cacheBuf） | 不存在（needs_bisection=true 不可走线性） | ❌ |

**理由**：

1. reducer = mean，§1.2 已声明 needs_bisection=true，**唯一合法路径** = bisection + cache tree
2. fp16/bf16 输入升 fp32 累加，R_total 可达 16384+（aclnn 未限制上界），线性累加 ULP 漂移会超容差
3. 与 reduce references/02 §1-§6 完全对齐（Phase A + Phase B + ClearPad + ClearChunkExt + MergeTmpBuf + UpdateCache + ClearCacheTree 全套）

**路径混用检测（RED-16 自查）**：✅ 全程走 bisection 路径，未混用 needs_bisection=false 的简化路径。

### §4.4 isTailR=true 含义（Pattern=AR，末轴是 R）

#### §4.4.1 Pattern=AR 几何含义

- **axisNum=2**：合并后 2 个轴（A0 + R0）
- **首轴=A0**：所有不归约维度合并（n 个原始 A 轴）
- **末轴=R0**：所有归约维度合并（m 个原始 R 轴）= R_total
- **isTailR = (axisNum % 2 == 0) = true**：偶数 axisNum 且末轴是 R，**reduce 输出在 UB 中的布局是 `[A_bundle, R_bundle]`**（A 在前，R 在后）

#### §4.4.2 Pattern::Reduce::AR 编译期分发

```cpp
constexpr bool kIsTailR = true;  // 编译期常量
using ReducePattern = Pattern::Reduce::AR;  // 末轴是 R，UB 布局 [A,R]

AscendC::ReduceSum<ReducePattern>(dstUB, srcUB, srcShape_align);
//                ^^^^^^^^^^^^^^                ^^^^^^^^^^^^^^^^
//                编译期分发        srcShape[1]  必须 align 后的值（CeilAlign LastR）
//                                              而不是 actual！（references/02 §4.5）
```

#### §4.4.3 DMA burst length 推导

reduce 阶段 DMA 搬运（CopyIn x → ub_x_raw → square → tmpBuf）：

- **末轴 = R**，所以 burst 沿 R 方向连续：每个 burst 内是连续 R 个元素
- `burstLen` 单位 = `min(R_chunk, alignR_max) × sizeof(InputT)`，按 32B 对齐
- `nBurst` = `A_chunk × m_outer_R_loops`（取决于 R chunk 切分粒度）
- isTailR=true 时，**末轴对齐到 32B 边界**最自然，DMA 单 burst 满载利用率高

broadcast 阶段（n8）DMA 搬运（CopyIn x → 再次升 fp32 → MulMulSelVF → CopyOut y）：

- 同 reduce 阶段路径（末轴 R 连续）
- rstd 沿 R 群 broadcast 时 NDDMA srcStride 后 m 维 = 0，自然 replicate

#### §4.4.4 isTailR=true 与 ClearPadVf 调用顺序约束

- **末轴是 R 时**，每个 R chunk 末尾可能有 pad（CeilAlign 后多出的 lane）
- **ClearPadVf 必须在 MergeTmpBuf 之后、Reduce 之前**（references/02 §5.4）
- 已在 S10 / S14 明确标注调用顺序 ✅

---

## §5 TBuf vs TQue 选型表（每个 buf 注明）

| # | buf 名 | 类型 | 选型理由 |
|---|---|---|---|
| 1 | `inBuf_raw` | **TQue with DB**（InputT） | CopyIn DMA 路径，与 Cast 流水并行需 DB |
| 2 | `x_cast_fp32`（主 / 尾，双路） | **TQue with DB**（fp32） | 与 CopyIn-next 流水并行，Cast → consume 间需 DB；双 temp 并发模式（§1.1） |
| 3 | `ub_gamma_raw` | TQue 单缓冲（无 DB） | gamma 一次 CopyIn 整图常驻，不需要流水 |
| 4 | `gamma_cast_fp32` | **TBuf**（与 gamma_eff 同槽） | 常驻型，不参与流水 |
| 5 | `gamma_eff` | **TBuf**（in-place 复用 gamma_cast 槽） | n8 之前驻 UB，常驻型 |
| 6 | `tmpBuf[0]` / `tmpBuf[1]` | **TBuf** | reduce 框架内部 buf，bisection 主-尾配对，不参与 GM 流水 |
| 7 | `cacheBuf` | **TBuf** | bisection cache tree，跨整个 A_chunk 循环存活，不参与 GM 流水 |
| 8 | `reduce_result_fp32` | **TBuf**（复用 tmpBuf 槽） | 临时槽，post-elewise 链入 |
| 9 | `rstd_fp32` | **TBuf** | n8 之前驻 UB，跨 R 群迭代存活；CopyOut 独立 TQue |
| 10 | `inf_mask` | **TBuf**（uint8 / bit） | 一次 IsInf + 一次 Sel 即释放，无流水需求 |
| 11 | `outBuf_y_fp32` → `outBuf_y[OutT]` | **TQue with DB**（OutT） | CopyOut DMA 路径，与 next R chunk 计算流水并行需 DB |
| 12 | `outBuf_rstd_fp32` | **TQue with DB**（fp32） | CopyOut DMA 路径，与下一 A_chunk 计算流水并行需 DB |

**选型原则**：
- 凡参与 GM ↔ UB DMA 搬运的 buf → **TQue with DB**（流水并行需求）
- 凡纯 UB 内中间计算 buf（reduce 框架内部、Inf mask、post-elewise 中间） → **TBuf**（无流水需求，省管理开销）
- gamma 类常驻型 → TBuf（一次 CopyIn 后整 A_chunk 循环不再变）

---

## §6 Pattern=AR + isTailR=true 物理含义（汇总）

| 物理含义 | 具体表现 |
|---|---|
| **UB 内存布局** | reduce 输入 / 输出在 UB 中是 `[A_bundle, R_bundle]`（A 在前，R 在后） |
| **首轴 = A**（外层循环维） | A_chunk 切分 → 多核切分基础（usedCoreNum = A_chunk_count） |
| **末轴 = R**（内层循环维） | R_chunk 切分 → bisection Phase A 主-尾配对、Phase B 单块的迭代维 |
| **DMA burst 方向** | 沿 R 连续（末轴），32B 对齐自然 |
| **srcShape align 字段** | `srcShape[1] = CeilAlign(R_chunk_actual, 32B / sizeof(fp32) = 8)` |
| **ClearPad 必要性** | isTailR=true ⇒ tail R chunk 必有 pad，ClearPadVf 强制 fill=0.0f |
| **ClearChunkExt 必要性** | A_chunk 内多个 R chunk 之间过渡，chunk_extension 区域需清零（identity） |
| **A 维多核切分** | 每个 AI Core 处理一个 A_chunk 子段，独立 cacheBuf；core 间无通信（reduce 在 A_chunk 内闭合） |

---

## §7 Inf select 步骤位置（CONFLICT-1 RESOLVED 落地证据）

| 步骤 | 操作 | 位置 | 备注 |
|---|---|---|---|
| **S23a** | `inf_mask = IsInf(x_cast_fp32)` | broadcast 阶段，n8 主体计算之前 | Reg::CmpEq(\|x_cast\|, +Inf) 或 IsInf intrinsic；产出 bit mask；P 在此达峰值 +1 |
| **S23b 内部** | `y_fp32 = Sel(inf_mask, x_cast, y_pre)` | n8 主体 MulMulSelVF 内部（与 Mul→Mul 链式融合） | RegBase Reg::Sel；3 步链 Mul→Mul→Sel 在单个 VF 内完成，中间值 tmp/y_pre 全寄存器消化 |

**所有 dtype 路径都走，不可跳过** ✅（fp16/bf16/fp32 全走 IsInf + Sel；fp32 路径仍需 mask 与 Sel，否则 reference 数学行为产生 NaN 与 0，违反 CONFLICT-1 决议）。

**与 §1.4 L 增量对齐**：
- L_with_cast = 9 + Cast +2 + Inf mask +1 = **12** ← 与 S23a 峰值 P=11（fp16/bf16）匹配
- L_fp32_direct = 9 + 0 + 1 = **10** ← 与 fp32 路径峰值 P=9 匹配

---

## §8 TilingKey 维度（✅ Phase 5 v4 已落定为 RANK × isTailR 双维度并集；详 design/04-tiling.md §X）

> Phase 5 v4 修订（2026/05/30）：实际落地 = RANK ∈ {4, 8} × isTailR ∈ {0, 1} = 4 binary slot；dtype 走 OpDef DataType list 自动派发；其他维度（isEmptyTensor / rTotalBucket / usedCoreClass）改走 TilingData 字段下发。下方"暂列预估"保留作为历史记录。

| 维度 | 取值 | 估算量 | 说明 |
|---|---|---|---|
| `isEmptyTensor` | {false, true} | 2 | empty tensor 短路（EMPTY_A / EMPTY_R） |
| `isTailR` | true（固定） | 1 | Pattern=AR 主路径，axisNum=2 % 2 == 0 ⇒ true；ARA 兜底走另一 key（暂不分） |
| `RANK` | {1, 2-3, 4-5, 6-8} | 4 | rank 1~8 量化为 4 档（按 A_rank + R_rank 分布） |
| `DTYPE_X` | {fp16, bf16, fp32} | 3 | 升精度路径 A 共 2 个（fp16/bf16），fp32 直通 1 个 |

**TilingKey 组合数（暂估）**：2 × 1 × 4 × 3 = **24 个 TilingKey**

详细 TilingKey 矩阵、每 key 的 chunkR / chunkA / cacheCount 等 host-side 计算由 Phase 4（详细 Tiling 设计）落定。

---

## §9 golden vs opt 双版本

### §9.1 golden（朴素 Python，逐步独立 buffer，精度参考）

```python
# golden_gemma_rms_norm_cust.py
# 来源：torch.nn.functional.rms_norm（Gemma 风格自实现），逐行翻译 + CONFLICT-1 决议
# 与 opt 独立实现，无 import/call 关系

import numpy as np

def golden_gemma_rms_norm_cust(x, gamma, epsilon, n):
    """
    x: shape (*A_pre, *R_axes), dtype fp16/bf16/fp32
    gamma: shape (*R_axes), dtype = x.dtype
    epsilon: float scalar
    n: int, gamma 维起始（x.rank - gamma.rank）
    return: y (same dtype/shape as x), rstd (fp32, shape = x.shape[:n])
    """
    # 全程 fp32 内核
    x_fp32 = x.astype(np.float32)
    gamma_fp32 = gamma.astype(np.float32)
    eps_fp32 = np.float32(epsilon)

    # Step 1: square (pre-elewise)
    sq = x_fp32 * x_fp32                               # shape F

    # Step 2: reduce mean over last m axes (gamma 维)
    reduce_axes = tuple(range(n, x_fp32.ndim))
    mean_sq = np.mean(sq, axis=reduce_axes)            # shape A_only

    # Step 3: post-elewise
    ms_plus_eps = mean_sq + eps_fp32                   # shape A_only
    rms = np.sqrt(ms_plus_eps)                         # shape A_only
    rstd = np.float32(1.0) / rms                       # shape A_only, fp32 output

    # Step 4: gamma_eff = gamma + 1
    gamma_eff = gamma_fp32 + np.float32(1.0)           # shape B_pre = x.shape[n:]

    # Step 5: broadcast n8 主体
    rstd_b = rstd.reshape(rstd.shape + (1,) * len(reduce_axes))  # 沿 R 群 broadcast
    gamma_eff_b = gamma_eff.reshape((1,) * n + gamma_eff.shape)  # 沿 A_pre broadcast
    tmp = x_fp32 * rstd_b                              # 独立中间 buf
    y_pre = tmp * gamma_eff_b                          # 独立中间 buf

    # Step 6: CONFLICT-1 决议 — Inf 位透传 x、非 Inf 位 = y_pre
    inf_mask = np.isinf(x_fp32)
    y_fp32 = np.where(inf_mask, x_fp32, y_pre)

    # Step 7: Cast 出（in-place 安全）
    y = y_fp32.astype(x.dtype)

    return y, rstd
```

**精度参考用**：用于 Phase 6/7c 与 opt kernel 结果对拍；fp16/bf16 路径用 `np.allclose(rtol=1e-3, atol=1e-3)`，fp32 路径 `rtol=1e-5, atol=1e-5`（与 §1.1 容差表对齐）。

### §9.2 opt（融合后 kernel 计算流）

opt 计算流 = 本文档 §2 计算流伪码（S0~S24）。

**关键融合 vs golden 差异**：

1. **S17~S20 链式融合为 `RsqrtMulInvVF<float>` 1 个 VF**：golden 需 3 个独立中间 buf（mean_sq / ms_plus_eps / rms），opt 中间值全部落寄存器消化
2. **S23a + S23b 融合为 `IsInfVF` + `MulMulSelVF<float>` 2 个 VF**：golden 需 2 个独立中间 buf（tmp / y_pre），opt 中间值落寄存器
3. **bisection 二分累加 vs golden 线性 mean**：fp32 ULP 漂移在容差范围内（fp sum/mean 路径用 `allclose`，整数路径用 `np.array_equal`——本算子无整数路径，仅 allclose）
4. **双 temp 并发 Cast** vs golden 一次性 astype：物理流水并行优化，数值无差异

**对拍口径**：fp sum/mean 路径 `np.allclose(y_opt, y_golden, rtol=容差表, atol=容差表)`，rstd 同。

---

## §10 EXIT-CHECK

- [x] §1 P 数值化：**P=11**（fp16/bf16 路径，含 Cast +2 + Inf mask +1，链式 VF 节省 -1）；fp32 路径 P=9
- [x] §2 计算流伪码完整：S0~S24，每步可被翻译为 1~3 行 C++ kernel 代码；步骤编号 + 进入/离开 UB buf + P 实时值齐全
- [x] §2.3 Cast 双 temp 并发硬约束落地证据：S5 + S6 主块 / 尾块同时存活；独立 TBuf；trap-022 字节量不同 → in-place 禁
- [x] §3 VF 函数清单（动态枚举）：13 操作穷举 9 命中融合；算子特定 VF 11 个（含 `RsqrtMulInvVF`/`MulMulSelVF`/`IsInfVF` 等非通用模板名）；扫描覆盖证据齐全（reviewer BRC-20）
- [x] §3.3 golden vs opt 区分：每步标注是否可融合 VF；必须 standalone 的步骤（Cast / Reduce intrinsic / DMA / ClearPad）已列出
- [x] §3.4 NDDMA broadcast 路径 + Brcb 选型说明：gamma_eff 沿 A_pre 群广播（NDDMA srcStride=0 + RegBase 寄存器 replicate）、rstd 沿 R 群广播（NDDMA srcStride=0 + 寄存器 replicate）；Brcb 不需要
- [x] §4 cacheBuf bisection 设计：cacheBuf 布局（Level 0 ~ cacheCount-1）、Phase A 主-尾配对、Phase B 单块、UpdateCache cache tree 吸收，全部已写
- [x] §4.2 pre-elewise / post-elewise 切分：pre=square（reduce 输入端）；post=（+eps / sqrt / 1/_）；broadcast 阶段（n7/n8）独立
- [x] §4.3 needs_bisection=true 双路径选 bisection + cache tree，无 RED-16 路径混用
- [x] §4.4 isTailR=true 物理含义：Pattern=AR，UB 布局 `[A,R]`，DMA burst 沿 R 连续，srcShape align 字段强制 CeilAlign LastR；ClearPad 调用顺序 MergeTmpBuf 后、Reduce 前
- [x] §5 每个 buf 的 TBuf vs TQue 选型表：12 个 buf 全列；DMA 路径 TQue with DB，纯 UB 中间 buf TBuf
- [x] §7 Inf select 步骤位置：S23a IsInf（Reg::CmpEq）+ S23b 内部 Reg::Sel（与 Mul→Mul 链式融合在 `MulMulSelVF`）；所有 dtype 路径都走
- [x] §8 TilingKey 维度暂列：{isEmptyTensor[2], isTailR[1 固定 true], RANK[1-8 量化 4 档], DTYPE_X[3]}，组合数 24
- [x] §9 golden vs opt 双版本独立实现：golden Python（torch 风格逐行翻译，无 call opt）；opt = 本文档 §2；对拍口径 fp allclose

EXIT-CHECK Phase 2: PASS
