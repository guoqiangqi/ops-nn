# 03 — Hardware Budget（gemma_rms_norm_cust，broadcast+reduce 复合）

> Phase 3 产物。目标平台：Ascend950PR / arch35 / regbase。
> 输入：`design/01-semantics.md`（L=12 fp16/bf16，L=10 fp32；Pattern=AR；needs_bisection=true；reducer=mean；CONFLICT-1 RESOLVED）+ `design/02-physical.md`（P=11 fp16/bf16；P=9 fp32；12 buf 选型表；MulMulSelVF / RsqrtMulInvVF / IsInfVF 链式融合）。
> 本文档覆盖：UB 总预算 / per_buf_elems 推导 / 每个 buf 字节预算表 / TBuf vs TQue 最终选型 / R_chunk + A_chunk 推导 / 空 Tensor 退化 / Inf mask buf 字节预算 / TilingKey 维度并集预算。

---

## §0 前置阅读确认

**已读**：

- `references/03-hardware-and-budget.md`（broadcast primary）—— §1 Ascend950PR 硬件参数表（UB=256 KB / 32B 对齐 / 56~64 core / NDDMA 随路 broadcast）/ §2 UB 总预算等式 / §2.5 VF MicroAPI 64-elem 安全对齐（trap-021）/ §3 TBuf vs TQue 决策（P≥4 坚决 TBuf；P≤3 优选 TQue DB）/ §4 标准三步预算公式 / §5 回退策略 / §7 常见错误速查
- `references/03-hardware-and-budget.md` reduce secondary 五分类预算（cacheBufUbSize 16 KB 两路通用 + `bytesPerRElem` 公式 + cacheBuf 硬约束 + DB 决策 + min-burst ≥ 2 KB）
- `references/02-physical-design.md` § cacheBuf bisection 设计 + cacheCount 公式（来源 reduce 类合约，已在 02-physical.md §4.1 引用）

**关键参数确认**（与 env_status.md / 02-physical.md 一致）：

| 参数 | 值 | 来源 |
|---|---|---|
| SoC / NpuArch | Ascend950PR / arch35 / regbase | env_status.md §4 |
| UB size | **256 KB = 262144 B** | broadcast §1 硬件表 |
| UB 地址对齐 | 32 B | broadcast §1 硬件表 |
| VF MicroAPI 安全对齐（trap-021） | 64 元素 × sizeof(fp32) = 256 B | broadcast §2.5 |
| cacheBufUbSize（reduce 两路通用） | **16 KB = 16384 B** | reduce addenda §1 |
| Vector 寄存器宽度（VECTOR_REG_WIDTH） | 256 B（fp32 64 lane / fp16 128 lane） | tiling-fields.md |
| 计算 dtype | **fp32（升精度后）** | 01-semantics §1.1 路径 A 强制 |
| sizeof(D_T) | 4 B（fp32） | — |
| P（峰值 UB 槽位） | **11**（fp16/bf16） / **9**（fp32） | 02-physical §1.1 |
| L（逻辑存活下界） | 12（fp16/bf16）/ 10（fp32） | 01-semantics §1.4 |
| N_pre_reuse | 1（square 复用槽，开 DB） | 02-physical §1.2 + 01-semantics §1.3.4 |
| N_pre_parallel | 1（x 分叉源独立槽） | 同上 |
| N_out | **2**（y + rstd） | 同上 |
| Cast 模式 | 双 temp 并发，N_IN=2 | 01-semantics §1.1 |
| R 群 broadcast 路径 | NDDMA stride=0 + 寄存器 replicate（无显式 Brcb） | 02-physical §3.4 |

---

## §1 UB 总预算（Ascend950PR）

### §1.1 总等式（按 reduce 五分类）

```
UB_total       = 256 KB = 262144 B               # Ascend950PR 单核 UB
cacheBufUbSize = 16 KB  = 16384 B                # reduce 两路通用：bisection cache tree
ubAvailable    = UB_total − cacheBufUbSize
               = 262144 − 16384
               = 245760 B (= 240 KB)             # 主算路径可用 UB
```

> **两路通用证据**（reduce addenda §1 必做项第 1 项）：本算子 needs_bisection=true（mean reducer 强制），cacheBuf 实际承载 cache tree；needs_bisection=false 兜底路径下，cacheBufUbSize 仍占位 16 KB 不释放（"true 当缓存树，false 仅前 aTotal lane 实际用"）—— 预算阶段视为常量扣除。

### §1.2 五分类预算字段值（reduce addenda §3 出口检查项 2）

| 字段 | 字节值 | 用途 |
|---|---|---|
| `preReduceUbSize` | per_buf_bytes × (DB × N_pre_reuse + N_pre_parallel) = per_buf_bytes × (2×1 + 1) = **3 × per_buf_bytes** | pre-elewise 阶段：square 复用槽（DB）+ x 分叉源独立槽 |
| `postReduceUbSize` | per_buf_bytes（gamma_eff 常驻）+ per_buf_bytes × DB（outBuf_y TQue DB） + per_buf_bytes × DB（outBuf_rstd TQue DB）+ aTotal × 4（rstd_fp32 驻 UB，按 A_chunk 计） | post-elewise / broadcast 阶段：gamma_eff + outBuf_y + outBuf_rstd + rstd_fp32 |
| `tmpBufUbSize` | per_buf_bytes × 2（tmpBuf[0] + tmpBuf[1] 主-尾配对） | Phase A 主-尾配对 + Phase B 单块 reduce 中间槽 |
| `cacheBufUbSize` | **16384 B = 16 KB**（两路通用，常量） | bisection cache tree |
| `infMaskUbSize` | per_buf_bytes / 4（uint8 mask，每 fp32 元素 1 字节）= per_buf_bytes / 4 | CONFLICT-1：IsInf 输出 mask buf |

合计加总：

```
UB_total ≥ preReduce + postReduce + tmpBuf + cacheBuf + infMask + DB_already_inside_above
        = per_buf_bytes × 3   (preReduce)
        + per_buf_bytes × 1   (gamma_eff 常驻)
        + per_buf_bytes × 2   (outBuf_y DB)
        + per_buf_bytes × 2   (outBuf_rstd DB；rstd 实际按 A_chunk < F_chunk，此处取上界)
        + per_buf_bytes × 2   (tmpBuf 主+尾)
        + per_buf_bytes / 4   (infMask)
        + 16384               (cacheBuf)
        + per_buf_bytes × 2   (x_cast_fp32 双 temp 并发 + inBuf_raw 错峰共槽近似按 1 槽 DB)
        + per_buf_bytes × 1   (gamma_cast 一次驻 UB)
```

简化（按 02-physical §1.2 P=11 等价槽位计数）：

```
peak_alive_slots = P = 11 (含 #1 x_cast TQue DB / #2 gamma_cast TQue DB / #9 outBuf_y TQue DB
                          / #10 outBuf_rstd TQue DB / #4-#7 TBuf / #8 inf_mask TBuf / #11 inBuf_raw TQue DB)
                  ⇒ 每槽 = ubAvailable / 11 = 22341 B (raw)
```

### §1.3 UB 总预算等式落地（按 broadcast §2.2 同构公式）

把 P 当成同 dtype（fp32）同 per_buf_elems 同 BUFFER_NUM 看待（DB 已计入 P 内的逻辑槽——TQue DB 物理上是单槽切两 ping-pong，buffer 容量减半已隐含在 per_buf 中，但 02-physical §1.2 列表的 11 槽是"逻辑槽" / "在某瞬间 alive 数"，与 broadcast §2.2 的 P 定义一致）：

```
per_buf_bytes × P × sizeof(fp32 path 内部，已是字节单位)  + cacheBuf 16384 ≤ UB_total
per_buf_bytes × 11                                    + 16384 ≤ 262144
per_buf_bytes ≤ (262144 − 16384) / 11
per_buf_bytes ≤ 22341 B
```

**32 B 向下对齐**：

```
per_buf_bytes_raw_32b = floor(22341 / 32) × 32 = 698 × 32 = 22336 B
```

**trap-021 64-元素 VF MicroAPI 安全对齐**（broadcast §2.5）：

```
oneRepeatSize_fp32 = 256 B  (= 64 × 4)
per_buf_bytes_safe = floor(22336 / 256) × 256 = 87 × 256 = 22272 B
slack = 22336 − 22272 = 64 B    # ≥ 64 B 满足 trap-021 安全余量
```

**per_buf_elems 推导**（fp32 内核计算用）：

```
per_buf_elems_fp16_bf16 = per_buf_bytes_safe / sizeof(fp32) = 22272 / 4 = 5568  元素
```

### §1.4 fp32 直通路径（P=9，无 Cast 双 temp 并发开销）

```
per_buf_bytes_raw_32b = floor((262144 − 16384) / 9 / 32) × 32
                      = floor(245760 / 288) × 32
                      = 853 × 32 = 27296 B
per_buf_bytes_safe    = floor(27296 / 256) × 256 = 106 × 256 = 27136 B
slack                 = 27296 − 27136 = 160 B   # ≥ 64 B 满足 trap-021
per_buf_elems_fp32    = 27136 / 4 = 6784  元素
```

### §1.5 结论

| 路径 | P | per_buf_bytes (safe) | **per_buf_elems** | 余量 (slack) |
|---|---|---|---|---|
| **fp16 / bf16（双 temp 并发 Cast + Inf mask）** | **11** | **22272 B** | **5568** | 64 B（≥ trap-021 阈值） |
| **fp32 直通（含 Inf mask）** | **9** | **27136 B** | **6784** | 160 B（≥ trap-021 阈值） |

> **broadcast addenda 必做项 3 校验**："per_buf 切片 ≥ 几 KB 即说明融合不足"。本算子 per_buf_bytes ≈ 22 KB（fp16/bf16）和 27 KB（fp32），**远超** "几 KB" 触发回阶段 2 的阈值（broadcast §5.1）。**结论**：融合充分，无需回退。

---

## §2 每个 buf 的字节预算表（12 buf 全列）

> 字节单位 = 表中 `B` 含义。**fp16/bf16 路径**（P=11）取 per_buf_bytes_safe = 22272 B；fp32 路径括号内给出（per_buf=27136 B）。
>
> 02-physical §5 已锁定 TBuf vs TQue 选型；本表把字节预算补齐。

| # | buf 名 | dtype（UB 内） | 槽位形态 | BUFFER_NUM | 单 buf 字节预算 | 元素数 | UB 占用合计 |
|---|---|---|---|---|---|---|---|
| 1 | `inBuf_raw` | InputT（fp16=2B / bf16=2B / fp32=4B） | TQue DB | 2 | 22272 / 2 = **11136 B**（fp16/bf16，按 fp32 等价槽切半再降精度）<br>fp32: 27136 / 2 = 13568 B | fp16: 5568；fp32: 3392 | 22272 B（占 1 P 槽，DB 已折入） |
| 2 | `x_cast_fp32`（主/尾双路 → 折合 1 个 P 槽） | fp32 | TQue DB | 2 | per_buf_bytes / 2 = **11136 B** | 2784 元素 | 22272 B |
| 3 | `ub_gamma_raw` | InputT | TQue 单缓冲 | 1 | 22272 B（按 fp32 等价；实际 InputT 字节减半，gamma 小） | 5568（fp32 等价）/ 11136（fp16） | 22272 B |
| 4 | `gamma_cast_fp32`（含 `gamma_eff` 同槽） | fp32 | TBuf | 1 | **22272 B** | 5568 | 22272 B |
| 5 | `tmpBuf[0]` | fp32 | TBuf | 1 | **22272 B** | 5568 | 22272 B |
| 6 | `tmpBuf[1]` | fp32 | TBuf | 1 | **22272 B** | 5568 | 22272 B |
| 7 | `cacheBuf` | fp32 | TBuf（不参与 GM 流水） | 1 | **16384 B = 16 KB**（两路通用常量，与 P 解耦） | 4096 | 16384 B |
| 8 | `rstd_fp32` | fp32 | TBuf | 1 | aTotal × 4，按 A_chunk_align 计，**上界 22272 B**（与 per_buf 同尺，实际 A_chunk « R_chunk 时 << per_buf） | ≤ 5568；典型 ≤ aTotal_max | ≤ 22272 B |
| 9 | `inf_mask` | uint8 / bit | TBuf | 1 | per_buf_elems × 1 B = **5568 B**（uint8 模式，简化实现）<br>或 per_buf_elems / 8 = 696 B（bit-packed，进阶） | 5568 | 5568 B（uint8）/ 696 B（bit） |
| 10 | `outBuf_y` | OutT (= InputT) | TQue DB | 2 | per_buf_bytes / 2 = **11136 B** | 5568（fp32 内部）/ Cast 出 | 22272 B |
| 11 | `outBuf_rstd` | fp32 | TQue DB | 2 | aTotal_align × 4 / 2，**上界 per_buf_bytes / 2 = 11136 B**（实际 A_chunk « R_chunk 时 << per_buf；rstd shape = A_only） | ≤ 2784 | ≤ 22272 B |
| 12 | （inBuf_raw 与 x_cast 错峰共槽 — 不重复计） | — | — | — | — | — | — |

**合计**（fp16/bf16 路径，按等价 P 槽）：

```
∑ UB 占用 = 22272 × 8 (slot 1-6,10) + 16384 (cacheBuf) + 5568 (inf_mask) + ≤ 22272 (rstd 槽，上界) + ≤ 22272 (outBuf_rstd 槽，上界)
         = 22272 × 10 + 16384 + 5568
         = 222720 + 16384 + 5568
         = 244672 B
ubAvailable = 245760 B
余量 = 245760 − 244672 = 1088 B (≥ 0 ✓)
```

> **校验通过**：fp16/bf16 路径 11 个等价 P 槽 + cacheBuf + inf_mask 总占用 244672 B ≤ ubAvailable 245760 B（含 1088 B 余量）。`inf_mask` 用 uint8 模式即可，无需走 bit-packed。

**fp32 路径**（P=9）：

```
∑ UB 占用 = 27136 × 8 (P=9 内除 cacheBuf/inf_mask 外 8 个等价槽) + 16384 + 6784
         = 217088 + 16384 + 6784
         = 240256 B ≤ 245760 B ✓ (余量 5504 B)
```

---

## §3 TBuf vs TQue 最终选型（按 02-physical §5 校验）

| # | buf | 选型 | BUFFER_NUM | DB 启用 | 理由 |
|---|---|---|---|---|---|
| 1 | `inBuf_raw` | **TQue\<VECIN\>** | 2 | ✅ | CopyIn → Cast 流水需 DB；MTE2 与 V 通道并行 |
| 2 | `x_cast_fp32` | **TQue\<VECCALC\>** | 2 | ✅ | Cast → next-consume 流水；与 inBuf_raw DB 错峰共生 |
| 3 | `ub_gamma_raw` | **TQue\<VECIN\>** | 1 | ❌ | gamma 整图常驻一次，不需流水 |
| 4 | `gamma_cast_fp32` / `gamma_eff` | **TBuf** | 1 | — | 常驻型，跨整个 A_chunk 循环 |
| 5-6 | `tmpBuf[0]` / `tmpBuf[1]` | **TBuf** | 1 | — | reduce 框架内部 buf，不参与 GM 流水 |
| 7 | `cacheBuf` | **TBuf** | 1 | — | bisection cache tree，跨整个 A_chunk 存活 |
| 8 | `rstd_fp32` | **TBuf** | 1 | — | 跨 R 群迭代存活，无流水需求 |
| 9 | `inf_mask` | **TBuf**（uint8） | 1 | — | 一次 IsInf 一次 Sel 即释放 |
| 10 | `outBuf_y` | **TQue\<VECOUT\>** | 2 | ✅ | CopyOut → next-compute 流水 |
| 11 | `outBuf_rstd` | **TQue\<VECOUT\>** | 2 | ✅ | CopyOut → next A_chunk 流水 |

**DB 启用策略**（reduce addenda §3 必做项 4）：

- ✅ **preInBuf 复用槽开 DB**：#1 inBuf_raw + #2 x_cast_fp32（CopyIn-Cast 流水）
- ❌ **并行槽 / tmpBuf / cacheBuf / outBuf_fp32 不开**：#5-7 TBuf 单缓冲（Phase A 主-尾对配同时存活，DB 翻倍会超 UB）
- ✅ **outBuf TQue DB**：#10 + #11（出口流水必须 DB）—— reduce addenda §3 选项二选一已选 TQue<VECOUT>

**TBuf vs TQue 决策汇总**（broadcast §3.2 P≥4 坚决 TBuf 原则的精细化版）：

- P=11 ≫ 4 阈值 → 主体走 TBuf；
- 但 **IO 路径** 必须保留 TQue + DB（否则 MTE2/V/MTE3 三通道流水退化）；
- 实际选型：**5 个 TQue (DB)** + **6 个 TBuf** + **1 个 TQue 单缓冲**（gamma 一次性 CopyIn）= 12 个 buf 类型已锁定。

---

## §4 R_chunk / A_chunk 推导（每核每次处理元素数）

### §4.1 R_chunk（per_buf_elems 落地）

**R_chunk = per_buf_elems**（per_buf_bytes_safe / sizeof(fp32)），与 §1.5 一致：

| 路径 | R_chunk |
|---|---|
| fp16 / bf16 | **5568 元素** |
| fp32 直通 | **6784 元素** |

> **R_chunk 大小校验**（broadcast §5.1）：5568 元素 × 4 B/elem = 22272 B per slice，远超"几 KB 阈值"，融合充足无需回阶段 2。
>
> **min-burst ≥ 2 KB 校验**（reduce addenda §3 必做项 6）：单 burst 字节 = R_chunk × sizeof(InputT)
> - fp16/bf16: 5568 × 2 = 11136 B = **10.875 KB ≥ 2 KB ✓**
> - fp32: 6784 × 4 = 27136 B = **26.5 KB ≥ 2 KB ✓**
>
> min-burst 校验全部通过。

### §4.2 A_chunk（每核处理 A 维元素数）

**A_chunk 由 R_chunk 和 cacheCount 约束反推**（reduce addenda §3 必做项 3）：

```
cacheBuf 硬约束：cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(fp32) ≤ 16384
=> aTotal_align × cacheCount × 4 ≤ 16384
=> aTotal_align ≤ 16384 / (cacheCount × 4) = 4096 / cacheCount

cacheCount = log₂(rLoopCntTotal) + 1
           = log₂(ceil(R_total / R_chunk)) + 1
```

**典型 case 推导**（fp16/bf16 路径，R_chunk=5568）：

| R_total | rLoopCntTotal = ceil(R_total / 5568) | cacheCount | aTotal_align 上限 |
|---|---|---|---|
| 1024（小 R 群） | 1（全载） | log₂(1)+1 = 1 | 4096 / 1 = **4096** |
| 4096 | 1 | 1 | 4096 |
| 8192 | 2 | log₂(2)+1 = 2 | 4096 / 2 = **2048** |
| 16384 | 3 | log₂(3)+1 ≈ 2.58 → 3 | 4096 / 3 ≈ **1365** |
| 65536（极大 R） | 12 | log₂(12)+1 ≈ 4.58 → 5 | 4096 / 5 ≈ **819** |

> **结论**：aTotal_align 不是瓶颈（典型 ≥ 819 元素），cacheBuf 硬约束在 R_total ≤ 65536 范围内**永远满足**。
>
> **极端 R_total 兜底**：若 R_total > 65536 导致 cacheCount > 5 ⇒ aTotal_align < 819 ⇒ 单核 A 元素过小 ⇒ host tiling 触发 `TILING_FAIL` ⇒ 走 group 模板（reduce addenda §3 必做项 3 硬约束语义）。本算子默认主路径仅覆盖 cacheCount ≤ 5 区间。

**A_chunk 实际取值规则**（host tiling 落地）：

```
A_chunk = min(
    aTotal_total / usedCoreNum,        # 多核均衡
    aTotal_align,                       # cacheBuf 约束
    per_buf_elems / R_chunk_in_buf      # 当 A_chunk × R_chunk 同时载入 UB 时的余量
)
```

详细 host tiling 由 Phase 4 落定，本阶段给出**上界 aTotal_align ≤ 4096**（典型 cacheCount=1 case），**下界 819**（极端 cacheCount=5 case）。

---

## §5 空 Tensor 边界（A=0 / R=0 退化路径预算）

| 几何 | 触发条件 | 预算退化路径 |
|---|---|---|
| **EMPTY_A**（A=0） | x.shape[:n] 任一维 = 0 ⇒ `prod(x.shape[:n]) = 0` | host: `usedCoreNum=0, SetBlockDim(1)`；kernel: 直接 return；**UB 全部不分配**（per_buf_bytes = 0） |
| **EMPTY_R**（R=0） | x.shape[n:] 任一维 = 0 ⇒ `R_total = 0` | host: 短路 `rstd = NaN, y = NaN`；kernel: 只 Duplicate NaN 到 rstd / y，**仅占 #10/#11 outBuf TQue**（其他 11 槽不分配） |
| **全 1 退化 → ARA** | `prod(x) == 1`（极退化场景 rank=1+gamma=()-标量等） | host 切到 ARA 兜底 TilingKey；P 等价模型不变，per_buf 重新算（pattern=ARA 时 axisNum=3，需走 ARA 路径预算，Phase 4 落） |

**EMPTY_A / EMPTY_R 预算结论**：

```
EMPTY_A 路径 UB 占用 = 0 B           # 完全不进 kernel
EMPTY_R 路径 UB 占用 ≤ outBuf_y + outBuf_rstd = 22272 + 22272 = 44544 B   # 远 ≤ 245760 B
```

退化路径预算无瓶颈，主路径 UB 预算（§1.5）保持有效。

---

## §6 Inf mask buf 字节预算（CONFLICT-1 RESOLVED 落地）

### §6.1 选型：uint8 模式（默认）

| 模式 | dtype | 单字节占用 | per_buf_elems = 5568 时的 buf 大小 | 备注 |
|---|---|---|---|---|
| **uint8 模式（选定）** | uint8 | 1 B / elem | **5568 B** | 实现简单，AscendC Compare → uint8 mask 标准路径 |
| bit-packed 模式（可选） | bit | 1 / 8 B / elem | 5568 / 8 = 696 B | 节省 4872 B UB，但需 BitCompare + 解包指令；本算子非紧张场景不必启用 |

**选定**：**uint8 模式**，per_buf_elems = 5568 元素 → infMask buf = **5568 B**。

### §6.2 UB 预算占位

```
infMaskUbSize = per_buf_elems × 1 B = 5568 B
```

已在 §2 buf 表（#9 行）+ §1.3 总等式中纳入。**fp32 路径 P=9**，inf_mask 占 per_buf_elems × 1 = 6784 B。

### §6.3 IsInf / Select 计算路径不增槽

- **IsInf**（S23a）输入 = `x_cast_fp32`（已驻 UB，分叉源），输出写入 `inf_mask` TBuf（独立槽 #9）
- **Select**（S23b 内部，融合到 `MulMulSelVF`）：输入 = `inf_mask` + `x_cast_fp32` + `y_pre`（寄存器中，未落 UB），输出写回 `outBuf_y_fp32`（已分配的 TQue 槽）

无额外 UB 槽位增量。`inf_mask` 自身占 1 槽（已在 P=11 内计入）。

---

## §7 TilingKey 维度并集预算（CP1_CONFIRMATION §2 第 3 项）

> 02-physical §8 已暂列 4 个维度（{isEmptyTensor[2], isTailR[1], RANK[4], DTYPE_X[3]}）。本节固化档位分布并算二进制组合数。

### §7.1 维度量化档位

| 维度 | 取值集合 | 档位数 | 二进制位宽 |
|---|---|---|---|
| `isEmptyTensor` | {false, true}（其中 true 区分 EMPTY_A / EMPTY_R 两子枝，但都统一短路到 group=true，**按 2 档**计） | 2 | 1 bit |
| `isTailR` | {true 固定}（主路径 Pattern=AR；ARA 兜底走另一 isTailR=false key，纳入兜底维度） | 2（含 ARA 兜底） | 1 bit |
| `RANK_CLASS` | rank 1~8 量化为 4 档：{rank=1, rank=2-3, rank=4-5, rank=6-8} | 4 | 2 bit |
| `DTYPE_X` | {fp16, bf16, fp32} | 3 | 2 bit |
| `R_TOTAL_BUCKET`（新增，与 cacheCount 联动） | {R_total ≤ 5568（cacheCount=1），R_total ≤ 22272（cacheCount=2），R_total ≤ 65536（cacheCount=3~5），R_total > 65536 group 兜底} | 4 | 2 bit |
| `usedCoreNum_class` | {single-core 兜底（aTotal_small），multi-core 56 / 64 核} | 2 | 1 bit |

> **关键说明**：02-physical §8 暂列 24 个 key，本阶段把维度细化扩到 6 个（新增 `R_TOTAL_BUCKET` 和 `usedCoreNum_class`），以适配 cacheCount 1~5 的预算分支。详细 TilingKey 选择由 Phase 4 落定。

### §7.2 二进制组合数估算

```
TilingKey_total = isEmptyTensor × isTailR × RANK_CLASS × DTYPE_X × R_TOTAL_BUCKET × usedCoreNum_class
                = 2 × 2 × 4 × 3 × 4 × 2
                = 384  组合（理论上界）

实际剪枝后预估：
  - isEmptyTensor=true ⇒ 后续维度退化为单 key （不分 rank/dtype） ⇒ 实际 1 key
  - isEmptyTensor=false ⇒ isTailR × RANK × DTYPE × R_BUCKET × CORE = 2 × 4 × 3 × 4 × 2 = 192
  - isTailR=false (ARA 兜底) ⇒ 同样剪枝到单一兜底 key（不分 rank）= 1
  - 实际有效 TilingKey 数 ≈ 1 (empty) + 1 (ARA) + 192 (主路径未剪枝) = **194**
```

**进一步剪枝**（Phase 4 落地）：

- R_TOTAL_BUCKET=4（group 兜底）+ rank/dtype/core 完全剪枝 ⇒ 1 key
- R_TOTAL_BUCKET=1~3（主路径 3 档）× rank=4 × dtype=3 × core=2 = 72 key
- 加 empty + ARA 兜底 = 74 个有效 TilingKey

**最终估算**：**194 个理论组合，剪枝后约 74 个有效 TilingKey**。

> **CP1_CONFIRMATION §2 第 3 项响应**：维度量化档位 + 组合数估算已给出；详细 TilingKey 矩阵 + 每 key 的 chunkR/chunkA/cacheCount 由 Phase 4 详细 Tiling 设计落定，本阶段冻结**维度并集 + 上界 = 194 / 剪枝后 = 74**。

---

## §8 出口检查（EXIT-CHECK）

| 检查项 | 状态 | 数值 |
|---|---|---|
| 1. UB 总预算字节值 | ✅ | UB=262144 B；cacheBufUbSize=16384 B；ubAvailable=245760 B（两路通用 16 KB 已扣，写明） |
| 2. per_buf_elems 数值 | ✅ | **fp16/bf16 路径：5568 元素**；**fp32 直通路径：6784 元素**（已含 trap-021 64-elem safe align） |
| 3. 5 字段值列表 | ✅ | preReduceUbSize / postReduceUbSize / tmpBufUbSize / cacheBufUbSize / infMaskUbSize 已列（§1.2） |
| 4. 12 buf 字节预算表 | ✅ | §2 全列：1 inBuf_raw / 2 x_cast / 3 gamma_raw / 4 gamma_cast(+gamma_eff) / 5-6 tmpBuf[0,1] / 7 cacheBuf / 8 rstd_fp32 / 9 inf_mask / 10 outBuf_y / 11 outBuf_rstd（#12 错峰共槽不重复计） |
| 5. TBuf / TQue 选型 | ✅ | §3 表：5 TQue (DB) + 6 TBuf + 1 TQue 单缓冲（gamma）；与 02-physical §5 一致 |
| 6. cacheCount × dimAAlign × 4 ≤ 16 KB（needs_bisection=true 校验） | ✅ | §4.2 表：R_total ≤ 65536 范围内永远满足，cacheCount ∈ {1..5}，aTotal_align ∈ [819, 4096] |
| 7. DB 决策已定 | ✅ | §3：preInBuf (#1) + Cast 中转 (#2) + outBuf (#10/#11) 开 DB；tmpBuf / cacheBuf / inf_mask / gamma 类 TBuf 单缓冲 |
| 8. min-burst ≥ 2 KB 校验 | ✅ | §4.1：fp16/bf16 单 burst = 10.875 KB；fp32 单 burst = 26.5 KB；远 ≥ 2 KB 阈值 |
| 9. R_chunk / A_chunk 具体数字 | ✅ | R_chunk = 5568（fp16/bf16）/ 6784（fp32）；A_chunk 上界 4096 / 下界 819（典型 cacheCount=1 / 5） |
| 10. 空 Tensor 退化路径 | ✅ | §5：EMPTY_A 路径 UB=0；EMPTY_R 路径 UB ≤ 44544 B（仅 outBuf_y + outBuf_rstd）；全 1 退化走 ARA 兜底 TilingKey |
| 11. Inf mask buf 字节预算 | ✅ | §6：uint8 模式 = 5568 B（fp16/bf16）/ 6784 B（fp32）；可选 bit-packed 696 / 848 B（本算子非紧张场景不启用） |
| 12. TilingKey 维度并集 + 组合数估算 | ✅ | §7：6 维度并集，理论组合 384，主路径有效组合**约 194**，剪枝后**约 74** 个有效 TilingKey |
| 13. 32B / 256B 对齐余量已纳入 | ✅ | §1.3 raw 32B 向下对齐 → safe 256B 向下对齐；slack 64 B（fp16/bf16）/ 160 B（fp32）均 ≥ trap-021 安全阈值 |

---

## §9 与上游 / 下游的约束承接

- **承接 01-semantics**：L=12 / L_fp32=10 / N_pre_reuse=1 / N_pre_parallel=1 / N_out=2 / Cast 双 temp 并发 N_IN=2 / Inf mask +1 槽——全部已纳入 P=11 / 9 等价槽位预算。
- **承接 02-physical**：12 个 buf 选型表 + cacheBuf bisection 设计 + RegBase 链式 VF 节省 -1 槽——已转译为字节预算 + DB 策略 + cacheCount 约束。
- **交付 Phase 4 详设**：
  - `per_buf_elems`（5568 / 6784）作为 FindSplitAxis 上限
  - `aTotal_align` 上界（4096 ~ 819）作为 A_chunk 切分上限
  - 6 维 TilingKey 并集（194 理论组合 / 74 剪枝后）作为 TilingKey 枚举边界
  - cacheBufUbSize=16384 B 常量、preReduceUbSize 等 5 字段值作为 TilingData 字段写入依据
- **交付 Phase 5 kernel**：12 buf 的 `pipe_.InitBuffer(buf_[i], <bytes>)` 调用清单（字节值见 §2 表）、TBuf vs TQue 选型清单（§3）。

---

EXIT-CHECK Phase 3: PASS
