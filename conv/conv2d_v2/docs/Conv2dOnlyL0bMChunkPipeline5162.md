# Conv2d only_l0b：fmap 视作 L0A 的 M-chunk 双缓冲流水方案（提案与可行性分析）

> 提案来源：5162 无 L0A，把"fmap GM→L1"视作原 L0A 装载；weight 尽量 K 全载驻留 L1B，A1 按空间
> chunk 切小、双缓冲轮换。本文记录该方案与分析方法。上游文档：
> `Conv2dOnlyL0bDesign5162.md`、`Conv2dOnlyL0bDetailDesign5162.md`。

> **数据保密说明**：本文涉及的各通道带宽**具体数值属芯片隐蔽数据，不在本仓记录**。全部结论以
> 符号带宽参数表达；数值代入与逐例核算结果仅保存在本地仓外资料中。

## 1. 方案描述

```
启动:  weight GM→B1(L1)                     [DDR 慢道，一次性]
稳态:  B2(k块) ← B1          ┐
       下一 chunk fmap GM→A1' ┘ 并行 → ConvFix(k块迭代) → ... → K 完成
       K 完成时: 预取下一 N-tile 的 B2 + 下一 M-chunk 的 fmap(A1 双缓冲另一侧)
                Fixpipe 搬出本 tile 完整 K 结果（CO1 乒乓，与预取重叠）
```

设计哲学（对应 arch35 的 L0 负载哲学）：**A 侧 = 小块快速轮换**（DDR 慢道上搬运的永远是小份 fmap 窗口），**B 侧 = 大块驻留**（K×N 全载 B1，B1→B2 走快道，尽量多循环）。"l1a 的 m 尽可能比 l1b 的 N 小"的形式化即：A 侧驻留足迹（窗口×cin×双缓冲）≪ B 侧驻留（k×N 全载），L1 预算大头给 weight。

## 2. 带宽模型（符号化）

| 通道 | 符号 | 状态 |
|---|---|---|
| GM→L1（DDR 读） | `B_d` | 隐蔽数据；流水瓶颈道 |
| L1→L0B（B2 补给） | `B_b` | 隐蔽数据；已内部确认远高于 `B_d`（快道） |
| L1→Cube（A 直读口，`l1_fm_rd`） | `B_a` | 隐蔽数据；已内部确认满足 R2（见 §7 Q2） |
| Fixpipe CO1 读 | `B_f` | 隐蔽数据；已内部确认满足输出读 |
| Fixpipe/结果写路径（含低速口） | — | 存在低速写口，语义待确认（Q5） |

计算速率：b16/b8 的 MAC 阵列规格为公开 spec（4×16×16 / 4×32×16）。

## 3. 形式化

每 M-chunk（M 外层 × N 内层，chunk 内 N-tile 全复用 A1 窗口）：

```
T_c  = m·co·kTotal / MAC          计算时间
T_b2 = kTotal·coAlign·sz / B_b    B2 补给（weight 每 chunk 经 B2 重读一遍，快道）
T    = max(T_c, T_b2)             chunk 瓶颈时间（B_b 确认后几乎恒为计算瓶颈）
T_ddr = (win·cinAlign·sz_in + m·coAlign·sz_out) / B_d
       = 下一 chunk fmap 预取 + 当前 chunk 输出写，共享同一慢道
```

**流水成立判据：T_ddr ≤ T**。注意稳态下 fmap 进与输出出**共享 `B_d` 预算**（联合条件，不能只算单边）。

设计规则（b16/b8 同式，MAC 与 sz 同比缩放相消）：
- **R1（B2 隐藏）**：m ≥ MAC·sz/B_b → 已内部确认 B_b 后该下限很小，任何工程 chunk 尺寸满足；实际由 R4/R5 主导，**取容量允许的尽量大 chunk**
- **R2（A 直读）**：nL0 ≥ MAC·sz/B_a → 已内部确认满足，n≥N0 恒真（Q2 关闭）
- **R3（联合 DDR 预算）**：(win·cinAlign·sz_in + m·coAlign·sz_out)/B_d ≤ m·coAlign·kTotal/MAC；
  stride1 大 chunk 下 win≈m，m 消去，1×1 类近似 **co·kTotal ≥ MAC·sz·(cin+co)/B_d**——shape 固有属性，与切法无关
- **R4（L1 容量）**：2·win·cinAlign·sz_in + kTotal·coAlign·sz ≤ 512KB
- **R5（CO1）**：m·AlignB(nL0,16) ≤ 32768

## 4. 逐类结论（数值代入见本地资料，此处仅定性）

| shape 类 | R1/R2 | R3 联合预算 | 结论 |
|---|---|---|---|
| 常规卷积（3×3 类，kTotal 大、cin/co 适中） | 大幅满足 | 满足 | 方案成立，DDR 双向流量均藏进计算 |
| 1×1 对称通道（cin≈co） | 满足 | **临界**（联合预算含输出写后接近打平） | 方案成立但接近 `B_d` 慢道极限；shape 固有，无切法可改善 |
| 深通道小 co（1×1，cin≫co·kT 比） | 满足 | 不满足 | `B_d` 慢道受限，任何方案不劣于此；tiling 侧可提前识别 |

**shape 覆盖**（本方案最强论据）：
- 1×1 对称通道类（如 cin=co=256、56×56）：全载 A1 需 ≫512KB，**当前全载模板做不了**；本方案 A1×2+B1 从容放下
- 3×3 常规类：当前全载 A1+B1 常临界勉强；本方案占用大幅下降
- 总 DDR 流量两者相同（每 fmap 字节每 batch 恰好取一次），差异只在时序重叠与启动延迟

**启动延迟**：当前 = weight + 全量 fmap 串行；本方案 = weight + 首 chunk。改善比为纯容量比
(全窗+weight)/(单 chunk 窗+weight)，与带宽无关，典型 3×3 类 shape 约 **2.7×**。

**窗口重叠重读**：3×3 s1 相邻 chunk 重叠行占比个位数，在 R3 余量内。

## 5. 与当前实现的差异

| 维度 | 当前（A1 全载） | 本方案（A1 chunk 双缓冲） |
|---|---|---|
| L1 占用 | 全窗口 + weight（临界） | 2×chunk 窗口 + weight（宽裕，覆盖 shape ↑） |
| 启动延迟 | 全量 fmap 落地才开始算 | 首 chunk 落地即算 |
| DDR 总量 | 相同 | 相同 |
| 循环序 | N 外 × M 内 | **M 外 × N 内**（chunk 内 N-tile 复用窗口，fmap 每字节每 batch 取一次） |
| A1 事件 | 单缓冲 + M_MTE2/MTE2_M（batch 级） | 双缓冲 EVT_A1_BUF0/1（chunk 级，空间版 PrefetchNextUnit） |
| fmap 装载 | 一次 Dn2Nz/Nd2Nz 全窗 | per-chunk 窗口计算 + 装载（arch35 ComputeHiPadRange 同款） |

## 6. 性能劣化场景与选择限制（tiling 守卫）

两方案总时间模型（`ov` = 窗口重叠重读的字节放大系数，随 chunk 缩小而上升；stride ≥ dilatedK 时为 0）：

```
当前全载:  T_cur = T_in + max(T_c, T_out)
M-chunk :  T_mc  = (1+ov)·T_in/n + max(T_c, (1+ov)·T_in + T_out)
```

M-chunk **不是无条件替换**，存在四类劣化场景，tiling 侧按下述守卫把劣化挡在门外：

| 劣化场景 | 根因 | 守卫 |
|---|---|---|
| Deg-1 输出贴线 + 大输入 | `T_out ≤ T_c` 但余量 `T_c−T_out < (1+ov)·T_in/n`：当前的计算期 DDR 空闲本已够用，chunk 边界等待反成净亏 | **G1b**：仅当 `T_c − T_out ≥ (1+ov)·T_in/n`（且 `T_out ≤ T_c`）才允许 R3' 未过时选 M-chunk |
| Deg-2 DDR-bound + 小 chunk | 联合超线时双方到 DDR 下界，但 M-chunk 输入乘 (1+ov) 纯加在瓶颈道 | **G1a**：R3' 含 (1+ov) 因子——`(1+ov)·win·cinAlign·sz_in + m·coAlign·sz_out ≤ m·coAlign·kTotal·B_d/MAC`；**G2**：chunk 尺寸搜索以 ov 上限为约束（字节放大 ≤ 设定阈值），并与容量/R3' 余量三权衡 |
| Deg-3 小 shape | per-chunk 的 SetConvFMatrix/窗口计算/双缓冲事件开销不摊销（当前整 batch 配置一次） | **G3**：chunk 计算时间下限 / chunk 数上限；`hChunks×wChunks ≤ 1` 直接走当前路径 |
| Deg-4/5 全载宽裕 / 单 chunk | 无启动收益纯付双缓冲容量（A1×2）与开销 | **G4**：全载放得下且 `T_in/T_c` 低于收益阈值（启动收益微弱）→ 走当前路径；全载放不下 → 必走 M-chunk（Cin 切分为二级手段）；n=1 时退化为单缓冲 |

**选择策略总纲**：M-chunk 是"全载放不下/临界 + 输入装载占比高"场景的条件路径；G1-G4 全过才选，
否则回退当前全载路径。Q5（低速写口）与 DDR 写效率（Q3）两设计共有，不构成选择差异项。

## 7. 实现增量（相对当前模板，约 100–150 行）

1. 循环序翻转：M-chunk 外层、N-tile 内层（BT/slab/KernelNum 随 N-tile 逻辑不变；与 PR 的 M-first 序一致）
2. A1 双缓冲：事件 `EVT_A1_BUF0/1`（M_MTE2 释放 / MTE2_M 到达），`PrepareNextMChunk` 在当前 chunk 计算期间预取
3. per-chunk 窗口计算（hi/wi 窗口 + pad + GM 偏移 + `SetConvFMatrix`——注意 FMatrix 窗口参数随 chunk 变，当前实现只设一次）
4. L1 布局改为 [A1' | A1 | B1 | bias]，tiling 侧 kAL1/hoL1/woL1 语义对齐 chunk 尺寸（PR tiling 继承时处理）
5. batch 边界视作 chunk 边界（A1 双缓冲与 batch 切换正交）

## 8. 开放问题

| 编号 | 问题 | 状态/关闭方式 |
|---|---|---|
| Q1 | L1→L0B 实际带宽 | **已内部确认**（数值隐蔽数据）；R1 下限远低于工程 chunk 尺寸 |
| Q2 | Cube 的 A 直读口带宽 | **已内部确认满足 R2**（数值隐蔽数据）；n≥N0 恒真 |
| Q5 | **结果写路径低速口**：fixpipe/结果写路径中存在低速口（数值隐蔽数据）。待确认：① 它是否承担逐 K 块的 C 累加回写（还是仅 fixpipe 终态写出）；② L1 内部各口是否独占无 bank 争用 | 若该口承担逐 K 块 C 回写，则小 kL0 的 1×1 类 shape 受写口限制——此时 **O4（ConvFix 单次 K 跨度/块合并）成为关键缓解手段**（合并后累加在 cube 内部完成，绕开逐块回写）；真机 micro-benchmark + 与芯片侧确认 |
| Q3 | DDR 读/写带宽的差异与突发效率 | 真机 profiling |
| Q4 | 边界 shape（深通道小 co 类）：R3 不满足 | shape 固有受限；tiling 侧提前识别并给出预期 |

## 9. 结论与建议

**方案可行，但定位为条件路径而非无条件替换**：B2 补给道（Q1）与 A 直读口（Q2）均已内部确认满足，R1/R2 在工程 chunk 尺寸下大幅成立；瓶颈收敛到 R3' 联合 DDR 预算（含 (1+ov) 重叠因子，fmap 进 + 输出出共享慢道），属 shape 固有属性。在 G1–G4 守卫内的收益：容量占用↓、启动延迟↓（典型 2.7×）、总 DDR 持平、shape 覆盖↑（对称通道类当前做不了的 shape 可做）；守卫外（Deg-1~Deg-5 带）回退当前全载路径，最坏不劣于现状。**遗留关键项为 Q5（结果写路径低速口的语义）——若其覆盖逐块 C 回写，需优先关闭 O4 以缓解小 kL0 的 1×1 类 shape**。

**排期建议**：与阶段 2（M/N 切分）合并为一次重构落地——循环序翻转、chunk 级窗口计算、A1 双缓冲与 nBL1 切分同属一个改动域；tiling 侧同步实现 §6 的 G1–G4 选择器（含 chunk 尺寸在容量/ov/R3' 余量间的搜索）；原阶段 4 的 Cin 轴 A1 切分保留为"chunk 窗口仍超 L1 预算"时的二级手段。落地前先关闭 Q5。
