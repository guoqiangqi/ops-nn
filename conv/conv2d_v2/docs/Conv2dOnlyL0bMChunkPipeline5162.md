# Conv2d only_l0b：fmap 视作 L0A 的 M-chunk 双缓冲流水方案（提案与可行性分析）

> 提案来源：5162 无 L0A，把"fmap GM→L1"视作原 L0A 装载；weight 尽量 K 全载驻留 L1B，A1 按空间
> chunk 切小、双缓冲轮换。本文记录该方案并做带宽可行性分析。上游文档：
> `Conv2dOnlyL0bDesign5162.md`、`Conv2dOnlyL0bDetailDesign5162.md`。

## 1. 方案描述

```
启动:  weight GM→B1(L1)                     [DDR 慢道，一次性]
稳态:  B2(k块) ← B1          ┐
       下一 chunk fmap GM→A1' ┘ 并行 → ConvFix(k块迭代) → ... → K 完成
       K 完成时: 预取下一 N-tile 的 B2 + 下一 M-chunk 的 fmap(A1 双缓冲另一侧)
                Fixpipe 搬出本 tile 完整 K 结果（CO1 乒乓，与预取重叠）
```

设计哲学（对应 arch35 的 L0 负载哲学）：**A 侧 = 小块快速轮换**（DDR 慢道上搬运的永远是小份 fmap 窗口），**B 侧 = 大块驻留**（K×N 全载 B1，B1→B2 走快道，尽量多循环）。"l1a 的 m 尽可能比 l1b 的 N 小"的形式化即：A 侧驻留足迹（窗口×cin×双缓冲）≪ B 侧驻留（k×N 全载），L1 预算大头给 weight。

## 2. 带宽模型

| 通道 | 带宽 | 状态 |
|---|---|---|
| GM→L1 (DDR) | **15** | 给定 |
| L1→L0B | **128**（已确认；分析期曾按 32/128 两档做敏感性，128 档即最终结论） | 确认 |
| L1→Cube（A 直读口） | 未知 | 开放问题 Q2（当前最关键未知） |

单位假设 B/cyc @1GHz（比值结论与单位无关）。计算速率：b16 1024 MAC/cyc、b8 2048 MAC/cyc。

## 3. 形式化

每 M-chunk（M 外层 × N 内层，chunk 内 N-tile 全复用 A1 窗口）：

```
T_c  = m·co·kTotal / MAC          计算时间
T_b2 = kTotal·coAlign·2 / 128     B2 补给（weight 每 chunk 经 B2 重读一遍，快道）
T    = max(T_c, T_b2)             chunk 瓶颈时间（128 下几乎恒为计算瓶颈）
T_a  = win·cinAlign·2 / 15        下一 chunk fmap 的 DDR 装载时间
```

**流水成立判据：T_a ≤ T**（fmap 预取藏进当前 chunk 的瓶颈时间）。

设计规则（b16/b8 同式，因 MAC×2 与字节÷2 相消）：
- **R1（B2 隐藏）**：m ≥ 2048/128 = **16**——理论下限，任何 ≥4×4 chunk 满足；chunk 尺寸实际由 R4/R5 主导，**工程上取容量允许的尽量大 chunk**（B2 余量与计算隐藏同向、per-chunk 开销更少）
- **R2（A 直读）**：nL0 ≥ 2048/bw_A → 若 A 口 =128 则 n≥16 恒真；待测（Q2，当前最关键）
- **R3（DDR 隐藏）**：win·cinAlign·2/15 ≤ max(T_c, T_b2)；stride1 大 chunk 下 win≈m，m 消去，条件近似 **co·kTotal ≥ 137·cin**（b16）——shape 固有属性，与切法无关
- **R4（L1 容量）**：2·win·cinAlign·2 + kTotal·coAlign·2 ≤ 512KB
- **R5（CO1）**：m·AlignB(nL0,16) ≤ 32768

## 4. 数值核算（b16，L1→L0B=128）

| 例 | m | T_c | T_b2 | T_a | 结论 |
|---|---|---|---|---|---|
| E1 3×3s1 cin=co=64 out56 chunk28² | 784 | 28224 | 576 | 7680 | 隐藏（0.27×）；全 batch B2 总流量 295KB 仅占 128 带宽 ~2% |
| E2 1×1 cin=co=256 out56 chunk14² | 196 | 12544 | 1024 | 6690 | 隐藏（0.53×） |
| E3 1×1 cin=512 co=128 out28 chunk7² | 49 | 3136 | 1024 | 3345 | 7% DDR 空泡（co·kT/cin=128×512/512=128 < 137，shape 固有，与切法无关） |

**shape 覆盖对比**（本方案最强论据）：
- E2：全载 A1 需 56×56×256×2 = 1.6MB ≫ 512KB，**当前全载模板做不了**；本方案 A1×2+B1 = 331.8KB ✓
- E1：当前全载 A1+B1 = 430+73.7 = 503.7KB 临界勉强；本方案 304.1KB 从容
- 总 DDR 流量两者相同（每 fmap 字节每 batch 恰好取一次），差异只在时序重叠与启动延迟

**启动延迟**（E1）：当前 = weight 4913 cyc + 全量 fmap 28635 cyc ≈ 33.5K；本方案 = 4913 + 首 chunk 7680 ≈ 12.6K，**2.7×** 改善。

**窗口重叠重读**：3×3 s1 相邻 chunk 重叠 2 行 ≈ 6.7% 额外 DDR，在 R3 余量内。

## 5. 与当前实现的差异

| 维度 | 当前（A1 全载） | 本方案（A1 chunk 双缓冲） |
|---|---|---|
| L1 占用 | 全窗口 + weight（临界） | 2×chunk 窗口 + weight（宽裕，覆盖 shape ↑） |
| 启动延迟 | 全量 fmap 落地才开始算 | 首 chunk 落地即算 |
| DDR 总量 | 相同 | 相同 |
| 循环序 | N 外 × M 内 | **M 外 × N 内**（chunk 内 N-tile 复用窗口，fmap 每字节每 batch 取一次） |
| A1 事件 | 单缓冲 + M_MTE2/MTE2_M（batch 级） | 双缓冲 EVT_A1_BUF0/1（chunk 级，空间版 PrefetchNextUnit） |
| fmap 装载 | 一次 Dn2Nz/Nd2Nz 全窗 | per-chunk 窗口计算 + 装载（arch35 ComputeHiPadRange 同款） |

## 6. 实现增量（相对当前模板，约 100–150 行）

1. 循环序翻转：M-chunk 外层、N-tile 内层（BT/slab/KernelNum 随 N-tile 逻辑不变；与 PR 的 M-first 序一致）
2. A1 双缓冲：事件 `EVT_A1_BUF0/1`（M_MTE2 释放 / MTE2_M 到达），`PrepareNextMChunk` 在当前 chunk 计算期间预取
3. per-chunk 窗口计算（hi/wi 窗口 + pad + GM 偏移 + `SetConvFMatrix`——注意 FMatrix 窗口参数随 chunk 变，当前实现只设一次）
4. L1 布局改为 [A1' | A1 | B1 | bias]，tiling 侧 kAL1/hoL1/woL1 语义对齐 chunk 尺寸（PR tiling 继承时处理）
5. batch 边界视作 chunk 边界（A1 双缓冲与 batch 切换正交）

## 7. 开放问题

| 编号 | 问题 | 状态/关闭方式 |
|---|---|---|
| Q1 | L1→L0B 实际带宽 | **已确认 128**（R1 下限收敛为 m≥16，分析按单档结论收敛） |
| Q2 | Cube 的 A 直读口带宽（ConvFix 从 L1 取 A 的速率） | **当前最关键未知**：真机 micro-benchmark；若 ≥128 则 R2 恒真，若 32 则 nL0 需 ≥64，与 R5（m×n≤32768）冲突需重新权衡 |
| Q3 | DDR 15 的单位与突发效率（连续大块 vs 分散） | 真机 profiling |
| Q4 | 边界 shape（E3 类，co·kTotal < 137·cin）：~7% DDR 空泡 | shape 本身带宽受限，任何方案不劣于此；tiling 侧可提前识别并给出预期 |

## 8. 结论与建议

**方案可行**（L1→L0B=128 已确认后条件全面放松）：B2 快道 8.5× 于 DDR 坐实，weight 经 B2 自由循环（全 batch B2 占用 ~2%）；chunk 下限仅 m≥16（理论值），实际由容量/CO1 主导。相对当前全载 A1 是严格改进：容量占用↓、启动延迟↓（2.7×）、总 DDR 持平、shape 覆盖↑（E2 类当前做不了的 shape 可做）。唯一遗留边界为 E3 类 shape 的固有 DDR 空泡（与切法无关），唯一关键未知为 Q2（A 直读口带宽）。

**排期建议**：与阶段 2（M/N 切分）合并为一次重构落地——循环序翻转、chunk 级窗口计算、A1 双缓冲与 nBL1 切分同属一个改动域；原阶段 4 的 Cin 轴 A1 切分保留为"chunk 窗口仍超 L1 预算"时的二级手段。落地前先测 Q2。
