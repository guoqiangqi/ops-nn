# arch35 平台 WeightQuantBatchMatmulV2 算子文档导读

> 本文件是 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）相关文档的**阅读入口与导航索引**。
>
> arch35 文档体系共 34 篇专题文档 + 3 篇 API 参考，按「总览 → 硬件基础 → 核心机制 → Tiling 策略 → 路径专题 → API 参考」六个层次组织。建议按下方推荐顺序从浅入深阅读；也可根据需要跳读感兴趣的专题。

---

## 快速导航

| 你想了解... | 直接看这篇 |
|---|---|
| 算子整体是干什么的 | [arch35_overview.md](arch35_overview.md) |
| 反量化原理（算子的灵魂） | [arch35_antiquant.md](arch35_antiquant.md) |
| 硬件有哪些核和存储层级 | [arch35_cube_core.md](arch35_cube_core.md) + [arch35_vector_core.md](arch35_vector_core.md) |
| 有几条执行路径、怎么选 | [arch35_tiling.md](arch35_tiling.md) + [arch35_tiling_key_dispatch.md](arch35_tiling_key_dispatch.md) |
| FixPipe 硬件反量化是怎么回事 | [arch35_fixpipe.md](arch35_fixpipe.md) |
| 寄存器级反量化怎么写 | [arch35_registers.md](arch35_registers.md) + [arch35_vf.md](arch35_vf.md) |
| 怎么调用这个算子 | [aclnnWeightQuantBatchMatmulV2.md](aclnnWeightQuantBatchMatmulV2.md) |

---

## 推荐阅读顺序（从浅入深）

### 第一阶段：总览入门

建立「算子公式 → 反量化原理 → 硬件层级 → Tiling 路径 → 端到端数据流」的完整认知框架。

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 1 | [arch35_overview.md](arch35_overview.md) | 算子定位与计算公式、arch35 硬件架构概览（两类计算核、内存层级、管道与同步）、反量化核心原理（两大算法、四种粒度、各 dtype cast 路径）、五条 Tiling 路径总览、端到端数据流、反量化各路径能力对照表 | 无 |

> **阅读提示**：总览文档是所有专题的「地图」，务必先读。它文末的「阅读建议」（§9）与「相关文档」（§10）给出了官方推荐的深入阅读路径。

---

### 第二阶段：硬件基础

理解 arch35 的物理硬件资源——两类计算核、四级存储层级、FixPipe 管道。这些是理解所有路径实现的基础。

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 2 | [arch35_cube_core.md](arch35_cube_core.md) | AIC（立方体核）硬件参数、双子核结构、MMAD 计算单元、三条管道（MTE1/MMAD/FIXP）、`MatmulImpl` 与 CMCT `BlockMmad` 两套驱动库、任务比（`MIX_AIC_1_2`/`1_1`/`AIC_ONLY`）、AIC↔AIV 跨核同步、L1 内存布局 | ① 总览 |
| 3 | [arch35_vector_core.md](arch35_vector_core.md) | AIV（矢量核）硬件参数、双子核结构、UB 与 Vector Register、三条管道（MTE2/V/MTE3）、MicroAPI 编程模型、UB 内存布局（5 种）、AIV 驱动类、AIV 双子核 N/K 切分、AIV↔AIC 跨核同步 | ② Cube Core |
| 4 | [arch35_l0.md](arch35_l0.md) | L0A/L0B/L0C 硬件参数、`TCubeTiling` 中 L0 字段、四条路径的 L0 驱动方式、L0C 双缓冲决策、L0C→GM 直出与 L0C→UB 中转（VCV）、CMCT `TileShapeL0`、Host 侧 L0 切分求解 | ② Cube Core |
| 5 | [arch35_l1.md](arch35_l1.md) | L1（TSCM）硬件参数、四条路径的 L1 布局、L1 多缓冲（1/2/4 buffer ping-pong）、A 矩阵 ND2NZ 转换、UB→L1 搬运、跨核 L1 同步、bank 冲突规避、Host 侧 L1 切分求解 | ② Cube Core |
| 6 | [arch35_l2_cache.md](arch35_l2_cache.md) | L2 Cache 硬件参数、`weightL2Cacheable` 开关、Kernel 侧 `SetL2CacheHint`、L2 带宽建模、Cache Line 对齐剪枝、A 矩阵预加载策略 | ② Cube Core |
| 7 | [arch35_ub.md](arch35_ub.md) | UB 硬件参数与对齐约束、AIV 三管道与 UB 关系、`UbBufferInfo` 结构与 5 种 UB 布局、UB 多缓冲机制、各路径 UB 实际分配、GM→UB 2D 搬运、UB bank 冲突规避、UB 反量化计算与写回 | ③ Vector Core |
| 8 | [arch35_fixpipe.md](arch35_fixpipe.md) | FixPipe 硬件定位与能力、FixPipe 硬件反量化算法（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）、`SetQuantScalar`/`SetQuantVector` 与 uint64 位模式、ASW 与 IterBatch 端到端驱动、寄存器级 FixPipe 原语参考 | ② Cube Core |

> **阅读提示**：硬件基础建议按「核 → 存储层级」的顺序读。Cube Core 与 Vector Core 是两大支柱，先读它们再读 L0/L1/L2/UB 会更有方向感。FixPipe 是 Cube 核的第三条管道，放在硬件基础最后读。

---

### 第三阶段：核心机制

深入理解贯穿算子所有路径的关键机制——反量化、寄存器、双缓冲、核间同步、数据类型、格式转换等。

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 9 | [arch35_antiquant.md](arch35_antiquant.md) | **反量化是算子的灵魂**。两大反量化算法（矢量核软件 vs FixPipe 硬件）、四种反量化粒度、各 weight dtype 的 cast 路径、五条路径的反量化数据流、scale/offset 布局与广播、寄存器级指令编排、MX E8M0 位级转换、FP8 奇偶拆分、VCV Y 反量化 | ① 总览 + ②-⑧ 硬件基础 |
| 10 | [arch35_registers.md](arch35_registers.md) | 三类寄存器（`RegTensor`/`MaskReg`/`AddrReg`）、数据搬运模式（LoadDist/StoreDist）、CastTrait 常量、寄存器级指令（Interleave/Select/Or/ShiftRights）、RegBase 与 BasicBlock 各微核的寄存器编排 | ③ Vector Core + ⑨ AntiQuant |
| 11 | [arch35_vf.md](arch35_vf.md) | VF 向量函数编程模型、`VF_CALL`/`__VEC_SCOPE__`、4 大类 24+ 个 VF 微核全索引、各 dtype 与粒度下的微核实现、VF 性能优化技术 | ③ Vector Core + ⑩ Registers |
| 12 | [arch35_double_buffer.md](arch35_double_buffer.md) | 双缓冲基本原理、四层缓冲（L0/L1/UB/跨核）的双缓冲策略、各路径缓冲数决策、HardEvent 与跨核 flag 同步、按位与索引优化、AIV 三管道流水时序 | ②-⑧ 硬件基础 |
| 13 | [arch35_cross_core_sync.md](arch35_cross_core_sync.md) | AIC/AIV 物理隔离与共享通路、核内 HardEvent 基础、跨核 `CrossCoreSetFlag`/`CrossCoreWaitFlag` 原语、`FLAG_ID_MAX=16` 双 flag 扩展机制、五条路径的跨核同步实现、`InitSync`/`EndSync` 机制 | ② Cube Core + ③ Vector Core + ⑫ Double Buffer |
| 14 | [arch35_nd2nz.md](arch35_nd2nz.md) | NZ 格式内存布局、`Nd2NzParams` 参数结构、各路径 ND2NZ 调用模式、A/B 矩阵转置处理、4-bit 特殊处理、与 PreloadA 的协作、硬件 ND2NZ 与软件 TransNd2Nz 对比 | ② Cube Core + ⑤ L1 |
| 15 | [arch35_low_precision_dtypes.md](arch35_low_precision_dtypes.md) | 全部低精度 dtype 速查表（INT8/INT4/FP8/HIFLOAT8/FP4/E8M0/UINT64）、6 个编译期识别宏、各 dtype 的 Cast 路径与加载/存储模式、UB 布局差异、Host 侧识别与约束 | ⑨ AntiQuant + ⑩ Registers |
| 16 | [arch35_microscaling.md](arch35_microscaling.md) | MX（FP4+E8M0）数据格式、E8M0→BF16 位级转换巧思、7 个 MX 专属寄存器级微核、MX UB 缓冲布局、Tiling 派发、端到端数据流 | ⑨ AntiQuant + ⑮ Low Precision Dtypes |
| 17 | [arch35_bias.md](arch35_bias.md) | bias 在公式中的定位、Tiling Key 两个 bias 字段、`isBias` 与 `hasBias` 辨析、六条路径的 bias 处理对照、各路径 bias 搬运/存储/累加细节、bias 与 K 无关的设计原理 | ① 总览 + ②-⑧ 硬件基础 |
| 18 | [arch35_cacheline_align.md](arch35_cacheline_align.md) | Cache Line 硬件参数、两级粒度（256B/128B）、对齐判定→baseK 选取→步长枚举→剪枝→排序「五道关卡」、与 L2 带宽的关系 | ⑥ L2 Cache |
| 19 | [arch35_output_dequant.md](arch35_output_dequant.md) | Y 输出反量化（VCV 路径 INT32→FP16/BF16）、`AntiQuantYB32` 寄存器级微核、perToken×perChannel 二维 scale、UB 生命周期复用、跨核同步、与 FixPipe 反量化的关系 | ⑨ AntiQuant + ⑩ Registers |

> **阅读提示**：**反量化（⑨）是核心中的核心**，务必重点阅读。寄存器（⑩）与 VF（⑪）是反量化的底层实现，可紧随其后读。其余专题相对独立，可按需选读。

---

### 第四阶段：Tiling 策略

理解 Host 侧如何把 (M,N,K) 问题切分成能在硬件上高效执行的块。

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 20 | [arch35_tiling.md](arch35_tiling.md) | Tiling 分发流程、Tiling 层级、五种 Tiling 模板、TilingKey/TilingData 结构、ND/NZ/MX 三种格式差异、硬件与内存层级背景 | ① 总览 + ②-⑧ 硬件基础 |
| 21 | [arch35_tiling_key_dispatch.md](arch35_tiling_key_dispatch.md) | Tiling Key 字段布局、Host 注册表与 `IsCapable` 派发、Kernel 编译期特化表与 `if constexpr` 链、路径约束、dtype 守卫宏 | ⑳ Tiling |
| 22 | [arch35_basic_block_table.md](arch35_basic_block_table.md) | 编译期 `constexpr` 基础块候选表、带宽建模常量、表生成与筛选、运行期消费流程、baseK 重算、兜底再生 | ⑳ Tiling + ⑧ Cache Line |
| 23 | [arch35_mte2_bound.md](arch35_mte2_bound.md) | MTE2 管道与内存层级、带宽建模、Cube-bound 与 MTE2-bound 核心二分、双解集与决策流程、MTE2-bound 解的 L1 切分与排序 | ⑳ Tiling + ⑧ Cache Line + ②② BasicBlock Table |
| 24 | [arch35_a_preload.md](arch35_a_preload.md) | A 矩阵预载机制、准入门槛、Host 侧 `aPreloadSize` 计算、Kernel 侧 `PreloadA` 执行、与 L2 的协作、分派现状 | ⑤ L1 + ⑥ L2 Cache |

> **阅读提示**：Tiling 是连接「算法语义」与「硬件执行」的桥梁。先读 Tiling 总览（⑳）建立全局视图，再按 Tiling Key 派发 → 基础块表 → MTE2-bound → A 预载的顺序深入。

---

### 第五阶段：路径专题

逐一深入 arch35 的五条 Tiling 路径的实现细节。每条路径有独立的调度策略、数据流与同步机制。

#### 5.1 矢量核软件反量化路径族

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 25 | [arch35_reg_base.md](arch35_reg_base.md) | RegBase（`ANTI_REG_SCSC`）路径——完全自管 L0/L1 驱动的 PerGroup 反量化路径。类结构、Host Tiling 求解、Kernel 主循环、L1/UB 布局、AIV 反量化流水、9 个 PerGroup 微核 | ⑨-⑲ 核心机制 + ⑳-⑳ Tiling |
| 26 | [arch35_n_first_strategy.md](arch35_n_first_strategy.md) | N-first 策略顶层文档——以 N 轴为切分主线的反量化+矩阵乘协同方案。命名由来、策略分层、Host 决策、切分与缓存、数据流与同步 | ⑳ Tiling |
| 27 | [arch35_basic_block.md](arch35_basic_block.md) | N-first BasicBlock（`N_FIRST_BASIC_BLOCK`）路径——矢量核反量化的通用主力。类层次、N-first 切分、AIC/AIV 双核流水、跨核同步、反量化微核、VCV/CMCT 变体、Host Tiling | ⑨-⑲ 核心机制 + ⑳-⑳ Tiling + ②⑥ N-first Strategy |
| 28 | [arch35_cmct_convertor.md](arch35_cmct_convertor.md) | CMCT 转换器——将算子需求适配到 CMCT 库的适配层。编译期参数映射、类型系统构建、Prologue 配置（5 种特化）、内核组装 | ②⑦ BasicBlock + ⑳ Tiling |
| 29 | [arch35_tail_resplit.md](arch35_tail_resplit.md) | 尾块重切分——解决尾波空转的核心调度巧思。三级块结构（主块/一级尾块/二级尾块）、Host 侧 `ResplitTail`、Kernel 侧三级遍历 | ②⑥ N-first Strategy + ②⑦ BasicBlock |
| 30 | [arch35_vcv.md](arch35_vcv.md) | VCV（Vector-Cube-Vector）路径——双向数据流的唯一实现。三段式协同、双反量化机制、4 套跨核 flag、双重切分（N 切 + M 切）、两阶段 K 迭代 | ②⑦ BasicBlock + ⑨ AntiQuant + ⑲ Output Dequant |

#### 5.2 FixPipe 硬件反量化路径族

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 31 | [arch35_adaptive_sliding_window.md](arch35_adaptive_sliding_window.md) | ASW（自适应滑窗）路径——非 batch 的 FixPipe 反量化。滑动窗（`WINDOW_LEN=4`）、zig-zag N 反转、尾窗口自适应重切分、`SetQuantScalar`/`SetQuantVector`、AIC_ONLY | ⑧ FixPipe + ⑳ Tiling |
| 32 | [arch35_iterbatch.md](arch35_iterbatch.md) | IterBatch 路径——多 batch 的 FixPipe 反量化。`IterateBatch` 多 batch 聚合、NBatchOut 优化、广播轴判定、两个子算法（`ITERATE_BATCH`/`NO_BATCH_OUT`） | ⑧ FixPipe + ③① ASW + ⑳ Tiling |
| 33 | [arch35_multi_batch_broadcast.md](arch35_multi_batch_broadcast.md) | 多 Batch 广播机制——四维 batch 分解、内外层循环分离、索引取模、广播轴判定、核间切分对齐 | ③② IterBatch |

#### 5.3 兼容路径

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 34 | [arch35_backward_compatible.md](arch35_backward_compatible.md) | 向后兼容路径——兼容旧版 A16W8 NZ（`C0=32`）权重。C0 尺寸演进、Host 准入与 TilingKey、Kernel 执行体、与新路径差异 | ⑳ Tiling + ⑳ Tiling Key Dispatch |

> **阅读提示**：路径专题可按「矢量核反量化（25-30）→ FixPipe 反量化（31-33）→ 兼容（34）」的分组顺序读。同一组内建议先读策略总览（N-first Strategy / ASW），再读具体实现。RegBase（25）是最典型的 AIV↔AIC 协同范例，建议优先精读。

---

### 第六阶段：API 参考

面向上层框架与算子调用方。

| 序号 | 文档 | 内容要点 | 前置依赖 |
|---|---|---|---|
| 35 | [aclnnWeightQuantBatchMatmulV2.md](aclnnWeightQuantBatchMatmulV2.md) | V2 接口的参数定义、约束、调用方式 | 无（面向 API 使用者） |
| 36 | [aclnnWeightQuantBatchMatmulV3.md](aclnnWeightQuantBatchMatmulV3.md) | V3 接口的参数定义、约束、调用方式 | ③⑤ V2 |
| 37 | [aclnnWeightQuantBatchMatmulNz.md](aclnnWeightQuantMatmulNz.md) | NZ 接口的参数定义、约束、调用方式 | ③⑤ V2 |

> **阅读提示**：API 参考与内部实现文档相对独立。如果你是算子调用方（而非算子开发者），可直接阅读本阶段，无需读前五个阶段。

---

## 文档分类速查

### 按主题分类

| 主题 | 相关文档 |
|---|---|
| **反量化** | [overview](arch35_overview.md)、[antiquant](arch35_antiquant.md)、[fixpipe](arch35_fixpipe.md)、[output_dequant](arch35_output_dequant.md)、[microscaling](arch35_microscaling.md) |
| **硬件存储** | [cube_core](arch35_cube_core.md)、[vector_core](arch35_vector_core.md)、[l0](arch35_l0.md)、[l1](arch35_l1.md)、[l2_cache](arch35_l2_cache.md)、[ub](arch35_ub.md) |
| **寄存器与微核** | [registers](arch35_registers.md)、[vf](arch35_vf.md) |
| **流水与同步** | [double_buffer](arch35_double_buffer.md)、[cross_core_sync](arch35_cross_core_sync.md) |
| **数据类型与格式** | [low_precision_dtypes](arch35_low_precision_dtypes.md)、[nd2nz](arch35_nd2nz.md)、[microscaling](arch35_microscaling.md) |
| **Tiling** | [tiling](arch35_tiling.md)、[tiling_key_dispatch](arch35_tiling_key_dispatch.md)、[basic_block_table](arch35_basic_block_table.md)、[mte2_bound](arch35_mte2_bound.md)、[cacheline_align](arch35_cacheline_align.md)、[a_preload](arch35_a_preload.md) |
| **路径实现** | [reg_base](arch35_reg_base.md)、[n_first_strategy](arch35_n_first_strategy.md)、[basic_block](arch35_basic_block.md)、[cmct_convertor](arch35_cmct_convertor.md)、[tail_resplit](arch35_tail_resplit.md)、[vcv](arch35_vcv.md)、[adaptive_sliding_window](arch35_adaptive_sliding_window.md)、[iterbatch](arch35_iterbatch.md)、[multi_batch_broadcast](arch35_multi_batch_broadcast.md)、[backward_compatible](arch35_backward_compatible.md) |
| **其他** | [bias](arch35_bias.md) |

### 按角色分类

| 你的角色 | 推荐阅读 |
|---|---|
| **算子调用方** | API 参考（35-37）+ 总览（1） |
| **算子初学者** | 总览（1）→ 硬件基础（2-8）→ 反量化（9） |
| **算子开发者** | 全部六个阶段，按顺序读 |
| **性能优化** | 反量化（9）+ 双缓冲（12）+ MTE2-bound（23）+ Cache Line（18）+ L2 Cache（6）+ A 预载（24） |
| **特定路径维护** | 该路径专题 + 其前置依赖（参考各文档的「相关文档」章节） |

---

## 文档关系图

```
                          ┌─────────────┐
                          │  ① overview  │  ← 起点
                          │   (总览)     │
                          └──────┬──────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
     ┌────────────────┐ ┌────────────────┐ ┌──────────────┐
     │  硬件基础 (2-8)  │ │  ⑨ antiquant   │ │  ⑳ tiling    │
     │  Cube/Vector/   │ │   (反量化)      │ │   (Tiling)   │
     │  L0/L1/L2/UB/   │ └───────┬────────┘ └──────┬───────┘
     │  FixPipe        │         │                 │
     └───────┬────────┘         │                 │
             │                  ▼                 ▼
             │    ┌─────────────────────────────────────┐
             │    │        核心机制 (10-19)               │
             │    │  Registers / VF / DoubleBuffer /      │
             │    │  CrossCoreSync / ND2NZ / Dtypes /     │
             │    │  MX / Bias / CacheLine / OutputDequant│
             │    └──────────────────┬──────────────────┘
             │                       │
             └───────────┬───────────┘
                         ▼
              ┌─────────────────────┐
              │   路径专题 (25-34)    │
              │                      │
              │  矢量核反量化:        │
              │   RegBase / N-first  │
              │   / BasicBlock /     │
              │   CMCT / TailResplit │
              │   / VCV              │
              │                      │
              │  FixPipe 反量化:      │
              │   ASW / IterBatch /  │
              │   MultiBatchBroadcast│
              │                      │
              │  兼容:               │
              │   BackwardCompatible │
              └─────────────────────┘
```

---

## 关键概念速查

| 概念 | 一句话解释 | 详见 |
|---|---|---|
| **反量化（AntiQuant）** | 把低比特 weight 恢复为高精度浮点的过程，是本算子的核心 | [antiquant](arch35_antiquant.md) |
| **矢量核反量化** | AIV 在 UB 内提前把 weight 反量化为 FP16，再做浮点 MMAD | [antiquant](arch35_antiquant.md) §3.1 |
| **FixPipe 反量化** | weight 保持低比特做定点 MMAD，由 FixPipe 硬件在输出时反量化 | [fixpipe](arch35_fixpipe.md) |
| **VCV** | Vector-Cube-Vector，AIV 反量化 weight → AIC 矩阵乘 → AIV 反量化 Y | [vcv](arch35_vcv.md) |
| **MMAD** | Matrix Multiply-Accumulate，立方体核的矩阵乘累加单元 | [cube_core](arch35_cube_core.md) §3 |
| **Tiling Key** | 编码编译期信息的 64 位整数，驱动 kernel 编译期特化 | [tiling_key_dispatch](arch35_tiling_key_dispatch.md) |
| **N-first** | 以 weight 所在的 N 轴为切分与生产主线的策略 | [n_first_strategy](arch35_n_first_strategy.md) |
| **CMCT** | CANN Matmul Compute Template，模板化矩阵乘计算框架库 | [cmct_convertor](arch35_cmct_convertor.md) |
| **双缓冲** | 在片上缓冲保留多份数据 tile，使搬运与计算并行的流水线技术 | [double_buffer](arch35_double_buffer.md) |
| **MTE2-bound** | MTE2 带宽成为瓶颈（而非立方体算力）的性能状态 | [mte2_bound](arch35_mte2_bound.md) |
| **MX** | Microscaling，FP4 weight + E8M0 scale 的分组量化格式 | [microscaling](arch35_microscaling.md) |
| **ND2NZ** | GM→L1 搬运时同时完成 ND（行主序）到 NZ（分块转置）格式转换的硬件指令 | [nd2nz](arch35_nd2nz.md) |

---

## 源码索引

文档中频繁引用的源码目录：

| 目录 | 内容 |
|---|---|
| `op_kernel/arch35/` | arch35 kernel 侧主代码 |
| `op_kernel/arch35/n_first/` | N-first 路径族（BasicBlock / VCV / CMCT） |
| `op_kernel/arch35/` (根) | RegBase / ASW / IterBatch / CMCT / TilingKey / TilingData |
| `op_host/op_tiling/arch35/` | arch35 Host 侧 Tiling 求解 |
| `op_host/op_api/` | aclnn API 接口 |

---

## 补充说明

- 文档中如无特殊说明，「arch35」指 DAV_3510 主平台（Ascend 950PR / 950DT / V100）；`__DAV_310R6__`（910-55 / 310R6）为子型号，差异处各文档会单独标注。
- 所有文档均为中文撰写，代码引用采用 `文件名:行号` 格式，便于跳转。
- 文档间通过「相关文档」章节相互引用，可在任意文档中找到其上下游链接。
