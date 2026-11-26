# 融合双层卷积 Tiling 设计与算法

## 1. 单层 conv2d_v2 的方法论（对标对象）

代码路径：`conv/conv2d_v2/op_host/op_tiling/arch35/`、`conv/common/op_host/op_tiling/arch35/conv_base_numblocks_decision.cpp`。

| 环节 | 做法 |
|---|---|
| **分核** | 枚举 `(batchDim, mDim, nDim, doDim, groupDim)` 全部因子组合，约束 `块数 ≤ aicoreNum`，回溯取最小代价 |
| **代价** | `(loadFmap + loadWeight×带宽系数 + loadOutput)/L2带宽 + cube 周期`（流量 + 计算） |
| **平分** | `CmpCoreUtilizeMsplitMode`：优先核利用率高的方案 |
| **分块** | 由 basic-block 策略按 L1/L0 容量推导 M/K/N 分块 |
| **编译期特化** | key 位编码各级 full-load（A_L1/B_L1/M_L1/M_L0/N_L0）+ L0 ping-pong + 输出顺序，kernel 用模板折叠分支 |
| **工程化** | fast-tiling 表 → cache → repo 三级，命中即返回 |

## 2. 业界通用理论

1. **Roofline**：单核时间 = `max(cube 周期, 访存字节/带宽)`；稳态由最忙的流水决定，不能把各流水时间相加。
2. **Analytic / 容量受限分块**：L0 tile 取"容量允许的最大值"，再用 `M×N×K` 的复用次数摊薄权重/输入搬运；
   L0 越大 → 复用越多 → 每 FLOP 的搬运越少，但 tile 内 M 对齐浪费也越大，需要代价函数权衡。
3. **双缓冲**：L0A/L0B/L0C 全部 ping/pong 是默认配置；单缓冲只在容量不足时接受，并且必须在代价里体现为暴露量。
4. **全载分级（full-load classification）**：把"哪一级数据整块驻留"（A 全在 L1 / B 全在 L1 / M 全在 L1 / M 全在 L0 / N 全在 L0）
   作为编译期分类，kernel 每个分类用一个实例，循环内不再有运行期判断。这是单层 kernel scalar 只有 1us 的根本原因。
5. **输出/权重驻留选择**：输出驻留（output-stationary）省 fixpipe；权重驻留省 MTE1。融合双层情况下权重只有 36KB，
   权重驻留几乎总是更优。

## 3. 融合版与单层的差异（决定了不能用单层的分核方式）

1. 两层共享 L0B（64KB）与 L0C（256KB），conv1 的 mid 必须落到 L1 供 conv2 读取。
2. **不能切 N**：conv2 的 K 是 conv1 的全部输出通道，切 N 会让每个核重复算整个 conv1 → 只能切 `batch × M(band) × 宽度段`。
3. band 内 M 的连续性：整宽 band 可跨行连续（`rowsPerRun = hb`），切列后按单行执行（`rowsPerRun = 1`）
   → 切列时 MMAD 的 M 只有段宽，段宽 < 16 会有一倍以上对齐浪费。
4. 层间交接、每 band 的输入回填是融合特有的暴露量，必须显式建模。

## 4. 新算法（三级）

### 4.1 第一级：分核（band 平铺扫描）

枚举 `hb ∈ divisor(Ho2)` × `nwseg ∈ [1, min(aicNum, Wo2)]`，约束：

- `DeriveWith(hb, nwseg)` 通过容量/分块校验；
- `nwseg > 1` 时 `ceil(Wo2/nwseg) ≥ 16`（MMAD M 宽度下限）。

每个候选算每核代价 `CoreCostCycles`（见 4.3），平分判据依次为：

```
代价 → 循环搬运层数少 → 每核 band 数少 → 活跃核多（利用率）→ band 高更大 → 不切列
```

### 4.2 第二级：band 内分块（M/K）

对每层枚举 `tileK`（`kAlignment` 的倍数且整除归约长度），在容量允许下：

- `tileM = min(L0A 单槽/tileK, L0C 双槽/cout)`，取 16 对齐；
- 同时评估"整套 L0C"和"半个 L0C"两种容量，代价差 ≤1.5% 时**优先双槽**；
- 权重分段：**优先按“单段 ≤ 半个 L0B”拆段并 ping/pong**；只能成一段时才整套常驻。

### 4.3 代价模型（已按板端实测标定）

```
每核代价 = max(cube, mte1, mte2, fix, scalar)   × chunksPerCore      （稳态 = 最忙流水）
         + exposed
exposed  = SCALAR_BASE_COST（双目标准量序言） + FirstWeightFill（首次 L0B 填充）+ L0C 单槽尾部排空
fix      = (mid 元素数 + out 元素数) / 14 + 写请求固定开销
```

标定依据（1×64×224×112 int8，8 核）：

| 流水 | 板端实测 | 模型 |
|---|---|---|
| cube | 21.6us (30240 cyc) | 29232 cyc |
| fix | 22.0us (30800 cyc) | 33952 cyc |
| exposed（头） | ≈2~3us | 4129 cyc |

旧模型把 fix 按"字节 / 290、105"折算，只有 9133 cyc（低估 3.4 倍），导致选择时总是把 Fixpipe
当成非瓶颈；现在按元素数/14 计，`fix` 在 224×112 这类用例上正确成为临界流水。

`SCALAR_BASE_COST` 是一次性序言，必须放在 `exposed` 而不是 `max()` 里，否则小用例的所有候选
会被同一个常数抹平、失去区分度（1×128×18×40 用例中它约 2.9us，是最大单项）。

### 4.4 第三级：布局与 key

- L1 布局：权重双全载 > 权重分段 PP > ring；fm/mid 双缓冲按容量决定；
- key 位：`FIRST/SECOND_SEGMENTED`、`FIRST/SECOND_L0C_PP`、`WEIGHT1/2_STAGED`、`CO_LOAD`，
  kernel 侧已按位折叠分支（后续可继续补 A_L1_FULL / M_L0_FULL 等位）。

## 5. 与旧逻辑的差异

| 旧逻辑 | 新逻辑 |
|---|---|
| 代价 = 五条流水之和 | 代价 = 最忙流水 + 一次性暴露 |
| 先搜整宽，再按"切列便宜 20% 且驻留层数相同"才允许切列 | 统一平铺扫描，代价模型决策 |
| L0B 能整装就整装（单缓冲） | 优先拆段 ping/pong |
| L0C 双槽只在多 band 时尝试 | 主选择同时评估半 L0C，差 1.5% 内优先双槽 |
| 切列无段宽下限 | 段宽 < 16 直接排除 |
| 无核利用率判据 | 同代价时优先用满核 |

## 6. 验证（host UT，本地可跑）

`conv/fused_multi_conv2d/tests/ut/op_host/test_fused_multi_conv2d_tiling.cpp`：

| 用例 | 结果 |
|---|---|
| 1×64×224×112 int8 3×3/1/1 | `hb=28 blockDim=8 tileK=64/64 l0b=3/3 PP=1/1 L0C=32768/32768 key=16` |
| 1×128×18×40 int8（二层 cout=18） | `hb=3 blockDim=6 tileK=128/192 mMax=200/120 l0b=9/2 PP=1/1 L0C=26624 key=16` |

18 行只能分给 6 核：8 核需要切列，而切列 band 的 M 只有段宽（10 < 16）→ 浪费一倍以上；
高度不均分（3,3,2,2,2,2,2,2）关键路径仍是 3 行，等价于 6 核 × 3 行。代价模型给出的 6 核是正确结果。

## 6.1 分层（两阶段）方案估算

融合内核里切 conv2 的 cout 会**复制 conv1**（conv2 的 K 就是 conv1 全部输出通道），
这个形状 conv1 占 88% 的 MAC，代价不可接受。真正可行的是**分层**：

```
阶段一：conv1 按输出位置均分到所有核，mid 落 GM（无 halo）
阶段二：conv2 在 (行块 hSplit × cout 组 nSplit) 因子里穷举最小代价，用满核
```

tiling 日志会同时打印两套估算（`est[...]` 与 `layered[...]`），便于按形状判断：

| 用例 | 融合 score | 分层 score | 分层切分 |
|---|---|---|---|
| 1×64×224×112 | 38081 | 39942 | hSplit=2 × nSplit=4 |
| 1×128×18×40 | 8503 | 6981 | hSplit=4 × nSplit=2 |

- 小形状（18 行）分层预估快 ~18%（省掉 halo + 用满 8 核）
- 大形状两者接近，模型略偏融合（实测为 28.2 vs 27.6，融合略慢 2%）

分层需要新写一个两阶段执行器（conv1→GM、跨核屏障、conv2 按 H/cout 切分），
是内核级改造；是否投入取决于上表差距与实测。

## 7. 后续

1. key 位扩展（`A_L1_FULL` / `M_L0_FULL` / `N_L0_FULL`）→ kernel 折叠全载分支，压 scalar；
2. fast-tiling 表 + cache（对齐 conv2d_v2 三级）；
3. 若允许改 kernel：支持切列 band 的连续 M（消除 `rowsPerRun=1`），否则宽度切分永远受限。
