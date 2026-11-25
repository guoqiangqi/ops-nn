# 融合卷积 Tiling 系统性整改方案

## 1. 对标：conv2d_v2 的 tiling 是怎么做的

| 维度 | conv2d_v2 | 融合版（整改前） |
|---|---|---|
| 搜索 | `GetTilingFromFastTiling` + 运行时 cache + tuning repo 三级 | 单次在线搜索，无 cache |
| 关键 key 位 | `kAL1全载` / `mL1全载` / `mL0全载` / `kBL1全载` / `nBL1全载` / `nL0全载` / `L0 ping-pong` / `输出顺序` / `small-kernel` / `group` | 仅 7 位（分段/L0C 双槽/w 常驻/共载） |
| 效果 | 每个实例把"是否全载/是否双缓冲"编译期折叠 → scalar ≈1us | 大量运行期分支 → scalar ≈16.6us |
| 代价模型 | 按占用字节/指令数分别估算，用 full-load 状态分级 | **五条流水相加**，偏向"总工作量" |

关键代码：`conv2d_v2_base_tiling_tilingkey.cpp`（`GetFmpTilingValFor*`、`GetWeightTilingVal`、`GetL0PingPongVal`）、
`conv2d_v2_base_tiling_fast_tiling.cpp`、`conv2d_v2_base_tiling_cache.cpp`、`conv2d_v2_base_tiling_repo.cpp`。

## 2. 业界通用 tiling 理论（整改依据）

1. **Roofline / 关键流水**：流水线 kernel 的稳态时间 = **最忙那条流水的时间**，不是各流水之和。
   `T_steady = max(cube, MTE1, MTE2, FIX, scalar)`；把五者相加会把"空闲等待"也算进代价，导致选块偏向"总量小但关键流水差"的方案。
2. **Exposure（暴露量）建模**：真正的损失在 prologue/epilogue —— 首次权重落位、层间交接、
   L0C 单槽时的尾部排空、每 chunk 的输入回填。它们**叠加在关键路径上**，必须单独估。
3. **多级 blocking**：L1 tile（A/B 是否全载）→ L0 tile（M/K/N），每级都有"载入字节 / 复用次数"的
   带宽-容量权衡；full-load 的级别要作为**编译期分类**（这正是 conv2d_v2 key 位的来源）。
4. **双缓冲是默认**：L0A/L0B/L0C 三路都应 ping/pong；只有在容量实在不够时才退化单缓冲，
   并且退化必须在代价模型里体现为"暴露量增加"。

## 3. 融合版 tiling 的问题清单

1. `CoreCostCycles` 返回 `cube+mte1+mte2+fix+scalar` 的**和** ⇒ 模型无关键流水概念。
2. 没有 exposure 项 ⇒ 看不到"首次 36KB 权重落位"、"L0C 单槽尾部排空"这类真实气泡。
3. `PickL0bChunks` 优先整装常驻 ⇒ L0B 单缓冲（已修）。
4. `PreferSharedAccumulatorSlots` 在"每核 1 band"时提前返回 ⇒ L0C 单缓冲（已修）。
5. key 只有 7 位，缺各级 full-load 位 ⇒ kernel 无法把分支编译掉，scalar 高。
6. 无 fast-tiling/cache ⇒ 每次 tiling 都要全量搜索。

## 4. 整改计划（四阶段）

### 阶段 1（本次已实现，host-only）
- 代价模型改为 **关键流水 + 暴露量**：
  - `critical = max(cube, mte1, mte2, fix, scalar)`（每核按 chunksPerCore 累加）
  - `exposed = FirstWeightFillCycles(geometry)`（resident 整装 = 整套字节；ping/pong = 仅一段）
    `+ worst.fix / fixOpsPerBand`（L0C 单槽时尾部排空）
  - 返回 `critical + exposed`
- 与已有的"优先 L0B ping-pong""优先 L0C 双槽"配合，模型才会真正偏向双缓冲方案。

### 阶段 2（key 位扩展，kernel+host）
新增 key 位（对齐 conv2d_v2 的分类）：
- `A_L1_FULL`（输入窗口整带宽常驻 L1）、`M_L0_FULL`（tileM ≥ band 的 M，无第二次装配）
- `B_L1_FULL` / `N_L0_FULL`（权重/通道整载）
- `L0A_PP` / `L0B_PP` / `L0C_PP`（三路双缓冲状态）
kernel 侧用 `if constexpr` 把这些位折叠：全载时删掉每个 chunk 的装载循环与相应 flag。

### 阶段 3（搜索网格化）
把 `SearchFullWidthBands`/`SearchSplitBands` 统一成网格：
```
for hb ∈ divisors(Ho2):
  for nwseg ∈ [1..maxSegments]:
    for tileK ∈ {32,64,96,128}（满足 l0a/分块整除约束）
      for l0bChunks ∈ {1,2,3,4,6,9}（segmentK % tileK == 0）
        for l0bPP ∈ {0,1}（容量允许时优先 1）
          for l0cPP ∈ {0,1}
            评估：DeriveWith → 关键流水 + 暴露量
```
选最小 `critical+exposed`；同分时按"双缓冲数 > 任务均衡 > 少切列"排序。

### 阶段 4（fast-tiling + cache）
- 对常见形状（本算子主要客户用例）预生成 tiling 表，命中即返回；
- 未命中走阶段 3 全搜索；结果写入 cache（与 conv2d_v2 的 `Conv2dTilingCache` 同构）。

## 5. 验收口径

| 指标 | 整改前 | 目标 |
|---|---|---|
| cube 空闲 | ≈6.2us | ≤3us |
| scalar | 16.6us | ≤8us（阶段 2 后） |
| L0B/L0C 双缓冲 | L0B 单、L0C 部分单 | 三路全双（容量允许时） |
| tiling 耗时 | 全量搜索 | 命中表 <100us |

## 6. 实验开关

- `FC2D_FORCE_PP=1`：跳过知识库，用在线 tiling（验证新分块/新代价模型）。
- 知识库条目仍是旧分块时，线上默认不会生效；验证阶段请始终带此环境变量。
