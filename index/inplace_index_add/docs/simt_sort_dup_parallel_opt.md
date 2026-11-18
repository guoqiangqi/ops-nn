# inplace_index_add simt_sort 高重复度组内多线程优化记录

- **优化对象**：`op_kernel/arch35/inplace_index_add_simt_sort.h`（tiling key 500000/500001/500010/500011，SIMT 排序确定性路径）
- **参考算子**：`index/scatter_elements_v2/op_kernel/arch35/scatter_elements_v2_deterministic.h`
- **日期**：2026-11-17
- **状态**：代码已合入工作区，ascend950 全量 dtype 组合编译通过，待上板性能/精度验证

---

## 1. 背景与问题

simt_sort 模板的排序路径中，`SimtCompute` 的线程组织为 `dim3({afterAxis, threadBlock})`：

- **x 维** = `innerOffset`（afterAxis 内的列偏移）；
- **y 维** = 行（uniqueIdNum × updatesPreNum 的网格步进），每行对应一个"唯一 index 值 × pre"组合。

每个线程（x, y）负责一个输出元素，需要**串行遍历该 index 值的所有重复项**：

```cpp
for (int32_t tid = 0; tid < uniqueIdCountAddr[idx + 1] - uniqueIdCountAddr[idx]; tid++) {
    result += updatesLocalAddr[...];
}
asc_atomic_add(...);   // 单线程累加完后做一次原子加
```

当 index 重复度很高时（极端情况下一个 block 内上万个 indices 全部相同，`uniqueIdNum = 1`），**单线程要串行累加全部重复项**，成为整卡关键路径：其余线程空闲等待该线程完成，性能急剧劣化。

## 2. 参考机制学习：scatter_elements_v2 的自适应分组

scatter_elements_v2 的确定性路径（`SimtComputeWarpAdd`）针对同类问题实现了一套"warp 内自适应分组协作"机制，由三个部件构成：

### 2.1 SelectAdaptiveGroupShift（scatter_elements_v2_deterministic.h:1031）

- **作用**：在 VF 内为当前 tile 自适应选择"组内 lane 数"（`1 << groupShift`，1~32）。
- **做法**：仅 warp0（前 32 个线程）参与，对排序后的 key 数组做**分层采样**（`ADAPTIVE_SAMPLE_COUNT=64` 个不相交区间 + 确定性抖动，避免周期性重复组被重复采到同一偏移），统计采样窗口内"组头"个数（相邻两个元素 key 不同或所属 S 组不同即为一个边界）；
- **选档规则**：`sampledHeads * (4 << groupShift) < sampleCount` 时递增 shift，即目标**每 lane 处理约 4 个重复项**（`ADAPTIVE_UPDATES_PER_THREAD=4`），上限 `MAX_GROUP_SHIFT=5`（32 lane = 一个 warp）；
- **广播方式**：warp0 内 `asc_reduce_add` 归约采样计数，thread0 将结果写入预留的 UB 参数槽 `params[ADAPTIVE_GROUP_SHIFT_SLOT]`，再 `asc_syncthreads()` 将选择发布给全部 1024 线程。调用点在所有分支/早退之前，保证"每线程在进任何 per-group 分支前先统一拿到 groupShift"。

### 2.2 SimtComputeWarpAdd 的两级线程结构（:1100）

```cpp
lane  = threadIdx.x & (groupSize - 1);   // 组内 lane：处理重复值
group = threadIdx.x >> groupShift;      // 组：处理一个组头（不同的值）
for (i = group; i < ubProcess; i += groupCount) {   // 外层：组 → 不同值
    if (非组头) continue;                            // 组头判定组内全 lane 一致
    for (idx = i + lane; idx < ubProcess; idx += groupSize)  // 内层：lane 分摊重复项
        partial += updates[...];
    groupSum = ReduceAdaptiveGroup(partial, groupShift);     // 组内归约
    if (lane == 0) y[yOffset] += groupSum;                    // 仅 lane0 写一次
}
```

要点：
- **外层（组）= 不同的值，内层（lane）= 该值的重复项**——两级线程正好匹配本优化的需求；
- 排序（radix 稳定）保证同 key 的重复项在数组中连续，lane 以 `groupSize` 为步进跨进即可完整覆盖；
- 无重复可做的 lane 显式置零后仍参与归约（`laneHasUpdate ? partial : AccT(0)`），保证集合通信全员参与。

### 2.3 ReduceAdaptiveGroup（:1068 / :1081）

- butterfly shuffle 归约：`asc_shfl_down(value, delta, groupSize)`，`delta` 从 `groupSize/2` 逐级减半，`width = groupSize` 使 shuffle 分段天然对齐组边界；
- float 版在 `groupSize == 32` 时短路为单指令 `asc_reduce_add`；uint64 版直接走 shuffle 循环。

## 3. 本算子的适配设计

### 3.1 设计差异与决策

| 参考实现 | 本实现 | 原因 |
|---|---|---|
| VF 内采样估计组头数 | **标量侧精确计算**：`avgDup = ceil(indicesCount / uniqueIdNum)` | 本算子排序路径已产出精确的 `uniqueIdNum`（`SortAndComputeUniqueIdx` 返回值），采样只会引入噪声； |
| 结果写 UB 参数槽 + `asc_syncthreads` 广播 | groupShift 作为 VF **参数**传入 | `blockDim.x = afterAxis << groupShift` 必须在 `asc_vf_call` 之前确定，VF 内无法再改变线程块形状；标量侧决策天然对所有线程一致，无需同步 |
| 组头边界靠 key 邻接判定（`sortedKey[pos] != sortedKey[pos-1]`） | 直接使用 `uniqueIdCountAddr[idx]` 的精确分组区间 `[dupStart, dupEnd)` | 边界数组已在 UB 中，无需边界探测与 `break` |
| 采样入口在所有早退之前 | 早退（越界 `continue`）只依赖 y 维数据 | 组内全 lane 同分支，归约全员参与性质保持 |

### 3.2 maxScore 门控（用户需求核心）

`IndexStatisticInt32/Int64` 对当前 indices 块做 FNV hash + 256 桶直方图统计，`maxScore = 最大桶计数 / indicesCount ∈ [0,1]`，衡量 index 的集中程度。现有门槛：

- `maxScore > SIMT_SORT_HIST_THRESHOLD (0.01)` → 走排序路径（重复集中，避免原子加竞争）。

本次新增第二级门槛：

- `maxScore > SIMT_DUP_PARALLEL_THRESHOLD (0.1)` → 重复度很高，进一步进入**组内多 lane 并行路径**；否则维持原单线程累加（零行为变化）。

### 3.3 新线程布局

```text
原布局：dim3({afterAxis,          threadBlock})
新布局：dim3({afterAxis << groupShift, threadBlock})
         └─ x = innerOffset * groupSize + lane
```

- **y 维（外层）**：与原 `SimtCompute` 完全一致，按 `uniqueIdNum × updatesPreNum` 行网格步进，每个 y 对应一个"唯一值 × pre"——即外层线程处理每个不同的值；
- **x 维（内层）**：低 `groupShift` 位为 lane（分摊该值的重复项），高位为 `innerOffset`。每个输出元素的 `groupSize` 个 lane 协作：
  - `lane = threadIdx.x & (groupSize - 1)`，`innerOffset = threadIdx.x >> groupShift`；
  - 重复项遍历改为 `for (tid = dupStart + lane; tid < dupEnd; tid += groupSize)`；
  - 组内 `ReduceDupGroup` 归约后**仅 lane0** 执行一次 `asc_atomic_add`。

**shuffle 分段安全性的论证**（与参考实现同构）：

1. lane 线性化为 x 最快（`thread_rank = threadIdx.x + threadIdx.y * blockDim.x`，已从 CANN `cooperative_groups_impl.h` 确认）；
2. `blockDim.x = afterAxis << groupShift` 是 `groupSize` 的倍数 → 行边界落在组边界上，`width=groupSize` 的 shuffle 分段既不跨行也不跨 warp（groupSize 为 2 的幂且 ≤ 32）；
3. `groupSize == 32` 时组恰为一个完整 warp（`afterAxis<<5` 恒为 32 的倍数），`asc_reduce_add` 短路安全。

### 3.4 groupShift 选档规则（SelectDupGroupShift）

与参考实现同一条规则，用精确值替代采样值：

```cpp
avgDup = ceil(indicesCount / uniqueIdNum);
while (groupShift < MAX_DUP_GROUP_SHIFT && avgDup > (DUP_UPDATES_PER_LANE << groupShift)) ++groupShift;
while (groupShift > 0 && (afterAxis << groupShift) > USED_THREAD_SORT) --groupShift;  // 线程预算约束
```

- 目标每 lane 处理 `DUP_UPDATES_PER_LANE = 4` 个重复项，与参考一致；
- 上限 `MAX_DUP_GROUP_SHIFT = 5`（32 lane，一个 warp；跨 warp 归约需共享内存同步，收益低不做）；
- x 维线程数受 `USED_THREAD_SORT`（NPU 2048 / FPGA 256）约束；
- 防御：`uniqueIdNum == 0` 或 `afterAxis >= USED_THREAD_SORT` 直接返回 0 → 回退原路径。

### 3.5 归约类型处理

本算子实际实例化的 VAR_T 仅有 `{fp32, fp16, bf16, int32, int64}`（入口对 int8/uint8/int16/bool 提前 return）：

| VAR_T | lane 部分和累加（与原路径逐位一致） | 组内归约类型 | 说明 |
|---|---|---|---|
| half / bfloat16 + alpha | float `reslut_f` | float | 同原路径 |
| half / bfloat16 无 alpha | VAR_T（half 精度） | float | 跨 lane 归约统一升 float，最终一次转回 VAR_T |
| float / int32 / int64 | VAR_T | VAR_T | `asc_shfl_down` 均有对应重载 |

`ReduceDupGroup<T>` 为模板实现：float 在 `groupSize==32` 时短路 `asc_reduce_add`（对齐参考实现），其余类型走 shuffle 循环。

## 4. 代码变更清单（inplace_index_add_simt_sort.h）

| 位置 | 变更 | 说明 |
|---|---|---|
| :21 | 新增 `#include "simt_api/device_warp_functions.h"` | shuffle / reduce 原语 |
| :32-38 | 新增常量 `SIMT_DUP_PARALLEL_THRESHOLD(0.1f)`、`DUP_WARP_SIZE(32)`、`DUP_UPDATES_PER_LANE(4)`、`MAX_DUP_GROUP_SHIFT(5)` | 门控与档位参数，集中放置便于调优 |
| :267 | 新增 `SelectDupGroupShift()` | 标量侧自适应选档（SelectAdaptiveGroupShift 的精确化移植） |
| :287 | 新增 `ReduceDupGroup<T>()` | 组内 butterfly shuffle 归约（ReduceAdaptiveGroup 的移植） |
| :310 | 新增 `SimtComputeWarpDup()` VF | 重复度高时的两级线程计算核（外层值 / 内层重复项） |
| :437 | `Compute()` 签名增加 `float maxScore`；新增 groupShift>0 分支 | maxScore 门控 + 双路径分发；`groupShift==0` 时走原 `SimtCompute`，**零行为回退** |
| :560 | `Process()` 调用点透传 `maxScore` | maxScore 在排序分支前已计算，直接下传 |

原 `SimtCompute`、`SimtComputeNoSort` 及 no-sort 路径**未做任何改动**。

## 5. 正确性分析

1. **每输出元素单次原子加**：每个（唯一值, pre, afterAxis 元素）仍只产生一次 `asc_atomic_add`，原子加次数与原路径相同，不放大 GM 原子流量；
2. **确定性**：lane 分工与归约树固定（strided + 固定 butterfly），单次运行内同一输出元素的部分和顺序确定，不引入运行间不确定（与参考实现确定性路径行为一致）；
3. **集合通信全员参与**：
   - 越界 `continue` 只依赖 y 维数据（`sortedAddr[dupStart]`），组内全 lane 同分支；
   - 重复项循环按区间 `[dupStart, dupEnd)` 精确分摊，无需参考实现的 `laneHasUpdate` 补偿（部分和初始化为 0 即可）；
4. **数值差异说明**：fp 类型下并行归约的求和顺序与原串行版不同（strided + tree vs 顺序累加），单次运行内确定但与旧路径存在 ULP 级差异——参考算子 `SimtComputeWarpAdd` 采取相同策略，属该优化的固有行为；
5. **回退兼容**：`maxScore ≤ 0.1`、`avgDup ≤ 4`、`afterAxis` 超线程预算、FPGA 小线程预算等情况均自动退化为原路径，存量场景零影响。

## 6. 构建验证

```bash
bash build.sh --opkernel --soc=ascend950 --ops=inplace_index_add -j8
# [SUCCESS] Build binary success!（18/18 dtype 组合，含 simt_sort 全部模板实例化）
```

- arch35 kernel 为同一编译单元（`inplace_index_add.cpp` 包含全部模板分支），18 个 dtype 组合编译通过即覆盖 `SimtComputeWarpDup` 的全部实例化（VAR_T × CAST_0~5 × WITH_ALPHA × IS_CONTIGUOUS）；
- 强制 touch 重编译后无新增告警（现存告警均为 op_host 侧历史告警，与本改动无关）。

## 7. 待办与调优建议

- [ ] **上板精度验证**：高重复度 case 下 fp32/fp16/bf16 与 golden 比对（关注 fp16/bf16 归约顺序变化带来的 ULP 差异）；
- [ ] **上板性能验证**：构造 `indices 重复度 > 10%` 的压测 case（如全同 index、单值占 50%+ 90% 两档），对比开关 `SIMT_DUP_PARALLEL_THRESHOLD` 前后的耗时；
- [ ] **阈值调优**：`SIMT_DUP_PARALLEL_THRESHOLD=0.1f` 为经验初值（maxScore 是 256 桶 hash 占比，对"少量值高重复"敏感、对"多值均匀重复"偏低，后者通常 maxScore < 0.01 不会进入排序路径，逻辑自洽）；若压测显示门槛偏高/偏低可直接调整常量；
- [ ] **极端倾斜场景观察**（可选）：`avgDup` 为均值指标，"单值巨重复 + 大量单次值"的倾斜分布下选档偏保守（参考实现的采样规则同样如此）；如成为瓶颈可评估引入 maxScore 参与选档或精确扫描 `uniqueIdCount` 取最大组。
