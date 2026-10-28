# FusedMulApplyKerasMomentum 性能优化修改说明（P1 + P2）

> 关联 Issue：https://gitcode.com/wangyueting/changwei_liuyi/issues/42
> （[性能问题][FusedMulApplyKerasMomentum] 单 case 性能不达标 9 条）
> 修改范围：`optim/fused_mul_apply_keras_momentum/`（arch35 / DAV_3510 RegBase 路线）
>
> **修订记录（v2）**：P1 性能优化实测有效（大 shape 用例 10~20 倍提升），但
> `FusedMulApplyKerasMomentum_L1_accuracy_perf_d_b_572` 出现**偶发精度问题**。
> 根因定位与同步机制修复见 §7（P2 的同步由三对 SetFlag/WaitFlag 事件对改为
> 范式统一的 Mutex 临界区）；kernel 仿真 UT（tikicpulib / dav_3510 指令级仿真）
> 8 用例全绿作为回归防线。
> **修订记录（v2.1 / P2.5）**：Mutex 后 572 已修复，但 `case00031` 仍偶发
> 仅 output0(var) 精度失败（错误元素离散）——V 段内部"末尾写入未完成即释放"
> 窗口，见 §8：V 段末尾追加 `PipeBarrier<PIPE_V>` 强制排空后再释放 mutex。
> 结构性方案（P3：asc_vf_call 融合计算）后续独立提交。
> **修订记录（v2.2 / P2.6）**：P2.5 后 case00031 仍偶发失败（错误离散、
> **首错靠后**、仅 output0）——缺口不在 V 段而在 **MTE2 段**：scalar 预发深度
> 建立后，`Unlock<PIPE_MTE2>` 的完成可先于 copyin 数据写入 UB（尤其最后下发
> 的 B_VAR/var 输入），下一轮 V 段读到 stale var → 仅 var' 被污染；首错靠后
> 对应预发深度需数个 tile 才建立。修复：三段临界区尾部对称加
> `PipeBarrier<PIPE_ALL>`（V 段的 PIPE_V 升级为 PIPE_ALL），数据落地后才
> 释放 mutex，scalar 预发深度节流到单段内，见 §8.5。
> **修订记录（v3 / P3，同步结构终版）**：P2.6 的每 tile 3 次 `PIPE_ALL` 全
> 流水排空**性能不可接受**（评审否决）；且 P2.5 实测发现 `PipeBarrier<PIPE_V>`
> 在 3510 上是 NO-OP（kernel_reg.h 的 `pipe != PIPE_V` 守卫）——手工屏障/
> 事件对/互斥三 Primitive 逐个试错的路线终止。**P3 改为对齐已交付上架的同族
> 算子 `fused_mul_apply_momentum_extern`（CANN 内置）的 TQue 队列化数据流**：
> 输入 3×VECIN / 输出 2×VECOUT 分队列 + 3 计算 temp，同步全部由框架托管的
> Alloc/EnQue/DeQue/Free 内建事件承担，MTE2/MTE3 不再共享任何 buffer——
> 两代手工同步的问题类别从结构上消除，无 Mutex、无任何屏障。见 §9。
> **修订记录（v3.1 / 归因修正）**：经复核确认 **case00031 的精度问题为存量
> 问题**——优化前的原始代码（master）同样偶发失败，并非本次性能优化引入。
> §8 的失败签名（仅 output0、错误离散、首错靠后、偶发）与原始代码自身的
> 结构缺陷吻合：原实现 var' 在 Nesterov 链末写入 **MTE2 共享的 staging 槽
> （B2）**，正是 P3 分队列消除的暴露面。P3 因此兼具双重定位：本 PR 的同步
> 结构终版 + 存量问题的**候选修复**（以上板验证为准）；若上板仍复现，存量
> 问题另行提单跟踪，不在本 PR 范围。572 回归修复（v2 Mutex 上板确认）不受
> 归因修正影响，P3 以更强机制覆盖同一问题。

---

## 1. 背景与问题

CI（golden/cann/ttk 版本 20260924，通路 geir，Ascend950PR，36 AIV）上报 9 条性能不达标用例，
判据为 `gpu/npu < 带宽折算（单case）= 0.185`：

| 用例 | dtype | shape | 元素数 | npu(us) | gpu(us) | gpu/npu |
|---|---|---|---|---|---|---|
| L0_009 / L1_043 | fp16 | (7,3,2,4,4,5,2,2) | 13,440 | ~36 | ~3.6 | 0.10 |
| L0_038 / L1_156 | fp32 | (2,2,589279,2,2,2,2,2) | 75.4M | ~28,800 | ~2,700 | 0.09 |
| L1_069 | fp32 | (669715,2,2,2,2,2) | 21.4M | 8,328 | 618 | 0.074 |
| L1_086 | fp32 | (2,2,9054,2,2,2,2,2) | 1.16M | 704 | 9.95 | 0.014 |
| L1_144 | fp32 | (4,128,2,2,4,2,15) | 245,760 | 33 | 4.1 | 0.125 |
| L1_483 | fp32 | (3,1397,3,3,3,3,3) | 3.06M | 104 | 11 | 0.106 |
| L1_572 | fp32 | (1438282,2,2,2,2,2) | 46.0M | 17,670 | 1,880 | 0.106 |

## 2. 根因分析

按 950PR 平台参数（UB 253,952B/核、HBM 持续带宽 ~1.5TB/s）复现 tiling 切分逻辑
（per_buf = (UB/5) & ~31 = 50,784B → 12,696 elem/tile），逐用例拟合得到：

**每 tile 耗时 ≈ 18us 基线 + 0.13us × 每 tile NDDMA 指令数**（9 用例全部吻合）。

### 根因 1（主因）：RANK_8 走分段 NDDMA，CopyIn 粒度坍缩至 128B/条

失败用例 rank 6~8 全部落入 `RANK_8` 模板，`CopyInBrc` 走 `RANK > kMaxNdDim(5)` 的分段分支：
NDDMA 只覆盖最内 5 维（这些 shape 末维均为 2 → **每条指令仅 32 元素/128B**），split 轴由
`nddmaOuterIters_` 软件循环驱动 → **每个输入每 tile 下发 a_i≈396 条 128B NDDMA**，
3 输入共 ~1,188 条/tile。

而本算子约束 var/accum/x1 同 shape、同连续布局（README 约束：不支持非连续 Tensor），每个 tile
的 ~50KB 数据在 GM 是**一整段连续内存**——396 条描述符等价于 1 条 flat 搬运（CopyOut 侧本来就是
单条 `DataCopyPad`）。大 shape 用例与带宽理论值差距 25~40 倍，全部由此解释。

### 根因 2：tile 内零流水 + 跨 tile 串行

- 现实现为 CopyIn→计算→CopyIn→计算→…→CopyOut 的全串行链，每个 CopyIn 后跟一对
  `SetFlag/WaitFlag(MTE2_V)`，每次 B0 复用前还有 `V_MTE2` WAR 同步，单 tile 约 6 对事件同步；
- 3 个输入不能合并下发（共用单块 staging buffer B0）；
- fp16 路径 Cast/Muls/Sub/Add 共 8 遍 UB 往返（本修改不改计算指令组织，属后续 P3 范畴）。

### 根因 3：小 shape 多核利用率低（本次不修，记录为 P4）

L0_009/L1_043 仅切出 2 个 tile（36 核只用 2 核）；L1_144 仅 20 tile。`MultiCoreSplit` 只按
tile 均分，不为填满核而细切。

## 3. 修改内容

### 3.1 P1 —— 连续输入 flat 搬运快路径

**思路**：tiling 阶段预判每个张量输入在 tile 覆盖域 `[split_axis, rank)` 内是否与
`max_bro_shape` 完全一致（即无 broadcast、按 `PrecomputeStrides` 的稠密布局），一致则该输入
每个 tile 的数据在 GM 连续，kernel 侧用**单条 `DataCopyPad`（blockLen = count × sizeof(T)）**
替代整段 NDDMA（含分段循环）。NDDMA 路径完整保留，作为真 broadcast/stride 输入的回退。

**正确性论证**：
- `PrecomputeStrides` 对非 1 维给出稠密 stride（`stride[d] = ∏_{j>d} s[j]`）；
- 输入在 `[axis, rank)` 各维均等于 `max_bro_shape` 时，`stride[axis] == inner_count`，且内维
  稠密，故 tile 覆盖的 `count = a_i_seg × inner_count` 个元素即 GM 上 `[off, off+count)` 连续区间；
- 非连续/广播输入（存在 `s[d]==1` 而 `max_bro[d]>1`，stride=0）不满足判定，走原 NDDMA 路径，
  行为与修改前完全一致；
- 本算子交付约束（var/accum/x1 同 shape、连续）下 3 个张量输入恒命中快路径。

**改动点**：
| 文件 | 改动 |
|---|---|
| `op_kernel/arch35/fused_mul_apply_keras_momentum_tiling_struct.h` | TilingData 新增 `int64_t input_contig`（tensor 槽位 bitmask：bit0=var, bit1=accum, bit2=x1） |
| `op_host/arch35/fused_mul_apply_keras_momentum_tiling_arch35.h/.cpp` | 新增纯函数 `CalcContigMask()`；`DoTilingAndSet` 在切分后计算并下发掩码 |
| `op_kernel/arch35/fused_mul_apply_keras_momentum_kernel.h` | `CopyInBrc` 新增 `count` 形参；命中掩码位时走 flat `DataCopyPad`（对齐 CopyOut/LoadScalars 的既有用法），否则走原 NDDMA |

### 3.2 P2 —— 批量 CopyIn + buffer 角色重划 + 同步精简

**思路**：把"单块 B0 轮流 staging"改为"三块独立输入 staging"，使 3 个 CopyIn 可以一次性
连续下发（MTE2 队列内自动串行，无需中间同步）；计算结果写入独立 temp，最后统一 Cast/写回
输出槽。同步采用范式统一的 Mutex 三段临界区（v2，见 §7），四类跨流水线依赖全部
由单一 mutexId 互斥直接覆盖（初版为三对事件对，其中 V→MTE2 WAR 仅靠传递链覆盖，
为 572 偶发精度问题根因，已修复）。

**新 buffer 布局（kPhysNodes 5 → 6，per_buf = (UB/6) & ~31 = 42,304B → 10,576 elem/tile）**：

| 槽位 | 角色 | dtype（fp16 路径） | dtype（fp32 路径） |
|---|---|---|---|
| B0 | x1 输入 staging → var' 输出 | half（全程单 dtype） | float |
| B1 | accum 输入 staging → accum' 输出 | half | float |
| B2 | var 输入 staging | half | float |
| B3 | 计算 temp0（grad_lr / var_f） | float | float |
| B4 | 计算 temp1（accum'） | float | float |
| B5 | 计算 temp2（仅 fp16 Nesterov 需要 var_f） | float | — |

维持既有约束"**每 buffer 在 tile 内单一 dtype**"（Nesterov 跨 dtype 视图复用曾触发向量核
元素级寻址错乱，见 kernel.h 历史注释）；输出写入已消费完的 staging 槽（B0/B1），保持
h→h / f→f，不跨 dtype。

**单 tile 新流程**（对 fp32/fp16 × 标准/Nesterov 四条路径均适用，v2 改为 Mutex 三段临界区）：

```
Mutex::Lock<PIPE_MTE2>
  CopyInBrc(x1→B0); CopyInBrc(accum→B1); CopyInBrc(var→B2)   // 批量下发（P2）
Mutex::Unlock<PIPE_MTE2>
Mutex::Lock<PIPE_V>
  计算（temp B3/B4/B5，输出写回 B0/B1）                       // 中间零同步（P2）
Mutex::Unlock<PIPE_V>
Mutex::Lock<PIPE_MTE3>
  CopyOutOne(var'←B0/B4); CopyOutOne(accum'←B1)
Mutex::Unlock<PIPE_MTE3>
```

单个 `mutexId`（Process 开头 `AllocMutexID`、循环后 `ReleaseMutexID`）串行化三段访问，
四类跨流水线依赖——MTE2→V RAW、V→MTE3 RAW、**V→MTE2 WAR、跨迭代 MTE3→MTE2
WAR**——全部由互斥直接覆盖。

计算图（操作序列与原实现等价，仅 buffer 指向变化，数学语义不变）：

- fp32 标准：`B0=grad_lr（Muls×2原地）` → `B1=accum'（Muls+Sub）` → `B3=var'=Add(B2,B1)`
- fp32 Nesterov：`B0=grad_lr` → `B1=accum'` → `B3=accum'·mom` → `B4=var'=Sub(Add(B2,B3),B0)`
- fp16 标准：`B3=Cast(B0)·x2·lr` → `B4=Cast(B1)·mom−B3` → `B3=Cast(B2)+B4` → `B0=Cast(B3)`,
  `B1=Cast(B4)`（B3 复用为 f→f，不跨 dtype）
- fp16 Nesterov：`B3=grad_lr` → `B4=accum'` → `B5=Cast(B2)−B3` → `B3=B4·mom` → `B5+=B3` →
  `B0=Cast(B5)`, `B1=Cast(B4)`

** hazard 核对**（Mutex 单 id 串行化后全部为直接互斥）：
- CopyIn(i+1) 写 B0/B1/B2 vs CopyOut(i) 读 B0/B1 —— 下轮 MTE2 临界区等本轮 MTE3 临界区释放；
- CopyIn(i+1) vs 计算(i)（读 B0/B1/B2）—— 下轮 MTE2 临界区等本轮 V 临界区释放（互斥天然覆盖，
  不依赖任何传递链）；
- 计算(i) 读 B0/B1/B2 vs CopyIn(i) —— V 临界区后于本轮 MTE2 临界区。
- tile 内计算写 B0/B1 时其输入早已消费（V 队列程序序保证）。

### 3.3 常量与结构体变更清单

| 项 | 修改前 | 修改后 | 说明 |
|---|---|---|---|
| `kPhysNodes` | 5 | 6 | 新增独立 var staging；per_buf 50,784B→42,304B，tile 元素数 12,696→10,576（-17%） |
| `TilingData::input_contig` | — | 新增 int64_t | host 写、kernel 读；结构体变大 8B（tiling 缓冲 4096B 内，无影响） |
| 同步机制 | 4 类事件对（6 对/ tile） | Mutex 三段临界区（范式统一机制，禁用事件对混用） | 四类跨流水线依赖直接互斥 |
| 每 tile 搬运指令（连续输入） | 3×a_i 条 NDDMA + 2 条 DataCopyPad | 3 + 2 条 DataCopyPad | 大 shape 下 NDDMA 数从 ~1,188 → 0 |

**兼容性**：TilingKey 分档（RANK_4/RANK_8）、dtype、注册结构、op_graph、精读路径均不变；
host 与 kernel 共用 `tiling_struct.h`，两侧同步重编译，无存量 tiling 数据兼容问题
（run 包整包替换）。

## 4. 预期收益（估算）

带宽模型：traffic = 5 × N × dtype（读 3 写 2），HBM 1.5TB/s + 读写争用系数 0.3；
per-tile 开销按 flat 搬运后 ~5-8us（3 对同步 + 指令下发）估：

| 用例 | 现实测 | 理想带宽界 | 修改后预估 | 预估 gpu/npu |
|---|---|---|---|---|
| L0_038/L1_156 | 28.8ms | ~0.9-1.3ms | ~1.5-2.5ms | ~1.1-1.8 ✅ |
| L1_069 | 8.3ms | ~0.3-0.4ms | ~0.5-0.8ms | ~0.8-1.2 ✅ |
| L1_086 | 704us | ~15-30us | ~40-80us | ~0.1-0.2（临界） |
| L1_483 | 104us | ~10-60us | ~50-60us | ~0.2（临界） |
| L1_572 | 17.7ms | ~0.6-0.9ms | ~1.0-1.6ms | ~1.2-1.9 ✅ |
| L0_009/L1_043 | 36us | launch 界 ~2-7us | ~15-25us（多核利用率未修） | ~0.15-0.24（临界） |
| L1_144 | 33us | ~2.4us | ~15-20us | ~0.2-0.27（临界） |

大 shape 用例（占失败权重大头）预计稳定达标；小 shape / 中等 shape 处于临界区，
需 P3（asc_vf_call 融合计算，消除 8 遍 UB 往返）与 P4（小 shape 细切填满核）收尾。

## 5. 风险与验证

| 风险 | 缓解 |
|---|---|
| flat 路径与 NDDMA 路径元素覆盖不一致 | 掩码判定条件即数学等价条件（§3.1 论证）；UT 增加掩码断言；广播输入走原路径回归 |
| buffer 重划引入读写竞争 | §3.2 hazard 核对表（Mutex 直接互斥）；保持"tile 内单 dtype"约束；计算序列与原实现逐操作等价；偶发竞争场景由 §7 根因分析覆盖并已改 Mutex |
| kPhysNodes 变化导致 UB 越界 | per_buf 由 host 与 kernel 同一公式下发；6×42,304 = 253,824 ≤ 253,952 |
| 精度回归 | 计算指令与顺序不变（仅目的 buffer 变化），fp16 升降精度策略不变 |

**验证计划**：
1. host 侧 tiling UT（`test_fused_mul_apply_keras_momentum_tiling.cpp`）扩展：
   同 shape 输入断言 `input_contig == 0b111`；`CalcContigMask` 纯函数负例（broadcast 维不置位）；
   既有 17 个用例全部保持通过；
2. kernel 仿真 UT（`tests/ut/op_kernel/test_fused_mul_apply_keras_momentum.cpp`，tikicpulib /
   dav_3510 指令级仿真，fork 多进程模拟多核）：8 用例（572 同构 36 核 / 单核多 tile /
   非对齐几何 ×2 / RANK_4 尾块 / 标准多 tile / NDDMA 回退 / 单 tile 基线）逐位比对全绿，
   见 §7.5；
3. 编译验证（ascend950 host UT + kernel 二进制，RANK_4/RANK_8 两档）；
4. 上板：572 反复复跑（原偶发场景）+ 按 Issue 复现命令复测 9 条性能用例 + 全量 337 条
   精度/性能回归（CI）。

## 6. 明确不做（后续 PR）

- **P3**：计算改 `asc_vf_call` 融合链（对齐现行 broadcast 范式规范与 adam 参考实现），
  消除高层 API 的多遍 UB 往返；
- **P4**：小 shape 多核细切（`total_tiles < num_cores` 时沿内维再切）；
- 范式层面迁移（Elewise+Stateful 重写）——待 P1+P2+P3 数据出来后评估必要性。

## 7. L1_572 偶发精度问题：根因与修复（v2）

### 7.1 现象

P1+P2 上板后性能大幅提升，但 `FusedMulApplyKerasMomentum_L1_accuracy_perf_d_b_572`
（fp32 + Nesterov，静态 shape `(1438282,2,2,2,2,2)`，4359 tile / 36 核，每核 121 tile）
出现**偶发**（非必现）精度失败。该组合是全用例集中唯一"Nesterov × 高 tile 数"的用例
（同为 Nesterov 的 483 每核仅 ~3 tile、009/043 每核 1 tile，均通过）。

### 7.2 排除项（证据链）

| 验证项 | 方法 | 结论 |
|---|---|---|
| 数学语义 | 与 golden/TF 逐操作比对（运算顺序逐条一致） | 排除 |
| tiling 几何 | 全用例 tiling 复算：tile 覆盖无重叠/遗漏/越界 | 排除 |
| CANN API 约束 | blockLen 上限/整除、TBuf 32B 紧密分配（6×42304=253,824≤UB）、事件 API 语义 | 排除 |
| 逻辑/数据摆放 | **dav_3510 指令级仿真（tikicpulib）**：572 精确复现（46M 元素、36 核、4359 tile）逐位一致（maxDiff=0）；非对齐几何 / a_o=1 / NDDMA 回退 / 单核多 tile 等 8 用例全绿 | 排除 |
| 对齐 | 静态 shape 下所有 blockLen（42240B/18176B）与 GM 偏移均 32B 对齐；且对齐类问题应为确定性必现 | 排除 |

**偶发 + 仿真全绿 → 硬件级时序竞争**。

### 7.3 根因

初版 P2 用三对 `SetFlag/WaitFlag` 事件对做 tile 内同步。按四类跨流水线依赖审计：

| 依赖 | 方向 | 初版覆盖方式 |
|---|---|---|
| MTE2→V RAW | CopyIn 写 → 计算读 | 直接（MTE2_V 事件对）✓ |
| V→MTE3 RAW | 计算写 → CopyOut 读 | 直接（V_MTE3 事件对）✓ |
| **V→MTE2 WAR** | **计算(i) 读 staging → CopyIn(i+1) 覆写 staging** | **仅传递：V_MTE3 → MTE3 → MTE3_MTE2 两级链** ✗ |
| MTE3→MTE2 WAR（跨迭代） | CopyOut(i) 读 B0/B1 → CopyIn(i+1) 覆写 | 直接（MTE3_MTE2）✓ |

第三类的传递依赖在 3510 的分裂矢量流水（`IsSplitVectorPipe`，V/MTE2/MTE3 分裂 +
OoO 双发射）下存在时序边界：`copyin(i+1)` 对 staging（B0/B1/B2）的覆写与
`compute(i)` 的读取之间偶发竞争 → 输出被旧/新数据混杂污染。原实现虽结构相同，
但其 tile 内串行设计在每次 CopyIn 前都有**直接的 V_MTE2 等待**（B0 轮流 staging 的
WAR 保护），恰好逐点覆盖了该竞争——P2 删除这些事件对后缺口暴露。失败概率与
tile 迭代次数成正比（572 每核 121 次迭代 × 36 核），与"Nesterov × 高 tile 数
唯一失败"的现象吻合。

现行 broadcast 范式规范（`broadcast-standard-kernel-template.md` §7）已明令弃用
事件对、统一改用 Mutex 临界区，其原文即指出 Mutex"四类依赖一次性覆盖……避免
WAR 场景下 SetFlag/WaitFlag 首/末轮跳过条件的心智负担"——本问题正是该规范
针对的失效模式。

### 7.4 修复

`Process`/`ProcessTile` 的同步改为范式统一的 **Mutex 三段临界区**（见 §3.2 v2 流程）：
MTE2（批量 CopyIn）/ V（计算）/ MTE3（CopyOut）各一段，共用一个 `mutexId`。
下一轮 MTE2 临界区须等本轮 V 与 MTE3 临界区释放同一 mutex 后才能进入——
V→MTE2 WAR 与跨迭代 MTE3→MTE2 WAR 从"传递覆盖"变为"互斥直接覆盖"，
不再存在任何传递链。与 adam 参考实现及现行规范一致；同一 kernel 内不混用
事件对与 Mutex。

性能影响：临界区数量与原事件对数量同级（3 段 vs 3 对），tile 级流水结构不变，
P1 的 flat 搬运收益完整保留。

### 7.5 验证

- kernel 仿真 UT（`tests/ut/op_kernel/test_fused_mul_apply_keras_momentum.cpp`，
  tikicpulib / dav_3510 指令级仿真，fork 多进程模拟多核 + 共享内存 GM）：
  8 用例全绿，含 572 同构 36 核用例、非对齐几何、a_o=1 单 tile、NDDMA 回退、
  单核 67 tile 跨 tile 复用——逐位一致（maxDiff=0）；
- ascend950 kernel 二进制编译通过（RANK_4/RANK_8 两档 TilingKey）；
- 上板：572 反复复跑（原偶发场景）+ 9 条性能用例复测 + 全量精度回归。

## 8. case00031 偶发精度问题：根因与 P2.5 修复

> **归因修正（v3.1）**：后续复核确认该问题为**存量问题**——优化前的原始
> 代码（master）同样偶发失败，非本次性能优化引入。本节的分析过程保留（对
> 3510 分裂流水 hazard 家族的机理梳理仍然有效），但分析对象修正为**原始代码
> 自身的同步结构缺陷**：原实现 var' 于 Nesterov 链末写入 MTE2 共享的 staging
> 槽（B2），配合 scalar 预发深度建立后的解锁/数据落地时序，构成"仅 output0、
> 离散、首错靠后、偶发"的失败签名。P3（§9）的输入/输出分队列恰好消除该
> 暴露面——因此 P3 同时是存量问题的**候选修复**（待上板验证；若仍复现则
> 另行提单，基于 P3 合入后的新结构修复，与本 PR 无代码冲突）。

### 8.1 现象

Mutex 修复（§7）后 572 已通过，但本地用例集 `case00031`（fp32 + Nesterov，
shape `(6,6,6,6,6,6,6,6)`，tiling：split=dim2、**a_i=1**、a_o=6、count=7776、
216 tile / 36 核）仍偶发精度失败：**仅 output0(var) 失败，output1(accum) 通过**，
错误元素**离散分布**、无规律。（572 当时的失败同样是 output0-only——两案同源。）

### 8.2 根因：V 段内部的"末尾写入未完成即释放"窗口

Mutex 覆盖了 MTE2/V/MTE3 **三段之间**的交接，但 V 段**内部**存在 Mutex 管不到的
边界：`Unlock<PIPE_V>` 在 V 队列上排在计算指令之后，但在 3510 分裂矢量流水
（V0/V1 双发射）下，unlock 指令的完成可能**先于末尾 VF 计算指令的 UB 写入真正
落地**——MTE3 段提前获准进入，CopyOut 读到半写完的输出 buffer。

证据链（与观测逐项吻合）：

| 观测 | 解释 |
|---|---|
| 仅 output0(var) 失败 | fp32-Nesterov 中 accum'(B_ACCUM) 在链的第 3-4 个操作写完；var'(B_T1) 由**最后两个操作**（Add/Sub(b4)）写入——末尾窗口只咬最后写入的输出槽 |
| 错误元素离散分布 | 读到的是 VF 指令执行中途的快照——VF 按 lane 交错写元素，半新半旧 → 散点（572 修复前 v1 的 0~18 连续段是另一变体：跨流水线 DMA 竞争，已由 Mutex 关闭） |
| 572 修复后 case00031 仍失败 | Mutex 关闭跨段交接；段内窗口仍在 |
| case00031（a_i=1、count=7776）中招 | 小 tile → V 段短 → 末尾窗口占比大；216 tile × 36 核提供大量窗口 |

与已验证参考的差异：adam 参考实现的关键计算是**单条 `asc_vf_call` 融合指令**
（单条指令的 retire 是原子的），本算子保留的 7 条高层 API 指令链是多指令
retire 窗口的暴露源。

### 8.3 修复（P2.5）

V 段末尾、`Unlock<PIPE_V>` 之前插入 `AscendC::PipeBarrier<PIPE_V>()`：强制本核
V 流水（含分裂子流水）**真正排空**后才释放 mutex，MTE3 段只能在计算数据全部
落地后进入。机制先例：本算子 LoadScalars 的 `PipeBarrier<PIPE_ALL>`（标量读取前
等 MTE2 完成，生产验证有效）。结构性方案（P3：计算改 `asc_vf_call` 融合链，
对齐 adam 参考实现的单指令 retire 语义，同时减少 UB 往返）作为后续独立提交。

### 8.4 P2.5 后复测与根因修正（P2.6）

P2.5 上板后 case00031 **仍有偶发失败**：仅 output0(var)、错误离散、**首处错误
位于张量很靠后位置**。两点根因修正：

1. **P2.5 实际未生效**：3510 的 `PipeBarrierImpl`（kernel_reg.h）对 `PIPE_V` 有
   `if constexpr (pipe != PIPE_V)` 守卫——**`PipeBarrier<PIPE_V>` 在 3510 上是
   NO-OP**，不产生任何屏障指令；
2. 缺口主体在 **MTE2 段**而非 V 段：scalar 指令流远快于流水线执行，会**预发**
   后续段指令；预发深度需若干 tile 迭代建立——**首错靠后**正对应窗口随预发深度
   建立而张开。分裂 MTE2 流水下 `Unlock<PIPE_MTE2>`（rls_buf）的完成可**先于
   copyin 数据写入 UB**——三输入中 **B_VAR（var 输入）最后下发**，最可能仍在途，
   下一轮 V 段随即读到 stale 的 var 输入 → **仅 var' 被污染**（B_X1/B_ACCUM 先行
   下发、早已落地，grad_lr/accum' 正确）；DMA 落地为 32B burst 级、bank 交错 →
   部分落地呈**离散** stale 元素。

### 8.5 修复（P2.6）

三段临界区**之间**（Unlock 之后、下一段下发之前）插入
`AscendC::PipeBarrier<PIPE_ALL>()`：每段数据（MTE2 搬入 / V 计算 / MTE3 搬出）
**全部落地后才下发下一段指令**——scalar 预发深度被节流到单段内，从机制上消除
所有"解锁先于数据落地 / 预发越段"窗口，不依赖对单条 rls_buf 语义的假设。

实现要点：

- **必须用 `PIPE_ALL`**：`PIPE_V` 在 3510 上无屏障语义（见 §8.4）；`PIPE_ALL`
  先例为本算子 LoadScalars 的生产验证用法；
- 屏障置于临界区**外**（段间），保持 get_buf/rls_buf 指令对相邻；
- **`#ifndef __CCE_KT_TEST__` 守卫**：TmSim 的 scalar 模型不支持在 tile 循环内
  执行 `pipe_barrier(PIPE_ALL)`（实测 scalar_pv unknown-instr 级联报错）。
  CPU 仿真为串行执行、本无时序竞争，屏障在仿真路径跳过不损失逻辑验证覆盖；
  NPU 生产路径（ccec 编译，无 `__CCE_KT_TEST__`）完整保留屏障。

### 8.6 验证

- kernel 仿真 UT 8 用例全绿（dav_3510 指令级仿真，逐位一致 maxDiff=0；需在
  **干净构建目录**运行——曾被 pre-push 门禁用不同 CANN 路径重配置污染，导致
  TmSim 模型错配、与代码无关的全量报错，已定位并清理）；
- ascend950 kernel 二进制编译通过（屏障按 NPU 路径编译）；
- 待上板：case00031 × N 次复跑（原偶发场景）+ 572 回归 + 9 条性能用例
  （确认段间屏障无性能回退）+ 全量回归。

## 9. P3：TQue 队列化数据流（同步结构终版）

### 9.1 决策

P2.6 的每 tile 3 次 `PipeBarrier<PIPE_ALL>` 虽在机制上完备，但全流水排空使
scalar 无法预发、三段完全串行——性能不可接受（评审否决）。同时复盘三代手工
同步的教训：

| 代 | Primitive | 结果 |
|---|---|---|
| v1 | SetFlag/WaitFlag 事件对 | 572 跨 tile MTE3→MTE2 DMA 竞争（0~18 连续段） |
| v2 | Mutex 临界区 | 572 修复；case00031 仍偶发（仅 output0、离散、首错靠后） |
| v2.5/P2.6 | +PipeBarrier（PIPE_V 是 NO-OP → PIPE_ALL） | 机制完备但性能否决 |

手工拼装 Primitive 逐个试错的成本已过高。**终版方案对齐已交付上架的同族算子
`fused_mul_apply_momentum_extern`（CANN 内置，同为 in-place 优化器、批量 flat
CopyIn、多 tile 循环、950PR）的 TQue 队列化数据流**——其同步为框架托管
（`AllocTensor/EnQue/DeQue/FreeTensor` 内建事件），经大规模生产验证。

### 9.2 结构

```
单 tile 流程（bufferNumber=1，串行；同步全框架托管）：
  CopyIn:  3×VECIN AllocTensor → flat/NDDMA 搬运 → EnQue ×3        [MTE2→V 事件]
  Compute: 3×DeQue（等数据落地）→ 计算 → 2×VECOUT Alloc/EnQue
           → 3×输入 FreeTensor                                    [V→MTE3 事件]
  CopyOut: 2×VECOUT DeQue（等数据落地）→ DataCopyPad 写回 → FreeTensor
```

关键性质：

- **输入（VECIN）/输出（VECOUT）分队列**：MTE2 只写输入队列 buffer、MTE3 只读
  输出队列 buffer——**两类流水不共享任何 UB buffer**。v1 的 MTE3→MTE2 跨 tile
  竞争（共享 staging/输出槽）与 v2 的输出槽竞争类别从结构上消除；
- 四类跨流水线依赖全部由队列事件逐 buffer 覆盖：EnQue→DeQue（MTE2→V RAW /
  V→MTE3 RAW）、FreeTensor→下次 AllocTensor（跨 tile WAR）；
- dtype 分域保持：输入/输出队列 buffer 恒 T，temp 恒 float（fp16 视图）——
  不出现跨 float/half 视图复用；
- 无 Mutex、无手工事件对、无任何 PipeBarrier。

### 9.3 UB 预算

标量 buffer 96B（3 标量 × 32B 对齐槽）先分配，其余按 kPhysNodes=8 等分
（3 输入队列 + 2 输出队列 + 3 temp）：

- `per_buf_bytes = ((UB − 96) / 8) & ~31` = 31,712B → count ≤ 7,928 元素/tile
  （FP32 口径），host 与 kernel 同公式下发；
- 8 × 31,712 + 96 = 253,792 ≤ 253,952，总占用不超 UB。

tile 元素数较 P2 布局（10,576）缩小 ~25%，tile 数相应增加；单 tile 无任何手工
同步开销，P1 flat 搬运收益完整保留。后续如需进一步提升，可将队列
`bufferNumber` 提到 2（框架原生双缓冲，CopyIn(i+1) 与 Compute(i) 重叠）——
框架托管路径上的标准优化，另行评估。

### 9.4 验证

- kernel 仿真 UT 8 用例（含 572 同构 36 核 / 非对齐几何 / NDDMA 回退 /
  a_o=1 / RANK_4 尾块）全绿，逐位一致（maxDiff=0）——TQue 在 tikicpulib
  仿真器原生支持（momentum_extern 的 kernel UT 同机制），无需任何
  `__CCE_KT_TEST__` 守卫，仿真覆盖完整同步路径；
- ascend950 kernel 二进制编译通过（RANK_4/RANK_8 两档 TilingKey）；
- tiling UT（host 侧）不受影响——per_buf 公式变化自动生效；
- 待上板（人工验证，一次覆盖三项目标）：
  1. **性能**：9 条性能用例复测（tile 略小 count≤7928，确认 P1 收益无回退）；
  2. **572 回归**：反复复跑（P3 以分队列覆盖 v2 Mutex 已确认修复的问题）；
  3. **存量 case00031**（对照：原始代码偶发失败）：反复复跑——通过则
     确认 P3 顺带修复存量问题（issue 关联本 PR 关闭）；仍复现则另行提单，
     基于 P3 合入后的新结构修复。
