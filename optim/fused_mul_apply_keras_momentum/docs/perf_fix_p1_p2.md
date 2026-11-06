# FusedMulApplyKerasMomentum 性能优化修改说明（P1 + P2）

> 关联 Issue：https://gitcode.com/wangyueting/changwei_liuyi/issues/42
> （[性能问题][FusedMulApplyKerasMomentum] 单 case 性能不达标 9 条）
> 修改范围：`optim/fused_mul_apply_keras_momentum/`（arch35 / DAV_3510 RegBase 路线）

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
合入修复提交后：var/accum/x1 已强制 shape 全等，广播输入在 Tiling 阶段即被拒绝；NDDMA
路径仅作为防御分支保留，当前合法输入恒走 flat 快路径。

**正确性论证**：
- `PrecomputeStrides` 对非 1 维给出稠密 stride（`stride[d] = ∏_{j>d} s[j]`）；
- 输入在 `[axis, rank)` 各维均等于 `max_bro_shape` 时，`stride[axis] == inner_count`，且内维
  稠密，故 tile 覆盖的 `count = a_i_seg × inner_count` 个元素即 GM 上 `[off, off+count)` 连续区间；
- 非连续/广播输入（存在 `s[d]==1` 而 `max_bro[d]>1`，stride=0）不满足判定，走原 NDDMA 路径；
  合并修复后广播输入已在 Tiling 阶段拒绝，该分支仅作防御保留；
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
输出槽。同步从单 tile ~6 对事件降为 3 对（1×MTE2_V + 1×V_MTE3 + 1×跨 tile MTE3_MTE2），
`V_MTE2`（B0 复用 WAR）整类消除。

**新 buffer 布局（kPhysNodes 5 → 6，per_buf = (UB/6) & ~31 = 42,304B → 10,576 elem/tile）**：

| 槽位 | 角色 | dtype（fp16 路径） | dtype（fp32 路径） |
|---|---|---|---|
| B0 | x1 输入 staging → var' 输出 | half（全程单 dtype） | float |
| B1 | accum 输入 staging → accum' 输出 | half | float |
| B2 | var 输入 staging | half | float |
| B3 | 计算 temp0（grad_lr / var_f） | float | float |
| B4 | 计算 temp1（accum'） | float | float |
| B5 | 计算 temp2（fp32: momentum 标量预广播；fp16: Nesterov 临时量 accum'·mom−grad_lr） | float | float |

维持既有约束"**每 buffer 在 tile 内单一 dtype**"（Nesterov 跨 dtype 视图复用曾触发向量核
元素级寻址错乱，见 kernel.h 历史注释）；输出写入已消费完的 staging 槽（B0/B1），保持
h→h / f→f，不跨 dtype。

**单 tile 新流程**（对 fp32/fp16 × 标准/Nesterov 四条路径均适用）：

```
[若非首 tile] WaitFlag(MTE3_MTE2)          // CopyIn(i+1) 等 CopyOut(i) 读毕 B0/B1
CopyInBrc(x1→B0); CopyInBrc(accum→B1); CopyInBrc(var→B2)   // 批量下发（P2）
SetFlag/WaitFlag(MTE2_V)                    // 一次同步覆盖 3 次搬运
计算（temp B3/B4/B5，输出写回 B0/B1）       // 中间零同步（P2）
SetFlag/WaitFlag(V_MTE3)
CopyOutOne(var'←B0); CopyOutOne(accum'←B1)
[若非末 tile] SetFlag(MTE3_MTE2)
```

计算图（Nesterov 结合顺序对齐 TensorFlow，数学语义不变）：

- fp32 标准：`B0=-grad_lr（Muls×2原地）` → `B1=accum'=FusedMulAdd(B5,B0)` → `B0=var'=Add(B2,B1)`
- fp32 Nesterov：`B0=-grad_lr` → `B1=accum'=FusedMulAdd(B5,B0)` → `B0=MulAddDst(B5,B1)` →
  `B0=var'=Add(B2,B0)`（两级乘加均走 FMA，对齐 GPU FFMA）
- fp16 标准：`B3=Cast(B0)·x2·lr` → `B4=Cast(B1)·mom−B3` → `B3=Cast(B2)+B4` → `B0=Cast(B3)`,
  `B1=Cast(B4)`（B3 复用为 f→f，不跨 dtype）
- fp16 Nesterov：`B3=grad_lr` → `B4=accum'` → `B5=B4·mom−B3` → `B3=Cast(B2)+B5` →
  `B0=Cast(B3)`, `B1=Cast(B4)`

** hazard 核对**：
- CopyIn(i+1) 写 B0/B1/B2 vs CopyOut(i) 读 B0/B1 —— 由跨 tile `MTE3_MTE2` 覆盖（保留）；
- CopyIn(i+1) vs 计算(i)（读 B0/B1/B2）—— `V_MTE3` 先于 `MTE3`，`MTE3_MTE2` 传递保证；
- tile 内计算写 B0/B1 时其输入早已消费（V 队列程序序保证）。

### 3.3 常量与结构体变更清单

| 项 | 修改前 | 修改后 | 说明 |
|---|---|---|---|
| `kPhysNodes` | 5 | 6 | 新增独立 var staging；per_buf 50,784B→42,304B，tile 元素数 12,696→10,576（-17%） |
| `TilingData::input_contig` | — | 新增 int64_t | host 写、kernel 读；结构体变大 8B（tiling 缓冲 4096B 内，无影响） |
| 同步事件 | 4 类（MTE2_V / V_MTE2 / V_MTE3 / MTE3_MTE2） | 3 类（去掉 V_MTE2） | 单 tile 事件对 6→3 |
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
| flat 路径与 NDDMA 路径元素覆盖不一致 | 掩码判定条件即数学等价条件（§3.1 论证）；UT 增加掩码断言；广播输入 Tiling 拒绝回归 |
| buffer 重划引入读写竞争 | §3.2 hazard 核对表；保持"tile 内单 dtype"约束；计算序列与原实现逐操作等价 |
| kPhysNodes 变化导致 UB 越界 | per_buf 由 host 与 kernel 同一公式下发；6×42,304 = 253,824 ≤ 253,952 |
| 精度回归 | 计算指令与顺序不变（仅目的 buffer 变化），fp16 升降精度策略不变 |

**验证计划**：
1. host 侧 tiling UT（`test_fused_mul_apply_keras_momentum_tiling.cpp`）扩展：
   同 shape 输入断言 `input_contig == 0b111`；广播输入 Tiling 拒绝；`CalcContigMask` 纯函数负例
   （broadcast 维不置位）；合并后 Fmakm 相关 41 个 UT 全部通过（tiling 34 + infershape 7）；
2. 编译验证（cmake 目标含本算子 host/kernel）；
3. 上板按 Issue 复现命令复测 9 条性能用例 + 全量 337 条精度/性能回归（CI）。

## 6. 明确不做（后续 PR）

- **P3**：计算改 `asc_vf_call` 融合链（对齐现行 broadcast 范式规范与 adam 参考实现），
  消除高层 API 的多遍 UB 往返；
- **P4**：小 shape 多核细切（`total_tiles < num_cores` 时沿内维再切）；
- 范式层面迁移（Elewise+Stateful 重写）——待 P1+P2+P3 数据出来后评估必要性。
