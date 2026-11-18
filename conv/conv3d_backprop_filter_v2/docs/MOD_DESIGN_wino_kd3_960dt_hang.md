# MOD_DESIGN: winograd kd=3 在 Ascend960DT 挂死修复（CrossCore flag 7 跨 mode 冲突）

- 分支：`zjh_dev1118`（HEAD `78b5dbb3cc`，含引入 commit `7748c85f59a3`）
- 问题单：SwinUnetr_ID4447_for_PyTorch 1p 训练挂死（debug40334156，AICORE TIMEOUT 507014）
- 模式：MOD（kernel 域为主，host 无改动）
- 日期：2026-11-18

---

## 1. 结论（根因定位）

**winograd kd=3 内核在 960DT 挂死的直接根因是：`CROSS_CORE_INTERLEAVE_MTE3_SYNC_FLAG`（mode 0）与
`CROSS_CORE_AIC2AIV_SEND_DN2NZ_FLAG`（mode 4）同用 flag 号 7。**

"同号不冲突"的假设只在 3510（950）上成立：3510 上 mode 4 走 `set_intra_block/wait_intra_block`
（block 内 AIC↔AIV FIFO，独立硬件 flag 空间），mode 0 走 FFTS（`ffts_cross_core_sync`），两套空间互不相干。
而 9201（960DT，本内核编译为 `MIX_AIC_1_1`）上 CrossCore 各 mode **共用同一 FFTS flag 空间**：

- `GetffstMsg(mode, flagId) = 0x1 + ((mode & 0x3) << 4) + ((flagId & 0xf) << 8)`——mode 字段仅 2 bit，
  **mode 4 与 mode 0 编码完全相同**（`4 & 0x3 == 0`）。参照同族松耦合架构 dav_c220 的实现：
  `NotifyEventImpl` 对所有 mode 一律 `ffts_cross_core_sync(pipe, GetffstMsg(modeId, flagId))`，
  `WaitEventImpl` 一律 `wait_flag_dev(flagId)`（mode 被忽略）。
- 官方文档口径：mode 4（INTRA_MODE）**仅 950 支持且要求 `KERNEL_TYPE_MIX_AIC_1_2`**；
  9201 本内核为 `MIX_AIC_1_1`（`conv3d_backprop_filter_v2_tiling_key.h`）。
- 旁证：conv2d_v2 在 9201 上使用 mode 4 时专门把 flag 步进从 16 改为 2
  （`conv/common/op_kernel/arch35/conv_util.h`：9201/9202 下 `VEC_NUM=1, VEC_ID_MAX=2`），说明 9201 的
  mode-4 flag 布局与 3510 完全不同、且与其它 mode 处于需统一规划的同一空间。

因此 9201 上 flag 7 被两套协议同时读写：

- DN2NZ 预转置队列（`conv_bp_wino_transdata.h`，**先执行**，Process 入口）：
  AIC `EnQue` set flag 7 → AIV `WaitData` wait flag 7；
- 尾轮交织写出屏障（`conv_bp_wino_inv_transform.h` TailInterleaveWrite，**后执行**）：
  AIV set flag 7（mode 0 全 AIV 屏障语义）→ AIV wait flag 7。

两套协议对同一 flag 的 set/wait 计数互相污染 → 硬件报
`subErrType 0x4 "The set and wait instructions do not match"`（AIC/AIV 多核同时上报）→
内核永不汇合 → 看门狗 507014。与训练现象（挂死 9 分钟后超时）和本机复现（winograd_1024 挂死 15+ 分钟）
完全吻合。

### 1.1 引入时间线（git 可复核）

| 时间 | commit | 事件 |
|------|--------|------|
| 07-25 | `7d01d17e5a` | winograd 初版：interleave flag = **11**（mode 0），DN2NZ = 7/8（mode 4）。不同号，950/960 均无冲突 |
| 11-13 | `7748c85f59a3` | 新增 kd 子轮 `SyncAll<false>` 屏障（内部占用 FFTS flag 11-14）→ 为避开 SyncAll 的 flag 11，把 interleave 从 11 **改到 7**，依据是"与 mode4 的 DN2NZ 同号不冲突"（仅 950 成立）→ **9201 冲突引入** |
| 同上 | 同上 | kd=3/hf32 门禁仅对 A6/960 放开（`IsSocVersion960()`），950 根本不会命中 kd=3 路径——commit 自述"Ascend950 验证通过"与合并代码矛盾，**该路径实际未在任何平台被验证过**，首次真实执行即 960DT 挂死 |

### 1.2 9201 视角的全量 flag 占用审计（修复依据）

把 mode 0 / mode 4 / SyncAll 投影到 9201 的同一 flag 空间后逐号核对（winograd 目录全量 grep）：

| flag | 使用方（协议） | 状态 |
|------|----------------|------|
| 0 | AIC MTE2 自同步（mode 0，GM2L1::WaitData 内嵌全核屏障） | 单协议，安全 |
| 1/2 | GM2L1 队列（mode 4，AIC/AIV 计数对称） | 安全 |
| 3/4 | UB2L1 队列（mode 4，空块核 NullHandshake 保对称） | 安全 |
| 5/6 | L0C2UB 逆变换队列（mode 4，C2V） | 安全 |
| **7** | **DN2NZ 队列（mode 4）+ interleave 屏障（mode 0）** | **冲突（本缺陷）** |
| 8 | DN2NZ 队列（mode 4） | 安全 |
| 9 | AIV trans end 自同步（mode 0） | 安全 |
| 10 | TRANS_END（mode 4） | 安全 |
| 11-14 | AscendC::SyncAll 内部保留 | 禁用业务复用 |
| 15 | kernel 入口 | 禁用 |

**0-14 已全部占用、无空闲号可换**——修复不能靠"换号"，必须改用不占业务 flag 的标准屏障原语。

### 1.3 为什么不是其它嫌疑

- **hf32 无关**：同步拓扑与 dtype/hf32 无关（E2 实验预期非触发条件）。
- **kd 子轮 SyncAll 本身**：`SyncAll<false>` 在 3510/9201 均使用保留 flag 11-14，与 winograd 0-10 无冲突；
  且所有核（含空块核）统一进入尾轮循环，参与数对称。
- **WinoIsValidD 分支不一致**：AIC/AIV 两侧对同一 segment 用同一谓词迭代，空转握手
  （NullGm2L1Handshake / AIV pad 区 WaitSlot+EnQue）显式保持"调用次数逐核相等"，注释与实现一致。
- **mode-4 队列本身**：dx 算子（`fecab671a2` 后）与 conv2d_v2 c04 均在 9201 上以 mode 4 + 小号 flag 生产可用，
  空块核空转握手保计数对称；除 flag 7 外无第二处跨 mode 同号。

---

## 2. 与原报告结论的差异（增量）

1. 报告第四节点到"set/wait 数量失配"，但未定位到具体冲突点；本设计定位到 **flag 7 双协议复用**这一
   具体 hunk（`conv_bp_wino_inv_transform.h` 的常量定义 + TailInterleaveWrite 两行同步）。
2. 报告第六节"回退 winograd 门禁回落 stream_k"的短期方案**不可行**：附录十已实测同 shape 在旧包
   stream_k（tilingKey=0）同样 set/wait mismatch，且 stream_k 的 kernel/tiling 代码在新老包之间无差异
   （7748c85f5 只动 winograd；960DT kb 条目不含该 shape）——回退只会把"挂死 9 分钟"换成"秒级 trap"，
   训练同样不可用。**唯一有效路径是修 kernel。**
3. commit"950 验证通过"与合并后的门禁（kd=3/hf32 仅 960 放开）矛盾：950 无法命中 kd=3 路径，
   该路径首次真实执行即失败。此点解释了"为何 950 验证没有拦截"。

---

## 3. 修改方案

### 3.1 R1（主修复）：用标准 AIV-only 屏障替换 flag 7 自定义屏障

**文件**：`op_kernel/arch35/conv3d_backprop/winograd/conv_bp_wino_inv_transform.h`

改动 1：删除（或标注废弃）常量与注释 L26-29：

```cpp
// 删除：
static constexpr uint8_t CROSS_CORE_INTERLEAVE_MTE3_SYNC_FLAG = 7;
```

改动 2：`TailInterleaveWrite` 开头的两行 CrossCore 同步（L194-195）替换为：

```cpp
// 原 flag7(mode0) 屏障在 9201(960)上与 DN2NZ 队列 mode4 flag7 冲突: 9201 各 mode 共用同一 FFTS
// flag 空间(GetffstMsg mode 字段仅 2bit, mode4&0x3==mode0), 同号即同一 flag, 两套协议计数互相
// 污染 → set/wait mismatch 挂死; 且本 kernel 0-14 号已全部占用, 无空闲号可换。
// 改用标准 AIV-only 全核屏障: PipeBarrier 排空本核全部流水(含 MTE3), SyncAll<true>(内部保留
// flag 14)汇合所有 AIV。语义为原屏障(本核 MTE3 完成且全 AIV 汇合后才放行 MTE2)的严格超集,
// 不占用任何业务 flag, 950/960 语义一致。
// kd>1 时前置 PipeBarrier+SyncAll<false> 已提供同等保证, 此行主要补齐 2D(kd=1)路径的跨 AIV
// MTE3 排空(尾槽 (tailBlockId,kGroup) 跨 kGroup 由其它核写入, 必须全 AIV 汇合)。
AscendC::PipeBarrier<PIPE_ALL>();
AscendC::SyncAll<true>();
```

正确性论证：

- 原屏障目的：TailInterleaveWrite 的 MTE2 聚合读（AccumulateTailData 读 tailGm 槽位）必须等
  **所有** AIV 的 MTE3 写（各 kGroup 核对槽位 (tailBlockId, kGroup) 的 WriteToTailGM）完成。
  槽位按 `(tailBlockId, kGroup)` 寻址、跨核共享，故必须是全 AIV 屏障，非本核 pipe 事件。
- `PipeBarrier<PIPE_ALL>()` 排空本核全部流水（含 MTE3），`SyncAll<true>` 为标准 AIV-only 全核汇合
  （内部使用保留 flag 14，mode 0），组合语义 ⊇ 原 `set(MTE3)+wait(MTE2)+全 AIV` 屏障。
- kd>1 路径：前置 `PipeBarrier<PIPE_ALL>() + SyncAll<false>()`（AIC+AIV 全核）已保证全部流水排空，
  新增行冗余但无害；kd=1（2D）路径：原本无任何屏障，新行补齐且为超集。
- 参与对称性：TailInterleaveWrite 由全部 AIV 无条件进入（conv_bp_wino.h 尾轮 `if ASCEND_IS_AIV`
  无 NotEmpty 守卫；早退在屏障之后），SyncAll<true> 参与数 = 全部 AIV，无死锁面。
- 性能：每 kernel 尾轮执行 1 次（kd>1 时 kd 次），相对原全 AIV 屏障仅多一次本核全流水排空，可忽略。

### 3.2 R2（防御性，同 commit）：注释与 9201 语义标注

- `conv_bp_wino_data_queue.h`：`MODE_4_AIV_FLAG_STRIDE = 16` 处加注释——该 stride 是 3510
  （1 AIC+2 AIV）寻址语义；9201 为 1 AIC+1 AIV，`AivNumInBlock()=1` 使循环仅 i=0、stride 实际不生效。
  若未来 9201 出现多 AIV 形态或调用方改动循环边界，flag+16 在 9201 无效（`fecab671a2` 已实证
  非 3510 上 flag+16 挂死），届时需按 conv2d_v2 的 9201 方案改为 +2 步进。
- `conv_bp_wino_transdata.h` L23-24：DN2NZ flag 7/8 定义处加注释——7 在 9201 上禁止被任何 mode 0
  逻辑复用（本设计已移除唯一复用点，注释防回潮）。

### 3.3 R3（门禁止血，仅条件执行）

仅当 R1 上板验证不通过（存在更深 9201 语义问题）时才启用：
`conv3d_backprop_filter_v2_winograd_tiling.cpp::IsCapable()` 增加
`if (IsSocVersion960() && runInfo_.kd == WINO_KERNEL_SIZE_3) return false;`。

**注意**：因 stream_k 对该 shape 亦有已知失败（见 §4），R3 不是有效止血（训练仍不可用），
仅把故障从"9 分钟挂死"变为"快速 trap"，用于故障隔离与定位窗口。

### 3.4 R4（并行推进，不阻塞本修复）：stream_k 同 shape 缺陷

老包实测同 shape 在 stream_k（tilingKey=0, schemMode=1, blockDim=64）报同签名 set/wait mismatch。
该路径在 960DT 的跨核同步使用 mode 0（flag 2/4）+ mode 2（flag 6/8）组合
（`conv3d_dw_v2_basic_block_arch35.h` L406-434），与本修复无关，属独立缺陷。疑点：
`CalcStreamK` 跳过核（isNoDeter / isCompute=false / maxMIter=0）对 mode 0 全核屏障的参与对称性。
需 E1 实验确认在新包复现后单独立项。**在 R4 修复前，任何"关 winograd 回退 stream_k"的方案都不安全。**

---

## 4. 验证计划

设备：960DT 测试机（CANN 9.3.0 + aclnn fuzz 框架，报告第七节/附录用例资产：
`SwinUnetr_3DDW_bs8_ci48_co48_fp32_NCDHW_kd3kh3kw3_s1_p1_hf32_wino_hang.csv` 等）。
本机（分析机）无 NPU，仅承担代码修改与 CPU UT。

| 序 | 实验/验证 | 内容 | 预期 | 判定 |
|----|-----------|------|------|------|
| E-flag7 | 决定性实验 | 打 R1 补丁 → 重编 conv3d_backprop_filter_v2 内核 .o（Copy 模式热替换）→ 跑复现用例（fuzz xlsx 或 cpp） | 命中 winograd_1024 且正常返回 | 通过=根因坐实+修复有效；不通过=转 R3+dump 定位（msdebug），R1 保留（语义超集无害） |
| E1 | 报告实验 1 | 不打 R1，仅关 kd=3 门禁重编 → 同用例回落 stream_k | 预期**失败**（老包证据，代码无差异） | 确认回退不可行；同时为 R4 采证 |
| E2 | 报告实验 2 | cube_math_type=0（非 hf32）同 shape | 预期行为不变 | 圈定 hf32 非触发条件 |
| V1 | 三重一致性 | 日志 tilingKey=1024 + 模板参数 + kb 不命中 | 一致 | 门禁 |
| V2 | 精度 | 本报告 shape -c golden（fp32/hf32 两档） | 达标（fp32 混合容差） | 门禁 |
| V3 | 2D 回归 | kd=1 2D winograd 用例（950 + 960DT 均跑；R1 动了 2D 路径的尾轮屏障） | 全 PASS、无性能劣化超标 | 门禁 |
| V4 | kd=3 冒烟 | 960DT：报告 shape + 6×6×6 最小边界 + padF/padB 边界 + D 轴 pad 跳过路径抽样 | 全 PASS | 门禁 |
| V5 | 确定性 | dw 多轮 bit 级回归 | bit 一致 | G1 必测 |
| V6 | 端到端 | Swin UNETR 1p 训练（train_RT2_performance_1p.sh） | iteration 正常推进、loss 正常 | 终验 |

---

## 5. 影响域与白名单（MOD 范围）

| 文件 | 改动 | 域 |
|------|------|----|
| `op_kernel/arch35/conv3d_backprop/winograd/conv_bp_wino_inv_transform.h` | 常量删除 + TailInterleaveWrite 屏障替换（2 行） | kernel |
| `op_kernel/arch35/conv3d_backprop/winograd/conv_bp_wino_data_queue.h` | 仅注释 | kernel |
| `op_kernel/arch35/conv3d_backprop/winograd/conv_bp_wino_transdata.h` | 仅注释 | kernel |

host 无改动（门禁/workspace 均不动，R3 仅条件启用）。姊妹场景：kd=1 2D winograd（950/960）——
R1 触及其尾轮屏障，V3 必测。stream_k 路径零改动。

## 6. 风险与回退

- R1 若上板不收敛（9201 mode-4 队列存在更深语义问题）：保留 R1（语义超集，不会引入新错误），
  启用 R3 门禁 + 转入队列协议 9201 适配专项（参照 conv2d_v2 的 9201 flag 布局或 mode-2 配对改造）。
- 修复期间 Swin UNETR 不可训：无论 winograd 还是 stream_k 均失败，需 R1 落地后才能恢复——
  这是本修复的紧迫性来源。
