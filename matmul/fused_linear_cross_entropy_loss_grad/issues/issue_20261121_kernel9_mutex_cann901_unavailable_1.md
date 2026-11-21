# KERNEL-9：BT=0 清零路径 SetFlag/WaitFlag 保留未迁移 Mutex 的环境约束记录

- **关联检视条目**：KERNEL-9（SetFlag/WaitFlag 核内同步推荐使用 Lock/Unlock）——4.2 代码检视中级别
- **状态**：已评估，按检视报告备选路径处置（保留 + 注释说明取舍依据），提请人工复核
- **日期**：2026-11-21

## 问题背景

`op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp` 的 `FlcegZeroWeightGradOut`（BT=0
清零路径）使用 `SetFlag<HardEvent::V_MTE3>(0)` / `WaitFlag<HardEvent::V_MTE3>(0)` 做 V→MTE3
核内事件同步。检视报告指出：目标代际 Ascend 950 已提供 `AscendC::Mutex::Lock/Unlock` +
`AllocMutexID/ReleaseMutexID` 核内同步机制（官方文档 CANN 9.3.0-beta.1 SIMD-API），950 新代码
应优先使用，SetFlag/WaitFlag 为 ISASI 类接口不保证跨硬件版本兼容。

## 评估结论（如实记录）

**目标构建环境不具备迁移条件**：

1. 目标构建/运行环境为容器 w30038782（Ascend950PR_958b，CANN 9.0.1，
   `/usr/local/Ascend/ascend-toolkit`）。已实测核实：CANN 9.0.1 的
   `include/ascendc/` 全树（basic_api/highlevel_api/include 等子树）**不存在任何**
   `AllocMutexID` / `Mutex` / `Lock/Unlock` 相关符号（`grep -rli "mutex"` 与
   `grep -rln "AllocMutexID"` 均无命中）。Mutex 机制为 CANN 9.3.0-beta.1 起提供的接口，
   在 9.0.1 下迁移即**无法编译**。
2. 该调用点 KERNEL-10 配对正确性无缺陷（检视报告原文确认），SetFlag/WaitFlag 在当前
   目标环境语义正确。
3. KFC/MIX 场景适用性：本同步点为单核内 V→MTE3 事件（零块生产→消费），与 KFC 跨核
   机制无交互，不因 MIX_AIC_1_2 形态失效。

## 处置

- 保留 SetFlag/WaitFlag，在代码中注释说明 ISASI 兼容性风险取舍依据与 CANN 升级后的
  三段式迁移路径（AllocMutexID → Lock/Unlock<PIPE_V>/<PIPE_MTE3> → ReleaseMutexID）。
- CANN 版本升级到 ≥9.3.0 后按检视报告建议迁移；本 issue 跟踪该项。

## 复核要点（人工）

- CANN 升级窗口确认后重开迁移任务；
- 迁移时注意检视报告 KERNEL-9 注意事项 1-4（Lock/Unlock 严格成对、pipe 与 id 一致、
  相同 id 不得嵌套、TPipe-TQue 框架范式须经 AllocMutexID/ReleaseMutexID 申请释放）。
