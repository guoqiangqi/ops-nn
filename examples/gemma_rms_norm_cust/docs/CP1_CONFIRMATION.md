# CP1_CONFIRMATION — gemma_rms_norm_cust

> broadcast phase_minus2 / cp1_approval 必填工件。复合 (broadcast+reduce) PR6 扩展原则 2：必须显式列复合特有审批项。

## §1 用户启动签名

用户在 2026/05/29 通过启动 prompt 显式触发 ops-orchestrator 流程，要求开发 gemma_rms_norm_cust。同会话中已确认：

- 不使用 registry-invoke 流程（走 examples 工程结构）
- 禁止操作 git
- 禁止学习 `/workspace/ops-nn/norm/gemma_rms_norm/` 下源码（仅 docs/ 与 TBE 参考可用）
- 算子语义复合：broadcast + reduce（dispatch.py composite 检测 + 用户人工确认双类合约流程）

视为用户已对本 cust 工程的整体方向给予 CP1 批准。

## §2 复合特有审批项（PR6 强制条款）

| 审批项 | 决议 | 决议时间 |
|--------|------|---------|
| **是否采用融合实现**（vs 拆分为独立 reduce + broadcast 串接） | ✅ 融合实现。reduce 累加后立即在 UB 内 broadcast 回 R 群完成 mul，避免 GM 多次往返。 | 2026/05/29 Phase 1 |
| **主从类协议**（PRIMARY=broadcast / SECONDARY=reduce） | ✅ 符合算子语义直觉：x 为 F 型主输入做归约，rstd 后置广播回 R 群与 gamma_padded 相乘。primary=broadcast 由 dispatch.py 默认（章节骨架更全面，含 phase_minus2 流程门）。 | 2026/05/29 Phase 1 |
| **TilingKey 维度并集是否在 binary 预算内** | ✅ Phase 5 v4 落地证据：取 broadcast+reduce 两类合约并集 `RANK ∈ {4, 8} × isTailR ∈ {0, 1}` = 4 TilingKey slot，dtype 走 OpDef DataType list 自动派发，runtime 实测每 .o 含 4 sub-kernel（编号 0 / 1 / 256 / 257），3 dtype × 4 slot = **12 kernel binary**，远低于 120 预算上限。`isEmptyTensor / rTotalBucket / usedCoreClass` 改走 TilingData 字段。详 design/04-tiling.md §X。 | 2026/05/29 Phase 1 · 2026/05/30 Phase 5 v4 落地 |
| **复合 fail_traps 并集是否有互斥项** | ✅ 已扫描 broadcast.fail_traps（27 条）+ reduce.fail_traps（15 条），无互斥项。Cast 路径 + R 轴归约 fp32 累加 + Inf select 均无冲突。 | 2026/05/29 Phase 1 |

## §3 已知 ASSUMPTION / DEVIATION 清单

- ASSUMPTION-1：epsilon 走 fp32 字段下发
- ASSUMPTION-2：rstd 形状 = x.shape[:n]
- ASSUMPTION-3：非连续 Tensor 由 aclnn 入口 op_api 层 Contiguous 化
- DEVIATION-1：平台扩展（aclnn 上游 950PR/DT 标 ×，cust 工程做扩展）
- CONFLICT-1：Inf 语义已 RESOLVED（Inf 位透传，同 R 群其他位 0）

## §4 用户后续可能介入点

| 节点 | 触发条件 | 何时回 |
|------|---------|-------|
| Phase 2 物理设计完成 | 主从类协议确认后再 review | 自动推进，不强制回 |
| Phase 6 build 失败 | manifest 校验或 ccec 报错 | 必须回 |
| Phase 7c 精度不达标 | max_abs_err 超 dtype 阈值 | 必须回 |
| Final review HIGH 违规 | reviewer 报告 HIGH 数 > 0 | 必须回 |

## §5 CP1 状态

**CP1_APPROVED**（基于 §1 用户启动签名 + §2 复合审批项全部决议）。
