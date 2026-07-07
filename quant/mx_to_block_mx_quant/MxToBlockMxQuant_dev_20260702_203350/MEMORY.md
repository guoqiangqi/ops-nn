# MEMORY — MxToBlockMxQuant 开发记录指针

> 本文件为 ascendc-dev skill 跨 session 恢复的入口指针。主 Agent 启动时读取本文件定位最新状态。

## 当前状态

- **算子名**：MxToBlockMxQuant
- **开发模式**：存量改造
- **当前 Stage**：3（已完成）
- **下一 Stage**：4（编码）
- **V(t)**：见 `meta.json` `vt` 字段（Stage 3 ✅ 后自动重算）
- **E(t)**：0

## 开发记录目录

`/home/p00940163/MxToBlockMxQuant/ops-nn/quant/mx_to_block_mx_quant/MxToBlockMxQuant_dev_20260702_203350`

## 关键文件索引

| 文件 | 用途 | 最近更新 Stage |
|------|------|---------------|
| `meta.json` | 元数据（芯片/编程模型/V(t)/E(t)/current_stage） | 3 |
| `progress.md` | Stage 进度表 | 3 |
| `history.log` | 事件历史 | 3 |
| `env_snapshot.md` | 环境快照（驱动/CANN/芯片/硬件参数） | 1 |
| `requirements.md` | 需求摘要与架构概述（含变更点 V1~V7） | 2 |
| `clarification.md` | 不明确项清单（10 项已澄清） | 3 |
| `dev_MxToBlockMxQuant.md` | 开发记录主文档（基本信息+变更点明细+澄清记录） | 3 |
| `coding_plan.md` | 编码计划（Stage 4 细化） | - |
| `answers.json` | Stage 3 用户 AskUserQuestion 答案（7 项，归档） | 3 |
| `questions.json` | Stage 3 澄清问题清单（7 项，归档） | 3 |
| `preset_clarifications.json` | Stage 3 预设结论（3 项 CL-01/CL-03/CL-04，归档） | 3 |

## 核心决策摘要（Stage 3）

- 编程模型：**A5 Regbase**（不变）
- TilingData 扩展：追加字段（非独立 struct）
- 兜底切分：一维均匀分核，头核多1块
- kernel 入口：rowMode=1 预留占位（TODO+return），**不实现计算**
- 强警示：rowMode=1 二进制本阶段不产出输出，不可用于生产

## 下一 Stage 入口

Stage 4（编码）：依据 `dev_MxToBlockMxQuant.md` §4 变更点明细 V1~V7 顺序实现。建议从 V4/V5（数据结构层）起步，再 V1/V2（CheckShape+TilingKey），最后 V3（DoTilingFallback）与 V6（kernel 入口预留）。
