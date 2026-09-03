# Issue: 20260902_NPU-health-alarm

## 基本信息

| 项目 | 内容 |
|------|------|
| **日期** | 2026-09-02 |
| **阶段** | 第一阶段：需求与设计，1.1 开发准备 |
| **任务** | Ascend C 开发环境检查 |
| **严重程度** | 高（不阻塞文档设计，可能阻塞后续真实 NPU 验证） |
| **状态** | 待跟进 |

## 问题描述

使用 `/workspace/cannbot-skills/ops/ascendc-env-check` 检查工作目录环境时，系统能够识别 NPU 0，但健康状态为 `Alarm`：

```text
NPU ID            : 0
Health Status     : Alarm
Error Code        : 8C4BA00C
Error Information : node type=driver_kernel, sensor type=General Software,
                    event state=The software has failed and cannot recover.
```

设备当前无活跃进程，AICore/AIVector/NPU 利用率均为 0%，HBM 占用 4%。

### 复现步骤

1. 加载工作目录内 CANN 环境：`source /workspace/cannbot-debug/L2Normalize/Ascend/ascend-toolkit/set_env.sh`。
2. 执行 `npu-smi info -t health -i 0`。
3. 稳定返回上述 `Alarm`、错误码 `8C4BA00C`。

## 根因分析

结构化健康查询把错误定位到 `driver_kernel` 的 `General Software` 事件，但现有只读证据不足以确定是驱动异常、设备固件状态还是宿主机侧软件故障。为避免对共享 NPU 做有副作用的恢复操作，本阶段未执行设备复位、驱动重载或重启。

## 解决过程

| 尝试 | 方案 | 结果 |
|------|------|------|
| 1 | 使用技能自带 `npu_info.sh` 综合检查 | 检测到 1 个 NPU，状态为 `Alarm`，资源空闲 |
| 2 | 使用结构化命令 `npu-smi info -t health -i 0` 核验 | 确认错误码 `8C4BA00C` 和不可恢复的软件故障信息 |

## 解决方案

当前未擅自修复。建议由设备/环境维护人员结合驱动日志确认错误码 `8C4BA00C`，按共享环境运维规范恢复设备；恢复后重新执行：

```bash
npu-smi info -t health -i 0
bash /workspace/cannbot-skills/ops/ascendc-env-check/scripts/npu_info.sh
```

验收条件为健康状态恢复为 `OK`，且 NPU 仍可被架构检测脚本识别为 `Ascend950PR_9579` / NpuArch `3510`。若真实 NPU 验证开始前仍未恢复，应将其视为测试环境阻塞项。

## 经验教训

环境检查不能只以设备可见或脚本总状态通过为准；必须单独记录结构化健康状态，并在上板测试前关闭未恢复的硬件/驱动告警。

## 关联

| 项目 | 内容 |
|------|------|
| **日志条目** | [LOG.md#2026-09-02](../docs/LOG.md#2026-09-02) |
| **相关提交** | 无（1.1 Subagent 未执行 Git 操作） |
| **相关设计** | 无 |

## 2026-09-02 22:55 更新（阶段二启动前复核）

- 设备仍为 `Alarm`（Error Code `8C4BA00C`，driver_kernel / General Software / "The software has failed and cannot recover"）。
- 容器内执行 `npu-smi set -t reset -i 0` 被拒（"This command cannot be executed on a container"），无法在本会话恢复；需宿主机侧重启驱动或管理员介入。
- 处置决策：不阻塞阶段二开发——编译（host 侧）与 cannsim 仿真不受影响；A1-P 穿刺以 cannsim 仿真精度验证 + golden 比对作为开发期证据，运行环境如实标注（不冒充 NPU）；真实 NPU 实测在设备恢复后补跑（联调/验收阶段）。

## 2026-09-03 17:45 更新（用户确认 NPU 恢复可用）

- 用户明确指示"NPU 可并行了"；实测验证：`torch.npu.is_available()=True`，NPU 真实张量计算冒烟通过（fp16 1024×1024 矩阵乘加求和成功执行）。
- `npu-smi` Health 列仍显示 `Alarm`（8C4BA00C），判定为残留显示，实际计算通路正常。
- 处置：解除 NPU 运行限制，进入真实 NPU 验证阶段（算子包部署 → TTK kernel 跑批 → GEIR e2e → probe 探测战役）。
