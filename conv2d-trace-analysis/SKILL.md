---
name: conv2d-trace-analysis
description: >-
  分析 Ascend cannsim trace JSON，用于 Conv2D 算子精度问题定位。
  当前仅适配「L1 全载 + L0 mL0/K 切块 + M/N 绑核」场景。
  解析 MTE2/MTE1/MAD/Fixp 各流水指令参数，并与 TilingData 对比。
  在用户要求分析流水图、调试 conv2d 精度、排查指令参数不匹配时使用。
---

# Conv2D 流水图精度分析

## 概述

本 skill 读取 cannsim 生成的 `trace_core<N>.json` 流水图，将每条指令的参数与
Conv2D TilingData 推导出的期望值对比，输出结构化分析报告。

## 场景适配路由

分析前先识别 kernel 场景，读取 `op_kernel/conv2d_kernel.h` 的 `Process()`。

| 场景 | 状态 | 参考文档 |
|------|------|----------|
| `fullload_l1_ml0_k` | 已支持 | [reference/fullload_l1_ml0_k.md](reference/fullload_l1_ml0_k.md) |
| 其他（L1 ping-pong、L0 N 切块、分组卷积等） | 未支持 | 仅做指令 dump，报告标注「场景未适配」 |

## 工具与输入

| 用途 | 路径 |
|------|------|
| 指令解析 | `script/parse_instr.py` |
| Tiling 参数 | `op_host/conv2d_tiling.h`（`kCaseParams[]`） |
| Kernel 逻辑 | `op_kernel/conv2d_kernel.h` |

```bash
python3 .cursor/skills/conv2d-trace-analysis/script/parse_instr.py --trace trace_core0.json
python3 .cursor/skills/conv2d-trace-analysis/script/parse_instr.py --type dn2nz --xm 0x370000000003700 --xt 0x100
python3 .cursor/skills/conv2d-trace-analysis/script/parse_instr.py --test
```

## 分析流程

确认场景为 `fullload_l1_ml0_k` 后，按以下六阶段执行。阶段 1–5 的公式、字段表、
校验规则见 [reference/fullload_l1_ml0_k.md](reference/fullload_l1_ml0_k.md)；
阶段 6 报告格式见 [templates/report.md](templates/report.md)。

### 阶段 1：从 TilingData 推导期望参数

从 `kCaseParams[caseIdx]` 计算 hout/wout、绑核分解、Fmap L1 加载范围等。
详见 reference 阶段 1。

### 阶段 2：校验指令条数

按 MTE2 / MTE1 / MAD / Fixp 分别统计 trace 中各类指令条数，与期望值对比。
详见 reference 阶段 2。

### 阶段 3：校验指令参数

按流水顺序逐条对比参数，字段含义见 reference「指令参数字段说明」各节。

### 阶段 4：校验地址偏移

Weight NDDMA strided、Load3D posK 分解、Fixpipe GM 偏移、L1 布局。
详见 reference 阶段 4。

### 阶段 5：Fixpipe 时序校验

按 ts 检查每个 M 切块的 FIX 是否在末次 MMAD 之后触发。
详见 reference 阶段 5。

### 阶段 6：输出分析报告

按 [templates/report.md](templates/report.md) 模板输出，分流水填写 OK/不匹配及结论。

## 解析注意

**MMAD XT**：cannsim trace 中 XT 字段可能含空格（如 `XT:0x        40020370`）。
解析前需去空格：`int(re.sub(r'\s', '', hex_str), 16)`。

**多核**：逐 core 分析（通常先看 core0）。每个 core 有独立的
(batchIdx, nIdx, mIdx)，决定 fmap 范围、weight 切片和输出区域。
