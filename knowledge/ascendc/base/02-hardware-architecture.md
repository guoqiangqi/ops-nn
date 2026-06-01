# AI Core 硬件架构

## AI Core 概述

AI Core 是 NPU 内部的基本计算单元。一个 NPU 芯片包含多个 AI Core，它们并行工作。每个 AI Core 包含：

## 计算单元

| 单元 | 功能 |
|------|------|
| **Scalar 单元** | 处理控制流（分支、循环）、地址计算、向 Vector/Cube/DMA 分发指令。相当于"控制中心"。 |
| **Vector 单元** | 执行向量运算。SIMD 和 SIMT 并行模型的主要载体。 |
| **Cube 单元** | 专为矩阵乘累加操作优化。仅兼容 SIMD 模式。卷积、全连接层的"加速核心"。 |

## 存储单元

| 存储 | 说明 |
|------|------|
| **Local Memory**（内部） | 对应 `LocalTensor` 数据类型 |
| **Global Memory**（外部） | 对应 `GlobalTensor` 数据类型，即 HBM |

## 数据传输单元

**DMA（Direct Memory Access）**：负责 Global Memory 与 Local Memory 之间、以及不同层级 Local Memory 之间的数据搬运。

- **MTE1**：L1 → L0A/L0B
- **MTE2**：GM → L1/UB
- **MTE3**：UB → GM/L1

## 三条异步流水线

AI Core 内部有三条并发的异步流程：

1. **指令流**：Scalar 读取指令序列，分发到 Vector/Cube/DMA 命令队列；它们异步并行执行。
2. **同步信号流**：Scalar 分发同步命令，确保各单元之间的正确执行顺序。
3. **数据流**：DMA 搬运数据 GM → Local，Vector/Cube 计算并写回 Local，DMA 搬运结果 Local → GM。

## 两种硬件模式

- **耦合模式（Coupled）**：一个 Scalar 调度器同时管理 Cube 和 Vector 单元。
- **分离模式（Separated）**：Cube Core（AIC）和 Vector Core（AIV）拥有独立的 Scalar 调度器，按 1:N 比例组合为一个逻辑 AI Core。

## 架构演进

- 昇腾 950PR/950DT 之前：AI Core 仅支持 SIMD
- 昇腾 950PR/950DT 开始：Vector 单元同时支持 SIMD 和 SIMT
