# AscendC 概述

## 什么是 AscendC

AscendC 是 CANN（Compute Architecture for Neural Networks）生态系统中专用的算子（Kernel）开发语言，面向华为昇腾 AI 处理器（NPU）。它原生兼容 C/C++ 标准，提供多层 API，让开发者能够充分利用硬件能力。

CANN 是华为昇腾 NPU 的全栈软件方案，桥接上层 AI 框架（PyTorch 等）与底层硬件，实现 CPU 与 NPU 协同工作的异构计算系统。

## 多层 API 架构

从底层到上层：

| 层级 | 说明 |
|------|------|
| **语言扩展层（C API）** | 纯 C 接口，指针式内存分配和计算。 |
| **基础 API（Basic API）** | 单指令抽象 C++ 类库，基于 Tensor 编程。分为 Membase（内存基）和 Regbase（寄存器基）两种模式。 |
| **高阶 API（Advanced API）** | 预封装的常用算法实现，如 Matmul、Softmax、LayerNorm 等。 |
| **算子模板库** | 模板化的完整算子参考实现。 |
| **PyAsc（Python 前端）** | Python 原生接口，用于高性能算子开发。 |

## 异构计算系统

昇腾系统包含两类协同工作的处理器：

| 角色 | 硬件 | 职责 |
|------|------|------|
| **Host** | CPU + 主机内存 | 通用计算、资源管理、任务调度 |
| **Device** | 昇腾 NPU + 设备内存（HBM） | 高密度并行计算 |

Host 代码使用标准 C/C++ 在 CPU 上运行。Device 代码使用 AscendC 在 NPU 上运行。它们可以写在同一个 `.asc` 文件中——BiSheng 编译器自动区分并分别编译。

## 典型 Host-Device 协作流程

1. 通过 CANN Runtime API 在 Device Memory 上**分配内存**
2. 将输入数据从 Host Memory **拷贝**到 Device Memory
3. 通过 `<<<>>>` 语法在 NPU 上**启动 kernel 函数**
4. **同步**——等待 NPU 执行完成（`aclrtSynchronizeStream`）
5. 将结果从 Device Memory **拷贝**回 Host Memory

Host 和 NPU **异步执行**——必须显式同步。
