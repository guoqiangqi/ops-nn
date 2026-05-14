# AscendC 编程基础知识

本目录包含 AscendC 编程的基础知识，适用于所有编程模型（Membase 和 Regbase）。

## 文档索引

1. [概述](./01-overview.md) — AscendC 是什么、多层 API 架构、异构计算系统
2. [硬件架构](./02-hardware-architecture.md) — AI Core 内部结构、计算单元、三条异步流水线
3. [内存层级](./03-memory-hierarchy.md) — GM、L2、L1、L0A/B/C、UB、Fixpipe、逻辑位置
4. [SIMD vs SIMT](./04-simd-vs-simt.md) — 两种编程模型对比、四步编程模式、混合编程
5. [核函数](./05-kernel-function.md) — SIMD/SIMT 核函数定义、启动语法、内置变量
6. [内置关键字](./06-builtin-keywords.md) — 函数限定符、地址空间限定符、标记宏、预定义宏
7. [编译与执行](./07-compilation-execution.md) — BiSheng 编译器、CMake、三种运行模式、执行流程
8. [Tiling 概念](./08-tiling.md) — 数据分块策略、TilingData、多核划分
9. [数据排布格式](./09-data-formats.md) — ND、NZ、NCHW、NC1HWC0、矩阵乘专用格式
10. [调试与性能分析](./10-debug-profiling.md) — CPU 孪生调试、NPU 上板调试、msprof
11. [C++ 标准支持与限制](./11-cpp-limitations.md) — Device 端不支持的特性
12. [关键术语表](./12-terminology.md) — 核心概念定义
13. [开发流程](./13-development-workflow.md) — 从环境准备到部署的完整流程
