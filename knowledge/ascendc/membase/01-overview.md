# Membase 编程模型概述

## 什么是 Membase

Membase（内存基）编程模型是 AscendC 中**主要、最常用的 SIMD 编程范式**，也称为基础 API（Basic API）SIMD 编程方式。其核心特征是开发者操作**存储在 Local Memory 中的张量**（`LocalTensor`），而非直接操作寄存器（这是 Regbase 的做法）。

## 与 Regbase 的关系

在 AscendC 生态中，Membase 是**上层**，Regbase 是**底层微 API**：

```
Membase（基础 API / 高阶 API）
  └── 操作 LocalTensor，框架管理同步和内存
       └── Regbase（微 API）
            └── 操作 RegTensor，手动管理寄存器融合
```

## 适用场景

- **所有标准算子实现**（向量、Cube、融合算子）
- 希望框架自动管理：内存分配、双缓冲同步、事件管理、流水线同步
- 需要最大化开发效率且接近峰值性能
- **支持所有芯片架构**（不像 SIMT 仅支持昇腾 950 系列）

## 与静态 Tensor 编程的对比

| 方面 | TPipe/TQue 编程（Membase） | 静态 Tensor 编程 |
|------|-------------------------|-----------------|
| 同步 | 框架自动管理（EnQue/DeQue） | 手动管理（SetFlag/WaitFlag） |
| 内存管理 | 通过 AllocTensor/FreeTensor 自动管理 | 手动管理地址和生命周期 |
| 复杂度 | 低，推荐使用 | 高，仅用于极致性能优化 |
| 性能开销 | ~数百纳秒运行时开销 | 无额外开销 |
