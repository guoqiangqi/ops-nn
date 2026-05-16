# SIMD 与 SIMT 编程模型

## 对比

| 方面 | SIMD | SIMT |
|------|------|------|
| **全称** | Single Instruction Multiple Data | Single Instruction Multiple Threads |
| **核心思想** | 一条指令同时操作多个同构数据元素 | 一条指令驱动多个独立线程 |
| **支持范围** | 全系列（向量、矩阵、融合） | 仅昇腾 950PR/950DT（仅向量） |
| **适用场景** | 规则、密集计算（Matmul、卷积、逐元素操作） | 不规则访问、复杂分支、稀疏计算 |
| **数据搬运** | 显式 DMA API（`DataCopy`） | 指针直接访问 GM（硬件自动加载到寄存器） |
| **同步需求** | 搬运与计算之间显式同步（不同流水线） | `asc_syncthreads` 用于线程协作；否则隐式同步 |
| **编程模型** | SPMD（同程序、不同数据块给不同核） | SPMD（同程序、不同数据元素给不同线程） |

## SIMD 四步编程模式

1. **Tiling**：将数据分割为均匀块，每个核处理一块
2. **CopyIn**：通过 DMA API 将数据从 GM 搬运到 Local Memory
3. **Compute**：向量指令批量处理；在搬运和计算之间插入同步
4. **CopyOut**：通过 DMA API 将结果从 Local Memory 搬运回 GM

## SIMT 四步编程模式

1. **Tiling**：建立线程索引与数据索引的 1:1 映射
2. **Data Load**：指针直接访问 GM，硬件自动加载到寄存器
3. **Compute**：标量风格的代码（含分支/循环）；共享内存需同步
4. **Data Store**：指针直接写回 GM

## 混合编程（SIMD + SIMT）

Kernel 本质上是 SIMD；内部可调用 SIMT 函数处理不规则逻辑（稀疏索引、分支判断），然后用 SIMD 函数处理规则数据块的高吞吐计算。
