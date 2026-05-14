# Membase 编程指导

Membase（内存基）是 AscendC 的主要 SIMD 编程范式。开发者操作存储在 Local Memory 中的张量（`LocalTensor`），通过 TPipe/TQue 流水线模型管理数据搬运与计算。

## 文档索引

1. [概述](./01-overview.md) — Membase 概念、适用场景、与 Regbase/静态 Tensor 的对比
2. [TPipe、TQue、TBuf](./02-tpipe-tque-tbuf.md) — 流水线模型核心组件
3. [Tensor 类型与内存模型](./03-tensor-types.md) — GlobalTensor、LocalTensor、ShapeInfo
4. [DataCopy 数据搬运](./04-datacopy.md) — 三级 API、格式变换、搬运流水线
5. [向量计算 API](./05-vector-computation.md) — 二元/一元/融合/标量/归约/比较/转换操作
6. [流水线阶段](./06-pipeline-stages.md) — CopyIn → Compute → CopyOut 模式与流水线并行
7. [DoubleBuffer / 多缓冲](./07-doublebuffer.md) — 自动/手动双缓冲、事件同步
8. [完整算子实现模板](./08-full-operator-pattern.md) — 从 Tiling 到 Host 调用的完整代码模板
9. [高阶 API](./09-advanced-api.md) — Matmul、激活函数、归一化等预封装 API
