# Regbase 编程指导

Regbase（寄存器基）是 AscendC 的底层微 API，直接操作向量寄存器（`RegTensor<T>`）和掩码寄存器（`MaskReg`），通过 VF（Vector Function）指令融合实现极致 SIMD 性能。

## 文档索引

1. [概述](./01-overview.md) — Regbase 概念、VF 融合优势、与 Membase 对比、架构支持
2. [核心数据类型](./02-data-types.md) — RegTensor、MaskReg、AddrReg、UnalignReg 及类型映射
3. [数据搬运（Load/Store）](./03-load-store.md) — 对齐/非对齐加载存储、Gather/Scatter、内存屏障
4. [向量计算操作](./04-vector-computation.md) — 二元/一元/标量/三元操作、数学精度配置
5. [掩码/谓词操作](./05-mask-operations.md) — 掩码创建、逻辑操作、Squeeze/Unsqueeze
6. [归约、比较、选择与转换](./06-reduce-compare-convert.md) — Reduce、Compare/Select、Cast/Truncate、融合操作
7. [VF 函数编程模式](./07-vf-function-pattern.md) — 完整代码示例、Kernel 类集成、`asc_vf_call` 调用
8. [尾部元素处理](./08-tail-elements.md) — UpdateMask 尾部掩码生成、GELU 示例
9. [最佳实践](./09-best-practices.md) — 循环优化、双发射、非对齐访问、VF 融合、枚举速查、头文件层级
