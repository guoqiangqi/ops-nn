# AscendC 编程知识库

本知识库系统地归纳了 AscendC 算子开发的核心编程知识，分为三个部分：

## 目录结构

### [base/](./base/) — AscendC 编程基础知识
适用于所有编程模型的通用基础概念：
- 异构计算系统架构、AI Core 硬件架构
- 内存层级（GM/L2/L1/L0/UB）
- SIMD vs SIMT 编程模型
- 核函数定义与启动
- 语言扩展与内置关键字
- 编译与执行流程
- Tiling 概念、数据排布格式
- 调试与性能分析
- C++ 标准支持与限制
- 关键术语表
- 算子开发完整流程

### [membase/](./membase/) — Membase 编程指导
基于 LocalTensor + TPipe/TQue 流水线模型的标准 SIMD 编程方式：
- TPipe、TQue、TBuf 流水线模型
- LocalTensor / GlobalTensor 类型
- DataCopy 三级数据搬运 API
- 向量计算 API（二元/一元/融合/标量/归约/比较/转换）
- CopyIn → Compute → CopyOut 三阶段模式
- DoubleBuffer / 多缓冲
- 完整算子实现模板
- Matmul 等高阶 API

### [regbase/](./regbase/) — Regbase 编程指导
基于寄存器（RegTensor + MaskReg）的底层微 API，实现 VF 指令融合：
- RegTensor、MaskReg、AddrReg 数据类型
- Load/Store 对齐与非对齐操作
- 寄存器级向量计算（二元/一元/标量/三元）
- 掩码操作（创建/逻辑/Squeeze/Unsqueeze）
- 归约、比较、选择、类型转换
- VF 函数编程模式与完整示例
- 尾部元素处理（UpdateMask）
- 最佳实践与头文件层级

## 来源

知识来源于 `/home/andong/code/asc-devkit`（CANN AscendC 开发套件），包括：
- `include/` — 头文件 API 接口
- `docs/guide/` — 编程指南文档
- `examples/` — 示例代码

已忽略：C API 接口、Tensor API 接口。
