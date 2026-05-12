# 关键术语表

| 术语 | 说明 |
|------|------|
| **Tensor** | N 维数据容器，具有形状、数据类型和排布 |
| **Pipe** | AscendC SIMD 范式的核心概念；管理 Device 端内存资源。一个 Kernel 对应一个 Pipe 对象 |
| **TQue** | 基于 Pipe 的队列抽象，管理数据缓冲区和阶段间同步 |
| **TBuf** | 暂存缓冲区，无队列语义，直接分配/使用/释放 |
| **Buffer** | 内存分配单元；DoubleBuffer 使用 2 个缓冲区实现搬运与计算的重叠 |
| **GlobalTensor** | 存储在 Global Memory 中的张量 |
| **LocalTensor** | 存储在 Local Memory（UB、L1 等）中的张量 |
| **RegTensor** | 寄存器级向量数据（Regbase 架构） |
| **CopyIn** | 数据搬运阶段：GM → Local Memory |
| **Compute** | 向量/Cube 计算阶段 |
| **CopyOut** | 数据搬运阶段：Local Memory → GM |
| **SPMD** | Single Program Multiple Data：相同程序在所有核/线程上执行，每个单元使用不同数据 |
| **Kernel** | 标记为 `__global__` 的 Device 端函数，在多个核上并行执行 |
| **Block（SIMD）** | 一个逻辑 AI Core 实例 |
| **Block（SIMT）** | 线程块（Thread Block），最多 2048 个线程 |
| **Grid** | 线程块的集合 |
| **Warp** | 32 个执行相同指令的线程组（SIMT），每个 AIV 有 4 个 Warp Scheduler |
| **Lane** | Warp 内的单个线程 |
| **DataBlock** | 向量指令处理单元，通常 32 字节；一条指令可处理多个 DataBlock |
| **Repeat** | 向量指令的一次迭代，处理 8 个 DataBlock |
| **Mask** | 控制哪些元素参与向量计算（连续模式或逐位模式） |
| **MaskReg** | 256 位掩码寄存器，指示哪些 RegTensor 元素参与计算 |
| **DoubleBuffer** | 使用两个交替缓冲区将数据传输与计算重叠，隐藏 DMA 延迟 |
| **VF** | Vector Function：Scalar 分发的一组连续向量指令 |
| **VL** | Vector Length：RegTensor 的位宽，通常 256 字节 |
| **Event** | 流水线阶段之间的同步原语（如 `SetFlag`/`WaitFlag`） |
| **Workspace** | 预分配的临时 GM 空间，用于中间结果 |
| **SuperKernel** | 将多个 kernel 二进制融合为一个超级 kernel，减少调度开销 |
| **Membase** | 内存基架构：所有操作经过 Local Memory |
| **Regbase** | 寄存器基架构：中间结果可保留在寄存器中 |
| **AIC** | 分离模式下的 Cube Core |
| **AIV** | 分离模式下的 Vector Core |
| **DMA** | Direct Memory Access 单元：MTE1（L1→L0A/L0B）、MTE2（GM→L1/UB）、MTE3（UB→GM/L1） |
| **Fixpipe** | 将 Cube 结果从 L0C 搬运到 GM/L1 的单元，支持途中量化/激活 |
| **Preload** | 在计算开始前将指令/数据加载到缓存 |
| **InferShape** | 算子形状推导，用于 GE 图模式的静态内存分配 |
| **TilingData** | Host 端传递给 Device 端的 Tiling 参数结构体 |
| **TilingKey** | 区分不同 Tiling 场景的编译二进制版本标识 |
