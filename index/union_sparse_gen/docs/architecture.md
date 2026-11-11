# UnionSparseGen 实现与资源分发

> 当前正式交付限定X1/Y128/W8/mask1/layout4/sorted=true/residual0，默认Y128，G字段为totalqUnionNum / totalq_union_num。
> 本文保留的Y4、W16/32、membership、无序及补尾算法说明属于内部完整实现/后续能力，本期正式入口拒绝这些组合。
> 当前接口与可执行示例以[ACLNN](aclnnUnionSparseGen.md)、[Torch](torchapi_union_sparse_gen.md)和[M06验证报告](m06_validation.md)为准。


本文为结构摘要；整体方案与贯穿示例见 [设计主文](design.md)，
精确条件、资源布局和同步依赖见 [实现核对附录](design_implementation.md)。

输入契约决定是否需要无序累积或虚拟尾块；资源预算决定具体算法。
代码没有 Step/Qwen 模型分支，不按 Q/KV 的完整 shape 新增 tilingkey。

## A2

默认有序 mode 0 复用直接归并、表、驻留/流式向量归并及共用 causal writer。
五个命名 tilingkey 区分算法族和必要资源布局：ORDERED_MERGE、ORDERED_VECTOR256、
ORDERED_VECTOR512、MEMBERSHIP_TABLE、MEMBERSHIP_ADAPTIVE。
前三类保留原有有序资源计划及按实际 count 的内部合并选择；后两类共享扩展语义，
host 在原有 UB 预算下证明排序是否可驻留。Lmax<=128 或排序不能驻留时使用纯表 key；
其余使用 adaptive key，在每个请求定位后按实际域长选择表或 Sort32/MrgSort，
保留同批变长请求中短域走表、长域走排序的行为。输入有序承诺和补尾属性不直接编码为 key。
各 key 在编译期选择执行族，不在统一入口运行时判断扩展语义。

无序或隐式尾块路径：

- 短逻辑域使用有界 membership 表，W8 每块使用一个字节，W16/32 使用 uint32。
- 大于128块且排序资源足够时，批量 Sort32 产生短 run，多级四路 MrgSort 归并。
  128 是已测工作量阈值；Sort32 的255次 repeat 限制是 API 资源边界。
- 排序 key 为 block ID 的精确有限正浮点位编码，载荷为 query bit，不做整数到
  浮点的数值转换，也不做 TopK 截断。相同 ID 的 membership 按位 OR。
- count 允许完整前缀批量搬运时复用既有 input UB，减少逐行读入；其余情况按有效
  前缀窗口读入，不能依赖输入 padding 已初始化。
- 分段 OR 在证明没有跨当前距离的重复段时提前结束，跨向量 tile 仍保留进位状态。
- 扩展归并函数保持 noinline 边界，限制新路径活跃状态对默认路径寄存器分配的影响。

表放不下整个逻辑域时按绝对块基址分片，压紧和输出跨片保持升序。
表、guard、bitmap 所有被读取的范围均初始化。Y4 使用独立 Gather 广播，
Y8/16/128 使用块广播，最后共享 causal token mask 生成与 padding。

## A5

有序 mode 0 通常使用按 W 划分的 WarpMerge；无序或补尾使用 membership 累积。
当总组数不足以占满核、每组 mask 至少 1MiB，且完整表和压紧区可驻留时，
有序 mode 0 也使用现有 PackedMembership，让512线程共同处理大输出。
这是按并行度、输出工作量和 UB 预算选择算法，不是模型或具体 shape 分支。
tilingkey 分离 ORDERED_WARP_MERGE、PACKED_MEMBERSHIP、RADIX_MEMBERSHIP 三个算法族。
有序归并进一步按 W8/16/32 分离编译版本，隔离不同 subgroup 调度的 SIMT 状态；
共五个命名 key，不按 Y、K 或模型形状增加分支。
key 是唯一的算法分发依据；tiling data 仅传资源和语义参数。
扩展语义的表/排序选择门槛和资源预算保持不变；有序大输出的协作选择条件见设计附录E。
各版本只初始化所选算法所需的 scratch，共用定位、membership 语义和 mask writer。

- 逻辑域可驻留时使用 W-bit packed membership 和 presence bitmap，利用并行 prefix
  排名按升序压紧，避免全域单线程扫描。
- 需要多片扫描且完整输入记录的资源足够时使用原生 uint32 RadixSort，携带 query bit，
  通过分段排名与 atomic OR 合并重复块。跨512记录 slab 保留重复状态。
- 更大输入保留有界分片表。零输入组只形成虚拟尾块，不扫描整个域或运行排序。
- 用位移和按位 mask 计算受支持的二次幂块宽度，减少逐条记录的整数除法。
- Packed/Radix 的有效 mask 按四个 token 一组连续写出。相邻线程写相邻 uint4，
  完全可见区复用 membership，只有 causal 边界逐 token 计算；writer 共用出口 barrier。

UB 预算包含四个排序数组、SDK 查询的最大临时区、压紧/表/bitmap、608字节共享状态和
64KiB 预留；选中缓冲区通过 SetDynUBufSize 显式预留。没有 GM 排序张量或 GM bitset。
系统工作区由生成的 AscendC 入口初始化，算子内不重复读取未初始化的旧私有状态。

## 有效范围

优化按 count、域长、排序承诺、W 和实际资源划分，可复用于一类输入。
收益和工作量阈值需要实测，不能推出所有 shape 的全局最优。
模型同规模合成输入不等于真实模型 ID/count dump；A3 没有实机结论。

## Torch 分发

首次 NPU 调用通过 CompositeExplicitAutograd 懒加载 C++ 模块。模块注册 PrivateUse1
原生实现后，后续 torch.ops 调用直接进入 C++，避免 Python 回调与 pybind 的重复封送。
Meta 推导独立注册，不触发原生模块加载；C++ 和 host 的输入及容量校验保持完整。
