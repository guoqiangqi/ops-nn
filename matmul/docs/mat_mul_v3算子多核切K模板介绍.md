# mat_mul_v3 - 多核切K模板

## 涉及模板头文件

- MatMulMultiCoreSplitK
- MatMulKernelDeterministicSplitK

## 计算流程图

![image_719635667420277.png](https://raw.gitcode.com/user-images/assets/7665709/ae1c1e0a-39f4-4544-afe6-3bef2fea75ba/image_719635667420277.png 'image_719635667420277.png')

## 概述

为了实现算子在多核上并行执行，提升计算效率，需要将矩阵数据进行切分，切分后的数据块被分配到不同的核上处理。通常情况下，切分矩阵数据时仅切分M、N轴，不切分K轴。若M和N较小、K轴较大，那么计算效率会很低，因为计算量大，但只有一个核心参与了计算，造成了严重的算力带宽的浪费和较低的搬运指令效率。此时需要采取多核切K，新增K轴方向上的切分维度baseK，将K轴方向的计算任务分不到多个核心上。多核切K策略能够更有效地平衡输出带宽和输入带宽，特别适用于M和N较小且K较大的场景，此时相比普通的模板会有很大性能优势。

例如，M=32，N=32，K=5120的Matmul，m1=16，n1=16，k1=128，此时如果只对M和N切分，那么只能有4个任务块，但是K方向有40个任务块，假设核心数量为4，那么可以将K方向分为4份，每个核心计算其中一份，最后再用Vector Core对部分和进行累加，从而利用上所有的算力资源。

|         | 读取数据量                    | 写出数据量      |
| ------- | ----------------------------- | --------------- |
| base    | (1/baseN+1/baseM) * M * N * K | M * N           |
| 多核切K | (1/baseN+1/baseM) * M * N * K | M * N * K/baseK |

相较base模板，多核切K模板的读取数据量不变，写出数据量增加，并会产生后处理ReduceAdd的开销，但切分基本块更多、更易负载均衡。

此处分析对M/N同时切分的情况，如图所示，矩阵被切成singleCoreM * singleCoreN大小的小块。计算逻辑是每次从gm搬一小块到ub，在ub上完成切K累加，之后再搬回gm。

![c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png](https://raw.gitcode.com/user-images/assets/7665709/6a2ff563-6a1a-4a22-9ba0-6c92fce581cb/c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png 'c922566c-38e3-47f1-8a0c-8da2e3f2e2c9.png')

在代码中，一共会有三个循环

```c++
for (uint64_t outIndex = 0; outIndex < outCnt; ++outIndex)
    for (uint64_t inIndex = 0; inIndex < inCnt; ++inIndex)
        for (uint64_t processIdx = vIndex; processIdx < colBlockNum; processIdx += totalVecCoreNum)
```

其中最外两层循环分别代表遍历M轴或N轴。最内层循环表示不同核的处理。

- 对于每一块单个核只处理一次的情况（即最内层循环每次只执行一次）：

![90b14520-51be-48f9-97a9-d189a903c32a.png](https://raw.gitcode.com/user-images/assets/7665709/051ca838-625a-4e40-b868-bd4e62a5a751/90b14520-51be-48f9-97a9-d189a903c32a.png '90b14520-51be-48f9-97a9-d189a903c32a.png')

此处列举第一个core和第二个core的工作情况。橙色和绿色分别表示不同的core处理的数据，根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(在代码中表示为copysize)的数据。

- 对于每一块单个核需要处理多次的情况（即最内层循环每次执行多次）：

![46b6772f-3369-4296-aeb0-17d0e0379339.png](https://raw.gitcode.com/user-images/assets/7665709/ff268ff3-b0e3-4c23-8fd9-a4c3573ef607/46b6772f-3369-4296-aeb0-17d0e0379339.png '46b6772f-3369-4296-aeb0-17d0e0379339.png')

此处列举一个core的工作情况。根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(copysize)的数据。

每一块copysize大小数据会送入函数SplitKVectorNZProcess。

在函数SplitKVectorNZProcess中，copysize会被切分为ub的maxsize大小

## 走入条件

多核切K模板的走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 MULTI_CORE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI **且** MixNd2Nz 为 MIXND2NZ_FALSE
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 VEC_NZ2ND_UNALIGNOUT