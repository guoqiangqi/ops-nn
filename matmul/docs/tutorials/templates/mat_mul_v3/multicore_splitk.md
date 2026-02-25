# mat_mul_v3 - 多核切K模板

## 涉及模板头文件

- MatMulMultiCoreSplitK
- MatMulKernelDeterministicSplitK

## 计算流程图

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI202601239915371/37820630/d18b61c0461043199ed41500a10a3326.png)

## 概述

为了实现算子在多核上并行执行，提升计算效率，需要将矩阵数据进行切分，切分后的数据块被分配到不同的核上处理。通常情况下，切分矩阵数据时仅切分M、N轴，不切分K轴。若M和N较小、K轴较大，切分M和N轴较困难，单核的输入数据量过大，此时需要考虑新增K轴方向上的切分baseK，使能多核切K功能，使算子在多核上并行执行。多核切K策略能够更有效地平衡输出带宽和输入带宽。

| | 读取数据量 | 写出数据量 |
| --- | --- | --- |
| base | (1/baseN+1/baseM) * M * N * K | M * N |
| 多核切K | (1/baseN+1/baseM) * M * N * K | M * N * K/baseK |

相较base模板，多核切K模板的读取数据量不变，写出数据量增加，并会产生后处理ReduceAdd的开销，但切分基本块更多、更易负载均衡。

此处分析对M/N同时切分的情况，如图所示，矩阵被切成singleCoreM * singleCoreN大小的小块。计算逻辑是每次从gm搬一小块到ub，在ub上完成切K累加，之后再搬回gm。

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI202601239915371/37820627/a818ad19b9f24f4d83f0a26fe2f9cbe3.png)

在代码中，一共会有三个循环

```c++
for (uint64_t outIndex = 0; outIndex < outCnt; ++outIndex)
    for (uint64_t inIndex = 0; inIndex < inCnt; ++inIndex)
        for (uint64_t processIdx = vIndex; processIdx < colBlockNum; processIdx += totalVecCoreNum)
```

其中最外两层循环分别代表遍历M轴或N轴。最内层循环表示不同核的处理。

- 对于每一块单个核只处理一次的情况（即最内层循环每次只执行一次）：

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI202601239915371/37820629/317d58f36f9f4d169a7ae7febb57f466.png)

此处列举第一个core和第二个core的工作情况。橙色和绿色分别表示不同的core处理的数据，根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(在代码中表示为copysize)的数据。

- 对于每一块单个核需要处理多次的情况（即最内层循环每次执行多次）：

![image](https://wiki.huawei.com/vision-file-storage/api/file/download/upload-v2/WIKI202601239915371/37820628/ffc13296330f4c869eb6c8faba58c3f8.png)

此处列举一个core的工作情况。根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM(copysize)的数据。

每一块copysize大小数据会送入函数SplitKVectorNZProcess。

在函数SplitKVectorNZProcess中，copysize会被切分为ub的maxsize大小

## 走入条件

多核切K模板的走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 MULTI_CORE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI **且** MixNd2Nz 为 MIXND2NZ_FALSE
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 DETERMINISTIC_SPLIT_K **且** FixOpti 为 VEC_NZ2ND_UNALIGNOUT
