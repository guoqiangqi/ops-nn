# mat_mul_v3 - 多核切K模板

## 涉及模板头文件

- MatMulMultiCoreSplitK
- MatMulKernelDeterministicSplitK





## 概述

为了实现算子在多核上并行执行，提升计算效率，需要将矩阵数据进行切分，切分后的数据块被分配到不同的核上处理。通常情况下，切分矩阵数据时仅切分M、N轴，不切分K轴。若M和N较小、K轴较大，切分M和N轴较困难，单核的输入数据量过大，此时需要考虑K轴切分，使能多核切K功能，使算子在多核上并行执行。多核切K策略能够更有效地平衡输出带宽和输入带宽。



在确定性切K模板中，会对矩阵进行切块处理。切块方式分为：对M切分、对N切分、对M/N同时切分。
分析对M/N同时切分的情况，矩阵被切成singleCoreM * singleCoreN大小的小块。计算逻辑是每次从gm搬一小块到ub，在ub上完成切K累加，之后再搬回gm。

在代码中，一共会有三个循环

```c++
for (uint64_t outIndex = 0; outIndex < outCnt; ++outIndex)
    for (uint64_t inIndex = 0; inIndex < inCnt; ++inIndex)
        for (uint64_t processIdx = vIndex; processIdx < colBlockNum; processIdx += totalVecCoreNum)
```


对于每一块单个核只处理一次的情况，根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM（在代码中表示为copysize）的数据

对于每一块单个核需要处理多次的情况（即最内层循环每次执行多次）：根据行优先/列优先的准则遍历切分的小块，每次处理16 * singleCoreM的数据。

每一块copysize大小数据会送入函数SplitKVectorNZProcess。

在函数SplitKVectorNZProcess中，copysize会被切分为ub的maxsize大小。
