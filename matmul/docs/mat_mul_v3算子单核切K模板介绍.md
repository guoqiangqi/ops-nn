# mat_mul_v3 - 单核切K模板

## 涉及模板头文件

- MatMulSingleCoreSplitKKernel
- MatMulSingleCoreSplitKKernelGmToL1
- MatMulUnAlignedSingleCoreSplitKKernel
- MatMulUnAlignedSingleCoreSplitKKernelGmToL1

## 计算流程图

![image_719635667420277.png](https://raw.gitcode.com/user-images/assets/7665709/ae1c1e0a-39f4-4544-afe6-3bef2fea75ba/image_719635667420277.png 'image_719635667420277.png')

## 概述

相比base模板，为了减少读取数据量，进一步增大baseM, baseN，考虑将baseM * baseK的tile块直接与对应的所有baseK * baseN的tile块完成计算，此时输出L0baseM * L0baseN的基本块无法在L0C常驻累加，需要进行单核切K，将部分和及时搬出暂存到GM上，通过原子加（atomicAdd）累加部分和。

将传统的(m, n, k)的循环顺序转变为(m, k, n)的循环遍历顺序，从而将矩阵A的搬运提取到无关轴n外部，减少矩阵A的重复搬运。

|         | 读取数据量                    | 写出数据量      |
| ------- | ----------------------------- | --------------- |
| base    | (1/baseN+1/baseM) * M * N * K | M * N           |
| 单核切K | (1/N+1/baseM) * M * N * K     | M * N * K/baseK |

相比基础模板，单核切K模板的收益来源于baseM增大，搬入数据量减少；但是每次产生的部分和不能在L0C上完成累加，带来了额外的搬出量开销。

将传统的(m, n, k)的循环顺序转变为(m, k, n)的循环遍历顺序，从而将矩阵A的搬运提取到无关轴n外部，减少矩阵A的重复搬运。

![image_371908511164640.png](https://raw.gitcode.com/user-images/assets/7665709/afd0a387-6bda-4279-b1a1-ea4bda9c5c88/image_371908511164640.png 'image_371908511164640.png')

![image_809221972609227.png](https://raw.gitcode.com/user-images/assets/7665709/7ca2b12c-1220-461e-8d15-dbe88576ddce/image_809221972609227.png 'image_809221972609227.png')

切K模板存在两个逻辑：M/K/N循环（`ProcessBlockMKN`）和N/K/M循环（`ProcessBlockNKM`），以M/K/N循环为例，其代码逻辑如下图所示

```python
for N/singleCoreN:      # 33算法中AL1的m轴载入128*3的大小
    for M/384: # 33算法中AL1的m轴载入128*3的大小
        for K/384: # 33算法中AL1/BL1的k轴载入128*3的大小
            copy_gm_to_l1(AL1) # (384, 384)切块大小
            for singleCoreN/128: # 33算法中BL1的n轴单词载入128*3的大小
                copy_gm_to_l1(BL1)  # (384, 128)切块大小
```

## 走入条件

当前mat_mul_v3的TilingKey使用模板编程的方式实现，并根据5个模板参数控制走入的kernel：

- LoadMode: 全载方式，可选值包括`BASE_FULLLOAD`、`AL1_FULLLOAD`、`BL1_FULLLOAD`
- SplitCoreMode：分核方式，可选值包括`BASE_SPLIT_K`、`SINGLE_CORE_SPLIT_K`、`DETERMINISTIC_SPLIT_K`、`MULTI_CORE_SPLIT_K`、`SINGLE_CORE_NKM_SPLIT_K`、`SINGLE_CORE_SPLIT_K_GM_TO_L1`
- FixOpti：对齐方式，可选值包括`BASE_FIXOPTI`、`BASE_ENABLE_ALIGNOUT`、`VEC_NZ2ND_UNALIGNOUT`
- MixNd2Nz：nd2nz方式，可选值包括`MIXND2NZ_TRUE`、`MIXND2NZ_FALSE`、`MIXND2NZ_TRUE_PARALLEL`
- SpecialOpt：特定优化方式，可选值包括`K_NOT_SHIFT`、`K_SHIFT`

单核切K模板的走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_SPLIT_K_GM_TO_L1 **且** FixOpti 为 BASE_FIXOPTI
- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 SINGLE_CORE_NKM_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI **且** MixNd2Nz 为 MIXND2NZ_FALSE