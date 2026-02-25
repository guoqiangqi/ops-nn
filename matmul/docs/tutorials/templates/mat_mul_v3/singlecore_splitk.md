# mat_mul_v3 - 单核切K模板

## 涉及模板头文件

- MatMulSingleCoreSplitKKernel
- MatMulSingleCoreSplitKKernelGmToL1
- MatMulUnAlignedSingleCoreSplitKKernel
- MatMulUnAlignedSingleCoreSplitKKernelGmToL1


## 计算流程图

![sc_split_k_compute_flow](../../../figures/mmv3_sc_split_k_compute_flow.png)

## 概述

将传统的(m, n, k)的循环顺序转变为(m, k, n)的循环遍历顺序，从而将矩阵A的搬运提取到无关轴n外部，减少矩阵A的重复搬运

![A](../../../figures/mmv3_sc_split_k_A.png)

![B](../../../figures/mmv3_sc_split_k_B.png)

切K模板存在两个逻辑：M/K/N循环（`ProcessBlockMKN`）和N/K/M循环（`ProcessBlockNKM`），以M/K/N循环为例，其代码逻辑如下图所示

```python
for N/singleCoreN:     				# 33算法中AL1的m轴载入128*3的大小
	for M/384:						# 33算法中AL1的m轴载入128*3的大小
        for K/384:					# 33算法中AL1/BL1的k轴载入128*3的大小
            copy_gm_to_l1(AL1)		# (384, 384)切块大小
            for singleCoreN/128:	# 33算法中BL1的n轴单词载入128*3的大小
                copy_gm_to_l1(BL1)  # (384, 128)切块大小
```

- A矩阵大小为(384, k)，B矩阵大小为(k, singleCoreN)
- M/K/N循环中总数据搬运量为：`(k*m*n/singleCoreN) + (m*n*k)/384 * dtype_size`
- N/K/M循环中总数据搬运量为：`(k*n*m/singleCoreM) + (m*n*k)/384 * dtype_size`

对比基础模板的数据搬运量`(k*n*m)/baseM + (m*n*k)/baseN`，单核切K模板可以显著降低输入输出的搬运量，但会增加输出的数据量（`m*n*k/384 * dtype_size`）。



由于L0C大小限制，遍历n周过程中需要将输出搬至DDR中，同时为了保证精度需按FP32搬出，并在DDR上做FP32累加，因此增加了数据搬出量



基础模板

- 搬入量：`(n/n0)*m*k+(m/m0)*k*n`
- 搬出量：`m*n`

单核切K模板

- 搬入量：`(n/nSingleCore)*m*k+(m/m0)*k*n`
- 搬出量：`(k/kL1)*m*n`

相比基础模板，单核切K模板的搬入量减少`(n/n0-n/nSingleCore)*m*k`，搬出量增加`(k/kL1-1)*m*n`；通过将搬入置换成搬出，并尽量减少至少的搬出，从而达到提升性能的目的


















