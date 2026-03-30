# mat_mul_v3 - base模板

## 涉及模板头文件

- MatmulBaseKernel
- MatmulBaseUnAlignedKernel
- MatmulBaseKernelAL1FullLoad
- MatmulBaseKernelBL1FullLoad
- MatmulBaseUnAlignedKernelBL1FullLoad
- MatmulCvpBaseKernel
- MatmulBaseAToNZWithBL1FixpipeKernel
- MatmulBaseUnalignedNKernel

## 计算流程图

![image_229148952170824.png](https://raw.gitcode.com/user-images/assets/7665709/e1d03951-7ca4-4d47-b0da-3b4509ddf8b1/image_229148952170824.png 'image_229148952170824.png')

## 概述

下面介绍数据类型采用fp16、L0C上以fp32累加的矩阵运算场景。采用M、N方向分核，将输出矩阵 M*N，根据tiling分成多个基本块（尺寸为baseM * baseN），搬入L0A/L0B、搬出L0C时的tiling数据块尺寸为L0baseM * L0baseN。

m方向基本块个数：`mCnt = ceil(M, baseM)`

n方向基本块个数：`nCnt = ceil(N, baseN)`

根据实际使用的coreNum，计算每个core需要处理多少个基本块，将所有的基本块均匀分布到不同的core上进行计算。
每个基本任务块需要搬运$baseM * K+K * baseN $的数据、计算得到$baseM * baseN$的结果并搬出。由此产生约束：

- $baseM * K+K * baseN <= L1Size $
- $L0baseM * K <= L0ASize $
- $L0baseN * K <= L0BSize $
- $L0baseM * L0baseN <= L0CSize $
- $baseM = L0baseM $
- $baseN = L0baseN$

根据mCnt和nCnt与coreNum的关系选择遍历方式，当前有2种遍历方式：行优先和列优先。

![image_184781455197661.png](https://raw.gitcode.com/user-images/assets/7665709/c4c91ec9-19f2-4677-a628-24af90571577/image_184781455197661.png 'image_184781455197661.png')

![image_502604176282422.png](https://raw.gitcode.com/user-images/assets/7665709/a965306c-5059-4f5c-86df-56f7f48bae77/image_502604176282422.png 'image_502604176282422.png')

每个block内，for循环遍历各个基本块，根据输出基本块的大小和位置，计算出对应输入的数据量和位置，送入matmul的api，计算出输出结果。base模板计算流程伪代码如下：

```C++
// 计算基本块大小、尾块大小、每个core处理的基本块数量等必要数据
params.updateinfo();

// 每个core遍历基本块，计算输出结果
for (uint64_t mTileIndex = 0; mTileIndex < mTileCntL2; mTileIndex++) {
	for (uint64_t nTileIndex = 0; nTileIndex < nTileCntL2; nTileIndex++) {
		block_.UpdateBlockCnt(mTileIndex, nTileIndex);
		block_.InitBlockIndex(index);
		for (uint64_t j = 0; j < block_.params_.realRound; j++) {
			// 计算左矩阵输入、右矩阵输入、bias、矩阵输出的GM偏移
			block_.template CalcGMOffset<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mTileIndex, nTileIndex); 
			// 设置Matmul单核计算的形状（singleCoreM、singleCoreN、singleCoreK）                    
			mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN,
			block_.matmulTilingData_->matmulTiling.singleCoreK); 
			SetTensorA();
			SetTensorB();
			mm_.Iterate(); 
			mm_.GetTensorC(); 
			block_.UpdateBlockIndex(); 
		}
	}
}
```

## TilingKey

当前mat_mul_v3的TilingKey使用模板编程的方式实现，并根据5个模板参数控制走入的kernel：

- LoadMode: 全载方式，可选值包括`BASE_FULLLOAD`、`AL1_FULLLOAD`、`BL1_FULLLOAD`
- SplitCoreMode：分核方式，可选值包括`BASE_SPLIT_K`、`SINGLE_CORE_SPLIT_K`、`DETERMINISTIC_SPLIT_K`、`MULTI_CORE_SPLIT_K`、`SINGLE_CORE_NKM_SPLIT_K`、`SINGLE_CORE_SPLIT_K_GM_TO_L1`
- FixOpti：对齐方式，可选值包括`BASE_FIXOPTI`、`BASE_ENABLE_ALIGNOUT`、`VEC_NZ2ND_UNALIGNOUT`
- MixNd2Nz：nd2nz方式，可选值包括`MIXND2NZ_TRUE`、`MIXND2NZ_FALSE`、`MIXND2NZ_TRUE_PARALLEL`
- SpecialOpt：特定优化方式，可选值包括`K_NOT_SHIFT`、`K_SHIFT`

## 走入条件

base模板是mat_mul_v3算子在非特殊场景下走入的默认模板，走入场景包括：

- LoadMode 为 BASE_FULLLOAD **且** SplitCoreMode 为 BASE_SPLIT_K **且** FixOpti 为 BASE_FIXOPTI