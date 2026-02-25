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

![base_](../../../figures/mmv3_base_compute_flow.png)


## 概述

将输出矩阵 M*N，根据tiling分成多个基本块（尺寸为baseM * baseN），M/N方向可能非整除，尾块用mTail和nTail表示。

m方向基本块个数：`mCnt = ceil(M, baseM)`

n方向基本块个数：`nCnt = ceil(N, baseN)`

根据实际使用的coreNum，计算每个core需要处理多少个基本块，将所有的基本块均匀分布到不同的core上进行计算。

根据mCnt和nCnt与coreNum的关系选择遍历方式，当前有2种遍历方式：行优先和列优先。

![行优先](../../../figures/mmv3_base_row_major.png)

![](../../../figures/mmv3_column_major.png)

每个block内，for循环遍历各个基本块，根据输出基本块的大小和位置，计算出对应输入的数据量和位置，送入matmul的api，计算出输出结果。

```C++
/* base模板计算流程代码（部分） */

// Init函数中，计算基本块大小、尾块大小、每个core处理的基本块数量等必要数据
	params_.blockBaseM = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseM);
    params_.blockBaseN = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseN);
    params_.mTileCntL2 = static_cast<uint64_t>(tilingL2.mTileCntL2); // M方向的Tile份数
    params_.nTileCntL2 = static_cast<uint64_t>(tilingL2.nTileCntL2); // N方向的Tile份数
    params_.mTotalCnt =
        (static_cast<uint64_t>(matmulTilingData_->matmulTiling.M) + matmulTilingData_->matmulTiling.singleCoreM - 1) /
        matmulTilingData_->matmulTiling.singleCoreM; // m方向上共分多少个base块
    params_.nTotalCnt =
        (static_cast<uint64_t>(matmulTilingData_->matmulTiling.N) + matmulTilingData_->matmulTiling.singleCoreN - 1) /
        matmulTilingData_->matmulTiling.singleCoreN; // n方向上共分多少个base块
    params_.nBaseTail =
        static_cast<uint64_t>(matmulTilingData_->matmulTiling.N) - (params_.nTotalCnt - 1) *
        matmulTilingData_->matmulTiling.singleCoreN; // n方向上的base尾块
    params_.mBaseTail =
        static_cast<uint64_t>(matmulTilingData_->matmulTiling.M) - (params_.mTotalCnt - 1) *
        matmulTilingData_->matmulTiling.singleCoreM; // m方向上的base尾块
    params_.singleCoreM = 0;
    params_.singleCoreN = 0;
    params_.blockIdxStart = 0;
    params_.blockIdxEnd = 0;
    params_.index = 0;
    // mCnt和nCnt需要添加约束，否则可能会地址超限，当前tiling保证mTileCntL2和nTileCntL2合法性
    // 需要保证mTileCntL2和nTileCntL2的切分策略正好满足整块+尾块的处理
    params_.mCnt = (params_.mTotalCnt + params_.mTileCntL2 - 1) / params_.mTileCntL2; // 每一份mTile包含的base块个数
    params_.nCnt = (params_.nTotalCnt + params_.nTileCntL2 - 1) / params_.nTileCntL2; // 每一份nTile包含的base块个数
    if (tilingL2.mTileBlock > 0 && tilingL2.nTileBlock > 0) {
        params_.mCnt = tilingL2.mTileBlock;
        params_.nCnt = tilingL2.nTileBlock;
    }
    params_.totalTileCnt = params_.mCnt * params_.nCnt; // 所有的基本块个数

    params_.mCntTail = params_.mTotalCnt - (params_.mTileCntL2 - 1) * params_.mCnt; // M方向上mTile尾块里的base块的个数
    params_.nCntTail = params_.nTotalCnt - (params_.nTileCntL2 - 1) * params_.nCnt; // M方向上nTile尾块里的base块的个数
    params_.round = (params_.totalTileCnt + matmulTilingData_->matmulTiling.usedCoreNum - 1) /
        matmulTilingData_->matmulTiling.usedCoreNum; // 每一个core最大做base块计算的次数
    params_.realRound = 0; // 单核做多少次base块计算
    params_.preCoreNum = params_.totalTileCnt % matmulTilingData_->matmulTiling.usedCoreNum; // 从core0开始，有多少个core会多做一次base块
	params_.mCntUse = params_.mCnt;
    params_.nCntUse = params_.nCnt;

// Process函数中，每个core遍历基本块，计算输出结果
	bool reverse = true; // 在多轮计算之间采用“Z”型循环展开遍历，增加数据复用，提高L2命中率
    for (uint64_t mTileIndex = 0; mTileIndex < block_.params_.mTileCntL2; mTileIndex++) {
        reverse = !reverse; 
        for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < block_.params_.nTileCntL2; nTileIndexTemp++) {
            uint64_t nTileIndex = reverse ? (block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
            block_.UpdateBlockCnt(mTileIndex, nTileIndex); // 判断当前m方向、n方向是否到达尾块
            block_.InitBlockIndex(index);
            for (uint64_t j = 0; j < block_.params_.realRound; j++) {
                if (block_.params_.rowOrder == 0) {
                    block_.UpdateBasicIndex(j); // 使能错位分核更新Index
                }
                if (block_.params_.index < block_.params_.totalTileCnt) {
                    block_.UpdateBlockParams(mTileIndex, nTileIndex);

                    block_.template CalcGMOffset<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mTileIndex, nTileIndex); // 计算左矩阵输入、右矩阵输入、bias、矩阵输出的GM偏移

                    mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN,
                        block_.matmulTilingData_->matmulTiling.singleCoreK); // 设置Matmul单核计算的形状（singleCoreM、singleCoreN、singleCoreK）
                    mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], block_.params_.isTransposeA); // 设置矩阵乘的左矩阵A
                    mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], block_.params_.isTransposeB); // 设置矩阵乘的右矩阵B
                    if (block_.matmulTilingData_->matmulTiling.isBias) {
                        mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]); // 设置矩阵乘的Bias
                    }
                    mm_.Iterate(); // 每调用一次Iterate()，会计算出一块C矩阵输出
                    mm_.GetTensorC(cGlobal_[block_.offset_.offsetC], enAtomic); // Iterate()后，获取C矩阵输出到GM
                }
                block_.UpdateBlockIndex(); // 更新下一个基本块计算的索引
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

base模板是mat_mul_v3算子在非特殊场景下走入的默认模板



模板梳理文档

特殊场景

不体现具体细节条件

## 内存层级

