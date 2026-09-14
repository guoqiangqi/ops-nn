阅读代码：/mnt/workspace/ops/ops-nn/matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_asw_cmct_tiling.cpp
/mnt/workspace/ops/ops-nn/matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_asw_cmct.h

当 asw cmct tiling data: {
            usedCoreNum:8,m:1216,n:2048,k:32,
            mL1:256,nL1:256,kL1:32,
            baseM:256,baseN:256,baseK:32,skSingleCoreK:32,
            mTailCnt:1,nTailCnt:1,
            mBaseTailSplitCnt:1,nBaseTailSplitCnt:1,
            mTailMain:0,nTailMain:0,
            shiftValue:13,l1BufferNum:4,l0cDB:1,ubDB:1,
            l2CacheDisable:0,sliceM:1,srcNdStride:1,innerBatch:1,
            batchDimAll:1,batchX3:3}
发生AIC ERROR，推断一下是什么原因导致的

