/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file transpose_batch_mat_mul_iterbatch_tiling.cpp
 * \brief TransposeBatchMatMul iterbatch模板tiling, tiling计算参照batchmatmul_v3_iterbatch_basicapi_tiling:
 *        iterBatchL1/iterBatchL0推导、L0装载与0.8均衡率准入、baseM/N/K四象限调整;
 *        TBMM扩展: x2 nbk/kbn批次居中非连续视图(transBatchB)innerBatch因子约束、bmn输出(permY=[0,1,2])准入
 */

#include "transpose_batch_mat_mul_iterbatch_tiling.h"
#include "transpose_batch_mat_mul_tiling_strategy.h"
#include "transpose_batch_mat_mul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace optiling {
namespace transpose_batch_mat_mul_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(TransposeBatchMatMul, TransposeBatchMatMulIterBatchTiling, DAV_3510, ITER_BATCH);

bool TransposeBatchMatMulIterBatchTiling::IsCapable()
{
    // iterbatch输出为自然批次前置(bmn)布局, 仅permY=[0,1,2]支持(Blaze iterbatch kernel约束)
    GetTransposeBatchMatMulInfo();
    if (permY_ != TBMMPermY::PERM_Y_0_1_2) {
        OP_LOGD(args_.opName, "IterBatch only supports permY=[0,1,2] bmn output.");
        return false;
    }
    if (args_.aFormat == ge::FORMAT_FRACTAL_NZ || args_.bFormat == ge::FORMAT_FRACTAL_NZ ||
        args_.outFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGD(args_.opName, "[iterbatch] The NZ format is not supported in this strategy.");
        return false;
    }
    if (args_.hasScale) {
        OP_LOGD(args_.opName, "[iterbatch] The scale input is not supported in this strategy.");
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        return false;
    }
    // 等batch已由TransposeBatchMatMulTiling::GetBatchInfo保证
    if (batchInfo_->batchC <= compileInfo_.aicNum) {
        return false;
    }
    alignMValue_ = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    alignKValue_ = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    alignNValue_ = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignBiasSize = 0UL;
    if (args_.hasBias) {
        alignBiasSize = alignNValue_ * ge::GetSizeByDataType(args_.biasType);
    }
    if (((alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize) * DB_SIZE >
        compileInfo_.l1Size) {
        return false;
    }

    iterBatchL0A_ = ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE, alignMValue_ * alignKValue_ * args_.aDtypeSize);
    iterBatchL0B_ = ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE, alignKValue_ * alignNValue_ * args_.aDtypeSize);
    iterBatchL0C_ = ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE, alignMValue_ * alignNValue_ * DATA_SIZE_FP32);
    iterBatchL1_ = ops::FloorDiv(
        compileInfo_.l1Size / DB_SIZE,
        (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize + alignBiasSize);
    l0CanLoadBatch_ = (std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_}) >= 1UL);
    if (args_.hasBias) {
        uint64_t iterBatchBiasBt = ops::FloorDiv(compileInfo_.btSize / DB_SIZE, alignNValue_ * DATA_SIZE_FP32);
        l0CanLoadBatch_ = l0CanLoadBatch_ && (iterBatchBiasBt >= 1UL);
    }
    constexpr static double defaultBalanceOfBatch = 0.8;
    if (!l0CanLoadBatch_) {
        // if l0 can not load multi part of batch, cal to avoid formulate unbalance issue.
        double avgIterBatch = static_cast<double>(batchInfo_->batchC) / static_cast<double>(compileInfo_.aicNum);
        double actualMaxIterBatch = static_cast<double>(
            ops::CeilDiv(ops::CeilDiv(batchInfo_->batchC, iterBatchL1_), compileInfo_.aicNum) * iterBatchL1_);
        double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch;
        if (balanceRateOfBatch < defaultBalanceOfBatch) {
            OP_LOGI(args_.opName, "FormulateBalanceRate lower than 0.8, unable to enter in tbmm iterbatch module");
            return false;
        }
    }
    OP_LOGI(args_.opName, "Enter TransposeBatchMatMul iterbatch module.");
    return true;
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::DoOpTiling()
{
    // 先按通用流程填充runInfo_(baseM/N/K/step/depth等, 服务l2CacheDisable与tCubeTiling一致性), iterbatch字段随后覆写
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    constexpr uint64_t mmadCount = 8UL;            // cube count which will cause issuequene
    constexpr uint64_t fullCopySize = 64 * 1024UL; // datasize moving once which can use full of bandwith
    if (mmadCount * (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize > fullCopySize) {
        runInfo_.iterBatchL1 = std::min(
            {iterBatchL1_, mmadCount, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1, mmadCount}), 1UL);
    } else {
        runInfo_.iterBatchL1 = std::min({iterBatchL1_, ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum)});
        runInfo_.iterBatchL0 = std::max(std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1}),
                                        1UL);
    }

    // x2批次居中(nbk/kbn)非连续视图: 参照BMM, iterBatchL1取innerBatch的因子
    if (transBatchB_ != 0) {
        runInfo_.innerBatch = batchInfo_->batchC;
        uint64_t upperBound = std::min(runInfo_.innerBatch, runInfo_.iterBatchL1);
        uint64_t iterBatchL1 = 1;
        for (uint64_t x = upperBound; x >= 1UL; --x) {
            if (runInfo_.innerBatch % x == 0UL) {
                iterBatchL1 = x;
                break;
            }
        }
        runInfo_.iterBatchL1 = iterBatchL1;
        runInfo_.iterBatchL0 = std::max(
            std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL0, runInfo_.iterBatchL1}), 1UL);
    }

    if (l0CanLoadBatch_) { // l0 can load multi batch, baseM,N,K equals to aligned ori m,n,k
        runInfo_.baseM = alignMValue_;
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = alignKValue_;
    } else { // l0 cannot load multi batch, adjust baseM, baseN, baseK for l0
        // adjust basic block by l0a/l0b shape, choice small side of small matrix
        if ((alignMValue_ < alignNValue_) && (alignMValue_ > alignKValue_)) { // fix K from mat A, adjust m,n
            runInfo_.baseK = alignKValue_;
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ < alignNValue_) && (alignMValue_ <= alignKValue_)) { // fix M from mat A, adjust K,N
            runInfo_.baseM = alignMValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseM),
                                      alignKValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ > alignKValue_)) { // fix K from mat B, adjust M,N
            runInfo_.baseK = alignKValue_;
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseK),
                                      alignNValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ <= alignKValue_)) { // fix N from mat B, adjust M,K
            runInfo_.baseN = alignNValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize, runInfo_.baseN),
                                      alignKValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize, runInfo_.baseK),
                                      alignMValue_);
        }
        // baseN满足BT大小
        if (args_.hasBias) {
            runInfo_.baseN = std::min(runInfo_.baseN, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32);
        }
        // adjust basic block by l0c shape
        if (runInfo_.baseM >= runInfo_.baseN) {
            runInfo_.baseM = std::min(runInfo_.baseM,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseN));
        } else {
            runInfo_.baseN = std::min(runInfo_.baseN,
                                      ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR, runInfo_.baseM));
        }
        runInfo_.baseM = ops::FloorAlign(std::max(runInfo_.baseM, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseN = ops::FloorAlign(std::max(runInfo_.baseN, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = ops::FloorAlign(std::max(runInfo_.baseK, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    }

    OP_LOGI(args_.opName,
            "In TBMM IterBatch module, temp iterBatchL0A is %lu, temp iterBatchL0B is %lu, temp iterBatchL0C is %lu, \
            temp iterBatchL1 is %lu, after calculation actual runInfo_.iterBatchL0 is %lu, runInfo_.iterBatchL1 is %lu, \
            runInfo_.baseM is %lu, runInfo_.baseN is %lu, runInfo_.baseK is %lu",
            iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_, runInfo_.iterBatchL0, runInfo_.iterBatchL1,
            runInfo_.baseM, runInfo_.baseN, runInfo_.baseK);
    return ge::GRAPH_SUCCESS;
}

void TransposeBatchMatMulIterBatchTiling::GetTransposeBatchMatMulInfo()
{
    auto attrs = context_->GetAttrs();
    const gert::ContinuousVector* aPermList = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    const gert::ContinuousVector* bPermList = attrs->GetAttrPointer<gert::ContinuousVector>(1);
    const gert::ContinuousVector* yPermList = attrs->GetAttrPointer<gert::ContinuousVector>(NUM_TWO);
    const int64_t* aPerm = static_cast<const int64_t*>(aPermList->GetData());
    if ((aPerm[BATCH_IDX] == 1L) && (aPerm[M_IDX] == 0L) && (aPerm[KA_IDX] == NUM_TWO)) {
        permX1_ = TBMMPermX1::PERM_X1_1_0_2;
    } else if ((aPerm[BATCH_IDX] == 0L) && (aPerm[M_IDX] == 1L) && (aPerm[KA_IDX] == NUM_TWO)) {
        permX1_ = TBMMPermX1::PERM_X1_0_1_2;
    } else if (aPerm[BATCH_IDX] == 0L && aPerm[M_IDX] == NUM_TWO && aPerm[KA_IDX] == 1L) {
        permX1_ = TBMMPermX1::PERM_X1_0_2_1;
    }
    const int64_t* bPerm = static_cast<const int64_t*>(bPermList->GetData());
    if ((bPerm[BATCH_IDX] == 0L) && (bPerm[KB_IDX] == NUM_TWO) && (bPerm[N_IDX] == 1L)) {
        permX2_ = TBMMPermX2::PERM_X2_0_2_1;
    } else if ((bPerm[BATCH_IDX] == 1L) && (bPerm[KB_IDX] == 0L) && (bPerm[N_IDX] == NUM_TWO)) {
        permX2_ = TBMMPermX2::PERM_X2_1_0_2; // kbn: x2实际存储(k,b,n), n连续
    } else {
        permX2_ = TBMMPermX2::PERM_X2_0_1_2;
    }
    const int64_t* yPerm = static_cast<const int64_t*>(yPermList->GetData());
    if ((yPerm[BATCH_IDX] == 0L) && (yPerm[M_IDX] == 1L) && (yPerm[N_IDX] == NUM_TWO)) {
        permY_ = TBMMPermY::PERM_Y_0_1_2; // 输出(B,M,N)批次前置布局
    } else {
        permY_ = TBMMPermY::PERM_Y_1_0_2; // 输出(M,B,N)批次居中布局
    }
    // 检测x2批次居中非连续视图:
    // - kbn(permX2=[1,0,2]): perm直接推导, x2为(k,b,n)存储形状(连续), 无需stride检测
    // - nbk(permX2=[0,2,1]): 换轴视图(b,n,k)stride降序索引{1,0,2}检测;
    //   InputIsView前置守卫避免无stride信息场景(如TTK kernel模式)触发helper的nullptr报错
    bool isBTransNonContiguous = context_->InputIsView(1UL) &&
                                 matmul_v3_advanced::MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 1UL);
    if (permX2_ == TBMMPermX2::PERM_X2_1_0_2) {
        transBatchB_ = 2U; // kbn: 存储(k,b,n), n连续, Blaze运行期ND模式布局
    } else {
        transBatchB_ = (isBTransNonContiguous && permX2_ == TBMMPermX2::PERM_X2_0_2_1) ? 1U : 0U; // nbk
    }
}

uint64_t TransposeBatchMatMulIterBatchTiling::GetTilingKey() const
{
    uint64_t tilingKey = TBMMTilingKey()
                             .SetApiLevel(TBMMApiLevel::TBMM_TENSOR_LEVEL)
                             .SetPermX1(permX1_)
                             .SetPermX2(permX2_)
                             .SetBatchSplitMode(TBMMBatchSplit::BATCH_SPLIT_FALSE)
                             .SetPermY(TBMMPermY::PERM_Y_0_1_2)
                             .SetIterModel(TBMMIterModel::ITER_BATCH)
                             .GetTilingKey();
    return tilingKey;
}

uint64_t TransposeBatchMatMulIterBatchTiling::GetNumBlocks() const { return compileInfo_.aicNum; }

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const
{
    tilingData.batchSplitFactor = 1;
    tilingData.transBatchB = transBatchB_;
    tilingData.transBatchC = 1U; // iterbatch仅bmn输出(准入保证)
    return MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
}

} // namespace transpose_batch_mat_mul_advanced
} // namespace optiling
