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
 *        TBMM扩展: x2 nbk/kbn批次居中非连续视图的 innerBatch因子约束、bmn输出(permY=[0,1,2])准入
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
    // 等 batch、共享列 bias、无 scale 和 A/Y 的 ND 格式已由公共校验保证。
    if (args_.cType == ge::DT_INT8) {
        return false;
    }
    const auto* permY = static_cast<const int64_t*>(
        context_->GetAttrs()->GetAttrPointer<gert::ContinuousVector>(NUM_TWO)->GetData());
    if (permY[BATCH_IDX] != 0L || permY[M_IDX] != 1L || permY[N_IDX] != 2L) {
        OP_LOGD(args_.opName, "IterBatch only supports permY=[0,1,2] bmn output.");
        return false;
    }
    if (batchInfo_->batchC <= compileInfo_.aicNum) {
        return false;
    }
    alignMValue_ = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    alignKValue_ = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    alignNValue_ = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    const uint64_t aBatchSize = alignMValue_ * alignKValue_ * args_.aDtypeSize;
    const uint64_t bBatchSize = alignKValue_ * alignNValue_ * args_.bDtypeSize;
    const uint64_t biasSize = args_.hasBias ? alignNValue_ * ge::GetSizeByDataType(args_.biasType) : 0UL;
    const uint64_t l1BatchSize = aBatchSize + bBatchSize + biasSize;
    if (l1BatchSize > compileInfo_.l1Size / DB_SIZE) {
        return false;
    }

    iterBatchL0A_ = ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE, aBatchSize);
    iterBatchL0B_ = ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE, bBatchSize);
    iterBatchL0C_ = ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE, alignMValue_ * alignNValue_ * DATA_SIZE_FP32);
    iterBatchL1_ = ops::FloorDiv(compileInfo_.l1Size / DB_SIZE, l1BatchSize);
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
    const auto* attrs = context_->GetAttrs();
    const auto* aPerm = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(0)->GetData());
    const auto* bPerm = static_cast<const int64_t*>(attrs->GetAttrPointer<gert::ContinuousVector>(1)->GetData());
    if (aPerm[BATCH_IDX] == 1L) {
        permX1_ = TBMMPermX1::PERM_X1_1_0_2;
    } else {
        permX1_ = args_.isATrans ? TBMMPermX1::PERM_X1_0_2_1 : TBMMPermX1::PERM_X1_0_1_2;
    }
    permX2_ = bPerm[BATCH_IDX] == 1L ? TBMMPermX2::PERM_X2_1_0_2 :
                                       (args_.isBTrans ? TBMMPermX2::PERM_X2_0_2_1 : TBMMPermX2::PERM_X2_0_1_2);
    const bool isBNonContiguous = permX2_ == TBMMPermX2::PERM_X2_1_0_2 ||
                                  (args_.isBTrans && context_->InputIsView(1UL) &&
                                   MatMulV3TilingHelper::IsTransposeNonContiguous(context_, 1UL));
    nonContiguousType_ = TBMMNonContiguousType::CONTIGUOUS;
    if (isBNonContiguous) {
        nonContiguousType_ = permX1_ == TBMMPermX1::PERM_X1_1_0_2 ? TBMMNonContiguousType::AB_NON_CONTIGUOUS :
                                                                    TBMMNonContiguousType::B_NON_CONTIGUOUS;
    }
    // 先按通用流程填充runInfo_(baseM/N/K/step/depth等, 服务l2CacheDisable与tCubeTiling一致性), iterbatch字段随后覆写
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    CalcIterBatch();
    CalcBaseBlock();

    // 与 BMM IterBatch 保持一致：长且非 256B 对齐的 N 使用 Fixpipe 1:2 优化。
    l0C2Out_ = args_.nValue * args_.bDtypeSize > BASIC_BLOCK_SIZE_256 &&
                       args_.nValue % (BASIC_BLOCK_SIZE_256 / args_.bDtypeSize) != 0 &&
                       compileInfo_.aivNum == compileInfo_.aicNum * NUM_TWO ?
                   TBMML0C2Out::ND_FIXPIPE_1_2 :
                   TBMML0C2Out::ON_THE_FLY;

    OP_LOGI(args_.opName,
            "In TBMM IterBatch module, temp iterBatchL0A is %lu, temp iterBatchL0B is %lu, temp iterBatchL0C is %lu, \
            temp iterBatchL1 is %lu, after calculation actual runInfo_.iterBatchL0 is %lu, runInfo_.iterBatchL1 is %lu, \
            runInfo_.baseM is %lu, runInfo_.baseN is %lu, runInfo_.baseK is %lu",
            iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_, runInfo_.iterBatchL0, runInfo_.iterBatchL1,
            runInfo_.baseM, runInfo_.baseN, runInfo_.baseK);
    return ge::GRAPH_SUCCESS;
}

void TransposeBatchMatMulIterBatchTiling::CalcIterBatch()
{
    constexpr uint64_t maxMmadCount = 8UL;
    constexpr uint64_t fullCopySize = 64 * 1024UL;
    const uint64_t batchSize = (alignMValue_ * alignKValue_ + alignKValue_ * alignNValue_) * args_.aDtypeSize;
    uint64_t batchPerCore = ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum);
    if (maxMmadCount * batchSize > fullCopySize) {
        batchPerCore = std::min(batchPerCore, maxMmadCount);
    }
    runInfo_.iterBatchL1 = std::min(iterBatchL1_, batchPerCore);
    // 与 BMM 一致：非连续 B 的 L1 batch 数必须整除内轴 batch。
    if (nonContiguousType_ != TBMMNonContiguousType::CONTIGUOUS) {
        runInfo_.innerBatch = batchInfo_->batchC;
        while (runInfo_.innerBatch % runInfo_.iterBatchL1 != 0UL) {
            --runInfo_.iterBatchL1;
        }
    }
    runInfo_.iterBatchL0 = std::max(std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, runInfo_.iterBatchL1}), 1UL);
}

void TransposeBatchMatMulIterBatchTiling::CalcBaseBlock()
{
    if (l0CanLoadBatch_) {
        runInfo_.baseM = alignMValue_;
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = alignKValue_;
        return;
    }
    const uint64_t l0AElements = compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize;
    const uint64_t l0BElements = compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize;
    // 固定 M/N/K 中的短轴；原来两个固定 K 的分支合并。
    if (alignKValue_ < std::min(alignMValue_, alignNValue_)) {
        runInfo_.baseK = alignKValue_;
        runInfo_.baseM = std::min(ops::FloorDiv(l0AElements, runInfo_.baseK), alignMValue_);
        runInfo_.baseN = std::min(ops::FloorDiv(l0BElements, runInfo_.baseK), alignNValue_);
    } else if (alignMValue_ < alignNValue_) {
        runInfo_.baseM = alignMValue_;
        runInfo_.baseK = std::min(ops::FloorDiv(l0AElements, runInfo_.baseM), alignKValue_);
        runInfo_.baseN = std::min(ops::FloorDiv(l0BElements, runInfo_.baseK), alignNValue_);
    } else {
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = std::min(ops::FloorDiv(l0BElements, runInfo_.baseN), alignKValue_);
        runInfo_.baseM = std::min(ops::FloorDiv(l0AElements, runInfo_.baseK), alignMValue_);
    }
    if (args_.hasBias) {
        runInfo_.baseN = std::min(runInfo_.baseN, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32);
    }
    const uint64_t l0CElements = compileInfo_.l0CSize / DB_SIZE / DATA_SIZE_FP32;
    if (runInfo_.baseM >= runInfo_.baseN) {
        runInfo_.baseM = std::min(runInfo_.baseM, ops::FloorDiv(l0CElements, runInfo_.baseN));
    } else {
        runInfo_.baseN = std::min(runInfo_.baseN, ops::FloorDiv(l0CElements, runInfo_.baseM));
    }
    runInfo_.baseM = ops::FloorAlign(std::max(runInfo_.baseM, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    runInfo_.baseN = ops::FloorAlign(std::max(runInfo_.baseN, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    runInfo_.baseK = ops::FloorAlign(std::max(runInfo_.baseK, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
}

uint64_t TransposeBatchMatMulIterBatchTiling::GetTilingKey() const
{
    return TBMMTilingKey()
        .SetApiLevel(TBMMApiLevel::TBMM_TENSOR_LEVEL)
        .SetPermX1(permX1_)
        .SetPermX2(permX2_)
        .SetBatchSplitMode(TBMMBatchSplit::BATCH_SPLIT_FALSE)
        .SetPermY(TBMMPermY::PERM_Y_0_1_2)
        .SetModel(TBMMModel::TBMM_ITER_BATCH)
        .SetL0C2Out(l0C2Out_)
        .SetNonContiguousType(nonContiguousType_)
        .GetTilingKey();
}

uint64_t TransposeBatchMatMulIterBatchTiling::GetNumBlocks() const { return compileInfo_.aicNum; }

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
}

ge::graphStatus TransposeBatchMatMulIterBatchTiling::GetTilingDataProcess(BatchMatMulV3TilingData& tilingData) const
{
    tilingData.batchSplitFactor = 1;
    const auto ret = MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // iterbatch 全矩阵驻留 L1，沿用 BMM iterbatch 的完整 M/N/K cache 判断口径。
    tilingData.matMulTilingData.l2CacheDisable = SetDisableL2cache(args_.mValue, args_.kValue, args_.kValue,
                                                                   args_.nValue);
    return ge::GRAPH_SUCCESS;
}

} // namespace transpose_batch_mat_mul_advanced
} // namespace optiling
