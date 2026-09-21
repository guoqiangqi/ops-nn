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
 * \file batch_matmul_v3_asw_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_asw_tiling.h"

#include <sstream>

#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswTiling, DAV_3510, BASE);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswTiling, DAV_RESV, BASE); // supportMmadS8S4平台

ge::graphStatus BatchMatMulV3AswTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);

    runInfo_.mixInfo.ubDB = runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 <= compileInfo_.ubSize ? DB_SIZE : 1UL;

    // 特殊处理3D非连续场景
    if (IsInputNonContiguousTranspose(context_, 0UL) && IsInputNonContiguousTranspose(context_, 1UL)) {
        runInfo_.innerBatch = batchInfo_->batchC;
    }
    // 确认是否切换tensor api
    CheckTensorApiSupport();
    return ge::GRAPH_SUCCESS;
}

void BatchMatMulV3AswTiling::CheckTensorApiSupport()
{
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    bool isNonContiguous = IsInputNonContiguousTranspose(context_, 0UL) && IsInputNonContiguousTranspose(context_, 1UL);
    // FP32切K判断
    bool isFp32 = (args_.aType == ge::DT_FLOAT && args_.bType == ge::DT_FLOAT);
    bool isNdFormat = (args_.aFormat == ge::FORMAT_ND && args_.bFormat == ge::FORMAT_ND);
    uint64_t fp32SplitKThreshold = args_.kValue > FP32_K_SWITCH_BASE ? FP32_SPLIT_K_BASE2 : FP32_SPLIT_K_BASE1;
    bool isSplitK = false;
    // 连续且非全载场景才支持切K
    if (!isNonContiguous && isFp32 && !args_.isHf32 && isNdFormat && args_.kValue > fp32SplitKThreshold &&
        fullLoad_ == MatMulV3FullLoad::NONE_FULL_LOAD) {
        isSplitK = true;
    }
    // 非切K且连续场景下才允许切换tensor api实现
    apiLevel_ = (isBatchMatmul && !isNonContiguous && !isSplitK && !args_.isAvoidTensorApi) ?
                    MatMulV3ApiLevel::TENSOR_LEVEL :
                    MatMulV3ApiLevel::HIGH_LEVEL;
    // 1952当前只支持基础API
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        apiLevel_ = MatMulV3ApiLevel::HIGH_LEVEL;
    }
    batchModel_ = (apiLevel_ == MatMulV3ApiLevel::TENSOR_LEVEL) ? MatMulV3BatchModel::BROADCAST_BATCH_MODEL :
                                                                  MatMulV3BatchModel::BATCH_MODEL;
}

uint64_t BatchMatMulV3AswTiling::GetTilingKey() const
{
    if (tilingKeyObj != nullptr) {
        tilingKeyObj->SetTrans(args_.isATrans, args_.isBTrans);
        tilingKeyObj->SetModel(MatMulV3Model::BASIC);
        return tilingKeyObj->GetTilingKey();
    }
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetBatchModel(batchModel_)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

uint64_t BatchMatMulV3AswTiling::GetNumBlocks() const { return compileInfo_.aicNum; }

ge::graphStatus BatchMatMulV3AswTiling::GetTilingData(TilingResult& tiling) const
{
    ge::graphStatus ret = GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
    if (ret == ge::GRAPH_SUCCESS && tiling.tilingData != nullptr) {
        PrintTilingData(*static_cast<const BatchMatMulV3TilingData*>(tiling.tilingData.get()));
    }
    return ret;
}

// 以 JSON 格式打印 tilingData 全部字段，便于定位 tiling 问题
void BatchMatMulV3AswTiling::PrintTilingData(const BatchMatMulV3TilingData& tilingData) const
{
    const auto& m = tilingData.matMulTilingData;
    const auto& c = m.tCubeTiling;
    std::ostringstream oss;
    oss << "{\"matMulTilingData\":{\"tCubeTiling\":{\"usedCoreNum\":" << c.usedCoreNum << ",\"M\":" << c.M
        << ",\"N\":" << c.N << ",\"Ka\":" << c.Ka << ",\"Kb\":" << c.Kb << ",\"singleCoreM\":" << c.singleCoreM
        << ",\"singleCoreN\":" << c.singleCoreN << ",\"singleCoreK\":" << c.singleCoreK << ",\"baseM\":" << c.baseM
        << ",\"baseN\":" << c.baseN << ",\"baseK\":" << c.baseK << ",\"depthA1\":" << c.depthA1
        << ",\"depthB1\":" << c.depthB1 << ",\"stepM\":" << c.stepM << ",\"stepN\":" << c.stepN
        << ",\"isBias\":" << c.isBias << ",\"transLength\":" << c.transLength << ",\"iterateOrder\":" << c.iterateOrder
        << ",\"shareMode\":" << c.shareMode << ",\"shareL1Size\":" << c.shareL1Size
        << ",\"shareL0CSize\":" << c.shareL0CSize << ",\"shareUbSize\":" << c.shareUbSize << ",\"batchM\":" << c.batchM
        << ",\"batchN\":" << c.batchN << ",\"singleBatchM\":" << c.singleBatchM
        << ",\"singleBatchN\":" << c.singleBatchN << ",\"stepKa\":" << c.stepKa << ",\"stepKb\":" << c.stepKb
        << ",\"depthAL1CacheUB\":" << c.depthAL1CacheUB << ",\"depthBL1CacheUB\":" << c.depthBL1CacheUB
        << ",\"dbL0A\":" << c.dbL0A << ",\"dbL0B\":" << c.dbL0B << ",\"dbL0C\":" << c.dbL0C
        << ",\"ALayoutInfoB\":" << c.ALayoutInfoB << ",\"ALayoutInfoS\":" << c.ALayoutInfoS
        << ",\"ALayoutInfoN\":" << c.ALayoutInfoN << ",\"ALayoutInfoG\":" << c.ALayoutInfoG
        << ",\"ALayoutInfoD\":" << c.ALayoutInfoD << ",\"BLayoutInfoB\":" << c.BLayoutInfoB
        << ",\"BLayoutInfoS\":" << c.BLayoutInfoS << ",\"BLayoutInfoN\":" << c.BLayoutInfoN
        << ",\"BLayoutInfoG\":" << c.BLayoutInfoG << ",\"BLayoutInfoD\":" << c.BLayoutInfoD
        << ",\"CLayoutInfoB\":" << c.CLayoutInfoB << ",\"CLayoutInfoS1\":" << c.CLayoutInfoS1
        << ",\"CLayoutInfoN\":" << c.CLayoutInfoN << ",\"CLayoutInfoG\":" << c.CLayoutInfoG
        << ",\"CLayoutInfoS2\":" << c.CLayoutInfoS2 << ",\"BatchNum\":" << c.BatchNum
        << ",\"mxTypePara\":" << c.mxTypePara << "},\"mTailCnt\":" << m.mTailCnt << ",\"nTailCnt\":" << m.nTailCnt
        << ",\"kTailCnt\":" << m.kTailCnt << ",\"mBaseTailSplitCnt\":" << m.mBaseTailSplitCnt
        << ",\"nBaseTailSplitCnt\":" << m.nBaseTailSplitCnt << ",\"mTailMain\":" << m.mTailMain
        << ",\"nTailMain\":" << m.nTailMain << ",\"mmadParam\":" << m.mmadParam
        << ",\"aswWindowLen\":" << m.aswWindowLen << ",\"l2CacheDisable\":" << static_cast<uint32_t>(m.l2CacheDisable)
        << "},\"aBatchDimAll\":" << tilingData.aBatchDimAll << ",\"bBatchDimAll\":" << tilingData.bBatchDimAll
        << ",\"cBatchDimAll\":" << tilingData.cBatchDimAll << ",\"biasBatchDimAll\":" << tilingData.biasBatchDimAll
        << ",\"aBatchDim0\":" << tilingData.aBatchDim0 << ",\"bBatchDim0\":" << tilingData.bBatchDim0
        << ",\"cBatchDim0\":" << tilingData.cBatchDim0 << ",\"aBatchDim1\":" << tilingData.aBatchDim1
        << ",\"bBatchDim1\":" << tilingData.bBatchDim1 << ",\"cBatchDim1\":" << tilingData.cBatchDim1
        << ",\"aBatchDim2\":" << tilingData.aBatchDim2 << ",\"bBatchDim2\":" << tilingData.bBatchDim2
        << ",\"cBatchDim2\":" << tilingData.cBatchDim2 << ",\"aBatchDim3\":" << tilingData.aBatchDim3
        << ",\"bBatchDim3\":" << tilingData.bBatchDim3 << ",\"cBatchDim3\":" << tilingData.cBatchDim3
        << ",\"iterBatch\":" << tilingData.iterBatch << ",\"batchOutNum\":" << tilingData.batchOutNum
        << ",\"batchSplitFactor\":" << tilingData.batchSplitFactor << ",\"mL1\":" << tilingData.mL1
        << ",\"nL1\":" << tilingData.nL1 << ",\"kL1\":" << tilingData.kL1
        << ",\"mmadParam\":" << static_cast<uint32_t>(tilingData.mmadParam)
        << ",\"l1BufferNum\":" << static_cast<uint32_t>(tilingData.l1BufferNum)
        << ",\"ubDB\":" << static_cast<uint32_t>(tilingData.ubDB)
        << ",\"l0cDB\":" << static_cast<uint32_t>(tilingData.l0cDB) << ",\"sliceM\":" << tilingData.sliceM
        << ",\"srcNdStride\":" << tilingData.srcNdStride << ",\"innerBatch\":" << tilingData.innerBatch
        << ",\"iterBatchL1\":" << tilingData.iterBatchL1 << ",\"iterBatchL0\":" << tilingData.iterBatchL0
        << ",\"broadcastAxisA\":" << tilingData.broadcastAxisA << ",\"broadcastAxisB\":" << tilingData.broadcastAxisB
        << "}";
    OP_LOGD(args_.opName, "ASW tiling data: %s", oss.str().c_str());
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
