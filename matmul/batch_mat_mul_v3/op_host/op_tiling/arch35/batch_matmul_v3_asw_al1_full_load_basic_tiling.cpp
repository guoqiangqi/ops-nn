/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_asw_al1_full_load_basic_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_asw_al1_full_load_basic_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_3510, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9201, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9202, AL1_FULL_LOAD_BASIC);

// supportMmadS8S4平台
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_RESV, AL1_FULL_LOAD_BASIC);

bool BatchMatMulV3AswAL1FullLoadBasicTiling::TryBatchedResident()
{
    const bool equalAxes = batchInfo_->batchA0 == batchInfo_->batchB0 && batchInfo_->batchA1 == batchInfo_->batchB1 &&
                           batchInfo_->batchA2 == batchInfo_->batchB2 && batchInfo_->batchA3 == batchInfo_->batchB3;
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || args_.isAvoidTensorApi ||
        strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 || args_.hasBias || args_.isATrans || args_.isBTrans ||
        !equalAxes || batchInfo_->batchA != batchInfo_->batchC || batchInfo_->batchB != batchInfo_->batchC ||
        args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND ||
        args_.aType != args_.bType || args_.aType != args_.cType ||
        (args_.aType != ge::DT_FLOAT16 && args_.aType != ge::DT_BF16) ||
        MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        return false;
    }
    return SelectAL1BatchPlan(batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, compileInfo_.aicNum,
                              compileInfo_.l1Size, compileInfo_.l0ASize, compileInfo_.l0BSize, compileInfo_.l0CSize,
                              batchPlan_);
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::IsCapable()
{
    batchedResident_ = false;
    batchPlan_ = {};
    if (batchInfo_->batchA > 1UL) {
        batchedResident_ = TryBatchedResident();
        return batchedResident_;
    }
    if (IsInputNonContiguousTranspose(context_, 0UL) || IsInputNonContiguousTranspose(context_, 1UL)) {
        OP_LOGD(args_.opName, "Non-contiguous transpose does not support AL1 full load.");
        return false;
    }
    bool isSupportType = (args_.aType == ge::DT_FLOAT16 || args_.aType == ge::DT_BF16) &&
                         (args_.bType == ge::DT_FLOAT16 || args_.bType == ge::DT_BF16) &&
                         (args_.cType == ge::DT_FLOAT16 || args_.cType == ge::DT_BF16 || args_.cType == ge::DT_FLOAT);
    if ((!isSupportType) && args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT(
            args_.opName, "mat2", Ops::Base::ToString(args_.bFormat).c_str(),
            Ops::NN::FormatString("%s when the dtype of %s is %s", "ND", "input", "FP32").c_str());
        return false;
    }
    if (batchInfo_->batchA > 1UL) { // matrix A should not have batch when AL1FullLoad
        return false;
    }
    if (args_.mValue > BASIC_BLOCK_SIZE_256) { // m should be larger than 256
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        return false;
    }
    // get align m,k,n value
    uint64_t alignMValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKaValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKbValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignNValue = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignMatASize = batchInfo_->batchA * alignMValue * alignKaValue * args_.aDtypeSize;
    uint64_t alignMatBSize = batchInfo_->batchB * alignKbValue * alignNValue * args_.bDtypeSize;
    // each core needs to loop at least 4 batch for MatB
    // 总数据量大于2轮 batch大于4轮
    if (alignMatBSize < compileInfo_.l1Size * compileInfo_.aicNum &&
        batchInfo_->batchB * ops::CeilDiv(args_.nValue, BASIC_BLOCK_SIZE_256) < 4UL * compileInfo_.aicNum) {
        return false;
    }
    if (alignMatASize * NUM_TWO > compileInfo_.l1Size) {
        return false;
    }
    return true;
}

ge::graphStatus BatchMatMulV3AswAL1FullLoadBasicTiling::DoOpTiling()
{
    if (batchedResident_) {
        MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
        runInfo_.baseM = args_.mValue;
        runInfo_.baseN = batchPlan_.panelN;
        runInfo_.baseK = batchPlan_.baseK;
        runInfo_.stepM = runInfo_.stepN = 1;
        runInfo_.stepKb = batchPlan_.kL1 / batchPlan_.baseK;
        runInfo_.stepKa = ops::CeilDiv(args_.kValue, static_cast<uint64_t>(batchPlan_.baseK));
        runInfo_.singleCoreM = args_.mValue;
        runInfo_.singleCoreN = batchPlan_.panelN;
        runInfo_.usedCoreNum = compileInfo_.aicNum;
        runInfo_.l1BufferNum = 2;
        runInfo_.dbL0C = 8UL * runInfo_.baseM * runInfo_.baseN <= compileInfo_.l0CSize ? 2 : 1;
        apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
        OP_LOGI(args_.opName,
                "[al1_batch_resident] B=%lu M=%lu K=%lu N=%lu panelN=%u baseK=%u kL1=%u residentSlots=2 l0cSlots=%lu",
                batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, batchPlan_.panelN, batchPlan_.baseK,
                batchPlan_.kL1, runInfo_.dbL0C);
        return ge::GRAPH_SUCCESS;
    }

    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    // 复用基础API A全载
    MatMulV3BasicAswtTiling::DoAL1FullLoad();

    // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
    uint64_t alignMValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKaValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t aL1TensorSize = alignKaValue * alignMValue * args_.aDtypeSize;                        // a全载数据量
    uint64_t bL1TensorSize = runInfo_.baseN * runInfo_.baseK * runInfo_.stepKb * args_.bDtypeSize; // stepN即buffer数
    uint64_t bias4BufferSize = args_.hasBias ? runInfo_.baseN * GetSizeByDataType(args_.biasType) * NUM_FOUR : 0UL;
    uint64_t dtypeSize = GetSizeByDataType(ge::DT_FLOAT);
    // 是否开启dbLoc
    runInfo_.dbL0C = runInfo_.baseM * runInfo_.baseN * dtypeSize * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    // A全载更新stepM
    runInfo_.stepM = ops::CeilDiv(args_.mValue, runInfo_.baseM);
    // A全载对matB开启4buffer
    if (bL1TensorSize * NUM_FOUR + aL1TensorSize + bias4BufferSize <= compileInfo_.l1Size) {
        runInfo_.l1BufferNum = NUM_FOUR;
    } else {
        runInfo_.l1BufferNum = NUM_TWO;
    }

    // DAV_RESV及CV自动融合当前只支持基础API
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    apiLevel_ = (args_.isAvoidTensorApi || compileInfo_.npuArch == NpuArch::DAV_RESV || !isBatchMatmul) ?
                    MatMulV3ApiLevel::BASIC_LEVEL :
                    MatMulV3ApiLevel::TENSOR_LEVEL;

    return ge::GRAPH_SUCCESS;
}

uint64_t BatchMatMulV3AswAL1FullLoadBasicTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetFullLoad(MatMulV3FullLoad::A_FULL_LOAD)
        .SetApiLevel(apiLevel_) // 赋值apiLevel
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3AswAL1FullLoadBasicTiling::GetTilingData(TilingResult& tiling) const
{
    const auto status = GetTilingDataImpl<BatchMatMulV3BasicTilingData>(tiling);
    if (status == ge::GRAPH_SUCCESS && batchedResident_) {
        auto data = std::static_pointer_cast<BatchMatMulV3BasicTilingData>(tiling.tilingData);
        data->residentBatchStride = args_.mValue * args_.kValue;
        data->matMulTilingData.rowStride = args_.kValue;
    }
    return status;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
