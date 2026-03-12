/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_full_load_general_tiling.cpp
 * \brief RmsNormDynamicMxQuant FullLoad General tiling implementation
 */

#include "rms_norm_dynamic_mx_quant_tiling_arch35.h"

using namespace ge;

namespace optiling {

bool RmsNormDynamicMxQuantFullLoadGeneralTiling::IsCapable()
{
    return numN_ <= FULL_LOAD_THRESHOLD;
}

ge::graphStatus RmsNormDynamicMxQuantFullLoadGeneralTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter RmsNormDynamicMxQuantFullLoadGeneralTiling DoOpTiling.");

    int64_t numNAligned = Ops::Base::CeilAlign(numN_, MX_BLOCK_SIZE);// ub内32对齐
    int64_t isPad = numNAligned == numN_ ? 0:1;

    // 分核
    int64_t usedCoreNum = std::min(numM_, totalCoreNum_);
    int64_t mPerCore = Ops::Base::CeilDiv(numM_, usedCoreNum);
    int64_t mLastCore = numM_ - (usedCoreNum - 1) * mPerCore;
    
    // ub切分
    

    mLastCore_ = numM_ - (totalCoreNum_ - 1) * mPerCore_;
    usedCoreNum_ = std::min(numM_, totalCoreNum_);
    isPad_ = (numN_ % BLOCK_SIZE != 0) ? 1 : 0;
    mxScaleSize_ = numM_ * ((numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE);

    

    int64_t blockSize = numN_ < blockSize ? numN_ : MX_BLOCK_SIZE;// 32


    // mPerCore_ = (numM_ + totalCoreNum_ - 1) / totalCoreNum_;
    // mLastCore_ = numM_ - (totalCoreNum_ - 1) * mPerCore_;
    // usedCoreNum_ = std::min(numM_, totalCoreNum_);
    // isPad_ = (numN_ % BLOCK_SIZE != 0) ? 1 : 0;
    // mxScaleSize_ = numM_ * ((numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // int64_t maxUbAvailable = tilingParam.ubSize / N_BUFFER;

    // int64_t doubleBufferMulByte = 1;
    // if (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype_) != 0) {
    //     doubleBufferMulByte = 1;
    // } else if (Y_SUPPORT_DTYPE_FP8_SET.count(yDtype_) != 0) {
    //     doubleBufferMulByte = 2;
    // }

    // bool isPad = false;
    // int64_t tailBlockSize = 0;
    // if (numN_ %MX_BLOCK_SIZE != 0) {
    //     isPad = true;
    //     tailBlockSize = numN_ - numN_/MX_BLOCK_SIZE * MX_BLOCK_SIZE;
    // }

    // int64_t inputSize = Ops::Base::CeilAlign( DIM1_BLOCK_COUNT * MX_BLOCK_SIZE * ge::GetSizeByDataType(xDtype_), BLOCK_SIZE);
    //  int64_t ouputdataAndBuffer =
    //     (DIM1_BLOCK_COUNT * MX_BLOCK_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE * doubleBufferMulByte;
    // int64_t outputScale = (DIM1_BLOCK_COUNT + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
    // int64_t buffer = (DIM1_BLOCK_COUNT * ge::GetSizeByDataType(xDtype_) * 2 + BLOCK_SIZE - 1) /
    //                  BLOCK_SIZE * BLOCK_SIZE;
    // // 输入的2个字节输出4位
    // int64_t ubFactorDim0TailAxis = maxUbAvailable / (inputSize + ouputdataAndBuffer + outputScale + buffer);
    // ubFactorDim0TailAxis = ubFactorDim0TailAxis / 4 * 4;

    // if (ubFactorDim0TailAxis > numM_) {
    //     ubFactorDim0TailAxis = numM_;
    // } 

    //  // 先按照dim0分核
    // int64_t usedCoreNum = min(Ops::Base::CeilDiv(numM_, ubFactorDim0TailAxis), totalCoreNum_);
    // int64_t blockFactorDim0TailAxis =
    //     Ops::Base::CeilDiv(Ops::Base::CeilDiv(numM_, ubFactorDim0TailAxis), usedCoreNum);

    // usedCoreNum = Ops::Base::CeilDiv(numM_, ubFactorDim0TailAxis * blockFactorDim0TailAxis);

    // int64_t tailBlockFactorDim0TailAxis = Ops::Base::CeilDiv(
    //     (numM_ - (usedCoreNum - 1) * blockFactorDim0TailAxis * ubFactorDim0TailAxis), ubFactorDim0TailAxis);

    // // 尾核最后一轮循环处理的dim0个数
    // int64_t tailUbFactorDim0TailAxis = numM_ - (usedCoreNum - 1) * blockFactorDim0TailAxis * ubFactorDim0TailAxis -
    //                                    (tailBlockFactorDim0TailAxis - 1) * ubFactorDim0TailAxis;
    // if (realDim1TailAxis < DIM1_BLOCK_COUNT) {
    //     ubFactorDim1TailAxis = realDim1TailAxis;
    // }
    // SetTilingKeyForTail(inputDataType, output1DataType, tilingParam);
    // tilingParam.ubFactorDim0TailAxis = ubFactorDim0TailAxis;
    // tilingParam.ubFactorDim1TailAxis = ubFactorDim1TailAxis;
    // tilingParam.tailUbFactorDim0TailAxis = tailUbFactorDim0TailAxis;
    // tilingParam.usedCoreNum = usedCoreNum;
    // tilingParam.blockFactorDim0TailAxis = blockFactorDim0TailAxis;
    // tilingParam.tailBlockFactorDim0TailAxis = tailBlockFactorDim0TailAxis;

    // tilingData_.set_totalCoreNum(totalCoreNum_);
    // tilingData_.set_usedCoreNum(usedCoreNum_);
    // tilingData_.set_numM(numM_);
    // tilingData_.set_numN(numN_);
    // tilingData_.set_mPerCore(mPerCore_);
    // tilingData_.set_mLastCore(mLastCore_);
    // tilingData_.set_epsilon(epsilon_);
    // tilingData_.set_dstType(dstType_);
    // tilingData_.set_quantAlg(quantAlg_);
    // tilingData_.set_roundMode(roundMode_);
    // tilingData_.set_isOutputRstd(isOutputRstd_);
    // tilingData_.set_isPad(isPad_);
    // tilingData_.set_tilingKey(TILINGKEY_FULL_LOAD_GENERAL);
    // tilingData_.set_mxScaleSize(mxScaleSize_);

    OP_LOGI(
        context_->GetNodeName(),
        "FullLoadGeneral Tiling: totalCoreNum: %ld, usedCoreNum: %ld, numM: %ld, numN: %ld, "
        "mPerCore: %ld, mLastCore: %ld, isPad: %ld, mxScaleSize: %ld",
        totalCoreNum_, usedCoreNum_, numM_, numN_, mPerCore_, mLastCore_, isPad_, mxScaleSize_);

    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormDynamicMxQuantFullLoadGeneralTiling::GetTilingKey() const
{
    return TILINGKEY_FULL_LOAD_GENERAL;
}

ge::graphStatus RmsNormDynamicMxQuantFullLoadGeneralTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_ + Ops::Base::CeilAlign(mxScaleSize_, WORKSPACE_ALIGN_SIZE);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(
    RmsNormDynamicMxQuant, RmsNormDynamicMxQuantFullLoadGeneralTiling, TEMPLATE_FULL_LOAD_GENERAL_PRIORITY);

} // namespace optiling
