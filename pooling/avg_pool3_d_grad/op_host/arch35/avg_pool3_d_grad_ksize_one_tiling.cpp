/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool3_d_grad_ksize_one_tiling.cpp
 * \brief KsizeOne scheme tiling for 3D average pooling backward (arch35).
 *        When kD=kH=kW=1, backward: read grads (pooled) compactly, Div by divisor,
 *        write to output (original) at stride-strided positions.
 */

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "avg_pool3_d_grad_ksize_one_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"

namespace optiling {
using namespace AvgPool3DGrad;

static constexpr int64_t UB_RESERVED_SIZE = 1024 + 8192; // 1KB base + 8KB zero buffer
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t COEXISTING_QUANTITY = 2;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr int64_t BLOCK_SPLIT_THRESHOLD = 1024;
static constexpr int64_t MAX_CHANNEL = 256;

void AvgPool3DGradKsizeOneTiling::InitializationVars()
{
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputData.dtypeSize;
    availableUb_ = static_cast<int64_t>(ubSize - UB_RESERVED_SIZE) / inputData.dtypeSize;
    availableUb_ = availableUb_ / DOUBLE_BUFFER / COEXISTING_QUANTITY;
    availableUb_ -= oneBlockNum_;
    if (inputData.inputFormat == ge::Format::FORMAT_NCDHW && inputData.stride[W_DIM] == 1) {
        alignedCol_ = 1;
        int64_t widthAligned = Ops::Base::CeilAlign(inputData.gradShape[W_DIM], oneBlockNum_);
        availableUb_ = availableUb_ / widthAligned;
    } else {
        alignedCol_ = Ops::Base::CeilAlign(inputData.channels, oneBlockNum_);
        availableUb_ = availableUb_ / alignedCol_;
    }
    if (inputData.inputFormat == ge::Format::FORMAT_NDHWC && inputData.channels != 1) {
        dataFormat_ = FORMAT_NDHWC;
    } else {
        dataFormat_ = FORMAT_NCDHW;
    }
}

bool AvgPool3DGradKsizeOneTiling::IsCapable()
{
    if (inputData.kernelSize[D_DIM] != 1 || inputData.kernelSize[H_DIM] != 1 || inputData.kernelSize[W_DIM] != 1) {
        return false;
    }
    if (inputData.inputFormat == ge::Format::FORMAT_NDHWC && inputData.channels * inputData.dtypeSize > MAX_CHANNEL) {
        return false;
    }
    InitializationVars();
    return true;
}

uint64_t AvgPool3DGradKsizeOneTiling::GetTilingKey() const
{
    uint32_t format = (inputData.inputFormat == ge::Format::FORMAT_NCDHW) ? TPL_NCDHW_FORMAT : TPL_NDHWC_FORMAT;
    return GET_TPL_TILING_KEY(TPL_KSIZE_ONE_KERNEL, format, TPL_INT64, TPL_NO_PAD, TPL_NO_CHECK_RANGE, TPL_NO_COUNT_PAD,
                              TPL_NO_DIVISOR);
}

ge::graphStatus AvgPool3DGradKsizeOneTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

void AvgPool3DGradKsizeOneTiling::DoUBTilingSingle()
{
    if (inputData.inputFormat == ge::Format::FORMAT_NCDHW && inputData.stride[W_DIM] == 1) {
        int64_t wDim = inputData.gradShape[W_DIM];
        int64_t hDim = inputData.gradShape[H_DIM];
        int64_t dDim = inputData.gradShape[D_DIM];
        int64_t wAligned = Ops::Base::CeilAlign(wDim, oneBlockNum_);
        if (dDim * hDim * wAligned <= availableUb_) {
            int64_t maxNfactor = availableUb_ / (dDim * hDim * wAligned);
            ubFactorN_ = std::min(inputData.batches, maxNfactor);
            outUbFactorD_ = dDim;
            outUbFactorH_ = hDim;
            outUbFactorW_ = wDim;
            nLoop_ = Ops::Base::CeilDiv(inputData.batches, ubFactorN_);
            dLoop_ = 1;
            hLoop_ = 1;
            wLoop_ = 1;
            return;
        }
        if (hDim * wAligned <= availableUb_) {
            int64_t maxDfactor = availableUb_ / (hDim * wAligned);
            ubFactorN_ = 1;
            outUbFactorD_ = std::min(dDim, maxDfactor);
            outUbFactorH_ = hDim;
            outUbFactorW_ = wDim;
            nLoop_ = inputData.batches;
            dLoop_ = Ops::Base::CeilDiv(dDim, outUbFactorD_);
            hLoop_ = 1;
            wLoop_ = 1;
            return;
        }
        if (wAligned <= availableUb_) {
            int64_t maxHfactor = availableUb_ / wAligned;
            ubFactorN_ = 1;
            outUbFactorD_ = 1;
            outUbFactorH_ = std::min(hDim, maxHfactor);
            outUbFactorW_ = wDim;
            nLoop_ = inputData.batches;
            dLoop_ = dDim;
            hLoop_ = Ops::Base::CeilDiv(hDim, outUbFactorH_);
            wLoop_ = 1;
            return;
        }
        ubFactorN_ = 1;
        outUbFactorD_ = 1;
        outUbFactorH_ = 1;
        outUbFactorW_ = (availableUb_ / oneBlockNum_) * oneBlockNum_;
        nLoop_ = inputData.batches;
        dLoop_ = dDim;
        hLoop_ = hDim;
        wLoop_ = Ops::Base::CeilDiv(wDim, outUbFactorW_);
        return;
    }
    // NDHWC path
    if (inputData.gradShape[D_DIM] * inputData.gradShape[W_DIM] * inputData.gradShape[H_DIM] <= availableUb_) {
        int64_t maxNfactor = availableUb_ /
                             (inputData.gradShape[D_DIM] * inputData.gradShape[W_DIM] * inputData.gradShape[H_DIM]);
        ubFactorN_ = std::min(inputData.batches, maxNfactor);
        outUbFactorD_ = inputData.gradShape[D_DIM];
        outUbFactorH_ = inputData.gradShape[H_DIM];
        outUbFactorW_ = inputData.gradShape[W_DIM];
        nLoop_ = Ops::Base::CeilDiv(inputData.batches, ubFactorN_);
        hLoop_ = 1;
        wLoop_ = 1;
        dLoop_ = 1;
        return;
    }
    // h*w full load
    if (inputData.gradShape[W_DIM] * inputData.gradShape[H_DIM] <= availableUb_) {
        int64_t maxDfactor = availableUb_ / (inputData.gradShape[W_DIM] * inputData.gradShape[H_DIM]);
        ubFactorN_ = 1;
        outUbFactorD_ = std::min(inputData.gradShape[D_DIM], maxDfactor);
        outUbFactorH_ = inputData.gradShape[H_DIM];
        outUbFactorW_ = inputData.gradShape[W_DIM];
        nLoop_ = inputData.batches;
        dLoop_ = Ops::Base::CeilDiv(inputData.gradShape[D_DIM], outUbFactorD_);
        hLoop_ = 1;
        wLoop_ = 1;
        return;
    }
    // w full load
    if (inputData.gradShape[W_DIM] <= availableUb_) {
        int64_t maxHfactor = availableUb_ / inputData.gradShape[W_DIM];
        ubFactorN_ = 1;
        outUbFactorD_ = 1;
        outUbFactorH_ = std::min(inputData.gradShape[H_DIM], maxHfactor);
        outUbFactorW_ = inputData.gradShape[W_DIM];
        nLoop_ = inputData.batches;
        dLoop_ = inputData.gradShape[D_DIM];
        hLoop_ = Ops::Base::CeilDiv(inputData.gradShape[H_DIM], outUbFactorH_);
        wLoop_ = 1;
        return;
    }
    // w not full load
    ubFactorN_ = 1;
    outUbFactorD_ = 1;
    outUbFactorH_ = 1;
    outUbFactorW_ = availableUb_;
    nLoop_ = inputData.batches;
    dLoop_ = inputData.gradShape[D_DIM];
    hLoop_ = inputData.gradShape[H_DIM];
    wLoop_ = Ops::Base::CeilDiv(inputData.gradShape[W_DIM], outUbFactorW_);
    return;
}

void AvgPool3DGradKsizeOneTiling::DoUBTiling()
{
    int64_t ubThres = BLOCK_SPLIT_THRESHOLD / inputData.dtypeSize / inputData.channels;
    do {
        DoUBTilingSingle();
        if (nLoop_ * dLoop_ * hLoop_ * wLoop_ >= static_cast<int64_t>(coreNum)) {
            break;
        }
        availableUb_ /= DIGIT_TWO;
    } while (availableUb_ > ubThres);
}

void AvgPool3DGradKsizeOneTiling::DoBlockTiling()
{
    int64_t totalLoop = nLoop_ * dLoop_ * hLoop_ * wLoop_;
    blockFactor_ = totalLoop / static_cast<int64_t>(coreNum);
    blockTail_ = totalLoop - blockFactor_ * static_cast<int64_t>(coreNum);
    usedCoreNum_ = (blockFactor_ == 0) ? blockTail_ : static_cast<int64_t>(coreNum);
    if (inputData.inputFormat == ge::Format::FORMAT_NCDHW && inputData.stride[W_DIM] == 1) {
        int64_t widthAligned = Ops::Base::CeilAlign(outUbFactorW_, oneBlockNum_);
        inUbSize_ = Ops::Base::CeilAlign(ubFactorN_ * outUbFactorD_ * outUbFactorH_ * widthAligned, oneBlockNum_);
    } else {
        inUbSize_ = Ops::Base::CeilAlign(ubFactorN_ * outUbFactorD_ * outUbFactorH_ * outUbFactorW_ * alignedCol_,
                                         oneBlockNum_);
    }
}

void AvgPool3DGradKsizeOneTiling::CalcDivisor()
{
    if (inputData.divisorOverride > 0L) {
        divisor_ = inputData.divisorOverride;
    } else {
        divisor_ = 1;
    }
}

void AvgPool3DGradKsizeOneTiling::SetTilingData()
{
    AvgPool3DGradKsizeOneTilingData* tilingData = context_->GetTilingData<AvgPool3DGradKsizeOneTilingData>();
    tilingData->inUbSize = inUbSize_;
    tilingData->dataFormat = dataFormat_;
    tilingData->blockFactor = blockFactor_;
    tilingData->blockTail = blockTail_;
    tilingData->ubFactorN = ubFactorN_;
    tilingData->outUbFactorD = outUbFactorD_;
    tilingData->outUbFactorH = outUbFactorH_;
    tilingData->outUbFactorW = outUbFactorW_;
    tilingData->nLoop = nLoop_;
    tilingData->dLoop = dLoop_;
    tilingData->hLoop = hLoop_;
    tilingData->wLoop = wLoop_;
    tilingData->channel = inputData.channels;
    tilingData->dInDim = inputData.gradShape[D_DIM];
    tilingData->hInDim = inputData.gradShape[H_DIM];
    tilingData->wInDim = inputData.gradShape[W_DIM];
    tilingData->nOutDim = inputData.batches;
    tilingData->dOutDim = inputData.outShape[D_DIM];
    tilingData->hOutDim = inputData.outShape[H_DIM];
    tilingData->wOutDim = inputData.outShape[W_DIM];
    tilingData->sD = inputData.stride[D_DIM];
    tilingData->sH = inputData.stride[H_DIM];
    tilingData->sW = inputData.stride[W_DIM];
    tilingData->divisor = divisor_;
    tilingData->usedCoreNum = usedCoreNum_;
}

ge::graphStatus AvgPool3DGradKsizeOneTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    CalcDivisor();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AvgPool3DGradKsizeOneTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    return ge::GRAPH_SUCCESS;
}

void AvgPool3DGradKsizeOneTiling::DumpTilingInfo()
{
    OP_LOGI(context_,
            "KsizeOne tiling: inUbSize=%ld dataFormat=%ld blockFactor=%ld blockTail=%ld "
            "ubFactorN=%ld outUbFactorD=%ld outUbFactorH=%ld outUbFactorW=%ld "
            "nLoop=%ld dLoop=%ld hLoop=%ld wLoop=%ld channel=%ld "
            "dInDim=%ld hInDim=%ld wInDim=%ld nOutDim=%ld dOutDim=%ld hOutDim=%ld wOutDim=%ld "
            "sD=%ld sH=%ld sW=%ld divisor=%ld usedCoreNum=%ld",
            inUbSize_, dataFormat_, blockFactor_, blockTail_, ubFactorN_, outUbFactorD_, outUbFactorH_, outUbFactorW_,
            nLoop_, dLoop_, hLoop_, wLoop_, inputData.channels, inputData.gradShape[D_DIM], inputData.gradShape[H_DIM],
            inputData.gradShape[W_DIM], inputData.batches, inputData.outShape[D_DIM], inputData.outShape[H_DIM],
            inputData.outShape[W_DIM], inputData.stride[D_DIM], inputData.stride[H_DIM], inputData.stride[W_DIM],
            divisor_, usedCoreNum_);
}

REGISTER_OPS_TILING_TEMPLATE(AvgPool3DGrad, AvgPool3DGradKsizeOneTiling, 0);

} // namespace optiling
