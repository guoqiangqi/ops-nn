/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_with_argmax_v2_ksize_one_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <string>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_ksize_one_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"

namespace optiling {
static constexpr int64_t KSIZE_ONE_TILING_KEY = 700001;
static constexpr int64_t FLOAT16_OR_BF16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t ALIGN_LENGTH = 512;
static constexpr int64_t MIN_DATA_SIZE = 1024;

bool MaxPool3DWithArgmaxV2KsizeOneTiling::IsCapable()
{
    if (inputData.kernelSize[D_DIM] != 1 || inputData.kernelSize[H_DIM] != 1 || inputData.kernelSize[W_DIM] != 1) {
        return false;
    }
    if (inputData.stride[D_DIM] != 1 || inputData.stride[H_DIM] != 1 || inputData.stride[W_DIM] != 1) {
        return false;
    }
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    InitializationVars();
    return true;
}

uint64_t MaxPool3DWithArgmaxV2KsizeOneTiling::GetTilingKey() const { return KSIZE_ONE_TILING_KEY; }

void MaxPool3DWithArgmaxV2KsizeOneTiling::InitializationVars()
{
    inputBytes_ = (dtype == ge::DataType::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_OR_BF16_SIZE;
    indexBytes_ = inputData.indexDtype == ge::DataType::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    ncTotal_ = static_cast<int64_t>(inputData.nInput) * static_cast<int64_t>(inputData.cInput);
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::DoTiling()
{
    int64_t blockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t dOut = static_cast<int64_t>(inputData.outShape[D_DIM]);
    int64_t hOut = static_cast<int64_t>(inputData.outShape[H_DIM]);
    int64_t wOut = static_cast<int64_t>(inputData.outShape[W_DIM]);
    int64_t totalElems = ncTotal_ * dOut * hOut * wOut;

    int64_t availableUb = static_cast<int64_t>(ubSize) - UB_RESERVED_SIZE;
    ubFactor_ = availableUb / DOUBLE_BUFFER / (inputBytes_ + indexBytes_);
    int64_t alignElems = blockSize / inputBytes_;
    ubFactor_ = (ubFactor_ / alignElems) * alignElems;

    int64_t alignSize = ALIGN_LENGTH / inputBytes_;
    int64_t coreData = Ops::Base::CeilDiv(totalElems, static_cast<int64_t>(coreNum));
    coreData = Ops::Base::CeilAlign(coreData, alignSize);
    coreData = std::max(coreData, MIN_DATA_SIZE);
    usedCoreNum_ = Ops::Base::CeilDiv(totalElems, coreData);

    blockFactor_ = coreData;
    tailBlockFactor_ = totalElems - (usedCoreNum_ - 1) * blockFactor_;
    coreLoop_ = Ops::Base::CeilDiv(blockFactor_, ubFactor_);
    tailUbFactor_ = blockFactor_ - (coreLoop_ - 1) * ubFactor_;
    tailCoreLoop_ = Ops::Base::CeilDiv(tailBlockFactor_, ubFactor_);
    tailCoreTailUbFactor_ = tailBlockFactor_ - (tailCoreLoop_ - 1) * ubFactor_;
    inputBufferSize_ = Ops::Base::CeilAlign(ubFactor_ * inputBytes_, blockSize);
    argmaxBufferSize_ = Ops::Base::CeilAlign(ubFactor_ * indexBytes_, blockSize);
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::SetTilingData()
{
    tilingData_->dInput = static_cast<int64_t>(inputData.inputShape[D_DIM]);
    tilingData_->hInput = static_cast<int64_t>(inputData.inputShape[H_DIM]);
    tilingData_->wInput = static_cast<int64_t>(inputData.inputShape[W_DIM]);
    tilingData_->dOutput = static_cast<int64_t>(inputData.outShape[D_DIM]);
    tilingData_->hOutput = static_cast<int64_t>(inputData.outShape[H_DIM]);
    tilingData_->wOutput = static_cast<int64_t>(inputData.outShape[W_DIM]);
    tilingData_->padD = static_cast<int64_t>(inputData.pad[D_DIM]);
    tilingData_->padH = static_cast<int64_t>(inputData.pad[H_DIM]);
    tilingData_->padW = static_cast<int64_t>(inputData.pad[W_DIM]);
    tilingData_->ncTotal = ncTotal_;
    tilingData_->usedCoreNum = usedCoreNum_;
    tilingData_->blockFactor = blockFactor_;
    tilingData_->tailBlockFactor = tailBlockFactor_;
    tilingData_->coreLoop = coreLoop_;
    tilingData_->tailCoreLoop = tailCoreLoop_;
    tilingData_->ubFactor = ubFactor_;
    tilingData_->tailUbFactor = tailUbFactor_;
    tilingData_->tailCoreTailUbFactor = tailCoreTailUbFactor_;
    tilingData_->inputBufferSize = inputBufferSize_;
    tilingData_->argmaxBufferSize = argmaxBufferSize_;
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::PrintBaseData() const
{
    OP_LOGD("MaxPool3DWithArgmaxV2KsizeOne", "[MaxPool3DWithArgmaxV2KsizeOneTiling] PrintBaseData start running");

    std::ostringstream info;
    info << "inputBytes: " << inputBytes_ << std::endl;
    info << "indexBytes: " << indexBytes_ << std::endl;
    info << "ncTotal: " << ncTotal_ << std::endl;
    info << "inputShape: [" << inputData.inputShape[D_DIM] << ", " << inputData.inputShape[H_DIM] << ", "
         << inputData.inputShape[W_DIM] << "]" << std::endl;
    info << "outShape: [" << inputData.outShape[D_DIM] << ", " << inputData.outShape[H_DIM] << ", "
         << inputData.outShape[W_DIM] << "]" << std::endl;
    info << "kernelSize: [" << inputData.kernelSize[D_DIM] << ", " << inputData.kernelSize[H_DIM] << ", "
         << inputData.kernelSize[W_DIM] << "]" << std::endl;
    info << "stride: [" << inputData.stride[D_DIM] << ", " << inputData.stride[H_DIM] << ", " << inputData.stride[W_DIM]
         << "]" << std::endl;
    info << "pad: [" << inputData.pad[D_DIM] << ", " << inputData.pad[H_DIM] << ", " << inputData.pad[W_DIM] << "]"
         << std::endl;
    info << "batches: " << inputData.batches << std::endl;
    info << "coreNum: " << coreNum << std::endl;
    info << "ubSize: " << ubSize << std::endl;

    OP_LOGI("MaxPool3DWithArgmaxV2KsizeOne", "%s", info.str().c_str());
}

void MaxPool3DWithArgmaxV2KsizeOneTiling::PrintTilingData() const
{
    OP_LOGD("MaxPool3DWithArgmaxV2KsizeOne", "[MaxPool3DWithArgmaxV2KsizeOneTiling] PrintTilingData start running");

    std::ostringstream info;
    info << "usedCoreNum: " << usedCoreNum_ << std::endl;
    info << "blockFactor: " << blockFactor_ << std::endl;
    info << "tailBlockFactor: " << tailBlockFactor_ << std::endl;
    info << "coreLoop: " << coreLoop_ << std::endl;
    info << "tailCoreLoop: " << tailCoreLoop_ << std::endl;
    info << "ubFactor: " << ubFactor_ << std::endl;
    info << "tailUbFactor: " << tailUbFactor_ << std::endl;
    info << "tailCoreTailUbFactor: " << tailCoreTailUbFactor_ << std::endl;
    info << "inputBufferSize: " << inputBufferSize_ << std::endl;
    info << "argmaxBufferSize: " << argmaxBufferSize_ << std::endl;

    OP_LOGI("MaxPool3DWithArgmaxV2KsizeOne", "%s", info.str().c_str());
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::DoOpTiling()
{
    DoTiling();
    SetTilingData();
    PrintBaseData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2KsizeOneTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2KsizeOneTiling, 0);

} // namespace optiling