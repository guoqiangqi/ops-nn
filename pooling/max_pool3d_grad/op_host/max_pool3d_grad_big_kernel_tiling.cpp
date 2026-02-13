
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
 * \file max_pool3d_grad_with_argmax_simd_tiling.cpp
 * \brief
 */
#include "platform/platform_info.h"
#include "tiling_base/tiling_templates_registry.h"
#include "max_pool3d_grad_tiling.h"
#include "max_pool3d_grad_big_kernel_tiling.h"

using namespace std;
static const gert::Shape g_vec_1_shape = {1};

namespace optiling {

//检查是否为标量
static const gert::Shape &EnsureNotScalar(const gert::Shape &inShape) {
  if (inShape.IsScalar()) {
    return g_vec_1_shape;
  }
  return inShape;
}
static constexpr int64_t MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW = 611110;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESVERVED_SIZE = 2048;
static constexpr int64_t T3_INT64 = 10;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD= 2;

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)){
        return ge::GRAPH_PARAM_INVALID;
    }
    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());

    OP_CHECK_IF(inputShape.GetDimNum() != NCDHW_DIMS,
                    OP_LOGE(context_->GetNodeName(),
                                                    "MaxPool3DGrad: input shape dim = %zu, should be equal 5",
                                                    inputShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputShape.GetShapeSize() <= 0,
                    OP_LOGE(context_->GetNodeName(),
                                                    "MaxPool3DGrad: input shape size %ld less than zero failed",
                                                    inputShape.GetShapeSize()),
                    return ge::GRAPH_FAILED);
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "MaxPool3DGrad: invalid dtype");
        return ge::GRAPH_FAILED;
    }

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = EnsureNotScalar(outX->GetStorageShape());
    auto indicesX = context_->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = EnsureNotScalar(indicesX->GetStorageShape());
    if (indicesShape != outShape) {
        OP_LOGE(context_->GetNodeName(),
                                        "MaxPool3DGrad: indices shape and values shape is different");
        return ge::GRAPH_FAILED;
    }
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);

    std::string inputFormatStr("NCDHW");
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    if (inputFormat != nullptr) {
        inputFormatStr = inputFormat;
    }
    int d_dim = MP_MAX_3D_DIM_TWO, h_dim = MP_MAX_3D_DIM_THREE, w_dim = MP_MAX_3D_DIM_FOUR;
    if (inputFormatStr == "NCDHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCDHW;
        inputData.batches = inputShape.GetDim(MP_MAX_3D_DIM_ZERO) * inputShape.GetDim(MP_MAX_3D_DIM_ONE);
        inputData.nInput = inputShape.GetDim(MP_MAX_3D_DIM_ZERO);
        inputData.cInput = inputShape.GetDim(MP_MAX_3D_DIM_ONE);
    } else {
        return ge::GRAPH_PARAM_INVALID;
    }

    OP_CHECK_IF(outShape.GetDim(d_dim) < 1 || outShape.GetDim(h_dim) < 1 || outShape.GetDim(w_dim) < 1,
                    OP_LOGE(context_->GetNodeName(),
                                                    "MaxPool3DGrad: output shape [%ld, %ld, %ld] not support",
                                                    outShape.GetDim(d_dim), outShape.GetDim(h_dim), outShape.GetDim(w_dim)),
                    return ge::GRAPH_FAILED);

    inputData.inputShape =
        array<uint64_t, DHW_DIMS>{uint64_t(inputShape.GetDim(d_dim)), uint64_t(inputShape.GetDim(h_dim)), uint64_t(inputShape.GetDim(w_dim))};
    inputData.outShape = array<uint64_t, DHW_DIMS>{uint64_t(outShape.GetDim(d_dim)), uint64_t(outShape.GetDim(h_dim)), uint64_t(outShape.GetDim(w_dim))};

    int32_t dValue = 0;
    int32_t hValue = 0;
    int32_t wValue = 0;
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    dValue = *(kernelSize->GetData());
    hValue = *(kernelSize->GetData() + 1);
    wValue = *(kernelSize->GetData() + 2);
    inputData.kernelSize = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    OP_CHECK_IF(
        dValue <= 0 || hValue <= 0 || wValue <= 0,
        OP_LOGE(context_->GetNodeName(),
                                        "MaxPool3DGrad: not support kernel shape [%d, %d, %d]", dValue, hValue, wValue),
        return ge::GRAPH_FAILED);

    int32_t kdValue = dValue;
    int32_t khValue = hValue;
    int32_t kwValue = wValue;
    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    dValue = *(stride->GetData());
    hValue = *(stride->GetData() + 1);
    wValue = *(stride->GetData() + 2);
    inputData.stride = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    OP_CHECK_IF(
        dValue <= 0 || hValue <= 0 || wValue <= 0,
        OP_LOGE(context_->GetNodeName(),
                                        "MaxPool3DGrad: not support stride shape [%d, %d, %d]", dValue, hValue, wValue),
        return ge::GRAPH_FAILED);

    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    dValue = *(padding->GetData());
    hValue = *(padding->GetData() + 1);
    wValue = *(padding->GetData() + 2);
    inputData.pad = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    OP_CHECK_IF(
        dValue > kdValue / 2 || hValue > khValue / 2 || wValue > kwValue / 2,
        OP_LOGE(context_->GetNodeName(),
                                        "MaxPool3DGrad: not support pad shape [%d, %d, %d] kernel shape [%d, %d, %d]",
                                        dValue, hValue, wValue, kdValue, khValue, kwValue),
        return ge::GRAPH_FAILED);

    inputData.dilation = array<uint64_t, DHW_DIMS>{1, 1, 1};
    dValue = 1;
    hValue = 1;
    wValue = 1;
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(DILATION_POS);
    if (dilation != nullptr) {
        dValue = *(dilation->GetData());
        hValue = *(dilation->GetData() + 1);
        wValue = *(dilation->GetData() + 2);
        inputData.dilation = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
        OP_CHECK_IF(
            dValue <= 0 || hValue <= 0 || wValue <= 0,
            OP_LOGE(context_->GetNodeName(),
                                            "MaxPool3DGrad: not support dilation shape [%d, %d, %d]", dValue, hValue, wValue),
            return ge::GRAPH_FAILED);
    }

    inputData.ceilMode = false;
    const bool* ceilModePtr = runtimeAttrs->GetAttrPointer<bool>(CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = *ceilModePtr;
    }

    int indexDtype = THREE;
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(DTYPE_POS);
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    switch (indexDtype) {
        case MP_MAX_3D_TYPE_INT32:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
        case MP_MAX_3D_TYPE_INT64:
            inputData.indexDtype = ge::DataType::DT_INT64;
            break;
        default:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
    }
    return ge::GRAPH_SUCCESS;

}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatform;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    ubSize = static_cast<int64_t>(ubSizePlatform);
    
    OP_CHECK_IF(coreNum == 0, CUBE_INNER_ERR_REPORT(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool MaxPool3DGradNCDHWBigKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW)
    {
        return false;
    }
    return true;
}

void MaxPool3DGradNCDHWBigKernelTiling::DoUBTiling()
{
    totalIdx_ = inputData.batches * inputData.outShape[D_DIM] * inputData.outShape[H_DIM] * inputData.outShape[W_DIM];
    blockFactor_ = totalIdx_ / coreNum;
    blockTail_ = totalIdx_ % coreNum;
    coreNums_ = blockFactor_ == 0 ? totalIdx_ : static_cast<int64_t>(coreNum_); // 根据totalIdx_设置核数

    int64_t ubAvailable = static_cast<int64_t>(ubSize) - static_cast<int64_t>(inputData_.dtypeSize) * OUT_BUFFER_LEN * 3;   // max、grad、indices预留
    int64_t ubBlockSize = platform::GetUbBlockSize(context_);
    maxCount_ = ubAvailable / BUFFER_NUM;   // 输入暂时没开double_buffer，除2是因为给输出预留相同的空间
    maxCount_ = ops::FloorAlign(maxCount_, ubBlockSize) / inputData_.dtypeSize;

    isSigOut_ = (inputData.outShape[D_DIM] == 1 && inputData.outShape[H_DIM] == 1 && inputData.outShape[W_DIM] == 1) ? 1 : 0;
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPool3DGradNCDHWBigKernelTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

uint64_t MaxPool3DGradNCDHWBigKernelTiling::GetTilingKey() const
{
    GELOGD("%s MaxPool3DGradNCDHWBigKernelTiling GetTilingKey is %" PRIu64 "", context_->GetNodeName(), MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW);
    return MAX_POOL3D_GRAD_BIG_KERNEL_FORMAT_NCDHW;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNCDHWBigKernelTiling, 0);

} // namespace optiling
