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
 * \file conv2d_v2_base_tiling_check_limits.cpp
 * \brief
 */
#include "conv2d_v2_base_tiling.h"

namespace optiling {
namespace conv_ops_tiling {

ge::graphStatus Conv2dBaseTiling::CheckLoad3DLimits()
{
    auto LogHelper = [this](const std::string& message) {
        if (apiInputPlatformInfo.npuArch == NpuArch::DAV_5102) {
            OP_LOGE(context_->GetNodeName(), "%s AscendC: %s", paramInfo_.nodeType.c_str(), message.c_str());
        } else {
            OP_LOGD(context_->GetNodeName(), "%s AscendC: %s", paramInfo_.nodeType.c_str(), message.c_str());
        }
    };

    // check strideH and strideW
    if (attrInfo_.strideH > LOAD3D_MAX_STRIDE_H_W || attrInfo_.strideW > LOAD3D_MAX_STRIDE_H_W) {
        std::string message = "Attrs does not satisfy Load3D's limits: strideH=" + std::to_string(attrInfo_.strideH) +
                             ", strideW=" + std::to_string(attrInfo_.strideW) + ", which must <= " +
                             std::to_string(LOAD3D_MAX_STRIDE_H_W);
        LogHelper(message);
        return ge::GRAPH_FAILED;
    }

    // check padding
    if (attrInfo_.padTop > LOAD3D_MAX_PAD || attrInfo_.padBottom > LOAD3D_MAX_PAD ||
        attrInfo_.padLeft > LOAD3D_MAX_PAD || attrInfo_.padRight > LOAD3D_MAX_PAD) {
        std::string message = "Attrs does not satisfy Load3D's limit: pads=[" + std::to_string(attrInfo_.padTop) +
                             ", " + std::to_string(attrInfo_.padBottom) + ", " + std::to_string(attrInfo_.padLeft) +
                             ", " + std::to_string(attrInfo_.padRight) + "], each dim must <= " +
                             std::to_string(LOAD3D_MAX_PAD);
        LogHelper(message);
        return ge::GRAPH_FAILED;
    }

    // check dilation
    if (attrInfo_.dilationH > LOAD3D_MAX_DILATION_H_W || attrInfo_.dilationW > LOAD3D_MAX_DILATION_H_W) {
        std::string message = "Attrs does not satisfy Load3D's limits: dilationH=" +
                             std::to_string(attrInfo_.dilationH) +
                             ", dilationW=" + std::to_string(attrInfo_.dilationW) + ", which must <= " +
                             std::to_string(LOAD3D_MAX_DILATION_H_W);
        LogHelper(message);
        return ge::GRAPH_FAILED;
    }

    // check filter size
    if (shapeInfo_.kh > LOAD3D_MAX_FILTER_H_W || shapeInfo_.kw > LOAD3D_MAX_FILTER_H_W) {
        std::string message = "Weight shape does not satisfy Load3D's limits: kh=" + std::to_string(shapeInfo_.kh) +
                             ", kw=" + std::to_string(shapeInfo_.kw) + ", which must <= " +
                             std::to_string(LOAD3D_MAX_FILTER_H_W);
        LogHelper(message);
        return ge::GRAPH_FAILED;
    }

    // check load3dPosk
    auto k0 = CUBE_MKN_MAP.GetMKN(dtypeMap.at(descInfo_.weightDtype), MKN_K_IDX);
    uint64_t load3dPosk = shapeInfo_.kh * shapeInfo_.kw * k0;
    if (load3dPosk >= MAX_16_BIT_NUM) {
        std::string message = "Weight shape does not satisfy Load3D's limits: kH(" + std::to_string(shapeInfo_.kh) +
                             ")*kW(" + std::to_string(shapeInfo_.kw) + ")*k0(" + std::to_string(k0) + ")=" +
                             std::to_string(load3dPosk) + ", which must <= " + std::to_string(MAX_16_BIT_NUM);
        LogHelper(message);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dBaseTiling::CheckL1SizeLimitsKernelFullLoad(bool isC04)
{
    uint64_t fMapDtypeSize = dtypeSizeTab.at(descInfo_.fMapDtype);
    uint64_t biasDtypeSize = dtypeSizeTab.at(descInfo_.biasDtype);
    uint64_t weightDtypeSize = dtypeSizeTab.at(descInfo_.weightDtype);
    uint64_t nBL1min = convOpsConstParams_.n0;
    uint64_t biasUsedL1Size = flagInfo_.hasBias ? ConvAlignB(nBL1min * biasDtypeSize, C0_SIZE) : 0;
    uint64_t scaleUsedL1Size = ConvAlignB(
        static_cast<uint64_t>(nBL1min * fixpipeInfo_.channelWiseCoeff * FP16_DTYPE_SIZE), C0_SIZE);
    uint64_t kBL1min = isC04 ? ConvAlignB(C04_CIN_SIZE * shapeInfo_.kh * shapeInfo_.kw, convOpsConstParams_.k0) :
        convOpsConstParams_.k0 * shapeInfo_.kh * shapeInfo_.kw;
    uint64_t weightUsedL1Size = ConvAlignB(kBL1min * nBL1min * weightDtypeSize, C0_SIZE);

    uint64_t fmapUsedL1Size = 0;
    uint64_t hoAL1min = std::min(shapeInfo_.wo < convOpsConstParams_.m0 ?
                                 ConvCeilDiv(convOpsConstParams_.m0, shapeInfo_.wo) : 1, shapeInfo_.ho);
    uint64_t hiAL1min = ConvInferHiL1(hoAL1min, shapeInfo_.hi, shapeInfo_.kh, attrInfo_.dilationH, attrInfo_.strideH);
    uint64_t kAL1min = isC04 ? C04_CIN_SIZE : convOpsConstParams_.k0;
    uint64_t woAL1min = convOpsConstParams_.m0;
    uint64_t wiAL1min = ConvInferWiL1(woAL1min, shapeInfo_.wi, shapeInfo_.kw, attrInfo_.dilationW, attrInfo_.strideW);
    fmapUsedL1Size = ConvAlignB(hiAL1min * wiAL1min * kAL1min * fMapDtypeSize, C0_SIZE);
 
    uint64_t minL1LoadSize = biasUsedL1Size + scaleUsedL1Size + fmapUsedL1Size + weightUsedL1Size;
    if (minL1LoadSize > opInfo_->l1Size) {
        if (apiInputPlatformInfo.npuArch == NpuArch::DAV_5102) {
            OP_LOGE(context_->GetNodeName(),	 
                    "%s AscendC: KernelSplitMinL1LoadSize > L1size, current L1size: %lu, maxL1Size: %lu",	 
                    context_->GetNodeType(), minL1LoadSize, opInfo_->l1Size);
        } else {
            OP_LOGD(context_->GetNodeName(),	 
                    "%s AscendC: KernelSplitMinL1LoadSize > L1size, current L1size: %lu, maxL1Size: %lu",	 
                    context_->GetNodeType(), minL1LoadSize, opInfo_->l1Size);
        }
        
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dBaseTiling::CheckInstructionLimits()
{
    // DataCopy limits
    if (featureFlagInfo_ != ConvAscendcFeatureFlag::IS_DMA_FLAG) {
        uint64_t loadAL1loop1SrcStrideLimits = MAX_40_BIT_NUM;
        uint64_t loadAL1loop1SrcStride = shapeInfo_.hi * shapeInfo_.wi * dtypeSizeTab.at(descInfo_.fMapDtype);
        if (descInfo_.fMapFormat == ge::FORMAT_NCHW && loadAL1loop1SrcStride > loadAL1loop1SrcStrideLimits) {
            OP_LOGE(context_->GetNodeName(),
                "%s AscendC: Fmap shape exceeds DataCopy's limits: hi(%lu)*wi(%lu)*datatype size(%u)=%lu, which must <= %lu",
                paramInfo_.nodeType.c_str(), shapeInfo_.hi, shapeInfo_.wi, dtypeSizeTab.at(descInfo_.fMapDtype),
                loadAL1loop1SrcStride, loadAL1loop1SrcStrideLimits);
            return ge::GRAPH_FAILED;
        }
    }

    // FixPipe limits M/HW mode
    if (descInfo_.fMapFormat == ge::FORMAT_NCHW) {
        uint64_t fixpipeLoop2DstStrideLimit = MAX_32_BIT_NUM;
        uint64_t fixpipeLoop2DstStride = shapeInfo_.ho * shapeInfo_.wo;
        if (fixpipeLoop2DstStride > fixpipeLoop2DstStrideLimit) {
            stringstream ss;
            ss << "If the format of input x is NCHW, ";
            ss << "the constraint of instruction %s must be met: ";
            ss << "shape[%zu] * shape [%zu] ≤ %ld";
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeType(), "y",
                VectorToString(GetOutputShapeVec(context_, OUTPUT_INDEX), IntToString<int64_t>).c_str(),
                FormatString(ss.str().c_str(), "Fixpipe",
                    paramInfo_.paramsIdxVec[paramInfo_.OUT_PARAM_IDX][IDX_LIST_H_IDX],
                    paramInfo_.paramsIdxVec[paramInfo_.OUT_PARAM_IDX][IDX_LIST_W_IDX]).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dBaseTiling::CheckDisContinuousInstrLimits()
{
    // disContinuous ND2NZ limits
    uint64_t srcDValue = shapeInfo_.ci * shapeInfo_.batch;
    if (flagInfo_.disContinuousFlag && srcDValue > SRC_D_VALUE_MAX) {
        stringstream ss;
        ss << "If input x is a non-contiguous tensor, ";
        ss << "the constraint of instruction %s must be met: ";
        ss << "shape[%zu] * shape [%zu] ≤ %ld";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeType(), "x",
            VectorToString(GetOutputShapeVec(context_, INPUT_FMAP_INDEX), IntToString<int64_t>).c_str(),
            FormatString(ss.str().c_str(), "ND2NZ",
                paramInfo_.paramsIdxVec[paramInfo_.FMAP_PARAM_IDX][IDX_LIST_C_IDX],
                paramInfo_.paramsIdxVec[paramInfo_.FMAP_PARAM_IDX][IDX_LIST_N_IDX]).c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dBaseTiling::CheckL0c2GmNZ2NDInstrLimits() {
    // loop3_dst_stride limits check
    uint64_t fixpipeLoop3DstStrideLimit = MAX_32_BIT_NUM;
    uint64_t fixpipeLoop3DstStride = shapeInfo_.wo * shapeInfo_.co;
    if (fixpipeLoop3DstStride > fixpipeLoop3DstStrideLimit) {
        stringstream ss;
        ss << "If the format of input x is NHWC, ";
        ss << "the constraint of instruction %s must be met: ";
        ss << "shape[%zu] * shape [%zu] ≤ %ld";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeType(), "y",
            VectorToString(GetOutputShapeVec(context_, OUTPUT_INDEX), IntToString<int64_t>).c_str(),
            FormatString(ss.str().c_str(), "Fixpipe",
                paramInfo_.paramsIdxVec[paramInfo_.OUT_PARAM_IDX][IDX_LIST_W_IDX],
                paramInfo_.paramsIdxVec[paramInfo_.OUT_PARAM_IDX][IDX_LIST_C_IDX]).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv2dBaseTiling::CheckNHWCDataCopyLimits() {
    if (paramInfo_.paramsFormat[paramInfo_.FMAP_PARAM_IDX] != ge::FORMAT_NHWC) {
        return ge::GRAPH_SUCCESS;
    }
    return CheckL0c2GmNZ2NDInstrLimits();
}

}
}