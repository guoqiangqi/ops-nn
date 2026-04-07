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
 * \file conv3d_backprop_input_v2_base_tiling.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_base.h"
#include <map>
#include <numeric>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "conv/common/op_host/op_tiling/math_util.h"
#include "tbe_tiling_api.h"
#include "conv/common/op_host/op_tiling/platform_util.h"
#include "op_host/tiling_key.h"
#include "error_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_tiling_data.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "conv/common/op_host/op_tiling/convbp_tiling_debug_util.h"

using Ops::NN::Optiling::RecursiveSum;

namespace {
constexpr uint32_t F8_C0_BITS = 5;
constexpr uint32_t F16_C0_BITS = 4;
constexpr uint32_t F32_C0_BITS = 3;
constexpr uint32_t BIT8_DATA_SIZE = 1; // for hif8 and fp8
constexpr int64_t USER_WORKSIZE_LIMIT = static_cast<int64_t>(140 * 1024 * 1024);
constexpr uint64_t L1_BIAS_SIZE = static_cast<uint64_t>(4 * 1024);
constexpr int32_t BUFFER_NUM_L1 = 4;
constexpr float CORE_USED_THRESHOLD = 0.6f;
constexpr uint64_t MAX_UINT16 = 65535;
const int32_t FP32_FIXPIPE_BOUND_K_LIMIT = 528; // 理论值,输出fp32时,当 K >= 528 时才能不fixpipe bound
const int32_t kInputSizeDim = 1;
const int32_t kConv3DbpDim = 5;
const int32_t kPadsDim = 6;
const int32_t strideIndex = 0;
const int32_t dilationIndex = 2;
const int32_t groupIndex = 3;

// 0: best base block; 1: threshold base block
constexpr uint32_t BASE_BLOCK_TYPE_BEST = 0;
constexpr uint32_t BASE_BLOCK_TYPE_THRESHOLD = 1;

const std::vector<Ops::NN::Conv::TilingBestBaseBlock> TILING_BEST_BASE_BLOCK_DEF{
    {128, 128, 256},
    {128, 128, 256},
};

const std::vector<Ops::NN::Conv::TilingBestBaseBlock> TILING_BEST_BASE_BLOCK_D1{
    {256, 128, 256},
    {256, 128, 128},
};

const std::map<NpuArch, std::vector<Ops::NN::Conv::TilingBestBaseBlock>> TILING_BEST_BASE{
    {NpuArch::DAV_3510, TILING_BEST_BASE_BLOCK_D1},
};
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

ge::graphStatus Conv3DBackpropInputV2Base::SetCoreMemSizeInfo()
{
    OP_TILING_CHECK(context_ == nullptr,
                    CUBE_INNER_ERR_REPORT(this->opName_, "context is null"),
                return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr,
                    CUBE_INNER_ERR_REPORT(this->opName_, "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0_ab_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0_c_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ub_size);

    OP_LOGD(opName_, "L0ab size:%d, L0c size:%d, L1 size:%d, UB size:%d",
            platformInfo_.l0_ab_size,
            platformInfo_.l0_c_size,
            platformInfo_.l1_size,
            platformInfo_.ub_size);
    return ge::GRAPH_SUCCESS;
}

bool Conv3DBackpropInputV2Base::GetShapeFormatInfo()
{
    size_t aMatrixIndex = OUTPUT_BP_INDEX;
    size_t bMatrixIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) {
        aMatrixIndex = FILTER_INDEX;
        bMatrixIndex = OUTPUT_BP_INDEX;
    }

    const auto out_backprop_desc = context_->GetInputDesc(aMatrixIndex);
    OP_TILING_CHECK(
        out_backprop_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "out_backprop_desc is null"), return false);
    runInfo_.outBackpropFormat = out_backprop_desc->GetStorageFormat();

    const auto filter_desc = context_->GetInputDesc(bMatrixIndex);
    OP_TILING_CHECK(filter_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "filter_desc is null"), return false);
    runInfo_.filterFormat = filter_desc->GetStorageFormat();

    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    OP_TILING_CHECK(y_desc == nullptr, CUBE_INNER_ERR_REPORT(opName_, "y_desc is null"), return false);
    runInfo_.yFormat = y_desc->GetStorageFormat();
    return true;
}

ge::graphStatus Conv3DBackpropInputV2Base::GetShapeAttrsInfo()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }
    if (SetCoreMemSizeInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(
        !GetShapeFormatInfo(), CUBE_INNER_ERR_REPORT(opName_, "fail to shape format info"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !AnalyzeDtype(), CUBE_INNER_ERR_REPORT(opName_, "fail to analyze context info"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool Conv3DBackpropInputV2Base::PrintInputsAttrs(conv_bp_v2_kernel::TConv3DInputV2Tiling& tiling){
    const auto op_name = context_->GetNodeName();
    size_t weight_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) ? TRANSPOSE_FILTER_INDEX : FILTER_INDEX; // dx filter idx 1 | transpose filter idx 2
    size_t dedy_x_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) ? TRANSPOSE_X_INDEX : OUTPUT_BP_INDEX; // dx dedy idx 2 | transpose x idx 1
    auto inputSizeInfo = GetTensorInfo(context_, INPUT_SIZE_INDEX, true, kInputSizeDim); // input_size dim=1
    auto weightInfo = GetTensorInfo(context_, weight_index, true, kConv3DbpDim);
    auto dedyInfo = GetTensorInfo(context_, dedy_x_index, true, kConv3DbpDim);
    auto outputInfo = GetTensorInfo(context_, Y_INDEX, false, kConv3DbpDim);

    OP_LOGD(op_name, "input_size shape: %s, format: %s, dtype: %s; filter shape: %s, format: %s, dtype: %s; out_backprop/x shape: %s, format: %s, dtype: %s; y shape: %s, format: %s, dtype: %s;", 
            DebugString(inputSizeInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(inputSizeInfo.format).c_str(), 
            ge::TypeUtils::DataTypeToSerialString(inputSizeInfo.dtype).c_str(),
            DebugString(weightInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(weightInfo.format).c_str(), 
            ge::TypeUtils::DataTypeToSerialString(weightInfo.dtype).c_str(),
            DebugString(dedyInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(dedyInfo.format).c_str(), 
            ge::TypeUtils::DataTypeToSerialString(dedyInfo.dtype).c_str(),
            DebugString(outputInfo.shape).c_str(), ge::TypeUtils::FormatToSerialString(outputInfo.format).c_str(), 
            ge::TypeUtils::DataTypeToSerialString(outputInfo.dtype).c_str()
    );
    
    auto stridesShape = GetAttrVector(context_, strideIndex, kConv3DbpDim, "strides");
    // pads打印需要修改，可能从padding获取
    std::vector<int64_t> padsShape{tiling.padFront, tiling.padBack, tiling.padUp, tiling.padDown, tiling.padLeft, tiling.padRight};
    auto dilationsShape = GetAttrVector(context_, dilationIndex, kConv3DbpDim, "dilations");
    
    auto attrs = context_->GetAttrs();
    const auto groups = attrs->GetAttrPointer<int64_t>(groupIndex);
    size_t enable_hf32_index = (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) ? TRANSPOSE_ENABLE_HF32_INDEX : ENABLE_HF32_INDEX; // dx hf32 idx 5 | transpose hf32 idx 7
    const auto enableHf32 = attrs->GetAttrPointer<bool>(enable_hf32_index);
    OP_CHECK_IF(groups == nullptr, OP_LOGE(op_name, "get groups from context fail."), return false);
    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2){
        auto output_paddingShape = GetAttrVector(context_, OUTPUT_PADDING_INDEX, kConv3DbpDim, "output_padding");
        const auto offset = attrs->GetAttrPointer<bool>(OFFSET_X_INDEX);
        OP_LOGD(op_name, "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d, output_padding: %s, offset_x: %ld", 
        DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(), 
        *groups, *enableHf32, DebugString(output_paddingShape).c_str(), *offset);

    } else {
        OP_LOGD(op_name, "Attrs stride: %s, pads: %s, dilation: %s, groups: %ld, enable_hf32: %d.", 
        DebugString(stridesShape).c_str(), DebugString(padsShape).c_str(), DebugString(dilationsShape).c_str(), 
        *groups, *enableHf32);
    }

    return true;
}

bool Conv3DBackpropInputV2Base::CheckDtypeFormatAttrs(
    size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag, bool fp8e4m3flag) const
{
    const auto out_backprop_desc = context_->GetInputDesc(aMatrixesIndex);
    const auto filter_desc = context_->GetInputDesc(bMatrixesIndex);
    const auto y_desc = context_->GetOutputDesc(Y_INDEX);
    bool isFormatNotDn = runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
                         runInfo_.yFormat != ge::FORMAT_NCDHW;

    OP_TILING_CHECK(
        hif8flag && fp8e4m3flag && isFormatNotDn,
        CUBE_INNER_ERR_REPORT(
            opName_,
            "the current output_backprop_dtype is [%s], filter_dtype is [%s], y_dtype is [%s], "
            "and format only support NCDHW, but actually get out_backprop_format is [%s], filter_format is [%s], "
            "y_format is [%s]",
            ge::TypeUtils::DataTypeToSerialString(out_backprop_desc->GetDataType()).c_str(),
            ge::TypeUtils::DataTypeToSerialString(filter_desc->GetDataType()).c_str(),
            ge::TypeUtils::DataTypeToSerialString(y_desc->GetDataType()).c_str(),
            ge::TypeUtils::FormatToSerialString(runInfo_.outBackpropFormat).c_str(),
            ge::TypeUtils::FormatToSerialString(runInfo_.filterFormat).c_str(),
            ge::TypeUtils::FormatToSerialString(runInfo_.yFormat).c_str()),
        return false);

    return true;
}

bool Conv3DBackpropInputV2Base::AnalyzeFuseDtype(const bool f16flag, const ge::DataType outputBackpropDtype,
    const ge::DataType filterDtype, const ge::DataType yDtype) const
{
    if (!IsSocVersionFuse(context_)) {
        return true;
    }
    bool int8flag = outputBackpropDtype == ge::DT_INT8 && filterDtype == ge::DT_INT8 &&
        (yDtype == ge::DT_INT8 || yDtype == ge::DT_FLOAT16);
    bool fp16int8flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_INT8 &&
        (yDtype == ge::DT_INT8 || yDtype == ge::DT_FLOAT16);

    OP_TILING_CHECK(
        !f16flag && !int8flag && !fp16int8flag,
        CUBE_INNER_ERR_REPORT(
            opName_,
            "the fuse dtype of outputBackprop, filter, y only support DT_FLOAT16/DT_INT8"
            "but actually get outputBackpropDtype is [%s], filterDtype is [%s], yDtype is [%s]",
            ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(filterDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(yDtype).c_str()),
        return false);
    return true;
}

bool Conv3DBackpropInputV2Base::AnalyzeDtype() const
{
    size_t inputSizeIndex = INPUT_SIZE_INDEX;
    size_t outputBackpropIndex = OUTPUT_BP_INDEX;
    size_t filterIndex = FILTER_INDEX;

    if (opType_ == optiling::OpTypeV2::kConv3DTransposeV2) {
        outputBackpropIndex = FILTER_INDEX;
        filterIndex = OUTPUT_BP_INDEX;
    }
    OP_TILING_CHECK(
        context_->GetInputDesc(outputBackpropIndex) == nullptr || context_->GetInputDesc(filterIndex) == nullptr ||
            context_->GetOutputDesc(Y_INDEX) == nullptr || context_->GetInputDesc(inputSizeIndex) == nullptr,
        CUBE_INNER_ERR_REPORT(opName_, "failed to get out_backprop/filter/y/input_size tensor desc from context"),
        return false);

    ge::DataType outputBackpropDtype = context_->GetInputDesc(outputBackpropIndex)->GetDataType();
    ge::DataType filterDtype = context_->GetInputDesc(filterIndex)->GetDataType();
    ge::DataType inputSizeDtype = context_->GetInputDesc(inputSizeIndex)->GetDataType();
    ge::DataType yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();

    bool hif8flag =
        outputBackpropDtype == ge::DT_HIFLOAT8 && filterDtype == ge::DT_HIFLOAT8 && yDtype == ge::DT_HIFLOAT8;
    bool fp8e4m3flag = outputBackpropDtype == ge::DT_FLOAT8_E4M3FN && filterDtype == ge::DT_FLOAT8_E4M3FN &&
                       yDtype == ge::DT_FLOAT8_E4M3FN;
    bool bf16flag = outputBackpropDtype == ge::DT_BF16 && filterDtype == ge::DT_BF16 && yDtype == ge::DT_BF16;
    bool f16flag = outputBackpropDtype == ge::DT_FLOAT16 && filterDtype == ge::DT_FLOAT16 && yDtype == ge::DT_FLOAT16;
    bool f32flag = outputBackpropDtype == ge::DT_FLOAT && filterDtype == ge::DT_FLOAT && yDtype == ge::DT_FLOAT;
    if (IsSocVersionFuse(context_)) {
        OP_TILING_CHECK(!AnalyzeFuseDtype(f16flag, outputBackpropDtype, filterDtype, yDtype),
            CUBE_INNER_ERR_REPORT(opName_, "check dtype failed!"), return false);
    } else {
        OP_TILING_CHECK(
        !hif8flag && !fp8e4m3flag && !bf16flag && !f16flag && !f32flag,
        CUBE_INNER_ERR_REPORT(
            opName_,
            "the dtype of outputBackprop, filter, y only support DT_HIFLOAT8/DT_FLOAT8_E4M3FN/DT_BF16/DT_FLOAT16/DT_FLOAT,"
            "but actually get outputBackpropDtype is [%s], filterDtype is [%s], yDtype is [%s]",
            ge::TypeUtils::DataTypeToSerialString(outputBackpropDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(filterDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(yDtype).c_str()),
        return false);
    }

    OP_TILING_CHECK(
        opType_ == optiling::OpTypeV2::kConv3DTransposeV2 && inputSizeDtype != ge::DT_INT32 && inputSizeDtype != ge::DT_INT64,
        CUBE_INNER_ERR_REPORT(
            opName_, "input_size dtype should be int32 or int64, but actually get inputSizeDtype is [%s]",
            ge::TypeUtils::DataTypeToSerialString(inputSizeDtype).c_str()),
        return false);
    if (!CheckDtypeFormatAttrs(outputBackpropIndex, filterIndex, hif8flag, fp8e4m3flag)) {
        return false;
    }
    return true;
}

int32_t Conv3DBackpropInputV2Base::CalFmapH(const int32_t& mL1Size, bool isL1SplitHk) const
{
    int32_t hiCal;
    if (mL1Size % runInfo_.dedx_w == 0 || runInfo_.dedx_w % mL1Size == 0) {
        hiCal = Ops::Base::CeilDiv(mL1Size, runInfo_.dedx_w);
    } else if (mL1Size > runInfo_.dedx_w) {
        hiCal = mL1Size / runInfo_.dedx_w + FMAP_H_NUM;
    } else {
        hiCal = FMAP_H_NUM;
    }
    // L1不加载完整地HK时，此时只加载hk=1地数据，因此无需dilation膨胀
    int32_t khDilation = isL1SplitHk ? 1 : (runInfo_.kernel_h - 1) * runInfo_.dilation_h + 1;
    int32_t hoCal = (hiCal - 1) + khDilation;
    int64_t hoExpand = static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1;
    return static_cast<int32_t>(std::min(static_cast<int64_t>(hoCal), hoExpand));
}

void Conv3DBackpropInputV2Base::SetGroupConvMode(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt)
{
    if (dxt.enlarge == 1) {
        groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    } else {
        groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
    }
}

void Conv3DBackpropInputV2Base::SetBackpropPadInfo(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt)
{
    int64_t bpPadTail = runInfo_.dedx_d - (static_cast<int64_t>(runInfo_.dedy_d - 1) * runInfo_.stride_d + 1) +
                        (runInfo_.kernel_d - 1) * runInfo_.dilation_d - runInfo_.backprop_pad_h;
    if (bpPadTail < PAD_DIM_LOW || bpPadTail > PAD_DIM_UP) {
        dxt.backpropPadTail = runInfo_.backprop_pad_t;
    } else {
        dxt.backpropPadTail = static_cast<uint32_t>(bpPadTail);
    }
    OP_LOGD(opName_, "backprop tail pad: %ld, origin backprop_pad_t: %d", bpPadTail, runInfo_.backprop_pad_t);

    dxt.backpropPadUp = runInfo_.backprop_pad_u;
    int64_t bpPadDown = runInfo_.dedx_h - (static_cast<int64_t>(runInfo_.dedy_h - 1) * runInfo_.stride_h + 1) +
                        (runInfo_.kernel_h - 1) * runInfo_.dilation_h - runInfo_.backprop_pad_u;
    if (bpPadDown < PAD_DIM_LOW || bpPadDown > PAD_DIM_UP) {
        dxt.backpropPadDown = runInfo_.backprop_pad_d;
    } else {
        dxt.backpropPadDown = static_cast<uint32_t>(bpPadDown);
    }
    OP_LOGD(opName_, "backprop down pad: %ld, origin backprop_pad_d: %d", bpPadDown, runInfo_.backprop_pad_d);

    dxt.backpropPadLeft = runInfo_.backprop_pad_l;
    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                         (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    if (bpPadRight < PAD_DIM_LOW || bpPadRight > PAD_DIM_UP) {
        dxt.backpropPadRight = runInfo_.backprop_pad_r;
    } else {
        dxt.backpropPadRight = static_cast<uint32_t>(bpPadRight);
    }
    OP_LOGD(opName_, "backprop right pad: %ld, origin backprop_pad_r: %d", bpPadRight, runInfo_.backprop_pad_r);
}

void Conv3DBackpropInputV2Base::SetRunBaseShapeInfoTiling(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt)
{
    dxt.batch = runInfo_.batch_n;
    dxt.cin = runInfo_.dedx_cin;
    dxt.cout = runInfo_.dedy_cout;
    dxt.cinG = runInfo_.dedx_cin_g;
    dxt.coutG = runInfo_.dedy_cout_g;
    dxt.cin1 = runInfo_.dedx_cin1;
    dxt.cout1 = runInfo_.dedy_cout1;
    dxt.cin1G = runInfo_.dedx_cin1_g;
    dxt.cout1G = runInfo_.dedy_cout1_g;
    dxt.c0 = blockSize_;

    if (dtypeByteL0a_ == BIT8_DATA_SIZE) {
        dxt.c0BitsA = F8_C0_BITS;
    } else if (dtypeByteL0a_ == FP32_DATA_SIZE) {
        dxt.c0BitsA = F32_C0_BITS;
    } else {
        dxt.c0BitsA = F16_C0_BITS;
    }

    if (dtypeByteL0b_ == BIT8_DATA_SIZE) {
        dxt.c0BitsB = F8_C0_BITS;
    } else if (dtypeByteL0b_ == FP32_DATA_SIZE) {
        dxt.c0BitsB = F32_C0_BITS;
    } else {
        dxt.c0BitsB = F16_C0_BITS;
    }

    dxt.ho = runInfo_.dedy_h;
    dxt.wo = runInfo_.dedy_w;
    dxt.dout = runInfo_.dedy_d;
    dxt.di = runInfo_.dedx_d;
    dxt.hi = runInfo_.dedx_h;
    dxt.wi = runInfo_.dedx_w;
    dxt.hk = runInfo_.kernel_h;
    dxt.wk = runInfo_.kernel_w;
    dxt.dk = runInfo_.kernel_d;
}

void Conv3DBackpropInputV2Base::SetRunInfoTiling(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt)
{
    // shape
    SetRunBaseShapeInfoTiling(dxt);
    dxt.enlarge = runInfo_.enlarge;
    dxt.group = runInfo_.real_g;
    dxt.oriGroup = runInfo_.groups;
    dxt.strideH = runInfo_.stride_h;
    dxt.strideW = runInfo_.stride_w;
    dxt.strideD = runInfo_.stride_d;
    dxt.padFront = runInfo_.pad_h;
    dxt.padBack = runInfo_.pad_t;
    dxt.padUp = runInfo_.pad_u;
    dxt.padDown = runInfo_.pad_d;
    dxt.padLeft = runInfo_.pad_l;
    dxt.padRight = runInfo_.pad_r;
    SetBackpropPadInfo(dxt);

    dxt.dilationH = runInfo_.dilation_h;
    dxt.dilationW = runInfo_.dilation_w;
    dxt.dilationD = runInfo_.dilation_d;
    dxt.hf32Flag = runInfo_.hf32_flag;
    dxt.initOutputFlag = runInfo_.initOutputFlag;
    dxt.isBiasFullLoad = isBiasFullLoad_;
    dxt.singleIterateDk = singleIterateDk_;
    dxt.enRelu = runInfo_.enRelu;
    dxt.quantMode = runInfo_.quantMode;
}

void Conv3DBackpropInputV2Base::PrintTilingData()
{
    conv_bp_v2_kernel::TConv3DInputV2Tiling& tiling = tilingData_.conv3DDxTiling;
    conv_bp_v2_kernel::Conv3DBackpropInputV2Params& params = tilingData_.params;
    conv_bp_v2_kernel::TConv3DInputV2KSTiling& ksTiling = tilingData_.conv3DDxKSTiling;
    std::stringstream ss;
    // 删除shape stride dilation 相关打印 pads下移
    ss << "batchDim: " << params.batchDim << " groupDim: " << params.groupDim
       << " mDim: " << params.mDim << " kDim: " << params.kDim << " nDim: " << params.nDim
       << " dDim: " << params.dDim << " coreNum: " << params.coreNum
       << " al0Pbuffer: " << static_cast<uint32_t>(tiling.al0Pbuffer)
       << " bl0Pbuffer: " << static_cast<uint32_t>(tiling.bl0Pbuffer)
       << " cl0Pbuffer: " << static_cast<uint32_t>(tiling.cl0Pbuffer)
       << " al1Pbuffer: " << static_cast<uint32_t>(tiling.al1Pbuffer)
       << " bl1Pbuffer: " << static_cast<uint32_t>(tiling.bl1Pbuffer)
       << " iterateOrder: " << static_cast<uint32_t>(tiling.iterateOrder)
       << " c0: " << static_cast<uint32_t>(tiling.c0) << " c0BitsA: " << static_cast<uint32_t>(tiling.c0BitsA)
       << " c0BitsB: " << static_cast<uint32_t>(tiling.c0BitsB)
       << " enlarge: " << static_cast<uint32_t>(tiling.enlarge)
       << " hf32Flag: " << static_cast<uint32_t>(tiling.hf32Flag)
       << " initOutputFlag: " << static_cast<uint32_t>(tiling.initOutputFlag)
       << " isBiasFullLoad: " << static_cast<uint32_t>(tiling.isBiasFullLoad)
       << " cin: " << tiling.cin << " cout: " << tiling.cout << " cinG: " << tiling.cinG
       << " coutG: " << tiling.coutG << " cout1: " << tiling.cout1 << " cin1: " << tiling.cin1
       << " cout1G: " << tiling.cout1G << " cin1G: " << tiling.cin1G  
       << " group: " << tiling.group << " oriGroup: " << tiling.oriGroup
       << " backpropPadTail: " << tiling.backpropPadTail << " backpropPadUp: " << tiling.backpropPadUp
       << " backpropPadDown: " << tiling.backpropPadDown << " backpropPadLeft: " << tiling.backpropPadLeft
       << " backpropPadRight: " << tiling.backpropPadRight
       << " singleCoreGroup: " << tiling.singleCoreGroup << " singleCoreCout: " << tiling.singleCoreCout
       << " singleCoreCin: " << tiling.singleCoreCin << " singleCoreDin: " << tiling.singleCoreDin
       << " baseM: " << tiling.baseM << " baseK: " << tiling.baseK << " baseN: " << tiling.baseN
       << " stepM: " << tiling.stepM << " stepN: " << tiling.stepN << " stepKa: " << tiling.stepKa
       << " stepKb: " << tiling.stepKb << " singleIterateDk: " << tiling.singleIterateDk
       << " singleCoreBatch: " << tiling.singleCoreBatch << " singleCoreM: " << tiling.singleCoreM
       << " enableVecTrans: " << static_cast<uint32_t>(tiling.enableVecTrans)
       << " kSCoutFullLoad: " << ksTiling.kSCoutFullLoad << " kSUseWorkSpace: " << ksTiling.kSUseWorkSpace
       << " enableFullLoad: " << static_cast<uint32_t>(tiling.enableFullLoad)
       << " quantMode: " << static_cast<uint32_t>(tiling.quantMode) << " enRelu: " << tiling.enRelu;
    OP_LOGD(opName_, "api tiling: %s", ss.str().c_str());
    PrintInputsAttrs(tiling);
}

void Conv3DBackpropInputV2Base::PrintRunInfoData() {
    std::stringstream ss;
    ss << "batch_n: " << runInfo_.batch_n << " groups: " << runInfo_.groups << " real_g: " << runInfo_.real_g
       << " dedx_cin: " << runInfo_.dedx_cin << " dedx_cin_g: " << runInfo_.dedx_cin_g
       << " dedx_cin1: " << runInfo_.dedx_cin1 << " dedx_cin1_g: " << runInfo_.dedx_cin1_g
       << " dedy_cout: " << runInfo_.dedy_cout << " dedy_cout_g: " << runInfo_.dedy_cout_g
       << " dedy_cout1: " << runInfo_.dedy_cout1 << " dedy_cout1_g: " << runInfo_.dedy_cout1_g
       << " dedx_d: " << runInfo_.dedx_d << " dedx_h: " << runInfo_.dedx_h
       << " dedx_w: " << runInfo_.dedx_w << " dedy_d: " << runInfo_.dedy_d
       << " dedy_h: " << runInfo_.dedy_h << " dedy_w: " << runInfo_.dedy_w
       << " kernel_d: " << runInfo_.kernel_d << " kernel_h: " << runInfo_.kernel_h
       << " kernel_w: " << runInfo_.kernel_w << " stride_d: " << runInfo_.stride_d
       << " stride_h: " << runInfo_.stride_h << " stride_w: " << runInfo_.stride_w
       << " pad_t: " << runInfo_.pad_t <<" pad_h: "<< runInfo_.pad_h << " pad_u:" << runInfo_.pad_u 
       << " pad_d:" << runInfo_.pad_d << " pad_l:" << runInfo_.pad_l << " pad_r:"<<runInfo_.pad_r
       << " backprop_pad_t:" << runInfo_.backprop_pad_t << " backprop_pad_h:"<<runInfo_.backprop_pad_h
       << " backprop_pad_u:"<<runInfo_.backprop_pad_u << " backprop_pad_d:" << runInfo_.backprop_pad_d
       << " backprop_pad_l:" << runInfo_.backprop_pad_l<<" backprop_pad_r:"<<runInfo_.backprop_pad_r
       << " dilation_d:" << runInfo_.dilation_d << " dilation_h:" << runInfo_.dilation_h << " dilation_w:" << runInfo_.dilation_w
       << " enlarge: " << runInfo_.enlarge << " hf32_flag: " << runInfo_.hf32_flag 
       << " a_dtype_bytes:" << runInfo_.a_dtype_bytes 
       << " b_dtype_bytes: " << runInfo_.b_dtype_bytes
       << " c_dtype_bytes: " << runInfo_.c_dtype_bytes
       << " initOutputFlag: " << runInfo_.initOutputFlag
       << " enRelu: " << static_cast<uint32_t>(runInfo_.enRelu)
       << " quantMode: " << static_cast<uint32_t>(runInfo_.quantMode)
       << " outBackpropFormat: " << static_cast<uint32_t>(runInfo_.outBackpropFormat)
       << " filterFormat: " << static_cast<uint32_t>(runInfo_.filterFormat)
       << " yFormat: " << static_cast<uint32_t>(runInfo_.yFormat);
    OP_LOGD(opName_, "runInfo Data: %s", ss.str().c_str());
}

} // namespace Conv
} // namespace NN
} // namespace Ops
