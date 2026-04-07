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
 * \file conv3d_backprop_input_v2_base_tiling.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_BASE_H
#define CONV3D_BACKPROP_INPUT_V2_BASE_H

#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>
#include "op_host/tiling_base.h"
#include "../common/conv_backprop_input_context_utils.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_tiling_data.h"
#include "conv3d_backprop_input_v2_common.h"

namespace Ops {
namespace NN {
namespace Conv {
using namespace optiling;
using namespace Ops::NN::Optiling;

constexpr uint8_t TILING_GROUP_MODE_ORIGIN = 0;
constexpr uint8_t TILING_GROUP_MODE_ENLARGE = 1;

constexpr int64_t WORKSIZE = static_cast<int64_t>(16 * 1024 * 1024);

const int32_t PAD_DIM_LOW = 0;
const int32_t PAD_DIM_UP = 255;
constexpr uint32_t DB_ON = 2;
constexpr uint32_t DB_OFF = 1;
constexpr int32_t BLOCK_CUBE = 16;
constexpr uint32_t FP32_DATA_SIZE = 4;
constexpr int32_t FMAP_H_NUM = 2;
constexpr int32_t BUFFER_NUM_DB = 2;

const size_t Y_INDEX = 0;
const size_t INPUT_SIZE_INDEX = 0;
const size_t FILTER_INDEX = 1;
const size_t OUTPUT_BP_INDEX = 2;
const size_t TRANSPOSE_X_INDEX = 1;
const size_t TRANSPOSE_FILTER_INDEX = 2;
const size_t BAIS_INDEX = 3;
const size_t SCALE_INDEX = 4;
const size_t OFFSET_W_INDEX = 4;
const size_t ENABLE_HF32_INDEX = 5;
const size_t OUTPUT_PADDING_INDEX = 5;
const size_t OFFSET_X_INDEX = 6;
const size_t TRANSPOSE_ENABLE_HF32_INDEX = 5;

class Conv3DBackpropInputV2Base {
protected:
    ge::graphStatus GetShapeAttrsInfo();
    bool GetShapeFormatInfo();
    bool CheckDtypeFormatAttrs(size_t aMatrixesIndex, size_t bMatrixesIndex, bool hif8flag, bool fp8e4m3flag) const;
    bool AnalyzeDtype() const;
    void PrintTilingData();
    int32_t CalFmapH(const int32_t& mL1Size, bool isL1SplitHk = false) const;
    void SetRunBaseShapeInfoTiling(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt);
    void SetRunInfoTiling(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt);
    void SetGroupConvMode(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt);
    void SetBackpropPadInfo(conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt);
    ge::graphStatus SetCoreMemSizeInfo();
    void PrintRunInfoData();

    bool a1DbFlag_ = false;
    bool b1DbFlag_ = false;
    bool c0DbFlag_ = false;
    bool enableSplitDk_ = false;
    bool hasBiasFlag_ = false;
    bool hasScaleFlag_ = false;
    uint8_t loadB2Condition_ = 0;
    uint8_t loadB1Condition_ = 0;
    uint8_t groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    platform_ascendc::SocVersion shortSocVersion_;
	NpuArch npuArch_;
    int32_t coreNum_ = 1;
    int32_t isBiasFullLoad_ = 0;
    uint32_t singleIterateDk_ = 1;

    int32_t blockSize_ = 16;
    uint32_t dtypeByteL0a_ = 2;
    uint32_t dtypeByteL0b_ = 2;
    uint32_t dtypeByteL0c_ = 4;
    const char* opName_ = "";
    uint64_t usrSpaceSizeForSplitDk_ = 0;
    optiling::OpTypeV2 opType_ = optiling::OpTypeV2::kConv3DBackpropInputV2;
    conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData tilingData_ = {};
    Conv3dBpInputV2RunInfo runInfo_ = {};
    PlatformInfo platformInfo_;

private:
    Conv3dBackpropV2TBETilingData tbeTiling_ = {};
    bool AnalyzeFuseDtype(const bool f16flag, const ge::DataType outputBackpropDtype,
        const ge::DataType filterDtype, const ge::DataType yDtype) const;
    bool PrintInputsAttrs(conv_bp_v2_kernel::TConv3DInputV2Tiling& tiling);
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_TILING_ADVANCE_H