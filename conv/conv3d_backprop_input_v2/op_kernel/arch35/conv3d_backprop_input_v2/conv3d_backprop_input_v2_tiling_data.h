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
 * \file conv3d_backprop_input_v2_tiling_data.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_TILING_DATA_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_V2_TILING_DATA_ADVANCE_H

namespace conv_bp_v2_kernel {
struct TConv3DInputV2Tiling {
    uint8_t al0Pbuffer;
    uint8_t bl0Pbuffer;
    uint8_t cl0Pbuffer;
    uint8_t al1Pbuffer;
    uint8_t bl1Pbuffer;
    uint8_t iterateOrder;
    uint8_t c0;
    uint8_t c0BitsA;
    uint8_t c0BitsB;
    uint8_t enlarge;
    uint8_t hf32Flag;
    uint8_t initOutputFlag;
    uint8_t isBiasFullLoad;
    uint8_t enableVecTrans;
    uint8_t enableFullLoad;
    uint8_t quantMode = 0;
    uint32_t batch;
    uint32_t cin;
    uint32_t cout;
    uint32_t cinG;
    uint32_t coutG;
    uint32_t cout1;
    uint32_t cin1;
    uint32_t cout1G;
    uint32_t cin1G;
    uint32_t dout;
    uint32_t ho;
    uint32_t wo;
    uint32_t di;
    uint32_t hi;
    uint32_t wi;
    uint32_t dk;
    uint32_t hk;
    uint32_t wk;
    uint32_t group;
    uint32_t oriGroup;
    uint32_t strideD;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t padFront;
    uint32_t padBack;
    uint32_t padUp;
    uint32_t padDown;
    uint32_t padLeft;
    uint32_t padRight;
    uint32_t backpropPadTail;
    uint32_t backpropPadUp;
    uint32_t backpropPadDown;
    uint32_t backpropPadLeft;
    uint32_t backpropPadRight;
    uint32_t dilationD;
    uint32_t dilationH;
    uint32_t dilationW;
    uint32_t singleCoreGroup;
    uint32_t singleCoreCout;
    uint32_t singleCoreCin;
    uint32_t singleCoreDin;
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint32_t stepM;
    uint32_t stepN;
    uint32_t stepKa;
    uint32_t stepKb;
    uint32_t singleIterateDk;
    uint64_t singleCoreBatch;
    uint64_t singleCoreM;
    uint8_t enableSplitDk;
};

struct Conv3DBackpropInputV2Params {
    uint32_t batchDim;
    uint32_t groupDim;
    uint32_t mDim;
    uint32_t kDim;
    uint32_t nDim;
    uint32_t dDim;
    uint64_t coreNum;
};

struct TConv3DInputV2KSTiling {
    uint32_t kSCoutFullLoad;
    uint32_t kSUseWorkSpace;
};

struct Conv3DBackpropInputV2TilingData{
    struct Conv3DBackpropInputV2Params params;
    struct TConv3DInputV2Tiling conv3DDxTiling;
    struct TConv3DInputV2KSTiling conv3DDxKSTiling;
};

}  // namespace conv_bp_v2_kernel
#endif  // CONV3D_BACKPROP_INPUT_V2_TILING_DATA_ADVANCE_H