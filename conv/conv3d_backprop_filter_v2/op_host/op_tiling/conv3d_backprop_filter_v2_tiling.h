/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_tiling.h
 * \brief
 */

#ifndef CONV3D_BACKPROP_FILTER_V2_TILING_H
#define CONV3D_BACKPROP_FILTER_V2_TILING_H
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

using namespace optiling;

namespace Ops {
namespace NN {
namespace Conv {

// TConv3DDwTiling对齐第29行
// TConv3DDwTiling对齐第29行
BEGIN_TILING_DATA_DEF(TConv3DDwTiling)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, cin);
    TILING_DATA_FIELD_DEF(uint32_t, cout);
    TILING_DATA_FIELD_DEF(uint32_t, cin1G);
    TILING_DATA_FIELD_DEF(uint32_t, cout1G);
    TILING_DATA_FIELD_DEF(uint32_t, dout);
    TILING_DATA_FIELD_DEF(uint32_t, ho);
    TILING_DATA_FIELD_DEF(uint32_t, wo);
    TILING_DATA_FIELD_DEF(uint32_t, di);
    TILING_DATA_FIELD_DEF(uint32_t, hi);
    TILING_DATA_FIELD_DEF(uint32_t, wi);
    TILING_DATA_FIELD_DEF(uint32_t, dk);
    TILING_DATA_FIELD_DEF(uint32_t, hk);
    TILING_DATA_FIELD_DEF(uint32_t, wk);
    TILING_DATA_FIELD_DEF(uint32_t, group);
    TILING_DATA_FIELD_DEF(uint32_t, strideD);
    TILING_DATA_FIELD_DEF(uint32_t, strideH);
    TILING_DATA_FIELD_DEF(uint32_t, strideW);
    TILING_DATA_FIELD_DEF(uint32_t, padFront);
    TILING_DATA_FIELD_DEF(uint32_t, padBack);
    TILING_DATA_FIELD_DEF(uint32_t, padUp);
    TILING_DATA_FIELD_DEF(uint32_t, padDown);
    TILING_DATA_FIELD_DEF(uint32_t, padLeft);
    TILING_DATA_FIELD_DEF(uint32_t, padRight);
    TILING_DATA_FIELD_DEF(uint32_t, dilationD);
    TILING_DATA_FIELD_DEF(uint32_t, dilationH);
    TILING_DATA_FIELD_DEF(uint32_t, dilationW);
    TILING_DATA_FIELD_DEF(uint32_t, channelSize);
    TILING_DATA_FIELD_DEF(uint32_t, al0Pbuffer);
    TILING_DATA_FIELD_DEF(uint32_t, bl0Pbuffer);
    TILING_DATA_FIELD_DEF(uint32_t, cl0Pbuffer);
    TILING_DATA_FIELD_DEF(uint32_t, al1Pbuffer);
    TILING_DATA_FIELD_DEF(uint32_t, bl1Pbuffer);
    TILING_DATA_FIELD_DEF(uint32_t, baseM);
    TILING_DATA_FIELD_DEF(uint32_t, baseK);
    TILING_DATA_FIELD_DEF(uint32_t, baseN);
    TILING_DATA_FIELD_DEF(uint32_t, m0);
    TILING_DATA_FIELD_DEF(uint32_t, k0);
    TILING_DATA_FIELD_DEF(uint32_t, n0);
    TILING_DATA_FIELD_DEF(uint32_t, stepM);
    TILING_DATA_FIELD_DEF(uint32_t, stepN);
    TILING_DATA_FIELD_DEF(uint32_t, stepKa);
    TILING_DATA_FIELD_DEF(uint32_t, stepKb);
    TILING_DATA_FIELD_DEF(uint32_t, iterateOrder);
    TILING_DATA_FIELD_DEF(uint32_t, bl1Bound);
    TILING_DATA_FIELD_DEF(uint32_t, hf32Flag);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreDk);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreGroup);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreCout);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreHo);
    TILING_DATA_FIELD_DEF(uint64_t, singleCoreBatch);
    TILING_DATA_FIELD_DEF(uint64_t, singleCoreCin);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TConv3DDwTilingOp, TConv3DDwTiling);

BEGIN_TILING_DATA_DEF(Conv3DBackpropFilterV2Params)  // Conv3DBackpropFilterV2Params对齐第86行
    TILING_DATA_FIELD_DEF(uint64_t, batchDim);
    TILING_DATA_FIELD_DEF(uint32_t, groupDim);
    TILING_DATA_FIELD_DEF(uint32_t, mDim);
    TILING_DATA_FIELD_DEF(uint32_t, kDim);
    TILING_DATA_FIELD_DEF(uint32_t, nDim);
    TILING_DATA_FIELD_DEF(uint32_t, dkDim);
    TILING_DATA_FIELD_DEF(uint32_t, totalL1Size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Conv3DBackpropFilterV2ParamsOp, Conv3DBackpropFilterV2Params)

BEGIN_TILING_DATA_DEF(TConv3DDwBasicBlockTiling)  // TConv3DDwBasicBlockTiling对齐第98行
    TILING_DATA_FIELD_DEF(uint32_t, coreBindOrder);
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreM);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreN);
    TILING_DATA_FIELD_DEF(uint32_t, singleCoreK);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TConv3DDwBasicBlockTilingOp, TConv3DDwBasicBlockTiling)

BEGIN_TILING_DATA_DEF(Conv3DBackpropFilterV2TilingData)  // Conv3DBackpropFilterV2TilingData对齐第108行
    TILING_DATA_FIELD_DEF_STRUCT(Conv3DBackpropFilterV2Params, params);
    TILING_DATA_FIELD_DEF_STRUCT(TConv3DDwTiling, dwTiling);
    TILING_DATA_FIELD_DEF_STRUCT(TConv3DDwBasicBlockTiling, basicBlockTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Conv3DBackpropFilterV2, Conv3DBackpropFilterV2TilingData)

}  // namespace Conv
}  // namespace NN
}  // namespace Ops

#endif  // CONV3D_BACKPROP_FILTER_V2_TILING_H
