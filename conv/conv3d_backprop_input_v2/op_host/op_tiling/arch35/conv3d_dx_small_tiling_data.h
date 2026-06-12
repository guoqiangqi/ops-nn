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
 * \file conv3d_dx_small_tiling_data.h
 * \brief
 */
#ifndef CONV3D_DX_SMALL_TILING_DATA_ADVANCE_H
#define CONV3D_DX_SMALL_TILING_DATA_ADVANCE_H

#include <register/tilingdata_base.h>

namespace optiling {
BEGIN_TILING_DATA_DEF(Conv3DBackpropInputSmallTilingData)
TILING_DATA_FIELD_DEF(uint64_t, hiWi);
TILING_DATA_FIELD_DEF(uint64_t, diHiWi);
TILING_DATA_FIELD_DEF(uint64_t, doHoWo);
TILING_DATA_FIELD_DEF(uint64_t, hoExpand);
TILING_DATA_FIELD_DEF(uint64_t, woExpand);
TILING_DATA_FIELD_DEF(uint64_t, hkWk);
TILING_DATA_FIELD_DEF(uint64_t, mCnt);
TILING_DATA_FIELD_DEF(uint64_t, nCnt);
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, calRound);
TILING_DATA_FIELD_DEF(uint64_t, tailCnt);
TILING_DATA_FIELD_DEF(uint32_t, coutAlign);
TILING_DATA_FIELD_DEF(uint32_t, kTotal);
TILING_DATA_FIELD_DEF(uint32_t, kIter);
TILING_DATA_FIELD_DEF(uint32_t, a1ElemCount);
TILING_DATA_FIELD_DEF(uint32_t, b1OffBytes);
TILING_DATA_FIELD_DEF(uint32_t, b1ElemCount);
TILING_DATA_FIELD_DEF(uint32_t, al0BufBytes);
TILING_DATA_FIELD_DEF(uint32_t, bl0BufBytes);
TILING_DATA_FIELD_DEF(uint32_t, l0Pbuffer);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreM);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreCin);
TILING_DATA_FIELD_DEF(uint32_t, cin);
TILING_DATA_FIELD_DEF(uint32_t, cout);
TILING_DATA_FIELD_DEF(uint32_t, ho);
TILING_DATA_FIELD_DEF(uint32_t, wo);
TILING_DATA_FIELD_DEF(uint32_t, wk);
TILING_DATA_FIELD_DEF(uint32_t, hk);
TILING_DATA_FIELD_DEF(uint32_t, dilationW);
TILING_DATA_FIELD_DEF(uint32_t, dilationH);
TILING_DATA_FIELD_DEF(uint32_t, strideW);
TILING_DATA_FIELD_DEF(uint32_t, strideH);
TILING_DATA_FIELD_DEF(uint32_t, c0);
TILING_DATA_FIELD_DEF(uint32_t, c0BitsA);
TILING_DATA_FIELD_DEF(uint32_t, c0BitsB);
TILING_DATA_FIELD_DEF(uint32_t, baseK);
TILING_DATA_FIELD_DEF(uint32_t, quantMode);
TILING_DATA_FIELD_DEF(int32_t, backpropPadLeft);
TILING_DATA_FIELD_DEF(int32_t, backpropPadRight);
TILING_DATA_FIELD_DEF(int32_t, backpropPadUp);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Conv3DBackpropInputV2, Conv3DBackpropInputSmallTilingData);
REGISTER_TILING_DATA_CLASS(Conv3DTransposeV2, Conv3DBackpropInputSmallTilingData);
REGISTER_TILING_DATA_CLASS(ExtendConvTransposeV2, Conv3DBackpropInputSmallTilingData);
}  // namespace conv_bp_v2_kernel

#endif  // CONV3D_DX_SMALL_TILING_DATA_ADVANCE_H
