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
 * \file fused_conv2d_tiling.h
 * \brief tiling data for the fused conv1+conv2 operator
 */

#ifndef FUSED_CONV2D_TILING_H
#define FUSED_CONV2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// The kernel's L1/L0 geometry is fixed at compile time (see
// fused_conv2d_geometry.h): it is chosen so that the whole conv1 output chunk
// stays resident in L1, which only closes for one shape family. Tiling
// therefore carries no split factors -- it carries the shape it verified and
// the chunk range each core owns, and refuses anything it cannot serve.
BEGIN_TILING_DATA_DEF(FusedConv2dTilingData)
TILING_DATA_FIELD_DEF(uint32_t, cin);
TILING_DATA_FIELD_DEF(uint32_t, hin);
TILING_DATA_FIELD_DEF(uint32_t, win);
TILING_DATA_FIELD_DEF(uint32_t, cout1);
TILING_DATA_FIELD_DEF(uint32_t, cout2);
TILING_DATA_FIELD_DEF(uint32_t, ho2);
TILING_DATA_FIELD_DEF(uint32_t, wo2);
TILING_DATA_FIELD_DEF(uint32_t, chunkTotal);     // number of output row-chunks
TILING_DATA_FIELD_DEF(uint32_t, chunksPerCore);  // ceil(chunkTotal / blockDim)
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedConv2d, FusedConv2dTilingData)
} // namespace optiling

#endif // FUSED_CONV2D_TILING_H
