/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_TILING_H
#define FUSED_MULTI_CONV2D_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedMultiConv2dTilingData)

TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, cin);
TILING_DATA_FIELD_DEF(uint32_t, hin);
TILING_DATA_FIELD_DEF(uint32_t, win);
TILING_DATA_FIELD_DEF(uint32_t, cout1);
TILING_DATA_FIELD_DEF(uint32_t, cout2);

TILING_DATA_FIELD_DEF(uint32_t, kh1);
TILING_DATA_FIELD_DEF(uint32_t, kw1);
TILING_DATA_FIELD_DEF(uint32_t, kh2);
TILING_DATA_FIELD_DEF(uint32_t, kw2);
TILING_DATA_FIELD_DEF(uint32_t, stride1);
TILING_DATA_FIELD_DEF(uint32_t, stride2);
TILING_DATA_FIELD_DEF(uint32_t, padH1);
TILING_DATA_FIELD_DEF(uint32_t, padW1);
TILING_DATA_FIELD_DEF(uint32_t, padH2);
TILING_DATA_FIELD_DEF(uint32_t, padW2);

TILING_DATA_FIELD_DEF(uint32_t, elemBytes);
TILING_DATA_FIELD_DEF(uint32_t, weightElemBytes);
TILING_DATA_FIELD_DEF(uint32_t, midElemBytes);
TILING_DATA_FIELD_DEF(uint32_t, biasElemBytes);

TILING_DATA_FIELD_DEF(uint32_t, c0);
TILING_DATA_FIELD_DEF(uint32_t, weightC0);
TILING_DATA_FIELD_DEF(uint32_t, midC0);
TILING_DATA_FIELD_DEF(uint32_t, ho1);
TILING_DATA_FIELD_DEF(uint32_t, wo1);
TILING_DATA_FIELD_DEF(uint32_t, ho2);
TILING_DATA_FIELD_DEF(uint32_t, wo2);
TILING_DATA_FIELD_DEF(uint32_t, k1);
TILING_DATA_FIELD_DEF(uint32_t, k2);

TILING_DATA_FIELD_DEF(uint32_t, hb);
TILING_DATA_FIELD_DEF(uint32_t, nchunk);

TILING_DATA_FIELD_DEF(uint32_t, wseg);
TILING_DATA_FIELD_DEF(uint32_t, nwseg);
TILING_DATA_FIELD_DEF(uint32_t, chunkTotal);
TILING_DATA_FIELD_DEF(uint32_t, chunksPerCore);
TILING_DATA_FIELD_DEF(uint32_t, midRows);

TILING_DATA_FIELD_DEF(uint32_t, mMax1);

TILING_DATA_FIELD_DEF(uint32_t, mMax2);
TILING_DATA_FIELD_DEF(uint32_t, tileK1);
TILING_DATA_FIELD_DEF(uint32_t, tileK2);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunks1);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunkK1);
TILING_DATA_FIELD_DEF(uint32_t, tilesPerChunk1);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunks2);
TILING_DATA_FIELD_DEF(uint32_t, l0bChunkK2);
TILING_DATA_FIELD_DEF(uint32_t, tilesPerChunk2);
TILING_DATA_FIELD_DEF(uint32_t, l0bPP1);
TILING_DATA_FIELD_DEF(uint32_t, l0bPP2);
TILING_DATA_FIELD_DEF(uint32_t, l0bSlot1Elems);
TILING_DATA_FIELD_DEF(uint32_t, l0bSlot2Elems);
TILING_DATA_FIELD_DEF(uint32_t, l0bElems);
TILING_DATA_FIELD_DEF(uint32_t, l0cElems);

TILING_DATA_FIELD_DEF(uint32_t, l0cStride);

TILING_DATA_FIELD_DEF(uint32_t, w1Stage);
TILING_DATA_FIELD_DEF(uint32_t, w2Stage);

TILING_DATA_FIELD_DEF(uint32_t, fmAddr);
TILING_DATA_FIELD_DEF(uint32_t, fmElems);
TILING_DATA_FIELD_DEF(uint32_t, midAddr);
TILING_DATA_FIELD_DEF(uint32_t, midElems);
TILING_DATA_FIELD_DEF(uint32_t, w1Addr);
TILING_DATA_FIELD_DEF(uint32_t, w1Elems);
TILING_DATA_FIELD_DEF(uint32_t, w2Addr);
TILING_DATA_FIELD_DEF(uint32_t, w2Elems);
TILING_DATA_FIELD_DEF(uint32_t, b1Addr);
TILING_DATA_FIELD_DEF(uint32_t, b2Addr);

TILING_DATA_FIELD_DEF(uint32_t, dq2Addr);

TILING_DATA_FIELD_DEF(uint32_t, q1Addr);

TILING_DATA_FIELD_DEF(uint32_t, q2Addr);

TILING_DATA_FIELD_DEF(uint32_t, xPlane);
TILING_DATA_FIELD_DEF(uint32_t, yPlane);
TILING_DATA_FIELD_DEF(uint32_t, yPlaneM);

TILING_DATA_FIELD_DEF(uint32_t, blockDim);

TILING_DATA_FIELD_DEF(uint32_t, fixedShift1);
TILING_DATA_FIELD_DEF(uint32_t, fixedShift2);

TILING_DATA_FIELD_DEF(uint32_t, hasBias1);
TILING_DATA_FIELD_DEF(uint32_t, hasBias2);
TILING_DATA_FIELD_DEF(uint32_t, relu1);
TILING_DATA_FIELD_DEF(uint32_t, relu2);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedMultiConv2d, FusedMultiConv2dTilingData)
} // namespace optiling

#endif
