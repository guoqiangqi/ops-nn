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
 * \file gather_nd_tiling_data.h
 * \brief GatherNd TilingData struct (design/TilingContract.md §3.1).
 *
 * Shared by host (implement-tiling, fills it) and kernel (port-direct-kernel,
 * reads it via REGISTER_TILING_DEFAULT + GET_TILING_DATA_WITH_STRUCT).
 * Layout is pinned by design/TilingContract.md §3.1 (172 B, #pragma pack(1)),
 * field-for-field from the adopted kernel's 140 B layout with the D3 fix
 * (xDims[8] widened uint32 -> uint64).
 *
 * ==== PROVENANCE ====
 * source : kernel_direct/gather_nd_custom/gather_nd_custom_tiling.h
 *          (DIRECT_HANDOFF.json role tiling_data, 140 B layout)
 * sha256 : 1d427482b1579d9236aaf2a568cca9c6224577887dcc8908e2a38c857478391a
 * mode   : adapt
 * diff summary (TilingContract.md §3.1/§3.2, REUSE_MATRIX row 4):
 *   - field set preserved (N, A, rowBytes, strides[8], K, elemSize, xDims[8],
 *     batchRows, chunkBytes, negIndexSupport, reserved[3]);
 *   - xDims[8] widened uint32_t -> uint64_t (D3 fix; spec dim domain
 *     [0, 2^63-1] not representable in uint32);
 *   - total size 140 B -> 172 B (static_assert), #pragma pack(1) unchanged.
 * Written by implement-tiling (host side); consumed unchanged by the
 * port-direct-kernel kernel class (op_kernel/arch30/gather_nd.h) — every field
 * read there is declared here.
 */
#ifndef _GATHER_ND_TILING_DATA_H_
#define _GATHER_ND_TILING_DATA_H_

#include <cstdint>

#pragma pack(push, 1)
struct GatherNdTilingData {
    uint64_t N;              // output rows = prod(indices.shape[:-1]); [0, 2^63-1]
    uint64_t A;              // elems per row = prod(x.shape[K:]) (1 if K==rank(x)); >= 1
    uint64_t rowBytes;       // bytes per row = A * elemSize; [0, 2^63-1]
    uint64_t strides[8];     // strides[k] = prod(x.shape[k+1:K]), k=0..K-1; 0 after K
    uint32_t K;              // indices.shape[-1]; [1, rank(x)] subset [1,8]
    uint32_t elemSize;       // x dtype byte width; {1,2,4}
    uint64_t xDims[8];       // x.shape[0..K-1]; 0 after K; [0, 2^63-1]
    uint32_t batchRows;      // B = min(N, 8192/K); [0, 8192] (0 when N==0, kernel fallback 1)
    uint32_t chunkBytes;     // intra-row block bytes; fixed 32768
    uint8_t negIndexSupport; // negative-index wrap switch; {0,1}
    uint8_t reserved[3];     // alignment padding; always 0
};
#pragma pack(pop)

static_assert(sizeof(GatherNdTilingData) == 172, "GatherNdTilingData size must be 172 bytes");

#endif // _GATHER_ND_TILING_DATA_H_
