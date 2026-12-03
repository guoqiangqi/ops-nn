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
 * \file gather_nd_tiling.cpp
 * \brief GatherNd host tiling (KirinX90 / DAV_3003 / arch30) -- TDD green phase.
 *
 * Transcribed from design/HostTiling.md (§3 validation chain, §3.2 folding,
 * §3.3 empty short-circuit, §4 UB split, §5 blockDim=1, §7 TilingData fill +
 * K0 key, §8 registration, §9 overall structure) and design/TilingContract.md
 * (§1.2/§1.3 tilingKey K0=0, §3.1 TilingData 172 B, §3.3 workspace zero-source
 * slot). The Tiling UT (op/tests/tiling/test_tiling_gtest.cpp) is the pinned
 * oracle; log anchors emitted here ("dtype", "indices", "format", "rank", "K",
 * "dim", "shape", "coreNum", "ubSize", "context is nullptr") are the
 * exception-coverage matrix's asserted root-cause keywords.
 *
 * Key ordering notes (oracle-pinned, recorded in the write-tiling-ut design):
 *   - N is written into the TilingData before the N==0 || rowBytes==0
 *     short-circuit so the rowBytes==0 path retains N (HostTiling.md §3.3);
 *     all other fields stay 0 on the empty path.
 *   - The empty-output short-circuit precedes the y.shape consistency check,
 *     so a degenerate (empty) output does not need a derived-shape match
 *     (EmptyOutputReturnsSuccess pins this).
 *   - batchRows = min(N, 8192/K) is only evaluated on the non-empty path
 *     (empty short-circuit precedes any division, HostTiling.md §3.3).
 */

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "securec.h"
#include "graph/types.h"
#include "platform/platform_ascendc.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "../../op_kernel/arch31/gather_nd_tiling_data.h"
#include "../../op_kernel/arch31/gather_nd_tiling_key.h"

namespace optiling {

// ---------------------------------------------------------------------------
// Contract constants (TilingContract.md §3.2/§3.3, HostTiling.md §4/§5/§7.3)
// ---------------------------------------------------------------------------
static constexpr uint32_t CHUNK_BYTES = 32768;          // intra-row block bytes, fixed
static constexpr uint32_t MAX_RANK = 8;                 // ND 1D~8D
static constexpr uint64_t IDX_BUDGET_DIVISOR = 8192ULL; // batchRows = min(N, 8192/K)
static constexpr uint32_t BLOCK_DIM = 1;                // single-core serial (contract)
static constexpr size_t WORKSPACE_NUM = 1;              // zero-source slot

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
// x dtype byte width (HostTiling.md §7.1 elemSize row; TilingContract.md §3.2).
static uint32_t ElemSizeOf(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4U;
        case ge::DT_FLOAT16:
        case ge::DT_INT16:
            return 2U;
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1U;
        default:
            return 0U;
    }
}

// TPL D_T_X datum for the tilingKey (TilingContract.md §1.2): the literal C_DT
// values used by ASCENDC_TPL_DATATYPE_DECL/SEL (0=float32, 1=float16, 6=int16,
// 3=int32, 2=int8, 4=uint8). The host encodes the DATATYPE raw value in the
// low 8 bits of the key (FastEncodeTilingKeyDirect); the SEL declares one row
// per value so atc static-compile can decode each dtype's kernel.
static uint64_t TplDTypeOf(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            return 0U;
        case ge::DT_FLOAT16:
            return 1U;
        case ge::DT_INT16:
            return 6U;
        case ge::DT_INT32:
            return 3U;
        case ge::DT_INT8:
            return 2U;
        case ge::DT_UINT8:
            return 4U;
        default:
            return 0xFFFFFFFFFFFFFFFFULL; // unreachable: ElemSizeOf already rejected it
    }
}

static uint64_t Prod(const gert::Shape& shape, size_t from, size_t to)
{
    uint64_t p = 1U;
    for (size_t i = from; i < to; ++i) {
        p *= static_cast<uint64_t>(shape.GetDim(i));
    }
    return p;
}

// Platform facts via the PlatformAscendC path (CompileInfo carries none for
// this op — GatherNdCompileInfo is an empty struct; HostTiling.md §9 step 1).
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t* coreNum, uint64_t* ubSize)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context, "GetPlatformInfo failed: platform info is nullptr");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    *coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    if (*coreNum <= 0) {
        OP_LOGE(context, "GetPlatformInfo failed: coreNum is %ld", static_cast<long>(*coreNum));
        return ge::GRAPH_FAILED;
    }
    *ubSize = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    if (*ubSize == 0U) {
        OP_LOGE(context, "GetPlatformInfo failed: ubSize is 0");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// Derived tiling parameters (HostTiling.md §3.2 folding).
struct GatherNdTilingParams {
    uint64_t N;        // output rows = prod(indices.shape[:-1])
    uint64_t A;        // tail-slice elems = prod(x.shape[K:]) (1 if K==rank(x))
    uint64_t rowBytes; // A * elemSize
    uint64_t strides[MAX_RANK];
    uint64_t xDims[MAX_RANK];
    uint32_t K; // indices.shape[-1]
    uint32_t elemSize;
    uint64_t tplDType; // TPL D_T_X datum (C_DT value) for the tilingKey
    uint8_t negIndexSupport;
};

// HostTiling.md §3.1 validation chain + §3.2 folding. Every exit logs its
// root-cause anchor and returns ge::GRAPH_FAILED (no key, no blockDim set).
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, GatherNdTilingParams& params)
{
    // --- #1 dtype (whitelist + int32 indices) ---
    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* idxDesc = context->GetInputDesc(1);
    if (xDesc == nullptr || idxDesc == nullptr) {
        OP_LOGE(context, "GetShapeAttrsInfo failed: input descriptor is nullptr");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType idxDtype = idxDesc->GetDataType();
    if (ElemSizeOf(xDtype) == 0U) {
        OP_LOGE(context, "Input dtype %d is not supported (expect float32/float16/int16/int32/int8/uint8)",
                static_cast<int>(xDtype));
        return ge::GRAPH_FAILED;
    }
    if (idxDtype != ge::DT_INT32) {
        OP_LOGE(context, "indices dtype %d is not supported (expect int32)", static_cast<int>(idxDtype));
        return ge::GRAPH_FAILED;
    }

    // --- #2 format: ND only ---
    const gert::CompileTimeTensorDesc* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr) {
        OP_LOGE(context, "GetShapeAttrsInfo failed: output descriptor is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (xDesc->GetStorageFormat() != ge::FORMAT_ND || idxDesc->GetStorageFormat() != ge::FORMAT_ND ||
        yDesc->GetStorageFormat() != ge::FORMAT_ND) {
        OP_LOGE(context, "format not supported: only ND is supported (x=%d, indices=%d, y=%d)",
                static_cast<int>(xDesc->GetStorageFormat()), static_cast<int>(idxDesc->GetStorageFormat()),
                static_cast<int>(yDesc->GetStorageFormat()));
        return ge::GRAPH_FAILED;
    }

    // --- shapes ---
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    const gert::StorageShape* idxStorage = context->GetInputShape(1);
    const gert::StorageShape* yStorage = context->GetOutputShape(0);
    if (xStorage == nullptr || idxStorage == nullptr || yStorage == nullptr) {
        OP_LOGE(context, "GetShapeAttrsInfo failed: input/output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& xShape = xStorage->GetStorageShape();
    const gert::Shape& idxShape = idxStorage->GetStorageShape();
    const gert::Shape& yShape = yStorage->GetStorageShape();

    // --- #3 rank: rank(x), rank(indices) in [1,8] ---
    const size_t rankX = xShape.GetDimNum();
    const size_t rankIdx = idxShape.GetDimNum();
    if (rankX < 1U || rankX > MAX_RANK) {
        OP_LOGE(context, "rank(x)=%zu must be in [1, %u]", rankX, MAX_RANK);
        return ge::GRAPH_FAILED;
    }
    if (rankIdx < 1U || rankIdx > MAX_RANK) {
        OP_LOGE(context, "rank(indices)=%zu must be in [1, %u]", rankIdx, MAX_RANK);
        return ge::GRAPH_FAILED;
    }

    // --- #4 dims: every dim in [0, 2^63-1] ---
    for (size_t i = 0U; i < rankX; ++i) {
        const int64_t d = xShape.GetDim(i);
        if (d < 0) {
            OP_LOGE(context, "x dim %zu=%ld is out of range [0, 2^63-1]", i, static_cast<long>(d));
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0U; i < rankIdx; ++i) {
        const int64_t d = idxShape.GetDim(i);
        if (d < 0) {
            OP_LOGE(context, "indices dim %zu=%ld is out of range [0, 2^63-1]", i, static_cast<long>(d));
            return ge::GRAPH_FAILED;
        }
    }

    // --- #5 K = indices.shape[-1] in [1, rank(x)] ---
    const int64_t kRaw = idxShape.GetDim(rankIdx - 1U);
    if (kRaw < 1 || kRaw > static_cast<int64_t>(rankX)) {
        OP_LOGE(context, "K=indices.shape[-1]=%ld out of [1, rank(x)=%zu]", static_cast<long>(kRaw), rankX);
        return ge::GRAPH_FAILED;
    }
    const uint32_t k = static_cast<uint32_t>(kRaw);

    // --- #6 output rank = (rank(indices)-1) + (rank(x)-K) in [1,8] ---
    const int64_t outRank = static_cast<int64_t>(rankIdx - 1U) + static_cast<int64_t>(rankX - k);
    if (outRank < 1 || outRank > static_cast<int64_t>(MAX_RANK)) {
        OP_LOGE(context, "output rank=%ld out of [1, %u] (rank(indices)-1=%zu + rank(x)-K=%zu)",
                static_cast<long>(outRank), MAX_RANK, rankIdx - 1U, rankX - static_cast<size_t>(k));
        return ge::GRAPH_FAILED;
    }

    // --- attr: negative_index_support (bool; the typed harness only ever
    //     carries a legal bool, so there is no constructible invalid value) ---
    uint8_t negIndexSupport = 0U;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* negPtr = attrs->GetBool(0);
        if (negPtr != nullptr && *negPtr) {
            negIndexSupport = 1U;
        }
    }

    // --- §3.2 folding (prefix -> tail -> stride table, fixed order) ---
    params.K = k;
    params.elemSize = ElemSizeOf(xDtype);
    params.tplDType = TplDTypeOf(xDtype);
    params.negIndexSupport = negIndexSupport;
    params.N = Prod(idxShape, 0U, rankIdx - 1U);            // prefix fold
    params.A = Prod(xShape, static_cast<size_t>(k), rankX); // tail fold (1 if k==rankX)
    params.rowBytes = params.A * static_cast<uint64_t>(params.elemSize);
    for (uint32_t i = 0U; i < MAX_RANK; ++i) {
        params.strides[i] = 0U;
        params.xDims[i] = 0U;
    }
    for (uint32_t i = 0U; i < k; ++i) {
        params.strides[i] = Prod(xShape, static_cast<size_t>(i) + 1U, static_cast<size_t>(k));
        params.xDims[i] = static_cast<uint64_t>(xShape.GetDim(i));
    }

    // --- shape consistency: y.shape == indices.shape[:-1] + x.shape[K:] ---
    // Oracle-pinned: the check only applies to non-empty outputs — the empty
    // short-circuit (N==0 || rowBytes==0) precedes it, so a degenerate empty
    // output does not need a derived-shape match (HostTiling.md §3.3).
    if (params.N != 0U && params.rowBytes != 0U) {
        if (yShape.GetDimNum() != static_cast<size_t>(outRank)) {
            OP_LOGE(context, "output shape rank=%zu inconsistent with derived rank=%ld", yShape.GetDimNum(),
                    static_cast<long>(outRank));
            return ge::GRAPH_FAILED;
        }
        size_t yi = 0U;
        for (size_t i = 0U; i + 1U < rankIdx; ++i, ++yi) {
            if (yShape.GetDim(yi) != idxShape.GetDim(i)) {
                OP_LOGE(context, "output shape mismatch at dim %zu: y=%ld, derived(indices)=%ld", yi,
                        static_cast<long>(yShape.GetDim(yi)), static_cast<long>(idxShape.GetDim(i)));
                return ge::GRAPH_FAILED;
            }
        }
        for (size_t i = static_cast<size_t>(k); i < rankX; ++i, ++yi) {
            if (yShape.GetDim(yi) != xShape.GetDim(i)) {
                OP_LOGE(context, "output shape mismatch at dim %zu: y=%ld, derived(x)=%ld", yi,
                        static_cast<long>(yShape.GetDim(yi)), static_cast<long>(xShape.GetDim(i)));
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// Tiling entry (HostTiling.md §9 structure; TilingContract.md §4.1 K0 route)
// ---------------------------------------------------------------------------
static ge::graphStatus GatherNdTilingFunc(gert::TilingContext* context)
{
    // A10: tiling(nullptr) guard.
    if (context == nullptr) {
        OP_LOGE("GatherNd", "context is nullptr");
        return ge::GRAPH_FAILED;
    }

    // 1. platform info (log/review only; this operator is contract-fixed
    //    single-core, HostTiling.md §9).
    int64_t coreNum = 0;
    uint64_t ubSize = 0U;
    if (GetPlatformInfo(context, &coreNum, &ubSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 2. validation chain + folding (any failure -> GRAPH_FAILED, no key).
    GatherNdTilingParams params{};
    if (GetShapeAttrsInfo(context, params) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 3. workspace: 1 zero-source slot of chunkBytes, always declared
    //    (HostTiling.md §7.3; TilingContract.md §3.3 D2).
    size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes failed");
        return ge::GRAPH_FAILED;
    }
    ws[0] = static_cast<size_t>(CHUNK_BYTES);

    // 4. TilingData: zero the whole struct, then write N (oracle-pinned: N is
    //    retained on the rowBytes==0 path, see HostTiling.md §3.3).
    GatherNdTilingData* tiling = context->GetTilingData<GatherNdTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "GetTilingData failed");
        return ge::GRAPH_FAILED;
    }
    if (memset_s(tiling, sizeof(GatherNdTilingData), 0, sizeof(GatherNdTilingData)) != EOK) {
        OP_LOGE(context, "memset tiling data failed");
        return ge::GRAPH_FAILED;
    }
    tiling->N = params.N;

    // 5. empty-output short-circuit: N==0 || rowBytes==0 -> kernel early-return.
    //    Everything else stays 0; blockDim=1 + the dtype tiling key are still set.
    if (params.N == 0U || params.rowBytes == 0U) {
        // TOPK-1 fix (F3): SetBlockDim's status is meaningful — the single-core
        // contract depends on blockDim=1 being delivered; discard must not be
        // silent, otherwise a failed set still reports success.
        if (context->SetBlockDim(BLOCK_DIM) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SetBlockDim failed on empty-output path: blockDim=%u", BLOCK_DIM);
            return ge::GRAPH_FAILED;
        }
        ASCENDC_TPL_SEL_PARAM(context, params.tplDType, 1); // key = C_DT value of x dtype
        OP_LOGI(context, "GatherNd empty output: N=%llu rowBytes=%llu (kernel early-returns)",
                static_cast<unsigned long long>(params.N), static_cast<unsigned long long>(params.rowBytes));
        return ge::GRAPH_SUCCESS;
    }

    // 6. fill the remaining 10 fields (HostTiling.md §7.1, all 11 total).
    const uint64_t batchCap = IDX_BUDGET_DIVISOR / static_cast<uint64_t>(params.K);
    tiling->A = params.A;
    tiling->rowBytes = params.rowBytes;
    for (uint32_t i = 0U; i < MAX_RANK; ++i) {
        tiling->strides[i] = params.strides[i];
        tiling->xDims[i] = params.xDims[i];
    }
    tiling->K = params.K;
    tiling->elemSize = params.elemSize;
    tiling->batchRows = static_cast<uint32_t>(std::min<uint64_t>(params.N, batchCap));
    tiling->chunkBytes = CHUNK_BYTES;
    tiling->negIndexSupport = params.negIndexSupport;
    tiling->reserved[0] = 0U;
    tiling->reserved[1] = 0U;
    tiling->reserved[2] = 0U;

    // 7. single-core + dtype tiling key (HostTiling.md §5/§7.2; the key equals
    //    the x dtype's C_DT value so atc can decode the per-dtype kernel).
    // TOPK-1 fix (F3): SetBlockDim's status is meaningful — the single-core
    // contract depends on blockDim=1 being delivered; discard must not be
    // silent, otherwise a failed set still reports success.
    if (context->SetBlockDim(BLOCK_DIM) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed: blockDim=%u", BLOCK_DIM);
        return ge::GRAPH_FAILED;
    }
    ASCENDC_TPL_SEL_PARAM(context, params.tplDType, 1);
    OP_LOGI(context,
            "GatherNd tiling: N=%llu A=%llu rowBytes=%llu K=%u elemSize=%u batchRows=%u chunkBytes=%u "
            "negIndexSupport=%u tplDType=%llu coreNum=%ld ubSize=%llu",
            static_cast<unsigned long long>(tiling->N), static_cast<unsigned long long>(tiling->A),
            static_cast<unsigned long long>(tiling->rowBytes), tiling->K, tiling->elemSize, tiling->batchRows,
            tiling->chunkBytes, static_cast<unsigned>(tiling->negIndexSupport),
            static_cast<unsigned long long>(params.tplDType), static_cast<long>(coreNum),
            static_cast<unsigned long long>(ubSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGatherNd([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GatherNdCompileInfo {}; // required symbol; graph-scene dependent

// tiling registration entry (HostTiling.md §8).
IMPL_OP_OPTILING(GatherNd).Tiling(GatherNdTilingFunc).TilingParse<GatherNdCompileInfo>(TilingParseForGatherNd);

} // namespace optiling
